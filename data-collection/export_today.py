"""
DBから本日(または指定日)のレースを取り出し、フロントエンド(HTML/将来のFlutter)が
そのまま読み込めるJSON(today.json)を出力するスクリプト。

暫定スコアリング:
    train_model.py で学習したMLモデル(model.txt、ランク学習/lambdarank)があれば
    predict_with_model() でそれを使う。無い場合(--model未指定、またはファイルが
    見つからない場合)のみ、全国勝率・当地勝率・コース(号艇)有利さの加重平均による
    ヒューリスティック(score_boat())にフォールバックする。

    model.txt は「1着/2着/3着...を直接学習したランク学習モデル」で、各艇に
    「強さスコア」を1つ返す。1着・2着・3着それぞれの確率は、このスコアを
    Plackett-Luceモデル(softmaxで正規化→上位候補を除いて残りを再度softmax、を
    繰り返す)で導出する。以前のように model_2nd.txt / model_3rd.txt を別途
    学習・読み込みする必要はない。

使い方:
    python export_today.py --db boatrace.db --date 2026-09-07 --out data/today.json
    (--date省略時は本日日付)
"""
import argparse
import json
import math
import sqlite3
from datetime import date, datetime
from zoneinfo import ZoneInfo
from pathlib import Path

from technique_stats import (
    compute_course_technique_rates, compute_racer_nigashi_rate, compute_racer_recent_form,
    course_advantage_score,
)

# build_features.py と同じ並び・同じ特徴量(直接定義してファイル間の依存をなくしている)
# ※ build_features.py の FEATURE_COLS を変更したら、必ずこちらも合わせて直すこと。
#   ここがズレると「学習時と予測時で特徴量の数が違う」エラーになる。
RACER_CLASS_RANK = {"A1": 4, "A2": 3, "B1": 2, "B2": 1}

FEATURE_COLS = [
    "boat_number",
    "national_win_rate",
    "local_win_rate",
    "motor_2連率",
    "motor_3連率",
    "boat_hull_2連率",
    "average_start_timing",
    "course_win_rate",
    "racer_class_rank",
    "national_2連率",
    "local_2連率",
    "flying_count",
    "late_count",
    "exhibition_time",
    "tilt_angle",
    "wind_speed_m",
    "wave_height_cm",
    "course_nige_rate",
    "course_sashi_rate",
    "course_makuri_rate",
    "weight_adjustment_kg",
    "start_timing_preview",
    "temperature_c",
    "water_temperature_c",
    "racer_recent_avg_order",
    "racer_recent_win_rate",
    "start_course",
    "wind_u",
    "wind_v",
    "is_calm",
    "stadium_number",
]

# レース内の相対値(順位・平均との差)。計算ロジックは学習側と完全に同じにするため、
# build_features.py の関数をそのまま使う(ここで別実装すると補完値などがズレる)。
from build_features import REL_COLS, relative_features_one_race, wind_components  # noqa: E402
FEATURE_COLS += [f"{c}_{s}" for c in REL_COLS for s in ("rank", "diff")]

# 特徴量の不一致(学習側と予測側で数・名前・順番がズレる)は、LightGBMの分かりにくいエラー
# (「The number of features in data (25) is not the same as it was in training data (23)」等)
# としてしか気付けず、原因調査に時間がかかる。起動時点で早期に、分かりやすいメッセージで検出する。
# ※ LightGBMは学習・予測どちらもDataFrameを列の「順番」で扱う(列名を見て自動整列はしない)ため、
#   要素の集合が同じでも順番が違えば別の特徴量として扱われてしまう。そのため一致チェックは
#   「同じ要素を含むか」ではなく「完全に同じ並びか」で行う。
def _assert_feature_cols_match():
    from build_features import FEATURE_COLS as _BUILD_FEATURE_COLS
    if FEATURE_COLS != _BUILD_FEATURE_COLS:
        only_here = [c for c in FEATURE_COLS if c not in _BUILD_FEATURE_COLS]
        only_there = [c for c in _BUILD_FEATURE_COLS if c not in FEATURE_COLS]
        raise RuntimeError(
            "export_today.FEATURE_COLS が build_features.FEATURE_COLS と一致していません。"
            "モデルを学習し直す前にこのままpredictすると壊れます。"
            f" export_today.pyにしかない列: {only_here} / build_features.pyにしかない列: {only_there}"
            " (要素が同じでも順番が違う場合もここに出ます)"
        )


_assert_feature_cols_match()

# 号艇(コース)ごとの平均的な有利さの目安(競艇はイン=1号艇が圧倒的に有利という実際の傾向を反映)
# ※ technique_stats.compute_course_technique_rates() が使えるならそちらを優先し、
#   この定数は最終フォールバックとしてのみ使う。
COURSE_ADVANTAGE = {1: 1.00, 2: 0.62, 3: 0.50, 4: 0.46, 5: 0.34, 6: 0.28}

MARKS = ["◎", "○", "▲", "△", "×", "注"]

# 競艇24場の公式場番号→場名(全国共通)
STADIUM_NAMES = {
    1: "桐生", 2: "戸田", 3: "江戸川", 4: "平和島", 5: "多摩川", 6: "浜名湖",
    7: "蒲郡", 8: "常滑", 9: "津", 10: "三国", 11: "びわこ", 12: "住之江",
    13: "尼崎", 14: "鳴門", 15: "丸亀", 16: "児島", 17: "宮島", 18: "徳山",
    19: "下関", 20: "若松", 21: "芦屋", 22: "福岡", 23: "唐津", 24: "大村",
}


def score_boat(entry: dict, course_stats: dict, race_context: dict = None) -> float:
    """予想スコアリング関数(暫定・ヒューリスティック)。
    MLモデル(model.txt)が用意されていれば predict_with_model() の方が優先して使われる。
    全国勝率・当地勝率・連対率・モーター/ボートの2連率に加え、場ごとのコース別決まり手統計
    (逃げ率・まくり率等)から導いた「コースの勝ちやすさ」を加味する。1号艇については
    個人の逃し率が分かればさらに調整する。天候(波・風)やレースグレードによる補正も行う。
    race_context: {"wave_height_cm":.., "wind_speed_m":.., "race_grade":..} (省略可)
    """
    nat = entry.get("national_win_rate") or 4.0     # データ欠損時は全国平均程度で補完
    local = entry.get("local_win_rate") or nat
    course = entry.get("boat_number")

    # 連対率(2着以内に入る率)。安定感の指標として勝率と別枠で少しだけ加味する
    nat_place = (entry.get("national_2連率") or 33.0) / 5
    local_place = (entry.get("local_2連率") or 33.0) / 5

    # モーター・ボートの2連率は0〜100%スケールなので、勝率(0〜7程度)と揃うように/5している
    motor = (entry.get("motor_2連率") or 33.0) / 5
    hull = (entry.get("boat_hull_2連率") or 33.0) / 5

    course_adv = course_advantage_score(course_stats, course) if course_stats else COURSE_ADVANTAGE.get(course, 0.3) * 10

    if course == 1 and entry.get("nigashi_rate") is not None:
        # 逃し率(先マイを取っても差される/まくられる率)が高い選手ほど1コース優位を割り引く
        course_adv *= max(0.3, 1 - entry["nigashi_rate"])

    # フライング(F)は1号艇だと即失格に直結するため、F持ちの選手は特に1号艇での信頼度を下げる。
    # 出遅れ(L)はどのコースでも先マイを取り損ねるリスクとして軽く減点する。
    flying = entry.get("flying_count") or 0
    late = entry.get("late_count") or 0
    if flying > 0:
        penalty = 0.25 if course == 1 else 0.10
        course_adv *= max(0.4, 1 - penalty * min(flying, 3))
    if late > 0:
        course_adv *= max(0.6, 1 - 0.05 * min(late, 3))

    if race_context:
        # 波が高い/風が強いと1号艇が不利になりやすい(スタートで水を被りやすく、艇が跳ねやすいため)
        wave = race_context.get("wave_height_cm") or 0
        wind = race_context.get("wind_speed_m") or 0
        if course == 1 and (wave >= 3 or wind >= 5):
            course_adv *= 0.85
        elif course != 1 and (wave >= 3 or wind >= 5):
            course_adv *= 1.05

        # SG/G1は出走選手のレベルが拮抗しがちなので、コース有利さの影響を少し弱める(差がつきにくい)
        import unicodedata
        grade = unicodedata.normalize("NFKC", str(race_context.get("race_grade") or ""))
        if any(g in grade for g in ["SG", "G1"]):
            course_adv *= 0.9

    # 選手の級別(A1が最上位)。勝率とある程度重複するが、直近の再格付けを反映した指標として少しだけ加点。
    class_bonus = {"A1": 0.5, "A2": 0.2, "B1": 0.0, "B2": -0.3}.get(entry.get("racer_class"), 0.0)

    # 展示タイムは、そのレース6艇の平均より速いほどプラス評価(仕上がりの良さを示す実測値)。
    # レース平均は build_today_json 側で計算して race_context 経由で渡す。
    exh_bonus = 0.0
    if race_context and race_context.get("avg_exhibition_time") and entry.get("exhibition_time"):
        exh_bonus = (race_context["avg_exhibition_time"] - entry["exhibition_time"]) * 3

    return (
        nat * 0.20 + local * 0.20
        + nat_place * 0.08 + local_place * 0.07
        + course_adv * 0.25
        + motor * 0.13 + hull * 0.07
        + class_bonus + exh_bonus
    )


def predict_with_model(entries: list, course_stats: dict, model, race_context: dict = None) -> list:
    """train_model.py で学習したLightGBMのランク学習モデルで、各艇の「強さスコア」を予測する。
    build_features.py の FEATURE_COLS と同じ並び・同じ特徴量になるよう揃えている。
    戻り値は0〜1の確率ではなく上下無制限のスコア(Plackett-Luceモデルの強さパラメータ相当)。
    race_context: {"wind_speed_m":.., "wave_height_cm":..} (レース単位の値なので全艇共通)
    """
    race_context = race_context or {}
    # 風向ベクトルはレース単位(全艇共通)。race_contextに wind_direction / stadium_number が
    # 無い呼び出し元でも動くよう、無ければ「風の影響なし」「場番号0」で埋める。
    wind_u, wind_v, is_calm = wind_components(race_context.get("wind_direction"), race_context.get("wind_speed_m"))
    stadium_number = race_context.get("stadium_number") or 0
    rows = []
    for e in entries:
        stat = course_stats.get(e["boat_number"], {}) if course_stats else {}
        course_win_rate = stat.get("win_rate")
        rows.append({
            "boat_number": e["boat_number"],
            "national_win_rate": e.get("national_win_rate") or 4.0,
            "local_win_rate": e.get("local_win_rate") or 4.0,
            "motor_2連率": e.get("motor_2連率") or 30.0,
            "motor_3連率": e.get("motor_3連率") or 50.0,
            "boat_hull_2連率": e.get("boat_hull_2連率") or 30.0,
            "average_start_timing": e.get("average_start_timing") or 0.17,
            "course_win_rate": course_win_rate if course_win_rate is not None else 0.2,
            "racer_class_rank": RACER_CLASS_RANK.get(e.get("racer_class"), 2),  # 不明時はB1相当で補完
            "national_2連率": e.get("national_2連率") or 33.0,
            "local_2連率": e.get("local_2連率") or 33.0,
            "flying_count": e.get("flying_count") or 0,
            "late_count": e.get("late_count") or 0,
            "exhibition_time": e.get("exhibition_time") or 6.80,  # 展示未取得時はおおよその平均値で補完
            "tilt_angle": e.get("tilt_angle") if e.get("tilt_angle") is not None else 0.0,
            "wind_speed_m": race_context.get("wind_speed_m") or 0.0,
            "wave_height_cm": race_context.get("wave_height_cm") or 0.0,
            "course_nige_rate": stat.get("逃げ") if stat.get("逃げ") is not None else 0.1,
            "course_sashi_rate": stat.get("差し") if stat.get("差し") is not None else 0.05,
            "course_makuri_rate": stat.get("まくり") if stat.get("まくり") is not None else 0.03,
            "weight_adjustment_kg": e.get("weight_adjustment_kg") or 0.0,
            "start_timing_preview": e.get("start_timing_preview") or 0.17,
            "temperature_c": race_context.get("temperature_c") if race_context.get("temperature_c") is not None else 20.0,
            "water_temperature_c": race_context.get("water_temperature_c") if race_context.get("water_temperature_c") is not None else 20.0,
            "racer_recent_avg_order": e.get("racer_recent_avg_order") if e.get("racer_recent_avg_order") is not None else 3.5,
            "racer_recent_win_rate": e.get("racer_recent_win_rate") if e.get("racer_recent_win_rate") is not None else (1/6),
            "start_course": e.get("start_course") if e.get("start_course") is not None else e.get("boat_number", 3),
            "wind_u": wind_u,
            "wind_v": wind_v,
            "is_calm": is_calm,
            "stadium_number": stadium_number,
        })
    # 相対値は「補完前の生の値」から計算する(学習側と同じ)。上のrowsは欠損を固定値
    # (展示タイム6.80等)で埋めているため、それを使うと展示前の6艇が全員同順位になってしまう。
    raw = [
        {
            **{c: e.get(c) for c in REL_COLS if c != "racer_class_rank"},
            "racer_class_rank": RACER_CLASS_RANK.get(e.get("racer_class")),
        }
        for e in entries
    ]
    for row, rel in zip(rows, relative_features_one_race(raw)):
        row.update(rel)

    import pandas as pd
    X = pd.DataFrame(rows)[FEATURE_COLS]
    return list(model.predict(X))


def normalize_to_pct(values: list, use_softmax: bool) -> list:
    """スコア(またはモデルが出した強さスコア)をパーセント表示用の整数配列(合計100)にする。
    ヒューリスティックスコア・ランク学習モデルのスコアはどちらも値のスケールが決まっていない
    (0〜1に収まらない)ため、どちらもsoftmaxで正規化する(Plackett-Luceモデルの1着確率と一致)。
    """
    if use_softmax:
        weights = [math.exp(v) for v in values]
    else:
        weights = [max(v, 1e-6) for v in values]
    total = sum(weights)
    raw = [w / total * 100 for w in weights]
    rounded = [round(r) for r in raw]
    diff = 100 - sum(rounded)
    if rounded:
        rounded[0] += diff
    return rounded


def estimate_exacta_bets(boats: list, top_n: int = 2) -> list:
    """
    2連単(1着→2着)の確率をPlackett-Luceモデルで推定する(ヒューリスティックスコア用)。
    P(a→b) = P(aが1着) × P(bが2着|aを除いた中で)
    estimate_bets() の3連単計算と同じ考え方で、2着までで打ち切った版。
    """
    strengths = {b["lane"]: max(b["pct"], 0.1) for b in boats}
    lanes = list(strengths.keys())
    total = sum(strengths.values())

    combos = []
    for a in lanes:
        p_a = strengths[a] / total
        remaining_after_a = {l: s for l, s in strengths.items() if l != a}
        total_after_a = sum(remaining_after_a.values())
        for b in remaining_after_a:
            p_b = remaining_after_a[b] / total_after_a
            combos.append({
                "combo": f"{a}-{b}",
                "raw_prob": p_a * p_b,
            })

    combos.sort(key=lambda x: -x["raw_prob"])
    top = combos[:top_n]
    return [
        {"combo": c["combo"], "prob": f'{c["raw_prob"]*100:.1f}%'}
        for c in top
    ]


def estimate_bets(boats: list, top_n: int = 4) -> list:
    """
    Plackett-Luceモデルで3連単(1着→2着→3着)の確率を推定する(ヒューリスティックスコア用)。
    P(a→b→c) = P(aが1着) × P(bが2着|aを除いた中で) × P(cが3着|a,bを除いた中で)
    強さには各艇の予想勝率(pct)をそのまま使う近似(完全に厳密ではないが実用上十分)。
    """
    strengths = {b["lane"]: max(b["pct"], 0.1) for b in boats}  # 0%だと計算できないので下駄を履かせる
    lanes = list(strengths.keys())
    total = sum(strengths.values())

    combos = []
    for a in lanes:
        p_a = strengths[a] / total
        remaining_after_a = {l: s for l, s in strengths.items() if l != a}
        total_after_a = sum(remaining_after_a.values())
        for b in remaining_after_a:
            p_b = remaining_after_a[b] / total_after_a
            remaining_after_ab = {l: s for l, s in remaining_after_a.items() if l != b}
            total_after_ab = sum(remaining_after_ab.values())
            for c in remaining_after_ab:
                p_c = remaining_after_ab[c] / total_after_ab
                combos.append({
                    "combo": f"{a}-{b}-{c}",
                    "raw_prob": p_a * p_b * p_c,
                })

    combos.sort(key=lambda x: -x["raw_prob"])
    top = combos[:top_n]
    return [
        {"combo": c["combo"], "prob": f'{c["raw_prob"]*100:.1f}%'}
        for c in top
    ]


def _pl_softmax(scores_by_lane: dict, lanes: list) -> dict:
    """指定したlanesだけに絞ってPlackett-Luce用のsoftmax確率を計算する(内部ヘルパー)。"""
    weights = {l: math.exp(scores_by_lane[l]) for l in lanes}
    total = sum(weights.values())
    return {l: w / total for l, w in weights.items()}


def estimate_bets_ml(boat_dicts: list, scores_by_lane: dict, top_n: int = 4) -> list:
    """
    ランク学習モデル(1つ)が出した生スコア(scores_by_lane)だけを使い、Plackett-Luceモデルで
    3連単(1着→2着→3着)の確率を推定する。
    P(a→b→c) = P(aが1着) × P(bが2着|aを除いた中でsoftmaxし直す)
                × P(cが3着|a,bを除いた中でsoftmaxし直す)
    以前のように2着・3着専用モデルを個別に呼び直す必要はない(モデルの予測は1レース1回だけ)。
    """
    lanes = list(scores_by_lane.keys())
    combos = []
    for a in lanes:
        p_a_all = _pl_softmax(scores_by_lane, lanes)
        p_a = p_a_all[a]
        remaining_after_a = [l for l in lanes if l != a]
        p_b_all = _pl_softmax(scores_by_lane, remaining_after_a)
        for b in remaining_after_a:
            p_b = p_b_all[b]
            remaining_after_ab = [l for l in remaining_after_a if l != b]
            p_c_all = _pl_softmax(scores_by_lane, remaining_after_ab)
            for c in remaining_after_ab:
                p_c = p_c_all[c]
                combos.append({"combo": f"{a}-{b}-{c}", "raw_prob": p_a * p_b * p_c})

    combos.sort(key=lambda x: -x["raw_prob"])
    top = combos[:top_n]
    return [{"combo": c["combo"], "prob": f'{c["raw_prob"]*100:.1f}%'} for c in top]


def estimate_exacta_bets_ml(boat_dicts: list, scores_by_lane: dict, top_n: int = 2) -> list:
    """ランク学習モデルの生スコアだけを使って2連単(1着→2着)の確率を推定する。
    estimate_bets_ml の2着までの版。"""
    lanes = list(scores_by_lane.keys())
    p_a_all = _pl_softmax(scores_by_lane, lanes)
    combos = []
    for a in lanes:
        p_a = p_a_all[a]
        remaining_after_a = [l for l in lanes if l != a]
        p_b_all = _pl_softmax(scores_by_lane, remaining_after_a)
        for b in remaining_after_a:
            combos.append({"combo": f"{a}-{b}", "raw_prob": p_a * p_b_all[b]})

    combos.sort(key=lambda x: -x["raw_prob"])
    top = combos[:top_n]
    return [{"combo": c["combo"], "prob": f'{c["raw_prob"]*100:.1f}%'} for c in top]


def build_today_json(conn: sqlite3.Connection, target_date: date, model=None, previous: dict = None) -> dict:
    from confidence import (  # 遅延importで循環参照を回避
        compute_confidence_calibration, lookup_confidence,
        compute_bet_confidence_calibration, lookup_bet_confidence,
        compute_exacta_confidence_calibration, lookup_exacta_confidence,
        classify_race_tier, get_daily_tier_thresholds, compute_race_entropy,
    )
    calibration = compute_confidence_calibration(conn, model=model)
    bet_calibration = compute_bet_confidence_calibration(conn, model=model)
    exacta_calibration = compute_exacta_confidence_calibration(conn, model=model)

    # レース信頼度ティア(A〜D)の閾値は、実行のたびに計算し直すと(update-data.ymlが
    # 30分おきに動くため)同じ強さのレースでも判定がブレてしまう。1日1回だけ計算して
    # 固定するため、日付ベースでキャッシュする(詳細はget_daily_tier_thresholdsのdocstring参照)。
    tier_thresholds = get_daily_tier_thresholds(
        calibration, exacta_calibration, bet_calibration,
        cache_path=str(Path(__file__).parent / "tier_thresholds.json"),
        today_str=target_date.isoformat(),
        conn=conn, model=model,
    )

    # 前回出力(同じ日付分)から、(場番号, レース番号) -> レースの出力 の対応表を作る。
    # 「締切を過ぎたのにまだ結果が確定していないレース」を再計算せず凍結して使い回すために使う
    # (数レース分の結果が確定していく過程でcourse_stats・確信度の実績データが動き、
    #  締切後なのに予測確率や買い目が変わって見えてしまう問題を防ぐため)。
    previous_by_key = {}
    if previous and previous.get("date") == target_date.isoformat():
        for st in previous.get("stadiums", []):
            sn = st.get("stadium_number")
            for r in st.get("races", []):
                previous_by_key[(sn, r.get("number"))] = r

    now_jst = datetime.now(ZoneInfo("Asia/Tokyo"))

    races = conn.execute(
        """SELECT race_id, stadium_number, race_number, race_grade, close_at,
                  weather, wind_direction, wind_speed_m, wave_height_cm,
                  temperature_c, water_temperature_c
           FROM races WHERE race_date = ? ORDER BY stadium_number, race_number""",
        (target_date.isoformat(),),
    ).fetchall()

    stadium_map = {}
    course_stats_cache = {}  # stadium_number -> compute_course_technique_rates() の結果(場ごとに1回だけ計算)

    for (race_id, stadium_number, race_number, race_grade, close_at,
         weather, wind_direction, wind_speed_m, wave_height_cm,
         temperature_c, water_temperature_c) in races:

        # 締切を過ぎているか(closed)を先に調べる。過去に計算済みで、かつまだ結果が確定していない
        # 場合は、このレースは丸ごと前回の出力を使い回して確定させる(下のブロックで処理)。
        close_dt = None
        if close_at:
            try:
                close_dt = datetime.fromisoformat(close_at.replace(" ", "T"))
            except ValueError:
                close_dt = None
        is_closed = close_dt is not None and now_jst.replace(tzinfo=None) > close_dt

        # このレースの結果がもう確定しているか(6艇分の着順が揃っているか)を、
        # 軽いクエリで先に調べる(出走表の全項目を取得する前に、凍結して良いか判断するため)。
        result_rows = conn.execute(
            """SELECT e.boat_number, e.racer_name, r.arrival_order
               FROM entries e LEFT JOIN results r ON r.entry_id = e.entry_id
               WHERE e.race_id = ? ORDER BY e.boat_number""",
            (race_id,),
        ).fetchall()
        is_finished = len(result_rows) == 6 and all(row[2] is not None for row in result_rows)
        actual_winner = None
        actual_combo = None
        if is_finished:
            ordered = sorted(result_rows, key=lambda row: row[2])
            winner_row = ordered[0]
            actual_winner = {"lane": winner_row[0], "name": winner_row[1]}
            actual_combo = "-".join(str(row[0]) for row in ordered[:3])

        prev_race = previous_by_key.get((stadium_number, race_number))
        stadium_name = STADIUM_NAMES.get(stadium_number, f"第{stadium_number}場")

        if prev_race is not None and prev_race.get("isFinished"):
            # 既に結果確定済みで前回出力済み。結果は変わりようがないので再計算不要、丸ごと使い回す。
            stadium_map.setdefault(
                stadium_name, {"name": stadium_name, "stadium_number": stadium_number, "grade": None, "races": []},
            )
            stadium_map[stadium_name]["races"].append(prev_race)
            continue

        if prev_race is not None and (is_closed or is_finished):
            # 締切後(結果未確定、または今回初めて結果が判明した)。
            # 予測内容(pct・bets・tier等)はcourse_stats等の変動の影響を受けないよう凍結したままにし、
            # 結果表示部分(isFinished/actualWinner/actualCombo)だけ今回のDB実測で上書きする。
            # prediction_logへの書き込みは「締切前の予測」の記録なので、ここでは行わない
            # (予測内容を変えていないのに記録を増やすと、無駄にレコードが膨らむだけのため)。
            race_out = dict(prev_race)
            race_out["isFinished"] = is_finished
            race_out["actualWinner"] = actual_winner
            race_out["actualCombo"] = actual_combo
            stadium_map.setdefault(
                stadium_name, {"name": stadium_name, "stadium_number": stadium_number, "grade": None, "races": []},
            )
            stadium_map[stadium_name]["races"].append(race_out)
            continue

        entries = conn.execute(
            """SELECT e.boat_number, e.racer_name, e.racer_registration_number, e.racer_class,
                      e.national_win_rate, e.national_2連率, e.local_win_rate, e.local_2連率,
                      e.motor_2連率, e.motor_3連率, e.boat_hull_2連率,
                      e.average_start_timing, p.exhibition_time, p.tilt_angle,
                      e.flying_count, e.late_count, p.weight_adjustment_kg, p.start_timing_preview,
                      p.start_course
               FROM entries e
               LEFT JOIN previews p ON p.entry_id = e.entry_id
               WHERE e.race_id = ? ORDER BY e.boat_number""",
            (race_id,),
        ).fetchall()
        if not entries:
            continue  # 出走表未取得のレースはスキップ

        if stadium_number not in course_stats_cache:
            course_stats_cache[stadium_number] = compute_course_technique_rates(conn, stadium_number)
        course_stats = course_stats_cache[stadium_number]

        exh_values = [row[11] for row in entries if row[11]]
        avg_exhibition_time = sum(exh_values) / len(exh_values) if exh_values else None

        race_context = {
            "wave_height_cm": wave_height_cm,
            "wind_speed_m": wind_speed_m,
            "race_grade": race_grade,
            "avg_exhibition_time": avg_exhibition_time,
            "temperature_c": temperature_c,
            "water_temperature_c": water_temperature_c,
            "wind_direction": wind_direction,
            "stadium_number": stadium_number,
        }

        boat_dicts = []
        for (bn, name, reg_no, racer_class, nat, nat_2r, local, local_2r, motor_2r, motor_3r, hull_2r,
             avg_st, exh_time, tilt_angle, flying_count, late_count,
             weight_adj, start_timing_prev, start_course) in entries:
            d = {
                "boat_number": bn,
                "racer_name": name,
                "racer_class": racer_class,
                "national_win_rate": nat,
                "national_2連率": nat_2r,
                "local_win_rate": local,
                "local_2連率": local_2r,
                "motor_2連率": motor_2r,
                "motor_3連率": motor_3r,
                "boat_hull_2連率": hull_2r,
                "average_start_timing": avg_st,
                "exhibition_time": exh_time,
                "tilt_angle": tilt_angle,
                "flying_count": flying_count,
                "late_count": late_count,
                "weight_adjustment_kg": weight_adj,
                "start_timing_preview": start_timing_prev,
                "start_course": start_course,
            }
            if reg_no is not None:
                # target_date当日より前の結果だけを使う(学習時と同じ考え方でリークを防ぐ)
                form = compute_racer_recent_form(conn, reg_no, before_date=target_date.isoformat())
                if form:
                    d["racer_recent_avg_order"] = form["avg_arrival_order"]
                    d["racer_recent_win_rate"] = form["recent_win_rate"]
            if bn == 1 and reg_no is not None:
                nigashi = compute_racer_nigashi_rate(conn, reg_no)
                if nigashi:
                    d["nigashi_rate"] = nigashi["nigashi_rate"]
            boat_dicts.append(d)

        scores_by_lane = None
        if model is not None:
            scores = predict_with_model(boat_dicts, course_stats, model, race_context)
            pcts = normalize_to_pct(scores, use_softmax=True)
            scores_by_lane = {b["boat_number"]: s for b, s in zip(boat_dicts, scores)}
        else:
            scores = [score_boat(b, course_stats, race_context) for b in boat_dicts]
            pcts = normalize_to_pct(scores, use_softmax=True)

        boats_out = []
        for b, pct in zip(boat_dicts, pcts):
            boats_out.append({
                "lane": b["boat_number"],
                "name": b["racer_name"] or f'{b["boat_number"]}号艇選手',
                "class": b["racer_class"],
                "pct": pct,
                "natWin": b["national_win_rate"],
                "localWin": b["local_win_rate"],
                "natPlace": b["national_2連率"],
                "localPlace": b["local_2連率"],
                "exh": b["exhibition_time"],
                "motor2r": b["motor_2連率"],
                "flying": b["flying_count"],
                "late": b["late_count"],
            })
        # 予想順にソートして印を付与
        boats_ranked = sorted(boats_out, key=lambda x: -x["pct"])
        for i, b in enumerate(boats_ranked):
            b["mark"] = MARKS[i] if i < len(MARKS) else ""

        confidence_raw = lookup_confidence(calibration, boats_ranked[0]["pct"])
        confidence = {
            "isConfident": confidence_raw["is_confident"],
            "hitRate": confidence_raw["hit_rate"],
            "sampleSize": confidence_raw["sample_size"],
            "bucket": confidence_raw["bucket"],
        }

        if scores_by_lane is not None:
            bets = estimate_bets_ml(boat_dicts, scores_by_lane)
            exacta_bets = estimate_exacta_bets_ml(boat_dicts, scores_by_lane)
        else:
            bets = estimate_bets(boats_out)
            exacta_bets = estimate_exacta_bets(boats_out)

        top_bet_prob_for_tier = None
        if bets:
            try:
                top_bet_prob_for_tier = float(bets[0]["prob"].rstrip("%"))
            except (ValueError, AttributeError):
                top_bet_prob_for_tier = None
        top_exacta_prob_for_tier = None
        if exacta_bets:
            try:
                top_exacta_prob_for_tier = float(exacta_bets[0]["prob"].rstrip("%"))
            except (ValueError, AttributeError):
                top_exacta_prob_for_tier = None

        second_pct = boats_ranked[1]["pct"] if len(boats_ranked) > 1 else None
        race_entropy = compute_race_entropy([b["pct"] for b in boats_ranked])
        race_tier = classify_race_tier(
            calibration, boats_ranked[0]["pct"], second_pct,
            wave_height_cm=wave_height_cm, wind_speed_m=wind_speed_m,
            exacta_calibration=exacta_calibration, top_exacta_prob_pct=top_exacta_prob_for_tier,
            bet_calibration=bet_calibration, top_bet_prob_pct=top_bet_prob_for_tier,
            win_thresholds=tier_thresholds["win"], exacta_thresholds=tier_thresholds["exacta"],
            bet_thresholds=tier_thresholds["bet"], score_cutoffs=tier_thresholds["score_cutoffs"],
            race_entropy=race_entropy, entropy_threshold=tier_thresholds["entropy_threshold"],
        )

        bet_confidence = None
        if bets:
            try:
                top_bet_prob = float(bets[0]["prob"].rstrip("%"))
                bet_confidence_raw = lookup_bet_confidence(bet_calibration, top_bet_prob)
                bet_confidence = {
                    "isConfident": bet_confidence_raw["is_confident"],
                    "hitRate": bet_confidence_raw["hit_rate"],
                    "sampleSize": bet_confidence_raw["sample_size"],
                    "bucket": bet_confidence_raw["bucket"],
                }
            except (ValueError, AttributeError):
                bet_confidence = None

        exacta_confidence = None
        if exacta_bets:
            try:
                top_exacta_prob = float(exacta_bets[0]["prob"].rstrip("%"))
                exacta_confidence_raw = lookup_exacta_confidence(exacta_calibration, top_exacta_prob)
                exacta_confidence = {
                    "isConfident": exacta_confidence_raw["is_confident"],
                    "hitRate": exacta_confidence_raw["hit_rate"],
                    "sampleSize": exacta_confidence_raw["sample_size"],
                    "bucket": exacta_confidence_raw["bucket"],
                }
            except (ValueError, AttributeError):
                exacta_confidence = None

        race_out = {
            "number": race_number,
            "close": close_at,
            "grade": race_grade,
            "weather": weather,
            "windDirection": wind_direction,
            "windSpeed": wind_speed_m,
            "waveHeight": wave_height_cm,
            "temperature": temperature_c,
            "waterTemperature": water_temperature_c,
            "boats": sorted(boats_ranked, key=lambda x: x["lane"]),  # 表示は号艇順
            "boats_ranked": boats_ranked,                            # 予想順(印付き)
            "bets": bets,
            "exactaBets": exacta_bets,   # 2連単の推奨候補(通常2件)
            "confidence": confidence,           # ◎(単勝)の確信度
            "betConfidence": bet_confidence,    # 推奨3連単(本命)の確信度
            "exactaConfidence": exacta_confidence,  # 推奨2連単(本命)の確信度
            "raceTier": race_tier,               # レース単位の信頼度A〜D({"tier":.., "reason":.., "basis":..})
            "isFinished": is_finished,          # このレースの結果がもう確定しているか
            "actualWinner": actual_winner,      # 確定していれば{"lane":.., "name":..}
            "actualCombo": actual_combo,         # 確定していれば "1-2-3" のような1〜3着の文字列
        }

        # 「その時点の予想」をログに残す(履歴画面で後から答え合わせするため)。
        # top_bet_combo は後方互換のため先頭候補のみ残し、top_bets_json に全候補(通常4件)を保存する。
        #
        # ここに到達するのは「締切前でまだ凍結されていないレース」だけ(締切後は上の凍結ブロックで
        # continueしてここまで来ない)。締切前は30分おきに毎回INSERTすると、1レースあたり
        # 数十件の重複スナップショットが溜まってprediction_logが際限なく肥大化していた
        # (実測で139,322行、DB容量の約3割を占めていた)。history.html・各種analyze_*.pyは
        # どのみち「そのレースの最後のスナップショット」しか使っていないため、途中経過は
        # 1行だけ保持して都度UPDATEすれば十分(UPSERT)。
        top_bet_combo = race_out["bets"][0]["combo"] if race_out["bets"] else None
        top_bets_json = json.dumps(race_out["bets"], ensure_ascii=False) if race_out["bets"] else None
        log_values = (
            datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(), boats_ranked[0]["lane"], boats_ranked[0]["pct"],
            top_bet_combo, int(confidence["isConfident"]), top_bets_json,
            int(bet_confidence["isConfident"]) if bet_confidence else None,
            race_tier["tier"], race_entropy, second_pct,
        )
        existing_log = conn.execute(
            "SELECT log_id FROM prediction_log WHERE race_id = ? ORDER BY computed_at DESC LIMIT 1",
            (race_id,),
        ).fetchone()
        if existing_log:
            conn.execute(
                """UPDATE prediction_log
                       SET computed_at=?, top_lane=?, top_pct=?, top_bet_combo=?, is_confident=?,
                           top_bets_json=?, bet_is_confident=?, race_tier=?, race_entropy=?, top2_pct=?
                   WHERE log_id=?""",
                log_values + (existing_log[0],),
            )
        else:
            conn.execute(
                """INSERT INTO prediction_log
                       (computed_at, top_lane, top_pct, top_bet_combo, is_confident,
                        top_bets_json, bet_is_confident, race_tier, race_entropy, top2_pct, race_id)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                log_values + (race_id,),
            )

        stadium_map.setdefault(stadium_name, {"name": stadium_name, "stadium_number": stadium_number, "grade": None, "races": []})
        stadium_map[stadium_name]["races"].append(race_out)

    conn.commit()

    return {
        "date": target_date.isoformat(),
        "generated_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "using_ml_model": model is not None,
        "stadiums": list(stadium_map.values()),
        "course_stats_by_stadium": {
            str(sn): {
                str(c): {"win_rate": round(s[c]["win_rate"], 3), "is_fallback": s[c]["is_fallback"], "sample_size": s[c]["sample_size"]}
                for c in range(1, 7)
            }
            for sn, s in course_stats_cache.items()
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="boatrace.db")
    ap.add_argument("--date", default=None, help="YYYY-MM-DD (省略時は本日)")
    ap.add_argument("--out", default="data/today.json")
    ap.add_argument("--model", default=None, help="train_model.py で作ったmodel.txtのパス(省略時はヒューリスティックで予想)")
    args = ap.parse_args()

    model = None
    if args.model and Path(args.model).exists():
        import lightgbm as lgb
        model = lgb.Booster(model_file=args.model)
        print(f"MLモデル(ランク学習)を読み込みました: {args.model}")
    elif args.model:
        print(f"⚠ 指定されたモデルファイルが見つかりません: {args.model}(ヒューリスティックで続行します)")

    target_date = date.fromisoformat(args.date) if args.date else date.today()
    from ingest import init_db  # schema.sql適用+マイグレーションを共通化するため再利用
    conn = init_db(args.db)

    # 前回出力したtoday.jsonがあれば読み込む。「締切を過ぎたのにまだ結果未確定」のレースを
    # 再計算せず凍結して使い回すために使う(詳細はbuild_today_json内のコメント参照)。
    out_path = Path(args.out)
    previous = None
    if out_path.exists():
        try:
            prev_json = json.loads(out_path.read_text(encoding="utf-8"))
            if prev_json.get("date") == target_date.isoformat():
                previous = prev_json
        except (json.JSONDecodeError, OSError):
            previous = None  # 読めなければ素直に全レース再計算する

    result = build_today_json(conn, target_date, model=model, previous=previous)
    conn.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"出力しました: {out_path} ({len(result['stadiums'])}場)")


if __name__ == "__main__":
    main()
