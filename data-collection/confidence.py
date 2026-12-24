"""
過去の結果が確定済みのレースについて、「◎(予想1位)の確率が何%だった時、
実際にどのくらいの割合で当たっていたか」を集計するモジュール。

例えば「◎の予想確率が40%台だったレースは、過去に実際65%当たっている」といった
実績が分かれば、今日のレースでも同じ確率帯なら信頼して良い、という判断ができる。
これはオッズが無くても作れる「当たりやすさの実績値」。

単勝(◎)用に加えて、推奨3連単(本命1点)用の確信度も同じ考え方で計算する
(compute_bet_confidence_calibration / lookup_bet_confidence)。

※ 注意: この過去再計算は score_boat()(ヒューリスティック)を使っており、
  本番で実際に使っているMLモデル(train_model.py / predict_with_model)とは
  厳密には別のロジック。確率の値がわずかにズレる可能性がある。

使い方(export_today.py内から呼び出す想定):
    from confidence import compute_confidence_calibration, lookup_confidence
    from confidence import compute_bet_confidence_calibration, lookup_bet_confidence
    calibration = compute_confidence_calibration(conn)
    conf = lookup_confidence(calibration, top_pick_pct)
    # conf = {"bucket": "40-49%", "hit_rate": 0.65, "sample_size": 42, "is_confident": True}

    bet_calibration = compute_bet_confidence_calibration(conn)
    bet_conf = lookup_bet_confidence(bet_calibration, top_bet_prob_pct)
    # bet_conf = {"bucket": "10-14%", "hit_rate": 0.22, "sample_size": 35, "is_confident": True}
"""
import itertools
import json
import math
import sqlite3
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

from export_today import (
    score_boat, normalize_to_pct, estimate_bets, estimate_bets_ml,
    estimate_exacta_bets, estimate_exacta_bets_ml, predict_with_model,
)
from technique_stats import (
    build_course_stats_timeline, course_stats_as_of,
    compute_racer_nigashi_rate, compute_racer_recent_form,
)

# ---- ◎(単勝)用の確信度設定 ----
# 予想確率を10%刻みでグループ化する(サンプルが集まりやすいよう粗めの区切り)
BUCKET_SIZE = 10
MIN_SAMPLE_FOR_STAR = 20   # このサンプル数未満のバケットは信頼度を判定しない
CONFIDENCE_THRESHOLD = 0.60  # このバケットの過去的中率がこれ以上なら「星」を付ける

# ---- 推奨3連単(本命1点)用の確信度設定 ----
# 3連単の推定確率は◎の単勝確率よりずっと低いレンジ(数%〜20%程度)に収まりやすいので、
# バケットを細かく(5%刻み)取る。
BET_BUCKET_SIZE = 5
MIN_SAMPLE_FOR_BET_STAR = 20
# 3連単(6艇中120通り)のランダムな的中率は1/120≈0.83%。そこから大きく上振れしていることを
# 「自信あり」の目安にする。
# ※ 実データで診断した結果(diagnose_confidence.py)、Plackett-Luce計算の性質上
#   1つの組み合わせの予測確率が10%を超えること自体がほぼ無く、0.15だと理論上到達困難だった。
#   実測では「予測確率5-9%」帯の実際の的中率が12.0%(2026-09時点、n=576)だったため、
#   そこを拾えるよう0.10に調整。データが増えたら再度diagnose_confidence.pyで見直すこと。
BET_CONFIDENCE_THRESHOLD = 0.10

# ---- 推奨2連単(本命1点)用の確信度設定 ----
# 2連単(6艇中30通り)は3連単より的中しやすい(ランダムなら1/30≈3.3%)ので、
# バケットは3連単よりやや粗めに、しきい値も高めに取る。
EXACTA_BUCKET_SIZE = 5
MIN_SAMPLE_FOR_EXACTA_STAR = 20
EXACTA_CONFIDENCE_THRESHOLD = 0.30


def _bucket_label(pct: int) -> str:
    lower = (pct // BUCKET_SIZE) * BUCKET_SIZE
    upper = lower + BUCKET_SIZE - 1
    return f"{lower}-{upper}%"


def _bet_bucket_label(pct: float) -> str:
    lower = (int(pct) // BET_BUCKET_SIZE) * BET_BUCKET_SIZE
    upper = lower + BET_BUCKET_SIZE - 1
    return f"{lower}-{upper}%"


def _exacta_bucket_label(pct: float) -> str:
    lower = (int(pct) // EXACTA_BUCKET_SIZE) * EXACTA_BUCKET_SIZE
    upper = lower + EXACTA_BUCKET_SIZE - 1
    return f"{lower}-{upper}%"


def _iter_calibration_races(conn: sqlite3.Connection, lookback_days: int, model=None):
    """過去lookback_days日分の、結果が確定しているレースを1件ずつ再予想しながら返す共通処理。
    compute_confidence_calibration / compute_bet_confidence_calibration の両方から使う。

    model が渡されていれば、本番(export_today.py)と同じ predict_with_model()(ランク学習MLモデル)
    で再予想する。model が None の場合のみ、旧来のヒューリスティック(score_boat)にフォールバックする。
    確信度の実績値は「本番で実際に使っている予想ロジック」と揃っていて初めて意味を持つため、
    model があるなら必ずそちらを使うべき。

    yield: (boats[{"lane":.., "pct":..}], actual_order[boat_numberを着順順に並べたリスト],
            boat_dicts, scores_by_lane または None)
    """
    end = date.today()
    start = end - timedelta(days=lookback_days)

    races = conn.execute(
        """SELECT race_id, race_date, stadium_number, race_grade, wave_height_cm, wind_speed_m,
                  temperature_c, water_temperature_c, wind_direction
           FROM races WHERE race_date BETWEEN ? AND ?""",
        (start.isoformat(), end.isoformat()),
    ).fetchall()

    timeline_cache = {}

    for (race_id, race_date, stadium_number, race_grade, wave, wind, temperature_c, water_temperature_c,
         wind_direction) in races:
        entries = conn.execute(
            """SELECT e.boat_number, e.racer_registration_number, e.racer_class,
                      e.national_win_rate, e.national_2連率, e.local_win_rate, e.local_2連率,
                      e.motor_2連率, e.motor_3連率, e.boat_hull_2連率, e.average_start_timing,
                      e.flying_count, e.late_count,
                      p.exhibition_time, p.tilt_angle, p.weight_adjustment_kg,
                      p.start_timing_preview, p.start_course, r.arrival_order
               FROM entries e
               JOIN results r ON r.entry_id = e.entry_id
               LEFT JOIN previews p ON p.entry_id = e.entry_id
               WHERE e.race_id = ? ORDER BY e.boat_number""",
            (race_id,),
        ).fetchall()
        if len(entries) != 6 or any(row[-1] is None for row in entries):
            continue

        # 「そのレースより前の結果だけ」を使う(未来の結果が紛れ込むリークを防ぐ)。
        # この関数(_iter_calibration_races)は過去レースを再予想してA〜D判定や確信度バッジの
        # 実績データを作るためのもので、export_today.pyから毎回(30分おき)3回(単勝・2連単・
        # 3連単それぞれ)呼ばれる。以前はレース1件ごとに個別SQLクエリを投げていたため、
        # 90日分(数千〜数万レース)×3回で極端に遅くなっていた。場ごとに全履歴を1回だけ
        # 取得してタイムライン化し(build_course_stats_timeline)、以降は二分探索で高速に
        # レースごとの時点を引く(course_stats_as_of)ことで、正確さを保ったまま高速化する。
        if stadium_number not in timeline_cache:
            timeline_cache[stadium_number] = build_course_stats_timeline(conn, stadium_number)
        course_stats = course_stats_as_of(timeline_cache[stadium_number], before_date=race_date, before_race_id=race_id)

        exh_values = [row[13] for row in entries if row[13]]  # motor_3連率追加で列位置が1つずれた(12→13)
        avg_exh = sum(exh_values) / len(exh_values) if exh_values else None
        race_context = {"wave_height_cm": wave, "wind_speed_m": wind, "race_grade": race_grade,
                         "avg_exhibition_time": avg_exh,
                         "temperature_c": temperature_c, "water_temperature_c": water_temperature_c,
                         # 風向ベクトル用(本番のexport_today.pyと同じ特徴量にするため)
                         "wind_direction": wind_direction, "stadium_number": stadium_number}

        boat_dicts = []
        for (bn, reg_no, racer_class, nat, nat_2r, local, local_2r, motor_2r, motor_3r, hull_2r, avg_st,
             flying, late, exh, tilt_angle, weight_adj, start_timing_prev, start_course,
             arrival_order) in entries:
            d = {
                "boat_number": bn, "racer_class": racer_class,
                "national_win_rate": nat, "national_2連率": nat_2r,
                "local_win_rate": local, "local_2連率": local_2r,
                "motor_2連率": motor_2r, "motor_3連率": motor_3r, "boat_hull_2連率": hull_2r,
                "average_start_timing": avg_st,
                "flying_count": flying, "late_count": late,
                "exhibition_time": exh, "tilt_angle": tilt_angle,
                "weight_adjustment_kg": weight_adj,
                "start_timing_preview": start_timing_prev,
                "start_course": start_course,
            }
            if reg_no is not None:
                # そのレースの日付より前の結果だけを使う(build_features.pyと同じ、リーク防止)
                form = compute_racer_recent_form(conn, reg_no, before_date=race_date, before_race_id=race_id)
                if form:
                    d["racer_recent_avg_order"] = form["avg_arrival_order"]
                    d["racer_recent_win_rate"] = form["recent_win_rate"]
            if bn == 1 and reg_no is not None:
                nigashi = compute_racer_nigashi_rate(conn, reg_no, before_date=race_date, before_race_id=race_id)
                if nigashi:
                    d["nigashi_rate"] = nigashi["nigashi_rate"]
            boat_dicts.append((d, arrival_order))

        scores_by_lane = None
        if model is not None:
            scores = predict_with_model([d for d, _ in boat_dicts], course_stats, model, race_context)
            pcts = normalize_to_pct(scores, use_softmax=True)
            scores_by_lane = {d["boat_number"]: s for (d, _), s in zip(boat_dicts, scores)}
        else:
            scores = [score_boat(d, course_stats, race_context) for d, _ in boat_dicts]
            pcts = normalize_to_pct(scores, use_softmax=True)

        boats = [{"lane": d["boat_number"], "pct": pct} for (d, _), pct in zip(boat_dicts, pcts)]
        actual_order = [d["boat_number"] for (d, arrival) in
                         sorted(boat_dicts, key=lambda x: x[1])]

        yield boats, actual_order, [d for d, _ in boat_dicts], scores_by_lane


def compute_confidence_calibration(conn: sqlite3.Connection, lookback_days: int = 90, model=None) -> dict:
    """
    過去lookback_days日分の結果確定レースを、現在のロジック(modelがあればMLモデル)で再予想し、
    ◎の予想確率帯ごとの実際の的中率を集計する。
    戻り値: {"30-39%": {"hit_rate":0.55,"sample_size":18}, ...}
    """
    buckets = {}  # label -> [hits, total]

    for boats, actual_order, _boat_dicts, _scores_by_lane in _iter_calibration_races(conn, lookback_days, model):
        ranked = sorted(boats, key=lambda b: -b["pct"])
        top_boat = ranked[0]
        top_pct = top_boat["pct"]

        label = _bucket_label(top_pct)
        if label not in buckets:
            buckets[label] = [0, 0]
        buckets[label][1] += 1
        if actual_order and actual_order[0] == top_boat["lane"]:
            buckets[label][0] += 1

    return {
        label: {"hit_rate": hits / total if total else None, "sample_size": total}
        for label, (hits, total) in buckets.items()
    }


def compute_bet_confidence_calibration(conn: sqlite3.Connection, lookback_days: int = 90, model=None) -> dict:
    """
    過去lookback_days日分の結果確定レースを、現在のロジック(modelがあればMLモデル)で再予想し、
    推奨3連単(本命1点)の推定確率帯ごとに、実際にその組み合わせが的中していた割合を集計する。
    戻り値: {"10-14%": {"hit_rate":0.22,"sample_size":35}, ...}

    model があれば estimate_bets_ml()(ランク学習モデル1つのスコアによるPlackett-Luce計算)
    で3連単を推定する。無ければ旧来の estimate_bets()(1着確率の按分)にフォールバックする。
    """
    buckets = {}  # label -> [hits, total]

    for boats, actual_order, boat_dicts, scores_by_lane in _iter_calibration_races(conn, lookback_days, model):
        if scores_by_lane is not None:
            bets = estimate_bets_ml(boat_dicts, scores_by_lane, top_n=1)
        else:
            bets = estimate_bets(boats, top_n=1)
        if not bets:
            continue
        top_bet = bets[0]
        try:
            prob_val = float(top_bet["prob"].rstrip("%"))
        except (ValueError, AttributeError):
            continue

        label = _bet_bucket_label(prob_val)
        if label not in buckets:
            buckets[label] = [0, 0]
        buckets[label][1] += 1

        actual_combo = "-".join(str(n) for n in actual_order[:3])
        if top_bet["combo"] == actual_combo:
            buckets[label][0] += 1

    return {
        label: {"hit_rate": hits / total if total else None, "sample_size": total}
        for label, (hits, total) in buckets.items()
    }


def compute_exacta_confidence_calibration(conn: sqlite3.Connection, lookback_days: int = 90, model=None) -> dict:
    """
    過去lookback_days日分の結果確定レースを、現在のロジック(modelがあればMLモデル)で再予想し、
    推奨2連単(本命1点)の推定確率帯ごとに、実際にその組み合わせが的中していた割合を集計する。
    戻り値: {"15-19%": {"hit_rate":0.35,"sample_size":40}, ...}

    model があれば estimate_exacta_bets_ml()(ランク学習モデルのスコアによるPlackett-Luce計算)
    で推定する。無ければ旧来の estimate_exacta_bets()(1着確率の按分)にフォールバックする。
    """
    buckets = {}  # label -> [hits, total]

    for boats, actual_order, boat_dicts, scores_by_lane in _iter_calibration_races(conn, lookback_days, model):
        if scores_by_lane is not None:
            bets = estimate_exacta_bets_ml(boat_dicts, scores_by_lane, top_n=1)
        else:
            bets = estimate_exacta_bets(boats, top_n=1)
        if not bets:
            continue
        top_bet = bets[0]
        try:
            prob_val = float(top_bet["prob"].rstrip("%"))
        except (ValueError, AttributeError):
            continue

        label = _exacta_bucket_label(prob_val)
        if label not in buckets:
            buckets[label] = [0, 0]
        buckets[label][1] += 1

        actual_combo = "-".join(str(n) for n in actual_order[:2])
        if top_bet["combo"] == actual_combo:
            buckets[label][0] += 1

    return {
        label: {"hit_rate": hits / total if total else None, "sample_size": total}
        for label, (hits, total) in buckets.items()
    }


def lookup_confidence(calibration: dict, top_pick_pct: int) -> dict:
    """今日の予想の◎確率から、対応するバケットの実績を引いて信頼度を判定する"""
    label = _bucket_label(top_pick_pct)
    stat = calibration.get(label)
    if not stat or stat["sample_size"] < MIN_SAMPLE_FOR_STAR:
        return {"bucket": label, "hit_rate": stat["hit_rate"] if stat else None,
                "sample_size": stat["sample_size"] if stat else 0, "is_confident": False}
    return {
        "bucket": label,
        "hit_rate": stat["hit_rate"],
        "sample_size": stat["sample_size"],
        "is_confident": stat["hit_rate"] >= CONFIDENCE_THRESHOLD,
    }


def lookup_bet_confidence(calibration: dict, top_bet_prob_pct: float) -> dict:
    """今日の推奨3連単(本命)の推定確率から、対応するバケットの実績を引いて信頼度を判定する"""
    label = _bet_bucket_label(top_bet_prob_pct)
    stat = calibration.get(label)
    if not stat or stat["sample_size"] < MIN_SAMPLE_FOR_BET_STAR:
        return {"bucket": label, "hit_rate": stat["hit_rate"] if stat else None,
                "sample_size": stat["sample_size"] if stat else 0, "is_confident": False}
    return {
        "bucket": label,
        "hit_rate": stat["hit_rate"],
        "sample_size": stat["sample_size"],
        "is_confident": stat["hit_rate"] >= BET_CONFIDENCE_THRESHOLD,
    }


def lookup_exacta_confidence(calibration: dict, top_exacta_prob_pct: float) -> dict:
    """今日の推奨2連単(本命)の推定確率から、対応するバケットの実績を引いて信頼度を判定する"""
    label = _exacta_bucket_label(top_exacta_prob_pct)
    stat = calibration.get(label)
    if not stat or stat["sample_size"] < MIN_SAMPLE_FOR_EXACTA_STAR:
        return {"bucket": label, "hit_rate": stat["hit_rate"] if stat else None,
                "sample_size": stat["sample_size"] if stat else 0, "is_confident": False}
    return {
        "bucket": label,
        "hit_rate": stat["hit_rate"],
        "sample_size": stat["sample_size"],
        "is_confident": stat["hit_rate"] >= EXACTA_CONFIDENCE_THRESHOLD,
    }


# ---- レース単位の信頼度ティア(A/B/C/D) ----
# 「このレース自体、予想が当てやすいか」を事前に判定し、Dは見送りの目安にする。
# 単勝・2連単・3連単、それぞれの実績データ(予測確率帯ごとの過去の的中率)で個別に判定し、
# 一番厳しい(悪い)ものを採用する。「単勝は堅いが2着・3着が大混戦」のようなレースを
# 単勝だけで見た判定(=★自信ありバッジと同じ情報)にせず、正しくC/D寄りに倒すため。
# 「勘」や手作りの閾値ではなく、実際に的中率を最優先する方針に沿って、
# 「過去、この確率帯だった時に本当にどれくらい当たっていたか」を軸に判定する。

# 各軸のA/B/C基準は、固定値を手で決め打ちするのをやめ、実際のcalibrationデータ(その軸の
# 各予測確率帯の実績的中率)の加重(サンプル数)パーセンタイルから動的に算出する
# (_dynamic_thresholds参照)。手作業で決め打ちした固定値だと、2連単・3連単のように
# 実現しうる的中率の範囲が狭い軸で「Aが理論上ほぼ出ない」「逆に緩すぎる」といった
# 事故が起きやすかったため(実際に何度か発生した)。
# 以下は、calibrationデータがまだ薄くて動的算出できない場合だけに使うフォールバック値。
RACE_TIER_WIN_THRESHOLDS_DEFAULT = [
    ("A", 0.60),
    ("B", 0.45),
    ("C", 0.30),
]
RACE_TIER_EXACTA_THRESHOLDS_DEFAULT = [
    ("A", 0.35),
    ("B", 0.25),
    ("C", 0.15),
]
RACE_TIER_BET_THRESHOLDS_DEFAULT = [
    ("A", 0.15),
    ("B", 0.10),
    ("C", 0.05),
]
# 動的算出に使うパーセンタイル(サンプル数で加重)。上位25%をA、中央値をB、下位25%をCの基準にする。
RACE_TIER_PERCENTILES = {"A": 0.75, "B": 0.50, "C": 0.25}
# 動的算出には、信頼できるバケット(サンプル数RACE_TIER_MIN_SAMPLE以上)が最低これだけ必要
RACE_TIER_MIN_BUCKETS_FOR_DYNAMIC = 3

RACE_TIER_MIN_SAMPLE = 20  # これ未満のサンプルしかないバケットは実績を信頼せず、その軸の判定はスキップする

# 実績データが少ない(まだ判定できない)場合の暫定フォールバック(単勝軸のみ)で使う
# gap(1位・2位の予測確率差)の基準点。classify_race_tier内でfallback_anchorsとして直接使用。
# 1位と2位の確率差が8pt以上ならC境界、20pt以上ならB境界相当(A相当は暫定判定では出さない)。
# 実績が溜まればcalibrationベースの本判定に置き換わる。

# 荒れ水面(波高・風速がこの値以上)は、判定に関わらず1段階格下げする
# (score_boat()の「荒れ水面だと1号艇が不利になりやすい」というロジックと同じ考え方)。
ROUGH_WATER_WAVE_CM = 3
ROUGH_WATER_WIND_MS = 5

# 混戦度(6艇の予測確率分布のエントロピー、0〜1。0=1艇に集中、1=均等/大混戦)が
# 一定以上なら1段階格下げする。calibration(予測確率帯ごとの実績的中率)は
# 「1位の確率が何%だったか」しか見ていないので、例えば「1位45%・2位40%・3位10%」と
# 「1位45%・2位20%・3位15%・4位10%・5位6%・6位4%」のように、1位の確率は同じでも
# 2位以下の割れ方が全然違うレースを区別できていなかった。エントロピーはこの「1位以外の
# 散らばり方」まで含めて1つの数値に集約できるため、calibrationの判定を補う形で使う。
#
# 当初は固定値0.85にしていたが、実データで検証したところ全レースの約45%がこの基準で
# 格下げされてしまっており(しかもD判定の9割以上がこの格下げ由来)、「上位25%をA」という
# スコア閾値の計算(_real_combined_score_distribution等)がこの格下げを一切考慮せずに
# 行われていたため、Aの出現率が想定よりかなり下がってしまっていた。
# そのため固定値をやめ、単勝・2連単・3連単の閾値と同じ考え方(実データのパーセンタイル)で
# 動的に算出する。下記RACE_ENTROPY_DOWNGRADE_PERCENTILEが「混戦度が特に高い上位何割を
# 格下げ対象にするか」の目安(既定0.85 = 上位15%が目安。これも実績を見て調整してよい)。
RACE_ENTROPY_DOWNGRADE_PERCENTILE = 0.85
RACE_ENTROPY_DOWNGRADE_THRESHOLD_DEFAULT = 0.85  # 実データが足りない場合のフォールバック固定値
RACE_ENTROPY_MIN_SAMPLES_FOR_DYNAMIC = 100  # これ未満しかrace_entropyの記録が無ければフォールバック

_TIER_ORDER = ["A", "B", "C", "D"]

# 単勝・2連単・3連単それぞれの軸の重み(重み付き平均のウェイト)。
# 3連単は実際に購入する対象(推奨3連単)なので、他の2軸よりやや重めに配分している。
RACE_TIER_WEIGHTS = {"win": 0.3, "exacta": 0.3, "bet": 0.4}

# 下限ルール: 加重平均で他の軸に助けられても、いずれかの軸の実績的中率がここまで低ければ
# 「ほぼ運任せと変わらない」とみなし、他がどれだけ強くても問答無用でDにする。
# Dを「見送りの目安」として厳格に保つための安全弁(比較として、6艇均等なら単勝16.7%、
# 2連単は30通りで3.3%、3連単は120通りで0.83%が完全にランダムな場合の的中率)。
RACE_TIER_FLOOR = {"win": 0.20, "exacta": 0.05, "bet": 0.02}


def _downgrade_tier(tier: str) -> str:
    idx = _TIER_ORDER.index(tier)
    return _TIER_ORDER[min(idx + 1, len(_TIER_ORDER) - 1)]


def _weighted_percentile(pairs: list, q: float) -> float:
    """(値, 重み)の組のリストから、重み付きのqパーセンタイル値を返す。
    重みにはバケットのサンプル数を使う(サンプルが多いバケットほど、その的中率の
    信頼度が高いとみなして、パーセンタイル計算に強く反映させるため)。"""
    pairs = sorted(pairs, key=lambda p: p[0])
    total = sum(w for _, w in pairs)
    if total <= 0:
        return pairs[0][0] if pairs else 0.0
    target = q * total
    cum = 0.0
    for value, weight in pairs:
        cum += weight
        if cum >= target:
            return value
    return pairs[-1][0]


def _filtered_pairs(calibration: dict) -> list:
    """calibrationから、サンプル数が十分な(値, サンプル数)の組だけを取り出す。
    _dynamic_thresholds()と_simulate_combined_score_cutoffs()の両方から使う共通処理。"""
    return [
        (stat["hit_rate"], stat["sample_size"])
        for stat in calibration.values()
        if stat.get("hit_rate") is not None and stat.get("sample_size", 0) >= RACE_TIER_MIN_SAMPLE
    ]


def _dynamic_thresholds(calibration: dict, default: list) -> list:
    """calibration(予測確率帯ごとの実績的中率)から、A/B/Cの基準を動的に算出する。
    固定値を手で決め打ちすると、2連単・3連単のように実現しうる的中率の範囲が軸ごとに
    大きく違う場合に「Aが理論上ほぼ出ない」「逆に緩すぎる」事故が起きやすいため、
    実際の分布の上位25%(A)・中央値(B)・下位25%(C)を毎回そのデータから計算し直す。
    信頼できるバケットが少なすぎる場合は、defaultで渡された固定値にフォールバックする。
    """
    pairs = _filtered_pairs(calibration)
    if len(pairs) < RACE_TIER_MIN_BUCKETS_FOR_DYNAMIC:
        return default

    a = _weighted_percentile(pairs, RACE_TIER_PERCENTILES["A"])
    b = _weighted_percentile(pairs, RACE_TIER_PERCENTILES["B"])
    c = _weighted_percentile(pairs, RACE_TIER_PERCENTILES["C"])
    if not (a > b > c):  # 分布が偏っていてパーセンタイルが潰れた場合は固定値に退避する
        return default
    return [("A", a), ("B", b), ("C", c)]


RACE_TIER_MIN_RACES_FOR_REAL_DISTRIBUTION = 30  # これ未満しか実レースが集まらなければ全列挙方式に頼る


def _real_combined_score_distribution(conn: sqlite3.Connection, lookback_days: int, model,
                                       calibration: dict, exacta_calibration: dict, bet_calibration: dict,
                                       win_thresholds: list, exacta_thresholds: list,
                                       bet_thresholds: list) -> list:
    """
    過去lookback_days日分の実レース1件1件について、実際に単勝・2連単・3連単の予測確率を
    計算し、それぞれの軸の実績的中率(calibration)から連続スコアに変換して合成する。
    単勝・2連単・3連単は同じレース・同じ艇の予測から計算されるため互いに相関しており、
    (「単勝が堅いレースは2連単・3連単も堅い傾向がある」等)、_simulate_combined_score_cutoffs()
    のように各軸が独立であるかのように全組み合わせを仮定すると、実際より中間(B・C)に
    寄った分布を想定してしまい、本番の判定はA・Dの両端に偏りやすくなる
    (実際にA3割・D3割、B・Cが2割ずつ、という偏りが観測された)。
    実レースの組み合わせをそのまま使うことで、この相関を正しく反映する。

    戻り値: 各レースの合成後スコアのリスト(1レース=1個、同じ重みで扱う)。
    """
    win_anchors = _anchors_from_thresholds(win_thresholds)
    exacta_anchors = _anchors_from_thresholds(exacta_thresholds)
    bet_anchors = _anchors_from_thresholds(bet_thresholds)

    scores = []
    for boats, _actual_order, boat_dicts, scores_by_lane in _iter_calibration_races(conn, lookback_days, model):
        ranked = sorted(boats, key=lambda b: -b["pct"])
        top1_pct = ranked[0]["pct"]

        win_stat = calibration.get(_bucket_label(int(top1_pct)))
        if not win_stat or win_stat["sample_size"] < RACE_TIER_MIN_SAMPLE or win_stat["hit_rate"] is None:
            continue  # 単勝軸すら判定できないレースは母集団から除く(本番の判定基準と揃えるため)
        weighted_sum = _continuous_score(win_stat["hit_rate"], win_anchors) * RACE_TIER_WEIGHTS["win"]
        weight_total = RACE_TIER_WEIGHTS["win"]

        if scores_by_lane is not None:
            exacta_bets = estimate_exacta_bets_ml(boat_dicts, scores_by_lane, top_n=1)
            top_bets = estimate_bets_ml(boat_dicts, scores_by_lane, top_n=1)
        else:
            exacta_bets = estimate_exacta_bets(boats, top_n=1)
            top_bets = estimate_bets(boats, top_n=1)

        if exacta_bets:
            try:
                exacta_pct = float(exacta_bets[0]["prob"].rstrip("%"))
            except (ValueError, AttributeError):
                exacta_pct = None
            if exacta_pct is not None:
                exacta_stat = exacta_calibration.get(_exacta_bucket_label(exacta_pct))
                if exacta_stat and exacta_stat["sample_size"] >= RACE_TIER_MIN_SAMPLE and exacta_stat["hit_rate"] is not None:
                    weighted_sum += _continuous_score(exacta_stat["hit_rate"], exacta_anchors) * RACE_TIER_WEIGHTS["exacta"]
                    weight_total += RACE_TIER_WEIGHTS["exacta"]

        if top_bets:
            try:
                bet_pct = float(top_bets[0]["prob"].rstrip("%"))
            except (ValueError, AttributeError):
                bet_pct = None
            if bet_pct is not None:
                bet_stat = bet_calibration.get(_bet_bucket_label(bet_pct))
                if bet_stat and bet_stat["sample_size"] >= RACE_TIER_MIN_SAMPLE and bet_stat["hit_rate"] is not None:
                    weighted_sum += _continuous_score(bet_stat["hit_rate"], bet_anchors) * RACE_TIER_WEIGHTS["bet"]
                    weight_total += RACE_TIER_WEIGHTS["bet"]

        scores.append(weighted_sum / weight_total if weight_total else 1.0)

    return scores


def _percentiles_from_scores(scores: list) -> tuple:
    """スコアのリスト(各レース1件、等しい重み)から75/50/25%点を求める。
    同点が多くA/B/C境界が潰れた場合は固定値(3.5, 2.5, 1.5)に退避する。"""
    if not scores:
        return (3.5, 2.5, 1.5)
    pairs = [(s, 1.0) for s in scores]
    a = _weighted_percentile(pairs, RACE_TIER_PERCENTILES["A"])
    b = _weighted_percentile(pairs, RACE_TIER_PERCENTILES["B"])
    c = _weighted_percentile(pairs, RACE_TIER_PERCENTILES["C"])
    if not (a > b > c):
        return (3.5, 2.5, 1.5)
    return (a, b, c)


def _simulate_combined_score_cutoffs(win_pairs: list, exacta_pairs: list, bet_pairs: list,
                                      win_thresholds: list, exacta_thresholds: list,
                                      bet_thresholds: list) -> tuple:
    """
    単勝・2連単・3連単それぞれの軸のスコア分布から、RACE_TIER_WEIGHTSで加重平均した
    「合成後スコア」が実際にどんな分布になるかを、各軸のバケットの組み合わせを
    全列挙して厳密に計算し、その分布の75%点・50%点・25%点を返す
    (最終ティアのA/B/C境界に使う)。バケット数は各軸せいぜい数個〜十数個程度なので、
    全組み合わせ(数十〜数百通り)を列挙しても計算コストは無視できる。

    各軸を単独で見て「上位25%」を基準にしても、3軸を独立に組み合わせた後では
    「3つとも同時に上位25%」という、ずっと狭い(理論上25%×25%×25%に近い)条件に
    なってしまい、Aがほとんど出ない事故が起きていた。合成した後の実際の分布から
    改めて75/50/25%点を取り直すことで、「合成後スコアの上位25%が本当にA」という
    状態に補正する。
    """
    axes = []
    if win_pairs:
        axes.append(("win", win_pairs, _anchors_from_thresholds(win_thresholds)))
    if exacta_pairs:
        axes.append(("exacta", exacta_pairs, _anchors_from_thresholds(exacta_thresholds)))
    if bet_pairs:
        axes.append(("bet", bet_pairs, _anchors_from_thresholds(bet_thresholds)))
    if not axes:
        return (3.5, 2.5, 1.5)  # データが無ければ元の固定値に頼るしかない

    # 各軸を「(スコア, 発生確率)」のリストに変換する(発生確率はサンプル数で加重した割合)
    axis_score_probs = []
    for name, pairs, anchors in axes:
        total_w = sum(w for _, w in pairs)
        axis_score_probs.append((
            name,
            [(_continuous_score(hr, anchors), w / total_w) for hr, w in pairs],
        ))

    weight_total_all = sum(RACE_TIER_WEIGHTS[name] for name, _ in axis_score_probs)

    # 全軸の組み合わせを全列挙し、それぞれの合成後スコアと同時確率を求める
    results = []  # (合成後スコア, 同時確率)
    names = [name for name, _ in axis_score_probs]
    choices_per_axis = [sp for _, sp in axis_score_probs]
    for combo in itertools.product(*choices_per_axis):
        combined_score = sum(
            combo[i][0] * RACE_TIER_WEIGHTS[names[i]] for i in range(len(names))
        ) / weight_total_all
        joint_prob = 1.0
        for _, p in combo:
            joint_prob *= p
        results.append((combined_score, joint_prob))

    a = _weighted_percentile(results, RACE_TIER_PERCENTILES["A"])
    b = _weighted_percentile(results, RACE_TIER_PERCENTILES["B"])
    c = _weighted_percentile(results, RACE_TIER_PERCENTILES["C"])
    if not (a > b > c):  # シミュレーション結果に同点(プラトー)が出た場合は固定値に退避する
        return (3.5, 2.5, 1.5)
    return (a, b, c)


def _dynamic_entropy_threshold(conn: sqlite3.Connection, lookback_days: int) -> float:
    """
    過去lookback_days日分のprediction_log.race_entropyの実データから、混戦度格下げの
    閾値を動的に算出する(RACE_ENTROPY_DOWNGRADE_PERCENTILEパーセンタイル値)。
    固定値0.85にしていた際、実データで検証したところ全レースの約45%がこの基準で
    格下げされてしまい、「上位25%をA」というスコア閾値の計算がこの格下げを考慮して
    いなかったため、Aの出現率が想定よりかなり下がってしまっていた。実データの分布から
    「本当に混戦度が高い一部のレースだけ」を対象にするよう、他の閾値と同じ考え方で算出する。
    データが少なすぎる場合はRACE_ENTROPY_DOWNGRADE_THRESHOLD_DEFAULTにフォールバックする。
    """
    cutoff_date = (date.today() - timedelta(days=lookback_days)).isoformat()
    rows = conn.execute(
        """SELECT pl.race_entropy FROM prediction_log pl JOIN races r ON r.race_id = pl.race_id
           WHERE pl.race_entropy IS NOT NULL AND r.race_date >= ?""",
        (cutoff_date,),
    ).fetchall()
    values = [row[0] for row in rows if row[0] is not None]
    if len(values) < RACE_ENTROPY_MIN_SAMPLES_FOR_DYNAMIC:
        return RACE_ENTROPY_DOWNGRADE_THRESHOLD_DEFAULT
    pairs = [(v, 1.0) for v in values]
    return _weighted_percentile(pairs, RACE_ENTROPY_DOWNGRADE_PERCENTILE)


def get_daily_tier_thresholds(calibration: dict, exacta_calibration: dict, bet_calibration: dict,
                               cache_path: str, today_str: str,
                               conn: sqlite3.Connection = None, model=None, lookback_days: int = 90) -> dict:
    """
    単勝・2連単・3連単それぞれの動的閾値を、1日1回だけ計算してcache_path(JSONファイル)に
    保存し、同じ日のうちは再計算せず使い回す。

    理由: classify_race_tier()を呼び出すたびに(=update-data.ymlが30分おきに実行されるたびに)
    _dynamic_thresholds()を計算し直すと、
      1. 同じ強さのレースでも実行タイミングによって判定がブレる
      2. モデル全体の実力が変わっても、パーセンタイル方式だと機械的に常に同じ割合でDが
         出続けてしまう(絶対評価ではなく、その時点の分布内での相対評価になってしまう)
    という問題がある。日付が変わるまで固定することで、少なくとも「今日1日の判定基準は
    一貫している」状態を保証する(2の問題は残るが、下限ルール(RACE_TIER_FLOOR)が
    絶対的な安全弁として機能しているため、実用上はカバーできている)。

    合成後スコア(score_cutoffs)は、connとmodelが渡されていれば実レース
    (_real_combined_score_distribution、単勝・2連単・3連単の相関を正しく反映する)から、
    渡されていなければ各軸が独立であると仮定した全組み合わせ列挙(_simulate_combined_score_cutoffs、
    やや不正確だが実レースデータが要らない簡易版)から算出する。

    cache_pathはgit管理下に置き、呼び出し側(export_today.py)でcommitすることを想定している
    (GitHub Actionsのランナーは実行のたびに使い捨てなので、commitしないと次の実行に引き継がれない)。
    """
    cached = None
    path = Path(cache_path)
    if path.exists():
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            cached = None

    if cached and cached.get("computed_date") == today_str:
        return {
            "win": [tuple(x) for x in cached["win"]],
            "exacta": [tuple(x) for x in cached["exacta"]],
            "bet": [tuple(x) for x in cached["bet"]],
            "score_cutoffs": tuple(cached["score_cutoffs"]),
            "entropy_threshold": cached.get("entropy_threshold", RACE_ENTROPY_DOWNGRADE_THRESHOLD_DEFAULT),
        }

    win_thresholds = _dynamic_thresholds(calibration, RACE_TIER_WIN_THRESHOLDS_DEFAULT)
    exacta_thresholds = _dynamic_thresholds(exacta_calibration, RACE_TIER_EXACTA_THRESHOLDS_DEFAULT)
    bet_thresholds = _dynamic_thresholds(bet_calibration, RACE_TIER_BET_THRESHOLDS_DEFAULT)

    score_cutoffs = None
    if conn is not None:
        real_scores = _real_combined_score_distribution(
            conn, lookback_days, model, calibration, exacta_calibration, bet_calibration,
            win_thresholds, exacta_thresholds, bet_thresholds,
        )
        if len(real_scores) >= RACE_TIER_MIN_RACES_FOR_REAL_DISTRIBUTION:
            score_cutoffs = _percentiles_from_scores(real_scores)

    if score_cutoffs is None:  # 実レースが少なすぎる、またはconnが渡されなかった場合のフォールバック
        score_cutoffs = _simulate_combined_score_cutoffs(
            _filtered_pairs(calibration), _filtered_pairs(exacta_calibration), _filtered_pairs(bet_calibration),
            win_thresholds, exacta_thresholds, bet_thresholds,
        )

    entropy_threshold = _dynamic_entropy_threshold(conn, lookback_days) if conn is not None \
        else RACE_ENTROPY_DOWNGRADE_THRESHOLD_DEFAULT

    thresholds = {
        "win": win_thresholds,
        "exacta": exacta_thresholds,
        "bet": bet_thresholds,
        "score_cutoffs": score_cutoffs,
        "entropy_threshold": entropy_threshold,
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"computed_date": today_str, **thresholds}, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    except OSError:
        pass  # 保存できなくても、その回の判定自体は続行して問題ない
    return thresholds


def _continuous_score(value: float, anchors: list) -> float:
    """
    (基準値, スコア)の組(昇順)を区分線形で補間し、valueに対応する連続的なスコアを返す。
    例えば単勝の実績的中率が「Aの基準(60%)をギリギリ超えた61%」なのか
    「90%と余裕で超えている」のかで、スコアに差を付けるために使う。
    これをやらずに先にA/B/C/Dの4段階へ丸めてから平均すると、結局
    「自信ありバッジが何個点灯しているか」を数えているのとほぼ同じになってしまうため。
    range外は両端の値でクリップする。
    """
    if value <= anchors[0][0]:
        return anchors[0][1]
    if value >= anchors[-1][0]:
        return anchors[-1][1]
    for (x0, y0), (x1, y1) in zip(anchors, anchors[1:]):
        if x0 <= value <= x1:
            if x1 == x0:
                return y1
            frac = (value - x0) / (x1 - x0)
            return y0 + frac * (y1 - y0)
    return anchors[-1][1]  # 到達しないはずだが念のため


def _classify_by_calibration(calibration: dict, pct: float, thresholds: list,
                              bucket_fn=_bucket_label) -> Optional[dict]:
    """calibration(予測確率帯ごとの実績的中率)から、指定した閾値でA〜Dを判定する
    (人が読む理由テキスト用。最終ティアの計算自体は連続スコアの方を使う)。
    サンプル不足で判定できなければNoneを返す(呼び出し側でフォールバックに回す)。"""
    label = bucket_fn(pct)
    stat = calibration.get(label)
    if not stat or stat["sample_size"] < RACE_TIER_MIN_SAMPLE or stat["hit_rate"] is None:
        return None
    tier = "D"
    for t, threshold in thresholds:
        if stat["hit_rate"] >= threshold:
            tier = t
            break
    return {"tier": tier, "label": label, "hit_rate": stat["hit_rate"], "sample_size": stat["sample_size"]}


def _anchors_from_thresholds(thresholds: list, max_score: float = 4.0) -> list:
    """[("A",a),("B",b),("C",c)]の閾値リストから、_continuous_score用の
    (基準値, スコア)アンカー列を作る。D=1点を原点(0)に置き、C→2点、B→3点、A→max_scoreとする。"""
    by_tier = dict(thresholds)
    scores = {"C": 2.0, "B": 3.0, "A": max_score}
    anchors = [(0.0, 1.0)]
    for t in ("C", "B", "A"):
        if t in by_tier:
            anchors.append((by_tier[t], scores[t]))
    return anchors


def _score_to_tier(score: float, cutoffs: tuple = (3.5, 2.5, 1.5)) -> str:
    a_cut, b_cut, c_cut = cutoffs
    if score >= a_cut:
        return "A"
    if score >= b_cut:
        return "B"
    if score >= c_cut:
        return "C"
    return "D"


def compute_race_entropy(pcts: list) -> Optional[float]:
    """
    6艇の予測確率(0〜100の整数、合計100)から、正規化シャノンエントロピーを計算する。
    0(1艇に確率が集中=読みやすい)〜1(6艇均等=大混戦)の範囲になる。
    pctsが空、または合計が0の場合はNoneを返す。
    """
    if not pcts:
        return None
    total = sum(pcts)
    if total <= 0:
        return None
    probs = [p / total for p in pcts if p > 0]
    if len(probs) <= 1:
        return 0.0
    entropy = -sum(p * math.log(p) for p in probs)
    max_entropy = math.log(len(pcts))  # 艇数(通常6)が均等だった場合の最大エントロピー
    return entropy / max_entropy if max_entropy > 0 else 0.0


def classify_race_tier(calibration: dict, top1_pct: float, second_pct: float = None,
                        wave_height_cm: float = None, wind_speed_m: float = None,
                        exacta_calibration: dict = None, top_exacta_prob_pct: float = None,
                        bet_calibration: dict = None, top_bet_prob_pct: float = None,
                        win_thresholds: list = None, exacta_thresholds: list = None,
                        bet_thresholds: list = None, score_cutoffs: tuple = None,
                        race_entropy: float = None, entropy_threshold: float = None) -> dict:
    """
    レース単位の信頼度をA(高信頼度)〜D(荒れ要素が強い/見送り)で判定する。

    単勝・2連単・3連単、それぞれの実績的中率を(A/B/C/Dの4段階に丸めるのではなく)
    _continuous_score()で連続的なスコア(1〜4点)に変換してから、RACE_TIER_WEIGHTSで
    重み付き平均を取り、最後に1回だけ最終ティアへ丸める。
    先に4段階へ丸めてから平均すると、結局「自信ありバッジが何個点灯しているか」を
    数えているのとほぼ同じになってしまう(「ギリギリ基準超え」も「大幅に基準超え」も
    同じ点数になるため)ので、それを避けるために連続スコアのまま合成している。

    ただし、加重平均だけだと「1つの軸がほぼ運任せレベルまで弱くても、他の軸が
    強ければDを回避できてしまう」ため、Dを「見送りの目安」として厳格に保つ安全弁として、
    いずれかの軸の実績的中率がRACE_TIER_FLOORを下回っていれば、平均計算を待たず
    問答無用でDにする(下限ルール)。

    単勝は実績データが不十分な場合、1位・2位の予測確率差で暫定判定する(2連単・3連単は
    暫定判定を持たず、単にその軸を平均から除外する。下限ルールも実績データがある軸にしか
    適用されない)。
    荒れ水面(波・風がROUGH_WATER_*以上)なら1段階格下げする。
    race_entropy(6艇の予測確率分布のエントロピー、compute_race_entropy()参照)が
    entropy_threshold以上(大混戦)なら、さらに1段階格下げする
    (calibrationは「1位の確率が何%か」しか見ないため、1位の確率が同じでも
    2位以下の割れ方が全然違うレースを区別できていなかった分を補う)。
    entropy_thresholdを渡さなければRACE_ENTROPY_DOWNGRADE_THRESHOLD_DEFAULT(固定値)を使う。
    export_today.py側では、get_daily_tier_thresholds()で実データのパーセンタイルから
    1日1回算出した値を渡す運用を想定している(固定値のままだと、全レースの半分近くが
    格下げされるほど頻度が合っていなかったことが実データで判明したため)。

    win_thresholds/exacta_thresholds/bet_thresholds を渡した場合はそれを使い、
    渡さなければ呼び出しごとにcalibrationから動的算出する。
    score_cutoffs(A/B/C境界の合成後スコア値、3点のタプル)を渡した場合は、固定の
    (3.5, 2.5, 1.5)ではなくそれを使う。各軸を単独で「上位25%」に基準を置いても、
    3軸を加重平均した後では「3つとも同時に上位25%」という遥かに狭い条件になってしまい
    Aがほとんど出ない問題があったため、get_daily_tier_thresholds()で合成後スコアの
    実際の分布をシミュレーションして75/50/25%点を求め、それをここに渡す運用を想定している。
    export_today.py側では、30分おきの実行のたびに閾値が微妙に動いて同じ強さのレースの
    判定がブレたり、モデル全体の実力が変わっても機械的に同じ割合でDが出続けてしまう
    (絶対評価ではなく相対評価になってしまう)ことを避けるため、get_daily_tier_thresholds()
    で1日1回だけ計算した値をここに渡す運用を想定している。

    戻り値: {"tier": "A", "reason": "...", "basis": "calibration" or "fallback"}
    """
    if win_thresholds is None:
        win_thresholds = _dynamic_thresholds(calibration, RACE_TIER_WIN_THRESHOLDS_DEFAULT)
    if exacta_thresholds is None:
        exacta_thresholds = _dynamic_thresholds(exacta_calibration, RACE_TIER_EXACTA_THRESHOLDS_DEFAULT) \
            if exacta_calibration is not None else RACE_TIER_EXACTA_THRESHOLDS_DEFAULT
    if bet_thresholds is None:
        bet_thresholds = _dynamic_thresholds(bet_calibration, RACE_TIER_BET_THRESHOLDS_DEFAULT) \
            if bet_calibration is not None else RACE_TIER_BET_THRESHOLDS_DEFAULT

    floor_triggered = False
    win_result = _classify_by_calibration(calibration, top1_pct, win_thresholds)
    if win_result:
        win_score = _continuous_score(win_result["hit_rate"], _anchors_from_thresholds(win_thresholds))
        reasons = [f"単勝{win_result['label']}帯の実績的中率{win_result['hit_rate']:.1%}(n={win_result['sample_size']})"]
        basis = "calibration"
        if win_result["hit_rate"] < RACE_TIER_FLOOR["win"]:
            floor_triggered = True
    else:
        gap = (top1_pct - second_pct) if second_pct is not None else 0
        # フォールバックはA相当を出さない(実績データに基づかない暫定判定のため上限3点=B相当まで)
        fallback_anchors = [(0.0, 1.0), (8.0, 2.0), (20.0, 3.0)]  # gap=8pt→C境界、20pt→B境界
        win_score = _continuous_score(gap, fallback_anchors)
        reasons = [f"単勝の実績データ不足のため暫定判定: 1位-2位の確率差{gap:.0f}pt"]
        basis = "fallback"

    weighted_sum = win_score * RACE_TIER_WEIGHTS["win"]
    weight_total = RACE_TIER_WEIGHTS["win"]

    exacta_result = None  # 下の「Aの下支え条件」チェックで未評価時にNameErrorにならないよう初期化
    bet_result = None
    if exacta_calibration is not None and top_exacta_prob_pct is not None:
        exacta_result = _classify_by_calibration(exacta_calibration, top_exacta_prob_pct,
                                                   exacta_thresholds, bucket_fn=_exacta_bucket_label)
        if exacta_result:
            exacta_score = _continuous_score(exacta_result["hit_rate"],
                                              _anchors_from_thresholds(exacta_thresholds))
            weighted_sum += exacta_score * RACE_TIER_WEIGHTS["exacta"]
            weight_total += RACE_TIER_WEIGHTS["exacta"]
            reasons.append(f"2連単{exacta_result['label']}帯の実績的中率{exacta_result['hit_rate']:.1%}"
                            f"(n={exacta_result['sample_size']})")
            if exacta_result["hit_rate"] < RACE_TIER_FLOOR["exacta"]:
                floor_triggered = True

    if bet_calibration is not None and top_bet_prob_pct is not None:
        bet_result = _classify_by_calibration(bet_calibration, top_bet_prob_pct,
                                               bet_thresholds, bucket_fn=_bet_bucket_label)
        if bet_result:
            bet_score = _continuous_score(bet_result["hit_rate"],
                                           _anchors_from_thresholds(bet_thresholds))
            weighted_sum += bet_score * RACE_TIER_WEIGHTS["bet"]
            weight_total += RACE_TIER_WEIGHTS["bet"]
            reasons.append(f"3連単{bet_result['label']}帯の実績的中率{bet_result['hit_rate']:.1%}"
                            f"(n={bet_result['sample_size']})")
            if bet_result["hit_rate"] < RACE_TIER_FLOOR["bet"]:
                floor_triggered = True

    avg_score = weighted_sum / weight_total if weight_total else win_score
    tier = _score_to_tier(avg_score, cutoffs=score_cutoffs or (3.5, 2.5, 1.5))

    reason = " / ".join(reasons)

    if floor_triggered and tier != "D":
        tier = "D"
        reason += " / いずれかの軸がほぼ運任せレベル(下限ルール)のためD"

    rough_water = (wave_height_cm is not None and wave_height_cm >= ROUGH_WATER_WAVE_CM) or \
                  (wind_speed_m is not None and wind_speed_m >= ROUGH_WATER_WIND_MS)
    if rough_water and tier != "D":
        tier = _downgrade_tier(tier)
        reason += " / 荒れ水面のため1段階格下げ"

    effective_entropy_threshold = entropy_threshold if entropy_threshold is not None \
        else RACE_ENTROPY_DOWNGRADE_THRESHOLD_DEFAULT
    if race_entropy is not None and race_entropy >= effective_entropy_threshold and tier != "D":
        tier = _downgrade_tier(tier)
        reason += f" / 混戦度が高いため1段階格下げ(エントロピー{race_entropy:.2f}、閾値{effective_entropy_threshold:.2f})"

    # Aは「その時点の分布の中での相対的な上位」でしかないため(パーセンタイル方式の構造上、
    # モデル全体の実力が変わっても機械的に同じ割合でAが出続けてしまう弱点がある)、
    # 絶対的な意味を最低限持たせるための下支えとして、RACE_TIER_*_THRESHOLDS_DEFAULT
    # (かつて固定値として「これなら単体でA相当」と判断していた基準)を満たしていない場合は、
    # 相対評価でAに届いていてもBまでしか認めない(下限ルールのD行きとは別の、Aだけの関所)。
    # 実績データが無く判定できなかった軸(basis="fallback"の単勝、未評価の2連単・3連単)は
    # 対象外とする(無い情報について合否を判定できないため)。
    if tier == "A":
        a_floor_ok = True
        if basis == "calibration" and win_result["hit_rate"] < RACE_TIER_WIN_THRESHOLDS_DEFAULT[0][1]:
            a_floor_ok = False
        if exacta_result is not None and exacta_result["hit_rate"] < RACE_TIER_EXACTA_THRESHOLDS_DEFAULT[0][1]:
            a_floor_ok = False
        if bet_result is not None and bet_result["hit_rate"] < RACE_TIER_BET_THRESHOLDS_DEFAULT[0][1]:
            a_floor_ok = False
        if not a_floor_ok:
            tier = "B"
            reason += " / 相対評価ではAだが絶対水準を満たさないためB止まり(Aの下支え条件)"

    return {"tier": tier, "reason": reason, "basis": basis}
