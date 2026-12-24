"""
学習済みモデル(model.txt)と特徴量(features.csv)から、分析用のレポートCSVを2つ出力する。
train_model.py には手を入れず、学習のあとに別ステップとして実行する(train-model.yml参照)。

1. feature_importance.csv(毎回上書き)
   どの特徴量がどれだけ効いているか。gain_share = その特徴量の情報利得の割合(合計1.0)。
   gain_shareが0の特徴量は、モデルが一度も使っていない(=入れても意味が無い)。

2. baseline_history.csv(1行ずつ追記)
   「常に1号艇を◎にする」だけの単純予想の的中率。training_history.csv の mean_hit_rate と
   比べて、モデルがこれを上回れていなければ、実質「1号艇を選んでいるだけ」ということになる。

使い方:
    python report_model.py --model model.txt --features features.csv \
        --importance-out feature_importance.csv --baseline-out baseline_history.csv
"""
import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd


def write_feature_importance(model_path: Path, out_path: Path) -> None:
    import lightgbm as lgb
    booster = lgb.Booster(model_file=str(model_path))
    names = booster.feature_name()
    gain = booster.feature_importance(importance_type="gain")
    split = booster.feature_importance(importance_type="split")
    total = float(sum(gain)) or 1.0
    rows = sorted(
        ({"feature": n, "gain_share": round(g / total, 4), "split_count": int(s)}
         for n, g, s in zip(names, gain, split)),
        key=lambda r: -r["gain_share"],
    )
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["rank", "feature", "gain_share", "split_count"])
        w.writeheader()
        for i, r in enumerate(rows, 1):
            w.writerow({"rank": i, **r})
    print(f"出力しました: {out_path}(上位5: {', '.join(r['feature'] for r in rows[:5])})")


def append_baseline(features_path: Path, out_path: Path) -> None:
    df = pd.read_csv(features_path, usecols=["race_id", "race_date", "boat_number", "arrival_order"])
    winners = df[df["arrival_order"] == 1].drop_duplicates("race_id")
    n_races = len(winners)
    if n_races == 0:
        print("⚠ 結果確定レースが無いため、ベースラインは出力しません")
        return
    lane1_all = (winners["boat_number"] == 1).mean()

    # 直近30日(データの最終日基準)。全期間だけだと最近の傾向の変化が見えないため。
    last_day = pd.to_datetime(winners["race_date"]).max()
    recent = winners[pd.to_datetime(winners["race_date"]) > last_day - timedelta(days=30)]
    lane1_30d = (recent["boat_number"] == 1).mean() if len(recent) else None

    row = {
        "run_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "n_races": n_races,
        "lane1_win_rate": round(lane1_all, 4),
        "n_races_30d": len(recent),
        "lane1_win_rate_30d": round(lane1_30d, 4) if lane1_30d is not None else "",
    }
    is_new = not out_path.exists()
    with out_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if is_new:
            w.writeheader()
        w.writerow(row)
    print(f"追記しました: {out_path}(常に1号艇の的中率 {lane1_all:.1%} / 直近30日 {row['lane1_win_rate_30d']})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model.txt")
    ap.add_argument("--features", default="features.csv")
    ap.add_argument("--importance-out", default="feature_importance.csv")
    ap.add_argument("--baseline-out", default="baseline_history.csv")
    args = ap.parse_args()

    model_path = Path(args.model)
    if model_path.exists():
        write_feature_importance(model_path, Path(args.importance_out))
    else:
        print(f"⚠ {model_path} が無いため、feature_importanceは出力しません")

    if Path(args.features).exists():
        append_baseline(Path(args.features), Path(args.baseline_out))


if __name__ == "__main__":
    main()
