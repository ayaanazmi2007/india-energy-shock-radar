import json
import pandas as pd
from common import FEATURES, HORIZONS, make_models

df = pd.read_csv("data/processed/dataset.csv", parse_dates=["date"], index_col="date")
df = df.dropna(subset=FEATURES)
latest = df.iloc[[-1]]

row = {"features_as_of": str(latest.index[0].date())}

for name, n in HORIZONS.items():
    train = df.dropna(subset=[f"y_{name}"]).iloc[:-n]     # purge gap
    for mname, m in make_models().items():
        m.fit(train[FEATURES], train[f"y_{name}"])
        row[f"p_{mname}_{name}"] = round(float(m.predict_proba(latest[FEATURES])[0, 1]), 4)

reg = pd.read_csv("data/processed/regimes.csv", index_col=0).iloc[-1]
row.update({"regime": reg["regime"],
            "p_crisis_in_5d": round(float(reg["p_crisis_in_5d"]), 4)})

score = pd.read_csv("data/processed/risk_score.csv", index_col=0).iloc[-1]
row.update({"risk_score": round(float(score["score"]), 1),
            "risk_band": score["band"]})

bill = pd.read_csv("data/processed/bill_summary.csv", index_col=0)
row["bill_usd_bn"] = {k: round(float(v), 2) for k, v in bill["usd_bn"].items()}


def last_date(path, col="date"):
    return str(pd.read_csv(path)[col].iloc[-1])[:10]


row["data_as_of"] = {
    "brent": last_date("data/raw/brent.csv"),
    "usd_inr": last_date("data/raw/usdinr.csv"),
    "chokepoints": str(pd.read_csv("data/raw/chokepoints.csv")["date"].max())[:10],
}

with open("data/processed/latest.json", "w") as f:
    json.dump(row, f, indent=2)

# Permanent log. keep="first" means a forecast is never rewritten after the fact.
flat = {k: v for k, v in row.items() if not isinstance(v, dict)}
flat["bill_p50_usd_bn"] = row["bill_usd_bn"]["p50"]
try:
    hist = pd.read_csv("data/processed/history.csv")
except FileNotFoundError:
    hist = pd.DataFrame()
hist = pd.concat([hist, pd.DataFrame([flat])]).drop_duplicates("features_as_of", keep="first")
hist.to_csv("data/processed/history.csv", index=False)

print(json.dumps(row, indent=2))