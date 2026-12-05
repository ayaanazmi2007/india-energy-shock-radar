from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

FEATURES = ["brent_ret_5d", "brent_ret_20d", "brent_vol_10d", "brent_vol_30d",
            "brent_vol_ratio", "inr_ret_20d", "inr_vol_20d", "gpr_level",
            "gpr_z90", "hormuz_ratio", "babel_ratio"]
HORIZONS = {"7d": 5, "30d": 21}


def make_models():
    return {
        "logit": make_pipeline(StandardScaler(),
                               LogisticRegression(C=0.5, max_iter=1000)),
        "xgb": XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8,
                             eval_metric="logloss"),
    }