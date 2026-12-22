"""Expanding-window backtests for NIFTY 50 direction."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

def features(n):
    c = n.Close
    r = c.pct_change()
    v = n.VIX.ffill(limit=5)
    x = pd.DataFrame(dict(vix=v, vix_change=v.diff(5), missing=n.VIX.isna().astype(int),
                          gap=n.Open/c.shift()-1, spread=(n.High-n.Low)/c), index=n.index)
    for k in (5, 10, 20, 60, 120):
        x[f"momentum{k}"] = c.pct_change(k)
        x[f"risk{k}"] = r.rolling(k).std()
        x[f"trend{k}"] = c/c.rolling(k).mean()-1
    x["rsi"] = r.clip(lower=0).rolling(14).sum()/r.abs().rolling(14).sum()
    x["macd"] = (c.ewm(span=12).mean()-c.ewm(span=26).mean())/c
    x["band"] = (c-c.rolling(20).mean())/c.rolling(20).std()
    return x


def evaluate(n, x, h):
    # Invalid features never remove dates from the target calendar.
    future = n.Close.shift(-h)
    y = (future > n.Close).astype(int)
    valid = x.notna().all(axis=1).to_numpy()
    end = len(n)-h
    start = end-1000
    folds = list(range(start, end, 250)) + [len(n)-1]
    rows = []
    for i in folds:
        # Each label used for training or calibration ends before prediction.
        stop = i-h
        split = stop-400
        train = np.flatnonzero(valid[:split-h])
        cal = np.flatnonzero(valid[split:stop])+split
        test = np.arange(i, min(i+250, end)) if i < end else np.array([i])
        if len(train) < 500 or len(cal) < 350 or not valid[test].all():
            raise ValueError("Insufficient aligned market data for this window")
        assert train[-1]+h < cal[0] and cal[-1]+h < test[0]
        models = [make_pipeline(StandardScaler(), LogisticRegression()),
                  RandomForestClassifier(n_estimators=100, min_samples_leaf=25, random_state=4, n_jobs=1),
                  HistGradientBoostingClassifier(max_iter=60, max_leaf_nodes=5, learning_rate=.04,
                                                 early_stopping=False, random_state=4)]
        both = np.r_[cal,test]
        raw = np.mean([m.fit(x.iloc[train], y.iloc[train]).predict_proba(x.iloc[both])[:,1]
                       for m in models], axis=0)
        # Fit sigmoid on earlier out-of-sample ensemble scores only.
        scale = make_pipeline(StandardScaler(), LogisticRegression())
        scale.fit(raw[:len(cal),None], y.iloc[cal])
        p = scale.predict_proba(raw[len(cal):,None])[:,1]
        rows.extend(zip(test,p))
    idx, p = map(np.array, zip(*rows))
    out = pd.DataFrame(dict(date=n.index[idx].strftime("%Y-%m-%d"), sessions=h,
                            score=p, close=n.Close.iloc[idx].values, outcome=future.iloc[idx].values))
    out["actual"] = np.select([out.outcome.isna(), out.outcome>out.close, out.outcome<out.close],
                              ["Pending","Up","Down"], default="Flat")
    out["signal"] = np.select([p>=.8,p<=.2],["Up","Down"],default="Abstain")
    return out




def predict(n):
    x = features(n)
    with threadpool_limits(limits=1):
        return pd.concat([evaluate(n, x, h) for h in (5, 10, 20)], ignore_index=True)
