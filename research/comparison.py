"""Compare next-close signals on a chronological split."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def dataset(prices):
    c = prices.Close
    r = c.pct_change()
    x = pd.DataFrame(index=c.index)
    for h in (2, 5, 25, 60, 1000):
        x[f"ratio{h}"] = c / c.rolling(h).mean()
        x[f"trend{h}"] = r.gt(0).rolling(h).sum()
    original = list(x)
    for h in (1, 5, 10, 21, 63):
        x[f"return{h}"] = c.pct_change(h)
    for h in (5, 21, 63):
        x[f"volatility{h}"] = r.rolling(h).std()
    x["volume"] = prices.Volume / prices.Volume.rolling(20).mean()
    x["range"] = (prices.High - prices.Low) / c
    x["gap"] = prices.Open / c.shift() - 1
    x["band_z"] = (c - c.rolling(20).mean()) / c.rolling(20).std()
    change = c.diff()
    x["rsi"] = 100 * change.clip(lower=0).ewm(alpha=1/14).mean() / change.abs().ewm(alpha=1/14).mean()
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    x["macd"] = macd / c
    x["histogram"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    x = x.replace([np.inf, -np.inf], np.nan).iloc[1000:-1].dropna()
    return x, original, r.shift(-1).loc[x.index].gt(0), (c / prices.Open - 1).shift(-1).loc[x.index]


def metrics(signal, y, intraday, cost):
    # Enter next open and exit next close. Flat days earn zero.
    net = signal * (intraday - cost / 10000)
    equity = (1 + net).cumprod()
    return dict(calls=int(signal.sum()), hits=int(y[signal].sum()),
                precision=y[signal].mean(), coverage=signal.mean(),
                net_return=equity.iloc[-1] - 1,
                drawdown=(equity / equity.cummax().clip(lower=1) - 1).min(),
                sharpe=net.mean() / net.std() * np.sqrt(252) if net.std() else np.nan)


@threadpool_limits.wrap(limits=2)
def compare(prices, cost=2):
    x, old, y, returns = dataset(prices)
    if len(x) < 4000:
        raise ValueError("Comparison requires at least 5001 complete daily rows.")
    split = len(x) - 1500
    configs = {
        "Original forest": [(RandomForestClassifier(n_estimators=200, min_samples_split=50,
                            random_state=1, n_jobs=4), old)],
        "Forest": [(RandomForestClassifier(n_estimators=150, min_samples_leaf=k,
                    random_state=1, n_jobs=4), x.columns) for k in (15, 60)],
        "Boosting": [(HistGradientBoostingClassifier(max_leaf_nodes=k, max_iter=80,
                      learning_rate=.05, early_stopping=False, random_state=1), x.columns)
                     for k in (4, 12)],
        "Logistic": [(make_pipeline(StandardScaler(), LogisticRegression(alpha=1/k, max_iter=1000)),
                      x.columns) for k in (.01, 1)]
    }

    def scores(model, cols, start, stop):
        out = []
        for i in range(start, stop, 500):
            model.fit(x[cols].iloc[:i], y.iloc[:i])
            out.extend(model.predict_proba(x[cols].iloc[i:min(i+500, stop)])[:, 1])
        return np.array(out)

    def report(signal):
        return metrics(signal, y.iloc[split:], returns.iloc[split:], cost)

    results = {"Always up": report(np.ones(1500, dtype=bool))}
    chosen = {}
    for name, options in configs.items():
        candidates = []
        for j, (model, cols) in enumerate(options):
            p = scores(model, cols, split-1500, split)
            for t in ([.60] if name == "Original forest" else np.arange(50, 91, 1)/100):
                mask = p >= t
                if mask.sum() >= 150 or name == "Original forest":
                    candidates.append((y.iloc[split-1500:split][mask].mean(), mask.sum(), j, t))
        if candidates:
            prec, count, j, t = max(candidates)
            chosen[name] = (prec, count, j, t)
    winner = max((k for k in chosen if chosen[k][1] >= 150), key=lambda k: chosen[k][:2], default=None)
    for name, (prec, count, j, t) in chosen.items():
        p = scores(*configs[name][j], split, len(x))
        results[name] = dict(option=j+1, threshold=t, validation_precision=prec,
                             **report(p >= t), calls_at_score_90=int((p >= .90).sum()))
    print("Validation selection:", winner)
    print("Test signal dates:", x.index[split].date(), "through", x.index[-1].date())
    return pd.DataFrame(results).T


if __name__ == "__main__":
    prices = pd.read_csv("sp500.csv", index_col="Date", parse_dates=True)
    print(compare(prices).round(4).to_string())
