"""Build local reports and keep replay runs separate from the paper log."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from .market import ROOT, DATA, load, save
from .model import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--offline", action="store_true", help="require local cache")
    group.add_argument("--refresh", action="store_true", help="request full market history")
    group.add_argument("--snapshot", type=Path, help="replay a CSV without updating paper records")
    parser.add_argument("--sha256", help="require this exact input checksum")
    args = parser.parse_args()
    try:
        n, raw, digest, fresh = load(args)
        data = predict(n)
        save(raw, digest, fresh)
    except (OSError, ValueError, KeyError) as err:
        parser.error(f"{err}. Check the data source or use --offline with a valid cache.")

    target = DATA / "runs" / digest if args.snapshot else ROOT
    target.mkdir(parents=True, exist_ok=True)
    reports = target if args.snapshot else DATA
    csv = data.to_csv(index=False, lineterminator="\n").encode()
    (reports / "india_test.csv").write_bytes(csv)
    metadata = dict(input_sha256=digest, predictions_sha256=hashlib.sha256(csv).hexdigest(),
                    sessions=len(n), first=str(n.index[0].date()), last=str(n.index[-1].date()))
    (reports / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
    print(json.dumps(metadata, indent=2))
    path = DATA / "india_paper.csv"
    paper = data[data.actual=="Pending"].copy()
    if args.snapshot:
        paper = paper.iloc[:0]
    elif path.exists():
        paper = pd.concat([pd.read_csv(path),paper]).drop_duplicates(["date","sessions"])
    for i, row in paper.iterrows():
        pos = n.index.get_indexer([pd.Timestamp(row.date)])[0]
        if pos >= 0 and pos+row.sessions < len(n) and row.actual=="Pending":
            price = n.Close.iloc[pos+row.sessions]
            paper.loc[i,"outcome"] = price
            paper.loc[i,"actual"] = "Up" if price>row.close else "Down" if price<row.close else "Flat"
    if not args.snapshot:
        paper.to_csv(path,index=False)
    chart = [[str(day.date()), float(close)] for day, close in n.Close.tail(270).items()]
    payload = dict(prices=chart, test=json.loads(data.to_json(orient="records")),
                   paper=json.loads(paper.to_json(orient="records")),
                   vix=float(n.VIX.dropna().iloc[-1]), vixdate=str(n.VIX.last_valid_index().date()))
    blob = json.dumps(payload,allow_nan=False)
    (reports/"india.json").write_text(blob,encoding="utf8")
    html = (Path(__file__).with_name("dashboard.html")).read_text(encoding="utf8")
    (target/"india.html").write_text(html.replace("__DATA__",blob),encoding="utf8")
    print("Dashboard", target / "india.html")
