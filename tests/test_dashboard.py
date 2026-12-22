import hashlib
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from indexwise import market
from indexwise.model import features, evaluate


class HistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        days = pd.bdate_range(market.FIRST, periods=3100, name="Date")
        rng = np.random.default_rng(42)
        close = 1000 + rng.normal(size=len(days)).cumsum()
        cls.n = pd.DataFrame(dict(Open=close, High=close+1, Low=close-1,
                                  Close=close, VIX=rng.uniform(10, 30, len(days))), index=days)

    def test_reject_short_history(self):
        with self.assertRaises(ValueError):
            market.decode(self.n.tail(2500).to_csv().encode())

    def test_reject_missing_session_on_refresh(self):
        args = Namespace(refresh=True, snapshot=None, offline=False, sha256=None)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prices.csv"
            original = self.n.to_csv().encode()
            path.write_bytes(original)
            changed = self.n.drop(self.n.index[500]).to_csv().encode()
            with patch.object(market, "CACHE", path), patch.object(market, "download", return_value=changed):
                with self.assertRaisesRegex(ValueError, "lost historical"):
                    market.load(args)
            self.assertEqual(path.read_bytes(), original)

    def test_replay_checks_identity_without_network(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "snapshot.csv"
            raw = self.n.to_csv().encode()
            path.write_bytes(raw)
            args = Namespace(refresh=False, offline=False, snapshot=path, sha256=hashlib.sha256(raw).hexdigest())
            with patch.object(market, "download", side_effect=AssertionError):
                self.assertEqual(market.load(args)[2], args.sha256)
                args.sha256 = "wrong"
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    market.load(args)

    def test_labels_and_repeated_scores(self):
        x = features(self.n)
        a = evaluate(self.n, x, 10)
        b = evaluate(self.n, x, 10)
        pd.testing.assert_frame_equal(a, b, check_exact=True)
        self.assertEqual(len(a), 1001)
        np.testing.assert_array_equal(a.outcome.iloc[:-1], self.n.Close.tail(1000))
        self.assertEqual(a.actual.iloc[-1], "Pending")
        self.assertTrue(a.score.between(0, 1).all())
