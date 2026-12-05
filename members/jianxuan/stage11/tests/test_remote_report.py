"""Unit checks on tiny artificial examples. No estimator, CV loop or repository data."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from members.jianxuan.stage11 import compare_results
from members.jianxuan.stage11.literature.stats import contributions


class TestRemoteStatistics(unittest.TestCase):
    def test_replication_floor(self):
        panel = pd.DataFrame(
            [(s,i,d,1.0,-i - s*0.001) for d in [1,2] for s in [1,2] for i in range(6)],
            columns=["seed","stock_id","date","r","gate_floor"])
        flags,_ = contributions(panel, ["gate_floor"])
        self.assertTrue(flags.gate_floor.eq(panel.stock_id.lt(3)).all())
        self.assertTrue(flags.gate_floor.groupby([panel.date,panel.seed]).sum().eq(3).all())

    def test_transferred_calendar_digest(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            tiny = pd.DataFrame(dict(period=["recent"]*2,date=["2026-11-16","2026-11-17"],n_eval=[50,49]))
            sha = hashlib.sha256(b"2026-11-16,50\n2026-11-17,49\n").hexdigest()
            with patch.object(compare_results, "REFERENCE", {"recent": (2,99,sha)}):
                tiny.to_csv(path/"calendar.csv",index=False)
                self.assertEqual(compare_results.returned_calendar(path)["recent"].sum(),99)
                # Same total and dates but misassigned key counts must fail.
                tiny.assign(n_eval=[49,50]).to_csv(path/"calendar.csv",index=False)
                with self.assertRaisesRegex(ValueError, "calendar"):
                    compare_results.returned_calendar(path)

    def test_collapse_is_a_veto(self):
        rows = pd.DataFrame(dict(protocol=["original","purged","phase1","recent"],model=["test"]*4,
                                 decision=["Keep","Keep",None,None],lo95=[.01,.01,-.01,-.03],
                                 hi95=[.02,.02,.01,-.01],dsr=[.96,.96,np.nan,np.nan],
                                 ensemble_mean=[.01]*4,total=[.1]*4)).set_index(["protocol","model"])
        slices = pd.DataFrame([(p,"2023",s,"test",n,50) for p in ("original","purged")
                               for s,n in [("low_atr",30),("high_atr",20)]],
                              columns=["protocol","period","slice","model","pred_up","n"]).set_index(
                                  ["protocol","period","slice","model"]).sort_index()
        verdict = compare_results.assess(rows,slices,"test")
        self.assertTrue(verdict["phase1_no_collapse"])
        self.assertFalse(verdict["recent_no_collapse"])
        self.assertFalse(verdict["passes_all"])
