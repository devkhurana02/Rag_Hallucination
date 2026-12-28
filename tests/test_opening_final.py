"""Checks for paired selection accounting and the independent, read-only audit."""
from pathlib import Path
import unittest
import numpy as np
from opening_final import draws_for, selection, audit
from research_audit import OPEN, table

FINAL = OPEN / "human-cab54f6d9254/final"


class FinalAnalysisTests(unittest.TestCase):
    def test_fixed_pairs(self):
        rows = [{"article":a} for a in ("a","b","a","b")]
        w = draws_for(rows,"all")
        self.assertEqual(w.shape,(5001,4))
        np.testing.assert_equal(w[:,:2],w[:,2:])
        np.testing.assert_equal(w.sum(1),np.full(5001,4))
        with self.assertRaises(ValueError):
            draws_for(rows[:-1],"all")

    def test_abstention_is_neither_error_nor_success(self):
        a=dict(grounding="Supported",answer="Complete",coherence="Coherent",detail="Bare answer")
        labels={"pass":a,"wrong":dict(a,grounding="Unsupported"),"good":dict(a,detail="Useful explanation")}
        rows=[dict(decisions=dict(adaptive=l,verified=r)) for l,r in [
            (None,None),("pass","pass"),("wrong","good"),("pass",None),(None,"wrong")]]
        groups={r["subset"]:r for r in selection(rows,labels,"verified")}
        self.assertEqual(len(groups),5)
        self.assertEqual(groups["adaptive_only"]["reference_unsupported"],0)
        self.assertEqual(groups["both_withheld"]["adaptive_pass"],0)
        self.assertEqual(groups["different_text"]["reference_explanation"],1)
        self.assertEqual(groups["different_text"]["adaptive_unsupported"],1)

    @unittest.skipUnless((FINAL/"checksums.json").exists(),"Requires private adjudicated results")
    def test_frozen_comparison(self):
        records=audit(FINAL)
        self.assertEqual(len(records["intervals"]),450)
        self.assertEqual(len(records["sensitivity"]),75)
        for row in table(FINAL/"tradeoffs.csv"):
            if row["policy"]!="adaptive":
                continue
            entries=[e for e in records["selection"] if e["group"]==row["group"]
                     and e["reference"]==row["reference"]]
            self.assertEqual(sum(e["inputs"] for e in entries),int(row["inputs"]))
            self.assertEqual(sum(e["adaptive_pass"]-e["reference_pass"] for e in entries),
                             int(row["joint_gained"])-int(row["joint_lost"]))
