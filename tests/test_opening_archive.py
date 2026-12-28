"""End-to-end check using the sealed forms. Only temporary synthetic labels are used."""
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from hhem_predict import check, load, save
from opening_study import activate, OUT
from opening_review import REVIEW
from opening_pipeline import RESULT
from opening_policy import ARMS
import opening_human as human
from tests.test_opening_review import exercise
from tests import test_revision_adjudicate as adj


@unittest.skipUnless((OUT/"completed_checksums.json").exists(), "Requires private study archive")
class ArchiveTest(unittest.TestCase):
    def test_real_forms_with_temporary_ratings(self):
        if __name__ != "__main__":
            # The study uses isolated module-level paths, so use a fresh process.
            import subprocess
            subprocess.run([sys.executable, "-B", "-P", "-m", "tests.test_opening_archive"],
                           capture_output=True, check=True)
            return
        key = load(REVIEW/"private_key.json")
        manifest = load(OUT/"completed_checksums.json")
        with TemporaryDirectory() as directory:
            temp = Path(directory)
            save(temp/"completed_checksums.json",manifest)
            paths = [temp/f"opening-{s}.json" for s in "AB"]
            for slot,path in zip("AB",paths,strict=True):
                doc = (REVIEW/f"Reviewer_{slot}.html").read_text()
                bundle = exercise(doc,key[slot])
                if slot=="B":
                    bundle["records"][1]["grounding"]="Unsupported"
                    bundle["records"][2]["coherence"]="Unsure"
                save(path,bundle)
            argv = ["opening_human.py",*map(str,paths)]
            with patch.object(human,"OUT",temp):
                with self.assertRaises(ValueError):
                    human.paired(paths[::-1])
                with patch.object(sys,"argv",argv):
                    human.main()
                stats,public,labels = human.paired(paths)
                self.assertEqual(stats["pending_items"],2)
                self.assertEqual(stats["questions"],100)
                workspace = next(temp.glob("human-*"))
                self.assertFalse((workspace/"final").exists())
                with patch.object(adj,"TEST",adj.TEST.replace("revision-","opening-")):
                    choice = adj.browser_export(self,(workspace/"Adjudicator.html").read_text(),
                                                public,labels)
                save(temp/"resolved.json",choice)
                with patch.object(sys,"argv",argv+["--resolved",str(temp/"resolved.json")]):
                    human.main()
                final = workspace/"final"
                check(load(final/"checksums.json"))
                self.assertEqual(set(load(final/"labels.json")),set(load(RESULT/"items.json")))
                def read(path):
                    with path.open(newline="") as f:
                        return list(csv.DictReader(f))
                counts = {(r["group"],r["policy"]):r["returned"]
                          for r in read(RESULT/"coverage.csv")}
                evaluated = read(final/"outcomes.csv")
                self.assertEqual({(r["group"],r["policy"]):r["returned"] for r in evaluated},
                                 counts)
                for g in ("all","qwen","mistral"):
                    self.assertEqual(len({counts[g,m] for m in ARMS}),1)
                for row in read(final/"paired.csv"):
                    if row["metric"]=="joint_per_input":
                        self.assertEqual(int(row["valid_draws"]),5000)
                diagnostics = read(final/"opening_diagnostics.csv")
                reasons = {r["reason"]:int(r["inputs"]) for r in diagnostics
                           if r["group"]=="all" and r["version"]=="opening"}
                self.assertEqual(sum(reasons.values()),int(counts["all","verified_natural"]))
                self.assertEqual(reasons.get("passed",0),int(counts["all","claims_only"]))
                blocked = load(RESULT/"summary.json")["all"]["offered_opening"]["exclusive_reasons"]
                self.assertEqual(reasons.get("local_hhem_only",0),blocked.get("local_hhem",0))
                for row in read(final/"tradeoffs.csv"):
                    n = int(counts[row["group"],row["policy"]])
                    other = int(counts[row["group"],row["reference"]])
                    # The test adjudicator chooses the first (favorable) rating.
                    self.assertEqual(int(row["joint_gained"])-int(row["joint_lost"]),n-other)
        check(manifest)


if __name__=="__main__":
    activate()
    unittest.main()
