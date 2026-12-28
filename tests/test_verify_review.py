"""Test browser exports, reviewer alignment and adjudication without real labels."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from hhem_predict import load, save
from revision_policy import fingerprint
from revision_review import decode
from tests.test_revision_review import STUB, TEST
from tests import test_revision_adjudicate as adj
import verify_review as review
import verify_human as human


def exercise(html, ref):
    data = json.loads(html.split('id="dataset">')[1].split("</script>")[0])
    script = html.split("<script>")[1].split("</script>")[0]
    js = TEST.replace("revision-", "claims-").replace(
        'const backup=blob;', '''const backup=blob;
        if(filename!=="claims-"+src.slot+"-draft.json")throw Error("draft name");
        blob=null;$("done").onclick();if(blob)throw Error("premature export");''')
    text = subprocess.check_output(["node"],input="const DATA="+json.dumps(data)+";\n"+
        STUB+"\nconst confirm=()=>true;\n"+script+js,text=True)
    payload = json.loads(text)
    decode(payload,ref)
    return payload


@unittest.skipUnless(shutil.which("node"),"Node is required for local form checks")
class ReviewTests(unittest.TestCase):
    def test_new_run(self):
        with TemporaryDirectory() as d:
            dest = Path(d)
            samples = [dict(question=f"Question {i//3}",response=f"Text {i}.",context=f"Source {i//3}.")
                       for i in range(12)]
            items = {fingerprint(item):item for item in samples}
            save(dest/"items.json",items)
            ledger = []
            for i,h in enumerate(items):
                decisions = {a+s:h for a in ("verified","quality","ranked","first")
                             for s in ("","_natural","_length_gate")}
                ledger.append(dict(model="qwen" if i%2 else "mistral",article=str(i//3),
                    base=False, quality_extension=False,verification="opening_only",decisions=decisions))
            save(dest/"ledger.json",ledger)
            keys = {}
            paths = [dest/f"claims-{s}.json" for s in "AB"]
            for slot,path in zip("AB",paths):
                public,ref=review.packet(items,slot)
                keys[slot]=ref
                source=review.html(public)
                (dest/f"Reviewer_{slot}.html").write_text(source)
                payload=exercise(source,ref)
                if slot=="B":
                    payload["records"][1]["answer"]="Partial"
                    payload["records"][2]["detail"]="Unsure"
                save(path,payload)
            save(dest/"private_key.json",keys)
            self.assertEqual(review.audit(items,dest)["records"],12)
            argv=["verify_human.py",*map(str,paths)]
            with patch.multiple(human,OUT=dest,BASE=dest,RESULT=dest,REVIEW=dest), \
                    patch("quality_common.guard"),patch("quality_common.verify_stage"):
                with patch.object(sys,"argv",argv):
                    human.main()
                stats,public,ratings=human.paired(paths)
                self.assertEqual(stats["pending_fields"],2)
                directory=next(dest.glob("human-*"))
                self.assertFalse((directory/"final").exists())
                with patch.object(adj,"TEST",adj.TEST.replace("revision-","claims-")):
                    resolution=adj.browser_export(self,(directory/"Adjudicator.html").read_text(),
                                                  public,ratings)
                save(dest/"resolved.json",resolution)
                with patch.object(sys,"argv",argv+["--resolved",str(dest/"resolved.json")]):
                    human.main()
                self.assertEqual(set(load(directory/"final/labels.json")),set(items))
                self.assertTrue((directory/"final/paired.csv").is_file())
                self.assertTrue((directory/"final/transitions.csv").is_file())
