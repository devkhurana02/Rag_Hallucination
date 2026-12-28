"""Exercise blank states, exports and reimport on both independent packets in memory."""

import json
import shutil
import subprocess
import unittest
from revision_review import REVIEW, REPO, decode, packet, load, FIELDS

STUB = """
class Element {
 constructor(){this.children=[]; this.options=[]}
 append(...el){this.children.push(...el)}
 replaceChildren(){this.children=[]}
 add(option){this.options.push(option)}
 click(){filename=this.download}
}
let filename,blob;
const elements={},document={getElementById:id=>elements[id]??=new Element(),createElement:()=>new Element(),createTextNode:t=>t},
Option=Element,localStorage={getItem:()=>null,setItem:()=>{}},URL={createObjectURL:b=>{blob=b;return ""}},
setTimeout=()=>{};
document.getElementById('dataset').textContent=JSON.stringify(DATA);
"""
TEST = """
(async()=>{
 if(!$("done").disabled||rows.some(valid))throw Error("prefilled");
 $("backup").onclick();
 const backup=blob;
 for(let j=0;j<rows.length;j++){
   show(j);
   for(const group of $("choices").children)group.children[1].children[0].onchange()
 }
 if($("done").disabled)throw Error("incomplete");
 $("done").onclick();
 if(filename!=="revision-"+src.slot+".json")throw Error(filename);
 const final=await blob.text();
 await $("file").onchange({target:{files:[backup]}});
 if(rows.some(valid))throw Error("restore");
 console.log(final)
})()
"""


def check_export(case, html, ref):
    dataset = json.loads(html.split('id="dataset">')[1].split("</script>")[0])
    for item in dataset["items"]:
        case.assertEqual(set(item), {"id", "question", "context", "response"})
    js = html.split("<script>")[1].split("</script>")[0]
    raw = subprocess.check_output(
        ["node"],
        input="const DATA=" + json.dumps(dataset) + ";\n" + STUB + js + TEST,
        text=True,
    )
    payload = json.loads(raw)
    answers = decode(payload, ref)
    case.assertEqual(set(answers), set(ref["aliases"].values()))
    with case.assertRaises(ValueError):
        decode(dict(payload, run="different"), ref)
    with case.assertRaises(ValueError):
        decode(dict(payload, records=payload["records"][:-1]), ref)


@unittest.skipUnless(shutil.which("node"), "Requires Node for local HTML review tests")
class ReviewTest(unittest.TestCase):
    def test_synthetic(self):
        items = {
            str(j): dict(
                question=f"Question {j//2}", context="Evidence", response="Text"
            )
            for j in range(8)
        }
        template = (REPO / "revision_review.html").read_text()
        for s in "AB":
            public, ref = packet(items, s)
            check_export(
                self, template.replace("__REVIEW_DATA__", json.dumps(public)), ref
            )

    @unittest.skipUnless(
        (REVIEW / "private_key.json").exists(), "Requires local private packets"
    )
    def test_real_packets(self):
        private = load(REVIEW / "private_key.json")
        self.assertFalse(set(private["A"]["aliases"]) & set(private["B"]["aliases"]))
        for s in "AB":
            check_export(self, (REVIEW / f"revision-{s}.html").read_text(), private[s])
