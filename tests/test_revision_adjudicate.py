"""Exercise adjudication and synthetic exports in memory. No human decisions are saved."""

import copy
import json
import shutil
import subprocess
import unittest

from revision_adjudicate import (
    DEST,
    FIELDS,
    NAMES,
    paired,
    pending,
    summaries,
    validate,
    REPO,
)

STUB = """
class Element {
 constructor(){this.children=[];this.options=[]}
 append(...el){this.children.push(...el)}
 replaceChildren(){this.children=[]}
 add(el){this.options.push(el)}
 click(){filename=this.download}
}
let filename,blob,saved;
const els={},document={getElementById:id=>els[id]??=new Element(),createElement:()=>new Element()},
Option=Element,localStorage={getItem:()=>null,setItem:(k,v)=>{saved=v}},
URL={createObjectURL:b=>{blob=b;return ""}},setTimeout=()=>{},confirm=()=>true;
document.getElementById('dataset').textContent=JSON.stringify(DATA);
"""
TEST = """
(async()=>{
 if(!$("export").disabled || rows.some(complete))throw Error("prefilled");
 $("export").onclick(); if(blob)throw Error("incomplete final export");
 $("draft").onclick(); const blank=blob;
 if(filename!=="revision-adjudication-draft.json")throw Error("draft name");
 for(let j=0;j<rows.length;j++){
  show(j);
  if($("choices").children.length!==src.items[j].pending.length)throw Error("wrong fields");
  if($("agreed").children.length+$("choices").children.length!==4)throw Error("agreed fields");
  if($("opinionsBody").children.length!==2)throw Error("missing notes");
  for(const group of $("choices").children)group.children[2].children[0].children[0].onchange();
  $("notes").oninput({target:{value:"test only"}});
 }
 if($("export").disabled)throw Error("final export disabled");
 $("export").onclick();
 if(filename!=="revision-resolved.json")throw Error(filename);
 const result=await blob.text();
 if(saved!==result)throw Error("unsaved");
 await $("file").onchange({target:{files:[blank]}});
 if(rows.some(complete)||!$("export").disabled)throw Error("blank restore");
 restore(JSON.parse(result));show(i);
 const corrupt=JSON.parse(result);corrupt.run="different";
 try{restore(corrupt);throw Error("unexpected load")}catch(e){if(e.message==="unexpected load")throw e}
 if(payload()!==result)throw Error("altered rows");
 console.log(result);
})()
"""


def browser_export(case, html, public, labels):
    data = json.loads(html.split('id="dataset">')[1].split("</script>")[0])
    case.assertEqual(data, public)
    script = html.split("<script>")[1].split("</script>")[0]
    sim = json.loads(
        subprocess.check_output(
            ["node"],
            input="const DATA=" + json.dumps(data) + ";\n" + STUB + script + TEST,
            text=True,
        )
    )
    result = validate(sim, public, labels)
    case.assertEqual(set(result), set(labels[0]))
    for h in result:
        for k in FIELDS:
            if k not in pending(labels[0][h], labels[1][h]):
                case.assertEqual(result[h][k], labels[0][h][k])
    return sim


class Adjudication(unittest.TestCase):
    def setUp(self):
        ref = {k: choices[0] for k, choices in FIELDS.items()}
        self.labels = (
            {"x": ref, "y": ref},
            {"x": dict(ref, detail="Distracting"), "y": ref},
        )
        self.public = dict(
            run="demo",
            names=NAMES,
            choices={k: v[:-1] for k, v in FIELDS.items()},
            items=[
                dict(
                    id="x",
                    question="question",
                    response="answer",
                    context="evidence",
                    pending=["detail"],
                    review_a=ref,
                    review_b=self.labels[1]["x"],
                    notes_a="A",
                    notes_b="B",
                )
            ],
        )

    def test_stats(self):
        a, b = self.labels
        result = summaries(a, b)
        self.assertEqual((result["matches"], result["pending_fields"]), (7, 1))
        self.assertEqual(result["fields"]["detail"]["kappa"], 0)
        self.assertIsNone(result["fields"]["grounding"]["kappa"])
        unsure = dict(a["x"], grounding="Unsure")
        self.assertEqual(pending(unsure, unsure), ["grounding"])

    def test_resolution_checks(self):
        row = dict(id="x", resolution=self.labels[0]["x"])
        self.assertEqual(
            validate(dict(run="demo", records=[row]), self.public, self.labels),
            self.labels[0],
        )
        for records in [
            [],
            [row, row],
            [dict(row, id="y")],
            [dict(row, resolution=dict(row["resolution"], detail="Unsure"))],
            [dict(row, resolution=dict(row["resolution"], grounding="Unsupported"))],
        ]:
            with self.assertRaises(ValueError):
                validate(dict(run="demo", records=records), self.public, self.labels)

    @unittest.skipUnless(shutil.which("node"), "Requires Node")
    def test_form(self):
        html = (
            (REPO / "revision_adjudicate.html")
            .read_text()
            .replace("__DATA__", json.dumps(self.public))
        )
        browser_export(self, html, self.public, self.labels)

    @unittest.skipUnless(
        (DEST / "Adjudicator.html").exists() and shutil.which("node"),
        "Requires private packet and Node",
    )
    def test_packet(self):
        stats, public, labels, _ = paired()
        self.assertEqual(stats, json.loads((DEST / "agreement.json").read_text()))
        self.assertEqual(len(public["items"]), stats["pending_items"])
        browser_export(self, (DEST / "Adjudicator.html").read_text(), public, labels)


if __name__ == "__main__":
    unittest.main()
