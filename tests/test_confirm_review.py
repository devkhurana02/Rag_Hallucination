"""Exercise both actual JS packet exports using temporary synthetic choices only."""

import json
import subprocess
import tempfile
import unittest
from confirm_review import INDEX, OUT, Path, agreement, verify, load

STUB = """
class Element {
 constructor(){this.children=[];this.style={}}
 append(...a){this.children.push(...a)}
 replaceChildren(){this.children=[]}
 add(){}
 click(){filename=this.download}
}
let filename,blob;
const els={},document={getElementById:id=>els[id]??=new Element(),createElement:()=>new Element()},
Option=Element,localStorage={getItem:()=>null,setItem:()=>{}},confirm=()=>true,
URL={createObjectURL:b=>{blob=b;return ''}},setTimeout=()=>{};
"""
TEST = """
(async()=>{
 if(records.length!==400 || records.some(r=>r.label||r.spans.length))throw Error('prefilled');
 el('download').onclick();
 if(filename!=='confirm400-SLOT-progress.json')throw Error(filename);
 const backup=blob;
 for(let j=0;j<400;j++){
   show(j);
   el('label').onchange({target:{value:'Supported'}});
 }
 el('download').onclick();
 if(filename!=='confirm400-SLOT.json')throw Error(filename);
 const final=await blob.text();
 await el('resume').onchange({target:{files:[backup]}});
 if(records.some(r=>r.label))throw Error('restore failed');
 console.log(final)
})()
"""


@unittest.skipUnless(INDEX.exists(), "Requires both packaged review forms")
class PacketTest(unittest.TestCase):
    def test_exports(self):
        verify(load(INDEX))
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for slot in "AB":
                text = (OUT / f"Reviewer_{slot}.html").read_text()
                script = text.split("<script>")[1].split("</script>")[0]
                data = subprocess.check_output(
                    ["node"],
                    input=(STUB + script + TEST.replace("SLOT", slot)).encode(),
                )
                path = Path(tmp) / slot
                path.write_bytes(data)
                paths.append(path)
            stats = agreement(paths)
            self.assertEqual(stats["n"], 400)
            self.assertEqual(stats["needs_adjudication"], [])
            with self.assertRaises(ValueError):
                agreement(paths[::-1])
