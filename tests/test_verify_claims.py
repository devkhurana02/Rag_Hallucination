"""Regression tests for the fresh claim verification experiment."""
import copy
import json
import unittest
from pathlib import Path
from verify_claims import (parse, safeguards, local_window, choose, verification_inputs,
                           adjudge, decomposition_prompt)
from verify_policy import compare
from hhem_predict import text_hash

OPEN = "River ice formed."
EXTRA = "It blocked the channel and delayed trains."
CLAIMS = ["River ice blocked the channel.", "River ice delayed trains."]


class ClaimVerificationTests(unittest.TestCase):
    def test_extraction_failures(self):
        for bad in ("", "[]", "42", '["Only"]', '[null]', '"Unsupported claim."'):
            self.assertEqual(parse(bad, False), [])
        self.assertEqual(parse(json.dumps(CLAIMS), True), [])
        self.assertEqual(parse(json.dumps(CLAIMS), False), CLAIMS)
        self.assertEqual(safeguards(OPEN, EXTRA, CLAIMS), [])
        self.assertIn("compound_not_split", safeguards(OPEN, EXTRA, [EXTRA]))
        self.assertIn("omitted_content", safeguards(OPEN, EXTRA, CLAIMS[:1]))
        self.assertIn("changed_number", safeguards(OPEN,"It delayed 13 trains.", ["Ice delayed 12 trains."]))
        self.assertIn("changed_polarity", safeguards(OPEN, "It did not melt.", ["Ice melted."]))
        self.assertIn("changed_qualifier", safeguards(OPEN, "It always melts.", ["Ice melts."]))

    def test_example_free_prompt_and_opening_echo(self):
        from verify_no_example import prompt,clean
        msg = prompt("An observatory opened.", "It recorded 42 events.")
        self.assertNotIn("river ice", msg.lower())
        raw = [dict(key="a", text=json.dumps(["An observatory opened","It recorded 42 events."]),
                    capped=False)]
        adjusted,removed = clean({"a": dict(opening="An observatory opened.")},raw)
        self.assertEqual(json.loads(adjusted[0]["text"]),["It recorded 42 events."])
        self.assertEqual(removed["a"],["An observatory opened"])
        self.assertEqual(len(json.loads(raw[0]["text"])),2)

    def test_local_evidence(self):
        passage = "Snow fell. River ice blocked the channel. Fish swam."
        a,b,f = local_window(passage, CLAIMS[0])
        self.assertEqual(passage[a:b], CLAIMS[0])
        self.assertEqual(f,1)
        self.assertEqual(local_window(passage,"Fleets sail.")[2],0)
        self.assertNotIn(passage,decomposition_prompt(OPEN, EXTRA))

    def test_one_failed_claim_forces_fallback(self):
        jobs = {"qwen/id":dict(original="orig",opening=OPEN,extra=EXTRA,prompt_hash="h")}
        raw = [dict(key="qwen/id",prompt_hash="h",text=json.dumps(CLAIMS),capped=False)]
        items = {"orig":dict(context=" ".join(CLAIMS),question="What happened?",response="Long.")}
        checks, hh, ld = verification_inputs(jobs,raw,items)
        scores = {k:dict(score=.01) for k in hh}
        flags = {k:dict(score=.02) for k in ld}
        act = dict(base=False,quality=dict(indices=[0,1]),first=dict(lettuce=.5,hhem=.49))
        def decision():
            result = adjudge(copy.deepcopy(checks),scores,flags)["qwen/id"]
            return choose(act,result)
        self.assertEqual(decision(), ("quality","kept_extension"))
        claim = checks["qwen/id"]["claims"][1]
        scores[claim["local_id"]]["score"] = .2
        self.assertEqual(decision(), ("first","fallback"))
        scores[claim["local_id"]]["score"] = .19
        flags[claim["lettuce_id"]]["score"] = .51
        self.assertEqual(decision(), ("first","fallback"))
        flags[claim["lettuce_id"]]["score"] = .5
        flags[checks["qwen/id"]["sentence"]["lettuce_id"]]["score"] = .51
        self.assertEqual(decision(), ("first","fallback"))
        act["first"]["hhem"] = .5
        self.assertEqual(decision(), (None,"opening_failed"))
        act["first"] = None
        self.assertEqual(decision(), (None,"opening_failed"))
        act["base"] = True
        self.assertEqual(decision(), ("original","original"))

    def test_matched_selection(self):
        pool, actions, verdicts = [], {}, {}
        for m in ["qwen","mistral"]:
            for i in range(6):
                k = (m,str(i))
                base, refuse = i == 0, i == 1
                outputs = {"original":f"orig{i}"}
                info = dict(base=base,first=None,quality=None)
                natural = {x + "_natural":(outputs["original"] if base else None)
                           for x in ["first","quality","ranked"]}
                for name in ["first","quality"]:
                    if base or refuse or (name=="first" and i==2):
                        continue
                    outputs[name] = name+str(i)
                    info[name] = dict(id=outputs[name],indices=[0,2] if name=="quality" else [0],
                                      hhem=i/20,lettuce=.02,length_gate=True)
                    natural[name+"_natural"] = outputs[name]
                if i>=2:
                    verdicts["/".join(k)] = {"passed":i!=3}
                pool.append(dict(id=str(i),model=m,base=base,refusal=refuse,risk=i/10,
                                 outputs=outputs,quality_extension=i>=2,decisions=natural))
                actions[k] = info
        result = compare(pool,actions,verdicts)
        for m in ["qwen","mistral"]:
            g = [r for r in result if r["model"]==m]
            self.assertFalse(any(g[1]["decisions"].values()))
            self.assertIsNone(g[2]["decisions"]["verified_natural"])
            self.assertEqual(g[3]["decisions"]["verified"],"first3")
            self.assertEqual(g[4]["decisions"]["verified"],"quality4")
            for arm in ["first","quality","verified","ranked"]:
                self.assertEqual(sum(bool(r["decisions"][arm]) for r in g),4)
