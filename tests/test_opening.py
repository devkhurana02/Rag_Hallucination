"""Safety and selection tests for adaptive abstention using synthetic candidates."""
import unittest
from opening_policy import release, caution, choose_all, ARMS
from opening_pipeline import job
from verify_claims import verification_inputs, adjudge


def verdict(valid=True,full=.03,local=.03,ld=.01,overlap=.75):
    sentence=dict(full_score=full,lettuce_score=ld)
    return dict(passed=valid,sentence=sentence,
                claims=[dict(sentence,local_score=local,overlap=overlap)])


class OpeningPolicyTests(unittest.TestCase):
    def test_no_example_or_source(self):
        work=job("", "River floods delayed the train.", "unseen-source-key")
        self.assertNotIn("unseen-source-key",work["prompt"])
        self.assertNotIn("river ice",work["prompt"].lower())
        self.assertIn(work["extra"],work["prompt"])

    def test_incomplete_decomposition_abstains(self):
        j=job("","A signal failed and delayed 10 trains.","id")
        inputs={"k":j}
        raw=[dict(key="k",text='["The signal failed."]',prompt_hash=j["prompt_hash"],capped=False)]
        items={"id":dict(context="A signal failed and delayed 10 trains.",question="What happened?")}
        specs,hh,ld=verification_inputs(inputs,raw,items)
        checks=adjudge(specs,{k:dict(score=.01) for k in hh},{k:dict(score=.01) for k in ld})
        self.assertIn("changed_number",checks["k"]["reasons"])
        outcomes,trace=release("open","full","original",.01,.01,checks["k"],[],True)
        self.assertFalse(any(outcomes.values()))
        self.assertEqual(trace["action"],"opening_rejected")

    def test_weak_anchors_raise_cut_only_on_retained_text(self):
        first=verdict()
        for weak in (verdict(full=.1),verdict(local=.10),verdict(ld=.25),verdict(overlap=.49)):
            chosen,reason=release("open","full","original",.20,.20,first,[weak],True)
            self.assertEqual(chosen["adaptive_natural"],"open")
            self.assertEqual(chosen["fixed"],"full")
            self.assertIsNone(chosen["strict"])
            self.assertEqual(reason["action"],"confidence_fallback")
        self.assertFalse(caution(verdict(overlap=.50,local=.099,ld=.24)))
        self.assertEqual(caution(verdict(local=.1)),{"hhem"})

    def test_rechecks_and_no_reinstatement(self):
        good=verdict()
        bad=verdict(False)
        a,t=release("o","f","original",.1,.01,good,[bad],True)
        self.assertEqual(t["action"],"support_fallback")
        self.assertEqual(a["adaptive_natural"],"o")
        a,t=release("o","f","original",.31,.01,good,[],False)
        self.assertEqual(t["action"],"low_confidence")
        self.assertIsNone(a["adaptive_natural"])
        a,t=release("o",None,"withheld",.01,None,good,[],False)
        self.assertFalse(any(a.values()))
        self.assertEqual(t["action"],"prior_withheld")
        for risk, weak, expected in [(.28,False,"o"),(.281,False,None),(.16,True,"o"),(.161,True,None)]:
            a,_=release("o","o","opening_only",risk,risk,verdict(local=.1 if weak else .02),[],True)
            self.assertEqual(a["adaptive_natural"],expected)

    def test_match_across_models(self):
        rows,actions,items,first,ids,kinds=[],{},{},{},{},{}
        for model in ("qwen","mistral"):
            for i in range(5):
                id=str(i)
                k=model+"/"+id
                kinds[id]="how_why"
                base=i==0
                opening="h"+k
                ids[k]=opening
                first[k]=verdict(valid=i!=0 and (i!=1 or model=="qwen"))
                items[opening]=dict(response="The roof leaked.")
                orig=opening+"o"
                items[orig]=dict(response="The roof leaked. More words.")
                outs={"original":orig}
                p=dict(id=opening,indices=[0],length_gate=True,hhem=i/50,lettuce=.0001)
                if not base:
                    outs.update(quality=opening,first=opening)
                actions[model,id]=dict(base=base,lettuce=.001,hhem=.01,units=[{}],
                                       first=None if base else p, quality=None if base else p)
                d={m+"_natural":orig if base or m=="ranked" else opening
                   for m in ["first","quality","ranked"]}
                rows.append(dict(id=id,model=model,base=base,outputs=outs,risk=i/10,
                            quality_extension=False,refusal=False,decisions=d))
        ledger=choose_all(rows,actions,{},first,{},items,ids,kinds)
        for model,n in [("qwen",4),("mistral",3)]:
            g=[r for r in ledger if r["model"]==model]
            self.assertIsNone(g[0]["decisions"]["adaptive"])
            for method in ARMS:
                self.assertEqual(sum(bool(r["decisions"][method]) for r in g),n)
