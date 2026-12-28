import unittest

from verify_final import claim_only, diagnose, policy_overlap


class FinalDiagnostics(unittest.TestCase):
    def setUp(self):
        self.row = dict(model="qwen", id="1", verification="fallback",
                        decisions={"verified":"opening", "verified_natural":"opening",
                                   "quality":"extension", "first":"opening"},
                        outputs={"first":"opening", "quality":"extension"})
        self.check = dict(issues=[], sentence={"failed":[]}, claims=[{"failed":["local_hhem"]}])
        self.checks = {"qwen/1": self.check}
        good = dict(grounding="Supported", answer="Complete", coherence="Coherent", detail="Bare answer")
        self.labels = dict(opening=good, extension=dict(good, grounding="Unsupported",
                                                        detail="Useful explanation"))

    def test_separate_check_is_necessary(self):
        self.assertTrue(claim_only(self.row, self.checks))
        self.check["sentence"]["failed"] = ["sentence_hhem"]
        self.assertFalse(claim_only(self.row, self.checks))
        self.check["sentence"]["failed"] = []
        self.check["issues"] = ["changed_number"]
        self.assertFalse(claim_only(self.row, self.checks))
        self.assertFalse(claim_only(dict(self.row, verification="kept_extension"), {}))

    def test_adjudicated_versions(self):
        stats = {(r["action"],r["version"]):r for r in
                 diagnose([self.row],self.labels,self.checks,"all")}
        self.assertEqual(stats["claim_only_fallback","verified"]["joint"],1)
        self.assertEqual(stats["fallback","quality"]["joint_useful"],0)
        self.assertEqual(stats["other_fallback","verified"]["inputs"],0)

    def test_disjoint_returns(self):
        decisions = [("opening","extension"),(None,"opening"),("opening",None),
                     ("opening","opening"),(None,None)]
        rows = [dict(decisions=dict(verified=x,quality=y)) for x,y in decisions]
        stats = {r["subset"]:r for r in policy_overlap(rows,self.labels,"quality","all")}
        self.assertEqual([r["inputs"] for r in stats.values()],[1]*5)
        self.assertEqual(stats["different"]["verified_joint"],1)
        self.assertEqual(stats["different"]["reference_joint"],0)
        self.assertEqual(stats["reference_only"]["reference_supported"],1)
        self.assertEqual(stats["reference_only"]["verified_supported"],0)
