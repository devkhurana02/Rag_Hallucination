import unittest
from pathlib import Path
from length_transfer import apply, metrics, np
from length_aware import LOCK, FINAL, load, original, directional


class LengthAudit(unittest.TestCase):
    @unittest.skipUnless(Path("reports/length_aware/development.json").is_file(), "Requires local reports/length_aware/development.json")
    def test_lock(self):
        # The historical script key used an absolute __file__. Match the
        # relocated script by name while preserving every SHA-256 comparison.
        def portable(entries):
            canonical = {}
            for key, digest in entries.items():
                if Path(key).is_absolute() and Path(key).name == "length_aware.py":
                    key = "length_aware.py"
                self.assertNotIn(key, canonical)
                canonical[key] = digest
            return canonical

        self.assertEqual(portable(original()), portable(load(LOCK)["hashes"]))
        ids = {r['id'] for r in load(LOCK)['development']}
        self.assertEqual(len(ids),88)
        for rows in load(FINAL/'decisions.json').values():
            self.assertFalse(ids.intersection(r['id'] for r in rows))

    def test_sparse(self):
        self.assertIsNone(directional(np.ones(9),np.ones(9),True)['threshold'])
        vals,_ = metrics(np.array([True]),np.array([.9]),np.array([True]),np.ones((1,1)))
        self.assertTrue(np.isnan(vals['release_error'][0]))

    @unittest.skipUnless(Path("reports/length_aware/evaluation/decisions.json").is_file(), "Requires local reports/length_aware/evaluation/decisions.json")
    def test_replay(self):
        for group,rows in load(FINAL/'decisions.json').items():
            results=load(FINAL/'metrics.json')[group]['all']['policies']
            for name,(p,k) in apply(rows,load(LOCK)['models']).items():
                r=results[name]
                self.assertEqual(k.sum(),r['decided'])
                self.assertEqual((k & (p<.5)).sum(),r['released'])
                self.assertEqual(sum(a and (v>=.5)!=b['y'] for a,v,b in zip(k,p,rows)),r['errors'])
                self.assertEqual(sum(a and v<.5 and b['y'] for a,v,b in zip(k,p,rows)),r['unsupported'])
