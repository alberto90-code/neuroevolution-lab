import unittest
import numpy as np
from experiments.evolution_ablation import initial,mutate,clone,data,train,run,MODES

class TestAblation(unittest.TestCase):
    def test_split(self):
        a,b,c,d=data()
        self.assertEqual((a.shape,b.shape,c.shape,d.shape),((1200,2),(1200,1),(300,2),(300,1)))
        self.assertTrue(np.array_equal(a,data()[0]))
    def test_no_alias(self):
        p=initial(42,8)
        c=clone(p)
        c[0][:]=0
        self.assertFalse(np.array_equal(p[0],c[0]))
        expected=clone(p)
        q=mutate(p,42,8,1)
        self.assertTrue(all(np.array_equal(a,b) for a,b in zip(p,expected)))
        self.assertTrue(all(np.array_equal(a,b) for a,b in zip(q,mutate(p,42,8,1))))
        self.assertFalse(np.array_equal(q[0],p[0]))
    def test_continuation_exact(self):
        p=initial(42,8)
        _,_,last,state,_=train(p,data(),25)
        _,_,last2,_,_=train(last,data(),25,state=state)
        _,_,full,_,_=train(p,data(),50)
        self.assertTrue(all(np.array_equal(a,b) for a,b in zip(last2,full)))
    def test_all_modes_equal_budget_and_first_generation(self):
        rs=[run(42,m,steps=25,widths=(8,),generations=3) for m in MODES]
        self.assertEqual({r["updates"] for r in rs},{75})
        self.assertEqual({r["validation_checks"] for r in rs},{3})
        self.assertEqual({r["width_weighted_updates"] for r in rs},{600})
        self.assertEqual(len({r["candidates"][0]["validation_mse"] for r in rs}),1)
    def test_invalid_budget(self):
        with self.assertRaises(ValueError):
            run(42,"mutate",steps=24)
    def test_all_nonfinite(self):
        p=initial(42,8)
        p[0][:]=np.nan
        with self.assertRaises(FloatingPointError):
            train(p,data(),25)
    def test_elitism(self):
        r=run(42,"mutate",steps=25,widths=(8,),generations=3)
        scores=[c["elite_mse"] for c in r["candidates"]]
        self.assertEqual(scores,sorted(scores,reverse=True))
if __name__=="__main__":
    unittest.main()
