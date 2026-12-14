import unittest
import numpy as np
from compare_methods import simulate, performance, run

class TestComparison(unittest.TestCase):
    def test_simulation_windows(self):
        x,activity,revenue,tx=simulate(2000,4)
        self.assertEqual(activity.shape,(2000,91))
        self.assertTrue(np.allclose(x.spend_d0_d7,revenue[:,:8].sum(axis=1)))
        self.assertTrue(np.all(revenue[~activity]==0))
        self.assertTrue(tx.day.between(0,90).all())
    def test_full_benchmark(self):
        result=run(4000,31)
        self.assertEqual(len(result['test']),9)
        for v in result['test'].values():
            self.assertTrue(np.isfinite(v['predicted_total']))
            self.assertGreaterEqual(v['predicted_total'],0)
        self.assertEqual(len({v['actual_total'] for v in result['test'].values()}),1)
        self.assertLessEqual(result['bgnbd_numerical_fallback_count'],result['bgnbd_test_payers'])
    def test_total(self):
        x=performance(np.array([0.,10.]),np.array([3.,9.]))
        self.assertEqual(x['bias_pct'],20.)
if __name__=='__main__': unittest.main()
