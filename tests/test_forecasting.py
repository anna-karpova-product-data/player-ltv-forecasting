import unittest
import pandas as pd
from simulate import FEATURES, make_labels, simulate
from train import check_features, metrics

class TestForecast(unittest.TestCase):
    def setUp(self):
        self.players=pd.DataFrame([{'player_id':1,'join_day':10,**dict.fromkeys(FEATURES,1)},{'player_id':2,'join_day':20,**dict.fromkeys(FEATURES,1)}])
        self.tx=pd.DataFrame([(1,7,'a','purchase',100,None),(1,8,'b','purchase',500,None),(1,90,'c','refund',-200,'b'),(1,91,'d','purchase',900,None)],columns=['player_id','day_since_signup','transaction_id','kind','amount_cents','original_transaction_id'])
    def test_horizon_and_maturity(self):
        r=make_labels(self.players,self.tx,100)
        self.assertEqual(len(r),1);self.assertEqual(r.future_net_usd.iloc[0],3)
    def test_duplicate_transaction(self):
        tx=pd.concat([self.tx,self.tx.iloc[:1]],ignore_index=True)
        with self.assertRaises(ValueError):make_labels(self.players,tx,200)
    def test_future_feature_forbidden(self):
        with self.assertRaises(ValueError):check_features(FEATURES+['future_net_usd'])
    def test_reproducible(self):
        a,b=simulate(1000,4);c,d=simulate(1000,4)
        self.assertTrue(a.equals(c) and b.equals(d))
    def test_revenue_bias(self):
        import numpy as np
        self.assertEqual(metrics(np.array([0.,10.]),np.array([2.,10.]))['revenue_bias_pct'],20.)
if __name__=='__main__':unittest.main()
