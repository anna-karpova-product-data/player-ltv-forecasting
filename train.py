"""Compare mean, direct regression and two-part future revenue models."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import GammaRegressor, LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from simulate import FEATURES, make_labels, simulate


def check_features(columns: list[str]) -> None:
    if columns != FEATURES: raise ValueError('Only declared D0-D7 features are permitted')


def metrics(y: np.ndarray, prediction: np.ndarray) -> dict:
    if not len(y) or len(y)!=len(prediction): raise ValueError('Invalid metric inputs')
    k=max(1,int(np.ceil(len(y)*.1))); order=np.argsort(-prediction,kind='stable')[:k]
    total=float(y.sum()); predicted=float(prediction.sum())
    return {'mae':round(float(mean_absolute_error(y,prediction)),4),'rmse':round(float(np.sqrt(mean_squared_error(y,prediction))),4),
            'actual_usd':round(total,2),'predicted_usd':round(predicted,2),
            'revenue_bias_pct':round(100*(predicted-total)/total,2) if total else None,
            'top_10pct_revenue_share':round(float(y[order].sum()/total),4) if total else None}


def evaluate(players: pd.DataFrame, tx: pd.DataFrame, as_of: int = 500) -> dict:
    check_features(FEATURES)
    data=make_labels(players,tx,as_of)
    train=data[data.join_day<100]; val=data[(data.join_day>=190)&(data.join_day<240)];test=data[data.join_day>=330]
    if min(len(train),len(val),len(test))<50: raise ValueError('Insufficient mature cohorts')
    x=train[FEATURES];y=train.future_net_usd
    base=DummyRegressor(strategy='mean').fit(x,y)
    # Model configurations are selected on validation by MAE, with no use of test outcomes.
    direct=[]
    for alpha in (.1,1.,10.,100.):
        model=make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(x,y)
        pred=np.maximum(0,model.predict(val[FEATURES]))
        direct.append((mean_absolute_error(val.future_net_usd,pred),alpha,model))
    direct_mae,alpha,direct_model=min(direct,key=lambda a:a[0])
    payer=(y>0).astype(int)
    if payer.nunique()!=2: raise ValueError('Training requires positive and zero revenue players')
    two=[]
    for penalty in (.1,1.,10.):
        prob=make_pipeline(StandardScaler(),LogisticRegression(C=penalty,max_iter=1000)).fit(x,payer)
        amount=make_pipeline(StandardScaler(),GammaRegressor(alpha=1,max_iter=1000)).fit(x[payer==1],y[payer==1])
        prediction=prob.predict_proba(val[FEATURES])[:,1]*amount.predict(val[FEATURES])
        two.append((mean_absolute_error(val.future_net_usd,prediction),penalty,prob,amount))
    two_mae,c,prob,amount=min(two,key=lambda a:a[0])
    predictors={'historical_mean':base.predict(test[FEATURES]),'direct_ridge':np.maximum(0,direct_model.predict(test[FEATURES])),
                'two_part':prob.predict_proba(test[FEATURES])[:,1]*amount.predict(test[FEATURES])}
    ytest=test.future_net_usd.to_numpy(); output={'mature_n':len(data),'immature_excluded':len(players)-len(data),'train_n':len(train),'validation_n':len(val),'test_n':len(test),
        'validation_mae':{'direct_ridge':round(float(direct_mae),4),'two_part':round(float(two_mae),4)},'selected_params':{'ridge_alpha':alpha,'logistic_C':c},
        'test':{name:metrics(ytest,pred) for name,pred in predictors.items()}}
    cohorts=[]
    for start in (330,340,350):
        mask=(test.join_day.to_numpy()>=start)&(test.join_day.to_numpy()<start+10)
        row={'join_days':f'{start}-{start+9}','players':int(mask.sum()),'actual_usd':round(float(ytest[mask].sum()),2)}
        for name,pred in predictors.items(): row[name+'_usd']=round(float(pred[mask].sum()),2)
        cohorts.append(row)
    output['cohorts']=cohorts
    threshold=float(np.quantile(ytest,.99)); mask=ytest<=threshold
    output['sensitivity_excluding_top_1pct_target']={'threshold_usd':round(threshold,2),'n':int(mask.sum()),'results':{name:metrics(ytest[mask],pred[mask]) for name,pred in predictors.items()},'note':'Retrospective stress test using future outcomes, not a deployable targeting rule; do not use this test to select a model.'}
    return output


def main() -> None:
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=53);p.add_argument('--players',type=int,default=9000);p.add_argument('--as-of-day',type=int,default=500);p.add_argument('--output',default='results/metrics.json');a=p.parse_args()
    players,tx=simulate(a.players,a.seed);result={'seed':a.seed,'players':a.players,'as_of_day':a.as_of_day,'results':evaluate(players,tx,a.as_of_day)}
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
