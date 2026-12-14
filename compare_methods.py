"""D7 -> D90 synthetic benchmark; each model predicts the same future target."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from lifetimes import BetaGeoFitter, GammaGammaFitter
from sklearn.linear_model import LogisticRegression, GammaRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error


def simulate(n: int, seed: int):
    if n<2000: raise ValueError('n must be >= 2000')
    rng=np.random.default_rng(seed); latent=rng.normal(size=n); spend=rng.normal(size=n)+.35*latent
    joins=np.arange(n)*360//n; active=np.zeros((n,91),dtype=bool); active[:,0]=True
    revenue=np.zeros((n,91)); purchases=[]
    retention=1/(1+np.exp(-(.8+.4*latent))); reactivation=1/(1+np.exp(-(-2.5+.25*latent)))
    payprob=1/(1+np.exp(-(-2.5+.65*spend)))
    for day in range(91):
        if day: active[:,day]=rng.random(n)<np.where(active[:,day-1],retention,reactivation)
        paid=(rng.random(n)<payprob)&active[:,day]
        amount=np.round(rng.lognormal(2.0+.2*spend,0.95,n),2)*paid
        revenue[:,day]=amount
        for i in np.flatnonzero(paid): purchases.append((i,day,amount[i]))
    early=active[:,:8]; early_rev=revenue[:,:8]
    x=pd.DataFrame({'join_day':joins,'active_days':early.sum(axis=1),'active_d7':active[:,7].astype(int),
        'purchases_d0_d7':(early_rev>0).sum(axis=1),'spend_d0_d7':early_rev.sum(axis=1),
        'sessions_d0_d7':early.sum(axis=1)+rng.poisson(.5,size=n)})
    return x,active,revenue,pd.DataFrame(purchases,columns=['player_id','day','amount'])


def performance(y,p):
    p=np.maximum(0,np.asarray(p)); total=float(y.sum());k=max(1,int(np.ceil(len(y)*.1)));ix=np.argsort(-p,kind='stable')[:k]
    return {'mae':round(float(mean_absolute_error(y,p)),3),'rmse':round(float(np.sqrt(mean_squared_error(y,p))),3),
            'actual_total':round(total,2),'predicted_total':round(float(p.sum()),2),'bias_pct':round(float(100*(p.sum()-total)/total),2),
            'top_10pct_revenue_share':round(float(y[ix].sum()/total),4)}


def run(n=9000,seed=53):
    x,active,revenue,tx=simulate(n,seed); days=x.join_day.to_numpy()
    train=np.flatnonzero(days<100);val=np.flatnonzero((days>=190)&(days<240));test=np.flatnonzero(days>=330)
    assert len(set(train)&set(val))==len(set(train)&set(test))==len(set(val)&set(test))==0
    y=revenue[:,8:91].sum(axis=1); early=revenue[:,:8].sum(axis=1)
    features=['active_days','active_d7','purchases_d0_d7','spend_d0_d7','sessions_d0_d7'];X=x[features]
    results={};pred={};warnings=[]
    # Aggregate multiplier; no division by per-player D7 revenue.
    mult=y[train].sum()/early[train].sum();pred['cohort_multiplier']=early[test]*mult
    pred['historical_mean']=np.full(len(test),y[train].mean())
    direct=[]
    for alpha in (1.,10.,100.):
        model=make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(X.iloc[train],y[train])
        direct.append((mean_absolute_error(y[val],np.maximum(0,model.predict(X.iloc[val]))),model))
    direct_model=min(direct,key=lambda t:t[0])[1]
    pred['direct_ridge']=np.maximum(0,direct_model.predict(X.iloc[test]))
    logistic=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(X.iloc[train],(y[train]>0).astype(int))
    positive=train[y[train]>0]
    gamma=make_pipeline(StandardScaler(),GammaRegressor(alpha=1,max_iter=1000)).fit(X.iloc[positive],y[positive])
    pred['logistic_gamma_two_part']=logistic.predict_proba(X.iloc[test])[:,1]*gamma.predict(X.iloc[test])
    # Two-part CatBoost; nonnegative continuous target, tuned solely on validation.
    candidates=[]
    for depth in (3,5):
        clf=CatBoostClassifier(iterations=220,depth=depth,learning_rate=.05,verbose=False,random_seed=seed,thread_count=2)
        reg=CatBoostRegressor(iterations=220,depth=depth,learning_rate=.05,verbose=False,random_seed=seed,thread_count=2,loss_function='RMSE')
        clf.fit(X.iloc[train],(y[train]>0).astype(int));payer=train[y[train]>0];reg.fit(X.iloc[payer],y[payer])
        pv=clf.predict_proba(X.iloc[val])[:,1]*np.maximum(0,reg.predict(X.iloc[val]))
        candidates.append((mean_absolute_error(y[val],pv),depth,clf,reg))
    _,depth,clf,reg=min(candidates,key=lambda t:t[0]);pred['catboost_two_part']=clf.predict_proba(X.iloc[test])[:,1]*np.maximum(0,reg.predict(X.iloc[test]))
    # First-inactivity survival: events after the first inactive day are deliberately omitted.
    alive=np.logical_and.accumulate(active,axis=1)
    surv=alive[train,7:91].mean(axis=0);daily=[]
    for day in range(8,91):
        survivors=train[alive[train,day]];daily.append(float(revenue[survivors,day].mean()) if len(survivors) else 0.)
    baseline_surv=sum(surv[1:]*daily);pred['first_gap_survival']=np.full(len(test),baseline_surv)
    # 2-state active/inactive Markov chain; in-game purchases do not define activity.
    prev=active[train,:90].ravel().astype(int);nxt=active[train,1:].ravel().astype(int)
    transition=np.array([[np.mean(nxt[prev==i]==j) for j in (0,1)] for i in (0,1)])
    reward=np.array([0.,float(revenue[train,8:91].sum()/max(1,active[train,8:91].sum()))])
    states=np.column_stack([~active[test,7],active[test,7]]).astype(float);markov=np.zeros(len(test))
    for _ in range(83):states=states@transition;markov+=states@reward
    pred['markov_active_inactive']=markov
    # Empirical Bayes: fixed pooled Beta purchase-rate prior, inverse-Gamma mean-spend prior.
    # Posterior uncertainty conditions on fixed priors and ignores cross-player dependence.
    obs=revenue[train,:8];rate=float((obs>0).mean());strength=8.;a=rate*strength;b=(1-rate)*strength
    positive=obs[obs>0];prior_mean=float(positive.mean());prior_strength=2.
    k=(revenue[test,:8]>0).sum(axis=1);sumspend=early[test]
    pay_post=(a+k)/(a+b+8);spend_post=(prior_strength*prior_mean+sumspend)/(prior_strength+k)
    pred['empirical_bayes_beta_inverse_gamma']=83*pay_post*spend_post
    bayes_rng=np.random.default_rng(seed+3);draws=[]
    for _ in range(500):
        rates=bayes_rng.beta(a+k,b+8-k)
        inverse_mean=bayes_rng.gamma(prior_strength+1+k,1/(prior_strength*prior_mean+sumspend))
        draws.append(float(np.sum(83*rates/inverse_mean)))
    bayes_ci=[round(float(v),2) for v in np.quantile(draws,[.025,.975])]
    # BG/NBD + Gamma-Gamma is applied only to D0-D7 payers; new-payer model fills remaining players.
    early_tx=tx[tx.day<=7]; grouped=early_tx.groupby('player_id').agg(first=('day','min'),last=('day','max'),count=('day','size'),monetary=('amount','mean'))
    rfm=pd.DataFrame(index=np.arange(n));rfm=rfm.join(grouped);rfm['frequency']=(rfm['count']-1).clip(lower=0);rfm['recency']=rfm['last']-rfm['first'];rfm['T']=8-rfm['first']
    trainp=rfm.loc[train].dropna(subset=['first']);repeat=trainp[trainp.frequency>0]
    bg=BetaGeoFitter(penalizer_coef=.1);bg.fit(trainp.frequency,trainp.recency,trainp['T'])
    gg=GammaGammaFitter(penalizer_coef=.1);gg.fit(repeat.frequency,repeat.monetary)
    testp=rfm.loc[test];seen=testp['first'].notna().to_numpy();rp=testp.iloc[np.flatnonzero(seen)]
    expected=bg.conditional_expected_number_of_purchases_up_to_time(83,rp.frequency,rp.recency,rp['T'])
    monetary=gg.conditional_expected_average_profit(rp.frequency,rp.monetary)
    raw_bg=np.asarray(expected*monetary); invalid_bg=~np.isfinite(raw_bg)
    raw_bg[invalid_bg]=float(y[trainp.index].mean())
    bg_pred=np.zeros(len(test));bg_pred[seen]=raw_bg
    nonp=train[rfm.loc[train,'first'].isna().to_numpy()];positive_nonp=nonp[y[nonp]>0]
    classifier=LogisticRegression(max_iter=1000).fit(X.iloc[nonp],(y[nonp]>0).astype(int))
    reg2=GammaRegressor(alpha=10,max_iter=1000).fit(X.iloc[positive_nonp],y[positive_nonp])
    nonseen=test[~seen];bg_pred[~seen]=classifier.predict_proba(X.iloc[nonseen])[:,1]*reg2.predict(X.iloc[nonseen])
    pred['bgnbd_gamma_gamma_hybrid']=bg_pred
    for name,p in pred.items():results[name]=performance(y[test],p)
    # Fixed-model, paired player bootstrap: distribution of test-sample total error, not forecast interval.
    rng=np.random.default_rng(seed+1);ci={}
    for name,p in pred.items():
        diffs=[]
        for _ in range(400):
            sample=rng.integers(0,len(test),len(test));diffs.append(float((p[sample]-y[test][sample]).mean()))
        ci[name]=[round(float(z),3) for z in np.quantile(diffs,[.025,.975])]
    return {'seed':seed,'players':n,'splits':{'train':len(train),'validation':len(val),'test':len(test)},'synthetic_assumptions':'No refunds, one purchase at most per day; D0-D7 features, D8-D90 target.',
        'bayes_expected_total_95_credible_interval':bayes_ci,'bayes_interval_note':'Posterior interval for conditional expected revenue, fixed empirical priors and independence assumptions; excludes outcome noise, prior estimation and structural uncertainty.',
        'catboost_depth':depth,'bgnbd_train_payers':len(trainp),'gamma_gamma_train_repeat_payers':len(repeat),'bgnbd_test_payers':int(seen.sum()),'bgnbd_numerical_fallback_count':int(invalid_bg.sum()),
        'cohort_multiplier':round(float(mult),4),'markov_transition':transition.round(4).tolist(),'test':results,'test_error_bootstrap_ci_mean_usd':ci,
        'interval_note':'Paired test-player bootstrap for mean error, fixed trained model; not future-revenue prediction intervals.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--players',type=int,default=9000);p.add_argument('--seed',type=int,default=53);p.add_argument('--output',default='results/comparison.json');a=p.parse_args()
    result=run(a.players,a.seed);Path(a.output).parent.mkdir(parents=True,exist_ok=True);Path(a.output).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
