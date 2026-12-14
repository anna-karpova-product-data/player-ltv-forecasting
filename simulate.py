"""Synthetic player snapshots and future transactions with same-window refunds."""
from __future__ import annotations
import numpy as np
import pandas as pd

FEATURES=['sessions_d0_d7','matches_d0_d7','wins_d0_d7','spend_d0_d7_usd','days_active_d0_d7']

def simulate(n: int = 9000, seed: int = 53) -> tuple[pd.DataFrame,pd.DataFrame]:
    if n < 1000: raise ValueError('At least 1000 players are required')
    rng=np.random.default_rng(seed); idx=np.arange(n); join_day=idx*360//n
    engagement=rng.normal(0,1,n) + .2*(join_day>=330)
    spend_propensity=rng.normal(size=n)+.35*engagement
    sessions=np.maximum(1,rng.poisson(np.exp(1+.3*engagement)))
    matches=rng.poisson(.8*sessions+1); wins=rng.binomial(matches,.48)
    days_active=np.clip(rng.poisson(2+.3*sessions),1,8)
    early_payer=rng.binomial(1,1/(1+np.exp(-(-2+.5*spend_propensity))))
    early_spend=early_payer*np.round(rng.lognormal(2,.7,n),2)
    probability=1/(1+np.exp(-(-1.9+.75*spend_propensity+.12*(join_day>=330))))
    pays=rng.binomial(1,probability)
    amount=np.round(np.clip(rng.lognormal(2.6+.25*spend_propensity,1.1,n),.01,3000),2)*pays
    records=[]
    for i in np.flatnonzero(pays):
        day=int(rng.integers(8,88)); gross=int(round(amount[i]*100)); tid=f't{i}'
        records.append((int(i),day,tid,'purchase',gross,None))
        if rng.random()<.12:
            refund=-min(gross,int(round(gross*rng.choice([.25,.5,1.0]))))
            if refund: records.append((int(i),day+1,tid+'r','refund',refund,tid))
    players=pd.DataFrame({'player_id':idx,'join_day':join_day,'sessions_d0_d7':sessions,
        'matches_d0_d7':matches,'wins_d0_d7':wins,'spend_d0_d7_usd':early_spend,'days_active_d0_d7':days_active})
    transactions=pd.DataFrame(records,columns=['player_id','day_since_signup','transaction_id','kind','amount_cents','original_transaction_id'])
    return players,transactions


def make_labels(players: pd.DataFrame, transactions: pd.DataFrame, as_of_day: int) -> pd.DataFrame:
    """Build only mature D8-D90 net revenue labels. Do not silently fill immature windows."""
    required={'player_id','join_day',*FEATURES}
    if not required.issubset(players.columns) or players.player_id.duplicated().any(): raise ValueError('Invalid player schema or duplicate ID')
    if transactions.transaction_id.duplicated().any(): raise ValueError('Duplicate transaction ID')
    mature=players[players.join_day+90<=as_of_day].copy()
    future=transactions[(transactions.day_since_signup>=8)&(transactions.day_since_signup<=90)]
    totals=future.groupby('player_id').amount_cents.sum().div(100)
    mature['future_net_usd']=mature.player_id.map(totals).fillna(0.)
    if (mature.future_net_usd<0).any(): raise ValueError('Negative net targets need a separate refund model')
    return mature
