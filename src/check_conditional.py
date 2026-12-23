"""掲載から s 日たってまだいる子について、これから 30 日の世話の日数の見込みが当たるか(救助者で分けた CV の確率で)。
観測側は区間の中で一様に引く。予測側は web/model.js と同じ手順(区間の中は一様、91 日以降は 31-90 日のハザード)"""
import numpy as np, pandas as pd
P=np.load('data/oof_lgb_bph.npy'); m=pd.read_pickle('data/feat.pkl')['meta']; y=m.AdoptionSpeed.values
B=[(0,0),(1,7),(8,30),(31,90)]; rng=np.random.RandomState(0); H=30
def draw_T(p,n):
    k=rng.choice(5,p=p/p.sum(),size=n); T=np.zeros(n)
    for b,(lo,hi) in enumerate(B): i=k==b; T[i]=rng.randint(lo,hi+1,i.sum())
    i=k==4
    if i.any():
        s30=1-p[:3].sum(); h=max(1e-3,-np.log(min(1,max(1e-6,p[4]/max(1e-6,s30))))/60); T[i]=91+rng.exponential(1/h,i.sum())
    return T
for s in (0,10,30,60):
    pred=[];obs=[];grp=[]
    for j in range(len(y)):
        # 観測:本当の区間から一様に引いた日。s を超えている子だけ(まだいる)
        # 区間の中で日を引き、s を過ぎていた子だけ残す(区間の途中の子を全員残すと偏る)
        To=rng.randint(B[y[j]][0],B[y[j]][1]+1) if y[j]<4 else 10**4
        if To<=s: continue
        obs.append(min(To-s,H))
        T=draw_T(P[j],400); T=T[T>s]
        if len(T)==0: T=np.array([s+H])
        pred.append(np.minimum(T-s,H).mean())
    pred=np.array(pred); obs=np.array(obs); d=pd.qcut(pred,5,labels=False,duplicates='drop')
    cal=[(round(pred[d==k].mean(),1),round(obs[d==k].mean(),1)) for k in np.unique(d)]
    print(f's={s:2d}: n={len(pred)}  平均 予測 {pred.mean():.1f} / 実測 {obs.mean():.1f}   5 分位 {cal}')
