"""救助者で分けた 5 分割 × 3 回で、区間の確率モデルを比べる。
指標:5 区間の log loss/30 日・90 日以内の世話の日数(1 掲載あたり、匹数を掛ける)の救助者ごとの合計の誤差。
使い方: python src/evalcv.py <名前> <特徴量の接頭辞をカンマで> [lgb|cat]"""
import sys, numpy as np, pandas as pd, lightgbm as lgb, json, time
d=pd.read_pickle('data/feat.pkl'); X=d['X']; m=d['meta']; y=m.AdoptionSpeed.values
name=sys.argv[1]; pre=sys.argv[2].split(','); algo=sys.argv[3] if len(sys.argv)>3 else 'lgb'
cols=[c for c in X.columns if any(c.startswith(p+'_') for p in pre)]
# 区間の中の世話の日数(H 日で打ち切り)。区間 1:1-7、2:8-30、3:31-90、4:100+
def within(H):
    out=[]
    for lo,hi in [(0,0),(1,7),(8,30),(31,90),(101,10**6)]:
        t=np.arange(lo,min(hi,lo+2000)+1) if hi<10**6 else np.array([H])
        out.append(np.minimum(t,H).mean())
    return np.array(out)
W={H:within(H) for H in (30,90)}
groups=m.RescuerID.values; ug=np.unique(groups)
res=[]; P_all=np.zeros((3,len(y),5))
for s in range(3):
    rng=np.random.RandomState(s); fold_of=dict(zip(ug,rng.randint(0,5,len(ug)))); fo=np.array([fold_of[g] for g in groups])
    P=np.zeros((len(y),5))
    for k in range(5):
        tr=fo!=k; va=fo==k
        if algo=='lgb':
            mdl=lgb.LGBMClassifier(n_estimators=350,learning_rate=0.03,num_leaves=31,min_child_samples=30,subsample=0.8,subsample_freq=1,colsample_bytree=0.7,verbose=-1,random_state=s).fit(X[cols][tr],y[tr])
        else:
            from catboost import CatBoostClassifier
            cat=[c for c in cols if c in ('b_Breed1','b_Breed2','b_State','b_Color1')]
            mdl=CatBoostClassifier(iterations=800,learning_rate=0.05,depth=6,loss_function='MultiClass',verbose=0,random_seed=s,thread_count=6,cat_features=cat).fit(X[cols][tr],y[tr])
        P[va]=mdl.predict_proba(X[cols][va])
    P_all[s]=P
    ll=-np.mean(np.log(P[np.arange(len(y)),y]+1e-12))
    r={'seed':s,'logloss':ll}
    for H in (30,90):
        q=m.Quantity.values; obs=W[H][y]*q; pred=(P@W[H])*q
        df=pd.DataFrame({'g':groups,'o':obs,'p':pred}).groupby('g').agg(n=('o','size'),o=('o','sum'),p=('p','sum'))
        df=df[df.n>=5]; r[f'resc{H}']=float(np.median(np.abs(df.p-df.o)/df.o.clip(lower=1)))
        r[f'mae{H}']=float(np.mean(np.abs(pred-obs)))
    res.append(r)
R=pd.DataFrame(res)
print(f"{name:18s} n_feat={len(cols):3d} logloss {R.logloss.mean():.4f}±{R.logloss.std():.4f}  resc30 {R.resc30.mean()*100:.1f}%  resc90 {R.resc90.mean()*100:.1f}%  mae30 {R.mae30.mean():.2f}")
np.save(f'data/oof_{name}.npy',P_all.mean(0))
with open('logs_cv.jsonl','a') as fh: fh.write(json.dumps({'name':name,'pre':pre,'algo':algo,**R.mean().to_dict(),'ll_sd':R.logloss.std(),'t':time.strftime('%m%d %H:%M')})+'\n')
