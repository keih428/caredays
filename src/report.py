"""デモで使うモデル(base 特徴量、木 200・葉 15)の検証を 1 か所で行い、web/metrics.json に書く。
- 救助者で分けた CV とランダム分割の QWK・log loss(3 回)
- 予測した世話の日数(最初の 100 日)の 10 分位ごとの予測と実測
- 30 日の予算の 80% の幅の被覆率:子を独立に足した場合/救助者の共通のずれ τ を足した場合(半分で決めて残り半分で測る)"""
import json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import cohen_kappa_score
d=pd.read_pickle('data/feat.pkl'); X=d['X']; m=d['meta']; y=m.AdoptionSpeed.values; q=m.Quantity.values; g=m.RescuerID.values
from config import PREFIXES
cols=[c for c in X.columns if c.startswith(PREFIXES)]
prior=np.bincount(y)/len(y)
params=dict(n_estimators=200,learning_rate=0.05,num_leaves=15,min_child_samples=30,subsample=0.8,subsample_freq=1,colsample_bytree=0.7,verbose=-1)
def cv(split,seed):
    if split=='rescuer':
        ug=np.unique(g); fo=dict(zip(ug,np.random.RandomState(seed).randint(0,5,len(ug)))); fold=np.array([fo[x] for x in g])
    else: fold=np.random.RandomState(seed).randint(0,5,len(y))
    P=np.zeros((len(y),5))
    for k in range(5):
        tr=fold!=k; P[fold==k]=lgb.LGBMClassifier(**params,random_state=seed).fit(X[cols][tr],y[tr]).predict_proba(X[cols][fold==k])
    return P
def qwk(P):
    e=P@np.arange(5); pred=np.digitize(e,np.quantile(e,np.cumsum(prior)[:-1])); return cohen_kappa_score(y,pred,weights='quadratic')
ll=lambda P:-np.mean(np.log(P[np.arange(len(y)),y]))
out={'n_listings':int(len(y)),'n_rescuers':int(len(np.unique(g)))}
Ps={s:[cv(s,i) for i in range(3)] for s in ('random','rescuer')}
for s in Ps: out[f'qwk_{s}']=round(float(np.mean([qwk(P) for P in Ps[s]])),3); out[f'logloss_{s}']=round(float(np.mean([ll(P) for P in Ps[s]])),3)
out['logloss_prior']=round(float(-np.mean(np.log(prior[y]))),3)
P=np.mean(Ps['rescuer'],0)
mid100=np.array([0,4,19,60.5,100])
pe=P@mid100; ob=mid100[y]; dec=pd.qcut(pe,10,labels=False)
out['deciles']=[[round(float(pe[dec==k].mean()),1),round(float(ob[dec==k].mean()),1)] for k in range(10)]
# 被覆率(30 日)
H=30; rng=np.random.RandomState(0); N=400; B=[(0,0),(1,7),(8,30),(31,90)]
k=np.array([rng.choice(5,p=p/p.sum(),size=N) for p in P]); T=np.zeros(k.shape)
for b,(lo,hi) in enumerate(B): i=k==b; T[i]=rng.randint(lo,hi+1,i.sum())
T[k==4]=10**4
care=np.minimum(T,H)*q[:,None]
od=np.zeros((len(y),50))
for b,(lo,hi) in enumerate(B): i=y==b; od[i]=rng.randint(lo,hi+1,(i.sum(),50))
od[y==4]=10**4; oc=np.minimum(od,H)*q[:,None]
ug,inv=np.unique(g,return_inverse=True); n=np.bincount(inv)
st=np.zeros((len(ug),N)); np.add.at(st,inv,care); ot=np.zeros((len(ug),50)); np.add.at(ot,inv,oc)
sel=np.where(n>=5)[0]; z=rng.normal(0,1,(len(ug),N))
def cov(tau,ii):
    s=st[ii]*np.exp(tau*z[ii]-tau**2/2); lo,hi=np.percentile(s,[10,90],axis=1)
    return float(((ot[ii]>=lo[:,None])&(ot[ii]<=hi[:,None])).mean()), float(np.median((hi-lo)/s.mean(1)))
out['rescuers_eval']=int(len(sel))
out['coverage_independent']=round(cov(0,sel)[0],3)
r=np.random.RandomState(1); idx=sel.copy(); r.shuffle(idx); hv=[idx[:len(idx)//2],idx[len(idx)//2:]]
grid=np.arange(0,0.8,0.02); res=[]
for a,b in [(0,1),(1,0)]:
    tau=grid[np.argmin([abs(cov(t,hv[a])[0]-0.8) for t in grid])]; c,w=cov(tau,hv[b]); res.append({'tau':round(float(tau),2),'coverage':round(c,3),'width':round(w,2)})
out['coverage_shared']=res
out['tau_used']=round(float(np.mean([x['tau'] for x in res])),2)
# 救助者の合計の誤差(30 日、掲載 5 件以上):実績を使う版と使わない版
def resc_err(P):
    mid=np.array([0,4,19,30,30]); pe=(P@mid)*q; ob=mid[y]*q
    df=pd.DataFrame({'g':g,'p':pe,'o':ob}).groupby('g').agg(n=('o','size'),p=('p','sum'),o=('o','sum')); df=df[df.n>=5]
    return float(np.median(np.abs(df.p-df.o)/df.o.clip(lower=1)))
out['rescuer_error_30_with_history']=round(resc_err(P),3)
cols_nohist=[c for c in cols if not c.startswith('h_')]
def cv2(seed):
    ug=np.unique(g); fo=dict(zip(ug,np.random.RandomState(seed).randint(0,5,len(ug)))); fold=np.array([fo[x] for x in g]); Q=np.zeros((len(y),5))
    for k in range(5):
        tr=fold!=k; Q[fold==k]=lgb.LGBMClassifier(**params,random_state=seed).fit(X[cols_nohist][tr],y[tr]).predict_proba(X[cols_nohist][fold==k])
    return Q
Q=np.mean([cv2(i) for i in range(3)],0)
out['logloss_rescuer_no_history']=round(float(ll(Q)),3)
out['rescuer_error_30_no_history']=round(resc_err(Q),3)
pri=np.tile(prior,(len(y),1)); out['rescuer_error_30_prior']=round(resc_err(pri),3)
hist=X['h_n'].values>0; out['share_with_history']=round(float(hist.mean()),3)
def tau_fit(PP,seed=0):
    rg=np.random.RandomState(seed)
    kk=np.array([rg.choice(5,p=p/p.sum(),size=N) for p in PP]); TT=np.zeros(kk.shape)
    for b,(lo,hi) in enumerate(B): i=kk==b; TT[i]=rg.randint(lo,hi+1,i.sum())
    TT[kk==4]=10**4
    st2=np.zeros((len(ug),N)); np.add.at(st2,inv,np.minimum(TT,H)*q[:,None])
    def cv_(tau,ii):
        s=st2[ii]*np.exp(tau*z[ii]-tau**2/2); lo,hi=np.percentile(s,[10,90],axis=1)
        return float(((ot[ii]>=lo[:,None])&(ot[ii]<=hi[:,None])).mean()), float(np.median((hi-lo)/s.mean(1)))
    res=[]
    for a,b in [(0,1),(1,0)]:
        tau=grid[np.argmin([abs(cv_(t,hv[a])[0]-0.8) for t in grid])]; c,w=cv_(tau,hv[b]); res.append({'tau':round(float(tau),2),'coverage':round(c,3),'width':round(w,2)})
    return round(cv_(0,sel)[0],3),res
ci,res_first=tau_fit(Q)
out['first_time']={'coverage_independent':ci,'coverage_shared':res_first,'tau':round(float(np.mean([x['tau'] for x in res_first])),2)}
json.dump(out,open('web/metrics.json','w'),indent=1)
print(json.dumps(out,indent=1))
