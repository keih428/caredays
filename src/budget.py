"""区間の確率から生存曲線を作り、救助者ごとの「掲載から H 日の世話の日数」の見込みと 80% の幅を出す。
幅が本当に 80% 当たるか(被覆率)を、救助者で分けた CV の確率(oof)で確かめる。
観測側は区間の中で一様に引く(区間の中の正確な日数は分からないため)。
使い方: python src/budget.py <oof の名前> [H=30]"""
import sys, numpy as np, pandas as pd
name=sys.argv[1]; H=int(sys.argv[2]) if len(sys.argv)>2 else 30
P=np.load(f'data/oof_{name}.npy'); m=pd.read_pickle('data/feat.pkl')['meta']
y=m.AdoptionSpeed.values; q=m.Quantity.values; g=m.RescuerID.values
B=[(0,0),(1,7),(8,30),(31,90)]
def sample_T(p,rng,n):
    """子ごとの確率 p(5)から引き取りの日を n 回引く。100 日超は 31-90 日の平均ハザードで延ばす"""
    k=np.array([rng.choice(5,p=pp/pp.sum(),size=n) for pp in p])  # (pets,n)
    T=np.zeros(k.shape)
    for b,(lo,hi) in enumerate(B):
        idx=k==b; T[idx]=rng.randint(lo,hi+1,idx.sum())
    idx=k==4
    if idx.any():
        S30=1-p[:,:3].sum(1); S90=p[:,4]; h=np.clip(-np.log(np.clip(S90/np.clip(S30,1e-6,None),1e-6,1))/60,1e-3,None)
        hh=np.broadcast_to(h[:,None],k.shape)[idx]
        T[idx]=91+rng.exponential(1/hh)
    return T
rng=np.random.RandomState(0); N=400
Tsim=sample_T(P,rng,N)                       # 予測の分布
care_sim=np.minimum(Tsim,H)*q[:,None]
# 観測:本当の区間の中で一様に(100 日超は H で打ち切りなので正確)
obs_draw=np.zeros((len(y),50))
for b,(lo,hi) in enumerate(B):
    i=y==b; obs_draw[i]=rng.randint(lo,hi+1,(i.sum(),50))
obs_draw[y==4]=10**4
obs_care=np.minimum(obs_draw,H)*q[:,None]
df=pd.DataFrame({'g':g})
ug,inv=np.unique(g,return_inverse=True)
n=np.bincount(inv)
sim_tot=np.zeros((len(ug),N)); np.add.at(sim_tot,inv,care_sim)
obs_tot=np.zeros((len(ug),50)); np.add.at(obs_tot,inv,obs_care)
sel=n>=5
lo,hi=np.percentile(sim_tot,[10,90],axis=1)
cov=((obs_tot>=lo[:,None])&(obs_tot<=hi[:,None])).mean(1)
print(f'{name} H={H}: rescuers(n>=5)={sel.sum()}  80% 幅の被覆率 {cov[sel].mean()*100:.1f}%  幅/見込み の中央値 {np.median((hi-lo)[sel]/sim_tot.mean(1)[sel])*100:.0f}%')
# 救助者の効果を足す:見込みとの比の対数のばらつきを、ほかの救助者から推定して幅に足す(交差で)
ratio=np.log((obs_tot.mean(1)+1)/(sim_tot.mean(1)+1))
for size_lo,size_hi in [(5,10),(10,30),(30,10**6)]:
    s=sel&(n>=size_lo)&(n<size_hi); print(f'  size {size_lo}-{size_hi}: rescuers {s.sum()}, coverage {cov[s].mean()*100:.1f}%, log ratio sd {ratio[s].std():.3f}')
sd=ratio[sel].std()
# 1 つ抜きの近似:全体の sd で乗法の誤差を足す
mult=np.exp(rng.normal(0,sd,(len(ug),N)) - sd**2/2)
sim2=sim_tot*mult
lo2,hi2=np.percentile(sim2,[10,90],axis=1)
cov2=((obs_tot>=lo2[:,None])&(obs_tot<=hi2[:,None])).mean(1)
print(f'  救助者のばらつき(sd {sd:.3f})を足すと 被覆率 {cov2[sel].mean()*100:.1f}%  幅/見込み {np.median((hi2-lo2)[sel]/sim2.mean(1)[sel])*100:.0f}%')

# 救助者の共通のずれ τ(対数の乗数)を、救助者の半分で被覆率 80% になるよう決め、残り半分で確かめる(入れ替えて 2 回)
idx=np.where(sel)[0]; rr=np.random.RandomState(1); rr.shuffle(idx); halves=[idx[:len(idx)//2],idx[len(idx)//2:]]
z=rng.normal(0,1,(len(ug),N))
def cov_at(tau,ii):
    s=sim_tot[ii]*np.exp(tau*z[ii]-tau**2/2); l,h=np.percentile(s,[10,90],axis=1)
    return ((obs_tot[ii]>=l[:,None])&(obs_tot[ii]<=h[:,None])).mean(1).mean(), np.median((h-l)/s.mean(1))
grid=np.arange(0,0.8,0.02)
for a_,b_ in [(0,1),(1,0)]:
    tau=grid[np.argmin([abs(cov_at(t,halves[a_])[0]-0.8) for t in grid])]
    c,w=cov_at(tau,halves[b_])
    print(f'  τ={tau:.2f}(半分 {a_} で決定)→ もう半分の被覆率 {c*100:.1f}%、幅/見込み {w*100:.0f}%')
