"""ランダム分割と救助者で分けた分割の差(救助者の漏れ)を測る。3 回の分割の平均"""
import pandas as pd, numpy as np, lightgbm as lgb
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import cohen_kappa_score, roc_auc_score
a=pd.read_csv('data/petfinder-adoption-prediction/train/train.csv')
a['desc_len']=a.Description.fillna('').str.len()
a['resc_n']=a.RescuerID.map(a.RescuerID.value_counts())
base=['Type','Age','Breed1','Breed2','Gender','Color1','Color2','Color3','MaturitySize','FurLength','Vaccinated','Dewormed','Sterilized','Health','Quantity','Fee','State','VideoAmt','PhotoAmt','desc_len']
prior=a.AdoptionSpeed.value_counts(normalize=True).sort_index().values
def run(splitter,feats,seed):
    oof=np.zeros(len(a))
    sp=splitter.split(a,groups=a.RescuerID) if isinstance(splitter,GroupKFold) else splitter.split(a)
    for tr,va in sp:
        m=lgb.LGBMRegressor(n_estimators=400,learning_rate=0.03,verbose=-1,random_state=seed).fit(a.iloc[tr][feats],a.AdoptionSpeed.iloc[tr]); oof[va]=m.predict(a.iloc[va][feats])
    pred=np.digitize(oof,np.quantile(oof,np.cumsum(prior)[:-1]))
    return cohen_kappa_score(a.AdoptionSpeed,pred,weights='quadratic'), roc_auc_score(a.AdoptionSpeed==4,oof)
for name,feats in [('base',base),('base+resc_n',base+['resc_n'])]:
    for sname in ['random','rescuer']:
        r=[run(KFold(5,shuffle=True,random_state=s) if sname=='random' else GroupKFold(5),feats,s) for s in range(3)]
        r=np.array(r); print(f'{name:12s} {sname:8s} QWK {r[:,0].mean():.3f}±{r[:,0].std():.3f}  AUC {r[:,1].mean():.3f}')
