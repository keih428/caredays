"""救助者(RescuerID)の中で比べて、ワクチン・避妊・駆虫・写真の数が引き取りの速さとどう関係するかを見る(素早い当たり)"""
import pandas as pd, numpy as np
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
from sklearn.metrics import cohen_kappa_score
a=pd.read_csv('data/petfinder-adoption-prediction/train/train.csv')
a['adopted100']=(a.AdoptionSpeed<4).astype(int)
a['desc_len']=a.Description.fillna('').str.len()
a['vacc']=(a.Vaccinated==1).astype(int); a['ster']=(a.Sterilized==1).astype(int); a['dew']=(a.Dewormed==1).astype(int)
a['photos3']=(a.PhotoAmt>=3).astype(int); a['free']=(a.Fee==0).astype(int)
feats=['Type','Age','Breed1','Breed2','Gender','Color1','Color2','Color3','MaturitySize','FurLength','Vaccinated','Dewormed','Sterilized','Health','Quantity','Fee','State','VideoAmt','PhotoAmt','desc_len']
# 予測の基準:救助者で分けた CV
oof=np.zeros(len(a)); g=a.RescuerID
for tr,va in GroupKFold(5).split(a,groups=g):
    m=lgb.LGBMRegressor(n_estimators=400,learning_rate=0.03,num_leaves=31,verbose=-1).fit(a.iloc[tr][feats],a.AdoptionSpeed.iloc[tr])
    oof[va]=m.predict(a.iloc[va][feats])
cut=np.quantile(oof,np.cumsum(a.AdoptionSpeed.value_counts(normalize=True).sort_index().values)[:-1])
pred=np.digitize(oof,cut)
print('grouped CV QWK',round(cohen_kappa_score(a.AdoptionSpeed,pred,weights='quadratic'),3))
from sklearn.metrics import roc_auc_score
print('AUC (not adopted in 100d)',round(roc_auc_score(a.AdoptionSpeed==4,oof),3))
# 救助者の中の比較(固定効果):同じ救助者・同じ種で、処置ありとなしの差
b=a[a.RescuerID.map(a.RescuerID.value_counts())>=5].copy()
print('rows in rescuers with >=5 pets',len(b))
for t in ['vacc','ster','dew','photos3','free']:
    d=b.copy()
    d['y']=d.AdoptionSpeed; 
    # 救助者×種の平均を引く
    grp=d.groupby(['RescuerID','Type'])
    yd=d.y-grp.y.transform('mean'); td=d[t]-grp[t].transform('mean')
    agd=d.Age-grp.Age.transform('mean')
    X=np.c_[td,agd]; ok=np.abs(td)>0
    beta=np.linalg.lstsq(X[ok],yd[ok],rcond=None)[0]
    raw=d.groupby(t).y.mean().diff().iloc[-1]
    print(f'{t:8s} raw diff {raw:+.3f}  within-rescuer {beta[0]:+.3f}  (n varying {ok.sum()})')
