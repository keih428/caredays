"""引き取りまでの区間(0/1-7/8-30/31-90/100+日)を多クラスの確率で予測し、
1 匹ずつの「世話の日数の見込み」と、救助者ごとの合計の当たり方を測る(救助者で分けた CV)。
100 日超は 100 日で打ち切る(以後は観測されない)"""
import pandas as pd, numpy as np, lightgbm as lgb
from sklearn.model_selection import GroupKFold
a=pd.read_csv('data/petfinder-adoption-prediction/train/train.csv')
a['desc_len']=a.Description.fillna('').str.len()
feats=['Type','Age','Breed1','Breed2','Gender','Color1','Color2','Color3','MaturitySize','FurLength','Vaccinated','Dewormed','Sterilized','Health','Quantity','Fee','State','VideoAmt','PhotoAmt','desc_len']
mid=np.array([0,4,19,60.5,100])   # 区間の代表値(日)。100+ は打ち切りの 100
a['days']=mid[a.AdoptionSpeed]*a.Quantity  # 1 掲載に複数匹ある場合は匹数を掛ける
P=np.zeros((len(a),5))
for tr,va in GroupKFold(5).split(a,groups=a.RescuerID):
    m=lgb.LGBMClassifier(n_estimators=300,learning_rate=0.03,verbose=-1).fit(a.iloc[tr][feats],a.AdoptionSpeed.iloc[tr])
    P[va]=m.predict_proba(a.iloc[va][feats])
a['pred_days']=(P@mid)*a.Quantity
prior_days=(a.AdoptionSpeed.value_counts(normalize=True).sort_index().values@mid)
a['naive_days']=prior_days*a.Quantity
ll=-np.mean(np.log(P[np.arange(len(a)),a.AdoptionSpeed]+1e-12)); ll0=-np.mean(np.log(a.AdoptionSpeed.value_counts(normalize=True).sort_index().values[a.AdoptionSpeed]))
print(f'log loss model {ll:.3f} vs prior {ll0:.3f}')
# 較正:予測の 10 分位ごとの平均
a['dec']=pd.qcut(a.pred_days/a.Quantity,10,labels=False)
print(a.groupby('dec').apply(lambda d:pd.Series({'pred':(d.pred_days/d.Quantity).mean(),'obs':(d.days/d.Quantity).mean()})).round(1).T.to_string())
# 救助者ごとの合計(掲載 5 件以上)
r=a.groupby('RescuerID').agg(n=('days','size'),obs=('days','sum'),pred=('pred_days','sum'),naive=('naive_days','sum'))
r=r[r.n>=5]
for c in ['pred','naive']:
    e=(r[c]-r.obs)/r.obs.clip(lower=1)
    print(f'rescuer totals ({len(r)} rescuers) {c}: median abs % err {np.median(np.abs(e))*100:.1f}%, corr {np.corrcoef(r[c],r.obs)[0,1]:.3f}')
