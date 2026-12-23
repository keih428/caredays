"""ブラウザ用に書き出す:LightGBM の木(簡潔な配列)、特徴量の順、ラベル、τ、費用の初期値、デモの救助者 3 人。
デモの子は配布データの実在の行(審査用のデモの中だけで使う。主催の許可:Discussion 769579)"""
import json, numpy as np, pandas as pd, lightgbm as lgb
D='data/petfinder-adoption-prediction/'
d=pd.read_pickle('data/feat.pkl'); X=d['X']; meta=d['meta']; y=meta.AdoptionSpeed.values
from config import PREFIXES
cols=[c for c in X.columns if c.startswith(PREFIXES)]
mdl=lgb.LGBMClassifier(n_estimators=200,learning_rate=0.05,num_leaves=15,min_child_samples=30,subsample=0.8,subsample_freq=1,colsample_bytree=0.7,verbose=-1,random_state=0).fit(X[cols],y)
dm=mdl.booster_.dump_model()
def conv(n):
    if 'leaf_value' in n: return round(n['leaf_value'],6)
    return [n['split_feature'],round(n['threshold'],6),1 if n['default_left'] else 0,conv(n['left_child']),conv(n['right_child'])]
trees=[conv(t['tree_structure']) for t in dm['tree_info']]
model={'features':[c for c in cols],'num_class':5,'trees':trees}
json.dump(model,open('web/model.json','w'),separators=(',',':'))
lab=lambda f,k,v: dict(pd.read_csv(D+f)[[k,v]].values.tolist())
labels={'breed':{int(k):v for k,v in lab('breed_labels.csv','BreedID','BreedName').items()},'state':{int(k):v for k,v in lab('state_labels.csv','StateID','StateName').items()},'color':{int(k):v for k,v in lab('color_labels.csv','ColorID','ColorName').items()}}
a=pd.read_csv(D+'train/train.csv')
# デモの救助者:掲載 15〜40 件、犬猫が混ざる、州が違う 3 人
rc=a.RescuerID.value_counts(); cand=rc[(rc>=15)&(rc<=40)].index
rng=np.random.RandomState(7); picked=[]; seen=set()
for r in rng.permutation(cand):
    sub=a[a.RescuerID==r]; st=sub.State.mode()[0]
    if st in seen or sub.Type.nunique()<2: continue
    picked.append(r); seen.add(st)
    if len(picked)==3: break
names=['Rescuer A','Rescuer B','Rescuer C']
demo=[]
for nm,r in zip(names,picked):
    sub=a[a.RescuerID==r].head(24)
    pets=[]
    for _,row in sub.iterrows():
        pets.append({'id':row.PetID,'name':(row.Name if isinstance(row.Name,str) and len(row.Name)<24 else 'No name'),
                     'x':{c:(None if pd.isna(X.loc[row.name,c]) else float(X.loc[row.name,c])) for c in cols},
                     'listed_days':int(rng.randint(0,75))})
    allr=a[a.RescuerID==r]   # 新しい子に使う実績:この救助者の全部の掲載
    hist={'h_n':int(len(allr)),'h_mean':float(allr.AdoptionSpeed.mean()),'h_slow':float((allr.AdoptionSpeed==4).mean())}
    demo.append({'name':nm,'state':labels['state'].get(int(sub.State.mode()[0]),''),'pets':pets,'hist':hist})
# 初めての救助者(実績なし):別の救助者の子を使い、実績の列を空にする
for r in rng.permutation(cand):
    if r in picked: continue
    sub=a[a.RescuerID==r]; st=sub.State.mode()[0]
    if st in seen: continue
    sub=sub.head(12); pets=[]
    for _,row in sub.iterrows():
        x={c:(None if (pd.isna(X.loc[row.name,c]) or c.startswith('h_')) else float(X.loc[row.name,c])) for c in cols}
        pets.append({'id':row.PetID,'name':(row.Name if isinstance(row.Name,str) and len(row.Name)<24 else 'No name'),'x':x,'listed_days':int(rng.randint(0,40))})
    demo.append({'name':'Rescuer D','state':labels['state'].get(int(st),''),'pets':pets,'hist':{},'first_time':True})
    break
cfg={'checkout_url':'https://caredays-checkout.keih428.workers.dev','tau30':0.22,'daily_cost':{'cat':6,'dog':9},'vet':{'vaccine':150,'deworm':30,'sterilise_cat':200,'sterilise_dog':400}}
json.dump({'labels':labels,'demo':demo,'cfg':cfg},open('web/data.json','w'),separators=(',',':'))
# 確認用:Python の確率(JS の実装と合わせる)
chk=mdl.predict_proba(X[cols].iloc[:3]); json.dump({'x':[{c:(None if pd.isna(v) else float(v)) for c,v in X[cols].iloc[i].items()} for i in range(3)],'p':chk.round(6).tolist()},open('web/check.json','w'))
import os; print({f:os.path.getsize('web/'+f) for f in os.listdir('web')})
