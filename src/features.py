"""里親データ(train のみ。test にはラベルがない)の特徴量の表を作って data/feat.pkl に保存する。
グループ:base(掲載の項目)/text(説明文の長さ・感情・TF-IDF の SVD)/img(1 枚目の写真のラベル・色・切り抜き)/resc(救助者の掲載数)"""
import json, os, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
D='data/petfinder-adoption-prediction/'
a=pd.read_csv(D+'train/train.csv')
f=pd.DataFrame(index=a.index)
base=['Type','Age','Breed1','Breed2','Gender','Color1','Color2','Color3','MaturitySize','FurLength','Vaccinated','Dewormed','Sterilized','Health','Quantity','Fee','State','VideoAmt','PhotoAmt']
for c in base: f['b_'+c]=a[c]
f['b_mixed']=((a.Breed1==307)|((a.Breed2>0)&(a.Breed2!=a.Breed1))).astype(int)
f['b_noname']=a.Name.isna().astype(int)
f['b_namelen']=a.Name.fillna('').str.len()
desc=a.Description.fillna('')
f['t_len']=desc.str.len(); f['t_words']=desc.str.split().str.len()
f['t_upper']=desc.str.count(r'[A-Z]')/(f.t_len+1)
# 感情
sc=[];mg=[];ns=[];lang=[]
for pid in a.PetID:
    p=D+f'train_sentiment/{pid}.json'
    if os.path.exists(p):
        d=json.load(open(p)); sc.append(d['documentSentiment']['score']); mg.append(d['documentSentiment']['magnitude']); ns.append(len(d['sentences'])); lang.append(1 if d['language']=='en' else 0)
    else: sc.append(np.nan); mg.append(np.nan); ns.append(0); lang.append(-1)
f['t_sent']=sc; f['t_mag']=mg; f['t_nsent']=ns; f['t_lang']=lang
tf=TfidfVectorizer(min_df=3,max_features=20000,ngram_range=(1,2),sublinear_tf=True).fit_transform(desc)
sv=TruncatedSVD(16,random_state=0).fit_transform(tf)
for i in range(16): f[f't_svd{i}']=sv[:,i]
# 写真(1 枚目)
rows=[]
for pid,t in zip(a.PetID,a.Type):
    p=D+f'train_metadata/{pid}-1.json'
    r={'i_has':0}
    if os.path.exists(p):
        m=json.load(open(p)); r['i_has']=1
        la=m.get('labelAnnotations',[])
        r['i_top']=la[0]['score'] if la else np.nan
        r['i_nlab']=len(la)
        want='dog' if t==1 else 'cat'
        r['i_match']=max([l['score'] for l in la if want in l['description']] or [0])
        ch=m.get('cropHintsAnnotation',{}).get('cropHints',[{}])[0]
        r['i_crop']=ch.get('confidence',np.nan)
        v=ch.get('boundingPoly',{}).get('vertices',[])
        if v: r['i_cropx']=max(x.get('x',0) for x in v); r['i_cropy']=max(x.get('y',0) for x in v)
        cols=m.get('imagePropertiesAnnotation',{}).get('dominantColors',{}).get('colors',[])
        if cols:
            c0=cols[0]['color']; r['i_bright']=(c0.get('red',0)+c0.get('green',0)+c0.get('blue',0))/3; r['i_dompix']=cols[0].get('pixelFraction',np.nan)
    rows.append(r)
f=pd.concat([f,pd.DataFrame(rows,index=a.index)],axis=1)
f['r_n']=a.RescuerID.map(a.RescuerID.value_counts())
meta=a[['PetID','RescuerID','AdoptionSpeed','Quantity','Type']]
pd.to_pickle({'X':f,'meta':meta},'data/feat.pkl')
print(f.shape)
