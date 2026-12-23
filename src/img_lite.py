"""1 枚目の写真から、ブラウザでも同じに計算できる簡単な数字を出す(web/imgfeat.js と同じ手順)。
64x64 に縮め(最近傍ではなく平均)、輝度・彩度・64 色に量子化したときの最多の色の割合・隣り合う画素の輝度差の平均"""
import numpy as np, pandas as pd, os
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
D='data/petfinder-adoption-prediction/train_images/'
def feat(pid):
    p=D+f'{pid}-1.jpg'
    if not os.path.exists(p): return [np.nan]*8
    im=Image.open(p).convert('RGB'); w,h=im.size
    a=np.asarray(im.resize((64,64),Image.BOX),dtype=np.float32)/255
    r,g,b=a[...,0],a[...,1],a[...,2]
    lum=0.299*r+0.587*g+0.114*b
    mx=a.max(-1); mn=a.min(-1); sat=np.where(mx>0,(mx-mn)/np.maximum(mx,1e-6),0)
    qz=(np.minimum((a*4).astype(int),3)); code=qz[...,0]*16+qz[...,1]*4+qz[...,2]
    dom=np.bincount(code.ravel(),minlength=64).max()/4096
    edge=(np.abs(np.diff(lum,axis=0)).mean()+np.abs(np.diff(lum,axis=1)).mean())/2
    return [w,h,w/h,lum.mean(),lum.std(),sat.mean(),dom,edge]
if __name__=='__main__':
    meta=pd.read_pickle('data/feat.pkl')['meta']
    with ProcessPoolExecutor(3) as ex: rows=list(ex.map(feat,meta.PetID,chunksize=64))
    df=pd.DataFrame(rows,columns=['p_w','p_h','p_aspect','p_lum','p_lumsd','p_sat','p_dom','p_edge'])
    d=pd.read_pickle('data/feat.pkl'); d['X']=pd.concat([d['X'].drop(columns=[c for c in d['X'].columns if c.startswith('p_')]),df],axis=1)
    pd.to_pickle(d,'data/feat.pkl'); print(df.describe().round(3).T)
