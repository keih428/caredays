"""Kaggle の公開ノートブック(英語)を src の処理から組み立てる。Kaggle ではデータは /kaggle/input/petfinder-ai-fur-good/ 、手元では data/"""
import nbformat as nbf
nb=nbf.v4.new_notebook(); C=[]
md=lambda t:C.append(nbf.v4.new_markdown_cell(t)); code=lambda t:C.append(nbf.v4.new_code_cell(t))
md("""# CareDays: forecasting how many care days a rescue will need

This notebook builds and checks the model behind **CareDays**, a fundraising tool for PetFinder.my rescuers. Instead of asking supporters to sponsor one animal, a rescuer shows how many *care days* (food, shelter, daily care for one animal) their animals will need over the next 30 days, with an honest range.

What this notebook shows, end to end:
1. Adoption speed as a time-to-event problem (five intervals, censored at 100 days).
2. Validation on **held-out rescuers**, and how much a random split overstates accuracy.
3. Calibration of predicted care days.
4. Whether the 80% range for a rescuer's monthly total really holds 80% of the time, and the shared rescuer factor that fixes it.
5. A rescuer's track record, which matters more for the monthly total than any per-animal feature.
6. What the data cannot support: treatments and photos look *harmful* because of reverse causation.
7. Export of the small model that runs in the browser.""")
code("""import os, json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import cohen_kappa_score
from PIL import Image
import glob
hits = glob.glob('/kaggle/input/**/petfinder-adoption-prediction/train/train.csv', recursive=True) + glob.glob('*data/petfinder-adoption-prediction/train/train.csv') + glob.glob('../data/petfinder-adoption-prediction/train/train.csv')
BASE = hits[0].replace('train/train.csv', '')
a = pd.read_csv(BASE + 'train/train.csv')
y = a.AdoptionSpeed.values; g = a.RescuerID.values; q = a.Quantity.values
print(a.shape, 'rescuers:', a.RescuerID.nunique())
print('Share by interval (same day, 1-7, 8-30, 31-90, not within 100 days):', np.round(np.bincount(y) / len(y), 3))""")
md("""## Features
Only what a rescuer can type into a listing, plus simple numbers from the main photo that the browser can compute the same way (size, brightness, saturation, share of the most common colour, edge strength). Google Vision labels help a little more but are not available for a new listing, so we leave them out.""")
code(open('src/img_lite.py').read().split("if __name__=='__main__':")[0].replace("D='data/petfinder-adoption-prediction/train_images/'","D=BASE+'train_images/'"))
code("""base = ['Type','Age','Breed1','Breed2','Gender','Color1','Color2','Color3','MaturitySize','FurLength','Vaccinated','Dewormed','Sterilized','Health','Quantity','Fee','State','VideoAmt','PhotoAmt']
X = pd.DataFrame({'b_' + c: a[c] for c in base})
X['b_mixed'] = ((a.Breed1 == 307) | ((a.Breed2 > 0) & (a.Breed2 != a.Breed1))).astype(int)
X['b_noname'] = a.Name.isna().astype(int); X['b_namelen'] = a.Name.fillna('').str.len()
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(4) as ex: P_ = list(ex.map(feat, a.PetID))
for i, c in enumerate(['p_w','p_h','p_aspect','p_lum','p_lumsd','p_sat','p_dom','p_edge']): X[c] = [r[i] for r in P_]
# Track record: other listings by the same rescuer, leaving out likely littermates (same species, age and breed)
key = a.RescuerID + '|' + a.Type.astype(str) + '|' + a.Age.astype(str) + '|' + a.Breed1.astype(str)
ys = pd.Series(y, dtype=float); gs = a.RescuerID
n2 = gs.map(gs.value_counts()) - key.map(key.value_counts())
X['h_n'] = n2
X['h_mean'] = np.where(n2 > 0, (ys.groupby(gs).transform('sum') - ys.groupby(key).transform('sum')) / n2.clip(lower=1), np.nan)
s4 = (ys == 4)
X['h_slow'] = np.where(n2 > 0, (s4.groupby(gs).transform('sum') - s4.groupby(key).transform('sum')) / n2.clip(lower=1), np.nan)
X.shape""")
md("## Validation: hold out whole rescuers")
code("""cols = [c for c in X.columns if c.startswith(('b_','p_','h_'))]
prior = np.bincount(y) / len(y)
params = dict(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1)
def cv(split, seed, use=cols):
    if split == 'rescuer':
        ug = np.unique(g); fo = dict(zip(ug, np.random.RandomState(seed).randint(0, 5, len(ug)))); fold = np.array([fo[x] for x in g])
    else: fold = np.random.RandomState(seed).randint(0, 5, len(y))
    P = np.zeros((len(y), 5))
    for k in range(5):
        tr = fold != k
        P[fold == k] = lgb.LGBMClassifier(**params, random_state=seed).fit(X[use][tr], y[tr]).predict_proba(X[use][fold == k])
    return P
def qwk(P):
    e = P @ np.arange(5); return cohen_kappa_score(y, np.digitize(e, np.quantile(e, np.cumsum(prior)[:-1])), weights='quadratic')
ll = lambda P: -np.mean(np.log(P[np.arange(len(y)), y]))
nohist = [c for c in cols if not c.startswith('h_')]
for split in ('random', 'rescuer'):
    Ps = [cv(split, s, nohist) for s in range(3)]
    print(f'{split:8s} split, no track record: QWK {np.mean([qwk(P) for P in Ps]):.3f}  log loss {np.mean([ll(P) for P in Ps]):.3f}')
P = np.mean([cv('rescuer', s) for s in range(3)], 0)
print(f'rescuer split, with track record: QWK {qwk(P):.3f}  log loss {ll(P):.3f}  (prior {-np.mean(np.log(prior[y])):.3f})')""")
md("## Calibration of predicted care days (first 100 days)")
code("""mid = np.array([0, 4, 19, 60.5, 100]); pe = P @ mid; ob = mid[y]
dec = pd.qcut(pe, 10, labels=False)
pd.DataFrame({'predicted': [pe[dec == k].mean() for k in range(10)], 'observed': [ob[dec == k].mean() for k in range(10)]}).round(1)""")
md("""## Does the 80% range for a rescuer's month hold?
For each rescuer with five or more listings we simulate adoption days for every animal, sum the care days over 30 days and take the 10th-90th percentile. The observed side draws the exact day uniformly inside the recorded interval.""")
code("""H, N = 30, 400; rng = np.random.RandomState(0); B = [(0,0),(1,7),(8,30),(31,90)]
k = np.array([rng.choice(5, p=p / p.sum(), size=N) for p in P]); T = np.zeros(k.shape)
for b, (lo, hi) in enumerate(B): i = k == b; T[i] = rng.randint(lo, hi + 1, i.sum())
T[k == 4] = 1e4
od = np.zeros((len(y), 50))
for b, (lo, hi) in enumerate(B): i = y == b; od[i] = rng.randint(lo, hi + 1, (i.sum(), 50))
od[y == 4] = 1e4
ug, inv = np.unique(g, return_inverse=True); n = np.bincount(inv)
st = np.zeros((len(ug), N)); np.add.at(st, inv, np.minimum(T, H) * q[:, None])
ot = np.zeros((len(ug), 50)); np.add.at(ot, inv, np.minimum(od, H) * q[:, None])
sel = np.where(n >= 5)[0]; z = rng.normal(0, 1, (len(ug), N))
def cov(tau, ii):
    s = st[ii] * np.exp(tau * z[ii] - tau ** 2 / 2); lo, hi = np.percentile(s, [10, 90], axis=1)
    return ((ot[ii] >= lo[:, None]) & (ot[ii] <= hi[:, None])).mean(), np.median((hi - lo) / s.mean(1))
print('animals summed independently: coverage %.1f%%' % (100 * cov(0, sel)[0]))
r = np.random.RandomState(1); idx = sel.copy(); r.shuffle(idx); halves = [idx[:len(idx)//2], idx[len(idx)//2:]]
grid = np.arange(0, 0.8, 0.02)
for a_, b_ in [(0, 1), (1, 0)]:
    tau = grid[np.argmin([abs(cov(t, halves[a_])[0] - 0.8) for t in grid])]
    c, w = cov(tau, halves[b_]); print(f'shared rescuer factor tau={tau:.2f} tuned on one half -> other half coverage {100*c:.1f}%, width {100*w:.0f}% of forecast')""")
md("""## What the data cannot tell us
Within the same rescuer and species, adjusting for age, vaccinated, sterilised and well-photographed animals wait **longer**. Animals that wait long get vaccinated and photographed while they wait, so these fields record history, not causes. CareDays therefore budgets vet work as a cost and never claims it speeds adoption.""")
code("""b = a[a.RescuerID.map(a.RescuerID.value_counts()) >= 5].copy()
b['vacc'] = (b.Vaccinated == 1).astype(int); b['ster'] = (b.Sterilized == 1).astype(int); b['photos3'] = (b.PhotoAmt >= 3).astype(int)
for t in ['vacc', 'ster', 'photos3']:
    grp = b.groupby(['RescuerID', 'Type'])
    yd = b.AdoptionSpeed - grp.AdoptionSpeed.transform('mean'); td = b[t] - grp[t].transform('mean'); ad = b.Age - grp.Age.transform('mean')
    ok = td.abs() > 0
    beta = np.linalg.lstsq(np.c_[td[ok], ad[ok]], yd[ok], rcond=None)[0][0]
    print(f'{t:8s} raw difference {b.groupby(t).AdoptionSpeed.mean().diff().iloc[-1]:+.3f}  within rescuer {beta:+.3f}  (positive = slower)')""")
md("## Export the browser model")
code("""final = lgb.LGBMClassifier(**params, random_state=0).fit(X[cols], y)
def conv(n):
    if 'leaf_value' in n: return round(n['leaf_value'], 6)
    return [n['split_feature'], round(n['threshold'], 6), 1 if n['default_left'] else 0, conv(n['left_child']), conv(n['right_child'])]
model = {'features': cols, 'num_class': 5, 'trees': [conv(t['tree_structure']) for t in final.booster_.dump_model()['tree_info']]}
json.dump(model, open('model.json', 'w'), separators=(',', ':'))
print('model.json', os.path.getsize('model.json') // 1024, 'KB')""")
nb['cells']=C; nb.metadata['kernelspec']={'name':'python3','display_name':'Python 3','language':'python'}; nb.metadata['language_info']={'name':'python'}; nbf.write(nb,'notebooks/caredays.ipynb'); print('cells',len(C))
