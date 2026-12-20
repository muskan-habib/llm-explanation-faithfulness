import argparse, json, numpy as np, pandas as pd
from extract import rid
def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b); cats = sorted(set(a) | set(b)); po = (a == b).mean(); pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0
def ci(x, B=2000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; r = np.random.default_rng(0); bs = r.choice(x, (B, len(x))).mean(1); return x.mean(), *np.percentile(bs, [2.5, 97.5])
ap = argparse.ArgumentParser(); ap.add_argument('--scored', required=True); ap.add_argument('--shap', required=True); ap.add_argument('--ext', required=True); a = ap.parse_args()
sc = pd.read_csv(a.scored); sh = pd.read_csv(a.shap).set_index('TransactionID')
ext = {j['rid']: j['extraction'] for j in map(json.loads, open(a.ext))}; rows = []
for r in sc.itertuples():
    e = ext.get(rid(r))
    if not e: continue
    fe = {f.get('name'): f for f in e.get('features', []) if isinstance(f, dict)}; j = []
    for k in range(1, 6):
        d = {'fraud': 1, 'legit': -1}.get(str(fe.get(sh.loc[r.TransactionID, f'feat{k}'], {}).get('direction', 'none')).lower())
        if d is not None: j.append(d == np.sign(sh.loc[r.TransactionID, f'shap{k}']))
    rows.append({'model': r.model, 'condition': r.condition, 'llm_dir': np.mean(j) if j else np.nan, 'kw_dir': r.dir_acc_true, 'rid': rid(r)})
R = pd.DataFrame(rows); print(f'{len(R)} of {len(sc)} explanations have an extraction\n')
for model, g in R.groupby('model'):
    print(f'== {model}')
    for c in ['with_shap', 'no_shap', 'flipped']:
        s = g[g.condition == c]; l, k = ci(s.llm_dir), ci(s.kw_dir); print(f'  {c:10s} extractor {l[0]:.3f} [{l[1]:.3f},{l[2]:.3f}]  keyword {k[0]:.3f} [{k[1]:.3f},{k[2]:.3f}]')
    b = g.dropna(subset=['llm_dir', 'kw_dir']); x, y = (b.llm_dir >= .8).astype(int), (b.kw_dir >= .8).astype(int)
    print(f'  agreement (dir>=0.8): {(x == y).mean():.3f}, kappa {kappa(x, y):.3f}, Spearman {b.llm_dir.corr(b.kw_dir, method="spearman"):.3f}, n={len(b)}')
R.to_csv('extractor_vs_keyword.csv', index=False)
