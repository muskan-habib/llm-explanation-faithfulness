import argparse, json, numpy as np, pandas as pd
K = 5
def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b); cats = sorted(set(a) | set(b))
    po = (a == b).mean(); pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0
def ci(x, B=2000, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; rng = np.random.default_rng(seed)
    bs = [rng.choice(x, len(x)).mean() for _ in range(B)]; return x.mean(), *np.percentile(bs, [2.5, 97.5])
ap = argparse.ArgumentParser()
ap.add_argument('--outputs'); ap.add_argument('--shap'); ap.add_argument('--ext'); ap.add_argument('--model', default='model')
a = ap.parse_args()
df = pd.read_csv(a.outputs); sh = pd.read_csv(a.shap).set_index('TransactionID')
ext = {(j['TransactionID'], j['condition']): j['extraction'] for j in map(json.loads, open(a.ext))}
rows, pairs = [], []
for r in df.itertuples():
    e = ext.get((r.TransactionID, r.condition))
    if not e: continue
    fe = {f.get('name'): f for f in e.get('features', []) if isinstance(f, dict)}
    ment, judged = [], []
    for k in range(1, K + 1):
        f = sh.loc[r.TransactionID, f'feat{k}']; sg = np.sign(sh.loc[r.TransactionID, f'shap{k}'])
        x = fe.get(f, {}); dirn = str(x.get('direction', 'none')).lower(); ment.append(bool(x.get('mentioned', dirn not in ('none', ''))))
        d = {'fraud': 1, 'legit': -1}.get(dirn)
        if d is not None: judged.append(d == sg)
    rows.append(dict(TransactionID=r.TransactionID, condition=r.condition, llm_cov=np.mean(ment),
                     llm_dir=np.mean(judged) if judged else np.nan, kw_cov=r.coverage_top5, kw_dir=r.dir_acc_true,
                     llm_unprov=len(e.get('other_features', [])), kw_unprov=r.n_unprovided_features))
R = pd.DataFrame(rows)
print(f'== {a.model}: n={len(R)} explanations scored by extractor ==')
print('\nMean direction accuracy vs TRUE attributions (95% bootstrap CI)')
for c in ['with_shap', 'no_shap', 'flipped']:
    s = R[R.condition == c]
    print(f'{c:10s} LLM-extractor {ci(s.llm_dir)[0]:.3f} [{ci(s.llm_dir)[1]:.3f},{ci(s.llm_dir)[2]:.3f}]   keyword {ci(s.kw_dir)[0]:.3f} [{ci(s.kw_dir)[1]:.3f},{ci(s.kw_dir)[2]:.3f}]   coverage LLM {s.llm_cov.mean():.3f} kw {s.kw_cov.mean():.3f}')
b = R.dropna(subset=['llm_dir', 'kw_dir'])
print(f'\nPer-explanation agreement: Spearman(dir)={b.llm_dir.corr(b.kw_dir, method="spearman"):.3f}; '
      f'mean |diff|={np.abs(b.llm_dir - b.kw_dir).mean():.3f}; explanations where scorers differ by >=0.4: {(np.abs(b.llm_dir - b.kw_dir) >= 0.4).sum()} of {len(b)}')

x, y = (b.llm_dir >= 0.8).astype(int), (b.kw_dir >= 0.8).astype(int)
print(f'Binary faithful (dir>=0.8): agreement {(x == y).mean():.3f}, Cohen kappa {kappa(x, y):.3f}')
print('\nDo the headline conclusions survive? (C1 > C2 > C3 on direction accuracy)')
m = R.groupby('condition')[['llm_dir', 'kw_dir']].mean().round(3); print(m)
R.to_csv(f'compare_{a.model}.csv', index=False)
print('\nDisagreement cases saved to compare_%s.csv (sort by |llm_dir-kw_dir|, hand-check ~50).' % a.model)
