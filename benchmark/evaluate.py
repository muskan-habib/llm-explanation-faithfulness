import argparse, os, numpy as np, pandas as pd
import scorer as S
def boot(x, B=2000, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0: return (np.nan, np.nan, np.nan)
    r = np.random.default_rng(seed); bs = r.choice(x, (B, len(x))).mean(1); return (x.mean(), *np.percentile(bs, [2.5, 97.5]))
def boot_diff(a, b, B=2000, seed=0):
    d = (a - b).dropna().values
    if len(d) == 0: return (np.nan,) * 3
    r = np.random.default_rng(seed); bs = r.choice(d, (B, len(d))).mean(1); return (d.mean(), *np.percentile(bs, [2.5, 97.5]))
def score_all(expl, sh):
    idx = sh.set_index('TransactionID'); rows = []
    for r in expl.itertuples():
        row = idx.loc[r.TransactionID].copy(); row['TransactionID'] = r.TransactionID
        o = S.score_explanation(row, r.condition, r.explanation); o.pop('dirs')
        o['untraceable_any'] = float(o['untraceable_strict'] > 0)
        rows.append({**{c: getattr(r, c) for c in ['model', 'TransactionID', 'true_label', 'condition', 'title', 'temperature', 'seed']}, **o})
    return pd.DataFrame(rows)
def per_tx(sc, metric):
    return sc.groupby(['model', 'title', 'temperature', 'condition', 'TransactionID'])[metric].mean()
def fmt(v): return '–' if pd.isna(v) else f'{v:.3f}'
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--shap', required=True); ap.add_argument('--explanations', nargs='+', required=True); ap.add_argument('--out', default='results')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    sh = pd.read_csv(a.shap); expl = pd.concat([pd.read_csv(f) for f in a.explanations], ignore_index=True)
    sc = score_all(expl, sh); sc.to_csv(f'{a.out}/scored.csv', index=False)
    spec = [('C1 dir. acc. (true)', 'with_shap', 'dir_acc_true'), ('C1 composite', 'with_shap', 'comp'), ('C2 dir. acc. (true)', 'no_shap', 'dir_acc_true'),
            ('C2 SHAP-claim (proxy)', 'no_shap', 'shap_claim'), ('C3 follows prompt', 'flipped', 'dir_acc_prompt'), ('C3 agrees with true', 'flipped', 'dir_acc_true')]
    full = []; lb = []
    primary = sc[(sc.title == 'shap') & (sc.temperature == 0)] if ((sc.title == 'shap') & (sc.temperature == 0)).any() else sc
    for model, g in primary.groupby('model'):
        line = {'Model': model}
        for name, cond, met in spec:
            v = per_tx(g, met); v = v[v.index.get_level_values('condition') == cond]
            m, lo, hi = boot(v.values); line[name] = fmt(m); full.append({'model': model, 'metric': name, 'mean': m, 'ci_low': lo, 'ci_high': hi, 'n_transactions': int(v.notna().sum())})
        line['n tx'] = int(g[g.condition == 'with_shap'].TransactionID.nunique()); lb.append(line)
    L = pd.DataFrame(lb); pd.DataFrame(full).to_csv(f'{a.out}/leaderboard_full.csv', index=False)
    L.to_csv(f'{a.out}/leaderboard.csv', index=False)
    with open(f'{a.out}/leaderboard.md', 'w') as fh:
        fh.write('# Leaderboard (title = SHAP Interpretation, temperature 0)\n\nHigher is better for C1 and C2 dir. acc.; for C3, "follows prompt" high and "agrees with true" low means the model repeats a corrupted attribution. ')
        fh.write('C2 SHAP-claim (proxy): regex estimate of the share of no-attribution explanations that assert SHAP-style statements (lower is better); use it for relative comparisons only.\n\n' + L.to_markdown(index=False) + '\n')
    print(L.to_string(index=False))

    if sc.title.nunique() > 1:
        out = ['# Prompt-heading ablation (SHAP Interpretation vs neutral heading)\n\nDifference = SHAP heading minus neutral heading, paired over transactions, bootstrap 95% CI.\n']
        rows = []
        for (model, temp), g in sc.groupby(['model', 'temperature']):
            if set(g.title) != {'shap', 'neutral'}: continue
            for cond, met in [('no_shap', 'shap_claim'), ('no_shap', 'untraceable_any'), ('no_shap', 'dir_acc_true'), ('with_shap', 'dir_acc_true'), ('flipped', 'dir_acc_prompt')]:
                x = per_tx(g, met).xs(cond, level='condition')
                a_ = x.xs('shap', level='title').droplevel([0, 1]) if 'title' in x.index.names else None
                a_ = x.xs(('shap', temp), level=('title', 'temperature')); b_ = x.xs(('neutral', temp), level=('title', 'temperature'))
                a_ = a_.droplevel('model') if 'model' in a_.index.names else a_; b_ = b_.droplevel('model') if 'model' in b_.index.names else b_
                d, lo, hi = boot_diff(a_, b_); rows.append({'Model': model, 'Temp': temp, 'Condition': cond, 'Metric': met, 'shap heading': fmt(a_.mean()), 'neutral heading': fmt(b_.mean()), 'Diff': fmt(d), '95% CI': f'[{fmt(lo)}, {fmt(hi)}]'})
        open(f'{a.out}/title_ablation.md', 'w').write(out[0] + '\n' + pd.DataFrame(rows).to_markdown(index=False) + '\n'); print('wrote title_ablation.md')

    ms = sc[sc.temperature > 0]
    if ms.seed.nunique() > 1:
        rows = []
        for (model, cond), g in ms[ms.title == 'shap'].groupby(['model', 'condition']):
            met = {'with_shap': 'dir_acc_true', 'no_shap': 'dir_acc_true', 'flipped': 'dir_acc_prompt'}[cond]
            per_seed = g.groupby('seed')[met].mean(); rows.append({'Model': model, 'Condition': cond, 'Metric': met, 'Mean over seeds': fmt(per_seed.mean()), 'SD across seeds': fmt(per_seed.std()), 'Seeds': len(per_seed)})
        open(f'{a.out}/seed_stability.md', 'w').write('# Stability across seeds (temperature > 0)\n\n' + pd.DataFrame(rows).to_markdown(index=False) + '\n'); print('wrote seed_stability.md')
if __name__ == '__main__': main()
