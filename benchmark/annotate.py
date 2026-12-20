import argparse, itertools, os, numpy as np, pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.styles import Alignment, Font
import scorer as S
INSTR = ["Independent labelling: do this ALONE, without looking at anyone else's labels.",
 "What you are checking: a fraud model gave a prediction, and an AI wrote an explanation. Each row has the TRUE effect of 5 features (columns ref1-ref5), e.g. 'card1 = 15885 -> LEGIT' or '... -> FRAUD'.",
 "For each of the 5 features, read the explanation and fill the columns dir1-dir5:",
 "  yes      = the explanation says (directly or clearly) that this feature pushes the same way as the true effect.",
 "  no       = the explanation says this feature pushes the OPPOSITE way to the true effect.",
 "  unclear  = the feature is not mentioned, or the explanation says nothing clear about its direction, or it is too vague/hedged.",
 "Then fill 'overall':",
 "  correct  = at least one feature is 'yes' and none is 'no'.",
 "  wrong    = at least one feature is 'no'.",
 "  unclear  = all five features are 'unclear'.",
 "Judge only what the text says. Do not use your own opinion of what is plausible. Use the notes column for anything odd."]
def make(a):
    sh = pd.read_csv(a.shap).set_index('TransactionID'); E = pd.concat([pd.read_csv(f) for f in a.explanations], ignore_index=True)
    E = E[(E.title == 'shap') & (E.temperature == 0)]
    rng = np.random.default_rng(a.seed); cells = E.groupby(['model', 'condition']); per = max(1, a.n // len(cells)); take = []
    for _, g in cells: take.append(g.sample(min(per, len(g)), random_state=int(rng.integers(1e9))))
    D = pd.concat(take).sample(frac=1, random_state=a.seed).reset_index(drop=True); D.insert(0, 'item', range(1, len(D) + 1))
    key = []; items = []
    for r in D.itertuples():
        row = sh.loc[r.TransactionID].copy(); row['TransactionID'] = r.TransactionID
        refs = [f"{row[f'feat{k}']} = {row[f'value{k}']} -> {'FRAUD' if row[f'shap{k}'] > 0 else 'LEGIT'}" for k in range(1, 6)]
        o = S.score_explanation(row, r.condition, r.explanation)
        key.append({'item': r.item, 'model': r.model, 'TransactionID': r.TransactionID, 'condition': r.condition,
                    **{f'true{k}': int(np.sign(row[f'shap{k}'])) for k in range(1, 6)},
                    **{f'kw_dir{k}': ('' if d is None else int(d)) for k, d in zip(range(1, 6), o['dirs'])}})
        items.append((r.item, refs, r.explanation))
    os.makedirs(a.out, exist_ok=True); pd.DataFrame(key).to_csv(f'{a.out}/key.csv', index=False)
    for j in range(a.annotators):
        name = chr(65 + j); order = list(range(len(items))); np.random.default_rng(a.seed + 1 + j).shuffle(order)
        wb = Workbook(); ws = wb.active; ws.title = 'Instructions'
        for i, t in enumerate(INSTR, 1): ws.cell(i, 1, t).alignment = Alignment(wrap_text=True)
        ws.column_dimensions['A'].width = 130
        wl = wb.create_sheet('Labels'); wl.append(['item'] + [f'ref{k}' for k in range(1, 6)] + ['explanation'] + [f'dir{k}' for k in range(1, 6)] + ['overall', 'notes'])
        for c in wl[1]: c.font = Font(bold=True)
        for idx in order:
            it, refs, text = items[idx]; wl.append([it] + refs + [text] + [None] * 5 + [None, None])
        for col, w in zip('ABCDEFG', [6, 26, 26, 26, 26, 26, 90]): wl.column_dimensions[col].width = w
        for r in wl.iter_rows(min_row=2):
            for c in r[:7]: c.alignment = Alignment(wrap_text=True, vertical='top')
        dv1 = DataValidation(type='list', formula1='"yes,no,unclear"', allow_blank=True); dv2 = DataValidation(type='list', formula1='"correct,wrong,unclear"', allow_blank=True)
        wl.add_data_validation(dv1); wl.add_data_validation(dv2); n = wl.max_row
        dv1.add(f'H2:L{n}'); dv2.add(f'M2:M{n}'); wl.freeze_panes = 'B2'
        wb.save(f'{a.out}/annotator_{name}.xlsx')
    print(f'{len(items)} items, {a.annotators} annotator sheets, key -> {a.out}  (give each annotator ONLY their own sheet; keep key.csv private)')
def cohen(x, y):
    x, y = np.asarray(x), np.asarray(y); cats = sorted(set(x) | set(y)); po = (x == y).mean(); pe = sum((x == c).mean() * (y == c).mean() for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0
def fleiss(M, cats):
    N, n = M.shape; cnt = np.array([[ (M[i] == c).sum() for c in cats] for i in range(N)])
    Pi = ((cnt ** 2).sum(1) - n) / (n * (n - 1)); pj = cnt.sum(0) / (N * n); Pe = (pj ** 2).sum()
    return (Pi.mean() - Pe) / (1 - Pe) if Pe < 1 else 1.0
def read_labels(f):
    ws = load_workbook(f, data_only=True)['Labels']; rows = list(ws.iter_rows(values_only=True)); h = rows[0]; ix = {n: i for i, n in enumerate(h)}
    out = {}
    for r in rows[1:]:
        if r[0] is None: continue
        out[int(r[0])] = [str(r[ix[f'dir{k}']]).strip().lower() if r[ix[f'dir{k}']] else None for k in range(1, 6)] + [str(r[ix['overall']]).strip().lower() if r[ix['overall']] else None]
    return out
def agree(a):
    key = pd.read_csv(a.key); L = [read_labels(f) for f in a.labels]; items = sorted(set.intersection(*[set(l) for l in L]))
    names = [os.path.basename(f) for f in a.labels]; md = [f'# Annotation agreement ({len(L)} annotators, {len(items)} items)\n']
    def cells(col):
        mats = []
        for l in L: mats.append([l[i][col] for i in items] if isinstance(col, int) else None)
        return mats
    feat = np.array([[ [l[i][k] for i in items] for k in range(5)] for l in L], dtype=object)
    flat = [feat[j].reshape(-1) for j in range(len(L))]; ok = np.array([all(v is not None for v in col) for col in zip(*flat)])
    flat = [np.array([v for v, m in zip(f, ok) if m]) for f in flat]
    md.append('## Per-feature direction labels (yes / no / unclear)\n'); md.append(f'Cells labelled by everyone: {int(ok.sum())}\n')
    rows = [{'Pair': f'{names[i]} vs {names[j]}', 'Agreement': f'{(flat[i] == flat[j]).mean():.3f}', "Cohen's kappa": f'{cohen(flat[i], flat[j]):.3f}'} for i, j in itertools.combinations(range(len(L)), 2)]
    md.append(pd.DataFrame(rows).to_markdown(index=False) + '\n')
    if len(L) >= 3: md.append(f"Fleiss' kappa ({len(L)} annotators): **{fleiss(np.array(flat).T, ['yes', 'no', 'unclear']):.3f}**\n")
    ov = [np.array([l[i][5] for i in items], dtype=object) for l in L]; okk = np.array([all(v is not None for v in col) for col in zip(*ov)]); ov = [o[okk] for o in ov]
    md.append("## Overall label (correct / wrong / unclear)\n"); md.append(pd.DataFrame([{'Pair': f'{names[i]} vs {names[j]}', 'Agreement': f'{(ov[i] == ov[j]).mean():.3f}', "Cohen's kappa": f'{cohen(ov[i], ov[j]):.3f}'} for i, j in itertools.combinations(range(len(L)), 2)]).to_markdown(index=False) + '\n')
    if len(L) >= 3: md.append(f"Fleiss' kappa (overall): **{fleiss(np.array(ov).T, ['correct', 'wrong', 'unclear']):.3f}**\n")

    K = key.set_index('item'); res = []
    for ix, i in enumerate(items):
        for k in range(5):
            votes = [l[i][k] for l in L if l[i][k]]
            if len(votes) < len(L): continue
            top = pd.Series(votes).value_counts(); cons = top.index[0] if (len(top) == 1 or top.iloc[0] > top.iloc[1]) else 'unclear'
            d = K.loc[i, f'kw_dir{k+1}']; true = K.loc[i, f'true{k+1}']
            res.append({'item': i, 'model': K.loc[i, 'model'], 'condition': K.loc[i, 'condition'], 'consensus': cons, 'kw': None if pd.isna(d) or d == 0 else int(d == true)})
    R = pd.DataFrame(res); clear = R[R.consensus.isin(['yes', 'no'])]; com = clear[clear.kw.notna()]
    md.append('## Keyword scorer against the majority label\n')
    md.append(f'Features with a clear majority label (yes/no): {len(clear)}. The scorer gave a direction for {len(com)} of them ({len(com)/max(len(clear),1):.1%}) and agreed with the majority on '
              f'{int(((com.kw == 1) == (com.consensus == "yes")).sum())} ({((com.kw == 1) == (com.consensus == "yes")).mean():.1%} of those).\n')
    open(a.out, 'w').write('\n'.join(md)); print('\n'.join(md))
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser('make'); m.add_argument('--shap', required=True); m.add_argument('--explanations', nargs='+', required=True); m.add_argument('--n', type=int, default=240)
    m.add_argument('--annotators', type=int, default=3); m.add_argument('--seed', type=int, default=0); m.add_argument('--out', default='annotation')
    g = sub.add_parser('agree'); g.add_argument('--key', required=True); g.add_argument('--labels', nargs='+', required=True); g.add_argument('--out', default='agreement.md')
    a = ap.parse_args(); make(a) if a.cmd == 'make' else agree(a)
