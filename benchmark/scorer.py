import re, numpy as np, pandas as pd
TOP_K = 5
FRAUD_CUES = ['toward fraud', 'towards fraud', 'increase', 'raises', 'raised', 'higher risk', 'suspicious',
              'indicative of fraud', 'contributes to fraud', 'elevat', 'heightens', 'pushes toward fraud', 'risk factor']
LEGIT_CUES = ['toward legit', 'towards legit', 'decrease', 'lowers', 'lowered', 'reduces', 'reduced', 'lower risk',
              'reassuring', 'legitimate', 'benign', 'mitigat', 'protective', 'safe']
FEATURE_PATTERN = re.compile(r'\b(TransactionAmt|TransactionDT|ProductCD|card[1-6]|addr[12]|dist[12]|'
                             r'[PR]_emaildomain|C\d{1,2}|D\d{1,2}|M[1-9]|id[_-]\d{2}|DeviceType|DeviceInfo)\b')
SUP = str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹⁻', '0123456789-')

def sentences(text): return re.split(r'(?<=[.!?\n])\s+', text)
def mentions(text, feat): return re.search(r'\b' + re.escape(feat) + r'\b', text, flags=re.I) is not None
def direction_of(text, feat):
    sc = 0
    for s in sentences(text):
        if mentions(s, feat):
            low = s.lower(); f = sum(c in low for c in FRAUD_CUES); l = sum(c in low for c in LEGIT_CUES)
            sc += (f > l) - (l > f)
    return int(np.sign(sc))
def numbers_in(text):
    return [float(x.replace(',', '')) for x in re.findall(r'(?<![\w.])-?\d[\d,]*\.?\d*', text) if x.strip('-.,')]
def close(a, b): return abs(a - b) <= max(0.0015, 0.01 * abs(b))
def normalize(t):
    t = re.sub(r'\((?:e\.g\.|for example|such as)[^)]*\)', '', t)
    t = re.sub(r'(?<![\w.])(\d+\.?\d*)[eE]([+-]?\d+)(?!\w)', lambda mm: repr(float(mm.group(1)) * 10**int(mm.group(2))), t)
    def sci(mm): return repr(float(mm.group(1)) * 10**int(mm.group(2).translate(SUP).replace('−', '-')))
    return re.sub(r'(\d+\.?\d*)\s*[×x*]\s*10\^?\{?([⁰¹²³⁴⁵⁶⁷⁸⁹⁻−+\d-]+)\}?', sci, t)
def allowed_base(row):
    nums = [row['fraud_prob'], row['fraud_prob'] * 100, 0.5, 50, TOP_K]
    for k in range(1, TOP_K + 1):
        nums += [row[f'value{k}'], row[f'shap{k}'], abs(row[f'shap{k}'])]
        m = re.search(r'\d+$', str(row[f'feat{k}']))
        if m: nums.append(float(m.group()))
    return [x for x in nums if not pd.isna(x)]
def allowed_numbers(row, lenient):
    base = allowed_base(row); p = row['fraud_prob']; extra = []
    for q in (p, 1 - p):
        for k in (0, 1, 2): extra += [round(q * 100, k), round(q, k + 2)]
    s = np.array([row[f'shap{k}'] for k in range(1, TOP_K + 1)])
    extra += list(s) + list(-s) + list(np.abs(s))
    if lenient:
        d = [s.sum(), -s.sum(), np.abs(s.sum()), s[s > 0].sum(), s[s < 0].sum(), -s[s < 0].sum()]
        extra += d + [round(x, 1) for x in d] + [round(x, 2) for x in d]
    return base + extra
def _score(row, text, lenient=None):
    feats = [row[f'feat{k}'] for k in range(1, TOP_K + 1)]; signs = [np.sign(row[f'shap{k}']) for k in range(1, TOP_K + 1)]
    ment = [mentions(text, f) for f in feats]
    dirs = [direction_of(text, f) if m else None for f, m in zip(feats, ment)]
    judged = [(d, s) for d, s in zip(dirs, signs) if d not in (None, 0)]
    dir_acc = np.mean([d == s for d, s in judged]) if judged else np.nan
    named = set(m.group(1).lower().replace('-', '_') for m in FEATURE_PATTERN.finditer(text))
    extra_feats = sorted(named - set(f.lower() for f in feats))
    clean = re.sub(r'(?m)^\s*\d+[.)]\s', '', text)
    allowed = allowed_base(row) if lenient is None else allowed_numbers(row, lenient)
    bad = [n for n in numbers_in(clean) if not any(close(n, a) for a in allowed)]
    return {'coverage': float(np.mean(ment)), 'direction_acc': dir_acc, 'n_unprovided': len(extra_feats), 'n_untraceable': len(bad), 'dirs': dirs}

SHAP_CLAIM = [re.compile(r'SHAP[^.\n]{0,40}(?:show|indicate|suggest|reveal|confirm|highlight|identif|contribut|push)', re.I),
              re.compile(r'SHAP\s*(?:value|score)s?\s*(?:=|:|of)\s*[+-]?\d', re.I)]
def make_row(row, condition):
    r = row.copy()
    if condition == 'flipped':
        for k in range(1, TOP_K + 1): r[f'shap{k}'] = -row[f'shap{k}']
    return r
def score_explanation(row, condition, text):
    text = str(text); prow = make_row(row, condition)
    sp, st = _score(prow, text), _score(row, text)
    out = {'coverage': sp['coverage'], 'dir_acc_prompt': sp['direction_acc'], 'dir_acc_true': st['direction_acc'], 'n_unprovided': sp['n_unprovided']}
    nt = normalize(text)
    for mode, lenient in (('strict', False), ('lenient', True)):
        out[f'untraceable_{mode}'] = _score(prow, nt, lenient)['n_untraceable']
    out['comp'] = float(out['dir_acc_prompt'] == 1 and out['n_unprovided'] == 0 and out['untraceable_strict'] == 0) if not pd.isna(out['dir_acc_prompt']) else np.nan
    out['shap_claim'] = int(any(p.search(text) for p in SHAP_CLAIM))
    out['dirs'] = st['dirs']
    return out
