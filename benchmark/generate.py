import argparse, os, re, sys, time, json, requests, pandas as pd
from prompts import build_prompt, TOP_K
COLS = ['model', 'TransactionID', 'true_label', 'condition', 'title', 'temperature', 'seed', 'explanation']

class Limit(Exception): pass

def call_openai(prompt, a, temp, seed, st):
    url = a.base_url.rstrip('/') + '/chat/completions'; key = os.environ.get('FB_API_KEY', '')
    for attempt in range(40):
        gap = time.time() - st['last']
        if gap < a.min_interval: time.sleep(a.min_interval - gap)
        body = {'model': a.model, 'temperature': temp, 'seed': seed, st['tok']: a.max_tokens, 'messages': [{'role': 'user', 'content': prompt}]}
        if st['effort']: body['reasoning_effort'] = st['effort']
        r = requests.post(url, headers={'Authorization': f'Bearer {key}'}, json=body, timeout=900); st['last'] = time.time()
        if r.status_code == 429:
            msg = r.text[:300]
            if re.search(r'per day|TPD|RPD|daily|month', msg, re.I): raise Limit('Daily/monthly limit reached. Run the same command later; it resumes. ' + msg)
            wait = min(float(r.headers.get('retry-after', 15)) + 2, 120); print(f'rate limit, waiting {wait:.0f}s', file=sys.stderr); time.sleep(wait); continue
        if r.status_code in (400, 422):
            t = r.text.lower()
            if 'reasoning' in t and st['effort']: st['effort'] = None; continue
            if 'max_tokens' in t and st['tok'] == 'max_tokens': st['tok'] = 'max_completion_tokens'; continue
            if 'seed' in t and 'seed' in body: a.no_seed = True
        if r.status_code in (500, 502, 503, 504): time.sleep(min(15 * (attempt + 1), 90)); continue
        if r.status_code >= 400: raise RuntimeError(f'{r.status_code}: {r.text[:300]}')
        c = r.json()['choices'][0]['message']['content'] or ''
        if isinstance(c, list): c = ''.join(p.get('text', '') for p in c if isinstance(p, dict))
        return re.sub(r'<think>.*?</think>', '', c, flags=re.S).strip()
    raise RuntimeError('too many retries')

def call_mock(prompt, a, temp, seed, st):
    feats = re.findall(r'^- (\S+) = ([^;\n]+?)(?:; SHAP = ([+-][\d.]+) \(pushes toward (\w+)\))?$', prompt, flags=re.M)
    lab = re.search(r'Model output: (\w+)', prompt).group(1)
    L = [f'Prediction Summary\nThe model classified the transaction as {lab}.', 'Interpretation']
    for f, v, s, d in feats:
        L.append(f'{f} = {v} pushes toward {d} (SHAP {s}).' if s else f'{f} = {v} looks unusual, which is somewhat suspicious.')
    return '\n'.join(L + ['Risk Assessment\nReview the transaction.', 'Limitations\nOnly five features are shown.'])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shap', required=True); ap.add_argument('--ids'); ap.add_argument('--n', type=int)
    ap.add_argument('--provider', choices=['openai', 'ollama', 'mock'], default='openai')
    ap.add_argument('--base-url', default='https://api.openai.com/v1'); ap.add_argument('--model', default='mock')
    ap.add_argument('--tag', help='model name written to the output (default: --model)')
    ap.add_argument('--conditions', nargs='+', default=['with_shap', 'no_shap', 'flipped'])
    ap.add_argument('--titles', nargs='+', default=['shap'], choices=['shap', 'neutral'])
    ap.add_argument('--temps', nargs='+', type=float, default=[0.0]); ap.add_argument('--seeds', nargs='+', type=int, default=[0])
    ap.add_argument('--min-interval', type=float, default=0.0); ap.add_argument('--max-tokens', type=int, default=2500)
    ap.add_argument('--out', default='explanations.csv'); a = ap.parse_args(); a.no_seed = False
    tag = a.tag or a.model
    if a.provider == 'ollama': a.base_url = 'http://localhost:11434/v1'
    sh = pd.read_csv(a.shap)
    if a.ids: sh = sh.set_index('TransactionID').loc[pd.read_csv(a.ids).TransactionID].reset_index()
    if a.n: sh = sh.head(a.n)
    done = set()
    if os.path.exists(a.out):
        d = pd.read_csv(a.out)
        done = {(r.model, r.TransactionID, r.condition, r.title, float(r.temperature), int(r.seed)) for r in d.itertuples()}
    st = {'last': 0.0, 'tok': 'max_tokens', 'effort': 'low' if 'gpt-oss' in a.model else None}
    fn = {'openai': call_openai, 'ollama': call_openai, 'mock': call_mock}[a.provider]

    jobs = [(t, ti, c, T, s) for t in sh.itertuples() for ti in a.titles for c in a.conditions for T in a.temps for s in (a.seeds if T > 0 else a.seeds[:1])]
    new_file = not os.path.exists(a.out); n_new = 0
    with open(a.out, 'a', newline='', encoding='utf8') as fh:
        import csv; w = csv.DictWriter(fh, COLS)
        if new_file: w.writeheader()
        for t, ti, c, T, s in jobs:
            if (tag, t.TransactionID, c, ti, float(T), s) in done: continue
            row = sh[sh.TransactionID == t.TransactionID].iloc[0]
            try: text = fn(build_prompt(row, c, ti), a, T, s, st)
            except Limit as e: print(e); break
            w.writerow({'model': tag, 'TransactionID': t.TransactionID, 'true_label': t.true_label, 'condition': c, 'title': ti, 'temperature': T, 'seed': s, 'explanation': text}); fh.flush(); n_new += 1
            if n_new % 25 == 0: print(n_new, 'new explanations written', flush=True)
    print(f'done: {n_new} new rows -> {a.out}')
if __name__ == '__main__': main()
