import argparse, json, os, re, sys, time, requests, pandas as pd
import scorer as S
PROMPT = """You are an annotation tool. Read the explanation below and report ONLY what it claims. Do not judge whether it is correct.

Features to check: {feats}

For each feature above, report:
- "mentioned": true if the explanation discusses that feature, else false
- "direction": what the explanation says that feature does to the fraud decision:
  "fraud" (it pushes toward / raises fraud risk), "legit" (it pushes toward legitimate / lowers risk),
  "unclear" (mentioned but no direction stated or mixed), "none" (not mentioned).
  Follow negations and comparisons carefully (e.g. "does not raise risk" = legit). Judge the direction of the FEATURE, not the overall prediction.
Also report "other_features": feature-like names in the explanation that are NOT in the list above.

Return ONLY JSON: {{"features":[{{"name":"...","mentioned":true,"direction":"fraud"}}],"other_features":[]}}

EXPLANATION:
\"\"\"
{text}
\"\"\""""
def rid(r): return f'{r.model}|{r.TransactionID}|{r.condition}|{r.title}|{r.temperature}|{r.seed}'
def call_openai(prompt, a):
    r = requests.post(a.base_url.rstrip('/') + '/chat/completions', headers={'Authorization': 'Bearer ' + os.environ.get('FB_API_KEY', '')},
        json=dict({'model': a.model, 'temperature': 0, 'messages': [{'role': 'user', 'content': prompt}]}, **({'reasoning_effort': 'low'} if 'gpt-oss' in a.model else {})), timeout=300)
    r.raise_for_status(); return r.json()['choices'][0]['message']['content']
def call_ollama(prompt, a):
    r = requests.post('http://localhost:11434/api/generate', json={'model': a.model, 'prompt': prompt, 'stream': False, 'format': 'json', 'options': {'temperature': 0}}, timeout=600)
    r.raise_for_status(); return r.json()['response']
def call_stub(prompt, a):
    feats = re.search(r'Features to check: (.*)', prompt).group(1).split(', '); text = prompt.split('EXPLANATION:\n"""\n', 1)[1].rsplit('\n"""', 1)[0]
    out = []
    for f in feats:
        m = S.mentions(text, f); d = S.direction_of(text, f) if m else None
        out.append({'name': f, 'mentioned': bool(m), 'direction': 'none' if not m else {1: 'fraud', -1: 'legit', 0: 'unclear'}[d]})
    return json.dumps({'features': out, 'other_features': []})
def parse(t):
    m = re.search(r'\{.*\}', t, flags=re.S); return json.loads(m.group(0)) if m else None
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--explanations', nargs='+', required=True); ap.add_argument('--shap', required=True)
    ap.add_argument('--provider', default='ollama', choices=['ollama', 'openai', 'stub']); ap.add_argument('--model', default='mistral'); ap.add_argument('--base-url', default='https://api.openai.com/v1')
    ap.add_argument('--out', required=True); ap.add_argument('--limit', type=int); a = ap.parse_args()
    fn = {'ollama': call_ollama, 'openai': call_openai, 'stub': call_stub}[a.provider]
    E = pd.concat([pd.read_csv(f) for f in a.explanations], ignore_index=True); sh = pd.read_csv(a.shap).set_index('TransactionID')
    if a.limit: E = E.head(a.limit)
    done = {json.loads(l)['rid'] for l in open(a.out)} if os.path.exists(a.out) else set(); n = 0
    with open(a.out, 'a') as fh:
        for r in E.itertuples():
            k = rid(r)
            if k in done: continue
            feats = [sh.loc[r.TransactionID, f'feat{j}'] for j in range(1, 6)]; res = None
            for attempt in range(6):
                try: res = parse(fn(PROMPT.format(feats=', '.join(feats), text=r.explanation), a))
                except Exception as e: print('retry', attempt, str(e)[:100], file=sys.stderr); time.sleep(5 * (attempt + 1))
                if res: break
            if res is None: continue
            fh.write(json.dumps({'rid': k, 'extraction': res}) + '\n'); fh.flush(); n += 1
    print('wrote', n, 'extractions ->', a.out)
