import argparse, json, os, re, sys, time, requests, pandas as pd
K = 5
PROMPT = """You are an annotation tool. Read the explanation below and report ONLY what it claims. Do not judge whether it is correct.

Features to check: {feats}

For each feature above, report:
- "mentioned": true if the explanation discusses that feature, else false
- "direction": what the explanation says that feature does to the fraud decision:
  "fraud" (it pushes toward / raises fraud risk), "legit" (it pushes toward legitimate / lowers risk),
  "unclear" (mentioned but no direction stated or mixed), "none" (not mentioned).
  Follow negations and comparisons carefully (e.g. "does not raise risk" = legit).
Also report "other_features": feature-like names in the explanation that are NOT in the list above.

Return ONLY JSON: {{"features":[{{"name":"...","mentioned":true,"direction":"fraud"}}],"other_features":["..."]}}

EXPLANATION:
\"\"\"
{text}
\"\"\""""

def call_openai(prompt, a):
    r = requests.post(a.base_url.rstrip('/') + '/chat/completions',
        headers={'Authorization': 'Bearer ' + os.environ.get('LLM_API_KEY', '')},
        json=dict({'model': a.model, 'temperature': 0, 'messages': [{'role': 'user', 'content': prompt}]}, **({'reasoning_effort': 'low'} if 'gpt-oss' in a.model else {})), timeout=300)
    r.raise_for_status(); return r.json()['choices'][0]['message']['content']

def call_ollama(prompt, a):
    r = requests.post('http://localhost:11434/api/generate',
        json={'model': a.model, 'prompt': prompt, 'stream': False, 'format': 'json', 'options': {'temperature': 0}}, timeout=600)
    r.raise_for_status(); return r.json()['response']

def call_stub(prompt, a):
    sys.path.insert(0, a.repo_code); import step2_llm_faithfulness as m
    feats = re.search(r'Features to check: (.*)', prompt).group(1).split(', ')
    text = prompt.split('EXPLANATION:\n"""\n', 1)[1].rsplit('\n"""', 1)[0]
    out = []
    for f in feats:
        ment = m.mentions(text, f); d = m.direction_of(text, f) if ment else None
        out.append({'name': f, 'mentioned': bool(ment), 'direction': 'none' if not ment else {1: 'fraud', -1: 'legit', 0: 'unclear'}[d]})
    return json.dumps({'features': out, 'other_features': []})

def parse(txt):
    m = re.search(r'\{.*\}', txt, flags=re.S)
    return json.loads(m.group(0)) if m else None

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--outputs', required=True); ap.add_argument('--shap', required=True)
    ap.add_argument('--provider', default='openai', choices=['openai', 'ollama', 'stub'])
    ap.add_argument('--model', default=''); ap.add_argument('--base-url', default='https://api.openai.com/v1')
    ap.add_argument('--out', required=True); ap.add_argument('--limit', type=int)
    ap.add_argument('--repo-code', default='/home/claude/muskan-habib/llm-explanation-faithfulness/code')
    a = ap.parse_args()
    fn = {'openai': call_openai, 'ollama': call_ollama, 'stub': call_stub}[a.provider]
    df = pd.read_csv(a.outputs); sh = pd.read_csv(a.shap).set_index('TransactionID')
    if a.limit: df = df.head(a.limit)
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out): j = json.loads(l); done.add((j['TransactionID'], j['condition']))
    with open(a.out, 'a') as fh:
        for r in df.itertuples():
            if (r.TransactionID, r.condition) in done: continue
            feats = [sh.loc[r.TransactionID, f'feat{k}'] for k in range(1, K + 1)]
            prompt = PROMPT.format(feats=', '.join(feats), text=r.explanation)
            res = None
            for attempt in range(6):
                try: res = parse(fn(prompt, a))
                except Exception as e:
                    print('retry', attempt, str(e)[:120], file=sys.stderr); time.sleep(5 * (attempt + 1))
                if res: break
            fh.write(json.dumps({'TransactionID': int(r.TransactionID), 'condition': r.condition, 'extraction': res}) + '\n'); fh.flush()
