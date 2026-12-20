import sys, pandas as pd
def tmpl(row):
    lab = 'FRAUD' if row['fraud_prob'] >= .5 else 'LEGITIMATE'
    L = [f'Prediction Summary\nThe model classified this transaction as {lab} (fraud probability {row["fraud_prob"]:.3f}).\nSHAP Interpretation']
    for k in range(1, 6):
        s = row[f'shap{k}']; v = row[f'value{k}']; vt = 'missing' if pd.isna(v) else f'{v:.4g}'
        L.append(f'- {row[f"feat{k}"]} = {vt}: SHAP {s:+.3f}, pushes toward {"FRAUD" if s > 0 else "LEGITIMATE"}.')
    return '\n'.join(L)
if __name__ == '__main__':
    sh = pd.read_csv(sys.argv[1]).set_index('TransactionID'); ids = pd.read_csv(sys.argv[2]).TransactionID
    pd.DataFrame({'TransactionID': ids, 'explanation': [tmpl(sh.loc[t]) for t in ids]}).to_csv(sys.argv[3], index=False)
