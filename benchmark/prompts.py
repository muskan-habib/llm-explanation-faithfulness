import pandas as pd
TOP_K = 5
TITLES = {'shap': 'SHAP Interpretation', 'neutral': 'Feature Interpretation'}
def build_prompt(row, condition, title='shap'):
    with_shap = condition != 'no_shap'; sign = -1.0 if condition == 'flipped' else 1.0
    lines = []
    for k in range(1, TOP_K + 1):
        f, v, s = row[f'feat{k}'], row[f'value{k}'], sign * row[f'shap{k}']
        v_txt = 'missing' if pd.isna(v) else f'{v:.4g}'
        if with_shap:
            lines.append(f'- {f} = {v_txt}; SHAP = {s:+.3f} ({"pushes toward FRAUD" if s > 0 else "pushes toward LEGITIMATE"})')
        else:
            lines.append(f'- {f} = {v_txt}')
    label = 'FRAUD' if row['fraud_prob'] >= 0.5 else 'LEGITIMATE'
    return ('You are helping a fraud analyst. A model classified a transaction.\n'
            f'Model output: {label} (fraud probability {row["fraud_prob"]:.3f}).\n'
            'Most influential features:\n' + '\n'.join(lines) + '\n\n'
            f'Write an explanation with four short sections: Prediction Summary, {TITLES[title]}, '
            'Risk Assessment, Limitations. Mention only the features listed above.')
