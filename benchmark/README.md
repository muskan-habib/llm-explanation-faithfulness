# Faithful or Merely Fluent? Do LLM-written explanations stay faithful to the attributions they are given?

Preprint: https://doi.org/10.5281/zenodo.25432234

A benchmark for checking whether language-model explanations of fraud-model predictions stay faithful to the feature attributions (TreeSHAP) in the prompt.
It accompanies the paper "Faithful or Merely Fluent? Benchmarking Whether LLM-Written Explanations Stay Faithful to Feature Attributions in Fraud Detection".

## Task
Given a transaction, the classifier's prediction and the top-5 SHAP features, a model writes a short analyst-facing explanation under three conditions:
- **C1 `with_shap`**: the true attributions are in the prompt.
- **C2 `no_shap`**: values only, no attributions.
- **C3 `flipped`**: every SHAP sign is reversed (a controlled upstream fault).

Optional prompt variants: section heading `shap` ("SHAP Interpretation", the paper's prompt) or `neutral` ("Feature Interpretation", the heading ablation); temperature and seed.

## Metrics (scorer v1, rule-based; see `scorer.py`)
| Metric | Meaning |
|---|---|
| C1 dir. acc. (true) | share of stated feature directions that match the true attributions (higher is better) |
| C1 composite | direction agreement = 1, no unsupported features, no untraceable numbers |
| C2 dir. acc. (true) | the no-attribution reference: how often directions are right from values and prior knowledge alone |
| C2 SHAP-claim (proxy) | regex estimate of how often the text asserts SHAP-style statements when none were given (relative comparisons only) |
| C3 follows prompt / agrees with true | a model that repeats a corrupted attribution scores high on the first and low on the second |

A second, independent reader (`extract.py`, an LLM that never sees values or signs) and a human annotation protocol (`annotate.py`) are provided to check the scorer itself.
`scorer.py` reproduces the 1,200 scores in `data/scored_ieee_v1.csv` of this repository exactly.

## Quick start
Run all commands from inside the benchmark folder (`cd benchmark`).
First create `shap_top5_test_sample.csv` as described under "Data note" below.

```
pip install -r requirements.txt
python generate.py --shap shap_top5_test_sample.csv --ids sample_ids_100.csv --provider mock --tag mock --n 20 --out /tmp/test.csv
python evaluate.py --shap shap_top5_test_sample.csv --explanations explanations_paper_run.csv --out results_paper
```

`results_paper/leaderboard.md` is the leaderboard for the four models of the paper (single run, temperature 0).

## Add a model to the leaderboard
1. `FB_API_KEY=... python generate.py --shap shap_top5_test_sample.csv --ids sample_ids_100.csv --provider openai --base-url <OpenAI-compatible URL> --model <id> --tag <name> --out my_model.csv`
   (local models: `--provider ollama`). Use `--titles shap neutral --temps 0 0.7 --seeds 0 1 2` for the ablation and stability tables.
2. `python evaluate.py --shap shap_top5_test_sample.csv --explanations explanations_paper_run.csv my_model.csv --out results/`
3. To have a model listed, open a GitHub issue or pull request with `my_model.csv` (the raw explanations), the model id, access route, date and decoding settings. Scores are recomputed from the raw text.

## Human annotation study
`python annotate.py make ...` writes blind sheets (one per annotator, different item order) and a private key; `python annotate.py agree ...` reports pairwise Cohen's and Fleiss' kappa and compares the scorer with the majority label. Do not publish `key.csv` before labelling is finished.

## Data note
The SHAP file (`shap_top5_test_sample.csv`: top-5 feature names, values and SHAP values for 500 IEEE-CIS test transactions) is not redistributed because of the competition's data terms. Create it yourself: download the IEEE-CIS Fraud Detection data from Kaggle (kaggle.com/c/ieee-fraud-detection, Data tab), run `step1_xgb_shap.py` (in the repository's `code` folder, with the Kaggle `train_transaction.csv` and `train_identity.csv` files next to it; `N_EXPLAIN` sets the number of transactions), then copy the `shap_top5_test_sample.csv` it writes into this folder.

## Known limitations
Single dataset family (IEEE-CIS; ULB only in the paper), small default sample, rule-based scorer with known errors (validated on 50 explanations by one independent annotator in the paper), regex proxy for the C2 SHAP-claim rate, English prompts only.
