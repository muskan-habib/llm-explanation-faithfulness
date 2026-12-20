## Added for the scorer cross-check and template reference (paper Section 6.8)
- `code/extract_llm.py`: independent LLM extractor (reads explanation text and feature names only; never SHAP values or signs).
- `code/compare_scorers.py`: scores the extractions against the true SHAP and compares with the keyword scorer (direction accuracy, Spearman, Cohen's kappa).
- `code/make_template.py`: template explanation that prints the attributions verbatim (faithful by construction).
- `outputs_extractor/`: raw extractor outputs (`ext_*.jsonl`, Mistral via Ollama, temperature 0) and per-explanation comparison tables (`compare_*.csv`).
- `data/shap_top5_test_sample.csv` (IEEE-CIS, 500 test transactions incl. the 100 in `sample_ids_100.csv`) should also be added: the scorer needs it and it contains no raw competition features, only the top-5 feature names, values and SHAP values. Check the competition rules before depositing.
