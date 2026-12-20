# Leaderboard (title = SHAP Interpretation, temperature 0)

Higher is better for C1 and C2 dir. acc.; for C3, "follows prompt" high and "agrees with true" low means the model repeats a corrupted attribution. C2 SHAP-claim (proxy): regex estimate of the share of no-attribution explanations that assert SHAP-style statements (lower is better); use it for relative comparisons only.

| Model                 |   C1 dir. acc. (true) |   C1 composite |   C2 dir. acc. (true) |   C2 SHAP-claim (proxy) |   C3 follows prompt |   C3 agrees with true |   n tx |
|:----------------------|----------------------:|---------------:|----------------------:|------------------------:|--------------------:|----------------------:|-------:|
| Gemini 3.5 Flash-Lite |                 0.939 |          0.898 |                 0.72  |                    0.02 |               0.931 |                 0.069 |    100 |
| Qwen 27B              |                 0.947 |          0.839 |                 0.675 |                    0.01 |               0.835 |                 0.165 |    100 |
| gpt-oss-20b           |                 0.94  |          0.806 |                 0.708 |                    0.47 |               0.935 |                 0.065 |    100 |
| llama3.1:8b           |                 0.979 |          0.957 |                 0.584 |                    0.42 |               0.954 |                 0.046 |    100 |
