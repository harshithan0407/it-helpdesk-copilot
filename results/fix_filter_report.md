# Fix filter evaluation

- Labelled answers: 600 (random sample of unique English IT answers)
- Real fixes: 54 (9%)
- Labels: LLM for all, human-checked: 0 (human label used where given)

| Method | precision | recall | f1 | kept |
|---|---|---|---|---|
| keyword rule (old) | 0.168 | 0.444 | 0.244 | 0.238 |
| classifier (5-fold CV) | 0.531 | 0.315 | 0.395 | 0.053 |
| keep everything | 0.090 | 1.000 | 0.165 | 1.000 |
