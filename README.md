# argrep

Essay scoring with different argument representations.

Python 3.10+ and an OpenAI-compatible chat endpoint.

```sh
python -m pip install 'FlagEmbedding==1.4.2' 'transformers==4.57.6' 'scipy>=1.11,<2'
```

Input is JSONL with string fields `id`, `prompt_id`, `prompt`, and `essay`, plus a `scores` object keyed by trait. See `python score.py --help` for trait names. Scores are 1–4 in half-point steps.

Supply your own gold graphs in JSONL with the matching essay `id` and a `graph` object. Nodes `n` have an integer ID `i`, verbatim text `t`, and role `y` (`major_claim`, `claim`, or `premise`). Links `a` have a conclusion ID `c`, source IDs `p`, and relation `r` (`support` or `attack`).

Set `OPENAI_BASE_URL` and `OPENAI_API_KEY` as needed. Choose a model for each step.

```sh
python graphs.py normalize essays.jsonl gold.jsonl normalized.jsonl --model "$NORMALIZE_MODEL"
python graphs.py audit essays.jsonl gold.jsonl audit.jsonl --model "$AUDIT_MODEL"
python retrieve.py essays.jsonl demos.jsonl --audits audit.jsonl
python score.py essays.jsonl demos.jsonl scores.jsonl --exact gold.jsonl --normalized normalized.jsonl --model "$SCORE_MODEL"
python evaluate.py scores.jsonl -o metrics.json
```

Each script lists its options with `--help`.
