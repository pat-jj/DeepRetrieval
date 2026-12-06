# DeepRetrieval BM25 demo

An interactive page for the course presentation. It steps through real rollouts of the two PPO
checkpoints ([normal](https://huggingface.co/objones25/drbm25-qwen2.5-3b-normal),
[count_once](https://huggingface.co/objones25/drbm25-qwen2.5-3b-count_once)) on MS MARCO-Science:
query → `<think>` → rewrite → BM25 terms → top 10 → reward. It also shows the reward curve, the
repeated-term loophole that `count_once` closes, the headline results, and all 2,305 test queries.

## Present it

```bash
python3 -m http.server -d demo/site 8000     # then open http://localhost:8000
```

The page loads `showcase.json` and `explorer.json` with `fetch`, so opening `index.html`
directly from disk does not work. Keys: ← → step through the pipeline, 1–8 pick an example,
U / N / C switch between the untrained, normal and count_once models. It needs internet only for
the Geist web font (system fonts are used otherwise).

## Where the numbers come from

- `data/{normal,count_once}/`: each HF repo's `provenance/` (report, manifest, per-query test eval).
  The headline figures and statistics on the page are from `report.md`.
- `data/scored.json`: `scripts/score_all.py` rebuilds the BM25 index and re-scores every query.
  It reproduces every recorded nDCG@10 (2,305 queries × 2 runs × 2 scoring modes, 0 mismatches)
  and the 0.3877 baseline.
- `data/traces.json`: `scripts/generate_traces.py` regenerates full responses greedily with the
  exact training prompt (HF transformers, fp16, because the GTX 1080 Ti has no bf16). Evaluation used greedy
  vLLM in bf16, so `scripts/build_demo_data.py` keeps a trained trace only if it ends in the
  recorded rewrite (1 of 16 differed and was dropped).
- `site/showcase.json`, `site/explorer.json`: built by `scripts/build_demo_data.py`.

## Rebuild from scratch

Large files live outside the repo: the models in `~/models/`, and the corpus and index in
`~/drbm25_demo_assets/`.

```bash
# models
for m in normal count_once; do code/.venv/bin/hf download objones25/drbm25-qwen2.5-3b-$m --local-dir ~/models/drbm25-qwen2.5-3b-$m; done
code/.venv/bin/hf download Qwen/Qwen2.5-3B-Instruct --revision aa8e72537993ba99e69dfaafa59ed015b17504d1 --local-dir ~/models/Qwen2.5-3B-Instruct
# corpus (DeepRetrieval/datasets @ 44eb799: raw_data/msmarco/collection_800k.tsv, msmarco_science/dev.jsonl) -> ~/drbm25_demo_assets/raw/
# convert the TSV to JsonCollection lines in ~/drbm25_demo_assets/jsonl/, then index:
export JAVA_HOME=~/.jdk/jdk-21.0.13.1+2
code/.venv/bin/python -m pyserini.index.lucene --collection JsonCollection --input ~/drbm25_demo_assets/jsonl \
  --index ~/drbm25_demo_assets/index --generator DefaultLuceneDocumentGenerator --threads 8 \
  --storePositions --storeDocvectors --storeRaw
code/.venv/bin/python demo/scripts/score_all.py
CUDA_VISIBLE_DEVICES=1 code/.venv/bin/python demo/scripts/generate_traces.py
code/.venv/bin/python demo/scripts/build_demo_data.py
```

Note: the published checkpoints' safetensors files lack the `format` metadata that transformers
4.47 expects, so `from_pretrained` fails on them. `generate_traces.py` loads the tensors directly.
