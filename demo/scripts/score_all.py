"""Score every dev query (original + both trained rewrites) on the rebuilt index.

Checks the rebuilt index against the nDCG@10 recorded in the HF provenance jsonl, and writes
demo/data/scored.json: per query, the relevant doc's rank (up to 1000) and nDCG@10 for the
original query and each rewrite, in both BM25 scoring modes.

Run with code/.venv/bin/python and JAVA_HOME set (see demo/README.md).
"""
import json
import math
import sys
from pathlib import Path

from pyserini.analysis import Analyzer, get_lucene_analyzer
from pyserini.search.lucene import LuceneSearcher, querybuilder

ASSETS = Path("/home/lab_admin/drbm25_demo_assets")
DEMO = Path(__file__).resolve().parents[1]
K1, B, K, DEEP = 0.9, 0.4, 10, 1000

searcher = LuceneSearcher(str(ASSETS / "index"))
searcher.set_bm25(K1, B)
analyzer = Analyzer(get_lucene_analyzer())


def analyze(text):
    return [str(t) for t in analyzer.analyze(text)]


def search(query, mode):
    terms = analyze(query)
    uniq = list(dict.fromkeys(terms))
    if not uniq:
        return []
    if mode == "normal":
        q = query
    else:
        builder = querybuilder.get_boolean_query_builder()
        should = querybuilder.JBooleanClauseOccur.should.value
        for t in uniq:
            builder.add(querybuilder.JTermQuery(querybuilder.JTerm("contents", t)), should)
        q = builder.build()
    return [h.docid for h in searcher.search(q, DEEP)]


def ndcg(ranked, rel):
    hits = [r for r, d in enumerate(ranked[:K], 1) if d in rel]
    dcg = sum(1 / math.log2(r + 1) for r in hits)
    idcg = sum(1 / math.log2(r + 1) for r in range(1, min(len(rel), K) + 1))
    return dcg / idcg


def first_rank(ranked, rel):
    return next((r for r, d in enumerate(ranked, 1) if d in rel), None)


def load_records(path):
    rows = [json.loads(l) for l in path.open()]
    return {r["qid"]: r for r in rows if "qid" in r}


dev = [json.loads(l) for l in (ASSETS / "raw" / "dev.jsonl").open()]
recs = {
    "normal": load_records(DEMO / "data/normal/trained-normal.jsonl"),
    "count_once": load_records(DEMO / "data/count_once/trained-count_once.jsonl"),
}

out, mismatches = [], 0
for i, row in enumerate(dev, 1):
    qid = f"dev-{i}"
    rel = frozenset(str(d) for d in row["docs_id"])
    entry = {"qid": qid, "query": row["question"], "relevant": sorted(rel),
             "original": {"terms": analyze(row["question"])}}
    for mode in ("normal", "count_once"):
        ranked = search(row["question"], mode)
        entry["original"][f"ndcg_{mode}"] = ndcg(ranked, rel)
        entry["original"][f"rank_{mode}"] = first_rank(ranked, rel)
    for run, rows in recs.items():
        r = rows[qid]
        assert r["query_text"] == row["question"], qid
        e = {"rewrite": r["rewrite_text"], "format_error": r["format_error"], "terms": r["terms"],
             "think_chars": r["think_chars"]}
        if r["rewrite_text"] is not None and r["format_error"] is None:
            if analyze(r["rewrite_text"]) != r["terms"]:
                print("TERMS MISMATCH", qid, run, analyze(r["rewrite_text"]), r["terms"], file=sys.stderr)
            for mode in ("normal", "count_once"):
                ranked = search(r["rewrite_text"], mode)
                e[f"ndcg_{mode}"] = ndcg(ranked, rel)
                e[f"rank_{mode}"] = first_rank(ranked, rel)
                if abs(e[f"ndcg_{mode}"] - r[f"ndcg_{mode}"]) > 1e-6:
                    mismatches += 1
                    print("NDCG MISMATCH", qid, run, mode, e[f"ndcg_{mode}"], r[f"ndcg_{mode}"], file=sys.stderr)
        entry[run] = e
    out.append(entry)

orig = sum(e["original"]["ndcg_normal"] for e in out) / len(out)
print(f"queries={len(out)} original nDCG@10 normal={orig:.4f} (report: 0.3877) mismatches={mismatches}")
for run in recs:
    vals = [e[run].get("ndcg_normal", 0.0) for e in out]
    print(f"trained-{run} nDCG@10 normal={sum(vals) / len(vals):.4f}")
(DEMO / "data/scored.json").write_text(json.dumps(out))
