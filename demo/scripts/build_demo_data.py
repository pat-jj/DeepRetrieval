"""Assemble the data the demo page shows, from the verified scores, the rollouts and the index.

Writes demo/site/showcase.json (examples walked through step by step, with real top-10 passages)
and demo/site/explorer.json (all 2,305 dev queries). Every nDCG here comes from the rebuilt index,
which reproduces the HF provenance jsonl exactly (score_all.py checks that).

Usage: JAVA_HOME=... code/.venv/bin/python demo/scripts/build_demo_data.py
"""
import json
import math
import re
from pathlib import Path

from pyserini.analysis import Analyzer, get_lucene_analyzer
from pyserini.search.lucene import LuceneSearcher, querybuilder

ASSETS = Path("/home/lab_admin/drbm25_demo_assets")
DEMO = Path(__file__).resolve().parents[1]
SITE = DEMO / "site"
K = 10

searcher = LuceneSearcher(str(ASSETS / "index"))
searcher.set_bm25(0.9, 0.4)
analyzer = Analyzer(get_lucene_analyzer())


def analyze(text):
    return [str(t) for t in analyzer.analyze(text)]


def fix_text(s):
    """The collection is UTF-8 that was decoded as Latin-1 or cp1252 once (MS MARCO's known mojibake)."""
    for codec in ("latin-1", "cp1252"):
        try:
            return s.encode(codec).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return s


def search(query, mode, k):
    uniq = list(dict.fromkeys(analyze(query)))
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
    return searcher.search(q, k)


def ndcg(ranked, rel):
    hits = [r for r, d in enumerate(ranked[:K], 1) if d in rel]
    idcg = sum(1 / math.log2(r + 1) for r in range(1, min(len(rel), K) + 1))
    return sum(1 / math.log2(r + 1) for r in hits) / idcg


def first_rank(ranked, rel):
    return next((r for r, d in enumerate(ranked, 1) if d in rel), None)


def parse_response(text):
    """Port of drbm25.reward.parse_response: returns (query, None) or (None, reason)."""
    if "<think>" in text:
        return None, "think_reopened"
    tags = ("</think>", "<answer>", "</answer>")
    if any(text.count(t) != 1 for t in tags):
        return None, "tag_count"
    a, b, c = (text.find(t) for t in tags)
    if not a < b < c:
        return None, "tag_order"
    try:
        data = json.loads(text[b + len("<answer>"):c].strip())
    except json.JSONDecodeError:
        return None, "bad_json"
    if not isinstance(data, dict) or "query" not in data:
        return None, "no_query_key"
    if not isinstance(data["query"], str):
        return None, "query_not_string"
    return data["query"], None


def reward(fmt_err, nd):
    if fmt_err:
        return -2.0
    return 0.1 + nd if nd > 0 else 0.0


def doc_text(docid):
    raw = json.loads(searcher.doc(docid).raw())["contents"]
    return fix_text(raw)


def retrieval(query, rel):
    out = {"terms": analyze(query)}
    for mode in ("normal", "count_once"):
        hits = search(query, mode, 1000)
        ids = [h.docid for h in hits]
        out[f"ndcg_{mode}"] = ndcg(ids, rel)
        out[f"rank_{mode}"] = first_rank(ids, rel)
        if mode == "normal":
            out["top"] = [{"id": h.docid, "score": round(h.score, 2), "rel": h.docid in rel,
                           "text": doc_text(h.docid)[:260]} for h in hits[:K]]
    out["reward"] = reward(None, out["ndcg_normal"])
    return out


def think_of(text):
    return text[:text.find("</think>")].strip() if "</think>" in text else text.strip()


scored = {e["qid"]: e for e in json.loads((DEMO / "data/scored.json").read_text())}
traces = json.loads((DEMO / "data/traces.json").read_text())

showcase, dropped = [], []
for qid, by_model in traces["traces"].items():
    e = scored[qid]
    rel = frozenset(e["relevant"])
    item = {"qid": qid, "query": e["query"],
            "relevant": [{"id": d, "text": doc_text(d)[:400]} for d in e["relevant"]],
            "sources": {"original": {"rewrite": e["query"], **retrieval(e["query"], rel)}}}
    ok = True
    for name in ("untrained", "normal", "count_once"):
        text = by_model[name]
        query, err = parse_response(text)
        if name != "untrained":
            if err or query != e[name]["rewrite"]:
                ok = False  # fp16 greedy diverged from the recorded bf16 greedy rewrite
                dropped.append((qid, name, query, e[name]["rewrite"]))
                break
        src = {"response": text, "think": think_of(text), "rewrite": query, "format_error": err}
        if err:
            src.update(terms=[], ndcg_normal=0.0, ndcg_count_once=0.0, rank_normal=None,
                       rank_count_once=None, top=[], reward=-2.0)
        else:
            src.update(retrieval(query, rel))
        item["sources"][name] = src
    if ok:
        showcase.append(item)

for d in dropped:
    print("dropped (trace differs from record):", d)
print("showcase examples:", [s["qid"] for s in showcase])

# Explorer: every dev query. rank is the first relevant doc's rank (None if > 1000).
rows = []
for e in scored.values():
    r = [int(e["qid"].split("-")[1]), e["query"], e["original"]["rank_normal"],
         round(e["original"]["ndcg_normal"], 4)]
    for run in ("normal", "count_once"):
        x = e[run]
        r += [x["rewrite"] if x["format_error"] is None else None, x.get("rank_normal"),
              round(x.get("ndcg_normal", 0.0), 4)]
    rows.append(r)

SITE.mkdir(exist_ok=True)
(SITE / "showcase.json").write_text(json.dumps({"prompt_template": traces["prompt_template"],
                                                "examples": showcase}, ensure_ascii=False))
(SITE / "explorer.json").write_text("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n]\n")
multi = sum(len(e["relevant"]) > 1 for e in scored.values())
print(f"explorer rows={len(rows)} queries with >1 relevant doc={multi}")
