"""Count each keyword of a model-written BM25 query once (opt-in reward variant).

Anserini's default bag-of-words query, used by pyserini's `LuceneSearcher.search` and
`batch_search` for a plain query string, boosts every analyzed term by the number of times it
occurs in the query (`BagOfWordsQueryGenerator`, anserini 0.22):

    "flu flu flu vaccine"  ->  flu^3 vaccine^1

So a policy can raise a term's BM25 weight by repeating it. `dedup_query_terms` rewrites the
query so that every analyzed term occurs once. The reward then scores each distinct keyword
once, and repetition earns nothing.

Term identity is decided by the searcher's analyzer (lowercasing, English stopwords, Porter
stemming), because that is what Anserini counts: "Cancer cancers CANCER" is one term.
"""
import re
from collections.abc import Callable

Analyze = Callable[[str], list[str]]

_WORD_PIECE = re.compile(r"\w+")

_lucene_analyze: Analyze | None = None


def lucene_analyze() -> Analyze:
    """The analyze function of pyserini's default English analyzer (the one LuceneSearcher uses).

    Built lazily: pyserini starts a JVM on import, and the caller has already imported
    utils.java_init and pyserini.search. A failure here is infrastructure, not a bad query,
    so callers obtain this outside their score-the-query try block.
    """
    global _lucene_analyze
    if _lucene_analyze is None:
        from pyserini.analysis import Analyzer, get_lucene_analyzer
        _lucene_analyze = Analyzer(get_lucene_analyzer()).analyze
    return _lucene_analyze


def dedup_query_terms(query: str, analyze: Analyze) -> str:
    """Return `query` with repeated keywords removed, so each analyzed term occurs once.

    Works on whitespace-separated tokens and keeps their original spelling and order: a token
    is kept if all of its analyzed terms are new and distinct, and dropped if it adds no new
    term (a repeat, a stopword, punctuation). A token that adds only some new terms
    ("covid-19" after "covid") is split into its word pieces ("covid", "19"), and those
    pieces go through the same rule. Lucene's tokenizer never joins tokens across
    whitespace, and the English filters act per token, so the analyzed terms of the result
    are exactly the distinct analyzed terms of `query`. One exception: a word piece that
    itself analyzes to repeated terms is dropped. Only scripts that Lucene splits per
    character, such as CJK, produce such pieces.
    """
    seen: set[str] = set()
    kept: list[str] = []

    def keep_if_new(unit: str) -> bool:
        terms = analyze(unit)
        if terms and len(set(terms)) == len(terms) and seen.isdisjoint(terms):
            seen.update(terms)
            kept.append(unit)
            return True
        return False

    for token in query.split():
        if keep_if_new(token):
            continue
        terms = analyze(token)
        if seen.issuperset(terms):
            continue  # nothing new: a repeat, a stopword or bare punctuation
        for piece in _WORD_PIECE.findall(token):
            keep_if_new(piece)
    return " ".join(kept)


def duplicate_term_fraction(query: str, analyze: Analyze) -> float:
    """Fraction of the query's analyzed terms that repeat an earlier one (0 for an empty query).

    Measure it on the model's own query, before any dedup, so that it means the same in both
    arms of the experiment. It shows whether the baseline policy learns to repeat keywords at all.
    """
    terms = analyze(query)
    return 1 - len(set(terms)) / len(terms) if terms else 0.0
