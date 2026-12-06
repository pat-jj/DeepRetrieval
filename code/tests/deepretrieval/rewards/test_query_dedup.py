"""reward_model.dedup_query_terms: each keyword of a model-written BM25 query is searched once.

The real analyzer is pyserini's (JVM). `fake_analyze` mimics the parts that decide term
identity: word-piece tokenization, lowercasing, stopwords, and a crude plural stemmer.
"""
import re
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from verl import DataProto
from verl.trainer import main_ppo, reward_registry
from verl.utils.reward_score.query_terms import (
    dedup_query_terms,
    duplicate_term_fraction,
)

_STOPWORDS = {"the", "of", "a", "and", "in", "for"}


def fake_analyze(text):
    words = (w.lower() for w in re.findall(r"\w+", text))
    return [w[:-1] if w.endswith("s") and len(w) > 3 else w for w in words if w not in _STOPWORDS]


@pytest.mark.parametrize(("query", "expected"), [
    ("flu Flu vaccine flu", "flu vaccine"),                   # first spelling and order kept
    ("cancer cancers treatment", "cancer treatment"),         # same term after stemming
    ("the flu , of vaccine", "flu vaccine"),                  # stopwords / punctuation add no term
    ("covid covid-19 vaccine", "covid 19 vaccine"),           # partly new token -> only its new pieces
    ("flu-flu shot", "flu shot"),                             # token repeating a term inside itself
    ("who won the 2004 world series", "who won 2004 world series"),
    ("", ""),
])
def test_dedup_query_terms(query, expected):
    assert dedup_query_terms(query, fake_analyze) == expected


QUERIES = ["flu Flu vaccine flu", "covid covid-19 covid19 vaccines vaccine", "a-b b-a a", "x  y\tx\ny",
           "Who wrote Hamlet hamlet HAMLET? Shakespeare's Hamlet"]


@pytest.mark.parametrize("query", QUERIES)
def test_dedup_keeps_every_distinct_term_exactly_once(query):
    assert fake_analyze(dedup_query_terms(query, fake_analyze)) == list(dict.fromkeys(fake_analyze(query)))


@pytest.mark.parametrize("query", QUERIES)
def test_dedup_is_idempotent(query):
    once = dedup_query_terms(query, fake_analyze)

    assert dedup_query_terms(once, fake_analyze) == once


@pytest.mark.parametrize(("query", "fraction"), [("flu flu vaccine", 1 / 3), ("flu vaccine", 0.0),
                                                 ("the of", 0.0), ("", 0.0)])
def test_duplicate_term_fraction(query, fraction):
    assert duplicate_term_fraction(query, fake_analyze) == pytest.approx(fraction)


# --- nq_serini wiring -------------------------------------------------------------------------

_NQ_RESPONSE = ('<|im_start|>assistant\n<think>t</think>\n'
                '<answer>{"query": "Hamlet hamlet author HAMLET"}</answer>')


@pytest.fixture
def nq(load_reward_module, monkeypatch):
    module = load_reward_module("verl.utils.reward_score.nq_serini")
    searched = []

    def fake_search(search_query, topk=50):
        searched.append(search_query)
        return iter(["Hamlet was written by Shakespeare"])

    monkeypatch.setattr(module, "run_index_search_bm25", fake_search)
    return module, searched


def test_nq_serini_searches_the_deduplicated_query_when_enabled(nq, monkeypatch):
    module, searched = nq
    monkeypatch.setattr(module.query_terms, "lucene_analyze", lambda: fake_analyze)

    score = module.compute_score(_NQ_RESPONSE, {"target": np.array(["Shakespeare"])}, dedup_query_terms=True)

    assert searched == ["Hamlet author"]
    assert score == 1 + 5  # format + answer span at rank 1


def test_nq_serini_searches_the_query_as_written_by_default(nq, monkeypatch):
    module, searched = nq

    def no_analyzer():
        raise AssertionError("the analyzer is only needed with dedup_query_terms")

    monkeypatch.setattr(module.query_terms, "lucene_analyze", no_analyzer)

    module.compute_score(_NQ_RESPONSE, {"target": np.array(["Shakespeare"])})

    assert searched == ["Hamlet hamlet author HAMLET"]


# --- RewardManager / config -------------------------------------------------------------------

class _DecodeTokenizer:
    def decode(self, ids):
        return "<decoded>"


def _sample(data_source):
    return DataProto.from_dict(
        tensors={"prompts": torch.tensor([[1]]), "responses": torch.tensor([[2]]),
                 "attention_mask": torch.ones(1, 2, dtype=torch.long)},
        non_tensors={"data_source": np.array([data_source], dtype=object),
                     "reward_model": np.array([{"ground_truth": {"target": ["a"]}}], dtype=object),
                     "pub_date": np.array(["2020/01/01"], dtype=object)},
    )


@pytest.fixture
def score_kwargs(monkeypatch, tmp_path):
    monkeypatch.setattr(main_ppo, "PUBMED_API_KEY_PATH", str(tmp_path / "missing.key"))
    calls = []

    def compute_score_fn(self, data_source):
        return lambda **kwargs: calls.append(kwargs) or 0.0

    monkeypatch.setattr(reward_registry.RewardRoute, "compute_score_fn", compute_score_fn)
    return calls


@pytest.mark.parametrize(("enabled", "expected"), [(True, {"dedup_query_terms": True}), (False, {})])
def test_reward_manager_passes_dedup_only_when_enabled(score_kwargs, enabled, expected):
    manager = main_ppo.RewardManager(tokenizer=_DecodeTokenizer(), num_examine=0, dedup_query_terms=enabled)

    manager(_sample("nq_serini"))

    assert [{k: v for k, v in kwargs.items() if k == "dedup_query_terms"} for kwargs in score_kwargs] == [expected]


@pytest.mark.parametrize("data_source", ["pubmed_32", "nq_serini_no_reason", "scifact_test"])
def test_reward_manager_rejects_dedup_for_unsupported_data_sources(score_kwargs, data_source):
    manager = main_ppo.RewardManager(tokenizer=_DecodeTokenizer(), num_examine=0, dedup_query_terms=True)

    with pytest.raises(NotImplementedError, match=rf"not implemented for data_source '{data_source}'"):
        manager(_sample(data_source))
    assert score_kwargs == []


def test_dedup_query_terms_is_off_by_default():
    config_path = Path(main_ppo.__file__).parent / "config" / "ppo_trainer.yaml"

    assert OmegaConf.load(config_path).reward_model.dedup_query_terms is False
