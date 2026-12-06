"""Greedy rollouts (full <think> text) for a handful of showcase queries, with each model.

The provenance jsonl records only the rewrite and think length; this regenerates the whole
response with the exact training prompt (drbm25/prompt.py == upstream DeepRetrieval sparse prompt).
Eval used greedy vLLM in bf16; here it is greedy HF in fp16 (GTX 1080 Ti has no bf16), so a
trace can differ: build_demo_data.py only uses a trained trace whose rewrite matches the record.

Usage: CUDA_VISIBLE_DEVICES=1 code/.venv/bin/python demo/scripts/generate_traces.py
"""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

DEMO = Path(__file__).resolve().parents[1]
MODELS = {
    "untrained": "/home/lab_admin/models/Qwen2.5-3B-Instruct",
    "normal": "/home/lab_admin/models/drbm25-qwen2.5-3b-normal",
    "count_once": "/home/lab_admin/models/drbm25-qwen2.5-3b-count_once",
}
QIDS = ["dev-1847", "dev-1976", "dev-355", "dev-663", "dev-1", "dev-7", "dev-8", "dev-4", "dev-225",
        "dev-1376", "dev-870", "dev-686", "dev-2", "dev-6", "dev-1571", "dev-487"]

PROMPT = (
    "<|im_start|>system\nYou are a helpful assistant. You first thinks about the reasoning "
    "process in the mind and then provides the user with the answer.<|im_end|>\n<|im_start|>user\n"
    "\nYou are a query rewriting expert. Your task is to augment the user query to find "
    "relevant literature in a corpus with sparse retrieval.\n"
    "\nShow your work in <think> </think> tags. Your final response must be in JSON format "
    "within <answer> </answer> tags. For example,\n"
    '<think>\n[thinking process]\n</think>\n<answer>\n{\n    "query": "...."\n} \n</answer>. \n'
    'Note: The query should use Boolean operators (AND, OR) and parentheses for grouping terms appropriately."\n'
    "\nHere's the user query:\n"
    "{query}"
    "<|im_end|>\n<|im_start|>assistant\n\nLet me rewrite the query with reasoning. \n<think>\n"
)


def build_prompt(query):
    return PROMPT.replace("{query}", query)


def load_model(path):
    """The published checkpoints' safetensors header has no "format" metadata, which
    transformers 4.47's from_pretrained requires; build from config and load the tensors directly."""
    try:
        return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16).cuda().eval()
    except AttributeError:
        config = AutoConfig.from_pretrained(path)
        model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.float16)
        missing, unexpected = model.load_state_dict(load_file(f"{path}/model.safetensors"), strict=False)
        assert not unexpected and set(missing) <= {"lm_head.weight"}, (missing, unexpected)
        model.tie_weights()
        return model.cuda().eval()


def main():
    scored = {e["qid"]: e for e in json.loads((DEMO / "data/scored.json").read_text())}
    queries = [scored[q]["query"] for q in QIDS]
    out = {"prompt_template": PROMPT, "traces": {q: {} for q in QIDS}}
    for name, path in MODELS.items():
        tok = AutoTokenizer.from_pretrained(path, padding_side="left")
        model = load_model(path)
        for i in range(0, len(queries), 8):
            batch = [build_prompt(q) for q in queries[i:i + 8]]
            enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=350, do_sample=False,
                                     pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            for j, seq in enumerate(gen[:, enc["input_ids"].shape[1]:]):
                text = tok.decode(seq, skip_special_tokens=True)
                out["traces"][QIDS[i + j]][name] = text
                print(f"--- {name} {QIDS[i + j]}\n{text}\n", flush=True)
        del model
        torch.cuda.empty_cache()
    (DEMO / "data/traces.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
