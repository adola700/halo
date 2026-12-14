#!/usr/bin/env python3
"""Verify paired 10,000x bootstrap p-values directly from committed evaluation artifacts."""
import json, random
from pathlib import Path

R = Path(__file__).resolve().parent / "results"

def load_map(fn_code, fn_math=None):
    eps = json.loads((R / fn_code).read_text())["episodes"]
    if fn_math:
        eps = [e for e in eps if e["domain"] == "code"] + [e for e in json.loads((R / fn_math).read_text())["episodes"] if e["domain"] == "math"]
    return {(e["domain"], e["task_id"], e["seed"]): e for e in eps}

base = load_map("coding32k_harness_auto_32768.json", "zeroshot_harness_auto_8192.json")
ctrl = load_map("dev_grpo_v1_harness_auto.json")
ours = load_map("dev_grpo_v1_proactive_self_acting.json")

def paired_test(a_map, b_map, label, n_boot=10000):
    keys = sorted(set(a_map) & set(b_map))
    diffs = [(1.0 if b_map[k]["passed"] else 0.0) - (1.0 if a_map[k]["passed"] else 0.0) for k in keys]
    w = sum(1 for d in diffs if d > 0)
    l = sum(1 for d in diffs if d < 0)
    mean_d = sum(diffs) / len(diffs) * 100.0
    rng = random.Random(42)
    ge0 = 0
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(len(diffs))] for _ in range(len(diffs)))
        if s <= 0:
            ge0 += 1
    p_one = ge0 / n_boot
    print(f"{label:42s}: n={len(keys):3d} | delta={mean_d:+5.2f} pts | {w}W/{l}L | one-sided p={p_one:.4f}")

paired_test(base, ours, "GRPO v1 + Self-Acting vs Base + Auto")
paired_test(ctrl, ours, "GRPO v1 + Self-Acting vs GRPO v1 + Auto")

code_keys = [k for k in sorted(set(base) & set(ours)) if k[0] == "code"]
eff_w = sum(1 for k in code_keys if ours[k]["total_lcp_uncached_tokens"] < base[k]["total_lcp_uncached_tokens"])
eff_l = sum(1 for k in code_keys if ours[k]["total_lcp_uncached_tokens"] > base[k]["total_lcp_uncached_tokens"])
print(f"{'Code uncached prefill win/loss':42s}: n={len(code_keys):3d} | {eff_w}W/{eff_l}L")
