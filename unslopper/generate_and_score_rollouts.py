#!/usr/bin/env python3
"""Generate and score diverse rollouts for Iterative Offline GRPO on Gemma-4 E4B-it.

Runs cleanly inside Halo's container (`public.ecr.aws/whitecircle/halo:hopper-1.3.0` with
`/root/workspace/halo-private` overlaid on `/workspace`) using only pre-installed PyTorch,
`transformers`, and `unslopper/schema.py` (zero extra pip installs).

Pipeline (all on 1x H200):
    Step A — Rollout Generation:
        Load `policy_model` (`Gemma4ForConditionalGeneration`, BF16, `sdpa` + audio `eager`
        via Halo's `resolve_build_attn_implementation` fix for Issue #411).
        Render prompts with stock Hub chat template (`enable_thinking=False`, zero overrides).
        Length-sorted batched sampling: `G` diverse rollouts per prompt (`rl_prompts.jsonl`).
        Save intermediate `raw_rollouts.jsonl` and free GPU memory.

    Step B — Two-Pass Source-Free Verifiable Scoring:
        1. Frozen `Qwen/Qwen3-8B` (BF16, `sdpa`):
           - Pass 1 (Source-Free Recall): REWRITE + CLAIMS only (blocks dropped-claim bleed!)
           - Pass 2 (Faithfulness Precision): SOURCE + REWRITE only (omissions do not lower precision)
        2. Frozen `Qwen/Qwen3-4B-Base` (BF16, `sdpa`): exact Base-LM perplexity Goldilocks band.
        3. Deterministic `unslopper/schema.py` checks (coverage calibration, pin survival,
           anti-exaggeration, structural + pre-2022 Antislop, format compliance, think-leak veto).

    Step C — Group Filtering, Exact Token Bounds & Halo Offline GRPO JSONL Export:
        Filter degenerate / near-zero-variance groups (`reward_range < min_reward_range`),
        verify Halo's `render_prompt_completions` prefix invariant, compute exact max prompt &
        completion token lengths with the policy tokenizer, and write:
          - `<output_jsonl>` in Halo Offline GRPO format:
            `{"prompt": [...], "completions": [[{"role": "assistant", "content": "..."}], ...], "rewards": [...]}`
          - `<stats_json>` with rich per-tier telemetry and recommended `max_prompt_length` /
            `max_completion_length` strictly above observed token lengths.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

# Ensure sibling `unslopper/schema.py` is importable regardless of CWD
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
_REPO_ROOT = _THIS_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from schema import (  # noqa: E402
    ControlConfig,
    build_chat_messages,
    compute_unslopper_reward,
    word_count,
)


# ---------------------------------------------------------------------------
# Data Loading, Leakage Audit & Verifier Prompts/Parsers
# ---------------------------------------------------------------------------

def _norm_text(s: str) -> str:
    return " ".join((s or "").split()).lower()


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _extract_slop(row: Dict[str, Any]) -> str:
    return str(row.get("slop_text") or row.get("ai_slop") or row.get("input") or "").strip()


def _load_antislop_table(path: Path) -> Dict[str, float]:
    if not path.exists():
        print(f"[Rollouts] WARNING: antislop_table not found at {path}; continuing with empty table")
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "table" in raw and isinstance(raw["table"], dict):
        raw = raw["table"]
    return {str(k).lower(): float(v) for k, v in raw.items() if isinstance(v, (int, float))}


def _normalize_claims(raw_claims: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw_claims, list):
        return []
    out: List[Dict[str, Any]] = []
    for idx, c in enumerate(raw_claims, start=1):
        if isinstance(c, str):
            text = c.strip()
            if text:
                out.append({"id": idx, "claim": text, "weight": 1.0, "lock": "none"})
        elif isinstance(c, dict):
            text = str(c.get("claim") or c.get("text") or "").strip()
            if not text:
                continue
            try:
                cid = int(c.get("id", idx))
            except (TypeError, ValueError):
                cid = idx
            try:
                w = float(c.get("weight", 1.0))
            except (TypeError, ValueError):
                w = 1.0
            if w <= 0.0:
                continue
            out.append({"id": cid, "claim": text, "weight": w, "lock": str(c.get("lock", "none"))})
    return out


def _audit_rl_prompts(rl_rows: List[Dict[str, Any]], data_dir: Path) -> Dict[str, Any]:
    """Enforce zero overlap between rl_prompts.jsonl and Dev / Locked Eval splits."""
    rl_ids = {str(r.get("id", "")) for r in rl_rows if r.get("id") is not None}
    rl_texts = {_norm_text(_extract_slop(r)) for r in rl_rows if _extract_slop(r)}
    audit: Dict[str, Any] = {"rl_rows": len(rl_rows), "rl_unique_inputs": len(rl_texts)}

    forbidden = (
        "sft_dev.jsonl",
        "eval_main.jsonl",
        "eval_counterfactual.jsonl",
        "eval_understand_lectures.jsonl",
    )
    for fname in forbidden:
        fpath = data_dir / fname
        if not fpath.exists():
            audit[f"overlap_{fname}"] = "file_not_present"
            continue
        other = _load_jsonl(fpath)
        o_ids = {str(r.get("id", "")) for r in other if r.get("id") is not None}
        o_texts = {_norm_text(_extract_slop(r)) for r in other if _extract_slop(r)}
        id_ov = len(rl_ids & o_ids)
        txt_ov = len(rl_texts & o_texts)
        audit[f"overlap_{fname}"] = {"ids": id_ov, "texts": txt_ov}
        if id_ov > 0 or txt_ov > 0:
            raise RuntimeError(
                f"LEAKAGE DETECTED: rl_prompts overlaps {fname} (ids={id_ov}, texts={txt_ov})"
            )
    return audit


VERIFIER_RECALL_SYSTEM_PROMPT = (
    "You are a strict source-free claim entailment auditor. You see ONLY a REWRITE and numbered CLAIMS.\n"
    "Rules:\n"
    "1. For every claim ID in CLAIMS, mark 1 ONLY if the REWRITE itself explicitly states or clearly entails "
    "that claim (exact numbers/facts must appear in REWRITE).\n"
    "2. Mark 0 if the claim is omitted, vague, weakened, or contradicted in REWRITE.\n"
    "3. Output ONLY valid single-line JSON with NO markdown and NO commentary:\n"
    '{"entailed": {"1": 1, "2": 0}}'
)

VERIFIER_PRECISION_SYSTEM_PROMPT = (
    "You are a strict faithfulness auditor. Compare a REWRITE against its SOURCE.\n"
    "Rules:\n"
    "1. Check ONLY whether every fact, number, and claim stated IN the REWRITE is strictly supported by SOURCE.\n"
    "2. Deliberate omissions or condensation of facts from SOURCE do NOT lower precision.\n"
    "3. Lower precision ONLY for unsupported, invented, distorted, or exaggerated claims/numbers in REWRITE.\n"
    "4. Set `precision` = (supported statements in REWRITE) / (total statements in REWRITE) in [0.00, 1.00].\n"
    "5. Output ONLY valid single-line JSON with NO markdown and NO commentary:\n"
    '{"precision": 1.00}'
)


def _build_recall_user_prompt(output: str, claims: Sequence[Dict[str, Any]]) -> str:
    claim_lines = "\n".join(f"{c['id']}. {c['claim']}" for c in claims)
    return (
        f"REWRITE:\n{output.strip()}\n\n"
        f"CLAIMS:\n{claim_lines}\n\n"
        'Respond ONLY with JSON: {"entailed": {"<id>": 0 or 1, ...}}'
    )


def _build_precision_user_prompt(source: str, output: str) -> str:
    return (
        f"SOURCE:\n{source.strip()}\n\n"
        f"REWRITE:\n{output.strip()}\n\n"
        'Respond ONLY with JSON: {"precision": <0.00..1.00>}'
    )


def _extract_json_dict(raw_text: str) -> Tuple[Optional[Dict[str, Any]], str]:
    txt = (raw_text or "").strip()
    txt = re.sub(r"<think>[\s\S]*?</think>", "", txt).strip()
    txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.I)
    txt = re.sub(r"\s*```$", "", txt).strip()
    try:
        parsed = json.loads(txt)
        if isinstance(parsed, dict):
            return parsed, txt
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{[\s\S]*\}", txt)
    if m:
        try:
            parsed = json.loads(m.group(0))
            if isinstance(parsed, dict):
                return parsed, txt
        except json.JSONDecodeError:
            pass
    return None, txt


def _parse_recall_json(raw_text: str, claims: Sequence[Dict[str, Any]]) -> Tuple[float, bool]:
    if not claims:
        return 1.0, True
    obj, txt = _extract_json_dict(raw_text)
    entailed_map: Dict[int, int] = {}
    has_entailed_field = False

    if obj is not None:
        ent = obj.get("entailed")
        if isinstance(ent, dict):
            for k, v in ent.items():
                m_id = re.search(r"\d+", str(k))
                if not m_id:
                    continue
                cid = int(m_id.group(0))
                if isinstance(v, bool):
                    entailed_map[cid] = 1 if v else 0
                elif isinstance(v, (int, float)):
                    entailed_map[cid] = 1 if float(v) >= 0.5 else 0
                elif isinstance(v, str):
                    entailed_map[cid] = 1 if v.strip().lower() in ("1", "y", "yes", "true") else 0
            has_entailed_field = len(entailed_map) > 0
        elif isinstance(ent, list):
            for item in ent:
                m_id = re.search(r"\d+", str(item))
                if m_id:
                    entailed_map[int(m_id.group(0))] = 1
            has_entailed_field = True
    else:
        for m_kv in re.finditer(r'"(\d+)"\s*:\s*(0|1|true|false)', txt, re.I):
            cid = int(m_kv.group(1))
            val = m_kv.group(2).lower()
            entailed_map[cid] = 1 if val in ("1", "true") else 0
        has_entailed_field = len(entailed_map) > 0

    if not has_entailed_field:
        return 0.0, False

    tot_w = sum(float(c["weight"]) for c in claims)
    hit_w = sum(float(c["weight"]) for c in claims if entailed_map.get(int(c["id"]), 0) == 1)
    weighted_recall = hit_w / max(1e-8, tot_w)
    return max(0.0, min(1.0, float(weighted_recall))), True


def _parse_precision_json(raw_text: str) -> Tuple[float, bool]:
    obj, txt = _extract_json_dict(raw_text)
    precision: Optional[float] = None
    if obj is not None:
        p_raw = obj.get("precision")
        if isinstance(p_raw, (int, float)):
            precision = float(p_raw)
        elif isinstance(p_raw, str):
            m_p = re.search(r"\d+(?:\.\d+)?", p_raw)
            if m_p:
                precision = float(m_p.group(0))
    else:
        m_p = re.search(r'"precision"\s*:\s*(\d+(?:\.\d+)?)', txt)
        if m_p:
            precision = float(m_p.group(1))
    if precision is None:
        return 0.50, False
    if 1.0 < precision <= 100.0:
        precision = precision / 100.0
    return max(0.0, min(1.0, float(precision))), True


def _resolve_gemma4_attn_impl(model_path: str, hf_token: Optional[str]) -> Any:
    """Resolve per-subconfig attn_implementation so Gemma-4 E4B's audio tower uses eager (#411)."""
    cfg = AutoConfig.from_pretrained(model_path, token=hf_token)
    try:
        from halo.models.attention.selection import resolve_build_attn_implementation

        resolved = resolve_build_attn_implementation(cfg, "sdpa")
        print(f"[Rollouts] Resolved attn_implementation via Halo (#411): {resolved}")
        return resolved
    except Exception as exc:
        print(f"[Rollouts] Halo resolve_build_attn_implementation unavailable ({exc}); using explicit sub-config map")
        sub_configs = getattr(cfg, "sub_configs", None) or {}
        if "audio_config" in sub_configs and getattr(cfg, "audio_config", None) is not None:
            attn_map: Dict[str, Optional[str]] = {"": "sdpa"}
            for name in sub_configs:
                if getattr(cfg, name, None) is not None:
                    attn_map[name] = None if name == "audio_config" else "sdpa"
            return attn_map
        return "sdpa"


def _resolve_eos_token_ids(tokenizer: Any, model: Any) -> List[int]:
    """Collect all valid stop token IDs (e.g., <eos>=1, <turn|>=106, <|tool_response>=50 for Gemma-4 E4B)."""
    ids: List[int] = []

    def _add(val: Any) -> None:
        if isinstance(val, int) and val >= 0 and val not in ids:
            ids.append(val)
        elif isinstance(val, (list, tuple)):
            for x in val:
                _add(x)

    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None:
        _add(getattr(gen_cfg, "eos_token_id", None))
    _add(getattr(model.config, "eos_token_id", None))
    text_cfg = getattr(model.config, "text_config", None)
    if text_cfg is not None:
        _add(getattr(text_cfg, "eos_token_id", None))
    _add(getattr(tokenizer, "eos_token_id", None))
    for tok_str in ("<turn|>", "<|im_end|>", "<eos>"):
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, "unk_token_id", -1):
            _add(tid)
    return ids


def _has_thinking_leak(raw_text: str) -> bool:
    return any(
        marker in (raw_text or "")
        for marker in ("<|channel>thought", "<channel|>", "<think>", "</think>", "<|think|>")
    )


def _round_up_64(n: int) -> int:
    return ((n + 63) // 64) * 64


# ---------------------------------------------------------------------------
# Step A: Diverse Rollout Generation on Policy Model
# ---------------------------------------------------------------------------

def generate_rollouts(
    policy_model_path: str,
    rl_items: List[Dict[str, Any]],
    group_size: int,
    temperature: float,
    top_p: float,
    top_k: int,
    max_new_tokens: int,
    gen_batch_size: int,
    seed: int,
    hf_token: Optional[str],
    raw_output_path: Path,
) -> List[Dict[str, Any]]:
    """Generate `G` diverse rollouts per RL prompt with stock Hub template and `enable_thinking=False`."""
    t0 = time.time()
    device = torch.device("cuda")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    print(f"[Step A] Loading policy tokenizer & model: {policy_model_path}")
    tok = AutoTokenizer.from_pretrained(policy_model_path, token=hf_token)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    attn_impl = _resolve_gemma4_attn_impl(policy_model_path, hf_token)
    model = AutoModelForCausalLM.from_pretrained(
        policy_model_path,
        dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        token=hf_token,
    ).to(device)
    model.eval()
    eos_ids = _resolve_eos_token_ids(tok, model)
    pad_id = int(tok.pad_token_id)
    print(
        f"[Step A] Policy loaded | pad_id={pad_id} ({tok.pad_token!r}) | eos_ids={eos_ids} | "
        f"VRAM={torch.cuda.memory_allocated() / (1024**3):.2f} GB"
    )

    # Render all prompts using EXACT stock Hub chat template + enable_thinking=False
    prompt_ids_by_item: List[List[int]] = []
    for idx, item in enumerate(rl_items):
        p_str = tok.apply_chat_template(
            item["prompt_msgs"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        p_ids = tok.encode(p_str, add_special_tokens=False)
        if idx == 0:
            bos_id = tok.bos_token_id
            double_bos = len(p_ids) >= 2 and p_ids[0] == bos_id and p_ids[1] == bos_id
            print(
                f"[Step A] Sample rendered prompt: len={len(p_ids)} toks | "
                f"starts_with_bos={p_ids[0] == bos_id if p_ids else False} | double_bos={double_bos}"
            )
            if double_bos:
                raise RuntimeError("Double <bos> detected in rendered prompt!")
        prompt_ids_by_item.append(p_ids)

    # Expand into (item_idx, sample_idx) jobs and length-sort for minimal padding waste
    jobs: List[Tuple[int, int, List[int]]] = []
    for item_idx, p_ids in enumerate(prompt_ids_by_item):
        for g_idx in range(group_size):
            jobs.append((item_idx, g_idx, p_ids))
    jobs.sort(key=lambda x: len(x[2]))

    total_jobs = len(jobs)
    eos_set = set(eos_ids)
    per_item_rollouts: List[List[Optional[Dict[str, Any]]]] = [
        [None] * group_size for _ in range(len(rl_items))
    ]
    n_truncated = 0
    n_think_leaks = 0

    print(
        f"[Step A] Generating {total_jobs} rollouts ({len(rl_items)} prompts x G={group_size}) | "
        f"batch_size={gen_batch_size} | T={temperature} top_p={top_p} top_k={top_k} max_new={max_new_tokens}"
    )

    num_batches = (total_jobs + gen_batch_size - 1) // gen_batch_size
    with torch.inference_mode():
        for b_idx, start in enumerate(range(0, total_jobs, gen_batch_size), start=1):
            bt0 = time.time()
            chunk = jobs[start : start + gen_batch_size]
            bsz = len(chunk)
            max_p = max(len(x[2]) for x in chunk)
            # Pad to multiple of 8 for tensor-core alignment
            max_p_aligned = ((max_p + 7) // 8) * 8

            inp = torch.full((bsz, max_p_aligned), pad_id, dtype=torch.long, device=device)
            msk = torch.zeros((bsz, max_p_aligned), dtype=torch.long, device=device)
            for j, (_, _, p_ids) in enumerate(chunk):
                L = len(p_ids)
                inp[j, max_p_aligned - L :] = torch.tensor(p_ids, dtype=torch.long, device=device)
                msk[j, max_p_aligned - L :] = 1

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen_out = model.generate(
                    input_ids=inp,
                    attention_mask=msk,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k if top_k > 0 else None,
                    use_cache=True,
                    eos_token_id=eos_ids,
                    pad_token_id=pad_id,
                )

            gen_tokens = gen_out[:, max_p_aligned:].cpu().tolist()
            del inp, msk, gen_out

            for j, (item_idx, g_idx, _) in enumerate(chunk):
                raw_toks = gen_tokens[j]
                trimmed: List[int] = []
                hit_eos = False
                for tid in raw_toks:
                    if tid == pad_id:
                        break
                    if tid in eos_set:
                        hit_eos = True
                        break
                    trimmed.append(int(tid))

                if not hit_eos and len(trimmed) >= max_new_tokens:
                    n_truncated += 1

                raw_str = tok.decode(trimmed, skip_special_tokens=False)
                clean_str = tok.decode(trimmed, skip_special_tokens=True).strip()
                think_leak = _has_thinking_leak(raw_str)
                if think_leak:
                    n_think_leaks += 1

                per_item_rollouts[item_idx][g_idx] = {
                    "text": clean_str,
                    "raw_text": raw_str,
                    "n_gen_tokens": len(trimmed),
                    "truncated": (not hit_eos and len(trimmed) >= max_new_tokens),
                    "think_leak": think_leak,
                }

            if b_idx == 1 or b_idx % 5 == 0 or b_idx == num_batches:
                elapsed = time.time() - t0
                print(
                    f"[Step A] Batch {b_idx:3d}/{num_batches} ({min(start + bsz, total_jobs)}/{total_jobs}) | "
                    f"batch={time.time() - bt0:.1f}s | elapsed={elapsed:.1f}s | "
                    f"trunc={n_truncated} think_leaks={n_think_leaks}"
                )

    raw_records: List[Dict[str, Any]] = []
    raw_output_path.parent.mkdir(parents=True, exist_ok=True)
    with raw_output_path.open("w", encoding="utf-8") as f:
        for item_idx, item in enumerate(rl_items):
            rec = {
                "id": item["id"],
                "pillar": item.get("pillar", ""),
                "sub_pillar": item.get("sub_pillar", ""),
                "slop_text": item["slop_text"],
                "config": item["cfg"].to_dict(),
                "claims": item["claims"],
                "prompt_msgs": item["prompt_msgs"],
                "rollouts": per_item_rollouts[item_idx],
            }
            raw_records.append(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"[Step A] DONE in {time.time() - t0:.1f}s | saved {len(raw_records)} groups to {raw_output_path} | "
        f"truncated={n_truncated}/{total_jobs} ({100.0 * n_truncated / max(1, total_jobs):.2f}%) | "
        f"think_leaks={n_think_leaks}"
    )

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return raw_records


# ---------------------------------------------------------------------------
# Step B: Two-Pass Source-Free Verifier (Qwen3-8B) + Base-LM PPL (Qwen3-4B-Base)
# ---------------------------------------------------------------------------

_THREAD_MARKER_RE = re.compile(r"(?m)^\s*\d+/\d*\s+")
_BULLET_LINE_RE = re.compile(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+")
_HEADING_LINE_RE = re.compile(r"(?m)^\s*#{1,6}\s+")
_FENCED_CODE_STRIP_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_STRIP_RE = re.compile(r"`[^`\n]+`")
_QUOTE_STRIP_RE = re.compile(r'"[^"\n]+"')
_PROSE_WORD_RE = re.compile(r"[a-z0-9']+")

_PARAPHRASE_EXEMPT_SUB_PILLARS = frozenset({"clean_noop", "dense_code_math"})

_COVERAGE_FLOOR_RATIO = {
    50: 0.24,
    70: 0.40,
    90: 0.50,
    100: 0.62,
}
_CUT_FLOOR_MULT = {
    "brutal": 0.85,
    "normal": 1.00,
    "light": 1.20,
}


def _strip_code_and_quotes_for_prose(text: str) -> List[str]:
    """Strip fenced code, inline code, and double-quoted strings so locked pins/code/quotes are never penalized."""
    cleaned = _FENCED_CODE_STRIP_RE.sub(" ", text or "")
    cleaned = _INLINE_CODE_STRIP_RE.sub(" ", cleaned)
    cleaned = _QUOTE_STRIP_RE.sub(" ", cleaned)
    return _PROSE_WORD_RE.findall(cleaned.lower())


def detect_self_repetition_loop(output: str) -> Tuple[bool, int, float]:
    """Deterministic Self-Repetition-Loop Veto (#47, zero slop-word/PPL leakage).

    Strips fenced code blocks and checks prose outputs with >= 40 words:
      - Any 5-gram appearing >= 3 times, OR
      - 4-gram repetition ratio `1 - unique_4grams / total_4grams > 0.25`.
    Returns `(is_loop, max_5gram_count, rep4_ratio)`.
    """
    cleaned = _FENCED_CODE_STRIP_RE.sub(" ", output or "")
    words = _PROSE_WORD_RE.findall(cleaned.lower())
    if len(words) < 40:
        return False, 0, 0.0

    counts5: Dict[Tuple[str, ...], int] = {}
    max5 = 0
    for i in range(len(words) - 4):
        ng = tuple(words[i : i + 5])
        c = counts5.get(ng, 0) + 1
        counts5[ng] = c
        if c > max5:
            max5 = c

    total4 = len(words) - 3
    uniq4 = len({tuple(words[i : i + 4]) for i in range(total4)})
    rep4 = 1.0 - (uniq4 / max(1, total4))
    is_loop = (max5 >= 3) or (rep4 > 0.25)
    return is_loop, max5, round(rep4, 4)


def compute_prose_copy_5gram(source: str, output: str) -> float:
    """Fraction of output non-code prose 5-grams copied verbatim from source non-code prose."""
    src_words = _strip_code_and_quotes_for_prose(source)
    out_words = _strip_code_and_quotes_for_prose(output)
    if len(src_words) < 5 or len(out_words) < 5:
        return 0.0
    src_5 = {tuple(src_words[i : i + 5]) for i in range(len(src_words) - 4)}
    n_out = len(out_words) - 4
    hits = sum(1 for i in range(n_out) if tuple(out_words[i : i + 5]) in src_5)
    return round(hits / max(1, n_out), 4)


_MONTH_DATE_RE = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+(\d{1,2})(?:st|nd|rd|th)?\b"
    r"|\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b",
    re.I,
)


def _train_pin_survival_ignoring_dates(source: str, output: str, preserve: Sequence[str]) -> Tuple[float, int]:
    """Training-only pin survival that ignores stray calendar years (1800-2099) & month-day integers."""
    from schema import _NUM_RE, _normalize_num, extract_pins

    pins = extract_pins(source, preserve)
    if "numbers" in pins and pins["numbers"]:
        date_days = set()
        for m in _MONTH_DATE_RE.finditer(source or ""):
            for g in m.groups():
                if g:
                    date_days.add(g.lstrip("0") or "0")
        filtered_nums = []
        for n in pins["numbers"]:
            if n.isdigit() and 1800 <= int(n) <= 2099:
                continue
            if n.isdigit() and n in date_days:
                continue
            filtered_nums.append(n)
        pins["numbers"] = filtered_nums

    total = 0
    survived = 0
    out_norm = (output or "").lower().replace(",", "").replace("×", "x")
    out_nums = {_normalize_num(m.group(0)) for m in _NUM_RE.finditer(output or "")}
    out_raw_low = (output or "").lower()
    for kind, items in pins.items():
        for it in items:
            total += 1
            if kind == "numbers":
                bare = re.sub(r"[a-z%]+$", "", it)
                if it in out_nums or (bare and bare in out_nums) or it in out_norm:
                    survived += 1
            elif kind == "links":
                if it in (output or ""):
                    survived += 1
            elif kind == "code":
                if it in (output or "") or it.lower() in out_raw_low:
                    survived += 1
            elif kind == "quotes":
                if it.lower() in out_raw_low:
                    survived += 1
    rate = 1.0 if total == 0 else survived / total
    return rate, total


def _coverage_floor_ratio(coverage: Any, cut: str) -> float:
    """Word-budgeted density floor ratio so caveman over-compression below floor is NEVER rewarded."""
    cov_int = 95 if str(coverage).strip().lower() == "auto" else int(coverage)
    if cov_int in _COVERAGE_FLOOR_RATIO:
        base = _COVERAGE_FLOOR_RATIO[cov_int]
    else:
        c = max(50, min(100, cov_int))
        base = 0.24 + (0.62 - 0.24) * ((c - 50.0) / 50.0)
    return base * _CUT_FLOOR_MULT.get(cut, 1.0)


def _train_format_compliance(output: str, target_format: str, base_fmt: float) -> float:
    """Strict training-only format-bleed guard (#26/#27; strictly deterministic, zero slop blacklist).

    - If `target_format != "thread"` and output uses `1/` `2/` thread numbering -> `r_fmt *= 0.25`.
    - If `target_format == "prose"` and output uses bullet lists (`- `, `* `, `• `, `1. `, `- **`) -> `r_fmt *= 0.35`.
    """
    txt = (output or "").strip()
    if not txt:
        return 0.0
    r_fmt = float(base_fmt)
    if target_format != "thread" and _THREAD_MARKER_RE.search(txt):
        r_fmt *= 0.25
    if target_format == "prose" and (_BULLET_LINE_RE.search(txt) or _HEADING_LINE_RE.search(txt)):
        r_fmt *= 0.35
    return max(0.0, min(1.0, r_fmt))


VERIFIER_UNDERSTAND_SYSTEM_PROMPT = (
    "You are an editor grading writing clarity and audience fit. "
    "Return ONLY JSON: {\"score\": <integer 1 to 5>}. Zero explanation.\n"
    "Rubric:\n"
    "5 = Crystal-clear, direct, logical flow matched to the requested audience and format; preserves real depth with zero fluff.\n"
    "4 = Clear and readable, only minor awkward flow or slightly dense/light phrasing.\n"
    "3 = Understandable, but noticeably choppy/telegraphic OR slightly dumbed-down for the audience.\n"
    "2 = Confusing/fragmented OR blatantly oversimplified into childish stories/9th-grade analogies when audience is not eli5.\n"
    "1 = Unreadable soup, broken sentences, or patronizing filler."
)


def _parse_understand_score(raw: str) -> float:
    s = re.sub(r"<think>[\s\S]*?</think>", "", raw or "").strip()
    m = re.search(r'"score"\s*:\s*([1-5])', s)
    if not m:
        m = re.search(r"\b([1-5])\b", s)
    if not m:
        return 0.75
    return round((int(m.group(1)) - 1) / 4.0, 4)


def _compute_grpo_train_reward(
    r_dict: Dict[str, float],
    cfg: ControlConfig,
    output_text: str = "",
    source_text: str = "",
    sub_pillar: str = "",
    reward_mode: str = "max_info_density",
    over_cov_slope: float = 8.0,
    over_cov_slope_50: float = 10.0,
    over_cov_cushion: float = 0.02,
    w_cov: float = 0.58,
    w_comp: float = 0.20,
    w_fmt: float = 0.14,
    w_para: float = 0.08,
    w_clean: float = 0.0,
    w_ppl: float = 0.0,
    w_understand: float = 0.0,
    w_human: float = 0.0,
    human_hinge_cap: float = 0.75,
    upper_ppl_cap: float = 30.0,
    copy_5gram_threshold: float = 0.30,
    copy_5gram_slope: float = 4.0,
) -> float:
    """Training-only GRPO reward — Zero-Cheat Modes (`w_clean=0.0`, ZERO low-PPL reward!).

    Supported `--reward_mode`:
      1. `max_info_density` (DEFAULT, #27 + #41 Anti-Lazy-Copy):
         - Word-Budgeted Information Density (`floor_ratio = {50:0.22, 70:0.30, 90:0.38, 100:0.38}[cov] * cut_mult`).
         - Anti-Lazy-Copy Prose Paraphrase Factor (`r_paraphrase = exp(-4.0 * max(0, copy_5gram - 0.30))`),
           computed strictly on non-code/non-quote prose and bypassed (`1.0`) for `clean_noop` & `dense_code_math`.
         - Upper-only fluency cap: blocks telegraphic soup ONLY when `base_ppl > upper_ppl_cap` (default 30.0);
           multiplier is `1.0` everywhere `base_ppl <= 30.0` (ZERO low-PPL penalty!).
         - `raw = 0.54*r_cov + 0.24*r_cov*r_density + 0.14*r_fmt_train + 0.08*r_cov*r_paraphrase`
           (gated by hard `veto_mult`).
      2. `pure_contract` (#13):
         - `raw = w_cov*r_cov + w_comp*r_cov*r_compact + w_fmt*r_fmt_train` (gated by hard `veto_mult`).

    Common guards (strictly deterministic, zero slop blacklist; locked eval `schema.py` untouched):
      - Min-words veto: `out_words < max(8, int(0.08 * src_words))` (or `< 4` for tiny inputs `src_words < 40`) -> `-1.0`.
      - Max-words guard: `out_words > max(120, int(src_words * 1.15))` -> `-1.0`.
      - Tightened over-coverage slope on `cov < 99%` (`10.0` on `cov <= 55%`, `8.0` on `70%/90%`, `0.02` cushion).
      - Format-bleed guard (`1/` on non-thread -> `r_fmt *= 0.25`; bullets on prose -> `r_fmt *= 0.35`).
      - Hard veto `veto_mult`: exact `claim_precision < 0.88`, `pin_survival < 0.95`, `exaggeration_violations > 0`.
    """
    ow = float(r_dict.get("out_words", 0.0))
    sw = max(1.0, float(r_dict.get("src_words", 1.0)))
    min_words = max(8, int(0.08 * sw)) if sw >= 40 else 4
    if ow < min_words or ow > max(120, int(sw * 1.15)):
        return -1.0

    # Deterministic Self-Repetition-Loop Veto (#47): kills degenerate decoding loops directly in policy weights
    is_rep_loop, max5_cnt, rep4_ratio = detect_self_repetition_loop(output_text)
    r_dict["rep_loop_veto"] = 1.0 if is_rep_loop else 0.0
    r_dict["rep_max_5gram"] = float(max5_cnt)
    r_dict["rep_4gram_ratio"] = float(rep4_ratio)
    if is_rep_loop:
        r_dict["vetoed"] = 1.0
        return -1.0

    # Recompute training veto_mult ignoring stray calendar dates/years under preserve=numbers
    claim_prec = float(r_dict.get("claim_precision", 1.0))
    exag_v = float(r_dict.get("exaggeration_violations", 0.0))
    train_pin_rate, train_pin_total = _train_pin_survival_ignoring_dates(source_text, output_text, cfg.preserve)
    veto_mult = 1.0
    if claim_prec < 0.88:
        veto_mult *= max(0.0, (claim_prec - 0.5) / 0.38)
    if train_pin_total > 0 and train_pin_rate < 0.95:
        veto_mult *= max(0.0, train_pin_rate ** 3)
    if exag_v > 0:
        veto_mult *= max(0.0, 1.0 - 0.5 * exag_v)
    r_dict["train_pin_survival_rate"] = round(train_pin_rate, 4)

    recall = float(r_dict.get("weighted_claim_recall", 0.0))
    cov_num = cfg.numeric_coverage
    target = cov_num / 100.0
    err = recall - target

    if cfg.is_auto or cov_num >= 99:
        r_cov = math.exp(-16.0 * max(0.0, target - recall))
    elif err < 0:
        r_cov = math.exp(-13.0 * abs(err))
    else:
        slope = over_cov_slope_50 if cov_num <= 55 else over_cov_slope
        over = max(0.0, err - over_cov_cushion)
        r_cov = math.exp(-slope * over)

    r_fmt_train = _train_format_compliance(output_text, cfg.format, float(r_dict.get("r_fmt", r_dict.get("format_compliance", 0.0))))

    # Anti-lazy-copy prose paraphrase factor (zero slop-word list, exempts clean_noop & dense_code_math)
    copy_5 = (
        float(r_dict["copy_5gram"])
        if "copy_5gram" in r_dict
        else compute_prose_copy_5gram(source_text, output_text)
    )
    if sub_pillar in _PARAPHRASE_EXEMPT_SUB_PILLARS:
        r_para = 1.0
    else:
        r_para = math.exp(-copy_5gram_slope * max(0.0, copy_5 - copy_5gram_threshold))
    r_dict["copy_5gram"] = round(copy_5, 4)
    r_dict["r_paraphrase"] = round(r_para, 4)

    # Optional upper-only fluency soup veto (ONLY triggers above upper_ppl_cap e.g. 30; 1.0 everywhere <= 30!)
    base_ppl = r_dict.get("base_ppl", -1.0)
    if upper_ppl_cap > 0.0 and isinstance(base_ppl, (int, float)) and base_ppl > upper_ppl_cap:
        soup_mult = math.exp(-0.08 * (float(base_ppl) - upper_ppl_cap))
        veto_mult *= max(0.0, min(1.0, soup_mult))

    if reward_mode == "max_info_density":
        len_ratio = ow / sw
        floor_ratio = _coverage_floor_ratio(cfg.coverage, cfg.cut)
        eff_ratio = max(len_ratio, floor_ratio)
        r_density = min(1.0, (recall / max(target, 0.5)) * (floor_ratio / max(1e-6, eff_ratio)))
        r_und = float(r_dict.get("r_understand", 1.0))
        p_hum = float(r_dict.get("p_human", 0.0))
        cap = max(0.25, min(1.0, float(human_hinge_cap)))
        r_hum = min(1.0, p_hum / cap) if w_human > 0.0 else 0.0
        r_dict["r_human_capped"] = round(r_hum, 4)
        w_sum = max(1e-6, w_cov + w_comp + w_fmt + w_para + w_understand + w_human)
        raw = (
            w_cov * r_cov
            + w_comp * (r_cov ** 2) * r_density
            + w_fmt * r_fmt_train
            + w_para * r_cov * r_para
            + w_understand * (r_cov ** 2) * r_und
            + w_human * (r_cov ** 2) * r_hum
        ) / w_sum
    elif reward_mode == "pure_contract":
        r_compact = float(r_dict["r_compact"])
        r_clean = float(r_dict["r_clean"])
        r_ppl = float(r_dict["r_ppl"])
        raw = (
            w_cov * r_cov
            + w_comp * r_cov * r_compact
            + w_fmt * r_fmt_train
            + w_clean * r_clean
            + w_ppl * r_ppl
        )
    else:
        raise ValueError(f"Unknown reward_mode: {reward_mode!r}")

    final_reward = veto_mult * raw - (1.0 - veto_mult) * 0.5
    return round(max(-1.0, min(1.0, float(final_reward))), 4)


def _summarize_scored_records(
    scored_records: List[Dict[str, Any]],
    *,
    reward_mode: str,
    over_cov_slope: float,
    over_cov_slope_50: float,
    over_cov_cushion: float,
    w_cov: float,
    w_comp: float,
    w_fmt: float,
    w_para: float,
    w_clean: float,
    w_ppl: float,
    upper_ppl_cap: float,
    scoring_wall_s: float,
) -> Dict[str, Any]:
    all_diags: List[Dict[str, float]] = []
    tier_diags: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    parse_oks: List[bool] = []
    think_leaks = 0
    truncated = 0
    valid_ppls: List[float] = []

    for rec in scored_records:
        cfg = ControlConfig.from_dict(rec["config"])
        for roll in rec["rollouts"]:
            d = roll["metrics"]
            all_diags.append(d)
            tier_diags[str(cfg.coverage)].append(d)
            parse_oks.append(bool(roll.get("parse_ok", True)))
            if roll.get("think_leak", False):
                think_leaks += 1
            if roll.get("truncated", False):
                truncated += 1
            ppl_v = d.get("base_ppl", -1.0)
            if isinstance(ppl_v, (int, float)) and ppl_v > 0:
                valid_ppls.append(float(ppl_v))

    n_total = len(all_diags)

    def _mean(xs: List[float], default: float = 0.0) -> float:
        return round(sum(xs) / len(xs), 4) if xs else default

    pin_vals = [d.get("pin_survival_rate", 1.0) for d in all_diags if d.get("pin_total", 0.0) > 0]
    per_tier: Dict[str, Any] = {}
    for tier, ds in sorted(tier_diags.items(), key=lambda kv: str(kv[0])):
        per_tier[str(tier)] = {
            "count": len(ds),
            "mean_train_reward": _mean([d.get("train_reward", -1.0) for d in ds]),
            "mean_eval_reward": _mean([d.get("eval_reward", -1.0) for d in ds]),
            "mean_recall": _mean([d.get("weighted_claim_recall", 0.0) for d in ds]),
            "cov_mae": _mean([d.get("cov_abs_err", 1.0) for d in ds]),
            "mean_precision": _mean([d.get("claim_precision", 0.0) for d in ds]),
            "veto_rate": _mean([d.get("vetoed", 1.0) for d in ds]),
            "compression_ratio": _mean([d.get("compression_ratio", 1.0) for d in ds]),
        }

    return {
        "total_rollouts": n_total,
        "mean_reward": _mean([d.get("train_reward", -1.0) for d in all_diags]),
        "mean_eval_reward": _mean([d.get("eval_reward", -1.0) for d in all_diags]),
        "std_reward": round(statistics.pstdev([d.get("train_reward", -1.0) for d in all_diags]), 4) if n_total > 1 else 0.0,
        "reward_shaping": {
            "mode": reward_mode,
            "w_cov": w_cov,
            "w_comp": w_comp,
            "w_fmt": w_fmt,
            "w_para": w_para,
            "w_clean": w_clean,
            "w_ppl": w_ppl,
            "upper_ppl_cap": upper_ppl_cap,
            "over_cov_slope": over_cov_slope,
            "over_cov_slope_50": over_cov_slope_50,
            "over_cov_cushion": over_cov_cushion,
        },
        "mean_copy_5gram": _mean([d.get("copy_5gram", 0.0) for d in all_diags]),
        "mean_r_paraphrase": _mean([d.get("r_paraphrase", 1.0) for d in all_diags]),
        "mean_r_understand": _mean([d.get("r_understand", 1.0) for d in all_diags]),
        "mean_p_human": _mean([d.get("p_human", 0.0) for d in all_diags]),
        "mean_r_human_capped": _mean([d.get("r_human_capped", 0.0) for d in all_diags]),
        "rep_loop_veto_count": sum(1 for d in all_diags if d.get("rep_loop_veto", 0.0) > 0.5),
        "cov_mae": _mean([d.get("cov_abs_err", 1.0) for d in all_diags]),
        "weighted_claim_recall": _mean([d.get("weighted_claim_recall", 0.0) for d in all_diags]),
        "claim_precision": _mean([d.get("claim_precision", 0.0) for d in all_diags]),
        "pin_survival_rate": _mean(pin_vals, 1.0),
        "exaggeration_rate": _mean([1.0 if d.get("exaggeration_violations", 0.0) > 0 else 0.0 for d in all_diags]),
        "structural_slop_per_1k": _mean([d.get("structural_slop_per_1k", 0.0) for d in all_diags]),
        "seed_slop_per_1k": _mean([d.get("seed_slop_per_1k", 0.0) for d in all_diags]),
        "table_antislop_per_1k": _mean([d.get("table_antislop_per_1k", 0.0) for d in all_diags]),
        "format_compliance": _mean([d.get("format_compliance", 0.0) for d in all_diags]),
        "compression_ratio": _mean([d.get("compression_ratio", 1.0) for d in all_diags]),
        "median_base_ppl": round(statistics.median(valid_ppls), 2) if valid_ppls else -1.0,
        "veto_rate": _mean([d.get("vetoed", 0.0) for d in all_diags]),
        "verifier_parse_ok_rate": _mean([1.0 if ok else 0.0 for ok in parse_oks]),
        "think_leak_count": think_leaks,
        "truncated_count": truncated,
        "per_coverage_tier": per_tier,
        "scoring_wall_s": round(scoring_wall_s, 1),
    }


def rescore_cached_rollouts(
    scored_records: List[Dict[str, Any]],
    *,
    reward_mode: str = "max_info_density",
    truncation_penalty: float = 0.0,
    over_cov_slope: float = 8.0,
    over_cov_slope_50: float = 10.0,
    over_cov_cushion: float = 0.02,
    w_cov: float = 0.58,
    w_comp: float = 0.20,
    w_fmt: float = 0.14,
    w_para: float = 0.08,
    w_clean: float = 0.0,
    w_ppl: float = 0.0,
    w_understand: float = 0.0,
    w_human: float = 0.0,
    human_hinge_cap: float = 0.75,
    humanness_rm_path: str = "",
    upper_ppl_cap: float = 30.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Re-apply training reward weights onto cached verifier-scored rollouts (zero GPU cost!)."""
    t0 = time.time()
    for rec in scored_records:
        cfg = ControlConfig.from_dict(rec["config"])
        src_txt = str(rec.get("slop_text", ""))
        sub_p = str(rec.get("sub_pillar", ""))
        for roll in rec["rollouts"]:
            r_dict = roll["metrics"]
            eval_r = float(r_dict.get("eval_reward", r_dict.get("reward", -1.0)))
            scalar_r = _compute_grpo_train_reward(
                r_dict,
                cfg,
                output_text=str(roll.get("text", "")),
                source_text=src_txt,
                sub_pillar=sub_p,
                reward_mode=reward_mode,
                over_cov_slope=over_cov_slope,
                over_cov_slope_50=over_cov_slope_50,
                over_cov_cushion=over_cov_cushion,
                w_cov=w_cov,
                w_comp=w_comp,
                w_fmt=w_fmt,
                w_para=w_para,
                w_clean=w_clean,
                w_ppl=w_ppl,
                w_understand=w_understand,
                w_human=w_human,
                human_hinge_cap=human_hinge_cap,
                upper_ppl_cap=upper_ppl_cap,
            )
            r_dict["eval_reward"] = round(eval_r, 4)
            r_dict["train_reward"] = round(scalar_r, 4)
            if roll.get("think_leak", False):
                scalar_r = -1.0
                r_dict["vetoed"] = 1.0
                r_dict["train_reward"] = -1.0
            elif roll.get("truncated", False) and truncation_penalty > 0.0:
                scalar_r = max(-1.0, scalar_r - truncation_penalty)
                r_dict["train_reward"] = round(scalar_r, 4)
            roll["reward"] = round(scalar_r, 4)
            roll["eval_reward"] = round(eval_r, 4)

    stats = _summarize_scored_records(
        scored_records,
        reward_mode=reward_mode,
        over_cov_slope=over_cov_slope,
        over_cov_slope_50=over_cov_slope_50,
        over_cov_cushion=over_cov_cushion,
        w_cov=w_cov,
        w_comp=w_comp,
        w_fmt=w_fmt,
        w_para=w_para,
        w_clean=w_clean,
        w_ppl=w_ppl,
        upper_ppl_cap=upper_ppl_cap,
        scoring_wall_s=time.time() - t0,
    )
    print(
        f"[Step B/rescore] DONE in {stats['scoring_wall_s']}s (mode={reward_mode} w_clean={w_clean} w_ppl={w_ppl}) | "
        f"train_R={stats['mean_reward']:+.4f} (std={stats['std_reward']:.4f}) eval_R={stats['mean_eval_reward']:+.4f} | "
        f"covMAE={stats['cov_mae']:.4f} prec={stats['claim_precision']:.4f} pin={stats['pin_survival_rate']:.4f} "
        f"copy5={stats['mean_copy_5gram']:.3f}"
    )
    return scored_records, stats


def score_rollouts(
    raw_records: List[Dict[str, Any]],
    antislop_table: Dict[str, float],
    verifier_model_name: str,
    base_ppl_model_name: str,
    verifier_batch_size: int,
    ppl_batch_size: int,
    hf_token: Optional[str],
    reward_mode: str = "max_info_density",
    truncation_penalty: float = 0.0,
    over_cov_slope: float = 8.0,
    over_cov_slope_50: float = 10.0,
    over_cov_cushion: float = 0.02,
    w_cov: float = 0.58,
    w_comp: float = 0.20,
    w_fmt: float = 0.14,
    w_para: float = 0.08,
    w_clean: float = 0.0,
    w_ppl: float = 0.0,
    w_understand: float = 0.0,
    w_human: float = 0.0,
    human_hinge_cap: float = 0.75,
    humanness_rm_path: str = "",
    upper_ppl_cap: float = 30.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Score every rollout with two-pass Qwen3-8B verifier + Qwen3-4B-Base PPL + deterministic schema.py."""
    t0 = time.time()
    device = torch.device("cuda")

    # Flatten all rollouts for maximally efficient length-sorted GPU batching
    flat_meta: List[Tuple[int, int]] = []  # (group_idx, rollout_idx)
    flat_sources: List[str] = []
    flat_sub_pillars: List[str] = []
    flat_cfgs: List[ControlConfig] = []
    flat_claims: List[List[Dict[str, Any]]] = []
    flat_outputs: List[str] = []
    flat_think_leaks: List[bool] = []
    flat_truncated: List[bool] = []

    for g_idx, rec in enumerate(raw_records):
        cfg = ControlConfig.from_dict(rec["config"])
        claims = _normalize_claims(rec["claims"])
        src = rec["slop_text"]
        sub_p = str(rec.get("sub_pillar", ""))
        for r_idx, roll in enumerate(rec["rollouts"]):
            flat_meta.append((g_idx, r_idx))
            flat_sources.append(src)
            flat_sub_pillars.append(sub_p)
            flat_cfgs.append(cfg)
            flat_claims.append(claims)
            flat_outputs.append(str(roll.get("text", "")).strip())
            flat_think_leaks.append(bool(roll.get("think_leak", False)))
            flat_truncated.append(bool(roll.get("truncated", False)))

    n_total = len(flat_outputs)
    print(f"[Step B] Scoring {n_total} rollouts across {len(raw_records)} groups ...")

    # --- B1. Two-pass source-free Qwen3-8B verifier ---
    print(f"[Step B1] Loading frozen verifier: {verifier_model_name}")
    ver_tok = AutoTokenizer.from_pretrained(verifier_model_name, token=hf_token)
    if ver_tok.pad_token_id is None:
        ver_tok.pad_token = ver_tok.eos_token
    ver_tok.padding_side = "left"
    ver_im_end = ver_tok.convert_tokens_to_ids("<|im_end|>")
    if not isinstance(ver_im_end, int) or ver_im_end < 0:
        ver_im_end = int(ver_tok.eos_token_id)

    ver_model = AutoModelForCausalLM.from_pretrained(
        verifier_model_name,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        token=hf_token,
    ).to(device)
    ver_model.eval()
    print(f"[Step B1] Verifier loaded | VRAM={torch.cuda.memory_allocated() / (1024**3):.2f} GB")

    @torch.inference_mode()
    def _run_verifier_sorted(prompts: List[str], max_length: int, max_new_tokens: int, tag: str) -> List[str]:
        t_pass = time.time()
        # Length-sort by character length proxy (very accurate & zero tokenization overhead before sorting)
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        outputs = [""] * len(prompts)
        n_batches = (len(order) + verifier_batch_size - 1) // verifier_batch_size
        for b_idx, start in enumerate(range(0, len(order), verifier_batch_size), start=1):
            idx_chunk = order[start : start + verifier_batch_size]
            p_chunk = [prompts[i] for i in idx_chunk]
            enc = ver_tok(
                p_chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                add_special_tokens=False,
            ).to(device)
            prompt_w = enc["input_ids"].shape[1]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen = ver_model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=ver_im_end,
                    pad_token_id=ver_tok.pad_token_id,
                )
            gen_cpu = gen[:, prompt_w:].cpu()
            del enc, gen
            for j, orig_i in enumerate(idx_chunk):
                outputs[orig_i] = ver_tok.decode(gen_cpu[j], skip_special_tokens=True)
            if b_idx == 1 or b_idx % 5 == 0 or b_idx == n_batches:
                print(
                    f"[Step B1/{tag}] Batch {b_idx:3d}/{n_batches} | "
                    f"elapsed={time.time() - t_pass:.1f}s"
                )
        return outputs

    recall_indices: List[int] = []
    recall_prompts: List[str] = []
    prec_indices: List[int] = []
    prec_prompts: List[str] = []

    rec_vals = [1.0] * n_total
    rec_oks = [True] * n_total
    prec_vals = [0.0] * n_total
    prec_oks = [True] * n_total

    for i in range(n_total):
        out_txt = flat_outputs[i]
        if word_count(out_txt) < 4 or flat_think_leaks[i]:
            rec_vals[i] = 0.0
            prec_vals[i] = 0.0
            continue
        if flat_claims[i]:
            rec_msgs = [
                {"role": "system", "content": VERIFIER_RECALL_SYSTEM_PROMPT},
                {"role": "user", "content": _build_recall_user_prompt(out_txt, flat_claims[i])},
            ]
            recall_indices.append(i)
            recall_prompts.append(
                ver_tok.apply_chat_template(
                    rec_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            )
        prec_msgs = [
            {"role": "system", "content": VERIFIER_PRECISION_SYSTEM_PROMPT},
            {"role": "user", "content": _build_precision_user_prompt(flat_sources[i], out_txt)},
        ]
        prec_indices.append(i)
        prec_prompts.append(
            ver_tok.apply_chat_template(
                prec_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        )

    if recall_prompts:
        rec_raw_outs = _run_verifier_sorted(recall_prompts, max_length=3072, max_new_tokens=192, tag="recall")
        for orig_i, raw_out in zip(recall_indices, rec_raw_outs):
            r_val, r_ok = _parse_recall_json(raw_out, flat_claims[orig_i])
            rec_vals[orig_i] = r_val
            rec_oks[orig_i] = r_ok

    if prec_prompts:
        prec_raw_outs = _run_verifier_sorted(prec_prompts, max_length=4096, max_new_tokens=48, tag="precision")
        for orig_i, raw_out in zip(prec_indices, prec_raw_outs):
            p_val, p_ok = _parse_precision_json(raw_out)
            prec_vals[orig_i] = p_val
            prec_oks[orig_i] = p_ok

    # Fail-closed combination
    recalls = [0.0] * n_total
    precisions = [0.0] * n_total
    parse_oks = [True] * n_total
    for i in range(n_total):
        if rec_oks[i] and prec_oks[i]:
            recalls[i] = rec_vals[i]
            precisions[i] = prec_vals[i]
            parse_oks[i] = True
        else:
            recalls[i] = 0.0
            precisions[i] = 0.50
            parse_oks[i] = False

    # Optional Pass C: Audience-Matched Understandability Judge (reuses ALREADY-loaded Qwen3-8B!)
    understand_vals = [1.0] * n_total
    if w_understand > 0.0:
        und_indices: List[int] = []
        und_prompts: List[str] = []
        for i in range(n_total):
            out_txt = flat_outputs[i]
            if word_count(out_txt) < 4 or flat_think_leaks[i]:
                understand_vals[i] = 0.0
                continue
            cfg_i = flat_cfgs[i]
            u_msg = (
                f"Target controls: audience={cfg_i.audience}, format={cfg_i.format}, coverage={cfg_i.coverage}\n\n"
                f"REWRITE TO GRADE:\n{out_txt}\n\n"
                "Grade clarity and audience fit (1-5 JSON). Penalize both choppy fragments and childish oversimplification when audience != eli5."
            )
            und_indices.append(i)
            und_prompts.append(
                ver_tok.apply_chat_template(
                    [{"role": "system", "content": VERIFIER_UNDERSTAND_SYSTEM_PROMPT}, {"role": "user", "content": u_msg}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        print(f"[Step B1/PassC] Scoring audience-matched understandability on {len(und_prompts)} rollouts...")
        und_raws = _run_verifier_sorted(und_prompts, max_length=1536, max_new_tokens=32, tag="PassC-Understand")
        for idx_pos, raw_u in zip(und_indices, und_raws):
            understand_vals[idx_pos] = _parse_understand_score(raw_u)
        print(f"[Step B1/PassC] Mean understandability score = {sum(understand_vals)/max(1,len(understand_vals)):.4f}")

    del ver_model
    gc.collect()
    torch.cuda.empty_cache()

    # Optional Step B2.5: Matched-Pair Hinge-Capped Humanness Classifier RM (Qwen3-1.7B LoRA)
    human_probs = [0.0] * n_total
    if w_human > 0.0 and humanness_rm_path:
        from train_humanness_rm import score_texts_with_humanness_rm

        t_hum = time.time()
        print(f"[Step B2.5] Scoring {n_total} rollouts with Humanness RM: {humanness_rm_path} (hinge_cap={human_hinge_cap})")
        human_probs = score_texts_with_humanness_rm(Path(humanness_rm_path), flat_outputs, batch_size=32)
        print(
            f"[Step B2.5] Humanness RM done in {time.time() - t_hum:.1f}s | "
            f"mean_p_human={sum(human_probs)/max(1,len(human_probs)):.4f}"
        )

    # --- B2. Frozen Base-LM Perplexity (Qwen3-4B-Base) ---
    # Compute ONLY when needed for upper-only telegraphic-soup cap (`upper_ppl_cap > 0`) or explicit `w_ppl > 0`.
    # NOTE: Under `max_info_density` with `upper_ppl_cap=30.0`, PPL has ZERO reward/penalty for any PPL <= 30.0!
    base_ppls: List[Optional[float]] = [None] * n_total
    need_ppl = (w_ppl > 0.0) or (upper_ppl_cap > 0.0)
    if need_ppl:
        print(
            f"[Step B2] Loading frozen Base-LM PPL model: {base_ppl_model_name} "
            f"(w_ppl={w_ppl}, upper_ppl_cap={upper_ppl_cap})"
        )
        ppl_tok = AutoTokenizer.from_pretrained(base_ppl_model_name, token=hf_token)
        if ppl_tok.pad_token_id is None:
            ppl_tok.pad_token = ppl_tok.eos_token
        ppl_tok.padding_side = "right"
        ppl_model = AutoModelForCausalLM.from_pretrained(
            base_ppl_model_name,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            token=hf_token,
        ).to(device)
        ppl_model.eval()

        valid_pairs: List[Tuple[int, List[int]]] = []
        for i, t in enumerate(flat_outputs):
            if word_count(t) < 4 or flat_think_leaks[i]:
                continue
            ids = ppl_tok.encode(t, add_special_tokens=False)[:1024]
            if len(ids) >= 2:
                valid_pairs.append((i, ids))
        valid_pairs.sort(key=lambda x: len(x[1]))
        ppl_pad = int(ppl_tok.pad_token_id)

        t_ppl = time.time()
        safe_ppl_bs = min(ppl_batch_size, 32)
        with torch.inference_mode():
            for start in range(0, len(valid_pairs), safe_ppl_bs):
                chunk = valid_pairs[start : start + safe_ppl_bs]
                max_l = ((max(len(ids) for _, ids in chunk) + 7) // 8) * 8
                bsz = len(chunk)
                inp = torch.full((bsz, max_l), ppl_pad, dtype=torch.long, device=device)
                msk = torch.zeros((bsz, max_l), dtype=torch.long, device=device)
                for j, (_, ids) in enumerate(chunk):
                    L = len(ids)
                    inp[j, :L] = torch.tensor(ids, dtype=torch.long, device=device)
                    msk[j, :L] = 1
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = ppl_model(input_ids=inp, attention_mask=msk, use_cache=False).logits
                shift_logits = logits[:, :-1, :].contiguous()
                del logits
                shift_labels = inp[:, 1:].contiguous()
                shift_mask = msk[:, 1:].contiguous()
                tok_nll = F.cross_entropy(
                    shift_logits.float().view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    reduction="none",
                ).view(bsz, max_l - 1)
                del shift_logits
                seq_nll = (tok_nll * shift_mask).sum(dim=1) / shift_mask.sum(dim=1).clamp(min=1)
                for j, (orig_i, _) in enumerate(chunk):
                    base_ppls[orig_i] = math.exp(min(20.0, float(seq_nll[j].item())))
                del inp, msk, shift_labels, shift_mask, tok_nll, seq_nll
        print(f"[Step B2] Base-LM PPL finished in {time.time() - t_ppl:.1f}s")

        del ppl_model
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print("[Step B2] Skipping Base-LM PPL (w_ppl=0.0: Pure Verifiable Contract mode; PPL is held-out eval only)")

    # --- B3. Compute scalar rewards & attach diagnostics back to groups ---
    all_diags: List[Dict[str, float]] = []
    tier_diags: Dict[int, List[Dict[str, float]]] = defaultdict(list)

    for i in range(n_total):
        g_idx, r_idx = flat_meta[i]
        r_dict = compute_unslopper_reward(
            source=flat_sources[i],
            output=flat_outputs[i],
            cfg=flat_cfgs[i],
            weighted_claim_recall=recalls[i],
            claim_precision=precisions[i],
            base_ppl=base_ppls[i],
            antislop_table=antislop_table,
        )
        r_dict["r_understand"] = round(float(understand_vals[i]), 4)
        r_dict["p_human"] = round(float(human_probs[i]), 4)
        eval_r = float(r_dict["reward"])
        scalar_r = _compute_grpo_train_reward(
            r_dict,
            flat_cfgs[i],
            output_text=flat_outputs[i],
            source_text=flat_sources[i],
            sub_pillar=flat_sub_pillars[i],
            reward_mode=reward_mode,
            over_cov_slope=over_cov_slope,
            over_cov_slope_50=over_cov_slope_50,
            over_cov_cushion=over_cov_cushion,
            w_cov=w_cov,
            w_comp=w_comp,
            w_fmt=w_fmt,
            w_para=w_para,
            w_clean=w_clean,
            w_ppl=w_ppl,
            w_understand=w_understand,
            w_human=w_human,
            human_hinge_cap=human_hinge_cap,
            upper_ppl_cap=upper_ppl_cap,
        )
        r_dict["eval_reward"] = round(eval_r, 4)
        r_dict["train_reward"] = round(scalar_r, 4)
        if flat_think_leaks[i]:
            scalar_r = -1.0
            r_dict["vetoed"] = 1.0
            r_dict["reward"] = -1.0
            r_dict["train_reward"] = -1.0
        elif flat_truncated[i] and truncation_penalty > 0.0:
            scalar_r = max(-1.0, scalar_r - truncation_penalty)
            r_dict["train_reward"] = round(scalar_r, 4)

        raw_records[g_idx]["rollouts"][r_idx]["reward"] = round(scalar_r, 4)
        raw_records[g_idx]["rollouts"][r_idx]["eval_reward"] = round(eval_r, 4)
        raw_records[g_idx]["rollouts"][r_idx]["parse_ok"] = parse_oks[i]
        raw_records[g_idx]["rollouts"][r_idx]["metrics"] = r_dict

    scoring_stats = _summarize_scored_records(
        raw_records,
        reward_mode=reward_mode,
        over_cov_slope=over_cov_slope,
        over_cov_slope_50=over_cov_slope_50,
        over_cov_cushion=over_cov_cushion,
        w_cov=w_cov,
        w_comp=w_comp,
        w_fmt=w_fmt,
        w_para=w_para,
        w_clean=w_clean,
        w_ppl=w_ppl,
        upper_ppl_cap=upper_ppl_cap,
        scoring_wall_s=time.time() - t0,
    )
    print(
        f"[Step B] DONE in {scoring_stats['scoring_wall_s']}s | "
        f"train_R={scoring_stats['mean_reward']:+.4f} (std={scoring_stats['std_reward']:.4f}) "
        f"eval_R={scoring_stats['mean_eval_reward']:+.4f} | "
        f"covMAE={scoring_stats['cov_mae']:.4f} prec={scoring_stats['claim_precision']:.4f} "
        f"pin={scoring_stats['pin_survival_rate']:.4f} | veto={scoring_stats['veto_rate']:.3f} "
        f"parse={scoring_stats['verifier_parse_ok_rate']:.4f}"
    )
    return raw_records, scoring_stats


# ---------------------------------------------------------------------------
# Step C: Group Filtering, Exact Token Bounds & Halo Offline GRPO JSONL Export
# ---------------------------------------------------------------------------

def export_halo_offline_grpo_jsonl(
    scored_records: List[Dict[str, Any]],
    policy_model_path: str,
    output_jsonl: Path,
    min_reward_range: float,
    hf_token: Optional[str],
) -> Dict[str, Any]:
    """Filter degenerate/near-tie groups, verify Halo template prefix invariant, measure exact token lengths."""
    tok = AutoTokenizer.from_pretrained(policy_model_path, token=hf_token)

    kept_rows: List[Dict[str, Any]] = []
    n_total_groups = len(scored_records)
    n_exact_zvar = 0
    n_near_zvar = 0
    n_too_few = 0
    group_stds: List[float] = []
    group_ranges: List[float] = []
    best_rewards: List[float] = []
    worst_rewards: List[float] = []
    prompt_tok_lens: List[int] = []
    comp_tok_lens: List[int] = []

    for rec in scored_records:
        prompt_msgs = rec["prompt_msgs"]
        valid_pairs: List[Tuple[str, float]] = []
        for roll in rec["rollouts"]:
            txt = str(roll.get("text", "")).strip()
            rew = float(roll.get("reward", -1.0))
            if not math.isfinite(rew):
                continue
            # Keep non-empty text so Halo's render_prompt_completions always produces valid completion tokens
            if not txt:
                continue
            valid_pairs.append((txt, rew))

        if len(valid_pairs) < 2:
            n_too_few += 1
            continue

        rews = [r for _, r in valid_pairs]
        r_min, r_max = min(rews), max(rews)
        r_range = r_max - r_min
        r_std = statistics.pstdev(rews)
        group_stds.append(r_std)
        group_ranges.append(r_range)

        if r_range <= 1e-8:
            n_exact_zvar += 1
            continue
        if r_range < min_reward_range:
            n_near_zvar += 1
            continue

        # Exact Halo scripts/training/grpo/offline.py prefix invariant & token length check
        p_rendered = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=False)
        p_ids = tok(p_rendered, add_special_tokens=False)["input_ids"]
        prompt_tok_lens.append(len(p_ids))

        completions_col: List[List[Dict[str, str]]] = []
        rewards_col: List[float] = []
        for txt, rew in valid_pairs:
            comp_msg = [{"role": "assistant", "content": txt}]
            full_rendered = tok.apply_chat_template(
                prompt_msgs + comp_msg, tokenize=False, add_generation_prompt=False
            )
            if not full_rendered.startswith(p_rendered):
                raise RuntimeError(
                    f"Template prefix invariant violated for group {rec['id']}: "
                    f"prompt={p_rendered[:80]!r} vs full={full_rendered[:80]!r}"
                )
            comp_rendered = full_rendered[len(p_rendered) :]
            c_ids = tok(comp_rendered, add_special_tokens=False)["input_ids"]
            comp_tok_lens.append(len(c_ids))
            completions_col.append(comp_msg)
            rewards_col.append(round(rew, 4))

        best_rewards.append(r_max)
        worst_rewards.append(r_min)
        kept_rows.append(
            {
                "prompt": prompt_msgs,
                "completions": completions_col,
                "rewards": rewards_col,
            }
        )

    if not kept_rows:
        raise RuntimeError("No non-degenerate groups remained after filtering!")

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for row in kept_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    max_p_tok = max(prompt_tok_lens)
    max_c_tok = max(comp_tok_lens)
    # Strictly ABOVE actual max token lengths (+64 safety margin, rounded up to multiple of 64)
    rec_max_p = _round_up_64(max_p_tok + 64)
    rec_max_c = _round_up_64(max_c_tok + 64)

    def _pct(vals: List[int], q: float) -> int:
        s = sorted(vals)
        idx = min(len(s) - 1, max(0, int(q * (len(s) - 1))))
        return int(s[idx])

    export_stats = {
        "total_groups_in": n_total_groups,
        "kept_groups": len(kept_rows),
        "kept_completions": sum(len(r["completions"]) for r in kept_rows),
        "dropped_exact_zvar": n_exact_zvar,
        "dropped_near_zvar": n_near_zvar,
        "dropped_too_few": n_too_few,
        "exact_zvar_pct": round(100.0 * n_exact_zvar / max(1, n_total_groups), 2),
        "total_dropped_pct": round(100.0 * (n_total_groups - len(kept_rows)) / max(1, n_total_groups), 2),
        "min_reward_range_filter": min_reward_range,
        "mean_group_reward_std": round(sum(group_stds) / max(1, len(group_stds)), 4),
        "mean_group_reward_range": round(sum(group_ranges) / max(1, len(group_ranges)), 4),
        "mean_best_in_group_reward": round(sum(best_rewards) / max(1, len(best_rewards)), 4),
        "mean_worst_in_group_reward": round(sum(worst_rewards) / max(1, len(worst_rewards)), 4),
        "prompt_tokens": {
            "min": min(prompt_tok_lens),
            "p50": _pct(prompt_tok_lens, 0.50),
            "p95": _pct(prompt_tok_lens, 0.95),
            "max": max_p_tok,
        },
        "completion_tokens": {
            "min": min(comp_tok_lens),
            "p50": _pct(comp_tok_lens, 0.50),
            "p95": _pct(comp_tok_lens, 0.95),
            "max": max_c_tok,
        },
        "recommended_max_prompt_length": rec_max_p,
        "recommended_max_completion_length": rec_max_c,
        "output_jsonl": str(output_jsonl),
    }
    print(
        f"[Step C] Exported {export_stats['kept_groups']}/{n_total_groups} groups "
        f"({export_stats['kept_completions']} completions) -> {output_jsonl} | "
        f"exact_zvar={n_exact_zvar} near_zvar={n_near_zvar} | "
        f"group_std={export_stats['mean_group_reward_std']:.4f} "
        f"best={export_stats['mean_best_in_group_reward']:+.4f} vs worst={export_stats['mean_worst_in_group_reward']:+.4f} | "
        f"max_prompt_tok={max_p_tok} (rec={rec_max_p}) max_comp_tok={max_c_tok} (rec={rec_max_c})"
    )
    return export_stats


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate & score rollouts for Halo Offline GRPO (Gemma-4 E4B-it)")
    ap.add_argument("--policy_model", required=True, help="Local path or HF ID of Gemma-4 E4B policy checkpoint")
    ap.add_argument("--rl_prompts", required=True, help="Path to rl_prompts.jsonl")
    ap.add_argument("--antislop_table", required=True, help="Path to antislop_table.json")
    ap.add_argument("--data_dir", default="", help="Optional data dir containing dev/eval JSONLs for leakage audit")
    ap.add_argument("--output_jsonl", required=True, help="Output Halo Offline GRPO JSONL path")
    ap.add_argument("--raw_rollouts_jsonl", default="", help="Optional path to save/load intermediate raw rollouts")
    ap.add_argument("--scored_rollouts_jsonl", default="", help="Optional path to save full scored rollouts with diagnostics")
    ap.add_argument("--stats_json", required=True, help="Output JSON path for rollout & scoring telemetry")
    ap.add_argument("--verifier_model", default="Qwen/Qwen3-8B")
    ap.add_argument("--base_ppl_model", default="Qwen/Qwen3-4B-Base")
    ap.add_argument("--group_size", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--top_k", type=int, default=64)
    ap.add_argument("--max_new_tokens", type=int, default=768)
    ap.add_argument("--gen_batch_size", type=int, default=128)
    ap.add_argument("--verifier_batch_size", type=int, default=128)
    ap.add_argument("--ppl_batch_size", type=int, default=32)
    ap.add_argument("--min_reward_range", type=float, default=0.03)
    ap.add_argument("--truncation_penalty", type=float, default=0.0)
    ap.add_argument(
        "--reward_mode",
        default="max_info_density",
        choices=["max_info_density", "pure_contract"],
        help="Training reward mode: max_info_density (word-budgeted density + upper-only soup cap) or pure_contract",
    )
    ap.add_argument("--over_cov_slope", type=float, default=8.0, help="Training-only over-coverage slope on 70%/90%")
    ap.add_argument("--over_cov_slope_50", type=float, default=10.0, help="Tighter over-coverage slope on 50% tier")
    ap.add_argument("--over_cov_cushion", type=float, default=0.02, help="Training-only over-coverage free margin on cov<99%")
    ap.add_argument("--w_cov", type=float, default=0.58, help="Coverage calibration weight")
    ap.add_argument("--w_comp", type=float, default=0.20, help="Quadratic-coverage-gated density/compression weight")
    ap.add_argument("--w_fmt", type=float, default=0.14, help="Deterministic format compliance weight")
    ap.add_argument("--w_para", type=float, default=0.08, help="Anti-lazy-copy prose paraphrase weight")
    ap.add_argument("--w_clean", type=float, default=0.0, help="Slop-word reward weight (0.0 = strictly held-out)")
    ap.add_argument("--w_ppl", type=float, default=0.0, help="Base-LM PPL reward weight (0.0 = strictly held-out)")
    ap.add_argument("--w_understand", type=float, default=0.0, help="Audience-matched understandability judge weight")
    ap.add_argument("--w_human", type=float, default=0.0, help="Hinge-capped matched-pair humanness RM weight")
    ap.add_argument("--human_hinge_cap", type=float, default=0.75, help="Hinge cap for P(human) anti-reward-hack")
    ap.add_argument("--humanness_rm_path", type=str, default="", help="Path to trained Humanness RM dir")
    ap.add_argument(
        "--upper_ppl_cap",
        type=float,
        default=30.0,
        help="Upper-only telegraphic-soup PPL veto threshold (<=0 disables PPL check; ZERO low-PPL penalty)",
    )
    ap.add_argument("--max_prompts", type=int, default=0, help="Optional stratified cap on RL prompts (0 = all)")
    ap.add_argument("--prompt_num_slices", type=int, default=1, help="Partition RL prompts into K stratified disjoint slices")
    ap.add_argument("--prompt_slice_idx", type=int, default=0, help="Which disjoint slice [0..K-1] to use for this iteration")
    ap.add_argument("--resume_from_raw", action="store_true", help="Skip Step A if raw_rollouts_jsonl already exists")
    ap.add_argument("--resume_from_scored", action="store_true", help="Re-weight cached scored_rollouts_jsonl (zero GPU cost)")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def _select_stratified_prompts(
    rows: List[Dict[str, Any]],
    num_slices: int = 1,
    slice_idx: int = 0,
    max_prompts: int = 0,
) -> List[Dict[str, Any]]:
    """Deterministic stratified partitioning across (coverage, pillar, sub_pillar) for disjoint multi-iter RL."""
    if num_slices <= 1 and (max_prompts <= 0 or max_prompts >= len(rows)):
        return rows
    if num_slices > 1 and not (0 <= slice_idx < num_slices):
        raise ValueError(f"prompt_slice_idx={slice_idx} out of range for prompt_num_slices={num_slices}")

    buckets: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        cov = str(r.get("config", {}).get("coverage", 90))
        key = (cov, str(r.get("pillar", "")), str(r.get("sub_pillar", "")))
        buckets[key].append(r)

    # Round-robin interleave across sorted strata so any slice or prefix cap is perfectly balanced!
    interleaved: List[Dict[str, Any]] = []
    keys = sorted(buckets.keys())
    max_b = max(len(v) for v in buckets.values()) if buckets else 0
    for pos in range(max_b):
        for k in keys:
            if pos < len(buckets[k]):
                interleaved.append(buckets[k][pos])

    if num_slices > 1:
        selected = [row for i, row in enumerate(interleaved) if (i % num_slices) == slice_idx]
    else:
        selected = interleaved

    if max_prompts > 0 and len(selected) > max_prompts:
        selected = selected[:max_prompts]
    return selected


def main() -> None:
    args = parse_args()
    t_start = time.time()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    hf_token = os.environ.get("HF_TOKEN") or None
    rl_path = Path(args.rl_prompts)
    antislop_path = Path(args.antislop_table)
    output_jsonl = Path(args.output_jsonl)
    stats_json = Path(args.stats_json)
    raw_path = Path(args.raw_rollouts_jsonl) if args.raw_rollouts_jsonl else output_jsonl.with_suffix(".raw.jsonl")
    scored_path = (
        Path(args.scored_rollouts_jsonl) if args.scored_rollouts_jsonl else output_jsonl.with_suffix(".scored.jsonl")
    )

    rl_rows_raw = _load_jsonl(rl_path)
    data_dir = Path(args.data_dir) if args.data_dir else rl_path.parent
    split_audit = _audit_rl_prompts(rl_rows_raw, data_dir)
    print(f"[Rollouts] Leakage audit PASSED: {json.dumps(split_audit)}")

    if args.prompt_num_slices > 1 or args.max_prompts > 0:
        rl_rows_raw = _select_stratified_prompts(
            rl_rows_raw,
            num_slices=args.prompt_num_slices,
            slice_idx=args.prompt_slice_idx,
            max_prompts=args.max_prompts,
        )
        print(
            f"[Rollouts] Stratified prompt selection: kept {len(rl_rows_raw)} prompts "
            f"(slice {args.prompt_slice_idx + 1}/{args.prompt_num_slices}, cap={args.max_prompts})"
        )

    rl_items: List[Dict[str, Any]] = []
    for idx, row in enumerate(rl_rows_raw):
        slop = _extract_slop(row)
        if not slop:
            continue
        cfg = ControlConfig.from_dict(row.get("config", {}))
        claims = _normalize_claims(row.get("claims", []))
        prompt_msgs = build_chat_messages(slop, cfg, target=None)
        rl_items.append(
            {
                "id": str(row.get("id", f"rl_{idx}")),
                "pillar": str(row.get("pillar", "")),
                "sub_pillar": str(row.get("sub_pillar", "")),
                "slop_text": slop,
                "cfg": cfg,
                "claims": claims,
                "prompt_msgs": prompt_msgs,
            }
        )

    antislop_table = _load_antislop_table(antislop_path)
    print(f"[Rollouts] Prepared {len(rl_items)} RL prompts | antislop_table={len(antislop_table)} n-grams")

    if args.resume_from_scored and scored_path.exists():
        print(f"[Step A+B] Rescoring cached verifier rollouts from {scored_path} (zero GPU inference)")
        scored_records = _load_jsonl(scored_path)
        scored_records, scoring_stats = rescore_cached_rollouts(
            scored_records,
            reward_mode=args.reward_mode,
            truncation_penalty=args.truncation_penalty,
            over_cov_slope=args.over_cov_slope,
            over_cov_slope_50=args.over_cov_slope_50,
            over_cov_cushion=args.over_cov_cushion,
            w_cov=args.w_cov,
            w_comp=args.w_comp,
            w_fmt=args.w_fmt,
            w_para=args.w_para,
            w_clean=args.w_clean,
            w_ppl=args.w_ppl,
            w_understand=args.w_understand,
            w_human=args.w_human,
            human_hinge_cap=args.human_hinge_cap,
            humanness_rm_path=args.humanness_rm_path,
            upper_ppl_cap=args.upper_ppl_cap,
        )
    else:
        if args.resume_from_raw and raw_path.exists():
            print(f"[Step A] Resuming from existing raw rollouts: {raw_path}")
            raw_records = _load_jsonl(raw_path)
        else:
            raw_records = generate_rollouts(
                policy_model_path=args.policy_model,
                rl_items=rl_items,
                group_size=args.group_size,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                max_new_tokens=args.max_new_tokens,
                gen_batch_size=args.gen_batch_size,
                seed=args.seed,
                hf_token=hf_token,
                raw_output_path=raw_path,
            )

        scored_records, scoring_stats = score_rollouts(
            raw_records=raw_records,
            antislop_table=antislop_table,
            verifier_model_name=args.verifier_model,
            base_ppl_model_name=args.base_ppl_model,
            verifier_batch_size=args.verifier_batch_size,
            ppl_batch_size=args.ppl_batch_size,
            hf_token=hf_token,
            reward_mode=args.reward_mode,
            truncation_penalty=args.truncation_penalty,
            over_cov_slope=args.over_cov_slope,
            over_cov_slope_50=args.over_cov_slope_50,
            over_cov_cushion=args.over_cov_cushion,
            w_cov=args.w_cov,
            w_comp=args.w_comp,
            w_fmt=args.w_fmt,
            w_para=args.w_para,
            w_clean=args.w_clean,
            w_ppl=args.w_ppl,
            w_understand=args.w_understand,
            w_human=args.w_human,
            human_hinge_cap=args.human_hinge_cap,
            humanness_rm_path=args.humanness_rm_path,
            upper_ppl_cap=args.upper_ppl_cap,
        )

    scored_path.parent.mkdir(parents=True, exist_ok=True)
    with scored_path.open("w", encoding="utf-8") as f:
        for rec in scored_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    export_stats = export_halo_offline_grpo_jsonl(
        scored_records=scored_records,
        policy_model_path=args.policy_model,
        output_jsonl=output_jsonl,
        min_reward_range=args.min_reward_range,
        hf_token=hf_token,
    )

    full_stats = {
        "policy_model": args.policy_model,
        "verifier_model": args.verifier_model,
        "base_ppl_model": args.base_ppl_model,
        "generation_params": {
            "group_size": args.group_size,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "max_new_tokens": args.max_new_tokens,
            "seed": args.seed,
        },
        "split_audit": split_audit,
        "scoring": scoring_stats,
        "export": export_stats,
        "total_wall_s": round(time.time() - t_start, 1),
    }
    stats_json.parent.mkdir(parents=True, exist_ok=True)
    stats_json.write_text(json.dumps(full_stats, indent=2), encoding="utf-8")
    print(f"[Rollouts] ALL DONE in {full_stats['total_wall_s']}s | stats -> {stats_json}")


if __name__ == "__main__":
    main()
