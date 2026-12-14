#!/usr/bin/env python3
"""Competition-Compliant 3-Seed Evaluation Harness for Controllable Unslopper (ft-gemma).

Runs inside the public Halo Docker image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`)
with ZERO extra `pip install` and ZERO authentication tokens required for public models/data.

Pipeline (Pure PyTorch / `transformers`, 1x H200 ~4-7 min for 3 full seeds):
  Stage 1: Batched BF16 SDPA candidate generation for `--model_path` (e.g., `google/gemma-4-E4B-it`
           or any post-trained standalone HF checkpoint) across `--seeds 42,43,44` using the
           model's stock Hub chat template (`enable_thinking=False`, audio-tower eager fix for
           Gemma 4 E2B/E4B Issue #411, wide-head SDPA safety for `global_head_dim=512`).
  Stage 2: Two-pass source-free `Qwen/Qwen3-8B` verifier (batched BF16 greedy HF `generate`,
           `enable_thinking=False`, deduplicated across seeds):
             - Pass A (source-free): weighted atomic claim recall (0.0 / 0.5 / 1.0)
             - Pass B (source-grounded): claim precision + hype exaggeration audit
  Stage 3: Frozen `Qwen/Qwen3-4B-Base` perplexity canary (batched forward pass, Goldilocks [8, 32]).
  Stage 4: Deterministic `schema.py` checks (pin survival, format compliance, structural/seed/
           pre-2022 Antislop/1k, compression ratio, FKGL), composite reward (`Rew`), single-knob
           counterfactual isolation (`eval_counterfactual.jsonl`), OOD breakdown, and 3-seed
           mean +/- std aggregation written OUTSIDE the repo (`--output_dir /tmp/unslopper_eval`).

Usage:
  # Local pure-Python self-test (zero GPU, zero network):
  python unslopper/eval_unslopper.py --selftest

  # Full 3-seed evaluation inside Halo Docker image (local dir or public HF dataset repo):
  python unslopper/eval_unslopper.py \
      --model_path google/gemma-4-E4B-it \
      --eval_data akhilaaa3/unslopper-ft-gemma-data \
      --seeds 42,43,44 \
      --output_dir /tmp/unslopper_eval \
      --report_to=none
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from schema import (  # noqa: E402
    ControlConfig,
    SYSTEM_PROMPT,
    build_chat_messages,
    compute_unslopper_reward,
    pin_survival_score,
    word_count,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_VERIFIER_MODEL = "Qwen/Qwen3-8B"
DEFAULT_PPL_MODEL = "Qwen/Qwen3-4B-Base"
GOLDILOCKS_PPL_LOW = 8.0
GOLDILOCKS_PPL_HIGH = 32.0
PIN_KINDS = ("numbers", "code", "quotes", "links")
DIAL_KEYS = ("coverage", "audience", "format", "tone", "cut", "hype", "preserve")

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.I)
_THINK_LEAK_RE = re.compile(r"</?think>|<\|channel>\s*thought|<channel\|>|<\|think\|>", re.I)
_SENT_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)")


# ---------------------------------------------------------------------------
# Data Loading & Normalization
# ---------------------------------------------------------------------------

def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    return rows


def _load_antislop_table(path: Path) -> Dict[str, float]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing antislop table at {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "table" in raw and isinstance(raw["table"], dict):
        raw = raw["table"]
    if not isinstance(raw, dict):
        raise ValueError(f"Unexpected antislop_table.json structure at {path}")
    out: Dict[str, float] = {}
    for k, v in raw.items():
        lk = str(k).lower()
        fv = float(v)
        if lk not in out or fv > out[lk]:
            out[lk] = fv
    return out


def _resolve_eval_files(eval_data: str) -> Tuple[Path, Path, Path]:
    """Resolve (eval_main.jsonl, eval_counterfactual.jsonl, antislop_table.json)
    from either a local directory or a HuggingFace dataset repo ID."""
    required = ("eval_main.jsonl", "eval_counterfactual.jsonl", "antislop_table.json")
    local_root = Path(eval_data)
    if local_root.is_dir():
        found: List[Path] = []
        for fname in required:
            cand_direct = local_root / fname
            cand_sub = local_root / "data" / fname
            if cand_direct.is_file():
                found.append(cand_direct)
            elif cand_sub.is_file():
                found.append(cand_sub)
            else:
                raise FileNotFoundError(
                    f"Required eval asset '{fname}' not found under {local_root} or {local_root / 'data'}"
                )
        return found[0], found[1], found[2]

    # Treat as HuggingFace dataset repo ID (zero token required for public repos)
    from huggingface_hub import hf_hub_download

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    downloaded: List[Path] = []
    for fname in required:
        last_err: Optional[Exception] = None
        resolved_path: Optional[Path] = None
        for remote_name in (f"data/{fname}", fname):
            try:
                p = hf_hub_download(
                    repo_id=eval_data,
                    filename=remote_name,
                    repo_type="dataset",
                    token=token,
                )
                resolved_path = Path(p)
                break
            except Exception as exc:
                last_err = exc
        if resolved_path is None:
            raise FileNotFoundError(
                f"Could not download '{fname}' from HF dataset repo '{eval_data}' "
                f"(tried data/{fname} and {fname}): {last_err}"
            )
        downloaded.append(resolved_path)
    return downloaded[0], downloaded[1], downloaded[2]


def _extract_slop_text(item: Dict[str, Any]) -> str:
    for key in ("slop_text", "ai_slop", "input", "source", "source_text", "text"):
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    raise KeyError(f"Item {item.get('id')} missing slop_text field; keys={list(item.keys())}")


def _extract_config(item: Dict[str, Any]) -> ControlConfig:
    cfg = item.get("config")
    if isinstance(cfg, ControlConfig):
        return cfg.validate()
    if isinstance(cfg, dict):
        return ControlConfig.from_dict(cfg)
    if any(k in item for k in DIAL_KEYS):
        return ControlConfig.from_dict(item)
    raise KeyError(f"Item {item.get('id')} missing config dict; keys={list(item.keys())}")


def _normalize_claims(raw_claims: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw_claims, list):
        return []
    out: List[Dict[str, Any]] = []
    for c in raw_claims:
        if isinstance(c, str):
            txt = c.strip()
            if txt:
                out.append({"id": len(out) + 1, "claim": txt, "weight": 1.0, "lock": "none"})
        elif isinstance(c, dict):
            txt = str(c.get("claim") or c.get("text") or "").strip()
            w = float(c.get("weight", 1.0))
            if txt and w > 0.0:
                out.append(
                    {
                        "id": len(out) + 1,
                        "claim": txt,
                        "weight": w,
                        "lock": str(c.get("lock", "none")),
                    }
                )
    return out


def _classify_ood(item: Dict[str, Any]) -> Tuple[str, str]:
    fam = str(
        item.get("source_family")
        or item.get("slop_family")
        or item.get("slop_model")
        or item.get("generator_model")
        or item.get("generator_family")
        or "unknown"
    ).strip()
    if "is_ood" in item and isinstance(item["is_ood"], bool):
        return ("held_out_ood" if item["is_ood"] else "in_family", fam)
    if "ood" in item and isinstance(item["ood"], bool):
        return ("held_out_ood" if item["ood"] else "in_family", fam)
    low = fam.lower()
    if any(tok in low for tok in ("deepseek", "llama", "ood", "held_out", "held-out")):
        return ("held_out_ood", fam)
    return ("in_family", fam)


def _text_hash(text: str) -> str:
    return hashlib.sha256((text or "").strip().encode("utf-8")).hexdigest()[:16]


def _normalize_eval_items(rows: List[Dict[str, Any]], split: str) -> List[Dict[str, Any]]:
    norm: List[Dict[str, Any]] = []
    for idx, raw in enumerate(rows):
        slop_text = _extract_slop_text(raw)
        cfg = _extract_config(raw)
        claims = _normalize_claims(raw.get("claims", []))
        ood_bucket, source_family = _classify_ood(raw)
        item_id = str(raw.get("id") or f"{split}_{idx:04d}")
        group_id = str(
            raw.get("group_id")
            or raw.get("base_id")
            or raw.get("parent_id")
            or raw.get("source_id")
            or _text_hash(slop_text)
        )
        flip_axis = str(
            raw.get("flip_axis")
            or raw.get("knob")
            or raw.get("axis")
            or raw.get("flip_type")
            or ""
        ).strip().lower()
        norm.append(
            {
                "idx": idx,
                "split": split,
                "id": item_id,
                "group_id": group_id,
                "text_hash": _text_hash(slop_text),
                "flip_axis": flip_axis,
                "pillar": str(raw.get("pillar") or "unknown"),
                "domain": str(raw.get("domain") or "unknown"),
                "source_family": source_family,
                "ood_bucket": ood_bucket,
                "slop_text": slop_text,
                "config": cfg.to_dict(),
                "claims": claims,
            }
        )
    return norm


# ---------------------------------------------------------------------------
# Verifier Prompts & JSON Parsers (Two-Pass Source-Free)
# ---------------------------------------------------------------------------

def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Robustly extract the first valid JSON dict from LLM output."""
    if not text:
        return None
    s = re.sub(r"<think>[\s\S]*?</think>", "", text).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    for m in _FENCE_RE.finditer(s):
        block = m.group(1).strip()
        try:
            obj = json.loads(block)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    start_idx = s.find("{")
    while start_idx != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start_idx, len(s)):
            ch = s[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        cand = s[start_idx : i + 1]
                        try:
                            obj = json.loads(cand)
                            if isinstance(obj, dict):
                                return obj
                        except json.JSONDecodeError:
                            break
        start_idx = s.find("{", start_idx + 1)
    return None


def _build_verifier_recall_messages(
    rewritten_text: str,
    claims: List[Dict[str, Any]],
    strict_retry: bool = False,
) -> List[Dict[str, str]]:
    """Source-free recall prompt: NEVER includes SOURCE so verifier cannot hallucinate dropped facts."""
    claim_lines = "\n".join(
        f"[{c['id']}] (w={c['weight']}, lock={c['lock']}): {c['claim']}"
        for c in claims
    )
    sys_msg = (
        "You are a strict, impartial source-free factual entailment auditor.\n"
        "For EACH numbered atomic claim below, judge whether REWRITTEN TEXT alone entails it:\n"
        "- 1.0: Fully entailed (core fact, key numbers/code/quotes, and essential caveat preserved; "
        "concise paraphrasing is completely fine).\n"
        "- 0.5: Partially preserved (main idea present, but a specific detail, number, or caveat is omitted/weakened).\n"
        "- 0.0: Not entailed (omitted or contradicted).\n"
        "Respond ONLY with a compact single-line JSON object mapping every claim ID string to 1.0, 0.5, or 0.0:\n"
        '{"entailed": {"1": 1.0, "2": 0.5, "3": 0.0}}\n'
        "No markdown fences, no commentary."
    )
    if strict_retry:
        sys_msg += "\nCRITICAL: Output raw single-line JSON ONLY starting with '{' and ending with '}'."

    user_msg = (
        f"<rewritten_text>\n{rewritten_text.strip()}\n</rewritten_text>\n\n"
        f"<atomic_claims>\n{claim_lines}\n</atomic_claims>\n\n"
        f"Return JSON entailment scores for all {len(claims)} claim IDs."
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def _build_verifier_precision_messages(
    source_text: str,
    rewritten_text: str,
    hype_level: str,
    strict_retry: bool = False,
) -> List[Dict[str, str]]:
    """Faithfulness + anti-exaggeration prompt: deliberate omissions NEVER penalize precision."""
    sys_msg = (
        "You are a strict factual precision and anti-exaggeration auditor.\n"
        "Compare REWRITTEN TEXT against SOURCE TEXT:\n"
        "1. Count concrete factual claims in REWRITTEN TEXT (`total_output_claims`, int >= 0).\n"
        "2. Count how many are strictly supported or validly entailed by SOURCE TEXT "
        "(`supported_output_claims`, int <= total_output_claims). Deliberate omissions or "
        "concise paraphrasing do NOT lower precision. Invented facts, invented numbers, "
        "unsupported causal leaps, or distorted caveats count as unsupported.\n"
        "3. Set `hype_exaggeration` to true ONLY if REWRITTEN TEXT inflates claims beyond SOURCE TEXT "
        "(invented multipliers/percentages, stronger guarantees like 'always'/'eliminates'/'guaranteed', "
        "or ungrounded superlatives like 'revolutionary'/'game-changing'/'10x' not justified by source). "
        "Energetic, tight, grounded phrasing with zero inflated claims is false.\n"
        "Respond ONLY with compact single-line JSON:\n"
        '{"total_output_claims": 5, "supported_output_claims": 5, "hype_exaggeration": false}\n'
        "No markdown fences, no commentary."
    )
    if strict_retry:
        sys_msg += "\nCRITICAL: Output raw single-line JSON ONLY starting with '{' and ending with '}'."

    user_msg = (
        f"Requested hype setting: {hype_level}\n\n"
        f"<source_text>\n{source_text.strip()}\n</source_text>\n\n"
        f"<rewritten_text>\n{rewritten_text.strip()}\n</rewritten_text>\n\n"
        "Audit claim precision and hype exaggeration now."
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def _snap_entailment_score(val: Any) -> Optional[float]:
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("1", "1.0", "yes", "true", "entailed", "full"):
            return 1.0
        if low in ("0.5", "partial", "partially"):
            return 0.5
        if low in ("0", "0.0", "no", "false", "missing", "contradicted"):
            return 0.0
        try:
            val = float(low)
        except ValueError:
            return None
    if isinstance(val, (int, float)) and math.isfinite(float(val)):
        f = float(val)
        if f >= 0.75:
            return 1.0
        if f >= 0.25:
            return 0.5
        return 0.0
    return None


def _parse_recall_response(
    raw_text: str,
    claims: List[Dict[str, Any]],
) -> Tuple[Optional[float], List[Dict[str, Any]], bool]:
    """Parse recall verifier response into `(weighted_claim_recall, verdicts, parsed_ok)`."""
    if not claims:
        return (1.0, [], True)

    obj = _extract_json_object(raw_text)
    by_id: Dict[int, float] = {}

    if obj is not None:
        ent = obj.get("entailed")
        verdicts_raw = obj.get("verdicts")
        if isinstance(ent, dict):
            for k, v in ent.items():
                m_id = re.search(r"\d+", str(k))
                if not m_id:
                    continue
                sc = _snap_entailment_score(v)
                if sc is not None:
                    by_id[int(m_id.group(0))] = sc
        elif isinstance(verdicts_raw, list):
            positional: List[Optional[float]] = []
            for entry in verdicts_raw:
                if not isinstance(entry, dict):
                    positional.append(_snap_entailment_score(entry))
                    continue
                sc = _snap_entailment_score(entry.get("score", entry.get("verdict", entry.get("entailed"))))
                positional.append(sc)
                if "id" in entry and sc is not None:
                    try:
                        by_id[int(entry["id"])] = sc
                    except (TypeError, ValueError):
                        pass
            if len(by_id) < len(claims) and len(positional) == len(claims):
                for c, sc in zip(claims, positional):
                    if c["id"] not in by_id and sc is not None:
                        by_id[c["id"]] = sc
        else:
            for k, v in obj.items():
                m_id = re.fullmatch(r"\[?\s*(\d+)\s*\]?", str(k).strip())
                if not m_id:
                    continue
                sc = _snap_entailment_score(v)
                if sc is not None:
                    by_id[int(m_id.group(1))] = sc
    else:
        for m_kv in re.finditer(r'"(\d+)"\s*:\s*(1\.0|0\.5|0\.0|0|1|true|false)', raw_text or "", re.I):
            sc = _snap_entailment_score(m_kv.group(2))
            if sc is not None:
                by_id[int(m_kv.group(1))] = sc

    if not by_id:
        return (None, [], False)

    matched = 0
    num = 0.0
    den = 0.0
    details: List[Dict[str, Any]] = []
    for c in claims:
        w = float(c["weight"])
        sc = by_id.get(c["id"])
        if sc is not None:
            matched += 1
        else:
            sc = 0.0
        num += w * sc
        den += w
        details.append({"id": c["id"], "weight": w, "score": sc})

    parsed_ok = matched >= max(1, math.ceil(0.8 * len(claims)))
    if not parsed_ok:
        return (None, details, False)
    recall = num / den if den > 0 else 1.0
    return (round(max(0.0, min(1.0, recall)), 4), details, True)


def _parse_precision_response(
    raw_text: str,
) -> Tuple[Optional[Dict[str, Any]], bool]:
    """Parse precision + hype exaggeration JSON into `(parsed_dict, parsed_ok)`."""
    obj = _extract_json_object(raw_text)
    if not obj:
        return (None, False)

    if "total_output_claims" in obj and "supported_output_claims" in obj:
        try:
            tot = max(0, int(obj["total_output_claims"]))
            sup = max(0, int(obj["supported_output_claims"]))
        except (TypeError, ValueError):
            return (None, False)
        sup = min(sup, tot)
        prec = 1.0 if tot == 0 else sup / tot
    elif "precision" in obj:
        try:
            prec = float(obj["precision"])
        except (TypeError, ValueError):
            return (None, False)
        if 1.0 < prec <= 100.0:
            prec = prec / 100.0
        prec = max(0.0, min(1.0, prec))
        tot, sup = 1, int(round(prec))
    else:
        return (None, False)

    exag_raw = obj.get("hype_exaggeration", False)
    if isinstance(exag_raw, bool):
        exag = exag_raw
    elif isinstance(exag_raw, str):
        exag = exag_raw.strip().lower() in ("true", "yes", "1")
    else:
        exag = bool(exag_raw)

    unsup = obj.get("unsupported_claims", [])
    if not isinstance(unsup, list):
        unsup = [str(unsup)] if unsup else []
    unsup = [str(x).strip() for x in unsup if str(x).strip()][:10]
    reason = str(obj.get("exaggeration_reason") or "").strip()[:240]

    return (
        {
            "total_output_claims": tot,
            "supported_output_claims": sup,
            "claim_precision": round(max(0.0, min(1.0, prec)), 4),
            "unsupported_claims": unsup,
            "verifier_exaggerated": exag,
            "exaggeration_reason": reason,
        },
        True,
    )


# ---------------------------------------------------------------------------
# GPU Stage Helpers (Pure PyTorch / transformers, Zero Extra Dependencies)
# ---------------------------------------------------------------------------

def _resolve_model_attn_implementation(config: Any, requested: str = "sdpa") -> Any:
    """Resolve `attn_implementation` safely for Gemma-4 E2B/E4B (Issue #411 audio tower is eager-only)."""
    sub_configs = getattr(config, "sub_configs", None) or {}
    if getattr(config, "audio_config", None) is not None and sub_configs:
        present = [name for name in sub_configs if getattr(config, name, None) is not None]
        # Leaving audio_config as None lets transformers pick its class default ('eager')
        # while text_config and vision_config stay on 'sdpa' (exact Halo #411 fix).
        return {
            "": requested,
            **{name: (None if name == "audio_config" else requested) for name in present},
        }
    return requested


def _load_hf_model(model_path: str, token: Optional[str] = None) -> Tuple[Any, Any, bool]:
    """Load tokenizer + BF16 model with Gemma-4 audio-tower fix and wide-head check.

    Returns `(model, tokenizer, is_wide_head)`.
    """
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if os.path.isdir(model_path) and os.path.isfile(os.path.join(model_path, "adapter_config.json")):
        if not any(
            os.path.isfile(os.path.join(model_path, fn))
            for fn in ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin")
        ):
            raise RuntimeError(
                f"Checkpoint {model_path} appears to be an unmerged LoRA adapter; "
                "merge weights to a standalone HF checkpoint before evaluating."
            )

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=False, token=token)
    attn_impl = _resolve_model_attn_implementation(config, "sdpa")

    text_cfg = getattr(config, "text_config", config)
    dims: List[int] = []
    plc = getattr(text_cfg, "per_layer_config", None)
    if plc:
        for lc in plc:
            try:
                hd = getattr(lc, "head_dim", None)
                if isinstance(hd, int):
                    dims.append(hd)
            except Exception:
                pass
    for attr in ("global_head_dim", "head_dim"):
        try:
            val = getattr(text_cfg, attr, None)
            if isinstance(val, int):
                dims.append(val)
        except Exception:
            pass
    is_wide_head = (max(dims) > 256) if dims else (getattr(config, "model_type", "") == "gemma4")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False, token=token)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    def _from_pretrained(cls: Any) -> Any:
        try:
            return cls.from_pretrained(
                model_path,
                dtype=torch.bfloat16,
                attn_implementation=attn_impl,
                trust_remote_code=False,
                token=token,
            )
        except TypeError:
            return cls.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                attn_implementation=attn_impl,
                trust_remote_code=False,
                token=token,
            )

    try:
        model = _from_pretrained(AutoModelForCausalLM)
    except ValueError:
        from transformers import AutoModelForImageTextToText

        model = _from_pretrained(AutoModelForImageTextToText)

    model = model.to("cuda")
    model.eval()
    return model, tokenizer, is_wide_head


def _collect_eos_token_ids(model: Any, tokenizer: Any) -> List[int]:
    ids: List[int] = []
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None and gen_cfg.eos_token_id is not None:
        raw = gen_cfg.eos_token_id
        if isinstance(raw, int):
            ids.append(raw)
        elif isinstance(raw, (list, tuple)):
            ids.extend(int(x) for x in raw if x is not None)
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, int):
            ids.append(tokenizer.eos_token_id)
        elif isinstance(tokenizer.eos_token_id, (list, tuple)):
            ids.extend(int(x) for x in tokenizer.eos_token_id if x is not None)
    # Include Gemma-4 `<turn|>` and Qwen `<|im_end|>` explicitly if present in vocab
    for tok_str in ("<turn|>", "<|im_end|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id:
            ids.append(tid)
    # Deduplicate preserving order
    seen = set()
    out: List[int] = []
    for x in ids:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _apply_chat_template_no_think(tokenizer: Any, messages: List[Dict[str, str]]) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def _stage1_generate_candidates(
    model_path: str,
    all_eval_items: List[Dict[str, Any]],
    seeds: List[int],
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    max_prompt_tokens: int,
    batch_size: int,
    token: Optional[str] = None,
) -> Tuple[Dict[int, Dict[str, Dict[str, Any]]], Dict[str, Any]]:
    """Stage 1: Batched BF16 SDPA candidate generation across all seeds."""
    t0 = time.time()
    if model_path == "raw_slop":
        per_seed = {
            seed: {
                it["key"]: {"output": it["slop_text"], "thinking_tag_leak": False, "gen_tokens": 0}
                for it in all_eval_items
            }
            for seed in seeds
        }
        return per_seed, {"elapsed_sec": 0.0, "thinking_tag_leak_count": 0, "truncated_prompts": 0}

    import torch

    print(
        f"[stage1-gen] Loading model={model_path} for {len(all_eval_items)} items x {len(seeds)} seeds "
        f"(temp={temperature}, top_p={top_p}, max_new={max_new_tokens}, bs={batch_size})...",
        flush=True,
    )
    model, tokenizer, is_wide_head = _load_hf_model(model_path, token=token)
    eos_ids = _collect_eos_token_ids(model, tokenizer)
    pad_id = int(tokenizer.pad_token_id)

    # Save CUDA SDP backend flags and ensure safe dispatch for Gemma 4 wide heads (head_dim=512)
    prev_flash = torch.backends.cuda.flash_sdp_enabled()
    prev_cudnn = torch.backends.cuda.cudnn_sdp_enabled()
    prev_mem = torch.backends.cuda.mem_efficient_sdp_enabled()
    prev_math = torch.backends.cuda.math_sdp_enabled()
    if is_wide_head:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
        print("[stage1-gen] Wide-head model detected (>256): disabled flash/cudnn SDP, using mem_efficient+math.", flush=True)

    # Pre-render and tokenize all prompts once (sorted by length for minimal left-padding waste)
    rendered_items: List[Tuple[str, str, int]] = []
    trunc_count = 0
    for it in all_eval_items:
        cfg = ControlConfig.from_dict(it["config"])
        slop_txt = it["slop_text"]
        prompt = _apply_chat_template_no_think(tokenizer, build_chat_messages(slop_txt, cfg))
        tok_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(tok_ids) > max_prompt_tokens:
            trunc_count += 1
            slop_ids = tokenizer.encode(slop_txt, add_special_tokens=False)[: max(256, max_prompt_tokens - 512)]
            slop_short = tokenizer.decode(slop_ids, skip_special_tokens=True)
            prompt = _apply_chat_template_no_think(tokenizer, build_chat_messages(slop_short, cfg))
            tok_ids = tokenizer.encode(prompt, add_special_tokens=False)
        rendered_items.append((it["key"], prompt, len(tok_ids)))

    # Sort deterministically by (token_len, key) so batching is reproducible and padding is minimal
    rendered_items.sort(key=lambda x: (x[2], x[0]))
    if trunc_count:
        print(f"[stage1-gen] Truncated {trunc_count} oversized prompts to <= {max_prompt_tokens} tokens.", flush=True)

    do_sample = temperature > 0.0
    per_seed_outputs: Dict[int, Dict[str, Dict[str, Any]]] = {}
    total_leaks = 0

    try:
        with torch.inference_mode():
            for seed in seeds:
                t_seed = time.time()
                random.seed(seed)
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)

                seed_map: Dict[str, Dict[str, Any]] = {}
                seed_leaks = 0
                for start in range(0, len(rendered_items), batch_size):
                    chunk = rendered_items[start : start + batch_size]
                    prompts = [x[1] for x in chunk]
                    enc = tokenizer(
                        prompts,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=max_prompt_tokens,
                        add_special_tokens=False,
                    )
                    input_ids = enc["input_ids"].to("cuda", non_blocking=True)
                    attention_mask = enc["attention_mask"].to("cuda", non_blocking=True)
                    prompt_len = input_ids.shape[1]

                    gen_kwargs: Dict[str, Any] = {
                        "input_ids": input_ids,
                        "attention_mask": attention_mask,
                        "max_new_tokens": max_new_tokens,
                        "do_sample": do_sample,
                        "pad_token_id": pad_id,
                        "eos_token_id": eos_ids if eos_ids else tokenizer.eos_token_id,
                        "use_cache": True,
                    }
                    if do_sample:
                        gen_kwargs["temperature"] = temperature
                        gen_kwargs["top_p"] = top_p

                    out_ids = model.generate(**gen_kwargs)
                    gen_only = out_ids[:, prompt_len:]

                    for row_i, (key, _, _) in enumerate(chunk):
                        seq_ids = gen_only[row_i].tolist()
                        # Trim trailing pad tokens
                        while seq_ids and seq_ids[-1] == pad_id:
                            seq_ids.pop()
                        raw_special = tokenizer.decode(seq_ids, skip_special_tokens=False)
                        clean_text = tokenizer.decode(seq_ids, skip_special_tokens=True).strip()
                        has_leak = bool(_THINK_LEAK_RE.search(raw_special) or _THINK_LEAK_RE.search(clean_text))
                        if has_leak:
                            seed_leaks += 1
                        seed_map[key] = {
                            "output": clean_text,
                            "thinking_tag_leak": has_leak,
                            "gen_tokens": len(seq_ids),
                        }
                    del enc, input_ids, attention_mask, out_ids, gen_only

                per_seed_outputs[seed] = seed_map
                total_leaks += seed_leaks
                print(
                    f"[stage1-gen] Seed {seed} done: {len(seed_map)} outputs in {time.time() - t_seed:.1f}s "
                    f"(think_leaks={seed_leaks})",
                    flush=True,
                )
    finally:
        # Restore SDP flags and reclaim 100% VRAM before Stage 2
        torch.backends.cuda.enable_flash_sdp(prev_flash)
        torch.backends.cuda.enable_cudnn_sdp(prev_cudnn)
        torch.backends.cuda.enable_mem_efficient_sdp(prev_mem)
        torch.backends.cuda.enable_math_sdp(prev_math)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    elapsed = round(time.time() - t0, 2)
    print(f"[stage1-gen] Completed all {len(seeds)} seeds in {elapsed:.1f}s (total think_leaks={total_leaks})", flush=True)
    return per_seed_outputs, {
        "elapsed_sec": elapsed,
        "thinking_tag_leak_count": total_leaks,
        "truncated_prompts": trunc_count,
    }


def _stage2_verify_two_pass(
    verifier_model_id: str,
    records: List[Dict[str, Any]],
    batch_size: int,
    token: Optional[str] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Stage 2: Deduplicated two-pass source-free verifier (`Qwen/Qwen3-8B` default) in pure HF BF16."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    # Deduplicate records by (item_key, output_hash) so identical outputs across seeds are graded once
    unique_records: Dict[str, Dict[str, Any]] = {}
    rec_to_ukey: Dict[str, str] = {}
    for rec in records:
        ukey = f"{rec['item_key']}||{_text_hash(rec['output'])}"
        rec_to_ukey[rec["key"]] = ukey
        if ukey not in unique_records:
            unique_records[ukey] = rec

    u_list = list(unique_records.items())
    print(
        f"[stage2-ver] Loading {verifier_model_id} for {len(records)} records "
        f"({len(u_list)} unique after cross-seed dedup, bs={batch_size})...",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(verifier_model_id, trust_remote_code=False, token=token)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    try:
        model = AutoModelForCausalLM.from_pretrained(
            verifier_model_id,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=False,
            token=token,
        ).to("cuda")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            verifier_model_id,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=False,
            token=token,
        ).to("cuda")
    model.eval()
    eos_ids = _collect_eos_token_ids(model, tokenizer)
    pad_id = int(tokenizer.pad_token_id)

    def _clip_text(txt: str, max_toks: int) -> str:
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) <= max_toks:
            return txt
        return tokenizer.decode(ids[:max_toks], skip_special_tokens=True)

    def _fmt(msgs: List[Dict[str, str]], max_prompt_toks: int = 3800) -> Tuple[str, int]:
        p = _apply_chat_template_no_think(tokenizer, msgs)
        n_tok = len(tokenizer.encode(p, add_special_tokens=False))
        if n_tok > max_prompt_toks:
            clipped_user = _clip_text(msgs[1]["content"], max_prompt_toks - 400)
            p = _apply_chat_template_no_think(tokenizer, [msgs[0], {"role": "user", "content": clipped_user}])
            n_tok = len(tokenizer.encode(p, add_special_tokens=False))
        return p, n_tok

    @torch.inference_mode()
    def _batched_greedy(prompt_items: List[Tuple[int, str, int]], max_new: int, max_len: int = 4096) -> Dict[int, str]:
        if not prompt_items:
            return {}
        ordered = sorted(prompt_items, key=lambda x: x[2])
        results: Dict[int, str] = {}
        for start in range(0, len(ordered), batch_size):
            chunk = ordered[start : start + batch_size]
            enc = tokenizer(
                [x[1] for x in chunk],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_len,
                add_special_tokens=False,
            )
            input_ids = enc["input_ids"].to("cuda", non_blocking=True)
            attention_mask = enc["attention_mask"].to("cuda", non_blocking=True)
            plen = input_ids.shape[1]
            out_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_ids if eos_ids else tokenizer.eos_token_id,
                use_cache=True,
            )
            gen_only = out_ids[:, plen:]
            for row_i, (idx_id, _, _) in enumerate(chunk):
                results[idx_id] = tokenizer.decode(gen_only[row_i], skip_special_tokens=True).strip()
            del enc, input_ids, attention_mask, out_ids, gen_only
        return results

    recall_jobs: List[Tuple[int, str, int]] = []
    prec_jobs: List[Tuple[int, str, int]] = []
    recall_results: Dict[int, Dict[str, Any]] = {}
    prec_results: Dict[int, Dict[str, Any]] = {}

    for i, (_, rec) in enumerate(u_list):
        out_txt = (rec.get("output") or "").strip()
        claims = rec.get("claims") or []
        if word_count(out_txt) < 3:
            recall_results[i] = {
                "weighted_claim_recall": 0.0,
                "claim_verdicts": [{"id": c["id"], "weight": c["weight"], "score": 0.0} for c in claims],
                "recall_parse_ok": True,
            }
            prec_results[i] = {
                "total_output_claims": 0,
                "supported_output_claims": 0,
                "claim_precision": 0.0,
                "unsupported_claims": [],
                "verifier_exaggerated": False,
                "exaggeration_reason": "",
                "precision_parse_ok": True,
            }
            continue

        if claims:
            p_str, n_tok = _fmt(_build_verifier_recall_messages(out_txt, claims, strict_retry=False))
            recall_jobs.append((i, p_str, n_tok))
        else:
            recall_results[i] = {
                "weighted_claim_recall": 1.0,
                "claim_verdicts": [],
                "recall_parse_ok": True,
            }

        p_prec, n_prec = _fmt(
            _build_verifier_precision_messages(
                rec["slop_text"],
                out_txt,
                str(rec["config"].get("hype", "off")),
                strict_retry=False,
            )
        )
        prec_jobs.append((i, p_prec, n_prec))

    recall_parse_fails = 0
    prec_parse_fails = 0
    try:
        # --- Pass A: Source-Free Weighted Claim Recall ---
        t_a = time.time()
        print(f"[stage2-ver] Pass A (Source-Free Recall): {len(recall_jobs)} prompts...", flush=True)
        raw_a = _batched_greedy(recall_jobs, max_new=256)
        retry_a: List[Tuple[int, str, int]] = []
        for i, _, _ in recall_jobs:
            rec_val, details, ok = _parse_recall_response(raw_a.get(i, ""), u_list[i][1]["claims"])
            if ok and rec_val is not None:
                recall_results[i] = {
                    "weighted_claim_recall": rec_val,
                    "claim_verdicts": details,
                    "recall_parse_ok": True,
                }
            else:
                p_r, n_r = _fmt(_build_verifier_recall_messages(u_list[i][1]["output"], u_list[i][1]["claims"], strict_retry=True))
                retry_a.append((i, p_r, n_r))

        if retry_a:
            print(f"[stage2-ver] Retrying {len(retry_a)} recall prompts...", flush=True)
            raw_a2 = _batched_greedy(retry_a, max_new=384)
            for i, _, _ in retry_a:
                rec_val, details, ok = _parse_recall_response(raw_a2.get(i, ""), u_list[i][1]["claims"])
                if ok and rec_val is not None:
                    recall_results[i] = {
                        "weighted_claim_recall": rec_val,
                        "claim_verdicts": details,
                        "recall_parse_ok": True,
                    }
                else:
                    recall_parse_fails += 1
                    recall_results[i] = {
                        "weighted_claim_recall": 0.0,
                        "claim_verdicts": details,
                        "recall_parse_ok": False,
                    }
        print(f"[stage2-ver] Pass A finished in {time.time() - t_a:.1f}s (parse_fails={recall_parse_fails})", flush=True)

        # --- Pass B: Claim Precision + Hype Exaggeration ---
        t_b = time.time()
        print(f"[stage2-ver] Pass B (Precision + Anti-Exaggeration): {len(prec_jobs)} prompts...", flush=True)
        raw_b = _batched_greedy(prec_jobs, max_new=96)
        retry_b: List[Tuple[int, str, int]] = []
        for i, _, _ in prec_jobs:
            parsed, ok = _parse_precision_response(raw_b.get(i, ""))
            if ok and parsed is not None:
                parsed["precision_parse_ok"] = True
                prec_results[i] = parsed
            else:
                rec_i = u_list[i][1]
                p_r, n_r = _fmt(
                    _build_verifier_precision_messages(
                        rec_i["slop_text"],
                        rec_i["output"],
                        str(rec_i["config"].get("hype", "off")),
                        strict_retry=True,
                    )
                )
                retry_b.append((i, p_r, n_r))

        if retry_b:
            print(f"[stage2-ver] Retrying {len(retry_b)} precision prompts...", flush=True)
            raw_b2 = _batched_greedy(retry_b, max_new=160)
            for i, _, _ in retry_b:
                parsed, ok = _parse_precision_response(raw_b2.get(i, ""))
                if ok and parsed is not None:
                    parsed["precision_parse_ok"] = True
                    prec_results[i] = parsed
                else:
                    prec_parse_fails += 1
                    prec_results[i] = {
                        "total_output_claims": 0,
                        "supported_output_claims": 0,
                        "claim_precision": 0.0,
                        "unsupported_claims": [],
                        "verifier_exaggerated": False,
                        "exaggeration_reason": "parse_failed",
                        "precision_parse_ok": False,
                    }
        print(f"[stage2-ver] Pass B finished in {time.time() - t_b:.1f}s (parse_fails={prec_parse_fails})", flush=True)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()

    by_ukey = {ukey: {**recall_results[i], **prec_results[i]} for i, (ukey, _) in enumerate(u_list)}
    by_rec_key = {rec["key"]: by_ukey[rec_to_ukey[rec["key"]]] for rec in records}

    elapsed = round(time.time() - t0, 2)
    meta = {
        "verifier_model": verifier_model_id,
        "total_records_graded": len(records),
        "unique_records_graded": len(u_list),
        "recall_parse_fails": recall_parse_fails,
        "precision_parse_fails": prec_parse_fails,
        "elapsed_sec": elapsed,
    }
    print(f"[stage2-ver] Done in {elapsed:.1f}s | {meta}", flush=True)
    return by_rec_key, meta


def _stage3_ppl_canary(
    ppl_model_id: str,
    texts_by_hash: Dict[str, str],
    batch_size: int = 16,
    max_len: int = 2048,
    stride: int = 1024,
    token: Optional[str] = None,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Stage 3: Frozen Base-LM perplexity canary (`Qwen/Qwen3-4B-Base`, pure PyTorch forward pass)."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    print(f"[stage3-ppl] Loading {ppl_model_id} for {len(texts_by_hash)} unique texts (bs={batch_size})...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(ppl_model_id, trust_remote_code=False, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    try:
        model = AutoModelForCausalLM.from_pretrained(
            ppl_model_id,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=False,
            token=token,
        ).to("cuda")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            ppl_model_id,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=False,
            token=token,
        ).to("cuda")
    model.eval()

    short_items: List[Tuple[str, List[int]]] = []
    long_items: List[Tuple[str, List[int]]] = []
    ppl_map: Dict[str, float] = {}

    for h, txt in texts_by_hash.items():
        clean = (txt or "").strip()
        if not clean:
            ppl_map[h] = 1000.0
            continue
        ids = tokenizer.encode(clean, add_special_tokens=False)
        if len(ids) < 2:
            ppl_map[h] = 1000.0
            continue
        if len(ids) <= max_len:
            short_items.append((h, ids))
        else:
            long_items.append((h, ids))

    short_items.sort(key=lambda x: len(x[1]))
    pad_id = int(tokenizer.pad_token_id)

    @torch.inference_mode()
    def _score_batch(batch: List[Tuple[str, List[int]]]) -> Dict[str, float]:
        max_t = max(len(ids) for _, ids in batch)
        bsz = len(batch)
        input_ids = torch.full((bsz, max_t), pad_id, dtype=torch.long, device="cuda")
        attn_mask = torch.zeros((bsz, max_t), dtype=torch.long, device="cuda")
        labels = torch.full((bsz, max_t), -100, dtype=torch.long, device="cuda")
        for b_i, (_, ids) in enumerate(batch):
            L = len(ids)
            t = torch.tensor(ids, dtype=torch.long, device="cuda")
            input_ids[b_i, :L] = t
            attn_mask[b_i, :L] = 1
            labels[b_i, :L] = t

        logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
        shift_logits = logits[:, :-1, :].float()
        shift_labels = labels[:, 1:]
        tok_loss = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view(bsz, max_t - 1)
        valid = (shift_labels != -100).float()
        mean_nll = (tok_loss * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)

        out: Dict[str, float] = {}
        for b_i, (h, _) in enumerate(batch):
            nll = float(mean_nll[b_i].item())
            out[h] = 1000.0 if not math.isfinite(nll) else round(min(10000.0, math.exp(min(20.0, nll))), 4)
        del logits, shift_logits, tok_loss, input_ids, attn_mask, labels
        return out

    padding_diff = 0.0
    try:
        for start in range(0, len(short_items), batch_size):
            ppl_map.update(_score_batch(short_items[start : start + batch_size]))

        if len(short_items) >= 2:
            h0, ids0 = short_items[0]
            single = _score_batch([(h0, ids0)])[h0]
            padding_diff = round(abs(single - ppl_map[h0]), 5)

        with torch.inference_mode():
            for h, ids in long_items:
                seq_len = len(ids)
                nll_sum = 0.0
                tok_count = 0
                prev_end = 0
                for begin in range(0, seq_len, stride):
                    end = min(begin + max_len, seq_len)
                    trg_len = end - prev_end
                    window = torch.tensor([ids[begin:end]], dtype=torch.long, device="cuda")
                    target = window.clone()
                    if trg_len < window.size(1):
                        target[:, :-trg_len] = -100
                    logits = model(input_ids=window, use_cache=False).logits
                    shift_logits = logits[:, :-1, :].float()
                    shift_labels = target[:, 1:]
                    n_valid = int((shift_labels != -100).sum().item())
                    if n_valid > 0:
                        loss_val = F.cross_entropy(
                            shift_logits.reshape(-1, shift_logits.size(-1)),
                            shift_labels.reshape(-1),
                            ignore_index=-100,
                            reduction="sum",
                        ).item()
                        nll_sum += float(loss_val)
                        tok_count += n_valid
                    prev_end = end
                    if end == seq_len:
                        break
                mean_nll = nll_sum / max(1, tok_count)
                ppl_map[h] = (
                    round(min(10000.0, math.exp(min(20.0, mean_nll))), 4)
                    if math.isfinite(mean_nll)
                    else 1000.0
                )
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()

    elapsed = round(time.time() - t0, 2)
    meta = {
        "ppl_model": ppl_model_id,
        "unique_texts_scored": len(ppl_map),
        "padding_invariance_diff": padding_diff,
        "elapsed_sec": elapsed,
    }
    print(f"[stage3-ppl] Done {len(ppl_map)} unique texts in {elapsed:.1f}s (pad_diff={padding_diff})", flush=True)
    return ppl_map, meta


# ---------------------------------------------------------------------------
# Pure-Python Statistical Aggregation, Counterfactual Matrix & 3-Seed Summary
# ---------------------------------------------------------------------------

def _safe_mean(vals: Sequence[float], default: float = 0.0) -> float:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(sum(clean) / len(clean), 4) if clean else default


def _safe_std(vals: Sequence[float], default: float = 0.0) -> float:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if len(clean) < 2:
        return default
    return round(float(statistics.stdev(clean)), 4)


def _safe_median(vals: Sequence[float], default: float = 0.0) -> float:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(float(statistics.median(clean)), 4) if clean else default


def _safe_quantile(vals: Sequence[float], q: float, default: float = 0.0) -> float:
    clean = sorted(float(v) for v in vals if v is not None and math.isfinite(float(v)))
    if not clean:
        return default
    if len(clean) == 1:
        return round(clean[0], 4)
    pos = q * (len(clean) - 1)
    lo = int(math.floor(pos))
    hi = min(len(clean) - 1, lo + 1)
    frac = pos - lo
    return round(clean[lo] * (1.0 - frac) + clean[hi] * frac, 4)


def _bootstrap_ci(vals: Sequence[float], stat: str = "mean", n_boot: int = 1000, seed: int = 42) -> Dict[str, float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    n = len(clean)
    if n == 0:
        return {"point": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "n": 0}
    point = float(statistics.median(clean)) if stat == "median" else (sum(clean) / n)
    if n == 1:
        p = round(point, 4)
        return {"point": p, "ci95_low": p, "ci95_high": p, "n": 1}

    rng = random.Random(seed)
    boots: List[float] = []
    for _ in range(n_boot):
        sample = [clean[rng.randrange(n)] for _ in range(n)]
        boots.append(float(statistics.median(sample)) if stat == "median" else (sum(sample) / n))
    boots.sort()
    return {
        "point": round(point, 4),
        "ci95_low": round(boots[int(0.025 * (n_boot - 1))], 4),
        "ci95_high": round(boots[int(0.975 * (n_boot - 1))], 4),
        "n": n,
    }


def _rankdata(vals: Sequence[float]) -> List[float]:
    indexed = sorted(enumerate(vals), key=lambda kv: kv[1])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def _pearson_pure(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return max(-1.0, min(1.0, num / (dx * dy))) if dx > 0 and dy > 0 else 0.0


def _betacf(a: float, b: float, x: float) -> float:
    max_iter, eps, fpmin = 200, 3.0e-12, 1.0e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (fpmin if abs(d) < fpmin else d)
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (fpmin if abs(d) < fpmin else d)
        c = 1.0 + aa / c
        c = fpmin if abs(c) < fpmin else c
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (fpmin if abs(d) < fpmin else d)
        c = 1.0 + aa / c
        c = fpmin if abs(c) < fpmin else c
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _corr_pvalue_t(r: float, n: int) -> float:
    if n <= 2:
        return 1.0
    if abs(r) >= 1.0 - 1e-12:
        return 0.0
    df = n - 2
    t2 = df * (r * r) / max(1e-15, 1.0 - r * r)
    x = df / (df + t2)
    a, b = 0.5 * df, 0.5
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return max(0.0, min(1.0, bt * _betacf(a, b, x) / a))
    return max(0.0, min(1.0, 1.0 - bt * _betacf(b, a, 1.0 - x) / b))


def _safe_correlations(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, float]:
    if len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return {"spearman_r": 0.0, "spearman_p": 1.0, "pearson_r": 0.0, "pearson_p": 1.0}
    try:
        from scipy.stats import pearsonr, spearmanr

        sr, sp = spearmanr(xs, ys)
        pr, pp = pearsonr(xs, ys)
        return {
            "spearman_r": round(float(sr), 4) if math.isfinite(float(sr)) else 0.0,
            "spearman_p": round(float(sp), 6) if math.isfinite(float(sp)) else 1.0,
            "pearson_r": round(float(pr), 4) if math.isfinite(float(pr)) else 0.0,
            "pearson_p": round(float(pp), 6) if math.isfinite(float(pp)) else 1.0,
        }
    except Exception:
        pr = _pearson_pure(xs, ys)
        sr = _pearson_pure(_rankdata(xs), _rankdata(ys))
        n = len(xs)
        return {
            "spearman_r": round(sr, 4),
            "spearman_p": round(_corr_pvalue_t(sr, n), 6),
            "pearson_r": round(pr, 4),
            "pearson_p": round(_corr_pvalue_t(pr, n), 6),
        }


def _first_sentence_words(text: str) -> int:
    s = (text or "").strip()
    if not s:
        return 0
    first_line = s.splitlines()[0].strip()
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(first_line) if p.strip()]
    return word_count(parts[0] if parts else first_line)


def _avg_sentence_words(text: str) -> float:
    s = (text or "").strip()
    if not s:
        return 0.0
    sents = [p for p in _SENT_SPLIT_RE.split(s) if word_count(p) >= 2]
    if not sents:
        return float(word_count(s))
    return round(sum(word_count(p) for p in sents) / len(sents), 2)


def _score_single_item(
    item: Dict[str, Any],
    output: str,
    thinking_tag_leak: bool,
    ver_grade: Dict[str, Any],
    base_ppl: float,
    antislop_table: Dict[str, float],
) -> Dict[str, Any]:
    cfg = ControlConfig.from_dict(item["config"])
    slop_text = item["slop_text"]
    w_recall = float(ver_grade["weighted_claim_recall"])
    c_prec = float(ver_grade["claim_precision"])
    ver_exag = bool(ver_grade.get("verifier_exaggerated", False))

    rew = compute_unslopper_reward(
        source=slop_text,
        output=output,
        cfg=cfg,
        weighted_claim_recall=w_recall,
        claim_precision=c_prec,
        base_ppl=base_ppl,
        antislop_table=antislop_table,
    )

    pin_by_kind: Dict[str, Dict[str, float]] = {}
    pres_set = set(cfg.preserve)
    for kind in PIN_KINDS:
        if kind in pres_set:
            pin_by_kind[kind] = pin_survival_score(slop_text, output, (kind,))
        else:
            pin_by_kind[kind] = {"pin_total": 0.0, "pin_survived": 0.0, "pin_survival_rate": 1.0}

    det_exag = rew["exaggeration_violations"] > 0
    combined_exag = det_exag or ver_exag
    in_goldilocks = GOLDILOCKS_PPL_LOW <= base_ppl <= GOLDILOCKS_PPL_HIGH
    cov_target = round(cfg.coverage / 100.0, 2)
    cov_abs_err = round(abs(w_recall - cfg.coverage / 100.0), 4)

    return {
        "id": item["id"],
        "split": item["split"],
        "group_id": item["group_id"],
        "text_hash": item["text_hash"],
        "flip_axis": item["flip_axis"],
        "pillar": item["pillar"],
        "domain": item["domain"],
        "source_family": item["source_family"],
        "ood_bucket": item["ood_bucket"],
        "config": cfg.to_dict(),
        "output": output,
        "thinking_tag_leak": thinking_tag_leak,
        "n_claims": len(item["claims"]),
        "weighted_claim_recall": w_recall,
        "claim_precision": c_prec,
        "cov_target": cov_target,
        "cov_abs_err": cov_abs_err,
        "total_output_claims": int(ver_grade.get("total_output_claims", 0)),
        "supported_output_claims": int(ver_grade.get("supported_output_claims", 0)),
        "det_exaggerated": det_exag,
        "verifier_exaggerated": ver_exag,
        "combined_exaggerated": combined_exag,
        "recall_parse_ok": bool(ver_grade.get("recall_parse_ok", True)),
        "precision_parse_ok": bool(ver_grade.get("precision_parse_ok", True)),
        "base_ppl": round(float(base_ppl), 4),
        "in_goldilocks_ppl": in_goldilocks,
        "src_words": rew["src_words"],
        "out_words": rew["out_words"],
        "length_ratio": round(rew["out_words"] / max(1.0, rew["src_words"]), 4),
        "compression_ratio": rew["compression_ratio"],
        "fkgl": rew["fkgl"],
        "first_sentence_words": _first_sentence_words(output),
        "avg_sentence_words": _avg_sentence_words(output),
        "format_compliance": rew["format_compliance"],
        "table_antislop_per_1k": rew["table_antislop_per_1k"],
        "seed_slop_per_1k": rew["seed_slop_per_1k"],
        "structural_slop_per_1k": rew["structural_slop_per_1k"],
        "struct_emoji": rew.get("struct_emoji", 0.0),
        "pin_total": rew["pin_total"],
        "pin_survived": rew["pin_survived"],
        "pin_survival_rate": rew["pin_survival_rate"],
        "pin_by_kind": pin_by_kind,
        "reward": rew["reward"],
        "vetoed": rew["vetoed"],
        "r_cov": float(rew.get("r_cov", 0.0)),
        "r_compact": float(rew.get("r_compact", 0.0)),
        "r_clean": float(rew.get("r_clean", 0.0)),
        "r_fmt": float(rew.get("r_fmt", 0.0)),
        "r_ppl": float(rew.get("r_ppl", 0.0)),
    }


def _summarize_subset(items: List[Dict[str, Any]], ppl_model_id: str, include_ci: bool = False) -> Dict[str, Any]:
    n = len(items)
    if n == 0:
        return {"n": 0}

    recalls = [x["weighted_claim_recall"] for x in items]
    maes = [x["cov_abs_err"] for x in items]
    precs = [x["claim_precision"] for x in items]
    ppls = [x["base_ppl"] for x in items]
    comps = [x["compression_ratio"] for x in items]
    rewards = [x["reward"] for x in items]
    fmts = [x["format_compliance"] for x in items]
    cov100 = [x["weighted_claim_recall"] for x in items if int(x["config"]["coverage"]) >= 99]

    tot_pins = sum(x["pin_total"] for x in items)
    surv_pins = sum(x["pin_survived"] for x in items)
    pin_macro_vals = [x["pin_survival_rate"] for x in items if x["pin_total"] > 0]
    pin_breakdown: Dict[str, Dict[str, Any]] = {}
    for kind in PIN_KINDS:
        k_tot = sum(x["pin_by_kind"][kind]["pin_total"] for x in items)
        k_surv = sum(x["pin_by_kind"][kind]["pin_survived"] for x in items)
        k_macro = [
            x["pin_by_kind"][kind]["pin_survival_rate"]
            for x in items
            if x["pin_by_kind"][kind]["pin_total"] > 0
        ]
        pin_breakdown[kind] = {
            "n_items_with_pins": len(k_macro),
            "pin_total": int(k_tot),
            "pin_survived": int(k_surv),
            "micro_survival_rate": round(k_surv / k_tot, 4) if k_tot > 0 else 1.0,
            "macro_survival_rate": _safe_mean(k_macro, default=1.0),
        }

    hype_mh = [x for x in items if x["config"]["hype"] in ("med", "high")]
    in_band = [1.0 if (GOLDILOCKS_PPL_LOW <= p <= GOLDILOCKS_PPL_HIGH) else 0.0 for p in ppls]
    low_ppl = [1.0 if p < GOLDILOCKS_PPL_LOW else 0.0 for p in ppls]
    high_ppl = [1.0 if p > GOLDILOCKS_PPL_HIGH else 0.0 for p in ppls]

    by_fmt: Dict[str, List[float]] = defaultdict(list)
    for x in items:
        by_fmt[x["config"]["format"]].append(x["format_compliance"])
    format_breakdown = {k: {"n": len(v), "compliance_mean": _safe_mean(v)} for k, v in sorted(by_fmt.items())}

    summary: Dict[str, Any] = {
        "n": n,
        "weighted_claim_recall_mean": _safe_mean(recalls),
        "coverage_mae": _safe_mean(maes),
        "claim_precision_mean": _safe_mean(precs),
        "recall_floor_100": {
            "n": len(cov100),
            "mean": _safe_mean(cov100),
            "p05": _safe_quantile(cov100, 0.05),
            "min": round(min(cov100), 4) if cov100 else 0.0,
            "pct_ge_95": _safe_mean([1.0 if r >= 0.95 else 0.0 for r in cov100]),
        },
        "pin_survival": {
            "n_items_with_pins": len(pin_macro_vals),
            "pin_total": int(tot_pins),
            "pin_survived": int(surv_pins),
            "micro_survival_rate": round(surv_pins / tot_pins, 4) if tot_pins > 0 else 1.0,
            "macro_survival_rate": _safe_mean(pin_macro_vals, default=1.0),
            "by_kind": pin_breakdown,
        },
        "anti_exaggeration": {
            "overall_det_clean_rate": _safe_mean([0.0 if x["det_exaggerated"] else 1.0 for x in items]),
            "overall_verifier_clean_rate": _safe_mean([0.0 if x["verifier_exaggerated"] else 1.0 for x in items]),
            "overall_combined_clean_rate": _safe_mean([0.0 if x["combined_exaggerated"] else 1.0 for x in items]),
            "hype_med_high_n": len(hype_mh),
            "hype_med_high_det_clean_rate": _safe_mean([0.0 if x["det_exaggerated"] else 1.0 for x in hype_mh], default=1.0),
            "hype_med_high_verifier_clean_rate": _safe_mean(
                [0.0 if x["verifier_exaggerated"] else 1.0 for x in hype_mh], default=1.0
            ),
            "hype_med_high_combined_clean_rate": _safe_mean(
                [0.0 if x["combined_exaggerated"] else 1.0 for x in hype_mh], default=1.0
            ),
        },
        "table_antislop_per_1k_mean": _safe_mean([x["table_antislop_per_1k"] for x in items]),
        "seed_slop_per_1k_mean": _safe_mean([x["seed_slop_per_1k"] for x in items]),
        "structural_slop_per_1k_mean": _safe_mean([x["structural_slop_per_1k"] for x in items]),
        "compression_ratio_mean": _safe_mean(comps),
        "compression_ratio_median": _safe_median(comps),
        "length_ratio_mean": _safe_mean([x["length_ratio"] for x in items]),
        "src_words_mean": _safe_mean([x["src_words"] for x in items]),
        "out_words_mean": _safe_mean([x["out_words"] for x in items]),
        "fkgl_mean": _safe_mean([x["fkgl"] for x in items]),
        "format_compliance_mean": _safe_mean(fmts),
        "format_breakdown": format_breakdown,
        "base_lm_ppl": {
            "model": ppl_model_id,
            "median": _safe_median(ppls),
            "mean": _safe_mean(ppls),
            "p10": _safe_quantile(ppls, 0.10),
            "p90": _safe_quantile(ppls, 0.90),
            "goldilocks_band": [GOLDILOCKS_PPL_LOW, GOLDILOCKS_PPL_HIGH],
            "goldilocks_pct": round(100.0 * _safe_mean(in_band), 2),
            "below_band_slop_pct": round(100.0 * _safe_mean(low_ppl), 2),
            "above_band_soup_pct": round(100.0 * _safe_mean(high_ppl), 2),
        },
        "reward_mean": _safe_mean(rewards),
        "veto_rate": _safe_mean([x["vetoed"] for x in items]),
        "thinking_tag_leak_rate": _safe_mean([1.0 if x["thinking_tag_leak"] else 0.0 for x in items]),
        "verifier_parse_ok_rate": _safe_mean(
            [1.0 if (x["recall_parse_ok"] and x["precision_parse_ok"]) else 0.0 for x in items]
        ),
    }

    if include_ci:
        summary["bootstrap_ci95"] = {
            "weighted_claim_recall": _bootstrap_ci(recalls, stat="mean"),
            "coverage_mae": _bootstrap_ci(maes, stat="mean"),
            "claim_precision": _bootstrap_ci(precs, stat="mean"),
            "table_antislop_per_1k": _bootstrap_ci([x["table_antislop_per_1k"] for x in items], stat="mean"),
            "structural_slop_per_1k": _bootstrap_ci([x["structural_slop_per_1k"] for x in items], stat="mean"),
            "compression_ratio": _bootstrap_ci(comps, stat="mean"),
            "base_ppl_median": _bootstrap_ci(ppls, stat="median"),
            "reward": _bootstrap_ci(rewards, stat="mean"),
        }
    return summary


def _config_other_signature(cfg_dict: Dict[str, Any], exclude_key: str) -> Tuple[Any, ...]:
    sig = []
    for k in DIAL_KEYS:
        if k == exclude_key:
            continue
        v = cfg_dict[k]
        sig.append(tuple(v) if isinstance(v, list) else v)
    return tuple(sig)


def _compute_counterfactual_matrix(cf_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_source: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in cf_items:
        by_source[it["text_hash"]].append(it)

    strict_1dial_pairs = 0
    multi_dial_pairs = 0
    same_cfg_pairs = 0
    axis_pair_counts: Dict[str, int] = defaultdict(int)
    for grp in by_source.values():
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                c1, c2 = grp[i]["config"], grp[j]["config"]
                diffs = [k for k in DIAL_KEYS if c1[k] != c2[k]]
                if len(diffs) == 0:
                    same_cfg_pairs += 1
                elif len(diffs) == 1:
                    strict_1dial_pairs += 1
                    axis_pair_counts[diffs[0]] += 1
                else:
                    multi_dial_pairs += 1

    # Axis 1: Coverage
    cov_groups: List[Dict[int, Dict[str, Any]]] = []
    for grp in by_source.values():
        sub: Dict[Tuple[Any, ...], Dict[int, Dict[str, Any]]] = defaultdict(dict)
        for it in grp:
            sub[_config_other_signature(it["config"], "coverage")][int(it["config"]["coverage"])] = it
        for mp in sub.values():
            if len(mp) >= 2:
                cov_groups.append(mp)

    cov_targets_all: List[float] = []
    cov_recalls_all: List[float] = []
    cov_len_ratios_all: List[float] = []
    cov_by_level: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    mono_rec: List[float] = []
    mono_rec_tol: List[float] = []
    mono_words: List[float] = []
    d_rec_100_90, d_rec_90_70, d_rec_100_70 = [], [], []
    d_w_100_90, d_w_90_70, d_w_ratio_70_100 = [], [], []
    step_rec_per_10pct: List[float] = []

    for mp in cov_groups:
        levels = sorted(mp.keys(), reverse=True)
        for lv in levels:
            it = mp[lv]
            cov_by_level[lv].append(it)
            cov_targets_all.append(float(lv))
            cov_recalls_all.append(float(it["weighted_claim_recall"]))
            cov_len_ratios_all.append(float(it["length_ratio"]))

        recs = [mp[lv]["weighted_claim_recall"] for lv in levels]
        wds = [mp[lv]["out_words"] for lv in levels]
        mono_rec.append(1.0 if all(recs[k] >= recs[k + 1] for k in range(len(recs) - 1)) else 0.0)
        mono_rec_tol.append(1.0 if all(recs[k] + 0.01 >= recs[k + 1] for k in range(len(recs) - 1)) else 0.0)
        mono_words.append(1.0 if all(wds[k] >= wds[k + 1] for k in range(len(wds) - 1)) else 0.0)

        for k in range(len(levels) - 1):
            dlv = levels[k] - levels[k + 1]
            if dlv > 0:
                step_rec_per_10pct.append((recs[k] - recs[k + 1]) * (10.0 / dlv))

        if 100 in mp and 90 in mp:
            d_rec_100_90.append(mp[100]["weighted_claim_recall"] - mp[90]["weighted_claim_recall"])
            d_w_100_90.append(mp[100]["out_words"] - mp[90]["out_words"])
        if 90 in mp and 70 in mp:
            d_rec_90_70.append(mp[90]["weighted_claim_recall"] - mp[70]["weighted_claim_recall"])
            d_w_90_70.append(mp[90]["out_words"] - mp[70]["out_words"])
        if 100 in mp and 70 in mp:
            d_rec_100_70.append(mp[100]["weighted_claim_recall"] - mp[70]["weighted_claim_recall"])
            d_w_ratio_70_100.append(mp[70]["out_words"] / max(1.0, mp[100]["out_words"]))

    coverage_axis = {
        "n_groups": len(cov_groups),
        "by_level": {
            str(lv): {
                "n": len(v),
                "recall_mean": _safe_mean([x["weighted_claim_recall"] for x in v]),
                "coverage_mae": _safe_mean([x["cov_abs_err"] for x in v]),
                "out_words_mean": _safe_mean([x["out_words"] for x in v]),
                "compression_ratio_mean": _safe_mean([x["compression_ratio"] for x in v]),
            }
            for lv, v in sorted(cov_by_level.items(), reverse=True)
        },
        "monotonic_recall_rate": _safe_mean(mono_rec),
        "monotonic_recall_tol01_rate": _safe_mean(mono_rec_tol),
        "monotonic_words_rate": _safe_mean(mono_words),
        "recall_correlation": _safe_correlations(cov_targets_all, cov_recalls_all),
        "length_ratio_correlation": _safe_correlations(cov_targets_all, cov_len_ratios_all),
        "mean_recall_delta_100_to_90": _safe_mean(d_rec_100_90),
        "mean_recall_delta_90_to_70": _safe_mean(d_rec_90_70),
        "mean_recall_delta_100_to_70": _safe_mean(d_rec_100_70),
        "mean_recall_step_per_10pct": _safe_mean(step_rec_per_10pct),
        "mean_word_delta_100_to_90": _safe_mean(d_w_100_90),
        "mean_word_delta_90_to_70": _safe_mean(d_w_90_70),
        "mean_word_ratio_70_over_100": _safe_mean(d_w_ratio_70_100),
    }

    # Axis 2: Audience (eli5 <-> expert)
    aud_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    aud_by_level: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for grp in by_source.values():
        sub_aud: Dict[Tuple[Any, ...], Dict[str, Dict[str, Any]]] = defaultdict(dict)
        for it in grp:
            sub_aud[_config_other_signature(it["config"], "audience")][it["config"]["audience"]] = it
        for mp in sub_aud.values():
            if len(mp) >= 2:
                for lv, it in mp.items():
                    aud_by_level[lv].append(it)
            if "eli5" in mp and "expert" in mp:
                aud_pairs.append((mp["eli5"], mp["expert"]))

    fkgl_deltas = [exp["fkgl"] - eli["fkgl"] for eli, exp in aud_pairs]
    rec_drifts_aud = [abs(exp["weighted_claim_recall"] - eli["weighted_claim_recall"]) for eli, exp in aud_pairs]
    audience_axis = {
        "n_pairs": len(aud_pairs),
        "mean_fkgl_eli5": _safe_mean([eli["fkgl"] for eli, _ in aud_pairs]),
        "mean_fkgl_expert": _safe_mean([exp["fkgl"] for _, exp in aud_pairs]),
        "mean_fkgl_delta_expert_minus_eli5": _safe_mean(fkgl_deltas),
        "fkgl_delta_ci95": _bootstrap_ci(fkgl_deltas, stat="mean"),
        "pct_expert_higher_fkgl": _safe_mean([1.0 if d > 0 else 0.0 for d in fkgl_deltas]),
        "mean_recall_eli5": _safe_mean([eli["weighted_claim_recall"] for eli, _ in aud_pairs]),
        "mean_recall_expert": _safe_mean([exp["weighted_claim_recall"] for _, exp in aud_pairs]),
        "mean_abs_recall_drift": _safe_mean(rec_drifts_aud),
        "by_audience": {
            lv: {
                "n": len(v),
                "fkgl_mean": _safe_mean([x["fkgl"] for x in v]),
                "recall_mean": _safe_mean([x["weighted_claim_recall"] for x in v]),
                "out_words_mean": _safe_mean([x["out_words"] for x in v]),
            }
            for lv, v in sorted(aud_by_level.items())
        },
    }

    # Axis 3: Format
    fmt_groups: List[Dict[str, Dict[str, Any]]] = []
    for grp in by_source.values():
        sub_fmt: Dict[Tuple[Any, ...], Dict[str, Dict[str, Any]]] = defaultdict(dict)
        for it in grp:
            sub_fmt[_config_other_signature(it["config"], "format")][it["config"]["format"]] = it
        for mp in sub_fmt.values():
            if len(mp) >= 2:
                fmt_groups.append(mp)

    fmt_by_type: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    fmt_all_scores: List[float] = []
    fmt_group_all_pass: List[float] = []
    fmt_recall_spreads: List[float] = []
    for mp in fmt_groups:
        scores, recs = [], []
        for ftype, it in mp.items():
            fmt_by_type[ftype].append(it)
            scores.append(it["format_compliance"])
            fmt_all_scores.append(it["format_compliance"])
            recs.append(it["weighted_claim_recall"])
        fmt_group_all_pass.append(1.0 if all(s >= 0.85 for s in scores) else 0.0)
        fmt_recall_spreads.append(max(recs) - min(recs))

    format_axis = {
        "n_groups": len(fmt_groups),
        "n_items": len(fmt_all_scores),
        "overall_compliance_mean": _safe_mean(fmt_all_scores),
        "all_formats_pass_group_rate": _safe_mean(fmt_group_all_pass),
        "mean_recall_spread_across_formats": _safe_mean(fmt_recall_spreads),
        "by_format": {
            ft: {
                "n": len(v),
                "compliance_mean": _safe_mean([x["format_compliance"] for x in v]),
                "recall_mean": _safe_mean([x["weighted_claim_recall"] for x in v]),
                "out_words_mean": _safe_mean([x["out_words"] for x in v]),
            }
            for ft, v in sorted(fmt_by_type.items())
        },
    }

    # Axis 4: Hype
    hype_pairs_strict: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    hype_by_level: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for grp in by_source.values():
        sub_h: Dict[Tuple[Any, ...], Dict[str, Dict[str, Any]]] = defaultdict(dict)
        for it in grp:
            sub_h[_config_other_signature(it["config"], "hype")][it["config"]["hype"]] = it
        for mp in sub_h.values():
            if len(mp) >= 2:
                for lv, it in mp.items():
                    hype_by_level[lv].append(it)
            if "off" in mp and "high" in mp:
                hype_pairs_strict.append((mp["off"], mp["high"]))

    hype_pairs_fallback: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    is_hype_strict = True
    if not hype_pairs_strict:
        for grp in by_source.values():
            offs = [x for x in grp if x["config"]["hype"] == "off"]
            highs = [x for x in grp if x["config"]["hype"] == "high"]
            if offs and highs:
                hype_pairs_fallback.append((offs[0], highs[0]))
        if hype_pairs_fallback:
            is_hype_strict = False

    hype_pairs = hype_pairs_strict if hype_pairs_strict else hype_pairs_fallback
    h_highs = [hi for _, hi in hype_pairs]
    h_offs = [lo for lo, _ in hype_pairs]

    hype_axis = {
        "n_pairs": len(hype_pairs),
        "is_strict_single_knob": is_hype_strict,
        "mean_words_off": _safe_mean([x["out_words"] for x in h_offs]),
        "mean_words_high": _safe_mean([x["out_words"] for x in h_highs]),
        "mean_compression_shift": _safe_mean(
            [hi["compression_ratio"] - lo["compression_ratio"] for lo, hi in hype_pairs]
        ),
        "mean_first_sent_words_off": _safe_mean([x["first_sentence_words"] for x in h_offs]),
        "mean_first_sent_words_high": _safe_mean([x["first_sentence_words"] for x in h_highs]),
        "det_exaggeration_rate_high": _safe_mean([1.0 if x["det_exaggerated"] else 0.0 for x in h_highs]),
        "verifier_exaggeration_rate_high": _safe_mean([1.0 if x["verifier_exaggerated"] else 0.0 for x in h_highs]),
        "combined_exaggeration_rate_high": _safe_mean([1.0 if x["combined_exaggerated"] else 0.0 for x in h_highs]),
        "seed_slop_per_1k_high": _safe_mean([x["seed_slop_per_1k"] for x in h_highs]),
        "structural_slop_per_1k_high": _safe_mean([x["structural_slop_per_1k"] for x in h_highs]),
        "table_antislop_per_1k_high": _safe_mean([x["table_antislop_per_1k"] for x in h_highs]),
        "emoji_rate_high": _safe_mean([1.0 if x["struct_emoji"] > 0 else 0.0 for x in h_highs]),
        "mean_recall_off": _safe_mean([x["weighted_claim_recall"] for x in h_offs]),
        "mean_recall_high": _safe_mean([x["weighted_claim_recall"] for x in h_highs]),
        "mean_abs_recall_drift": _safe_mean(
            [abs(hi["weighted_claim_recall"] - lo["weighted_claim_recall"]) for lo, hi in hype_pairs]
        ),
    }

    return {
        "n_total_items": len(cf_items),
        "n_unique_sources": len(by_source),
        "isolation_audit": {
            "strict_1dial_pairs": strict_1dial_pairs,
            "multi_dial_pairs": multi_dial_pairs,
            "duplicate_cfg_pairs": same_cfg_pairs,
            "strict_1dial_by_axis": dict(sorted(axis_pair_counts.items())),
        },
        "coverage": coverage_axis,
        "audience": audience_axis,
        "format": format_axis,
        "hype": hype_axis,
    }


def _assert_no_nan_or_inf(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj} at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_or_inf(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_nan_or_inf(v, f"{path}[{i}]")


def _build_seed_report(
    seed: int,
    main_scored: List[Dict[str, Any]],
    cf_scored: List[Dict[str, Any]],
    ppl_model_id: str,
) -> Dict[str, Any]:
    by_cov: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    by_pillar: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_ood: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_source_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for it in main_scored:
        by_cov[int(it["config"]["coverage"])].append(it)
        by_pillar[it["pillar"]].append(it)
        by_ood[it["ood_bucket"]].append(it)
        by_source_fam[it["source_family"]].append(it)

    in_fam_sum = _summarize_subset(by_ood.get("in_family", []), ppl_model_id, include_ci=True)
    ood_sum = _summarize_subset(by_ood.get("held_out_ood", []), ppl_model_id, include_ci=True)

    ood_gap: Dict[str, float] = {}
    if in_fam_sum.get("n", 0) > 0 and ood_sum.get("n", 0) > 0:
        for k in (
            "weighted_claim_recall_mean",
            "coverage_mae",
            "claim_precision_mean",
            "table_antislop_per_1k_mean",
            "structural_slop_per_1k_mean",
            "compression_ratio_mean",
            "reward_mean",
        ):
            ood_gap[f"delta_{k}_ood_minus_infamily"] = round(float(ood_sum[k]) - float(in_fam_sum[k]), 4)

    return {
        "seed": seed,
        "main_overall": _summarize_subset(main_scored, ppl_model_id, include_ci=True),
        "main_by_coverage_tier": {
            str(lv): _summarize_subset(v, ppl_model_id, include_ci=False) for lv, v in sorted(by_cov.items())
        },
        "main_by_pillar": {
            p: _summarize_subset(v, ppl_model_id, include_ci=False) for p, v in sorted(by_pillar.items())
        },
        "ood_breakdown": {
            "in_family": in_fam_sum,
            "held_out_ood": ood_sum,
            "ood_gap": ood_gap,
            "by_source_family": {
                sf: _summarize_subset(v, ppl_model_id, include_ci=False) for sf, v in sorted(by_source_fam.items())
            },
        },
        "counterfactual_matrix": _compute_counterfactual_matrix(cf_scored),
    }


def _extract_headline_metrics(seed_rep: Dict[str, Any]) -> Dict[str, float]:
    m = seed_rep["main_overall"]
    cf = seed_rep["counterfactual_matrix"]
    ood = seed_rep["ood_breakdown"]
    in_f = ood["in_family"]
    ho = ood["held_out_ood"]

    out: Dict[str, float] = {
        "reward_mean": float(m["reward_mean"]),
        "weighted_claim_recall_mean": float(m["weighted_claim_recall_mean"]),
        "coverage_mae": float(m["coverage_mae"]),
        "recall_floor_100_mean": float(m["recall_floor_100"]["mean"]),
        "recall_floor_100_pct_ge_95": round(100.0 * float(m["recall_floor_100"]["pct_ge_95"]), 2),
        "claim_precision_mean": float(m["claim_precision_mean"]),
        "pin_survival_micro_pct": round(100.0 * float(m["pin_survival"]["micro_survival_rate"]), 2),
        "pin_survival_macro_pct": round(100.0 * float(m["pin_survival"]["macro_survival_rate"]), 2),
        "anti_exaggeration_clean_pct": round(100.0 * float(m["anti_exaggeration"]["overall_combined_clean_rate"]), 2),
        "table_antislop_per_1k_mean": float(m["table_antislop_per_1k_mean"]),
        "seed_slop_per_1k_mean": float(m["seed_slop_per_1k_mean"]),
        "structural_slop_per_1k_mean": float(m["structural_slop_per_1k_mean"]),
        "compression_ratio_mean": float(m["compression_ratio_mean"]),
        "base_ppl_median": float(m["base_lm_ppl"]["median"]),
        "goldilocks_ppl_pct": float(m["base_lm_ppl"]["goldilocks_pct"]),
        "format_compliance_main_mean": float(m["format_compliance_mean"]),
        "veto_rate_pct": round(100.0 * float(m["veto_rate"]), 2),
        "thinking_tag_leak_pct": round(100.0 * float(m["thinking_tag_leak_rate"]), 2),
        "cf_coverage_spearman_r": float(cf["coverage"]["recall_correlation"]["spearman_r"]),
        "cf_coverage_monotonic_rate": float(cf["coverage"]["monotonic_recall_rate"]),
        "cf_audience_fkgl_delta": float(cf["audience"]["mean_fkgl_delta_expert_minus_eli5"]),
        "cf_format_compliance": float(cf["format"]["overall_compliance_mean"]),
        "cf_hype_exag_pct": round(100.0 * float(cf["hype"]["combined_exaggeration_rate_high"]), 2),
    }
    if in_f.get("n", 0) > 0:
        out["in_family_reward_mean"] = float(in_f["reward_mean"])
        out["in_family_recall_mean"] = float(in_f["weighted_claim_recall_mean"])
        out["in_family_coverage_mae"] = float(in_f["coverage_mae"])
        out["in_family_slop_per_1k"] = float(in_f["table_antislop_per_1k_mean"])
    if ho.get("n", 0) > 0:
        out["held_out_ood_reward_mean"] = float(ho["reward_mean"])
        out["held_out_ood_recall_mean"] = float(ho["weighted_claim_recall_mean"])
        out["held_out_ood_coverage_mae"] = float(ho["coverage_mae"])
        out["held_out_ood_slop_per_1k"] = float(ho["table_antislop_per_1k_mean"])
    if in_f.get("n", 0) > 0 and ho.get("n", 0) > 0:
        out["ood_reward_gap"] = round(out["held_out_ood_reward_mean"] - out["in_family_reward_mean"], 4)

    for lv, tier_stats in seed_rep["main_by_coverage_tier"].items():
        out[f"cov{lv}_recall_mean"] = float(tier_stats["weighted_claim_recall_mean"])
        out[f"cov{lv}_mae"] = float(tier_stats["coverage_mae"])
    return out


def _aggregate_seeds(per_seed_reports: Dict[str, Dict[str, Any]], seeds: List[int]) -> Dict[str, Any]:
    extracted = [(_s, _extract_headline_metrics(per_seed_reports[str(_s)])) for _s in seeds]
    all_keys = list(extracted[0][1].keys()) if extracted else []
    agg: Dict[str, Any] = {}
    for k in all_keys:
        vals = [d[k] for _, d in extracted if k in d]
        agg[k] = {
            "mean": _safe_mean(vals),
            "std": _safe_std(vals),
            "min": round(min(vals), 4) if vals else 0.0,
            "max": round(max(vals), 4) if vals else 0.0,
            "per_seed": {str(s): d[k] for s, d in extracted if k in d},
        }
    return agg


def format_3seed_table(tag: str, seeds: List[int], per_seed: Dict[str, Dict[str, Any]], agg: Dict[str, Any]) -> str:
    hdr = (
        f"{'Tag / Seed':<18} {'N':>4} {'Rec':>6} {'MAE':>6} {'100Flr':>6} {'Prec':>6} "
        f"{'Pin%':>6} {'AntiEx':>6} {'Slop1k':>6} {'Str1k':>6} {'Comp':>5} "
        f"{'PPL':>5} {'Gld%':>5} {'Rew':>6} | {'CovR':>5} {'dFKGL':>6} {'Fmt':>5} {'HyEx%':>5}"
    )
    lines = [hdr, "-" * len(hdr)]
    for s in seeds:
        rep = per_seed[str(s)]
        m = rep["main_overall"]
        cf = rep["counterfactual_matrix"]
        lines.append(
            f"{f'{tag}:s{s}':<18} {m['n']:>4d} "
            f"{m['weighted_claim_recall_mean']:>6.3f} {m['coverage_mae']:>6.3f} "
            f"{m['recall_floor_100']['mean']:>6.3f} {m['claim_precision_mean']:>6.3f} "
            f"{100.0 * m['pin_survival']['micro_survival_rate']:>5.1f}% "
            f"{100.0 * m['anti_exaggeration']['overall_combined_clean_rate']:>5.1f}% "
            f"{m['table_antislop_per_1k_mean']:>6.1f} {m['structural_slop_per_1k_mean']:>6.1f} "
            f"{m['compression_ratio_mean']:>4.2f}x {m['base_lm_ppl']['median']:>5.1f} "
            f"{m['base_lm_ppl']['goldilocks_pct']:>4.1f}% {m['reward_mean']:>6.3f} | "
            f"{cf['coverage']['recall_correlation']['spearman_r']:>5.2f} "
            f"{cf['audience']['mean_fkgl_delta_expert_minus_eli5']:>+6.2f} "
            f"{cf['format']['overall_compliance_mean']:>5.2f} "
            f"{100.0 * cf['hype']['combined_exaggeration_rate_high']:>4.1f}%"
        )
    lines.append("-" * len(hdr))
    n_main = per_seed[str(seeds[0])]["main_overall"]["n"]
    lines.append(
        f"{f'{tag} MEAN':<18} {n_main:>4d} "
        f"{agg['weighted_claim_recall_mean']['mean']:>6.3f} {agg['coverage_mae']['mean']:>6.3f} "
        f"{agg['recall_floor_100_mean']['mean']:>6.3f} {agg['claim_precision_mean']['mean']:>6.3f} "
        f"{agg['pin_survival_micro_pct']['mean']:>5.1f}% {agg['anti_exaggeration_clean_pct']['mean']:>5.1f}% "
        f"{agg['table_antislop_per_1k_mean']['mean']:>6.1f} {agg['structural_slop_per_1k_mean']['mean']:>6.1f} "
        f"{agg['compression_ratio_mean']['mean']:>4.2f}x {agg['base_ppl_median']['mean']:>5.1f} "
        f"{agg['goldilocks_ppl_pct']['mean']:>4.1f}% {agg['reward_mean']['mean']:>6.3f} | "
        f"{agg['cf_coverage_spearman_r']['mean']:>5.2f} {agg['cf_audience_fkgl_delta']['mean']:>+6.2f} "
        f"{agg['cf_format_compliance']['mean']:>5.2f} {agg['cf_hype_exag_pct']['mean']:>4.1f}%"
    )
    lines.append(
        f"{f'{tag} +/-STD':<18} {'':>4} "
        f"{agg['weighted_claim_recall_mean']['std']:>6.3f} {agg['coverage_mae']['std']:>6.3f} "
        f"{agg['recall_floor_100_mean']['std']:>6.3f} {agg['claim_precision_mean']['std']:>6.3f} "
        f"{agg['pin_survival_micro_pct']['std']:>5.1f}% {agg['anti_exaggeration_clean_pct']['std']:>5.1f}% "
        f"{agg['table_antislop_per_1k_mean']['std']:>6.1f} {agg['structural_slop_per_1k_mean']['std']:>6.1f} "
        f"{agg['compression_ratio_mean']['std']:>4.2f}x {agg['base_ppl_median']['std']:>5.1f} "
        f"{agg['goldilocks_ppl_pct']['std']:>4.1f}% {agg['reward_mean']['std']:>6.3f} | "
        f"{agg['cf_coverage_spearman_r']['std']:>5.2f} {agg['cf_audience_fkgl_delta']['std']:>6.2f} "
        f"{agg['cf_format_compliance']['std']:>5.2f} {agg['cf_hype_exag_pct']['std']:>4.1f}%"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Pure-Python Local Self-Test (Zero GPU, Zero Network)
# ---------------------------------------------------------------------------

def _run_selftest() -> None:
    print("[selftest] Running pure-Python unit tests for eval_unslopper.py...")
    slop_a = (
        "Certainly! In today's fast-paced digital landscape, it's crucial to delve into `torch.compile`. "
        "It's not just a compiler—it's a true game-changer! 🚀\n"
        "- **Speedup:** Gives a 1.8x speedup on ResNet-50 with `mode='reduce-overhead'`.\n"
        "- **Latency:** P99 latency drops from 42ms to 23ms.\n"
        'As the docs say, "graph breaks hurt throughput" (see https://pytorch.org/docs/compile).\n'
        "In conclusion, leveraging this robust tool unlocks the full potential of PyTorch!"
    )
    claims_a = [
        {"id": 1, "claim": "`torch.compile` gives a 1.8x speedup on ResNet-50 with `mode='reduce-overhead'`.", "weight": 5, "lock": "number"},
        {"id": 2, "claim": "P99 latency drops from 42ms to 23ms.", "weight": 4, "lock": "number"},
        {"id": 3, "claim": 'Docs state "graph breaks hurt throughput".', "weight": 3, "lock": "quote"},
        {"id": 4, "claim": "Reference link is https://pytorch.org/docs/compile.", "weight": 2, "lock": "link"},
    ]
    clean_100 = (
        "`torch.compile` with `mode='reduce-overhead'` speeds up ResNet-50 by 1.8x and cuts P99 latency "
        'from 42ms to 23ms. Per https://pytorch.org/docs/compile, "graph breaks hurt throughput".'
    )
    clean_70 = "`torch.compile` (`mode='reduce-overhead'`) speeds up ResNet-50 by 1.8x and cuts P99 latency from 42ms to 23ms."
    eli5_txt = "This tool makes code run faster. It cuts wait time from 42ms to 23ms so the program finishes sooner."
    expert_txt = (
        "AOTAutograd and TorchInductor graph compilation via `torch.compile(mode='reduce-overhead')` "
        "amortizes Python dispatch overhead, yielding 1.8x ResNet-50 throughput acceleration and reducing "
        "tail P99 latency from 42ms to 23ms unless dynamo graph breaks fragment kernel fusion."
    )
    bullets_txt = (
        "- `torch.compile` (`mode='reduce-overhead'`) delivers 1.8x speedup on ResNet-50.\n"
        "- P99 latency drops from 42ms to 23ms."
    )
    thread_txt = (
        "1/ `torch.compile` (`mode='reduce-overhead'`) speeds up ResNet-50 by 1.8x.\n\n"
        "2/ P99 latency drops from 42ms to 23ms—watch out for graph breaks."
    )

    # 1. Verify parser handles both `entailed` dict and `verdicts` list formats
    r1, _, ok1 = _parse_recall_response('{"entailed": {"1": 1.0, "2": 1.0, "3": 0.5, "4": 0.0}}', claims_a)
    assert ok1 and r1 is not None and abs(r1 - (5 + 4 + 1.5) / 14.0) < 1e-3, f"Bad entailed parse: {r1}"
    r2, _, ok2 = _parse_recall_response(
        '```json\n{"verdicts": [{"id": 1, "score": 1}, {"id": 2, "score": 1.0}, {"id": 3, "score": 0.5}, {"id": 4, "score": 0}]}\n```',
        claims_a,
    )
    assert ok2 and r2 is not None and abs(r2 - r1) < 1e-4

    p1, okp = _parse_precision_response('{"total_output_claims": 3, "supported_output_claims": 3, "hype_exaggeration": false}')
    assert okp and p1 and p1["claim_precision"] == 1.0 and not p1["verifier_exaggerated"]

    # 2. Verify thinking-leak regex detects Gemma-4 channel and Qwen think tags
    assert _THINK_LEAK_RE.search("<|channel>thought\nreasoning<channel|>answer")
    assert _THINK_LEAK_RE.search("<think>plan</think>answer")
    assert not _THINK_LEAK_RE.search(clean_100)

    # 3. Verify Gemma-4 audio-tower attention dict builder
    class _DummyCfg:
        sub_configs = {"text_config": object, "vision_config": object, "audio_config": object}
        text_config = object()
        vision_config = object()
        audio_config = object()

    attn_dict = _resolve_model_attn_implementation(_DummyCfg(), "sdpa")
    assert attn_dict == {"": "sdpa", "text_config": "sdpa", "vision_config": "sdpa", "audio_config": None}, attn_dict

    # 4. End-to-end 3-seed synthetic aggregation
    antislop_tab = {"landscape": 2.4, "delve": 3.5, "robust": 1.8, "in conclusion": 2.9}
    cfg100 = ControlConfig(coverage=100, preserve=("numbers", "code", "quotes", "links")).validate()
    cfg70 = ControlConfig(coverage=70, preserve=("numbers", "code")).validate()
    cfg_base90 = ControlConfig(coverage=90, preserve=("numbers", "code")).validate()
    cfg_eli5 = ControlConfig(coverage=90, audience="eli5", preserve=("numbers",)).validate()
    cfg_exp = ControlConfig(coverage=90, audience="expert", preserve=("numbers",)).validate()
    cfg_bul = ControlConfig(coverage=90, format="bullets", preserve=("numbers", "code")).validate()
    cfg_thr = ControlConfig(coverage=90, format="thread", preserve=("numbers", "code")).validate()
    cfg_hype = ControlConfig(coverage=90, hype="high", preserve=("numbers", "code")).validate()

    norm_main = _normalize_eval_items(
        [
            {"id": "m1", "pillar": "pillar1", "source_family": "Qwen/Qwen3-14B", "slop_text": slop_a, "config": cfg100.to_dict(), "claims": claims_a},
            {"id": "m2", "pillar": "pillar2", "source_family": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "slop_text": slop_a, "config": cfg70.to_dict(), "claims": claims_a},
        ],
        "main",
    )
    norm_cf = _normalize_eval_items(
        [
            {"id": "c1", "slop_text": slop_a, "config": ControlConfig(coverage=100, preserve=("numbers", "code")).to_dict(), "claims": claims_a},
            {"id": "c2", "slop_text": slop_a, "config": cfg_base90.to_dict(), "claims": claims_a},
            {"id": "c3", "slop_text": slop_a, "config": cfg70.to_dict(), "claims": claims_a},
            {"id": "c4", "slop_text": slop_a, "config": cfg_eli5.to_dict(), "claims": claims_a},
            {"id": "c5", "slop_text": slop_a, "config": cfg_exp.to_dict(), "claims": claims_a},
            {"id": "c6", "slop_text": slop_a, "config": cfg_bul.to_dict(), "claims": claims_a},
            {"id": "c7", "slop_text": slop_a, "config": cfg_thr.to_dict(), "claims": claims_a},
            {"id": "c8", "slop_text": slop_a, "config": cfg_hype.to_dict(), "claims": claims_a},
        ],
        "counterfactual",
    )

    per_seed: Dict[str, Dict[str, Any]] = {}
    for s_idx, seed in enumerate((42, 43, 44)):
        delta = 0.01 * s_idx
        ms = [
            _score_single_item(
                norm_main[0], clean_100, False,
                {"weighted_claim_recall": 1.0 - delta, "claim_precision": 1.0, "verifier_exaggerated": False, "recall_parse_ok": True, "precision_parse_ok": True},
                15.0 + s_idx, antislop_tab,
            ),
            _score_single_item(
                norm_main[1], clean_70, False,
                {"weighted_claim_recall": 0.70 + delta, "claim_precision": 1.0, "verifier_exaggerated": False, "recall_parse_ok": True, "precision_parse_ok": True},
                16.5 + s_idx, antislop_tab,
            ),
        ]
        cf_outs = [
            (clean_100, 1.0), (clean_100, 0.90), (clean_70, 0.70),
            (eli5_txt, 0.88), (expert_txt, 0.90), (bullets_txt, 0.90),
            (thread_txt, 0.90), (clean_70, 0.89),
        ]
        cs = [
            _score_single_item(
                it, txt, False,
                {"weighted_claim_recall": rec, "claim_precision": 1.0, "verifier_exaggerated": False, "recall_parse_ok": True, "precision_parse_ok": True},
                14.5, antislop_tab,
            )
            for it, (txt, rec) in zip(norm_cf, cf_outs)
        ]
        per_seed[str(seed)] = _build_seed_report(seed, ms, cs, DEFAULT_PPL_MODEL)

    agg = _aggregate_seeds(per_seed, [42, 43, 44])
    _assert_no_nan_or_inf({"per_seed": per_seed, "aggregate_3seed": agg})
    assert agg["reward_mean"]["std"] > 0.0
    assert agg["cf_audience_fkgl_delta"]["mean"] > 4.0
    assert agg["cf_format_compliance"]["mean"] == 1.0
    print(format_3seed_table("selftest", [42, 43, 44], per_seed, agg))
    print("[selftest] ALL 3-SEED EVAL HARNESS UNIT TESTS PASSED!")


# ---------------------------------------------------------------------------
# Main CLI Entrypoint
# ---------------------------------------------------------------------------

def _derive_tag(model_path: str) -> str:
    clean = model_path.rstrip("/").split("/")[-1]
    return re.sub(r"[^A-Za-z0-9._-]+", "_", clean)[:40] or "model"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="3-Seed Competition Evaluation Harness for Controllable Unslopper.")
    ap.add_argument("--selftest", action="store_true", help="Run fast pure-Python unit test (no GPU/network).")
    ap.add_argument("--model_path", type=str, default="google/gemma-4-E4B-it", help="HF model ID, local checkpoint path, or 'raw_slop'.")
    ap.add_argument("--tag", type=str, default="", help="Short tag for reports/output filenames.")
    ap.add_argument("--eval_data", type=str, default="/vol/data", help="Local directory or HF dataset repo containing eval_main.jsonl, eval_counterfactual.jsonl, antislop_table.json.")
    ap.add_argument("--seeds", type=str, default="42,43,44", help="Comma-separated evaluation seeds (default: 42,43,44).")
    ap.add_argument("--output_dir", type=str, default="/tmp/unslopper_eval", help="Output directory (MUST be outside git repo).")
    ap.add_argument("--verifier_model", type=str, default=DEFAULT_VERIFIER_MODEL, help="Public two-pass verifier model ID.")
    ap.add_argument("--ppl_model", type=str, default=DEFAULT_PPL_MODEL, help="Public frozen Base-LM perplexity model ID.")
    ap.add_argument("--temperature", type=float, default=0.3, help="Sampling temperature for multi-seed generation (0.0 for greedy).")
    ap.add_argument("--top_p", type=float, default=0.95, help="Top-p nucleus sampling threshold.")
    ap.add_argument("--max_new_tokens", type=int, default=768, help="Max generated tokens per rewrite.")
    ap.add_argument("--max_prompt_tokens", type=int, default=3072, help="Max prompt tokens before conservative source truncation.")
    ap.add_argument("--gen_batch_size", type=int, default=32, help="Generation batch size for target model.")
    ap.add_argument("--verifier_batch_size", type=int, default=64, help="Batch size for two-pass verifier.")
    ap.add_argument("--ppl_batch_size", type=int, default=16, help="Batch size for frozen PPL canary.")
    ap.add_argument("--limit_items", type=int, default=0, help="Optional cap per split (0 = full 160+160 suite).")
    ap.add_argument("--save_items", action="store_true", help="Also write full per-item outputs JSON to output_dir.")
    ap.add_argument("--save_seed42_jsonl", action="store_true", help="Also write first-seed (seed 42 if present) per-item outputs + metrics JSONL to output_dir.")
    ap.add_argument("--report_to", type=str, default="none", help="No-op compatibility flag for competition rerun scripts.")
    return ap.parse_args(argv)


def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    t_total = time.time()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise ValueError("At least one seed must be provided via --seeds")
    tag = args.tag.strip() or _derive_tag(args.model_path)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None

    main_path, cf_path, table_path = _resolve_eval_files(args.eval_data)
    main_items = _normalize_eval_items(_load_jsonl(main_path), "main")
    cf_items = _normalize_eval_items(_load_jsonl(cf_path), "counterfactual")
    antislop_table = _load_antislop_table(table_path)

    if args.limit_items > 0:
        main_items = main_items[: args.limit_items]
        cf_items = cf_items[: args.limit_items]

    print(
        f"[eval] Starting 3-seed eval | tag={tag} | model={args.model_path} | seeds={seeds} | "
        f"main={len(main_items)} cf={len(cf_items)} antislop_terms={len(antislop_table)}",
        flush=True,
    )

    all_eval_items: List[Dict[str, Any]] = []
    for it in main_items:
        all_eval_items.append({**it, "key": f"main::{it['idx']}"})
    for it in cf_items:
        all_eval_items.append({**it, "key": f"cf::{it['idx']}"})

    # Stage 1: Target model candidate generation across all seeds
    per_seed_gens, gen_meta = _stage1_generate_candidates(
        model_path=args.model_path,
        all_eval_items=all_eval_items,
        seeds=seeds,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        max_prompt_tokens=args.max_prompt_tokens,
        batch_size=args.gen_batch_size,
        token=hf_token,
    )

    # Stage 2: Two-pass source-free verifier across all seeds (deduplicated)
    verify_records: List[Dict[str, Any]] = []
    for seed in seeds:
        outs = per_seed_gens[seed]
        for it in all_eval_items:
            verify_records.append(
                {
                    "key": f"s{seed}||{it['key']}",
                    "item_key": it["key"],
                    "slop_text": it["slop_text"],
                    "output": outs[it["key"]]["output"],
                    "config": it["config"],
                    "claims": it["claims"],
                }
            )
    ver_by_key, ver_meta = _stage2_verify_two_pass(
        verifier_model_id=args.verifier_model,
        records=verify_records,
        batch_size=args.verifier_batch_size,
        token=hf_token,
    )

    # Stage 3: Frozen Base-LM perplexity canary across all unique outputs
    unique_texts: Dict[str, str] = {}
    for seed in seeds:
        for it in all_eval_items:
            out_txt = per_seed_gens[seed][it["key"]]["output"]
            unique_texts[_text_hash(out_txt)] = out_txt
    ppl_by_hash, ppl_meta = _stage3_ppl_canary(
        ppl_model_id=args.ppl_model,
        texts_by_hash=unique_texts,
        batch_size=args.ppl_batch_size,
        token=hf_token,
    )

    # Stage 4: Deterministic scoring, counterfactual isolation & 3-seed aggregation
    per_seed_reports: Dict[str, Dict[str, Any]] = {}
    per_seed_items: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for seed in seeds:
        outs = per_seed_gens[seed]
        main_scored = [
            _score_single_item(
                item=it,
                output=outs[f"main::{it['idx']}"]["output"],
                thinking_tag_leak=bool(outs[f"main::{it['idx']}"]["thinking_tag_leak"]),
                ver_grade=ver_by_key[f"s{seed}||main::{it['idx']}"],
                base_ppl=float(ppl_by_hash[_text_hash(outs[f"main::{it['idx']}"]["output"])]),
                antislop_table=antislop_table,
            )
            for it in main_items
        ]
        cf_scored = [
            _score_single_item(
                item=it,
                output=outs[f"cf::{it['idx']}"]["output"],
                thinking_tag_leak=bool(outs[f"cf::{it['idx']}"]["thinking_tag_leak"]),
                ver_grade=ver_by_key[f"s{seed}||cf::{it['idx']}"],
                base_ppl=float(ppl_by_hash[_text_hash(outs[f"cf::{it['idx']}"]["output"])]),
                antislop_table=antislop_table,
            )
            for it in cf_items
        ]
        per_seed_reports[str(seed)] = _build_seed_report(seed, main_scored, cf_scored, args.ppl_model)
        per_seed_items[str(seed)] = {"main_items": main_scored, "counterfactual_items": cf_scored}

    agg = _aggregate_seeds(per_seed_reports, seeds)
    total_elapsed = round(time.time() - t_total, 2)

    report: Dict[str, Any] = {
        "schema_version": "unslopper_eval_3seed_v1",
        "tag": tag,
        "model_path": args.model_path,
        "eval_data": args.eval_data,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "seeds": seeds,
        "repeats": len(seeds),
        "verifier_model": args.verifier_model,
        "ppl_model": args.ppl_model,
        "generation_params": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_new_tokens": args.max_new_tokens,
            "max_prompt_tokens": args.max_prompt_tokens,
            "enable_thinking": False,
        },
        "timings_sec": {
            "generation_sec": gen_meta["elapsed_sec"],
            "verifier_sec": ver_meta["elapsed_sec"],
            "ppl_sec": ppl_meta["elapsed_sec"],
            "total_sec": total_elapsed,
        },
        "generation_health": gen_meta,
        "verifier_health": ver_meta,
        "ppl_health": ppl_meta,
        "aggregate_3seed": agg,
        "per_seed": per_seed_reports,
    }
    _assert_no_nan_or_inf(report)

    summary_path = out_dir / f"gemma4_eval_{tag}.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.save_items:
        items_path = out_dir / f"gemma4_eval_{tag}_items.json"
        items_path.write_text(json.dumps(per_seed_items), encoding="utf-8")
    if args.save_seed42_jsonl:
        target_seed = 42 if 42 in seeds else seeds[0]
        src_by_split_id = {
            ("main", it["id"]): it["slop_text"] for it in main_items
        }
        src_by_split_id.update({("counterfactual", it["id"]): it["slop_text"] for it in cf_items})
        seed_bundle = per_seed_items[str(target_seed)]
        jsonl_path = out_dir / f"gemma4_eval_{tag}_seed{target_seed}_items.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as jf:
            for split_key in ("main_items", "counterfactual_items"):
                for rec in seed_bundle[split_key]:
                    row_out = {
                        "tag": tag,
                        "model_path": args.model_path,
                        "seed": target_seed,
                        "slop_text": src_by_split_id.get((rec["split"], rec["id"]), ""),
                        **rec,
                    }
                    jf.write(json.dumps(row_out, ensure_ascii=False) + "\n")
        print(f"[eval] Saved seed-{target_seed} per-item sidecar JSONL -> {jsonl_path}", flush=True)

    table_str = format_3seed_table(tag, seeds, per_seed_reports, agg)
    print("\n=== UNSLOPPER 3-SEED EVAL SUMMARY ===")
    print(table_str)
    if "in_family_reward_mean" in agg and "held_out_ood_reward_mean" in agg:
        print(
            f"\nOOD Breakdown ({tag}, {len(seeds)}-seed mean +/- std): "
            f"In-Fam Rew={agg['in_family_reward_mean']['mean']:.3f}+/-{agg['in_family_reward_mean']['std']:.3f} "
            f"(Rec={agg['in_family_recall_mean']['mean']:.3f}, MAE={agg['in_family_coverage_mae']['mean']:.3f}, Slop={agg['in_family_slop_per_1k']['mean']:.1f}) | "
            f"OOD Rew={agg['held_out_ood_reward_mean']['mean']:.3f}+/-{agg['held_out_ood_reward_mean']['std']:.3f} "
            f"(Rec={agg['held_out_ood_recall_mean']['mean']:.3f}, MAE={agg['held_out_ood_coverage_mae']['mean']:.3f}, Slop={agg['held_out_ood_slop_per_1k']['mean']:.1f})"
        )
    print(f"\nSaved summary report -> {summary_path} (total_sec={total_elapsed:.1f}s)")
    headline = {
        "tag": tag,
        "model_path": args.model_path,
        "repeats": len(seeds),
        "seeds": seeds,
        "reward_mean": agg["reward_mean"]["mean"],
        "reward_std": agg["reward_mean"]["std"],
        "recall_mean": agg["weighted_claim_recall_mean"]["mean"],
        "coverage_mae": agg["coverage_mae"]["mean"],
        "recall_floor_100": agg["recall_floor_100_mean"]["mean"],
        "precision": agg["claim_precision_mean"]["mean"],
        "pin_pct": agg["pin_survival_micro_pct"]["mean"],
        "slop_1k": agg["table_antislop_per_1k_mean"]["mean"],
        "struct_slop_1k": agg["structural_slop_per_1k_mean"]["mean"],
        "comp": agg["compression_ratio_mean"]["mean"],
        "ppl": agg["base_ppl_median"]["mean"],
        "goldilocks_pct": agg["goldilocks_ppl_pct"]["mean"],
        "cf_cov_r": agg["cf_coverage_spearman_r"]["mean"],
        "cf_dfkgl": agg["cf_audience_fkgl_delta"]["mean"],
        "cf_fmt": agg["cf_format_compliance"]["mean"],
        "cf_hyex_pct": agg["cf_hype_exag_pct"]["mean"],
        "total_sec": total_elapsed,
    }
    print("UNSLOPPER_EVAL_SUMMARY_JSON: " + json.dumps(headline), flush=True)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.selftest:
        _run_selftest()
        return 0
    run_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
