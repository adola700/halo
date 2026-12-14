#!/usr/bin/env python3
"""Prepare, audit, upload, and stage Controllable Unslopper datasets for Halo SFT & Offline GRPO.

Targets the White Circle Halo Competition (`ft-gemma` track, `google/gemma-4-E4B-it`):
  1. Audits strict ZERO overlap (`id`, `doc_id`, `subject_id`, normalized text) across:
     `sft_train` (1,515), `sft_dev` (188), `rl_prompts` (446), and locked eval splits
     (`eval_main`, `eval_counterfactual`, `eval_understand_lectures`).
  2. Verifies ZERO `<think>` / `<thought>` / `<|channel>` tag leakage in prompts & targets.
  3. Converts `sft_train.jsonl` and `sft_dev.jsonl` into Halo SFT `messages` JSONL compatible
     with `google/gemma-4-E4B-it`'s stock Hub chat template (native `system` role,
     `enable_thinking=False` default, `<|turn>model\\n` assistant marker).
  4. Optionally verifies rendering via Gemma-4 E4B's stock `chat_template.jinja`.
  5. Optionally uploads the full dataset (Halo SFT splits, RL prompts, locked eval splits,
     `antislop_table.json`, `data_manifest.json`, `leakage_audit.json`) to a HuggingFace
     dataset repository (private during development).
  6. Optionally stages prepared files onto a Modal Volume (`halo-gemma4-vol:/data/`).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_SCHEMA_CANDIDATES = (
    Path(__file__).resolve().parent / "schema.py",
    Path("/root/workspace/exps/exp-unslopper/schema.py"),
)

THOUGHT_LEAK_MARKERS = (
    "<think>",
    "</think>",
    "<thought>",
    "</thought>",
    "<|channel>",
    "<channel|>",
)


def _load_schema_module(schema_path: Optional[str] = None) -> Any:
    """Import `schema.py` cleanly whether run inside repo or standalone."""
    candidates: List[Path] = []
    if schema_path:
        candidates.append(Path(schema_path))
    candidates.extend(DEFAULT_SCHEMA_CANDIDATES)
    for cand in candidates:
        if cand.exists():
            spec = importlib.util.spec_from_file_location("unslopper_schema", str(cand))
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                sys.modules["unslopper_schema"] = mod
                spec.loader.exec_module(mod)
                return mod
    raise FileNotFoundError(f"Could not find schema.py in {[str(c) for c in candidates]}")


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _norm_text(text: str) -> str:
    return " ".join((text or "").split()).lower()


def _extract_slop(row: Dict[str, Any]) -> str:
    return str(row.get("slop_text") or row.get("ai_slop") or row.get("input") or "").strip()


def audit_zero_leakage(input_dir: Path) -> Dict[str, Any]:
    """Verify strict zero overlap across train/dev/RL and all locked eval splits."""
    split_files = [
        "sft_train.jsonl",
        "sft_dev.jsonl",
        "rl_prompts.jsonl",
        "eval_main.jsonl",
        "eval_counterfactual.jsonl",
        "eval_understand_lectures.jsonl",
    ]
    loaded: Dict[str, List[Dict[str, Any]]] = {}
    for fname in split_files:
        fpath = input_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Required split file missing: {fpath}")
        loaded[fname] = _load_jsonl(fpath)

    def _keys(rows: List[Dict[str, Any]]) -> Dict[str, set]:
        return {
            "id": {str(r["id"]) for r in rows if r.get("id") is not None},
            "doc_id": {str(r["doc_id"]) for r in rows if r.get("doc_id")},
            "subject_id": {str(r["subject_id"]) for r in rows if r.get("subject_id")},
            "text": {_norm_text(_extract_slop(r)) for r in rows if _extract_slop(r)},
        }

    key_sets = {name: _keys(rows) for name, rows in loaded.items()}
    pairs_to_check: List[Tuple[str, str]] = [
        ("sft_train.jsonl", "sft_dev.jsonl"),
        ("sft_train.jsonl", "rl_prompts.jsonl"),
        ("sft_dev.jsonl", "rl_prompts.jsonl"),
    ]
    for train_side in ("sft_train.jsonl", "sft_dev.jsonl", "rl_prompts.jsonl"):
        for eval_side in ("eval_main.jsonl", "eval_counterfactual.jsonl", "eval_understand_lectures.jsonl"):
            pairs_to_check.append((train_side, eval_side))

    pairwise: Dict[str, Dict[str, int]] = {}
    violations: List[str] = []
    for a, b in pairs_to_check:
        ov = {k: len(key_sets[a][k] & key_sets[b][k]) for k in ("id", "doc_id", "subject_id", "text")}
        pairwise[f"{a}__vs__{b}"] = ov
        if any(v > 0 for v in ov.values()):
            violations.append(f"{a} vs {b}: {ov}")

    thought_hits: Dict[str, int] = {}
    for sft_name in ("sft_train.jsonl", "sft_dev.jsonl"):
        hits = 0
        for row in loaded[sft_name]:
            blob = (_extract_slop(row) + "\n" + str(row.get("target") or "")).lower()
            if any(m in blob for m in THOUGHT_LEAK_MARKERS):
                hits += 1
        thought_hits[sft_name] = hits
        if hits > 0:
            violations.append(f"{sft_name} has {hits} rows with thought/think tag leakage")

    if violations:
        raise RuntimeError("DATA AUDIT FAILED:\n  - " + "\n  - ".join(violations))

    return {
        "status": "PASSED",
        "counts": {name: len(rows) for name, rows in loaded.items()},
        "thought_tag_hits": thought_hits,
        "pairwise_overlaps": pairwise,
    }


def convert_to_halo_sft_rows(rows: List[Dict[str, Any]], schema_mod: Any) -> List[Dict[str, Any]]:
    """Convert raw Unslopper SFT rows into Halo SFT `messages` rows with flat metadata."""
    out: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        slop_text = _extract_slop(row)
        target = str(row.get("target") or "").strip()
        if not slop_text or not target:
            raise ValueError(f"Empty slop_text or target at row index {idx} (id={row.get('id')})")

        cfg = schema_mod.ControlConfig.from_dict(row.get("config", {}))
        messages = schema_mod.build_chat_messages(slop_text, cfg, target=target)
        # Validate exact role sequence & non-empty string contents
        assert len(messages) == 3
        assert [m["role"] for m in messages] == ["system", "user", "assistant"]
        assert all(isinstance(m["content"], str) and len(m["content"].strip()) > 0 for m in messages)

        out.append(
            {
                "id": str(row.get("id", f"row_{idx}")),
                "messages": messages,
                "pillar": str(row.get("pillar", "")),
                "sub_pillar": str(row.get("sub_pillar", "")),
                "source_family": str(row.get("source_family", "")),
                "domain": str(row.get("domain", "")),
                "coverage": int(cfg.coverage),
                "audience": str(cfg.audience),
                "format": str(cfg.format),
                "tone": str(cfg.tone),
                "cut": str(cfg.cut),
                "hype": str(cfg.hype),
                "preserve": list(cfg.preserve),
            }
        )
    return out


def verify_gemma4_template_rendering(
    sample_row: Dict[str, Any],
    model_id: str = "google/gemma-4-E4B-it",
) -> Dict[str, Any]:
    """Verify exact stock Gemma-4 E4B chat_template.jinja rendering & train/gen prefix parity."""
    from huggingface_hub import hf_hub_download

    ct_path = hf_hub_download(model_id, "chat_template.jinja")
    template_src = Path(ct_path).read_text(encoding="utf-8")
    msgs = sample_row["messages"]

    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_id)
        train_render = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        gen_render = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        backend = "transformers"
    except ImportError:
        try:
            from jinja2 import Environment

            tmpl = Environment().from_string(template_src)
            train_render = tmpl.render(
                messages=msgs, bos_token="<bos>", eos_token="<eos>", add_generation_prompt=False
            )
            gen_render = tmpl.render(
                messages=msgs[:-1], bos_token="<bos>", eos_token="<eos>", add_generation_prompt=True
            )
            backend = "jinja2"
        except ImportError:
            # Static inspection of downloaded stock chat_template.jinja (full tokenizer check runs inside Halo image)
            has_system_branch = "messages[0]['role'] in ['system', 'developer']" in template_src
            has_default_no_think = "enable_thinking | default(false)" in template_src
            has_model_turn = "'<|turn>model\\n'" in template_src
            if not (has_system_branch and has_default_no_think and has_model_turn):
                raise RuntimeError("Unexpected stock Gemma-4 E4B chat_template.jinja structure!")
            return {
                "model_id": model_id,
                "backend": "static_template_audit",
                "has_system_branch": has_system_branch,
                "enable_thinking_defaults_false": has_default_no_think,
                "has_model_turn_marker": has_model_turn,
            }

    assistant_marker = "<|turn>model\n"
    if not train_render.startswith(gen_render):
        raise RuntimeError(
            "Train/inference template mismatch! Rendered training sequence does not start with generation prompt."
        )
    if assistant_marker not in train_render:
        raise RuntimeError(f"Assistant marker {assistant_marker!r} missing from rendered Gemma-4 E4B sequence!")
    if "<|turn>system\n" not in train_render:
        raise RuntimeError("System turn `<|turn>system\\n` missing from rendered Gemma-4 E4B sequence!")
    if "<|channel>thought" in train_render or "<|think|>" in train_render:
        raise RuntimeError("Unexpected thinking token/channel in default Gemma-4 E4B render!")
    if not train_render.rstrip().endswith("<turn|>"):
        raise RuntimeError("Rendered assistant turn does not end with `<turn|>`!")

    completion_part = train_render[len(gen_render) :]
    prompt_chars = len(gen_render)
    completion_chars = len(completion_part)
    return {
        "model_id": model_id,
        "backend": backend,
        "train_starts_with_gen_prompt": True,
        "has_system_turn": True,
        "has_assistant_marker": True,
        "has_thought_leak": False,
        "ends_with_turn_closer": True,
        "prompt_chars": prompt_chars,
        "completion_chars": completion_chars,
        "completion_char_frac": round(completion_chars / max(1, prompt_chars + completion_chars), 4),
        "gen_prompt_tail": gen_render[-120:],
        "completion_head": completion_part[:120],
        "completion_tail": completion_part[-40:],
    }


def build_dataset_readme(audit: Dict[str, Any], repo_id: str) -> str:
    counts = audit["counts"]
    return f"""---
license: apache-2.0
task_categories:
  - text-generation
language:
  - en
tags:
  - white-circle-halo-competition
  - ft-gemma
  - gemma-4
  - controllable-rewriting
  - anti-slop
configs:
  - config_name: sft
    default: true
    data_files:
      - split: train
        path: data/halo_sft_train.jsonl
      - split: validation
        path: data/halo_sft_dev.jsonl
  - config_name: rl_prompts
    data_files:
      - split: train
        path: data/rl_prompts.jsonl
  - config_name: eval_main
    data_files:
      - split: test
        path: data/eval_main.jsonl
  - config_name: eval_counterfactual
    data_files:
      - split: test
        path: data/eval_counterfactual.jsonl
  - config_name: eval_understand_lectures
    data_files:
      - split: test
        path: data/eval_understand_lectures.jsonl
---

# Controllable Unslopper Dataset (`ft-gemma` — White Circle Halo Competition)

Prepared for the **White Circle Halo Competition** (`ft-gemma` track, `google/gemma-4-E4B-it`).

## Overview

Controllable Unslopper trains a compact language model to rewrite bloated AI-generated text into clear, faithful human writing while strictly obeying a 7-axis control header:
`[coverage=... | audience=... | format=... | tone=... | cut=... | hype=... | preserve=...]`.

All SFT conversations follow the standard OpenAI `messages` schema (`system` + `user` + `assistant`) compatible with `google/gemma-4-E4B-it`'s stock HuggingFace Hub chat template (`enable_thinking=False` default, `<|turn>model\\n` completion marker).

## Splits

| Split / File | Rows | Purpose |
|---|---:|---|
| `data/halo_sft_train.jsonl` (`sft` / `train`) | {counts['sft_train.jsonl']} | Halo SFT training conversations (`messages` + control metadata) |
| `data/halo_sft_dev.jsonl` (`sft` / `validation`) | {counts['sft_dev.jsonl']} | Halo SFT held-out validation conversations |
| `data/rl_prompts.jsonl` (`rl_prompts` / `train`) | {counts['rl_prompts.jsonl']} | Disjoint RL prompts for Iterative Offline GRPO |
| `data/eval_main.jsonl` (`eval_main` / `test`) | {counts['eval_main.jsonl']} | Locked main evaluation benchmark (55.6% OOD source families) |
| `data/eval_counterfactual.jsonl` (`eval_counterfactual` / `test`) | {counts['eval_counterfactual.jsonl']} | Locked single-knob counterfactual control benchmark (40 groups x 4 knobs) |
| `data/eval_understand_lectures.jsonl` (`eval_understand_lectures` / `test`) | {counts['eval_understand_lectures.jsonl']} | Locked lecture comprehension transfer benchmark (50 lectures, 150 MCQs) |
| `antislop_table.json` | 1,500 n-grams | Pre-2022 human vs AI-slop log-odds table (fit strictly on train split) |
| `data_manifest.json` | — | Full data generation & filtering statistics |
| `leakage_audit.json` | — | Automated zero-overlap & zero-thought-leakage verification report |

## Zero-Leakage Audit

Automated verification (`prepare_data.py`) confirmed:
- **0** overlaps (`id`, `doc_id`, `subject_id`, and normalized source text) between `sft_train`, `sft_dev`, `rl_prompts`, and all three locked evaluation splits (`eval_main`, `eval_counterfactual`, `eval_understand_lectures`).
- **0** `<think>` / `<thought>` / `<|channel>` tag occurrences in SFT prompts or targets.

## Usage with Halo

```yaml
dataset: {repo_id}:sft
conversation_field: messages
train_on_completions_only: true
assistant_message_template: "<|turn>model\\n"
pad_token: <pad>
```
"""


def upload_to_hf(staging_dir: Path, repo_id: str, private: bool = True) -> str:
    """Upload the prepared staging directory to a HuggingFace dataset repo."""
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(staging_dir),
        commit_message="Upload Controllable Unslopper Halo ft-gemma dataset (audited zero-overlap)",
    )
    return f"https://huggingface.co/datasets/{repo_id}"


def stage_to_modal_volume(
    staging_dir: Path,
    volume_name: str = "halo-gemma4-vol",
    modal_bin: str = "/root/.modal-venv/bin/modal",
    modal_profile: str = "testing-1",
) -> None:
    """Ensure Modal Volume v2 exists and upload `/data/` files cleanly."""
    env = dict(os.environ)
    if modal_profile:
        env["MODAL_PROFILE"] = modal_profile

    # Ensure volume exists as v2 (Modal CLI `volume create` creates v2 by default on modal 1.7;
    # use Python modal SDK to guarantee version=2).
    modal_py = Path(modal_bin).parent / "python"
    ensure_cmd = [
        str(modal_py),
        "-c",
        (
            "import modal; "
            f"v = modal.Volume.from_name({volume_name!r}, create_if_missing=True, version=2); "
            "print('Ensured Modal Volume v2:', v)"
        ),
    ]
    subprocess.run(ensure_cmd, env=env, check=True)

    # Upload data/ folder + auxiliary json files into volume `/data/`
    files_to_put = [
        (staging_dir / "data" / "halo_sft_train.jsonl", "/data/halo_sft_train.jsonl"),
        (staging_dir / "data" / "halo_sft_dev.jsonl", "/data/halo_sft_dev.jsonl"),
        (staging_dir / "data" / "rl_prompts.jsonl", "/data/rl_prompts.jsonl"),
        (staging_dir / "data" / "eval_main.jsonl", "/data/eval_main.jsonl"),
        (staging_dir / "data" / "eval_counterfactual.jsonl", "/data/eval_counterfactual.jsonl"),
        (staging_dir / "data" / "eval_understand_lectures.jsonl", "/data/eval_understand_lectures.jsonl"),
        (staging_dir / "antislop_table.json", "/data/antislop_table.json"),
        (staging_dir / "data_manifest.json", "/data/data_manifest.json"),
        (staging_dir / "leakage_audit.json", "/data/leakage_audit.json"),
    ]
    batch_script = (
        "import json, modal, sys\n"
        f"vol = modal.Volume.from_name({volume_name!r}, create_if_missing=True, version=2)\n"
        "pairs = json.loads(sys.argv[1])\n"
        "with vol.batch_upload(force=True) as batch:\n"
        "    for local_p, remote_p in pairs:\n"
        "        batch.put_file(local_p, remote_p)\n"
        "print(f'Staged {len(pairs)} files to {vol}')\n"
    )
    with_batch_py = [
        str(modal_py),
        "-c",
        batch_script,
        json.dumps([(str(lp), rp) for lp, rp in files_to_put]),
    ]
    subprocess.run(with_batch_py, env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Controllable Unslopper dataset for Halo SFT & GRPO.")
    parser.add_argument("--input_dir", type=str, default="/tmp/unslopper_data/data")
    parser.add_argument("--output_dir", type=str, default="/tmp/unslopper_hf_staging")
    parser.add_argument("--schema_path", type=str, default=None)
    parser.add_argument("--model_id", type=str, default="google/gemma-4-E4B-it")
    parser.add_argument("--hf_repo", type=str, default="akhilaaa3/unslopper-ft-gemma-data")
    parser.add_argument("--push_to_hub", action="store_true")
    parser.add_argument("--public", action="store_true", help="Create public HF repo (default: private)")
    parser.add_argument("--stage_modal", action="store_true")
    parser.add_argument("--modal_volume", type=str, default="halo-gemma4-vol")
    parser.add_argument("--modal_profile", type=str, default="testing-1")
    parser.add_argument("--modal_bin", type=str, default="/root/.modal-venv/bin/modal")
    parser.add_argument("--skip_template_check", action="store_true")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    staging_dir = Path(args.output_dir)
    schema_mod = _load_schema_module(args.schema_path)

    print(f"[prepare_data] Auditing splits in {input_dir}...")
    audit = audit_zero_leakage(input_dir)
    print(f"[prepare_data] Leakage audit PASSED: counts={audit['counts']}, thought_hits={audit['thought_tag_hits']}")

    sft_train_raw = _load_jsonl(input_dir / "sft_train.jsonl")
    sft_dev_raw = _load_jsonl(input_dir / "sft_dev.jsonl")
    halo_train = convert_to_halo_sft_rows(sft_train_raw, schema_mod)
    halo_dev = convert_to_halo_sft_rows(sft_dev_raw, schema_mod)
    print(f"[prepare_data] Converted Halo SFT rows: train={len(halo_train)}, dev={len(halo_dev)}")

    template_report: Dict[str, Any] = {}
    if not args.skip_template_check:
        template_report = verify_gemma4_template_rendering(halo_train[0], model_id=args.model_id)
        print(f"[prepare_data] Gemma-4 stock template check PASSED: {json.dumps(template_report, indent=2)}")

    # Build clean staging directory
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    (staging_dir / "data").mkdir(parents=True, exist_ok=True)
    (staging_dir / "raw").mkdir(parents=True, exist_ok=True)

    _write_jsonl(staging_dir / "data" / "halo_sft_train.jsonl", halo_train)
    _write_jsonl(staging_dir / "data" / "halo_sft_dev.jsonl", halo_dev)

    for fname in (
        "rl_prompts.jsonl",
        "eval_main.jsonl",
        "eval_counterfactual.jsonl",
        "eval_understand_lectures.jsonl",
    ):
        shutil.copy2(input_dir / fname, staging_dir / "data" / fname)

    for fname in ("sft_train.jsonl", "sft_dev.jsonl"):
        shutil.copy2(input_dir / fname, staging_dir / "raw" / fname)

    for fname in ("antislop_table.json", "data_manifest.json"):
        src = input_dir / fname
        if src.exists():
            shutil.copy2(src, staging_dir / fname)

    audit_payload = {**audit, "template_verification": template_report}
    (staging_dir / "leakage_audit.json").write_text(
        json.dumps(audit_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (staging_dir / "README.md").write_text(
        build_dataset_readme(audit, args.hf_repo), encoding="utf-8"
    )
    print(f"[prepare_data] Staged dataset files in {staging_dir}")

    if args.push_to_hub:
        url = upload_to_hf(staging_dir, args.hf_repo, private=not args.public)
        print(f"[prepare_data] Uploaded HF dataset ({'public' if args.public else 'PRIVATE'}): {url}")

    if args.stage_modal:
        stage_to_modal_volume(
            staging_dir,
            volume_name=args.modal_volume,
            modal_bin=args.modal_bin,
            modal_profile=args.modal_profile,
        )
        print(f"[prepare_data] Staged dataset to Modal Volume `{args.modal_volume}:/data/`")


if __name__ == "__main__":
    main()
