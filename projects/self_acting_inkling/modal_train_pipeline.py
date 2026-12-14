#!/usr/bin/env python3
"""End-to-End Halo Post-Training Pipeline for Inkling-2-Mini (Math + Code, Zero Contamination).

Stages:
  1. prep_train      : Cheap CPU — builds strictly disjoint Code (SWE-smith, 0 overlap w/ Dev & SWE-bench)
                       and Math (pre-2018 AIME <= 2017) train tasks onto halo-inkling-vol.
  2. build_sft_data  : 2 parallel B200s (Code + Math) — collects live on-policy Inkling-2-Mini rollouts
                       and runs the Privileged Hindsight LLM Trajectory Surgeon right on the live server,
                       outputting split-segment SFT JSONL + anti-loop escapes + 25% no-fold negatives.
  3. train_sft       : 1x B200 (public.ecr.aws/whitecircle/halo:blackwell-1.3.0) — runs official Halo
                       scripts/training/sft.py (Inkling-2-Mini LoRA r=16) + merge_peft_adapters.py -> bf16.
  4. eval_dev        : 2 parallel B200s — evaluates any merged bf16 checkpoint on BOTH our 25 SWE-smith Dev
                       repos @ 32K AND 15 Dev AIME (2018-2023) x 5 seeds (avg@5), running BOTH
                       `proactive_self_acting` AND the `harness_auto` control!
  5. build_grpo_data : 2 parallel B200s serving the SFT merged checkpoint on fresh disjoint Code + Math
                       tasks -> live rollouts + Branched Mid-Trajectory Offline GRPO groups.
  6. train_grpo      : 1x B200 (public.ecr.aws/whitecircle/halo:blackwell-1.3.0) — runs official Halo
                       scripts/training/grpo/offline.py (LoRA r=16, DAPO, z_norm) + merge -> bf16.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

EXP_DIR = Path("/root/workspace/exps/exp-self-acting-inkling")
HALO_PRIVATE_DIR = Path("/root/workspace/halo-private")
RESULTS_DIR = EXP_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BASE_MODEL_DIR = "/mnt/inkling/models/Inkling-2-Mini"
DEV_REPOS_DIR = "/mnt/inkling/repos"
DEV_CODE_SUITE = "/mnt/inkling/data/swesmith_dev30.json"
DEV_ALL_SUITE = "/mnt/inkling/data/dev_suite.json"

TRAIN_REPOS_DIR = "/mnt/inkling/repos_train"
TRAIN_CODE_SUITE = "/mnt/inkling/train_data/train_code_tasks.json"
TRAIN_MATH_SUITE = "/mnt/inkling/train_data/train_math_tasks.json"
SFT_CODE_JSONL = "/mnt/inkling/train_data/sft_code.jsonl"
SFT_MATH_JSONL = "/mnt/inkling/train_data/sft_math.jsonl"
SFT_COMBINED_JSONL = "/mnt/inkling/train_data/sft_hindsight_v1.jsonl"
GRPO_CODE_JSONL = "/mnt/inkling/train_data/grpo_code.jsonl"
GRPO_MATH_JSONL = "/mnt/inkling/train_data/grpo_math.jsonl"
GRPO_COMBINED_JSONL = "/mnt/inkling/train_data/offline_grpo_v1.jsonl"

VLLM_IMAGE_URI = "public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133"
HALO_TRAIN_IMAGE_URI = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
SURGEON_MODEL_ID = "moonshotai/kimi-k3.1-pro"


def _load_openrouter_env_local() -> Tuple[str, str]:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    base = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip().rstrip("/")
    env_p = Path("/root/workspace/.env")
    if env_p.exists():
        for ln in env_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("#") or "=" not in ln:
                continue
            k, v = ln.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k == "OPENROUTER_API_KEY" and v and not key:
                key = v
            elif k == "OPENROUTER_BASE_URL" and v:
                base = v.rstrip("/")
    return key, base


_OR_KEY, _OR_BASE = _load_openrouter_env_local()
_OR_SECRETS = (
    [modal.Secret.from_dict({"OPENROUTER_API_KEY": _OR_KEY, "OPENROUTER_BASE_URL": _OR_BASE})]
    if _OR_KEY
    else []
)

TEST_DEPS = [
    "pytest",
    "pytest-mock",
    "pyyaml",
    "six",
    "packaging",
    "python-dateutil",
    "cryptography",
    "pyjwt",
    "attrs",
    "markupsafe",
    "typing-extensions",
    "freezegun",
    "blinker",
    "tomli",
    "certifi",
    "idna",
    "charset-normalizer",
    "wcwidth",
    "markdown-it-py",
    "pygments",
    "jinja2",
    "click",
    "werkzeug",
    "itsdangerous",
    "boltons",
    "tenacity",
    "cachetools",
    "tabulate",
    "prettytable",
    "more-itertools",
    "sortedcontainers",
    "beautifulsoup4",
    "soupsieve",
    "defusedxml",
    "urllib3",
    "requests",
    "inflect",
    "humanize",
    "validators",
    "croniter",
    "jmespath",
    "parse",
    "unidecode",
    "diskcache",
    "schedule",
    "simplejson",
    "responses",
    "trio",
    "httpx",
    "colorama",
    "marshmallow",
]

app = modal.App("inkling2-self-acting-train")
inkling_vol = modal.Volume.from_name("halo-inkling-vol", create_if_missing=True, version=2)

prep_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("datasets>=3.0.0", "huggingface_hub>=0.28.0", *TEST_DEPS)
    .add_local_dir(str(EXP_DIR), remote_path="/app", ignore=["results", "results/**", "__pycache__"])
)

vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE_URI)
    .entrypoint([])
    .apt_install("git")
    .pip_install(*TEST_DEPS)
    .env(
        {
            "VLLM_USE_V2_MODEL_RUNNER": "1",
            "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HOME": "/mnt/inkling/hf",
            "VLLM_CACHE_ROOT": "/tmp/vllm_cache",
            "TRITON_CACHE_DIR": "/tmp/triton_cache",
            "PYTHONPATH": "/app",
        }
    )
    .add_local_dir(str(EXP_DIR), remote_path="/app", ignore=["results", "results/**", "__pycache__"])
)

# Official White Circle Halo Blackwell trainer image (ZERO extra pip installs!)
halo_train_image = (
    modal.Image.from_registry(HALO_TRAIN_IMAGE_URI)
    .entrypoint([])
    .env(
        {
            "HALO_IN_CONTAINER": "1",
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/inkling/hf",
            "HF_HUB_CACHE": "/mnt/inkling/hf/hub",
            "HF_DATASETS_CACHE": "/mnt/inkling/hf/datasets",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(
        str(HALO_PRIVATE_DIR),
        remote_path="/workspace",
        ignore=[".git", ".git/**", "**/__pycache__", "**/*.pyc", ".venv", ".pytest_cache", "unslopper", "unslopper/**"],
    )
)


def _seed_compile_caches() -> None:
    for sub in ("vllm_cache", "triton_cache"):
        src = Path(f"/mnt/inkling/{sub}")
        dst = Path(f"/tmp/{sub}")
        if src.is_dir() and not dst.exists():
            shutil.copytree(src, dst, dirs_exist_ok=True)


def _prepare_vllm_model_dir(model_path: str, is_quantized_base: bool) -> str:
    """For bf16 merged Inkling-2-Mini checkpoints saved by transformers 5.24, create a zero-copy
    /tmp symlink dir with base vLLM-compatible config.json (minus quantization_config) so vLLM
    sees exact intermediate_size=1152, sconv_kernel_size=4, and no rejected loop_num_passes."""
    if is_quantized_base:
        return model_path
    serve_dir = Path("/tmp/vllm_serve_model")
    if serve_dir.exists():
        shutil.rmtree(serve_dir)
    serve_dir.mkdir(parents=True, exist_ok=True)
    src_dir = Path(model_path)
    for item in src_dir.iterdir():
        if item.name in ("config.json", "hf_quant_config.json"):
            continue
        os.symlink(str(item), str(serve_dir / item.name))
    base_cfg = json.loads((Path(BASE_MODEL_DIR) / "config.json").read_text(encoding="utf-8"))
    base_cfg.pop("quantization_config", None)
    base_cfg["dtype"] = "bfloat16"
    if "text_config" in base_cfg:
        base_cfg["text_config"]["torch_dtype"] = "bfloat16"
    (serve_dir / "config.json").write_text(json.dumps(base_cfg, indent=2), encoding="utf-8")
    return str(serve_dir)


def _start_vllm(model_path: str, is_quantized_base: bool, max_model_len: int = 36864) -> subprocess.Popen:
    log_path = "/tmp/vllm_pipe.log"
    serve_path = _prepare_vllm_model_dir(model_path, is_quantized_base)
    cmd = [
        "python3",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        serve_path,
        "--served-model-name",
        "inkling-2-mini",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        "0.85",
        "--dtype",
        "auto" if is_quantized_base else "bfloat16",
        "--moe-backend",
        "triton",
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        "24",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "inkling",
        "--reasoning-parser",
        "inkling",
    ]
    if is_quantized_base:
        cmd.extend(["--quantization", "inkling2"])
    print(f"[vllm] Launching model={model_path} quant={is_quantized_base} max_len={max_model_len}", flush=True)
    log_fh = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)

    t0 = time.time()
    deadline = t0 + 780
    last_hb = t0
    while time.time() < deadline:
        if proc.poll() is not None:
            log_fh.close()
            tail = Path(log_path).read_text(encoding="utf-8", errors="ignore")[-12000:]
            raise RuntimeError(f"vLLM exited early ({proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3) as r:
                if r.status == 200:
                    print(f"[vllm] Healthy in {time.time() - t0:.1f}s!", flush=True)
                    return proc
        except Exception:
            pass
        if time.time() - last_hb >= 45:
            last_hb = time.time()
            lines = [l for l in Path(log_path).read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
            print(f"[vllm] booting ({time.time() - t0:.0f}s): {lines[-1][-130:] if lines else '...'}", flush=True)
        time.sleep(3)

    proc.terminate()
    log_fh.close()
    tail = Path(log_path).read_text(encoding="utf-8", errors="ignore")[-4000:]
    raise RuntimeError(f"vLLM timed out after 780s:\n{tail}")


# ---------------------------------------------------------------------------
# Stage 1: Build Strictly Disjoint Math + Code Training Sets (CPU)
# ---------------------------------------------------------------------------

@app.function(
    image=prep_image,
    cpu=4,
    memory=16384,
    timeout=1800,
    volumes={"/mnt/inkling": inkling_vol},
)
def prep_train(
    n_code: int = 110,
    n_math: int = 160,
    force: bool = False,
    max_per_repo: int = 30,
    suite_suffix: str = "",
    math_min_year: int = 1995,
    math_min_pnum: int = 6,
    math_max_pnum: int = 14,
) -> Dict[str, Any]:
    sys.path.insert(0, "/app")
    from train_data_builder import build_disjoint_code_train, build_disjoint_math_train

    inkling_vol.reload()
    os.makedirs("/mnt/inkling/train_data", exist_ok=True)
    os.makedirs(TRAIN_REPOS_DIR, exist_ok=True)

    code_out = f"/mnt/inkling/train_data/train_code_tasks{suite_suffix}.json"
    math_out = f"/mnt/inkling/train_data/train_math_tasks{suite_suffix}.json"

    if force or not Path(code_out).is_file():
        c_info = build_disjoint_code_train(
            dev_suite_path=DEV_CODE_SUITE,
            repos_cache_dir=TRAIN_REPOS_DIR,
            out_path=code_out,
            n_tasks=n_code,
            max_per_repo=max_per_repo,
            seed=1337,
        )
    else:
        c_info = json.loads(Path(code_out).read_text(encoding="utf-8"))

    if force or not Path(math_out).is_file():
        m_info = build_disjoint_math_train(
            out_path=math_out,
            n_tasks=n_math,
            seed=1337,
            min_year=math_min_year,
            min_pnum=math_min_pnum,
            max_pnum=math_max_pnum,
        )
    else:
        m_info = json.loads(Path(math_out).read_text(encoding="utf-8"))

    inkling_vol.commit()
    return {
        "code_n": c_info["n_tasks"],
        "code_repos": c_info.get("train_repos", []),
        "code_sha": c_info["sha256"][:16],
        "math_n": m_info["n_tasks"],
        "math_max_year": m_info.get("max_year"),
        "math_sha": m_info["sha256"][:16],
    }


# ---------------------------------------------------------------------------
# Stage 2: On-Policy Rollouts + Privileged Hindsight LLM Trajectory Surgery
# ---------------------------------------------------------------------------

@app.function(
    image=vllm_image,
    gpu="B200",
    cpu=8,
    memory=65536,
    timeout=3600,
    secrets=_OR_SECRETS,
    volumes={"/mnt/inkling": inkling_vol},
)
def collect_and_surgery(
    domain: str,
    task_start: int = 0,
    task_end: int = 65,
    k_rollouts: int = 2,
    concurrency: int = 10,
) -> Dict[str, Any]:
    sys.path.insert(0, "/app")
    from context_arms import run_episode
    from dev_tasks import MathPythonEnv
    from hindsight_surgeon import (
        _heuristic_fallback_plan,
        _pack_sft_row,
        apply_hindsight_surgery_and_split,
        ask_hindsight_surgeon,
        build_anti_loop_escape_row,
    )
    from swesmith_tasks import RealRepoEnv

    inkling_vol.reload()
    _seed_compile_caches()

    suite_path = TRAIN_CODE_SUITE if domain == "code" else TRAIN_MATH_SUITE
    suite = json.loads(Path(suite_path).read_text(encoding="utf-8"))
    tasks = suite["tasks"][task_start:task_end]
    budget = 32768 if domain == "code" else 16384
    max_turns = 25 if domain == "code" else 16

    print(f"[sft_data:{domain}] Starting vLLM for {len(tasks)} tasks x {k_rollouts} rollouts...", flush=True)
    proc = _start_vllm(BASE_MODEL_DIR, is_quantized_base=True, max_model_len=36864)
    t0 = time.time()
    rng = random.Random(42 if domain == "code" else 99)

    rollouts_by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    try:
        work = [(t, 300 + k * 53) for t in tasks for k in range(k_rollouts)]

        def _roll(item: Tuple[Dict[str, Any], int]) -> Dict[str, Any]:
            t, s = item
            env = RealRepoEnv(t, repos_cache_dir=TRAIN_REPOS_DIR) if domain == "code" else MathPythonEnv(t)
            return run_episode(
                task=t,
                arm="proactive_self_acting",
                budget_tokens=budget,
                base_url="http://127.0.0.1:8000",
                model="inkling-2-mini",
                seed=s,
                max_turns=max_turns,
                temperature=0.45,
                env_override=env,
                return_trace=True,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [ex.submit(_roll, w) for w in work]
            done_n = 0
            pass_n = 0
            for fut in concurrent.futures.as_completed(futs):
                ep = fut.result()
                rollouts_by_task[ep["task_id"]].append(ep)
                done_n += 1
                if ep["passed"]:
                    pass_n += 1
                if done_n % 15 == 0 or done_n == len(work):
                    print(
                        f"[sft_data:{domain}] rollouts {done_n}/{len(work)} | passing={pass_n} ({100*pass_n/done_n:.1f}%)",
                        flush=True,
                    )

        # Persist raw rollouts onto Volume BEFORE surgery so we never lose GPU work!
        raw_out = Path(f"/mnt/inkling/train_data/raw_rollouts_{domain}.json")
        raw_out.write_text(json.dumps({k: v for k, v in rollouts_by_task.items()}), encoding="utf-8")
        inkling_vol.commit()

        # Now run Privileged Hindsight LLM Trajectory Surgery (Kimi K3.1 Pro via OpenRouter!)
        or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        or_base = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip().rstrip("/")
        surgeon_model = SURGEON_MODEL_ID if or_key else "inkling-2-mini"
        surgeon_base = or_base if or_key else "http://127.0.0.1:8000"

        passing_eps = [e for eps in rollouts_by_task.values() for e in eps if e["passed"] and e.get("trace")]
        print(
            f"[sft_data:{domain}] Running Hindsight LLM Surgeon ({surgeon_model}) on {len(passing_eps)} passing traces...",
            flush=True,
        )

        sft_rows: List[Dict[str, Any]] = []
        op_counts: Counter = Counter()
        surgeon_sources: Counter = Counter()

        def _surg(ep: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[str], str]:
            import hashlib
            turns = ep["trace"]["turns"]
            peak_pt = max((r["prompt_tok"] for r in ep["event_log"]), default=0)
            # If Inkling-2-Mini ALREADY used a self-acting tool natively & passed, keep it directly!
            if ep.get("compact_calls", 0) > 0 or ep.get("fork_calls", 0) > 0 or ep.get("ledger_calls", 0) > 0:
                if ep.get("compact_calls", 0) == 0:
                    msgs = [ep["trace"]["sys_msg"], ep["trace"]["user_msg"]]
                    for t in turns:
                        msgs.extend(t["messages"])
                    row = _pack_sft_row(
                        msgs,
                        ep["trace"]["tools"],
                        {"task_id": ep["task_id"], "domain": domain, "kind": "native_self_acting"},
                    )
                    return ([row] if row else []), ["native_self_acting"], "native"
                return [], [], "skip_live_collapse"

            h_val = int(hashlib.md5(f"{ep['task_id']}_{ep['seed']}".encode()).hexdigest()[:8], 16) % 100
            min_turns_for_surgery = 4 if domain == "code" else 3
            min_tok_for_surgery = 2200 if domain == "code" else 1400
            # Keep ~18% clean short traces unmodified ("do NOT over-fold" negatives!)
            if len(turns) < min_turns_for_surgery or peak_pt < min_tok_for_surgery or h_val < 18:
                msgs = [ep["trace"]["sys_msg"], ep["trace"]["user_msg"]]
                for t in turns:
                    msgs.extend(t["messages"])
                row = _pack_sft_row(
                    msgs,
                    ep["trace"]["tools"],
                    {"task_id": ep["task_id"], "domain": domain, "kind": "clean_nofold"},
                )
                return ([row] if row else []), ["clean_nofold"], "nofold"

            plan = ask_hindsight_surgeon(
                ep,
                surgeon_base,
                surgeon_model,
                seed=ep["seed"],
                api_key=or_key,
            )
            src = str(plan.get("source") or "fallback")
            if not plan.get("edits"):
                plan = _heuristic_fallback_plan(ep)
                src = "heuristic_fallback"
            rows = apply_hindsight_surgery_and_split(ep, plan)
            ops = [ed.get("op", "none") for ed in plan.get("edits", [])]
            return rows, ops, src

        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            for rows, ops, src in ex.map(_surg, passing_eps):
                sft_rows.extend(rows)
                surgeon_sources[src] += 1
                for o in ops:
                    op_counts[o] += 1

        # Add Anti-Loop Escape SFT rows (failing loop paired with passing sibling on same task!)
        esc_n = 0
        for tid, eps in rollouts_by_task.items():
            passes = [e for e in eps if e["passed"] and e.get("trace")]
            fails = [e for e in eps if not e["passed"] and e.get("trace") and e.get("repeated_tool_calls", 0) >= 2]
            if passes and fails:
                erow = build_anti_loop_escape_row(fails[0], passes[0])
                if erow:
                    sft_rows.append(erow)
                    esc_n += 1
                    op_counts["anti_loop_escape"] += 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()

    out_path = SFT_CODE_JSONL if domain == "code" else SFT_MATH_JSONL
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in sft_rows:
            f.write(json.dumps(r) + "\n")
    inkling_vol.commit()

    stats = {
        "domain": domain,
        "n_tasks": len(tasks),
        "n_rollouts": sum(len(v) for v in rollouts_by_task.values()),
        "n_passing": len(passing_eps),
        "n_sft_rows": len(sft_rows),
        "surgeon_model": surgeon_model,
        "surgeon_sources": dict(surgeon_sources),
        "op_counts": dict(op_counts),
        "anti_loop_rows": esc_n,
        "wall_s": round(time.time() - t0, 1),
        "out_path": out_path,
    }
    print(f"[sft_data:{domain}] DONE: {json.dumps(stats)}", flush=True)
    return stats


# ---------------------------------------------------------------------------
# Stage 3: Official Halo LoRA SFT + Merge (1x B200, blackwell-1.3.0)
# ---------------------------------------------------------------------------

@app.function(
    image=halo_train_image,
    gpu="B200",
    cpu=8,
    memory=98304,
    timeout=3600,
    volumes={"/mnt/inkling": inkling_vol},
)
def train_halo_sft(
    run_name: str = "inkling2_sft_v1",
    lr: float = 6.0e-5,
    epochs: float = 2.0,
    lora_r: int = 16,
) -> Dict[str, Any]:
    inkling_vol.reload()
    t0 = time.time()

    # Combine & balance sft_code.jsonl + sft_math.jsonl (prevent trivial Math no-folds from drowning surgical Code!)
    rng = random.Random(42)
    code_rows = [json.loads(ln) for ln in Path(SFT_CODE_JSONL).read_text(encoding="utf-8").splitlines() if ln.strip()] if Path(SFT_CODE_JSONL).is_file() else []
    math_rows = [json.loads(ln) for ln in Path(SFT_MATH_JSONL).read_text(encoding="utf-8").splitlines() if ln.strip()] if Path(SFT_MATH_JSONL).is_file() else []

    def _is_nofold(r: Dict[str, Any]) -> bool:
        try:
            return json.loads(r.get("meta_tag", "{}")).get("kind") == "clean_nofold"
        except Exception:
            return False

    code_surg = [r for r in code_rows if not _is_nofold(r)]
    code_nf = [r for r in code_rows if _is_nofold(r)]
    math_surg = [r for r in math_rows if not _is_nofold(r)]
    math_nf = [r for r in math_rows if _is_nofold(r)]
    rng.shuffle(math_nf)
    rng.shuffle(code_nf)
    # Keep ALL surgical rows; cap no-fold negatives to ~25% of each domain so proactive tools dominate!
    max_math_nf = max(25, int(0.45 * max(len(math_surg), len(code_surg))))
    max_code_nf = max(15, int(0.40 * len(code_surg)))
    rows = code_surg + code_nf[:max_code_nf] + math_surg + math_nf[:max_math_nf]
    # Upweight Code surgical rows 2x if Math surgical still outnumbers Code 2:1
    if len(code_surg) > 0 and len(math_surg) > 1.8 * len(code_surg):
        rows.extend(code_surg)
    assert len(rows) >= 20, f"Too few SFT rows: {len(rows)}"
    rng.shuffle(rows)
    with open(SFT_COMBINED_JSONL, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(
        f"[halo_sft] Balanced {len(rows)} SFT rows "
        f"(code_surg={len(code_surg)}, code_nf={min(len(code_nf), max_code_nf)}, "
        f"math_surg={len(math_surg)}, math_nf={min(len(math_nf), max_math_nf)}) -> {SFT_COMBINED_JSONL}",
        flush=True,
    )

    lora_out = f"/mnt/inkling/checkpoints/{run_name}_lora"
    merged_out = f"/mnt/inkling/checkpoints/{run_name}_merged"
    yaml_path = f"/tmp/{run_name}.yaml"

    # Exact Halo Inkling-2-Mini LoRA SFT config (matching examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml)
    yaml_text = f"""\
model_name_or_path: {BASE_MODEL_DIR}
pad_token: "<|endoftext|>"
moe_balancing: none

use_peft: true
lora_r: {lora_r}
lora_alpha: {lora_r * 2}
lora_dropout: 0.0
lora_target_modules: '.*language_model\\.layers\\.\\d+\\.self_attn\\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\\.linear'

dataset:
- {SFT_COMBINED_JSONL}
conversation_field: messages
tools_field: tools
reasoning_effort_field: reasoning_effort
assistant_message_template: "<|message_model|>"
test_size: 0.05
dataset_num_proc: 8

packing: true
max_length: 12288
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: 8
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: true

learning_rate: {lr}
weight_decay: 0.01
lr_scheduler_type: cosine
warmup_steps: 4
num_train_epochs: {epochs}

output_dir: {lora_out}
save_strategy: epoch
save_total_limit: 1
eval_strategy: epoch
logging_steps: 1
report_to: none
"""
    Path(yaml_path).write_text(yaml_text, encoding="utf-8")
    print(f"[halo_sft] Running official Halo scripts/training/sft.py ({run_name})...", flush=True)
    proc = subprocess.run(
        ["python", "/workspace/scripts/training/sft.py", yaml_path],
        cwd="/workspace",
        capture_output=False,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Halo SFT failed with exit code {proc.returncode}")

    # Resolve saved adapter directory (checkpoint-* subdir or root output_dir)
    if (Path(lora_out) / "adapter_model.safetensors").is_file():
        resolved_adapter = lora_out
    else:
        ckpts = sorted(
            Path(lora_out).glob("checkpoint-*"),
            key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
        )
        assert ckpts, f"No saved adapter checkpoint found under {lora_out}!"
        resolved_adapter = str(ckpts[-1])

    print(f"[halo_sft] Merging LoRA adapter {resolved_adapter} -> {merged_out} (bf16)...", flush=True)
    mproc = subprocess.run(
        [
            "python",
            "/workspace/scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            resolved_adapter,
            "--output_dir",
            merged_out,
            "--dtype",
            "bfloat16",
        ],
        cwd="/workspace",
        capture_output=False,
        text=True,
    )
    if mproc.returncode != 0:
        raise RuntimeError(f"merge_peft_adapters failed with exit code {mproc.returncode}")

    inkling_vol.commit()
    return {
        "run_name": run_name,
        "n_sft_rows": len(rows),
        "lora_out": lora_out,
        "merged_out": merged_out,
        "wall_s": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------------------
# Stage 4: Branched Mid-Trajectory Offline GRPO Rollouts from SFT Checkpoint
# ---------------------------------------------------------------------------

@app.function(
    image=vllm_image,
    gpu="B200",
    cpu=8,
    memory=65536,
    timeout=5400,
    volumes={"/mnt/inkling": inkling_vol},
)
def collect_grpo_groups(
    model_path: str,
    domain: str,
    task_start: int = 65,
    task_end: int = 110,
    concurrency: int = 8,
    suite_override: str = "",
    out_override: str = "",
    k_anchors: int = 3,
    k_branches: int = 6,
    max_points: int = 2,
    math_budget: int = 16384,
) -> Dict[str, Any]:
    sys.path.insert(0, "/app")
    from context_arms import run_episode
    from dev_tasks import MathPythonEnv
    from hindsight_surgeon import (
        extract_turn1_grpo_groups,
        run_branched_midtrajectory_groups,
    )
    from swesmith_tasks import RealRepoEnv

    inkling_vol.reload()
    _seed_compile_caches()

    suite_path = suite_override if suite_override else (TRAIN_CODE_SUITE if domain == "code" else TRAIN_MATH_SUITE)
    suite = json.loads(Path(suite_path).read_text(encoding="utf-8"))
    all_tasks = suite["tasks"]
    # For Math, prioritize harder problems (Problem #8..#15) first so mid-trajectory branching has high variance!
    if domain == "math" and suite_override:
        all_tasks = sorted(all_tasks, key=lambda t: (-int(t.get("problem_number", 0)), t["task_id"]))
    tasks = all_tasks[task_start:task_end]
    if not tasks:
        return {"domain": domain, "n_tasks": 0, "n_groups": 0, "wall_s": 0.0, "out_path": out_override}

    is_quantized = (Path(model_path) / "hf_quant_config.json").is_file()
    budget = 32768 if domain == "code" else math_budget
    max_turns = 25 if domain == "code" else 18

    print(f"[grpo_data:{domain}] Serving {model_path} (quant={is_quantized}, budget={budget}) for {len(tasks)} tasks...", flush=True)
    proc = _start_vllm(model_path, is_quantized_base=is_quantized, max_model_len=36864)
    t0 = time.time()

    def _make_env(t: Dict[str, Any]):
        return RealRepoEnv(t, repos_cache_dir=TRAIN_REPOS_DIR) if domain == "code" else MathPythonEnv(t)

    groups: List[Dict[str, Any]] = []
    rollouts_by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    try:
        work = [(t, 700 + k * 41) for t in tasks for k in range(k_anchors)]

        def _roll(item: Tuple[Dict[str, Any], int]) -> Dict[str, Any]:
            t, s = item
            return run_episode(
                task=t,
                arm="proactive_self_acting",
                budget_tokens=budget,
                base_url="http://127.0.0.1:8000",
                model="inkling-2-mini",
                seed=s,
                max_turns=max_turns,
                temperature=0.6,
                env_override=_make_env(t),
                return_trace=True,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [ex.submit(_roll, w) for w in work]
            done_n = 0
            for fut in concurrent.futures.as_completed(futs):
                try:
                    ep = fut.result()
                except Exception as exc:
                    print(f"[grpo_data:{domain}] anchor warn: {str(exc)[:140]}", flush=True)
                    done_n += 1
                    continue
                rollouts_by_task[ep["task_id"]].append(ep)
                done_n += 1
                if done_n % 20 == 0 or done_n == len(work):
                    p_cnt = sum(1 for v in rollouts_by_task.values() for e in v if e["passed"])
                    cmp_cnt = sum(1 for v in rollouts_by_task.values() for e in v if e["compact_calls"] > 0 or e["fork_calls"] > 0 or e["ledger_calls"] > 0)
                    print(
                        f"[grpo_data:{domain}] anchors {done_n}/{len(work)} | pass={p_cnt} | used_self_tools={cmp_cnt}",
                        flush=True,
                    )

        t1_groups = extract_turn1_grpo_groups(rollouts_by_task)
        groups.extend(t1_groups)
        print(f"[grpo_data:{domain}] Extracted {len(t1_groups)} Turn-1 groups; now branching mid-trajectory...", flush=True)

        # 2. Branch K=6 mid-trajectory decision groups per task (2 high-noise points/task on Code, 1 on Math!)
        task_map = {t["task_id"]: t for t in tasks}
        branch_inputs = []
        for tid, eps in rollouts_by_task.items():
            # Pick longest anchor trace with >= 4 turns
            anchor = max(eps, key=lambda e: len(e.get("trace", {}).get("turns", [])))
            if len(anchor.get("trace", {}).get("turns", [])) >= 4:
                branch_inputs.append((task_map[tid], anchor))

        def _branch(pair: Tuple[Dict[str, Any], Dict[str, Any]]) -> List[Dict[str, Any]]:
            t, anc = pair
            return run_branched_midtrajectory_groups(
                task=t,
                anchor_ep=anc,
                make_task_env=_make_env,
                base_url="http://127.0.0.1:8000",
                model="inkling-2-mini",
                budget_tokens=budget,
                k_branches=k_branches,
                max_points=max_points,
                seed=900,
            )

        mid_n = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            for gs in ex.map(_branch, branch_inputs):
                for g in gs:
                    groups.append(g)
                    mid_n += 1
        print(f"[grpo_data:{domain}] Extracted {mid_n} branched mid-trajectory groups!", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()

    out_path = out_override if out_override else (GRPO_CODE_JSONL if domain == "code" else GRPO_MATH_JSONL)
    with open(out_path, "w", encoding="utf-8") as f:
        for g in groups:
            f.write(json.dumps(g) + "\n")
    inkling_vol.commit()
    return {
        "domain": domain,
        "n_tasks": len(tasks),
        "n_groups": len(groups),
        "wall_s": round(time.time() - t0, 1),
        "out_path": out_path,
    }


# ---------------------------------------------------------------------------
# Stage 5: Official Halo Offline GRPO + Merge (1x B200, blackwell-1.3.0)
# ---------------------------------------------------------------------------

@app.function(
    image=halo_train_image,
    gpu="B200",
    cpu=8,
    memory=98304,
    timeout=3600,
    volumes={"/mnt/inkling": inkling_vol},
)
def train_halo_offline_grpo(
    base_ckpt: str = "/mnt/inkling/checkpoints/inkling2_sft_v1_merged",
    run_name: str = "inkling2_grpo_v1",
    lr: float = 2.0e-5,
    epochs: float = 1.0,
    kl_beta: float = 0.02,
    lora_r: int = 16,
    input_files: Optional[List[str]] = None,
    grad_accum: int = 4,
) -> Dict[str, Any]:
    inkling_vol.reload()
    t0 = time.time()

    groups = []
    srcs = input_files if input_files else [GRPO_CODE_JSONL, GRPO_MATH_JSONL]
    for p in srcs:
        if Path(p).is_file():
            for ln in Path(p).read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    groups.append(json.loads(ln))
    assert len(groups) >= 10, f"Too few Offline GRPO groups: {len(groups)}"
    rng = random.Random(42)
    rng.shuffle(groups)
    combined_path = f"/mnt/inkling/train_data/offline_{run_name}.jsonl"
    with open(combined_path, "w", encoding="utf-8") as f:
        for g in groups:
            f.write(json.dumps(g) + "\n")
    print(f"[halo_grpo] Combined {len(groups)} Offline GRPO groups from {len(srcs)} files -> {combined_path}", flush=True)

    lora_out = f"/mnt/inkling/checkpoints/{run_name}_lora"
    merged_out = f"/mnt/inkling/checkpoints/{run_name}_merged"
    yaml_path = f"/tmp/{run_name}.yaml"

    yaml_text = f"""\
model_name_or_path: {base_ckpt}
pad_token: "<|endoftext|>"
moe_balancing: none

use_peft: true
lora_r: {lora_r}
lora_alpha: {lora_r * 2}
lora_dropout: 0.0
lora_target_modules: '.*language_model\\.layers\\.\\d+\\.self_attn\\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\\.linear'

dataset:
- {combined_path}
tools_field: tools
reasoning_effort_field: reasoning_effort
test_size: 0.05

advantage_method: z_norm
loss_type: dapo
kl_beta: {kl_beta}
best_completion_emphasis: 1.35
min_log_prob: -3.0
initial_min_log_prob: -0.5
drop_degenerate_groups: true
use_chunked_grpo_logprobs: true

per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: {grad_accum}
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: true
learning_rate: {lr}
weight_decay: 0.01
lr_scheduler_type: cosine
warmup_steps: 5
num_train_epochs: {epochs}

max_prompt_length: 6144
max_completion_length: 2048

output_dir: {lora_out}
save_strategy: epoch
save_total_limit: 1
eval_strategy: epoch
logging_steps: 1
logging_first_step: true
report_to: none
"""
    Path(yaml_path).write_text(yaml_text, encoding="utf-8")
    print(f"[halo_grpo] Running official Halo scripts/training/grpo/offline.py ({run_name})...", flush=True)
    proc = subprocess.run(
        ["python", "/workspace/scripts/training/grpo/offline.py", yaml_path],
        cwd="/workspace",
        capture_output=False,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Halo Offline GRPO failed with exit code {proc.returncode}")

    if (Path(lora_out) / "adapter_model.safetensors").is_file():
        resolved_adapter = lora_out
    else:
        ckpts = sorted(
            Path(lora_out).glob("checkpoint-*"),
            key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
        )
        assert ckpts, f"No saved GRPO adapter checkpoint found under {lora_out}!"
        resolved_adapter = str(ckpts[-1])

    print(f"[halo_grpo] Streaming-merging LoRA adapter {resolved_adapter} -> {merged_out} (native NVFP4/MXFP8)...", flush=True)
    mproc = subprocess.run(
        [
            "python",
            "/workspace/scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            resolved_adapter,
            "--output_dir",
            merged_out,
            "--streaming",
        ],
        cwd="/workspace",
        capture_output=False,
        text=True,
    )
    if mproc.returncode != 0:
        raise RuntimeError(f"merge_peft_adapters failed with exit code {mproc.returncode}")

    inkling_vol.commit()
    return {
        "run_name": run_name,
        "n_groups": len(groups),
        "lora_out": lora_out,
        "merged_out": merged_out,
        "wall_s": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------------------
# Stage 6: Dev Evaluation (25 SWE-smith Dev Repos @ 32K + 15 Dev AIME x 5 avg@5)
# ---------------------------------------------------------------------------

@app.function(
    image=vllm_image,
    gpu="B200",
    cpu=8,
    memory=65536,
    timeout=3600,
    volumes={"/mnt/inkling": inkling_vol},
)
def eval_checkpoint_dev(
    model_path: str,
    tag: str,
    arm: str = "proactive_self_acting",
    code_budget: int = 32768,
    math_budget: int = 8192,
    concurrency: int = 10,
) -> Dict[str, Any]:
    """Evaluate a checkpoint on BOTH Disjoint Dev Code (25 SWE-smith repos @ 32K) AND
    Disjoint Dev Math (15 AIME 2018-2023 x 5 repeats = 75 episodes @ 8K, avg@5)."""
    sys.path.insert(0, "/app")
    from context_arms import run_episode
    from dev_tasks import MathPythonEnv
    from swesmith_tasks import RealRepoEnv

    inkling_vol.reload()
    _seed_compile_caches()

    code_tasks = json.loads(Path(DEV_CODE_SUITE).read_text(encoding="utf-8"))["tasks"]
    all_dev = json.loads(Path(DEV_ALL_SUITE).read_text(encoding="utf-8"))["tasks"]
    math_tasks = [t for t in all_dev if t["domain"] == "math"]

    is_quantized = (Path(model_path) / "hf_quant_config.json").is_file()
    print(f"[eval_dev:{tag}/{arm}] Serving {model_path} (quant={is_quantized}) for {len(code_tasks)} code + {len(math_tasks)}x5 math...", flush=True)
    proc = _start_vllm(model_path, is_quantized_base=is_quantized, max_model_len=36864)
    t0 = time.time()

    episodes: List[Dict[str, Any]] = []
    try:
        work = [(t, 42, "code") for t in code_tasks] + [
            (t, s, "math") for t in math_tasks for s in (101, 102, 103, 104, 105)
        ]

        def _ev(item: Tuple[Dict[str, Any], int, str]) -> Dict[str, Any]:
            t, s, dom = item
            env = RealRepoEnv(t, repos_cache_dir=DEV_REPOS_DIR) if dom == "code" else MathPythonEnv(t)
            return run_episode(
                task=t,
                arm=arm,
                budget_tokens=code_budget if dom == "code" else math_budget,
                base_url="http://127.0.0.1:8000",
                model="inkling-2-mini",
                seed=s,
                max_turns=25 if dom == "code" else 18,
                temperature=0.2 if dom == "code" else 0.4,
                env_override=env,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [ex.submit(_ev, w) for w in work]
            done_n = 0
            for fut in concurrent.futures.as_completed(futs):
                ep = fut.result()
                episodes.append(ep)
                done_n += 1
                if done_n % 15 == 0 or done_n == len(work):
                    cp = sum(1 for e in episodes if e["domain"] == "code" and e["passed"])
                    cn = sum(1 for e in episodes if e["domain"] == "code")
                    mp = sum(1 for e in episodes if e["domain"] == "math" and e["passed"])
                    mn = sum(1 for e in episodes if e["domain"] == "math")
                    print(
                        f"[eval_dev:{tag}/{arm}] {done_n}/{len(work)} | code={cp}/{cn} | math={mp}/{mn}",
                        flush=True,
                    )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()

    def _agg(sub: List[Dict[str, Any]], dom: str) -> Dict[str, Any]:
        n = max(1, len(sub))
        tot_pt = sum(e["total_prompt_tokens"] for e in sub)
        tot_lcp_ct = sum(e.get("total_lcp_cached_tokens", 0) for e in sub)
        tot_lcp_unc = sum(e.get("total_lcp_uncached_tokens", 0) for e in sub)
        peaks = [max((r["prompt_tok"] for r in e["event_log"]), default=0) for e in sub]
        fcs = [e["first_compact_usage_pct"] for e in sub if e["first_compact_usage_pct"] is not None]
        d: Dict[str, Any] = {
            "n": len(sub),
            "pass_count": sum(1 for e in sub if e["passed"]),
            "pass_rate": round(sum(1.0 for e in sub if e["passed"]) / n, 4),
            "mean_turns": round(sum(e["turns"] for e in sub) / n, 2),
            "med_peak_tok": int(statistics.median(peaks)) if peaks else 0,
            "lcp_hit": round(tot_lcp_ct / max(1, tot_pt), 4),
            "uncached_tok": round(tot_lcp_unc / n, 1),
            "cmp_pct": round(sum(1.0 for e in sub if e["compact_calls"] > 0) / n, 4),
            "med_1st_cmp_pct": round(statistics.median(fcs), 1) if fcs else None,
            "mean_fork": round(sum(e["fork_calls"] for e in sub) / n, 2),
            "mean_reopen": round(sum(e["reopen_calls"] for e in sub) / n, 2),
            "mean_ledger": round(sum(e["ledger_calls"] for e in sub) / n, 2),
            "mean_loops": round(sum(e["repeated_tool_calls"] for e in sub) / n, 2),
            "ovf_pct": round(sum(1.0 for e in sub if e["overflow_fail"]) / n, 4),
        }
        if dom == "math":
            by_s: Dict[int, List[float]] = defaultdict(list)
            for e in sub:
                by_s[e["seed"]].append(1.0 if e["passed"] else 0.0)
            accs = [sum(v) / len(v) for v in by_s.values()]
            d["avg5_mean"] = round(statistics.mean(accs), 4)
            d["avg5_std"] = round(statistics.stdev(accs), 4) if len(accs) > 1 else 0.0
        return d

    summary = {
        "tag": tag,
        "arm": arm,
        "model_path": model_path,
        "wall_s": round(time.time() - t0, 1),
        "code": _agg([e for e in episodes if e["domain"] == "code"], "code"),
        "math": _agg([e for e in episodes if e["domain"] == "math"], "math"),
    }
    out_vol = Path(f"/mnt/inkling/results/dev_{tag}_{arm}.json")
    out_vol.write_text(json.dumps({"summary": summary, "episodes": episodes}, indent=2), encoding="utf-8")
    inkling_vol.commit()
    return {"tag": f"dev_{tag}_{arm}", "summary": summary, "episodes": episodes}


@app.function(
    image=halo_train_image,
    cpu=8,
    memory=49152,
    timeout=1200,
    volumes={"/mnt/inkling": inkling_vol},
)
def streaming_merge_cpu(adapter_dir: str, output_dir: str) -> Dict[str, Any]:
    """Fold an attention LoRA into the native NVFP4/MXFP8 release checkpoint shard-by-shard on CPU!"""
    inkling_vol.reload()
    t0 = time.time()
    p = Path(adapter_dir)
    if not (p / "adapter_model.safetensors").is_file():
        ckpts = sorted(
            p.glob("checkpoint-*"),
            key=lambda x: int(x.name.split("-")[-1]) if x.name.split("-")[-1].isdigit() else -1,
        )
        assert ckpts, f"No adapter checkpoint under {adapter_dir}"
        adapter_dir = str(ckpts[-1])
    print(f"[streaming_merge] {adapter_dir} -> {output_dir}", flush=True)
    proc = subprocess.run(
        [
            "python",
            "/workspace/scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            adapter_dir,
            "--output_dir",
            output_dir,
            "--streaming",
        ],
        cwd="/workspace",
        capture_output=False,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"streaming merge failed ({proc.returncode})")
    inkling_vol.commit()
    return {
        "adapter_dir": adapter_dir,
        "output_dir": output_dir,
        "has_quant_cfg": (Path(output_dir) / "hf_quant_config.json").is_file(),
        "wall_s": round(time.time() - t0, 1),
    }


@app.function(
    image=halo_train_image,
    gpu="B200",
    cpu=8,
    memory=98304,
    timeout=3600,
    volumes={"/mnt/inkling": inkling_vol},
)
def train_halo_sft_decision_v2(
    run_name: str = "inkling2_sft_v2",
    lr: float = 1.0e-4,
    epochs: float = 2.0,
    lora_r: int = 16,
) -> Dict[str, Any]:
    """Decision-Turn Exact-Prefix Halo SFT (train_on_last_assistant_only=True):
    Slices our ALREADY-SAVED Kimi K3.1 Pro trajectories into single-decision rows where:
      - prefix messages[:-1] have reasoning_content stripped (100% bit-exact live vLLM inference parity!)
      - final assistant turn messages[-1] keeps authentic reasoning_content + surgical tool call
      - 100% of SFT gradient focuses on (a) proactive self-acting triggers, (b) post-compression
        continuation turns, and (c) balanced clean no-fold negatives (zero 97% gradient dilution!).
    Then streaming-merges directly into native 20 GB NVFP4/MXFP8 release format.
    """
    inkling_vol.reload()
    t0 = time.time()
    rng = random.Random(1337)
    self_tools = {"collapse_tail", "fork_subtask", "pin_ledger", "reopen_or_grep"}

    def _strip_reasoning(m: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in m.items() if k != "reasoning_content"}

    def _est_tok(msgs: List[Dict[str, Any]]) -> int:
        c = sum(len(str(m.get("content") or "")) + len(str(m.get("reasoning_content") or "")) + len(json.dumps(m.get("tool_calls") or "")) + 36 for m in msgs)
        return int(c / 3.2)

    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for dom, path in (("code", SFT_CODE_JSONL), ("math", SFT_MATH_JSONL)):
        if not Path(path).is_file():
            continue
        raw_rows = [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
        for r in raw_rows:
            msgs = r["messages"]
            tools_s = r["tools"]
            effort = r.get("reasoning_effort", "high")
            try:
                meta = json.loads(r.get("meta_tag", "{}"))
            except Exception:
                meta = {}
            is_nf = meta.get("kind") == "clean_nofold"

            just_compressed = False
            nf_candidates = []
            for idx, m in enumerate(msgs):
                role = m.get("role")
                txt = str(m.get("content") or "")
                if role in ("user", "tool") and any(
                    tok in txt for tok in ("[Collapsed Tail", "[Subtask Verdict", "[PINNED LEDGER]", "Collapsed Tail")
                ):
                    just_compressed = True
                if role != "assistant":
                    continue
                tcs = m.get("tool_calls") or []
                tnames = [tc["function"]["name"] for tc in tcs]
                prefix = [_strip_reasoning(pm) for pm in msgs[:idx]]
                row_msgs = prefix + [m]
                if _est_tok(row_msgs) > 7600:
                    just_compressed = False
                    continue

                hit_self = [tn for tn in tnames if tn in self_tools]
                if hit_self:
                    key = f"{dom}:{hit_self[0]}"
                    buckets[key].append({"messages": row_msgs, "tools": tools_s, "reasoning_effort": effort})
                    just_compressed = False
                elif just_compressed:
                    buckets[f"{dom}:post_compress_cont"].append(
                        {"messages": row_msgs, "tools": tools_s, "reasoning_effort": effort}
                    )
                    just_compressed = False
                elif (is_nf or any(t in ("edit_file", "submit_done", "submit_answer") for t in tnames)) and idx >= 2:
                    nf_candidates.append({"messages": row_msgs, "tools": tools_s, "reasoning_effort": effort})

            if nf_candidates:
                buckets[f"{dom}:clean_nofold"].append(rng.choice(nf_candidates))

    raw_counts = {k: len(v) for k, v in sorted(buckets.items())}
    print(f"[sft_v2] Extracted decision-turn buckets (raw): {json.dumps(raw_counts)}", flush=True)

    # Assemble balanced 50% Code / 50% Math decision-turn dataset!
    # Every Code self-acting trigger is super high-leverage -> upweight Code triggers 3x so Code matches Math volume!
    combined: List[Dict[str, Any]] = []
    for k, items in buckets.items():
        dom, kind = k.split(":", 1)
        if dom == "code":
            if kind in self_tools:
                combined.extend(items * 3)
            elif kind == "post_compress_cont":
                combined.extend(items * 2)
            else:
                # Cap code nofold cleanly
                rng.shuffle(items)
                combined.extend(items[:40])
        else:
            if kind in self_tools:
                combined.extend(items)
            elif kind == "post_compress_cont":
                rng.shuffle(items)
                combined.extend(items[:90])
            else:
                rng.shuffle(items)
                combined.extend(items[:55])

    assert len(combined) >= 40, f"Too few decision-turn rows: {len(combined)}"
    rng.shuffle(combined)
    sft_v2_jsonl = "/mnt/inkling/train_data/sft_decision_v2.jsonl"
    with open(sft_v2_jsonl, "w", encoding="utf-8") as f:
        for r in combined:
            f.write(json.dumps(r) + "\n")
    print(f"[sft_v2] Saved {len(combined)} balanced exact-prefix decision-turn rows -> {sft_v2_jsonl}", flush=True)

    lora_out = f"/mnt/inkling/checkpoints/{run_name}_lora"
    merged_out = f"/mnt/inkling/checkpoints/{run_name}_nvfp4"
    yaml_path = f"/tmp/{run_name}.yaml"

    yaml_text = f"""\
model_name_or_path: {BASE_MODEL_DIR}
pad_token: "<|endoftext|>"
moe_balancing: none

use_peft: true
lora_r: {lora_r}
lora_alpha: {lora_r * 2}
lora_dropout: 0.0
lora_target_modules: '.*language_model\\.layers\\.\\d+\\.self_attn\\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\\.linear'

dataset:
- {sft_v2_jsonl}
conversation_field: messages
tools_field: tools
reasoning_effort_field: reasoning_effort
assistant_message_template: "<|message_model|>"
train_on_completions_only: true
train_on_last_assistant_only: true
test_size: 0.05
dataset_num_proc: 8

packing: true
max_length: 8192
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: 4
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: true

learning_rate: {lr}
weight_decay: 0.01
lr_scheduler_type: cosine
warmup_steps: 6
num_train_epochs: {epochs}

output_dir: {lora_out}
save_strategy: epoch
save_total_limit: 1
eval_strategy: epoch
logging_steps: 1
report_to: none
"""
    Path(yaml_path).write_text(yaml_text, encoding="utf-8")
    print(f"[sft_v2] Running official Halo scripts/training/sft.py ({run_name}, last_assistant_only=True)...", flush=True)
    proc = subprocess.run(
        ["python", "/workspace/scripts/training/sft.py", yaml_path],
        cwd="/workspace",
        capture_output=False,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Halo SFT v2 failed with exit code {proc.returncode}")

    if (Path(lora_out) / "adapter_model.safetensors").is_file():
        resolved_adapter = lora_out
    else:
        ckpts = sorted(
            Path(lora_out).glob("checkpoint-*"),
            key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
        )
        assert ckpts, f"No saved adapter checkpoint found under {lora_out}!"
        resolved_adapter = str(ckpts[-1])

    print(f"[sft_v2] Streaming-merging LoRA adapter {resolved_adapter} -> {merged_out} (native NVFP4/MXFP8)...", flush=True)
    mproc = subprocess.run(
        [
            "python",
            "/workspace/scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            resolved_adapter,
            "--output_dir",
            merged_out,
            "--streaming",
        ],
        cwd="/workspace",
        capture_output=False,
        text=True,
    )
    if mproc.returncode != 0:
        raise RuntimeError(f"streaming merge failed with exit code {mproc.returncode}")

    inkling_vol.commit()
    return {
        "run_name": run_name,
        "raw_buckets": raw_counts,
        "n_decision_rows": len(combined),
        "lora_out": lora_out,
        "merged_out": merged_out,
        "wall_s": round(time.time() - t0, 1),
    }


@app.function(
    image=halo_train_image,
    gpu="B200",
    cpu=8,
    memory=98304,
    timeout=3600,
    volumes={"/mnt/inkling": inkling_vol},
)
def train_halo_sft_calibrated_v3(
    run_name: str = "inkling2_sft_v3",
    lr: float = 7.5e-5,
    epochs: float = 1.0,
    lora_r: int = 16,
) -> Dict[str, Any]:
    """Calibrated Decision-Turn SFT v3 (fixes BOTH SFT v2 failure modes directly):
      1. Turn-1 Discipline: NEVER train self-acting tools at Turn 1 (asst_idx == 0); INCLUDE all real
         Turn-1 task-tool actions (list_files / grep_repo / read_file / run_python) so Turn 1 never spams!
      2. Zero Ping-Pong Loops: NEVER train a self-acting tool immediately after another self-acting tool!
      3. Context-Gated Triggers: Only train collapse_tail / pin_ledger / fork_subtask AFTER real exploration
         (asst_idx >= 2 for Code, asst_idx >= 3 for Math) and balance 45% surgical triggers / 55% normal &
         post-compression task turns (vs 91% self-tool spam in SFT v2!).
      4. 1.0 epoch @ lr=7.5e-5 -> lands cleanly in the 35-60% proactive sweet spot for Offline GRPO!
    """
    inkling_vol.reload()
    t0 = time.time()
    rng = random.Random(2026)
    self_tools = {"collapse_tail", "fork_subtask", "pin_ledger", "reopen_or_grep"}

    def _strip_reasoning(m: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in m.items() if k != "reasoning_content"}

    def _est_tok(msgs: List[Dict[str, Any]]) -> int:
        c = sum(
            len(str(m.get("content") or ""))
            + len(str(m.get("reasoning_content") or ""))
            + len(json.dumps(m.get("tool_calls") or ""))
            + 36
            for m in msgs
        )
        return int(c / 3.2)

    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for dom, path in (("code", SFT_CODE_JSONL), ("math", SFT_MATH_JSONL)):
        if not Path(path).is_file():
            continue
        raw_rows = [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
        seen_turn1 = set()
        for r in raw_rows:
            msgs = r["messages"]
            tools_s = r["tools"]
            effort = r.get("reasoning_effort", "high")

            just_compressed = False
            prev_was_self = False
            asst_idx = -1
            normal_mid_cands = []

            for idx, m in enumerate(msgs):
                role = m.get("role")
                txt = str(m.get("content") or "")
                if role in ("user", "tool") and any(
                    tok in txt for tok in ("[Collapsed Tail", "[Subtask Verdict", "[PINNED LEDGER]", "Collapsed Tail")
                ):
                    just_compressed = True
                if role != "assistant":
                    continue
                asst_idx += 1
                tcs = m.get("tool_calls") or []
                tnames = [tc["function"]["name"] for tc in tcs]
                prefix = [_strip_reasoning(pm) for pm in msgs[:idx]]
                row_msgs = prefix + [m]
                if _est_tok(row_msgs) > 7600:
                    just_compressed = False
                    prev_was_self = any(tn in self_tools for tn in tnames)
                    continue

                hit_self = [tn for tn in tnames if tn in self_tools]
                if hit_self:
                    # STRICT CALIBRATION GATES:
                    # - NEVER Turn 1 (asst_idx == 0)
                    # - NEVER back-to-back self-tool ping-pong (prev_was_self)
                    # - Only after real multi-turn context (Code >= 2, Math >= 3)
                    min_asst = 2 if dom == "code" else 3
                    if asst_idx >= min_asst and not prev_was_self:
                        buckets[f"{dom}:self_{hit_self[0]}"].append(
                            {"messages": row_msgs, "tools": tools_s, "reasoning_effort": effort}
                        )
                    prev_was_self = True
                    just_compressed = False
                else:
                    if asst_idx == 0:
                        # Deduplicate Turn-1 prompt so we get crisp Turn-1 normal task-tool discipline!
                        t1_key = (dom, str(msgs[1].get("content", ""))[:120], tuple(tnames))
                        if t1_key not in seen_turn1:
                            seen_turn1.add(t1_key)
                            buckets[f"{dom}:turn1_normal"].append(
                                {"messages": row_msgs, "tools": tools_s, "reasoning_effort": effort}
                            )
                    elif just_compressed:
                        buckets[f"{dom}:post_compress_cont"].append(
                            {"messages": row_msgs, "tools": tools_s, "reasoning_effort": effort}
                        )
                    else:
                        normal_mid_cands.append(
                            {"messages": row_msgs, "tools": tools_s, "reasoning_effort": effort}
                        )
                    prev_was_self = False
                    just_compressed = False

            # Sample up to 2 normal mid-trajectory turns per episode ("keep working directly when clean!")
            if normal_mid_cands:
                rng.shuffle(normal_mid_cands)
                buckets[f"{dom}:mid_normal"].extend(normal_mid_cands[:2])

    raw_counts = {k: len(v) for k, v in sorted(buckets.items())}
    print(f"[sft_v3] Extracted calibrated buckets (raw): {json.dumps(raw_counts)}", flush=True)

    # Assemble strictly balanced dataset: ~40% surgical self-tools, ~60% Turn-1/mid-normal/post-compress task actions!
    combined: List[Dict[str, Any]] = []
    final_counts: Dict[str, int] = {}

    def _add(k: str, cap: int, mult: int = 1):
        items = list(buckets.get(k, []))
        rng.shuffle(items)
        chosen = items[:cap] * mult
        combined.extend(chosen)
        final_counts[k] = len(chosen)

    # Code (~50% of mix)
    _add("code:self_collapse_tail", 60, mult=2)
    _add("code:self_fork_subtask", 50, mult=2)
    _add("code:self_pin_ledger", 40, mult=2)
    _add("code:self_reopen_or_grep", 20, mult=2)
    _add("code:turn1_normal", 80, mult=2)
    _add("code:post_compress_cont", 95, mult=1)
    _add("code:mid_normal", 110, mult=1)

    # Math (~50% of mix) — tighter cap on self-tools since most Math solves in 2-4 turns!
    _add("math:self_collapse_tail", 65, mult=1)
    _add("math:self_fork_subtask", 30, mult=1)
    _add("math:self_pin_ledger", 45, mult=1)
    _add("math:self_reopen_or_grep", 10, mult=1)
    _add("math:turn1_normal", 110, mult=1)
    _add("math:post_compress_cont", 90, mult=1)
    _add("math:mid_normal", 120, mult=1)

    assert len(combined) >= 60, f"Too few SFT v3 rows: {len(combined)}"
    rng.shuffle(combined)
    sft_v3_jsonl = "/mnt/inkling/train_data/sft_calibrated_v3.jsonl"
    with open(sft_v3_jsonl, "w", encoding="utf-8") as f:
        for r in combined:
            f.write(json.dumps(r) + "\n")
    print(f"[sft_v3] Final calibrated counts ({len(combined)} rows): {json.dumps(final_counts)}", flush=True)

    lora_out = f"/mnt/inkling/checkpoints/{run_name}_lora"
    merged_out = f"/mnt/inkling/checkpoints/{run_name}_nvfp4"
    yaml_path = f"/tmp/{run_name}.yaml"

    yaml_text = f"""\
model_name_or_path: {BASE_MODEL_DIR}
pad_token: "<|endoftext|>"
moe_balancing: none

use_peft: true
lora_r: {lora_r}
lora_alpha: {lora_r * 2}
lora_dropout: 0.0
lora_target_modules: '.*language_model\\.layers\\.\\d+\\.self_attn\\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\\.linear'

dataset:
- {sft_v3_jsonl}
conversation_field: messages
tools_field: tools
reasoning_effort_field: reasoning_effort
assistant_message_template: "<|message_model|>"
train_on_completions_only: true
train_on_last_assistant_only: true
test_size: 0.05
dataset_num_proc: 8

packing: true
max_length: 8192
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: 4
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: true

learning_rate: {lr}
weight_decay: 0.01
lr_scheduler_type: cosine
warmup_steps: 6
num_train_epochs: {epochs}

output_dir: {lora_out}
save_strategy: epoch
save_total_limit: 1
eval_strategy: epoch
logging_steps: 1
report_to: none
"""
    Path(yaml_path).write_text(yaml_text, encoding="utf-8")
    print(f"[sft_v3] Running official Halo scripts/training/sft.py ({run_name}, 1ep calibrated)...", flush=True)
    proc = subprocess.run(
        ["python", "/workspace/scripts/training/sft.py", yaml_path],
        cwd="/workspace",
        capture_output=False,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Halo SFT v3 failed with exit code {proc.returncode}")

    if (Path(lora_out) / "adapter_model.safetensors").is_file():
        resolved_adapter = lora_out
    else:
        ckpts = sorted(
            Path(lora_out).glob("checkpoint-*"),
            key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
        )
        assert ckpts, f"No saved adapter checkpoint found under {lora_out}!"
        resolved_adapter = str(ckpts[-1])

    print(f"[sft_v3] Streaming-merging LoRA adapter {resolved_adapter} -> {merged_out} (native NVFP4/MXFP8)...", flush=True)
    mproc = subprocess.run(
        [
            "python",
            "/workspace/scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            resolved_adapter,
            "--output_dir",
            merged_out,
            "--streaming",
        ],
        cwd="/workspace",
        capture_output=False,
        text=True,
    )
    if mproc.returncode != 0:
        raise RuntimeError(f"streaming merge failed with exit code {mproc.returncode}")

    inkling_vol.commit()
    return {
        "run_name": run_name,
        "raw_buckets": raw_counts,
        "final_counts": final_counts,
        "n_rows": len(combined),
        "lora_out": lora_out,
        "merged_out": merged_out,
        "wall_s": round(time.time() - t0, 1),
    }


@app.local_entrypoint()
def main(
    mode: str = "prep_train",
    model_path: str = "/mnt/inkling/checkpoints/inkling2_sft_v3_nvfp4",
    tag: str = "sft_v3",
    force: bool = False,
):
    if mode == "train_sft_v3":
        res = train_halo_sft_calibrated_v3.remote(run_name="inkling2_sft_v3", lr=7.5e-5, epochs=1.0, lora_r=16)
        print(json.dumps(res, indent=2))
        return
    if mode == "train_sft_v2":
        res = train_halo_sft_decision_v2.remote(run_name="inkling2_sft_v2", lr=1.0e-4, epochs=2.0, lora_r=16)
        print(json.dumps(res, indent=2))
        return
    if mode == "merge_streaming":
        res = streaming_merge_cpu.remote(
            adapter_dir=f"/mnt/inkling/checkpoints/inkling2_{tag}_lora",
            output_dir=model_path,
        )
        print(json.dumps(res, indent=2))
        return
    if mode == "prep_train_v2":
        info = prep_train.remote(
            n_code=180,
            n_math=340,
            force=force,
            max_per_repo=45,
            suite_suffix="_v2",
            math_min_year=1983,
            math_min_pnum=7,
            math_max_pnum=15,
        )
        print(json.dumps(info, indent=2))
        return

    if mode == "build_grpo_v2_data":
        # 4 parallel B200s (<= 4/10 GPUs): 2 evenly split Code shards (0..45, 45..89) + 2 Hard Math shards @ 8K!
        code_v2 = "/mnt/inkling/train_data/train_code_tasks_v2.json"
        math_v2 = "/mnt/inkling/train_data/train_math_tasks_v2.json"
        configs = [
            (model_path, "code", 0, 45, 10, code_v2, "/mnt/inkling/train_data/grpo_v2_code_0.jsonl", 3, 6, 3, 8192),
            (model_path, "code", 45, 89, 10, code_v2, "/mnt/inkling/train_data/grpo_v2_code_1.jsonl", 3, 6, 3, 8192),
            (model_path, "math", 0, 170, 12, math_v2, "/mnt/inkling/train_data/grpo_v2_math_0.jsonl", 2, 6, 2, 8192),
            (model_path, "math", 170, 340, 12, math_v2, "/mnt/inkling/train_data/grpo_v2_math_1.jsonl", 2, 6, 2, 8192),
        ]
        results = list(collect_grpo_groups.starmap(configs))
        print(json.dumps(results, indent=2))
        (RESULTS_DIR / "grpo_v2_data_stats.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        return

    if mode == "train_grpo_v2":
        # Combine ALL 4 fresh GRPO v2 shards + our 76 verified GRPO v1 groups!
        srcs = [
            "/mnt/inkling/train_data/grpo_v2_code_0.jsonl",
            "/mnt/inkling/train_data/grpo_v2_code_1.jsonl",
            "/mnt/inkling/train_data/grpo_v2_math_0.jsonl",
            "/mnt/inkling/train_data/grpo_v2_math_1.jsonl",
            GRPO_CODE_JSONL,
            GRPO_MATH_JSONL,
        ]
        res = train_halo_offline_grpo.remote(
            base_ckpt=model_path,
            run_name="inkling2_grpo_v2",
            lr=2.5e-5,
            epochs=2.0,
            kl_beta=0.015,
            lora_r=32,
            input_files=srcs,
            grad_accum=8,
        )
        print(json.dumps(res, indent=2))
        return

    if mode == "prep_train":
        info = prep_train.remote(n_code=110, n_math=160, force=force)
        print(json.dumps(info, indent=2))
        return

    if mode == "build_sft_data":
        # 2 parallel B200s: Code (45 disjoint repos x 3, max_turns=25) + Math (100 pre-2018 AIME x 2)
        configs = [
            ("code", 0, 45, 3, 12),
            ("math", 0, 100, 2, 12),
        ]
        results = list(collect_and_surgery.starmap(configs))
        print(json.dumps(results, indent=2))
        (RESULTS_DIR / "sft_data_stats.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        return

    if mode == "train_sft":
        res = train_halo_sft.remote(run_name="inkling2_sft_v1", lr=6.0e-5, epochs=2.0, lora_r=16)
        print(json.dumps(res, indent=2))
        return

    if mode == "eval_dev":
        # Run BOTH `proactive_self_acting` AND the apples-to-apples `harness_auto` control in parallel!
        configs = [
            (model_path, tag, "proactive_self_acting", 32768, 8192, 10),
            (model_path, tag, "harness_auto", 32768, 8192, 10),
        ]
        results = list(eval_checkpoint_dev.starmap(configs))
        for r in results:
            (RESULTS_DIR / f"{r['tag']}.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
            print(json.dumps(r["summary"], indent=2))
        return

    if mode == "build_grpo_data":
        # 2 parallel B200s on FRESH disjoint tasks never seen in SFT (Code 45..71, Math 100..160)
        configs = [
            (model_path, "code", 45, 71, 8),
            (model_path, "math", 100, 160, 10),
        ]
        results = list(collect_grpo_groups.starmap(configs))
        print(json.dumps(results, indent=2))
        (RESULTS_DIR / "grpo_data_stats.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        return

    if mode == "train_grpo":
        res = train_halo_offline_grpo.remote(
            base_ckpt=model_path,
            run_name="inkling2_grpo_v1",
            lr=2.5e-5,
            epochs=2.0,
            kl_beta=0.02,
            lora_r=16,
        )
        print(json.dumps(res, indent=2))
        return

    raise ValueError(f"Unknown mode: {mode}")
