#!/usr/bin/env bash
set -euo pipefail

# One-command evaluator for base Inkling-2-Mini or our trained LoRA adapter.
# Usage:
#   bash projects/self_acting_inkling/eval_model.sh akhilaaa3/inkling2-mini-proactive proactive_self_acting
#   bash projects/self_acting_inkling/eval_model.sh thinkingmachines/Inkling-2-Mini harness_auto

MODEL_ID="${1:-akhilaaa3/inkling2-mini-proactive}"
ARM="${2:-proactive_self_acting}"
WORK_DIR="${HALO_SCRATCH:-/tmp/inkling_eval}"
mkdir -p "$WORK_DIR/data" "$WORK_DIR/repos" "$WORK_DIR/results"

# 1. Fetch public Disjoint Dev evaluation splits from HuggingFace
python3 - <<PY
from huggingface_hub import hf_hub_download
import shutil
for src, dst in [
    ("eval/dev_swesmith_25.json", "${WORK_DIR}/data/swesmith_dev30.json"),
    ("eval/dev_aime_2018_2023.json", "${WORK_DIR}/data/dev_suite.json"),
]:
    p = hf_hub_download("akhilaaa3/self-acting-context-inkling-data", src, repo_type="dataset")
    shutil.copy2(p, dst)
PY

# 2. Clone the 5 disjoint Dev SWE-smith repos
python3 - <<PY
import json, subprocess
from pathlib import Path
d = json.loads(Path("${WORK_DIR}/data/swesmith_dev30.json").read_text())
for t in d["tasks"]:
    mirror = Path("${WORK_DIR}/repos") / t["repo_slug"]
    if not (mirror / ".git").is_dir():
        subprocess.run(["git", "clone", "--depth", "1", f"https://github.com/{t['repo']}.git", str(mirror)], check=True)
PY

# 3. If MODEL_ID is our PEFT adapter, streaming-merge into native NVFP4 Inkling-2-Mini (~35s CPU)
SERVE_MODEL="$MODEL_ID"
if [ "$MODEL_ID" != "thinkingmachines/Inkling-2-Mini" ]; then
  SERVE_MODEL="${WORK_DIR}/merged_nvfp4"
  if [ ! -f "${SERVE_MODEL}/config.json" ]; then
    python3 -c "from huggingface_hub import snapshot_download; snapshot_download('${MODEL_ID}', local_dir='${WORK_DIR}/adapter')"
    python3 scripts/after_training/merge_peft_adapters.py \
      --adapter_dir "${WORK_DIR}/adapter" \
      --output_dir "${SERVE_MODEL}" \
      --streaming
  fi
fi

# 4. Launch vLLM server on 1x B200 (public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133)
VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
python3 -m vllm.entrypoints.openai.api_server \
  --model "$SERVE_MODEL" \
  --served-model-name inkling-2-mini \
  --host 127.0.0.1 --port 8000 \
  --tensor-parallel-size 1 --gpu-memory-utilization 0.90 \
  --dtype auto --quantization inkling2 --moe-backend triton \
  --max-model-len 36864 --max-num-seqs 32 \
  --enable-prefix-caching --enable-auto-tool-choice \
  --tool-call-parser inkling --reasoning-parser inkling \
  > "${WORK_DIR}/vllm.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

for i in $(seq 1 120); do
  curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1 && break
  sleep 3
done

# 5. Score Disjoint Dev (25 SWE-smith repos @ 32K + 15 AIME 2018-2023 x 5 seeds @ 8K)
python3 - <<PY
import concurrent.futures, json, sys, time
from pathlib import Path
sys.path.insert(0, "projects/self_acting_inkling")
from context_arms import run_episode
from dev_tasks import MathPythonEnv
from swesmith_tasks import RealRepoEnv
from verda_worker import _agg_metrics

t0 = time.time()
code_tasks = json.loads(Path("${WORK_DIR}/data/swesmith_dev30.json").read_text())["tasks"]
math_tasks = [t for t in json.loads(Path("${WORK_DIR}/data/dev_suite.json").read_text())["tasks"] if t["domain"] == "math"]
work = [(t, 42, "code") for t in code_tasks] + [(t, s, "math") for t in math_tasks for s in (101, 102, 103, 104, 105)]

def _ev(item):
    t, s, dom = item
    env = RealRepoEnv(t, repos_cache_dir="${WORK_DIR}/repos") if dom == "code" else MathPythonEnv(t)
    return run_episode(t, "${ARM}", 32768 if dom == "code" else 8192, "http://127.0.0.1:8000", "inkling-2-mini", seed=s, max_turns=25 if dom == "code" else 18, temperature=0.2 if dom == "code" else 0.4, env_override=env)

with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
    eps = list(ex.map(_ev, work))

summary = {
    "model": "${MODEL_ID}", "arm": "${ARM}", "wall_s": round(time.time() - t0, 1),
    "pooled_pass_rate": round(sum(1.0 for e in eps if e["passed"]) / len(eps) * 100.0, 2),
    "code": _agg_metrics([e for e in eps if e["domain"] == "code"]),
    "math": _agg_metrics([e for e in eps if e["domain"] == "math"], is_math=True),
}
out = Path("${WORK_DIR}/results/eval_${ARM}.json")
out.write_text(json.dumps({"summary": summary, "episodes": eps}, indent=2))
print(json.dumps(summary, indent=2))
PY
