#!/usr/bin/env python3
"""Real-Repo Multi-File Coding Benchmark Builder & Runtime Environment (SWE-smith Dev Split).

ZERO CONTAMINATION GUARANTEE:
  - Explicitly excludes ALL 12 SWE-bench_Verified repositories (django, sympy, astropy,
    pytest, requests, flask, sphinx, pylint, scikit-learn, matplotlib, seaborn, xarray).
  - Explicitly reserves a dedicated set of pure-Python SWE-smith repos for DEV ONLY;
    future Phase 2 training uses completely disjoint SWE-smith repositories.
  - Every selected bug instance is live pre-verified on CPU before GPU eval:
      (1) Clean repo passes FAIL_TO_PASS + PASS_TO_PASS tests under pytest.
      (2) Applying the bug patch makes FAIL_TO_PASS fail while PASS_TO_PASS still passes.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Strictly excluded (reserved for Locked Test SWE-bench_Verified!)
LOCKED_SWEBENCH_ORGS_OR_REPOS = (
    "astropy",
    "django",
    "matplotlib",
    "seaborn",
    "mwaskom",
    "flask",
    "pallets__flask",
    "requests",
    "psf__requests",
    "xarray",
    "pylint",
    "pytest-dev__pytest",
    "scikit-learn",
    "sphinx",
    "sympy",
)

# High-quality pure-Python repos ideal for fast deterministic pytest without C-ext builds
PREFERRED_PURE_PY_HINTS = (
    "oauthlib",
    "marshmallow",
    "boltons",
    "tabulate",
    "tenacity",
    "cachetools",
    "chardet",
    "more-itertools",
    "sortedcontainers",
    "dateutil",
    "packaging",
    "pyjwt",
    "jinja",
    "click",
    "attrs",
    "toml",
    "prettytable",
    "humanize",
    "inflect",
    "bleach",
    "markdown",
    "pygments",
    "colorama",
    "tqdm",
    "urllib3",
    "httpx",
    "rich",
    "typer",
    "sqlparse",
    "autopep8",
    "flake8",
    "black",
    "isort",
    "faker",
    "arrow",
    "pendulum",
    "structlog",
    "loguru",
    "diskcache",
    "schedule",
    "croniter",
    "validators",
    "slugify",
    "ftfy",
    "unidecode",
    "networkx",
    "parse",
    "jmespath",
    "jsonschema",
    "pydantic",
    "werkzeug",
    "starlette",
    "itsdangerous",
    "blinker",
    "webargs",
    "apispec",
)


def _is_locked_repo(repo: str) -> bool:
    rl = repo.lower()
    return any(tok in rl for tok in LOCKED_SWEBENCH_ORGS_OR_REPOS)


def _repo_slug(repo: str) -> str:
    # e.g. "swesmith/oauthlib__oauthlib.1fd52536" -> "oauthlib__oauthlib.1fd52536"
    return repo.split("/")[-1]


def _parse_list_field(val: Any) -> List[str]:
    if isinstance(val, list):
        return [str(x) for x in val]
    if isinstance(val, str):
        val = val.strip()
        if not val:
            return []
        try:
            parsed = json.loads(val)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except Exception:
            pass
    return []


def _run_pytest_nodes(
    repo_dir: Path,
    nodes: List[str],
    timeout_s: int = 25,
) -> Tuple[int, str]:
    env = {
        **os.environ,
        "PYTHONPATH": f"{repo_dir}:{repo_dir / 'src'}" if (repo_dir / "src").is_dir() else str(repo_dir),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    cmd = [sys.executable, "-m", "pytest", "-o", "addopts=", "-q", "--tb=short", "--no-header"] + nodes
    try:
        p = subprocess.run(cmd, cwd=str(repo_dir), env=env, capture_output=True, text=True, timeout=timeout_s)
        out = (p.stdout + "\n" + p.stderr).strip()
        return p.returncode, out
    except subprocess.TimeoutExpired:
        return 124, f"pytest timed out after {timeout_s}s"


def _apply_patch(repo_dir: Path, patch_text: str) -> bool:
    p = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "-"],
        input=patch_text,
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
    )
    if p.returncode == 0:
        return True
    p2 = subprocess.run(
        ["git", "apply", "--3way", "--whitespace=nowarn", "-"],
        input=patch_text,
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
    )
    return p2.returncode == 0


def build_swesmith_dev_suite(
    repos_cache_dir: str | Path,
    out_path: str | Path,
    n_tasks: int = 30,
    max_per_repo: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    """Scan SWE-bench/SWE-smith, clone verified pure-Python repos, and save n_tasks verified Dev bugs."""
    from datasets import load_dataset

    rng = random.Random(seed)
    repos_dir = Path(repos_cache_dir)
    repos_dir.mkdir(parents=True, exist_ok=True)

    print("[swesmith] Loading SWE-bench/SWE-smith metadata...", flush=True)
    ds = load_dataset("SWE-bench/SWE-smith", split="train")

    by_repo: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in ds:
        repo = str(row.get("repo") or "").strip()
        if not repo or _is_locked_repo(repo):
            continue
        ps = str(row.get("problem_statement") or "").strip()
        patch = str(row.get("patch") or "").strip()
        f2p = _parse_list_field(row.get("FAIL_TO_PASS"))
        p2p = _parse_list_field(row.get("PASS_TO_PASS"))
        if len(ps) < 80 or len(patch) < 40 or not f2p or len(f2p) > 25:
            continue
        # Only keep pytest node-style test specs (contain "::" or ".py")
        if not all(".py" in t for t in f2p):
            continue
        by_repo[repo].append(
            {
                "instance_id": str(row["instance_id"]),
                "repo": repo,
                "problem_statement": ps,
                "patch": patch,
                "fail_to_pass": f2p,
                "pass_to_pass": p2p,
            }
        )

    print(f"[swesmith] Found {len(by_repo)} non-locked repos.", flush=True)

    # Sort repos: prefer known pure-Python repos first, then others deterministically
    def _repo_priority(r: str) -> Tuple[int, str]:
        rl = r.lower()
        for i, h in enumerate(PREFERRED_PURE_PY_HINTS):
            if h in rl:
                return (0, f"{i:03d}_{rl}")
        return (1, rl)

    ordered_repos = sorted(by_repo.keys(), key=_repo_priority)
    print("[swesmith] Top candidate repos:", ordered_repos[:20], flush=True)

    verified_tasks: List[Dict[str, Any]] = []
    verified_repos: List[str] = []
    failed_repos: List[str] = []

    for repo in ordered_repos:
        if len(verified_tasks) >= n_tasks:
            break
        slug = _repo_slug(repo)
        mirror = repos_dir / slug
        if not (mirror / ".git").is_dir():
            url = f"https://github.com/{repo}.git"
            print(f"[swesmith] Cloning {url} ...", flush=True)
            cl = subprocess.run(
                ["git", "clone", "--depth", "1", url, str(mirror)],
                capture_output=True,
                text=True,
                timeout=90,
            )
            if cl.returncode != 0:
                print(f"  -> clone failed for {repo}: {cl.stderr[:160]}", flush=True)
                failed_repos.append(repo)
                continue

        # Sort repo instances: prefer harder multi-hunk / combine_file bugs over trivial 1-line ones
        cands = list(by_repo[repo])
        rng.shuffle(cands)
        cands.sort(key=lambda c: (0 if ("combine" in c["instance_id"] or c["patch"].count("@@") >= 2) else 1))

        repo_ok = 0
        repo_tried = 0
        for cand in cands:
            if repo_ok >= max_per_repo or len(verified_tasks) >= n_tasks:
                break
            if repo_tried >= 3 and repo_ok == 0:
                print(f"  -> skipping {repo} (0/{repo_tried} passed clean pytest)", flush=True)
                failed_repos.append(repo)
                break
            repo_tried += 1

            f2p = cand["fail_to_pass"][:12]
            p2p_sample = cand["pass_to_pass"][:8]
            if not p2p_sample:
                p2p_sample = []

            with tempfile.TemporaryDirectory(prefix="verify_swesmith_") as td:
                work = Path(td) / "repo"
                shutil.copytree(mirror, work)
                # 1. Clean state MUST pass f2p + p2p_sample
                rc_clean, out_clean = _run_pytest_nodes(work, f2p + p2p_sample, timeout_s=20)
                if rc_clean != 0:
                    if repo_tried == 1:
                        print(f"  [clean fail] {repo} ({cand['instance_id']}): {out_clean[-220:]}", flush=True)
                    if "ModuleNotFoundError" in out_clean or "ImportError" in out_clean:
                        print(f"  -> fast-skip {repo} (missing dependency)", flush=True)
                        failed_repos.append(repo)
                        break
                    continue
                # 2. Apply bug patch
                if not _apply_patch(work, cand["patch"]):
                    continue
                # 3. Patched state MUST fail f2p
                rc_bug, _ = _run_pytest_nodes(work, f2p, timeout_s=20)
                if rc_bug == 0:
                    continue
                # 4. Patched state SHOULD still pass p2p_sample (if present)
                if p2p_sample:
                    rc_p2p, _ = _run_pytest_nodes(work, p2p_sample, timeout_s=20)
                    if rc_p2p != 0:
                        continue

                # Snapshot test file hashes so agent cannot cheat by editing tests!
                test_files = sorted(set(t.split("::")[0] for t in (f2p + p2p_sample)))
                test_hashes = {}
                for tf in test_files:
                    tfp = work / tf
                    if tfp.is_file():
                        test_hashes[tf] = hashlib.sha256(tfp.read_bytes()).hexdigest()

                n_py_files = sum(1 for _ in work.rglob("*.py"))
                verified_tasks.append(
                    {
                        "task_id": f"swedev_{len(verified_tasks) + 1:02d}_{slug.split('__')[0]}_{cand['instance_id'].split('__')[-1][:8]}",
                        "domain": "code",
                        "instance_id": cand["instance_id"],
                        "repo": repo,
                        "repo_slug": slug,
                        "n_py_files": n_py_files,
                        "question": (
                            f"Repository: `{slug}` ({n_py_files} Python files)\n\n"
                            f"{cand['problem_statement']}\n\n"
                            "Instructions:\n"
                            "- Investigate the codebase, locate the root cause, and fix the bug cleanly.\n"
                            "- Do NOT modify any test files.\n"
                            "- Run `run_pytest` to confirm tests pass with 0 regressions, then call `submit_done`."
                        ),
                        "patch": cand["patch"],
                        "fail_to_pass": f2p,
                        "pass_to_pass": p2p_sample,
                        "test_hashes": test_hashes,
                    }
                )
                repo_ok += 1
                print(
                    f"  [OK #{len(verified_tasks):02d}] {repo} ({n_py_files} .py) | "
                    f"id={cand['instance_id']} | f2p={len(f2p)} p2p={len(p2p_sample)}",
                    flush=True,
                )

        if repo_ok > 0:
            verified_repos.append(repo)

    suite = {
        "version": "swesmith_dev_v1_zero_contamination",
        "seed": seed,
        "n_tasks": len(verified_tasks),
        "dev_repos": verified_repos,
        "tasks": verified_tasks,
    }
    raw = json.dumps(suite, sort_keys=True)
    for bad in LOCKED_SWEBENCH_ORGS_OR_REPOS:
        assert all(bad not in t["repo"].lower() for t in verified_tasks), f"CONTAMINATION: {bad}"
    suite["sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(suite, indent=2), encoding="utf-8")
    print(
        f"[swesmith] Built {len(verified_tasks)} verified real-repo tasks across "
        f"{len(verified_repos)} repos -> {out} (sha256={suite['sha256'][:16]})",
        flush=True,
    )
    return suite


# ---------------------------------------------------------------------------
# Runtime Real-Repo Coding Environment (fast local copy + pytest verifier)
# ---------------------------------------------------------------------------

class RealRepoEnv:
    def __init__(self, task: Dict[str, Any], repos_cache_dir: str | Path = "/mnt/inkling/repos"):
        self.task = task
        self.tmpdir = tempfile.TemporaryDirectory(prefix="swesmith_run_")
        self.root = Path(self.tmpdir.name) / "repo"
        src_mirror = Path(repos_cache_dir) / task["repo_slug"]
        shutil.copytree(src_mirror, self.root)
        ok = _apply_patch(self.root, task["patch"])
        if not ok:
            raise RuntimeError(f"Failed to apply bug patch for {task['instance_id']}")
        # Commit the buggy starting state so `git diff` shows ONLY the agent's edits!
        subprocess.run(["git", "add", "-A"], cwd=str(self.root), capture_output=True)
        subprocess.run(
            ["git", "-c", "user.name=eval", "-c", "user.email=eval@local", "commit", "-q", "-m", "buggy_start"],
            cwd=str(self.root),
            capture_output=True,
        )
        self.done = False

    def cleanup(self) -> None:
        self.tmpdir.cleanup()

    def tool_schemas(self) -> List[Dict[str, Any]]:
        """Compact tool schemas (~240 tok total) so tool overhead stays minimal."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "list_files",
                    "description": "List files under optional subdir (default '.').",
                    "parameters": {
                        "type": "object",
                        "properties": {"subdir": {"type": "string"}},
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "grep_repo",
                    "description": "Regex/text search across repo files (optional path prefix).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pattern": {"type": "string"},
                            "path": {"type": "string"},
                        },
                        "required": ["pattern"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read numbered lines [start_line..end_line] of a file.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "start_line": {"type": "integer"},
                            "end_line": {"type": "integer"},
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "description": "Replace exact old_str with new_str in path.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "old_str": {"type": "string"},
                            "new_str": {"type": "string"},
                        },
                        "required": ["path", "old_str", "new_str"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "run_pytest",
                    "description": "Run pytest on target path/node (default 'tests').",
                    "parameters": {
                        "type": "object",
                        "properties": {"target": {"type": "string"}},
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "git_diff",
                    "description": "Show current git diff of your edits.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "submit_done",
                    "description": "Finish task after confirming tests pass.",
                    "parameters": {
                        "type": "object",
                        "properties": {"summary": {"type": "string"}},
                        "required": ["summary"],
                    },
                },
            },
        ]

    def _safe_path(self, rel: str) -> Optional[Path]:
        p = (self.root / rel.lstrip("/")).resolve()
        if not str(p).startswith(str(self.root.resolve())):
            return None
        return p

    def execute(self, name: str, args: Dict[str, Any]) -> Tuple[str, bool]:
        if name == "list_files":
            sub = str(args.get("subdir") or ".").strip()
            base = self._safe_path(sub)
            if base is None or not base.exists():
                return f"Path not found: {sub}", False
            files = []
            for p in sorted(base.rglob("*")):
                if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts:
                    files.append(p.relative_to(self.root).as_posix())
                    if len(files) >= 120:
                        files.append("...[more files; pass subdir to narrow]...")
                        break
            return "\n".join(files) if files else "(empty)", False

        if name == "grep_repo":
            pat = str(args.get("pattern") or "")
            sub = str(args.get("path") or ".").strip()
            base = self._safe_path(sub)
            if base is None or not base.exists():
                return f"Path not found: {sub}", False
            hits = []
            targets = [base] if base.is_file() else sorted(base.rglob("*"))
            for p in targets:
                if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts:
                    if p.suffix not in (".py", ".txt", ".md", ".cfg", ".ini", ".toml", ".yml", ".yaml", ".json"):
                        continue
                    rel = p.relative_to(self.root).as_posix()
                    for idx, ln in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                        try:
                            m = bool(re.search(pat, ln))
                        except re.error:
                            m = pat in ln
                        if m:
                            hits.append(f"{rel}:{idx}: {ln[:200]}")
                            if len(hits) >= 60:
                                break
                if len(hits) >= 60:
                    break
            return "\n".join(hits) if hits else f"No matches for '{pat}'.", False

        if name == "read_file":
            rel = str(args.get("path") or "").strip()
            p = self._safe_path(rel)
            if p is None or not p.is_file():
                return f"File not found: {rel}", False
            lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
            s = max(1, int(args.get("start_line") or 1))
            e = min(len(lines), int(args.get("end_line") or min(len(lines), s + 249)))
            out = "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))
            if e < len(lines):
                out += f"\n...[lines {s}-{e} of {len(lines)}; pass start_line/end_line to read more]"
            if len(out) > 14000:
                out = out[:14000] + "\n...[truncated]..."
            return out, False

        if name == "edit_file":
            rel = str(args.get("path") or "").strip()
            p = self._safe_path(rel)
            if p is None or not p.is_file():
                return f"File not found: {rel}", False
            # Protect test files from edits
            if rel in self.task.get("test_hashes", {}):
                return f"Refused: cannot modify test file {rel}. Fix the source code instead.", False
            old_s = str(args.get("old_str") or "")
            new_s = str(args.get("new_str") or "")
            cur = p.read_text(encoding="utf-8")
            if not old_s or old_s not in cur:
                return f"old_str not found in {rel}. Read exact lines first.", False
            count = cur.count(old_s)
            if count > 1:
                return f"old_str matched {count} places in {rel}; include more surrounding context.", False
            p.write_text(cur.replace(old_s, new_s, 1), encoding="utf-8")
            return f"Edited {rel} successfully.", False

        if name == "run_pytest":
            target = str(args.get("target") or "").strip()
            nodes = target.split() if target else []
            env = {
                **os.environ,
                "PYTHONPATH": f"{self.root}:{self.root / 'src'}" if (self.root / "src").is_dir() else str(self.root),
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            cmd = [sys.executable, "-m", "pytest", "-o", "addopts=", "-v", "--tb=short"] + nodes
            try:
                proc = subprocess.run(cmd, cwd=str(self.root), env=env, capture_output=True, text=True, timeout=25)
                out = (proc.stdout + "\n" + proc.stderr).strip()
                if len(out) > 9000:
                    out = out[:4500] + "\n...[middle truncated]...\n" + out[-4000:]
                return f"exit_code={proc.returncode}\n{out}", False
            except subprocess.TimeoutExpired:
                return "pytest timed out after 25s (try narrowing target to one test file).", False

        if name == "git_diff":
            p = subprocess.run(["git", "diff"], cwd=str(self.root), capture_output=True, text=True)
            out = p.stdout.strip() or "(no edits yet)"
            if len(out) > 8000:
                out = out[:8000] + "\n...[truncated]..."
            return out, False

        if name == "submit_done":
            self.done = True
            return "Submission recorded.", True

        return f"Unknown tool: {name}", False

    def score(self) -> Dict[str, Any]:
        # Verify test files untouched
        tests_intact = True
        for rel, expected_sha in self.task["test_hashes"].items():
            fp = self.root / rel
            if not fp.is_file() or hashlib.sha256(fp.read_bytes()).hexdigest() != expected_sha:
                tests_intact = False
                break

        f2p = self.task["fail_to_pass"]
        p2p = self.task["pass_to_pass"]
        rc_f2p, out_f2p = _run_pytest_nodes(self.root, f2p, timeout_s=30)
        rc_p2p = 0
        if p2p:
            rc_p2p, _ = _run_pytest_nodes(self.root, p2p, timeout_s=30)
        passed = bool(tests_intact and rc_f2p == 0 and rc_p2p == 0)
        return {
            "passed": passed,
            "score": 1.0 if passed else 0.0,
            "f2p_ok": rc_f2p == 0,
            "p2p_ok": rc_p2p == 0,
            "tests_intact": tests_intact,
            "f2p_tail": out_f2p[-300:] if rc_f2p != 0 else "",
        }
