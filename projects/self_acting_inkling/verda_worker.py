#!/usr/bin/env python3
"""High-Speed Multi-GPU Driver for Verda 8x B200 (Zero Modal Dependency).

Modes:
  - prep_repos         : Parallel git clone of all 14 train + 5 dev SWE-smith repos onto /mnt/inkling
  - prep_locked_test   : Parallel CPU build of untouched Locked Test Suite
                         (SWE-bench_Verified + BigCodeBench-Hard + AIME 2025/2026 + QASPER OOD)
  - grpo_collect       : Run one shard of on-policy GRPO v2 group collection against a local vLLM port
  - eval_dev           : Run Disjoint Dev eval (25 Code @ 32K + 15x5 Math @ 8K) against a local vLLM port
  - eval_locked        : Run Locked Test eval (optional shard_idx/num_shards) against a local vLLM port
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from context_arms import run_episode
from dev_tasks import MathPythonEnv, extract_aime_int
from hindsight_surgeon import extract_turn1_grpo_groups, run_branched_midtrajectory_groups
from swesmith_tasks import RealRepoEnv

# Import Locked Test envs directly from modal_eval_locked_test (pure Python classes, no Modal call needed)
LOCKED_REPOS_DIR = "/mnt/inkling/locked_test/repos"
LOCKED_SUITE_PATH = "/mnt/inkling/locked_test/locked_test_suite_v1.json"


def _run_pytest_swebench(work: Path, nodes: List[str], timeout_s: int = 25) -> Tuple[int, str]:
    env = {
        **os.environ,
        "PYTHONPATH": f"{work}:{work / 'src'}" if (work / "src").is_dir() else str(work),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    cmd = [sys.executable, "-m", "pytest", "-o", "addopts=", "-q", "--tb=short", "--no-header"] + nodes
    try:
        p = subprocess.run(cmd, cwd=str(work), env=env, capture_output=True, text=True, timeout=timeout_s)
        return p.returncode, (p.stdout + "\n" + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return 124, f"pytest timed out after {timeout_s}s"


def _git_apply(work: Path, patch_text: str) -> bool:
    if not patch_text.strip():
        return True
    p = subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], input=patch_text, cwd=str(work), capture_output=True, text=True)
    if p.returncode == 0:
        return True
    p2 = subprocess.run(["git", "apply", "--3way", "--whitespace=nowarn", "-"], input=patch_text, cwd=str(work), capture_output=True, text=True)
    return p2.returncode == 0


class SWEBenchVerifiedEnv:
    def __init__(self, task: Dict[str, Any], repos_cache_dir: str = LOCKED_REPOS_DIR):
        self.task = task
        self.tmpdir = Path(tempfile.mkdtemp(prefix="sweb_v_"))
        self.work = self.tmpdir / "repo"
        mirror = Path(repos_cache_dir) / task["repo_slug"]
        shutil.copytree(mirror, self.work)
        subprocess.run(["git", "checkout", "-f", task["base_commit"]], cwd=str(self.work), capture_output=True, check=True)
        subprocess.run(["git", "clean", "-fdx"], cwd=str(self.work), capture_output=True)
        assert _git_apply(self.work, task["test_patch"]), f"test_patch failed for {task['instance_id']}"
        self.submitted_summary = ""
        self.test_files = set(task.get("test_files", []))

    def cleanup(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def tool_schemas(self) -> List[Dict[str, Any]]:
        return [
            {"type": "function", "function": {"name": "list_files", "description": "List repository files (optional subpath).", "parameters": {"type": "object", "properties": {"subdir": {"type": "string"}}}}},
            {"type": "function", "function": {"name": "grep_repo", "description": "Regex grep across repo files.", "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}}, "required": ["pattern"]}}},
            {"type": "function", "function": {"name": "read_file", "description": "Read numbered lines from a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}}, "required": ["path"]}}},
            {"type": "function", "function": {"name": "edit_file", "description": "Replace unique old_str with new_str (never edit tests).", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old_str": {"type": "string"}, "new_str": {"type": "string"}}, "required": ["path", "old_str", "new_str"]}}},
            {"type": "function", "function": {"name": "run_pytest", "description": "Run pytest on target tests (defaults to issue tests).", "parameters": {"type": "object", "properties": {"target": {"type": "string"}}}}},
            {"type": "function", "function": {"name": "submit_done", "description": "Submit fix after confirming tests pass.", "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}}},
        ]

    def _safe_path(self, rel: str) -> Optional[Path]:
        p = (self.work / rel.lstrip("/")).resolve()
        try:
            p.relative_to(self.work.resolve())
            return p
        except ValueError:
            return None

    def execute(self, name: str, args: Dict[str, Any]) -> Tuple[str, bool]:
        if name == "list_files":
            sub = str(args.get("subdir") or "").strip()
            base = self._safe_path(sub) if sub else self.work
            if not base or not base.exists():
                return f"Path not found: {sub}", False
            files = [str(fp.relative_to(self.work)) for fp in sorted(base.rglob("*.py")) if ".git" not in fp.parts][:220]
            return "\n".join(files) if files else "(no .py files)", False
        if name == "grep_repo":
            pat = str(args.get("pattern") or "")
            sub = str(args.get("path") or "").strip()
            base = self._safe_path(sub) if sub else self.work
            if not base or not base.exists():
                return f"Path not found: {sub}", False
            try:
                rx = re.compile(pat)
            except re.error as e:
                return f"Invalid regex: {e}", False
            hits = []
            targets = [base] if base.is_file() else sorted(base.rglob("*.py"))
            for fp in targets:
                if ".git" in fp.parts or not fp.is_file():
                    continue
                rel = str(fp.relative_to(self.work))
                try:
                    for i, ln in enumerate(fp.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                        if rx.search(ln):
                            hits.append(f"{rel}:{i}: {ln[:180]}")
                            if len(hits) >= 80:
                                return "\n".join(hits) + "\n...[truncated at 80 hits]", False
                except Exception:
                    continue
            return "\n".join(hits) if hits else f"No matches for `{pat}`.", False
        if name == "read_file":
            rel = str(args.get("path") or "")
            fp = self._safe_path(rel)
            if not fp or not fp.is_file():
                return f"File not found: {rel}", False
            lines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
            s = max(1, int(args.get("start_line") or 1))
            e = min(len(lines), int(args.get("end_line") or (s + 179)))
            return f"File: {rel} (lines {s}-{e} of {len(lines)})\n" + "\n".join(f"{i:4d}: {lines[i-1]}" for i in range(s, e + 1)), False
        if name == "edit_file":
            rel = str(args.get("path") or "").lstrip("/")
            if rel in self.test_files or rel.startswith("tests/") or "/tests/" in rel or os.path.basename(rel).startswith("test_"):
                return f"ERROR: Modifying test file `{rel}` is forbidden.", False
            fp = self._safe_path(rel)
            if not fp or not fp.is_file():
                return f"File not found: {rel}", False
            old_s = str(args.get("old_str") or "")
            new_s = str(args.get("new_str") or "")
            txt = fp.read_text(encoding="utf-8")
            cnt = txt.count(old_s)
            if cnt == 0:
                return f"ERROR: `old_str` not found in `{rel}`.", False
            if cnt > 1:
                return f"ERROR: `old_str` matched {cnt} places in `{rel}`.", False
            fp.write_text(txt.replace(old_s, new_s, 1), encoding="utf-8")
            return f"Edited `{rel}` cleanly.", False
        if name == "run_pytest":
            tgt = str(args.get("target") or "").strip()
            nodes = [tgt] if tgt else list(self.task["fail_to_pass"])
            rc, out = _run_pytest_swebench(self.work, nodes, timeout_s=25)
            return f"exit_code={rc}\n{out[:5500]}", False
        if name == "submit_done":
            self.submitted_summary = str(args.get("summary") or "")
            return "Submission recorded.", True
        return f"Unknown tool: {name}", False

    def score(self) -> Dict[str, Any]:
        for tf, h in self.task.get("test_hashes", {}).items():
            fp = self.work / tf
            if not fp.is_file() or hashlib.sha256(fp.read_bytes()).hexdigest() != h:
                return {"passed": False, "score": 0.0, "reason": f"modified_test:{tf}"}
        rc_f2p, out_f2p = _run_pytest_swebench(self.work, self.task["fail_to_pass"], timeout_s=30)
        if rc_f2p != 0:
            return {"passed": False, "score": 0.0, "reason": "f2p_failed", "out": out_f2p[-400:]}
        p2p = self.task.get("pass_to_pass") or []
        if p2p:
            rc_p2p, out_p2p = _run_pytest_swebench(self.work, p2p, timeout_s=30)
            if rc_p2p != 0:
                return {"passed": False, "score": 0.0, "reason": "p2p_regression", "out": out_p2p[-400:]}
        return {"passed": True, "score": 1.0, "reason": "all_tests_passed"}


class BigCodeBenchIterEnv:
    def __init__(self, task: Dict[str, Any]):
        self.task = task
        self.tmpdir = Path(tempfile.mkdtemp(prefix="bcb_"))
        self.sol_path = self.tmpdir / "solution.py"
        self.test_path = self.tmpdir / "test_solution.py"
        self.sol_path.write_text("# Write solution here\n", encoding="utf-8")
        self.test_path.write_text(
            "import unittest\nfrom solution import *\n\n" + task["test_code"] + "\n\nif __name__ == '__main__':\n    unittest.main(verbosity=2)\n",
            encoding="utf-8",
        )

    def cleanup(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def tool_schemas(self) -> List[Dict[str, Any]]:
        return [
            {"type": "function", "function": {"name": "write_solution", "description": "Write complete Python code to solution.py.", "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}},
            {"type": "function", "function": {"name": "run_python", "description": "Run custom Python snippet with solution.py importable.", "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}},
            {"type": "function", "function": {"name": "run_tests", "description": "Run unit test suite against solution.py.", "parameters": {"type": "object", "properties": {}}}},
            {"type": "function", "function": {"name": "submit_done", "description": "Submit your final solution.py.", "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}}},
        ]

    def _exec_unittest(self, timeout_s: int = 18) -> Tuple[int, str]:
        env = {**os.environ, "PYTHONPATH": str(self.tmpdir), "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            p = subprocess.run([sys.executable, str(self.test_path)], cwd=str(self.tmpdir), env=env, capture_output=True, text=True, timeout=timeout_s)
            return p.returncode, (p.stdout + "\n" + p.stderr).strip()
        except subprocess.TimeoutExpired:
            return 124, f"tests timed out after {timeout_s}s"

    def execute(self, name: str, args: Dict[str, Any]) -> Tuple[str, bool]:
        if name == "write_solution":
            code = str(args.get("code") or "")
            self.sol_path.write_text(code, encoding="utf-8")
            return f"Wrote {len(code.splitlines())} lines to solution.py.", False
        if name == "run_python":
            code = str(args.get("code") or "")
            env = {**os.environ, "PYTHONPATH": str(self.tmpdir), "MPLBACKEND": "Agg"}
            try:
                p = subprocess.run([sys.executable, "-c", code], cwd=str(self.tmpdir), env=env, capture_output=True, text=True, timeout=15)
                return f"exit_code={p.returncode}\n{(p.stdout + chr(10) + p.stderr).strip()[:4500]}", False
            except subprocess.TimeoutExpired:
                return "exit_code=124\nTimed out after 15s", False
        if name == "run_tests":
            rc, out = self._exec_unittest(timeout_s=18)
            return f"exit_code={rc}\n{out[:4500]}", False
        if name == "submit_done":
            return "Solution submitted.", True
        return f"Unknown tool: {name}", False

    def score(self) -> Dict[str, Any]:
        rc, out = self._exec_unittest(timeout_s=20)
        return {"passed": rc == 0, "score": 1.0 if rc == 0 else 0.0, "out": out[-300:]}


class QasperPaperEnv:
    def __init__(self, task: Dict[str, Any]):
        self.task = task
        self.sections: List[Dict[str, str]] = task["sections"]
        self.submitted_answer = ""

    def tool_schemas(self) -> List[Dict[str, Any]]:
        return [
            {"type": "function", "function": {"name": "list_sections", "description": "List paper section IDs and titles.", "parameters": {"type": "object", "properties": {}}}},
            {"type": "function", "function": {"name": "search_paper", "description": "Keyword search across paper sections.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
            {"type": "function", "function": {"name": "read_section", "description": "Read full text of a section by integer section_id.", "parameters": {"type": "object", "properties": {"section_id": {"type": "integer"}}, "required": ["section_id"]}}},
            {"type": "function", "function": {"name": "submit_answer", "description": "Submit concise exact answer (or 'UNANSWERABLE').", "parameters": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}}},
        ]

    def execute(self, name: str, args: Dict[str, Any]) -> Tuple[str, bool]:
        if name == "list_sections":
            return "\n".join(f"[{i}] {s['title']} ({len(s['text'])} chars)" for i, s in enumerate(self.sections)), False
        if name == "search_paper":
            q = str(args.get("query") or "").lower().strip()
            toks = [w for w in re.findall(r"[a-z0-9]+", q) if len(w) >= 3]
            scored = []
            for i, s in enumerate(self.sections):
                tl = (s["title"] + " " + s["text"]).lower()
                sc = sum(tl.count(w) for w in toks) if toks else (1 if q in tl else 0)
                if sc > 0:
                    pos = tl.find(toks[0]) if toks else tl.find(q)
                    snip = s["text"][max(0, pos - 80) : pos + 220].replace("\n", " ")
                    scored.append((sc, i, s["title"], snip))
            scored.sort(reverse=True)
            return "\n".join(f"[{i}] {tit} (score={sc}): ...{sn}..." for sc, i, tit, sn in scored[:8]) if scored else f"No hits for '{q}'.", False
        if name == "read_section":
            m = re.search(r"-?\d+", str(args.get("section_id", -1)))
            sid = int(m.group(0)) if m else -1
            if 0 <= sid < len(self.sections):
                s = self.sections[sid]
                return f"=== Section [{sid}]: {s['title']} ===\n{s['text'][:7000]}", False
            return f"Invalid section_id {sid}", False
        if name == "submit_answer":
            self.submitted_answer = str(args.get("answer") or "").strip()
            return "Answer recorded.", True
        return f"Unknown tool: {name}", False

    def score(self) -> Dict[str, Any]:
        from collections import Counter
        pred = self.submitted_answer.strip()
        golds: List[str] = self.task["gold_answers"]
        def _norm(s: str) -> List[str]:
            return [w for w in re.sub(r"[^a-z0-9\s]", " ", s.lower()).split() if w not in ("a", "an", "the")]
        def _f1(p: str, g: str) -> float:
            pt, gt = _norm(p), _norm(g)
            if not pt and not gt: return 1.0
            if not pt or not gt: return 0.0
            c = sum((Counter(pt) & Counter(gt)).values())
            if c == 0: return 0.0
            return 2 * (c / len(pt)) * (c / len(gt)) / (c / len(pt) + c / len(gt))
        best = max((_f1(pred, g) for g in golds), default=0.0)
        return {"passed": best >= 0.50, "score": round(best, 4), "pred": pred[:200], "golds": golds[:3]}


def cmd_prep_repos() -> None:
    jobs = []
    for sp, dst in [
        ("/mnt/inkling/data/swesmith_dev30.json", "/mnt/inkling/repos"),
        ("/mnt/inkling/train_data/train_code_tasks_v2.json", "/mnt/inkling/repos_train"),
    ]:
        os.makedirs(dst, exist_ok=True)
        d = json.loads(Path(sp).read_text())
        seen = set()
        for t in d["tasks"]:
            slug = t["repo_slug"]
            if slug in seen:
                continue
            seen.add(slug)
            jobs.append((t["repo"], Path(dst) / slug))

    def _cl(item):
        repo, mirror = item
        if (mirror / ".git").is_dir():
            return f"cached {repo}"
        p = subprocess.run(["git", "clone", "--depth", "1", f"https://github.com/{repo}.git", str(mirror)], capture_output=True, text=True, timeout=180)
        return f"cloned {repo} rc={p.returncode}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for res in ex.map(_cl, jobs):
            print(f"[prep_repos] {res}", flush=True)


def cmd_prep_locked_test(n_sweb: int = 24, n_bcb: int = 40, n_qasper: int = 30) -> None:
    from datasets import load_dataset
    os.makedirs(LOCKED_REPOS_DIR, exist_ok=True)
    Path(LOCKED_SUITE_PATH).parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(2026)

    # 1. Pure-Python SWE-bench_Verified (parallel per repo!)
    print("[locked] Loading SWE-bench/SWE-bench_Verified...", flush=True)
    sweb_ds = load_dataset("SWE-bench/SWE-bench_Verified", split="test")
    pure_repos = ["pallets/flask", "psf/requests", "pytest-dev/pytest", "pylint-dev/pylint", "sympy/sympy", "sphinx-doc/sphinx", "mwaskom/seaborn"]
    by_repo: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in sweb_ds:
        r = str(row["repo"])
        if r in pure_repos:
            by_repo[r].append(dict(row))

    def _prep_sweb_repo(repo: str) -> List[Dict[str, Any]]:
        slug = repo.replace("/", "__")
        mirror = Path(LOCKED_REPOS_DIR) / slug
        if not (mirror / ".git").is_dir():
            cl = subprocess.run(["git", "clone", f"https://github.com/{repo}.git", str(mirror)], capture_output=True, text=True, timeout=240)
            if cl.returncode != 0:
                return []
        lrng = random.Random(2026 + sum(ord(x) for x in repo))
        cands = list(by_repo[repo])
        lrng.shuffle(cands)
        out = []
        with tempfile.TemporaryDirectory(prefix="vsweb_") as td:
            work = Path(td) / "repo"
            shutil.copytree(mirror, work)
            for c in cands[:30]:
                if len(out) >= 6:
                    break
                f2p = json.loads(c["FAIL_TO_PASS"]) if isinstance(c["FAIL_TO_PASS"], str) else list(c["FAIL_TO_PASS"])
                p2p = json.loads(c["PASS_TO_PASS"]) if isinstance(c["PASS_TO_PASS"], str) else list(c["PASS_TO_PASS"])
                f2p = [x for x in f2p if ".py" in x][:8]
                p2p = [x for x in p2p if ".py" in x and x not in set(f2p)][:4]
                if not f2p:
                    continue
                subprocess.run(["git", "checkout", "-f", c["base_commit"]], cwd=str(work), capture_output=True)
                subprocess.run(["git", "clean", "-fdx"], cwd=str(work), capture_output=True)
                if not _git_apply(work, c["test_patch"]):
                    continue
                rc_pre, out_pre = _run_pytest_swebench(work, f2p, timeout_s=18)
                if rc_pre == 0 or "ModuleNotFoundError" in out_pre or "ERROR: found no collectors" in out_pre:
                    continue
                if p2p:
                    rc_p2p_pre, _ = _run_pytest_swebench(work, p2p, timeout_s=12)
                    if rc_p2p_pre != 0:
                        p2p = []
                if not _git_apply(work, c["patch"]):
                    continue
                rc_post, _ = _run_pytest_swebench(work, f2p, timeout_s=18)
                if rc_post != 0:
                    continue
                if p2p:
                    rc_p2p_post, _ = _run_pytest_swebench(work, p2p, timeout_s=12)
                    if rc_p2p_post != 0:
                        continue
                subprocess.run(["git", "checkout", "-f", c["base_commit"]], cwd=str(work), capture_output=True)
                subprocess.run(["git", "clean", "-fdx"], cwd=str(work), capture_output=True)
                _git_apply(work, c["test_patch"])
                tfiles = sorted(set(t.split("::")[0] for t in (f2p + p2p)))
                thashes = {tf: hashlib.sha256((work / tf).read_bytes()).hexdigest() for tf in tfiles if (work / tf).is_file()}
                out.append({
                    "domain": "code", "benchmark": "swebench_verified", "instance_id": c["instance_id"],
                    "repo": repo, "repo_slug": slug, "base_commit": c["base_commit"],
                    "test_patch": c["test_patch"], "fail_to_pass": f2p, "pass_to_pass": p2p,
                    "test_files": tfiles, "test_hashes": thashes,
                    "question": (
                        f"Repository: `{repo}` (SWE-bench Verified: `{c['instance_id']}`)\n\n"
                        f"{c['problem_statement']}\n\n"
                        "Instructions:\n- Investigate the repo, locate the root cause, and fix it cleanly.\n"
                        "- Do NOT modify any test files.\n- Run `run_pytest` to confirm tests pass with 0 regressions, then call `submit_done`."
                    ),
                })
        print(f"  [locked:sweb] {repo}: {len(out)} verified", flush=True)
        return out

    sweb_tasks: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=7) as ex:
        for items in ex.map(_prep_sweb_repo, pure_repos):
            for it in items:
                if len(sweb_tasks) < n_sweb:
                    it["task_id"] = f"sweb_{len(sweb_tasks)+1:02d}_{it['instance_id']}"
                    sweb_tasks.append(it)

    # 1b. Supplement with completely unseen pure-Python SWE-smith repos (0 overlap with Train 14 + Dev 5!)
    if len(sweb_tasks) < n_sweb:
        exclude_repos = set()
        for p in ("/mnt/inkling/train_data/train_code_tasks_v2.json", "/mnt/inkling/data/swesmith_dev30.json"):
            if Path(p).is_file():
                for t in json.loads(Path(p).read_text()).get("tasks", []):
                    exclude_repos.add(t["repo"])
        unseen_hints = (
            "boltons", "tabulate", "cachetools", "more-itertools", "sortedcontainers",
            "prettytable", "humanize", "inflect", "validators", "croniter", "jmespath",
            "parse", "unidecode", "diskcache", "itsdangerous", "click", "attrs", "tomlkit",
            "werkzeug", "pyjwt", "packaging", "wcwidth", "colorama", "simplejson", "freezegun",
        )
        print(f"[locked] Supplementing {n_sweb - len(sweb_tasks)} real-repo tasks from unseen SWE-smith-py repos...", flush=True)
        ss_ds = load_dataset("SWE-bench/SWE-smith-py", split="train", streaming=True)
        by_ss: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in ss_ds:
            r = str(row.get("repo") or "")
            if not r or r in exclude_repos:
                continue
            rl = r.lower()
            if any(h in rl for h in unseen_hints) and len(by_ss[r]) < 12:
                by_ss[r].append(dict(row))
            if len(by_ss) >= 12 and sum(len(v) for v in by_ss.values()) >= 70:
                break

        def _prep_ss_repo(repo: str) -> List[Dict[str, Any]]:
            slug = repo.replace("/", "__")
            mirror = Path(LOCKED_REPOS_DIR) / slug
            if not (mirror / ".git").is_dir():
                cl = subprocess.run(["git", "clone", "--depth", "1", f"https://github.com/{repo}.git", str(mirror)], capture_output=True, text=True, timeout=120)
                if cl.returncode != 0:
                    return []
            found = []
            with tempfile.TemporaryDirectory(prefix="vss_") as td:
                work = Path(td) / "repo"
                shutil.copytree(mirror, work)
                for row in by_ss[repo]:
                    if len(found) >= 4:
                        break
                    f2p = row.get("FAIL_TO_PASS") or []
                    p2p = row.get("PASS_TO_PASS") or []
                    if isinstance(f2p, str): f2p = json.loads(f2p)
                    if isinstance(p2p, str): p2p = json.loads(p2p)
                    f2p = [str(x) for x in f2p if ".py" in str(x)][:6]
                    p2p = [str(x) for x in p2p if ".py" in str(x) and str(x) not in set(f2p)][:4]
                    patch = str(row.get("patch") or "")
                    if not f2p or not patch.strip():
                        continue
                    subprocess.run(["git", "checkout", "-f", "HEAD"], cwd=str(work), capture_output=True)
                    subprocess.run(["git", "clean", "-fdx"], cwd=str(work), capture_output=True)
                    # Clean repo must pass F2P
                    rc_clean, out_clean = _run_pytest_swebench(work, f2p, timeout_s=15)
                    if rc_clean != 0:
                        continue
                    if p2p:
                        rc_p2p_c, _ = _run_pytest_swebench(work, p2p, timeout_s=12)
                        if rc_p2p_c != 0:
                            p2p = []
                    # Applying bug_patch must make F2P fail while P2P still passes
                    if not _git_apply(work, patch):
                        continue
                    rc_bug, _ = _run_pytest_swebench(work, f2p, timeout_s=15)
                    if rc_bug == 0:
                        continue
                    if p2p:
                        rc_p2p_b, _ = _run_pytest_swebench(work, p2p, timeout_s=12)
                        if rc_p2p_b != 0:
                            continue
                    tfiles = sorted(set(t.split("::")[0] for t in (f2p + p2p)))
                    thashes = {tf: hashlib.sha256((work / tf).read_bytes()).hexdigest() for tf in tfiles if (work / tf).is_file()}
                    found.append({
                        "domain": "code", "benchmark": "unseen_real_repo", "is_swesmith": True,
                        "instance_id": str(row["instance_id"]), "repo": repo, "repo_slug": slug,
                        "bug_patch": patch, "fail_to_pass": f2p, "pass_to_pass": p2p,
                        "test_files": tfiles, "test_hashes": thashes,
                        "question": (
                            f"Repository: `{repo}` (Unseen Repo Issue: `{row['instance_id']}`)\n\n"
                            f"{str(row.get('problem_statement') or '').strip()}\n\n"
                            "Instructions:\n- Investigate the repo, locate the root cause, and fix it cleanly.\n"
                            "- Do NOT modify any test files.\n- Run `run_pytest` to confirm tests pass with 0 regressions, then call `submit_done`."
                        ),
                    })
            print(f"  [locked:unseen_repo] {repo}: {len(found)} verified", flush=True)
            return found

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            for items in ex.map(_prep_ss_repo, list(by_ss.keys())[:12]):
                for it in items:
                    if len(sweb_tasks) < n_sweb:
                        it["task_id"] = f"unseen_{len(sweb_tasks)+1:02d}_{it['instance_id']}"
                        sweb_tasks.append(it)

    # 2. BigCodeBench-Hard (parallel verification!)
    print("[locked] Loading bigcode/bigcodebench-hard...", flush=True)
    try:
        bcb_ds = load_dataset("bigcode/bigcodebench-hard", split="v0.1.4")
    except Exception:
        bcb_ds = load_dataset("bigcode/bigcodebench-hard", split="v0.1.2")
    bcb_rows = list(bcb_ds)
    rng.shuffle(bcb_rows)

    def _chk_bcb(row):
        prompt = str(row.get("instruct_prompt") or row.get("complete_prompt") or "").strip()
        test_code = str(row.get("test") or "").strip()
        canon = str(row.get("code_prompt") or "") + "\n" + str(row.get("canonical_solution") or "")
        if not prompt or not test_code:
            return None
        env_chk = BigCodeBenchIterEnv({"test_code": test_code})
        try:
            env_chk.sol_path.write_text(canon, encoding="utf-8")
            rc_c, _ = env_chk._exec_unittest(timeout_s=10)
            if rc_c != 0:
                return None
            return {
                "raw_id": str(row["task_id"]).replace("/", "_"),
                "domain": "code", "benchmark": "bigcodebench_hard", "test_code": test_code,
                "question": (
                    f"{prompt}\n\nInstructions:\n- Implement the complete solution in `solution.py` using `write_solution`.\n"
                    "- Run `run_tests` to verify against the test suite; iterate cleanly on any failures.\n"
                    "- Call `submit_done` once all tests pass."
                ),
            }
        finally:
            env_chk.cleanup()

    bcb_tasks: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for res in ex.map(_chk_bcb, bcb_rows[:120]):
            if res and len(bcb_tasks) < n_bcb:
                res["task_id"] = f"bcb_{len(bcb_tasks)+1:02d}_{res.pop('raw_id')}"
                bcb_tasks.append(res)
    print(f"  [locked:bcb] {len(bcb_tasks)} verified", flush=True)

    # 3. MathArena/aime_2025 + MathArena/aime_2026
    aime_tasks: List[Dict[str, Any]] = []
    for ds_name, tag in (("MathArena/aime_2025", "aime2025"), ("MathArena/aime_2026", "aime2026")):
        try:
            mds = load_dataset(ds_name, split="train")
        except Exception:
            mds = load_dataset(ds_name, split="test")
        for idx, row in enumerate(mds):
            prob = str(row.get("problem") or row.get("question") or "").strip()
            ans = extract_aime_int(str(row.get("answer") or ""))
            if not prob or ans is None:
                continue
            aime_tasks.append({
                "task_id": f"locked_{tag}_{idx+1:02d}", "domain": "math", "benchmark": tag,
                "question": (
                    f"{prob}\n\nThe answer is an integer from 0 to 999. Use `run_python` to explore, "
                    "verify edge cases, or check algebra. Call `submit_answer(answer)` with the final integer."
                ),
                "gold_answer": ans,
            })
    print(f"  [locked:math] {len(aime_tasks)} unseen AIME 2025+2026 tasks", flush=True)

    # 4. OOD QASPER (test, parquet revision for datasets>=4)
    qasper_tasks: List[Dict[str, Any]] = []
    try:
        qds = load_dataset("allenai/qasper", revision="refs/convert/parquet", split="test")
    except Exception:
        qds = load_dataset("allenai/qasper", revision="refs/convert/parquet", split="validation")
    q_rows = list(qds)
    rng.shuffle(q_rows)
    for row in q_rows:
        if len(qasper_tasks) >= n_qasper:
            break
        ft = row.get("full_text") or {}
        sections = [{"title": "Abstract", "text": str(row.get("abstract") or "")}]
        for sn, sp in zip(ft.get("section_name") or [], ft.get("paragraphs") or []):
            txt = "\n".join(str(p) for p in sp if p)
            if txt.strip():
                sections.append({"title": str(sn or "Section"), "text": txt})
        if len(sections) < 5:
            continue
        qas = row.get("qas") or {}
        for q_txt, a_pack in zip(qas.get("question") or [], qas.get("answers") or []):
            golds = []
            for a_obj in (a_pack.get("answer") or []):
                if a_obj.get("unanswerable"): golds.append("UNANSWERABLE")
                elif a_obj.get("yes_no") is not None: golds.append("Yes" if a_obj["yes_no"] else "No")
                elif a_obj.get("free_form_answer"): golds.append(str(a_obj["free_form_answer"]).strip())
                elif a_obj.get("extractive_spans"): golds.append(" ".join(str(x) for x in a_obj["extractive_spans"]).strip())
            golds = [g for g in golds if g]
            if not golds:
                continue
            qasper_tasks.append({
                "task_id": f"locked_qasper_{len(qasper_tasks)+1:02d}", "domain": "multidoc", "benchmark": "qasper_ood",
                "sections": sections, "gold_answers": golds,
                "question": (
                    f"Scientific Paper: {row.get('title', '')} ({len(sections)} sections)\n\nQuestion: {q_txt}\n\n"
                    "Use `list_sections`, `search_paper`, and `read_section` to verify the answer from the paper, "
                    "then call `submit_answer` with the concise exact answer (or 'UNANSWERABLE')."
                ),
            })
            break
    print(f"  [locked:qasper] {len(qasper_tasks)} OOD QASPER tasks", flush=True)

    suite = {"version": "locked_test_v1", "swebench": sweb_tasks, "bigcodebench": bcb_tasks, "aime2526": aime_tasks, "qasper": qasper_tasks}
    Path(LOCKED_SUITE_PATH).write_text(json.dumps(suite, indent=2), encoding="utf-8")
    print("[locked] SAVED:", {k: len(suite[k]) for k in ("swebench", "bigcodebench", "aime2526", "qasper")}, flush=True)


def cmd_grpo_collect(args) -> None:
    t0 = time.time()
    suite = json.loads(Path(args.suite).read_text())
    all_tasks = suite["tasks"]
    if args.domain == "math":
        all_tasks = sorted(all_tasks, key=lambda t: (-int(t.get("problem_number", 0)), t["task_id"]))
    tasks = all_tasks[args.start : args.end]
    budget = 32768 if args.domain == "code" else 8192
    max_turns = 25 if args.domain == "code" else 18
    base_url = f"http://127.0.0.1:{args.port}"

    def _make_env(t):
        return RealRepoEnv(t, repos_cache_dir="/mnt/inkling/repos_train") if args.domain == "code" else MathPythonEnv(t)

    rollouts_by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    work = [(t, 700 + k * 41) for t in tasks for k in range(args.k_anchors)]

    def _roll(item):
        t, s = item
        return run_episode(t, "proactive_self_acting", budget, base_url, "inkling-2-mini", seed=s, max_turns=max_turns, temperature=0.6, env_override=_make_env(t), return_trace=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(_roll, w) for w in work]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            try:
                ep = fut.result()
                rollouts_by_task[ep["task_id"]].append(ep)
            except Exception as e:
                print(f"[grpo:{args.domain}:{args.port}] warn: {str(e)[:120]}", flush=True)
            if done % 20 == 0 or done == len(work):
                p_n = sum(1 for v in rollouts_by_task.values() for e in v if e["passed"])
                s_n = sum(1 for v in rollouts_by_task.values() for e in v if e["compact_calls"] + e["fork_calls"] + e["ledger_calls"] > 0)
                print(f"[grpo:{args.domain}:{args.port}] anchors {done}/{len(work)} | pass={p_n} | self={s_n} ({time.time()-t0:.0f}s)", flush=True)

    groups = extract_turn1_grpo_groups(rollouts_by_task)
    t1_n = len(groups)
    # Persist Turn-1 groups immediately in case of time cutoff
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for g in groups:
            f.write(json.dumps(g) + "\n")

    task_map = {t["task_id"]: t for t in tasks}
    branch_inputs = []
    for tid, eps in rollouts_by_task.items():
        anc = max(eps, key=lambda e: len(e.get("trace", {}).get("turns", [])))
        if len(anc.get("trace", {}).get("turns", [])) >= 4:
            branch_inputs.append((task_map[tid], anc))

    print(f"[grpo:{args.domain}:{args.port}] Turn-1={t1_n}; branching {len(branch_inputs)} tasks (K={args.k_branches} x {args.max_points})...", flush=True)

    def _br(pair):
        t, anc = pair
        return run_branched_midtrajectory_groups(t, anc, _make_env, base_url, "inkling-2-mini", budget_tokens=budget, k_branches=args.k_branches, max_points=args.max_points, seed=900)

    mid_n = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(_br, b) for b in branch_inputs]
        for fut in concurrent.futures.as_completed(futs):
            try:
                gs = fut.result()
                for g in gs:
                    groups.append(g)
                    mid_n += 1
                    with open(args.out, "a", encoding="utf-8") as f:
                        f.write(json.dumps(g) + "\n")
            except Exception as e:
                print(f"[grpo:{args.domain}:{args.port}] br warn: {str(e)[:120]}", flush=True)
    print(f"[grpo:{args.domain}:{args.port}] DONE total={len(groups)} (t1={t1_n}, mid={mid_n}) in {time.time()-t0:.1f}s -> {args.out}", flush=True)


def _agg_metrics(sub: List[Dict[str, Any]], is_math: bool = False) -> Dict[str, Any]:
    n = max(1, len(sub))
    tot_pt = sum(e["total_prompt_tokens"] for e in sub)
    tot_lcp_ct = sum(e.get("total_lcp_cached_tokens", 0) for e in sub)
    tot_lcp_unc = sum(e.get("total_lcp_uncached_tokens", 0) for e in sub)
    peaks = [max((r["prompt_tok"] for r in e["event_log"]), default=0) for e in sub]
    fcs = [e["first_compact_usage_pct"] for e in sub if e["first_compact_usage_pct"] is not None]
    d: Dict[str, Any] = {
        "n": len(sub), "pass_count": sum(1 for e in sub if e["passed"]),
        "pass_rate": round(sum(1.0 for e in sub if e["passed"]) / n, 4),
        "mean_score": round(sum(e["score"] for e in sub) / n, 4),
        "mean_turns": round(sum(e["turns"] for e in sub) / n, 2),
        "med_peak_tok": int(statistics.median(peaks)) if peaks else 0,
        "lcp_hit": round(tot_lcp_ct / max(1, tot_pt), 4),
        "uncached_tok": round(tot_lcp_unc / n, 1),
        "cmp_pct": round(sum(1.0 for e in sub if e["compact_calls"] > 0) / n, 4),
        "med_1st_cmp_pct": round(statistics.median(fcs), 1) if fcs else None,
        "mean_fork": round(sum(e["fork_calls"] for e in sub) / n, 2),
        "mean_ledger": round(sum(e["ledger_calls"] for e in sub) / n, 2),
        "mean_reopen": round(sum(e["reopen_calls"] for e in sub) / n, 2),
        "mean_loops": round(sum(e["repeated_tool_calls"] for e in sub) / n, 2),
        "ovf_pct": round(sum(1.0 for e in sub if e["overflow_fail"]) / n, 4),
    }
    if is_math:
        by_s = defaultdict(list)
        for e in sub:
            by_s[e["seed"]].append(1.0 if e["passed"] else 0.0)
        accs = [sum(v) / len(v) for v in by_s.values()]
        d["avg5_mean"] = round(statistics.mean(accs), 4)
        d["avg5_std"] = round(statistics.stdev(accs), 4) if len(accs) > 1 else 0.0
    return d


def cmd_eval_dev(args) -> None:
    t0 = time.time()
    code_tasks = json.loads(Path("/mnt/inkling/data/swesmith_dev30.json").read_text())["tasks"]
    math_tasks = [t for t in json.loads(Path("/mnt/inkling/data/dev_suite.json").read_text())["tasks"] if t["domain"] == "math"]
    work = [(t, 42, "code") for t in code_tasks] + [(t, s, "math") for t in math_tasks for s in (101, 102, 103, 104, 105)]
    base_url = f"http://127.0.0.1:{args.port}"
    episodes = []

    def _ev(item):
        t, s, dom = item
        env = RealRepoEnv(t, repos_cache_dir="/mnt/inkling/repos") if dom == "code" else MathPythonEnv(t)
        return run_episode(t, args.arm, 32768 if dom == "code" else 8192, base_url, "inkling-2-mini", seed=s, max_turns=25 if dom == "code" else 18, temperature=0.2 if dom == "code" else 0.4, env_override=env)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(_ev, w) for w in work]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            episodes.append(fut.result())
            if i % 20 == 0 or i == len(work):
                cp = sum(1 for e in episodes if e["domain"] == "code" and e["passed"])
                cn = sum(1 for e in episodes if e["domain"] == "code")
                mp = sum(1 for e in episodes if e["domain"] == "math" and e["passed"])
                mn = sum(1 for e in episodes if e["domain"] == "math")
                print(f"[eval_dev:{args.tag}/{args.arm}] {i}/{len(work)} | code={cp}/{cn} | math={mp}/{mn} ({time.time()-t0:.0f}s)", flush=True)

    summary = {
        "tag": args.tag, "arm": args.arm, "wall_s": round(time.time() - t0, 1),
        "code": _agg_metrics([e for e in episodes if e["domain"] == "code"]),
        "math": _agg_metrics([e for e in episodes if e["domain"] == "math"], is_math=True),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"summary": summary, "episodes": episodes}, indent=2), encoding="utf-8")
    print(f"[eval_dev:{args.tag}/{args.arm}] SUMMARY: {json.dumps(summary)}", flush=True)


def cmd_eval_locked(args) -> None:
    t0 = time.time()
    suite = json.loads(Path(LOCKED_SUITE_PATH).read_text())
    work: List[Tuple[Dict[str, Any], int, str]] = []
    for t in suite["swebench"]: work.append((t, 42, "swebench"))
    for t in suite["bigcodebench"]: work.append((t, 42, "bigcodebench"))
    for t in suite["aime2526"]:
        for s in (201, 202, 203, 204, 205):
            work.append((t, s, "aime2526"))
    for t in suite["qasper"]: work.append((t, 42, "qasper"))

    if args.num_shards > 1:
        work = [w for idx, w in enumerate(work) if idx % args.num_shards == args.shard_idx]

    base_url = f"http://127.0.0.1:{args.port}"
    episodes = []

    def _ev(item):
        t, s, kind = item
        if kind == "swebench":
            env = RealRepoEnv(t, repos_cache_dir=LOCKED_REPOS_DIR) if t.get("is_swesmith") else SWEBenchVerifiedEnv(t)
            ep = run_episode(t, args.arm, 32768, base_url, "inkling-2-mini", seed=s, max_turns=30, temperature=0.2, env_override=env, dynamic_max_tokens=True)
        elif kind == "bigcodebench":
            env = BigCodeBenchIterEnv(t)
            ep = run_episode(t, args.arm, 16384, base_url, "inkling-2-mini", seed=s, max_turns=16, temperature=0.2, env_override=env, dynamic_max_tokens=True)
        elif kind == "aime2526":
            env = MathPythonEnv(t)
            ep = run_episode(t, args.arm, 8192, base_url, "inkling-2-mini", seed=s, max_turns=18, temperature=0.4, env_override=env, dynamic_max_tokens=True)
        else:
            env = QasperPaperEnv(t)
            ep = run_episode(t, args.arm, 8192, base_url, "inkling-2-mini", seed=s, max_turns=14, temperature=0.2, env_override=env, dynamic_max_tokens=True)
        ep["benchmark"] = t.get("benchmark", kind)
        return ep

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(_ev, w) for w in work]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            try:
                episodes.append(fut.result())
            except Exception as e:
                print(f"[locked:{args.tag}/{args.arm}] warn: {str(e)[:120]}", flush=True)
            if i % 30 == 0 or i == len(work):
                print(f"[locked:{args.tag}/{args.arm}] {i}/{len(work)} ({time.time()-t0:.0f}s)", flush=True)

    summary = {
        "tag": args.tag, "arm": args.arm, "shard": f"{args.shard_idx}/{args.num_shards}", "wall_s": round(time.time() - t0, 1),
        "real_repo_all": _agg_metrics([e for e in episodes if e["benchmark"] in ("swebench_verified", "unseen_real_repo")]),
        "swebench_verified": _agg_metrics([e for e in episodes if e["benchmark"] == "swebench_verified"]),
        "unseen_real_repo": _agg_metrics([e for e in episodes if e["benchmark"] == "unseen_real_repo"]),
        "bigcodebench_hard": _agg_metrics([e for e in episodes if e["benchmark"] == "bigcodebench_hard"]),
        "aime_2025": _agg_metrics([e for e in episodes if e["benchmark"] == "aime2025"], is_math=True),
        "aime_2026": _agg_metrics([e for e in episodes if e["benchmark"] == "aime2026"], is_math=True),
        "aime_2526_all": _agg_metrics([e for e in episodes if e["benchmark"] in ("aime2025", "aime2026")], is_math=True),
        "qasper_ood": _agg_metrics([e for e in episodes if e["benchmark"] == "qasper_ood"]),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"summary": summary, "episodes": episodes}, indent=2), encoding="utf-8")
    print(f"[locked:{args.tag}/{args.arm}] SUMMARY: {json.dumps(summary)}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep_repos")
    pl = sub.add_parser("prep_locked_test")
    pl.add_argument("--n-sweb", type=int, default=24)
    pl.add_argument("--n-bcb", type=int, default=40)
    pl.add_argument("--n-qasper", type=int, default=30)

    pg = sub.add_parser("grpo_collect")
    pg.add_argument("--domain", required=True)
    pg.add_argument("--suite", required=True)
    pg.add_argument("--start", type=int, required=True)
    pg.add_argument("--end", type=int, required=True)
    pg.add_argument("--port", type=int, required=True)
    pg.add_argument("--out", required=True)
    pg.add_argument("--k-anchors", type=int, default=2)
    pg.add_argument("--k-branches", type=int, default=6)
    pg.add_argument("--max-points", type=int, default=2)
    pg.add_argument("--concurrency", type=int, default=14)

    pd = sub.add_parser("eval_dev")
    pd.add_argument("--tag", required=True)
    pd.add_argument("--arm", required=True)
    pd.add_argument("--port", type=int, required=True)
    pd.add_argument("--out", required=True)
    pd.add_argument("--concurrency", type=int, default=14)

    pk = sub.add_parser("eval_locked")
    pk.add_argument("--tag", required=True)
    pk.add_argument("--arm", required=True)
    pk.add_argument("--port", type=int, required=True)
    pk.add_argument("--out", required=True)
    pk.add_argument("--shard-idx", type=int, default=0)
    pk.add_argument("--num-shards", type=int, default=1)
    pk.add_argument("--concurrency", type=int, default=14)

    args = p.parse_args()
    if args.cmd == "prep_repos":
        cmd_prep_repos()
    elif args.cmd == "prep_locked_test":
        cmd_prep_locked_test(args.n_sweb, args.n_bcb, args.n_qasper)
    elif args.cmd == "grpo_collect":
        cmd_grpo_collect(args)
    elif args.cmd == "eval_dev":
        cmd_eval_dev(args)
    elif args.cmd == "eval_locked":
        cmd_eval_locked(args)


if __name__ == "__main__":
    main()
