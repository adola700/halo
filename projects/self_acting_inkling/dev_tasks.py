#!/usr/bin/env python3
"""Strictly Disjoint Dev Diagnostic Suite for Inkling-2-Mini Self-Acting Context Study.

ZERO CONTAMINATION GUARANTEE:
  Locked Test Benchmarks (NEVER imported, downloaded, or touched here):
    - allenai/qasper (test)
    - THUDM/LongBench (2wikimqa / musique)
    - princeton-nlp/SWE-bench_Verified (pure-Python repos)
    - bigcode/bigcodebench (Hard) & livecodebench/code_generation_lite
    - MathArena/aime_2025 & MathArena/aime_2026

  Disjoint Dev Diagnostic Set (50 unique tasks; 15 math x 5 seeds = 110 episodes/arm):
    1. 20 Multi-Doc Research tasks: hotpotqa/hotpot_qa (distractor, validation split)
       expanded with 25 extra distractor articles from validation (35 docs / ~12-20K tok corpus).
    2. 15 Multi-File Python Repo Debug tasks: 100% synthetic self-contained multi-file repos
       (12-15 files incl. verbose decoy logs/modules + strict multi-constraints + pytest).
    3. 15 Hard Competition Math tasks: di-zhang-fdu/AIME_1983_2024 filtered strictly Year <= 2023
       (2019-2023 problems #7-#13), evaluated with 5 independent seeds (avg@5).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import string
import subprocess
import sys
import tempfile
import textwrap
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

FORBIDDEN_TEST_TOKENS = (
    "qasper",
    "longbench",
    "swe-bench",
    "bigcodebench",
    "livecodebench",
    "aime_2025",
    "aime_2026",
)


# ---------------------------------------------------------------------------
# Normalization & Scoring Utilities
# ---------------------------------------------------------------------------

def normalize_answer(s: str) -> str:
    s = str(s).lower().strip()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    return " ".join(s.split())


def hotpot_em_f1(pred: str, gold: str) -> Tuple[float, float]:
    p_norm = normalize_answer(pred)
    g_norm = normalize_answer(gold)
    em = 1.0 if p_norm == g_norm and g_norm != "" else 0.0
    p_toks = p_norm.split()
    g_toks = g_norm.split()
    if not p_toks or not g_toks:
        return em, 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return em, 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    f1 = 2 * prec * rec / (prec + rec)
    return em, f1


def extract_aime_int(text: str) -> Optional[int]:
    if text is None:
        return None
    s = str(text).strip()
    # Strip LaTeX \boxed{...} if present
    m = re.search(r"\\boxed\{([^}]+)\}", s)
    if m:
        s = m.group(1).strip()
    nums = re.findall(r"-?\d+", s)
    if not nums:
        return None
    try:
        val = int(nums[-1])
        return val
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# 1. Multi-Doc Research Tasks (HotpotQA validation + 25 extra distractors)
# ---------------------------------------------------------------------------

def _expand_article_body(title: str, sentences: List[str], rng: random.Random, doc_idx: int) -> str:
    """Wrap real HotpotQA article sentences with realistic archive metadata & cross-ref notes.

    Never alters ground-truth facts; adds structured metadata/index blocks (~250-450 tok/doc)
    so reading 8-15 docs in a research session creates authentic 8K-16K context pressure.
    """
    body = " ".join(sentences)
    section_tags = rng.sample(
        ["biography", "geography", "history", "culture", "science", "politics", "media", "chronology"],
        k=3,
    )
    revision_notes = [
        f"Archive Record ID: DOC-{doc_idx:04d} | Title: {title}",
        f"Subject Tags: {', '.join(section_tags)} | Indexed Corpus Segment: Validation-Research",
        "--- Full Text ---",
        body,
        "--- Editorial & Cross-Reference Log ---",
        (
            f"Record DOC-{doc_idx:04d} ({title}) verified against corpus snapshot. "
            f"Word count: {len(body.split())}. Related index buckets: {', '.join(section_tags)}. "
            "Note: Some referenced entities may appear in separate corpus entries; inspect linked "
            "records directly before concluding multi-hop relationships."
        ),
    ]
    return "\n".join(revision_notes)


def build_multidoc_dev_tasks(n_tasks: int = 20, seed: int = 42) -> List[Dict[str, Any]]:
    from datasets import load_dataset

    rng = random.Random(seed)
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    # Build a pool of extra distractor articles strictly from validation split
    extra_pool: List[Tuple[str, List[str]]] = []
    for row in ds.select(range(min(600, len(ds)))):
        titles = row["context"]["title"]
        sents_list = row["context"]["sentences"]
        for t, sents in zip(titles, sents_list):
            if len(" ".join(sents)) > 200:
                extra_pool.append((t, sents))

    # Pick hard multi-hop bridge/comparison questions with non-trivial answers
    candidates = []
    for i, row in enumerate(ds.select(range(min(1500, len(ds))))):
        ans = str(row["answer"]).strip()
        if ans.lower() in ("yes", "no") or len(ans) < 2:
            continue
        if len(row["context"]["title"]) >= 8:
            candidates.append((i, row))
    rng.shuffle(candidates)
    chosen = candidates[:n_tasks]

    tasks: List[Dict[str, Any]] = []
    for idx, (orig_idx, row) in enumerate(chosen):
        docs: List[Dict[str, Any]] = []
        seen_titles = set()
        for t, sents in zip(row["context"]["title"], row["context"]["sentences"]):
            if t not in seen_titles:
                seen_titles.add(t)
                docs.append({"title": t, "sentences": list(sents)})

        # Add 25 extra distractor articles so total corpus is ~35 articles (~12-20K tok)
        attempts = 0
        while len(docs) < 35 and attempts < 500:
            attempts += 1
            t, sents = rng.choice(extra_pool)
            if t not in seen_titles:
                seen_titles.add(t)
                docs.append({"title": t, "sentences": list(sents)})

        rng.shuffle(docs)
        formatted_docs = []
        for d_i, d in enumerate(docs):
            doc_id = f"doc_{d_i + 1:02d}"
            formatted_docs.append(
                {
                    "doc_id": doc_id,
                    "title": d["title"],
                    "text": _expand_article_body(d["title"], d["sentences"], rng, d_i + 1),
                }
            )

        tasks.append(
            {
                "task_id": f"dev_doc_{idx + 1:02d}",
                "domain": "multidoc",
                "source": f"hotpotqa_val_{orig_idx}",
                "question": row["question"],
                "gold_answer": str(row["answer"]).strip(),
                "supporting_titles": list(set(row["supporting_facts"]["title"])),
                "docs": formatted_docs,
            }
        )
    return tasks


# ---------------------------------------------------------------------------
# 2. Multi-File Python Repo Debug Tasks (15 synthetic repos, 0 SWE overlap)
# ---------------------------------------------------------------------------

def _make_verbose_decoy_files(repo_name: str, seed: int) -> Dict[str, str]:
    """Generate realistic noisy log/legacy/config decoy files (~4-7K tok across files)
    so agent exploration naturally puts real 8K/16K context pressure on the model."""
    rng = random.Random(seed)
    log_lines = []
    modules = ["core", "engine", "validator", "cache", "scheduler", "parser", "auth", "metrics"]
    levels = ["INFO", "DEBUG", "WARN", "ERROR"]
    for i in range(120):
        lvl = rng.choices(levels, weights=[50, 30, 15, 5])[0]
        mod = rng.choice(modules)
        req_id = f"req_{rng.randint(10000, 99999)}"
        ms = rng.randint(2, 480)
        log_lines.append(
            f"2026-11-{(i % 28) + 1:02d}T{(i % 24):02d}:{(i * 7) % 60:02d}:00Z [{lvl}] "
            f"{repo_name}.{mod} {req_id} latency_ms={ms} status={'ok' if lvl != 'ERROR' else 'retry'} "
            f"note='telemetry checkpoint batch={(i // 10) + 1}'"
        )

    legacy_code = textwrap.dedent(f"""\
        \"\"\"DEPRECATED v1 compatibility shim for {repo_name}.

        DO NOT USE in production paths. Retained for historical audit only.
        All active logic lives under src/.
        \"\"\"

        LEGACY_VERSION = "1.4.2-deprecated"

        def legacy_normalize(records):
            out = []
            for idx, rec in enumerate(records):
                if isinstance(rec, dict):
                    copied = dict(rec)
                    copied["_legacy_idx"] = idx
                    out.append(copied)
            return out

        def legacy_healthcheck():
            return {{"service": "{repo_name}", "version": LEGACY_VERSION, "active": False}}
    """)

    changelog = "\n".join(
        [f"# {repo_name} Changelog\n"]
        + [
            f"## v2.{v}.0\n- Refactored internal helper batch {v}.\n"
            f"- Adjusted logging verbosity and validation edge handling.\n"
            f"- Note: Public API signatures in src/ must remain backward-compatible.\n"
            for v in range(1, 14)
        ]
    )

    config_py = textwrap.dedent(f"""\
        \"\"\"Runtime configuration defaults for {repo_name}.\"\"\"
        SERVICE_NAME = "{repo_name}"
        MAX_RETRIES = 3
        STRICT_MODE = True
        DEFAULT_TIMEOUT_S = 5.0
        FEATURE_FLAGS = {{
            "enable_audit": True,
            "enable_fast_path": True,
            "allow_legacy_fallback": False,
        }}
    """)

    helpers_py = textwrap.dedent("""\
        \"\"\"Shared formatting and invariant helpers.\"\"\"

        def clamp(val, lo, hi):
            return max(lo, min(hi, val))

        def safe_str(val):
            return "" if val is None else str(val).strip()

        def chunked(seq, size):
            if size <= 0:
                raise ValueError("size must be positive")
            return [seq[i : i + size] for i in range(0, len(seq), size)]
    """)

    return {
        "logs/staging_trace.log": "\n".join(log_lines),
        "legacy/v1_compat.py": legacy_code,
        "docs/CHANGELOG.md": changelog,
        "src/__init__.py": "",
        "src/config.py": config_py,
        "src/helpers.py": helpers_py,
    }


def _repo_specs() -> List[Dict[str, Any]]:
    """15 distinct self-contained multi-file Python bug-fix repos with strict constraints."""
    return [
        # 1. LRU Cache TTL + Eviction Order
        {
            "name": "lru_vault",
            "prompt": (
                "Fix the bugs in `src/cache.py` so all tests in `tests/test_cache.py` pass.\n"
                "Hard constraints:\n"
                "1. Do NOT modify any file under `tests/`.\n"
                "2. Preserve the `TTLLRUCache` class name and method signatures (`get`, `put`, `stats`).\n"
                "3. `get()` on a hit MUST refresh recency; expired entries must NOT count toward capacity on `put()`."
            ),
            "files": {
                "src/cache.py": textwrap.dedent("""\
                    from collections import OrderedDict

                    class TTLLRUCache:
                        def __init__(self, capacity: int, clock=None):
                            if capacity <= 0:
                                raise ValueError("capacity must be > 0")
                            self.capacity = capacity
                            self._clock = clock or (lambda: 0.0)
                            self._store = OrderedDict()
                            self.hits = 0
                            self.misses = 0

                        def _purge_expired(self, now: float) -> None:
                            # BUG 1: does not purge when expires_at == now (strict > instead of <=)
                            expired = [k for k, (_, exp) in self._store.items() if exp is not None and exp < now]
                            for k in expired:
                                del self._store[k]

                        def get(self, key, default=None):
                            now = self._clock()
                            if key not in self._store:
                                self.misses += 1
                                return default
                            val, exp = self._store[key]
                            if exp is not None and exp <= now:
                                del self._store[key]
                                self.misses += 1
                                return default
                            # BUG 2: forgets to move_to_end(key) on hit
                            self.hits += 1
                            return val

                        def put(self, key, value, ttl=None):
                            now = self._clock()
                            exp = None if ttl is None else now + ttl
                            if key in self._store:
                                self._store[key] = (value, exp)
                                self._store.move_to_end(key)
                                return
                            # BUG 3: evicts before purging expired keys, and pops newest (last=True) instead of oldest
                            if len(self._store) >= self.capacity:
                                self._store.popitem(last=True)
                            self._store[key] = (value, exp)

                        def stats(self):
                            return {"hits": self.hits, "misses": self.misses, "size": len(self._store)}
                """),
                "src/service.py": textwrap.dedent("""\
                    from src.cache import TTLLRUCache

                    def build_session_cache(capacity=4, clock=None):
                        return TTLLRUCache(capacity=capacity, clock=clock)
                """),
                "tests/test_cache.py": textwrap.dedent("""\
                    from src.cache import TTLLRUCache

                    class FakeClock:
                        def __init__(self):
                            self.t = 100.0
                        def __call__(self):
                            return self.t
                        def advance(self, dt):
                            self.t += dt

                    def test_lru_eviction_order():
                        clk = FakeClock()
                        c = TTLLRUCache(2, clock=clk)
                        c.put("a", 1)
                        c.put("b", 2)
                        assert c.get("a") == 1  # a is now most recent
                        c.put("c", 3)           # should evict b, NOT a or c
                        assert c.get("a") == 1
                        assert c.get("b") is None
                        assert c.get("c") == 3

                    def test_expired_purged_before_eviction():
                        clk = FakeClock()
                        c = TTLLRUCache(2, clock=clk)
                        c.put("a", 1, ttl=5.0)
                        c.put("b", 2, ttl=50.0)
                        clk.advance(5.0)        # a expires exactly at t=105.0
                        c.put("c", 3, ttl=50.0) # should purge expired a, keep b
                        assert c.get("a") is None
                        assert c.get("b") == 2
                        assert c.get("c") == 3

                    def test_overwrite_updates_ttl_and_recency():
                        clk = FakeClock()
                        c = TTLLRUCache(2, clock=clk)
                        c.put("a", 1, ttl=10.0)
                        c.put("b", 2, ttl=10.0)
                        c.put("a", 10, ttl=30.0)
                        c.put("c", 3, ttl=30.0)
                        assert c.get("b") is None
                        assert c.get("a") == 10
                        assert c.stats()["size"] == 2
                """),
            },
            "constraints": ["class TTLLRUCache", "def get(", "def put(", "def stats("],
        },
        # 2. Rate Limiter Token Bucket
        {
            "name": "rate_gate",
            "prompt": (
                "Fix the bugs in `src/limiter.py` so all tests in `tests/test_limiter.py` pass.\n"
                "Hard constraints:\n"
                "1. Do NOT modify any file under `tests/`.\n"
                "2. Keep `TokenBucketLimiter` API (`allow`, `remaining`) unchanged.\n"
                "3. Denied requests must NOT consume tokens or reset refill timestamps."
            ),
            "files": {
                "src/limiter.py": textwrap.dedent("""\
                    class TokenBucketLimiter:
                        def __init__(self, rate_per_sec: float, capacity: float, clock=None):
                            self.rate = float(rate_per_sec)
                            self.capacity = float(capacity)
                            self._clock = clock or (lambda: 0.0)
                            self._buckets = {}

                        def _refill(self, key: str, now: float) -> float:
                            tokens, last_t = self._buckets.get(key, (self.capacity, now))
                            dt = now - last_t
                            # BUG 1: ignores negative clock skew and doesn't cap at self.capacity
                            tokens = tokens + dt * self.rate
                            self._buckets[key] = (tokens, now)
                            return tokens

                        def allow(self, key: str, cost: float = 1.0) -> bool:
                            if cost <= 0:
                                raise ValueError("cost must be > 0")
                            now = self._clock()
                            tokens = self._refill(key, now)
                            # BUG 2: uses strict > instead of >=, and deducts even when denied!
                            self._buckets[key] = (tokens - cost, now)
                            return tokens > cost

                        def remaining(self, key: str) -> float:
                            now = self._clock()
                            return self._refill(key, now)
                """),
                "tests/test_limiter.py": textwrap.dedent("""\
                    import pytest
                    from src.limiter import TokenBucketLimiter

                    class Clock:
                        def __init__(self, t=10.0):
                            self.t = t
                        def __call__(self):
                            return self.t

                    def test_exact_capacity_and_cap():
                        clk = Clock(0.0)
                        lim = TokenBucketLimiter(rate_per_sec=2.0, capacity=5.0, clock=clk)
                        clk.t = 100.0
                        assert lim.remaining("u1") == pytest.approx(5.0)
                        assert lim.allow("u1", cost=5.0) is True
                        assert lim.remaining("u1") == pytest.approx(0.0)

                    def test_denied_does_not_deduct():
                        clk = Clock(0.0)
                        lim = TokenBucketLimiter(rate_per_sec=1.0, capacity=3.0, clock=clk)
                        assert lim.allow("u1", 2.0) is True
                        assert lim.allow("u1", 2.0) is False
                        assert lim.remaining("u1") == pytest.approx(1.0)
                        assert lim.allow("u1", 1.0) is True

                    def test_negative_clock_skew_safe():
                        clk = Clock(50.0)
                        lim = TokenBucketLimiter(rate_per_sec=2.0, capacity=4.0, clock=clk)
                        assert lim.allow("u1", 3.0) is True
                        clk.t = 45.0  # clock jumped backward
                        assert lim.remaining("u1") == pytest.approx(1.0)
                """),
            },
            "constraints": ["class TokenBucketLimiter", "def allow(", "def remaining("],
        },
        # 3. DAG Topological Sort & Cycle Detector
        {
            "name": "dag_runner",
            "prompt": (
                "Fix the bugs in `src/dag.py` so all tests in `tests/test_dag.py` pass.\n"
                "Hard constraints:\n"
                "1. Do NOT modify `tests/`.\n"
                "2. Preserve `topo_sort(deps)` signature and raise `CycleError` on cycles.\n"
                "3. Tie-break independent ready nodes deterministically in lexicographical order."
            ),
            "files": {
                "src/dag.py": textwrap.dedent("""\
                    class CycleError(ValueError):
                        pass

                    def topo_sort(deps: dict) -> list:
                        \"\"\"deps maps node -> iterable of prerequisite nodes that must run BEFORE node.\"\"\"
                        # BUG 1: ignores nodes that only appear inside prerequisite lists
                        in_deg = {n: 0 for n in deps}
                        children = {n: [] for n in deps}
                        for node, reqs in deps.items():
                            for r in reqs:
                                # BUG 2: duplicate prereqs double-count in_deg; missing prereq crashes KeyError
                                in_deg[node] += 1
                                children[r].append(node)

                        # BUG 3: uses FIFO list instead of min-heap, breaking lexicographical tie-break
                        ready = [n for n, d in in_deg.items() if d == 0]
                        order = []
                        while ready:
                            cur = ready.pop()
                            order.append(cur)
                            for nxt in children[cur]:
                                in_deg[nxt] -= 1
                                if in_deg[nxt] == 0:
                                    ready.append(nxt)
                        # BUG 4: silently returns partial list instead of raising CycleError
                        return order
                """),
                "tests/test_dag.py": textwrap.dedent("""\
                    import pytest
                    from src.dag import CycleError, topo_sort

                    def test_implicit_prereq_and_lex_order():
                        deps = {
                            "deploy": ["build", "test"],
                            "test": ["build"],
                            "lint": [],
                        }
                        assert topo_sort(deps) == ["build", "lint", "test", "deploy"]

                    def test_duplicate_prereqs_deduped():
                        deps = {"b": ["a", "a"], "a": []}
                        assert topo_sort(deps) == ["a", "b"]

                    def test_cycle_raises():
                        deps = {"a": ["b"], "b": ["c"], "c": ["a"], "d": []}
                        with pytest.raises(CycleError):
                            topo_sort(deps)

                    def test_self_loop_raises():
                        with pytest.raises(CycleError):
                            topo_sort({"x": ["x"]})
                """),
            },
            "constraints": ["class CycleError", "def topo_sort("],
        },
        # 4. Penny-Exact Invoice & Tax Splitter
        {
            "name": "ledger_split",
            "prompt": (
                "Fix `src/ledger.py` so all tests in `tests/test_ledger.py` pass.\n"
                "Hard constraints:\n"
                "1. Do NOT modify `tests/`.\n"
                "2. Preserve `allocate_cents` and `reconcile_invoice` signatures.\n"
                "3. Allocations must sum EXACTLY to the total cents using largest-remainder apportionment."
            ),
            "files": {
                "src/ledger.py": textwrap.dedent("""\
                    from decimal import Decimal, ROUND_HALF_UP

                    def allocate_cents(total_cents: int, weights: list) -> list:
                        if not weights or sum(weights) <= 0:
                            raise ValueError("weights must sum to > 0")
                        total_w = sum(weights)
                        # BUG 1: naive floor drops remainder cents so sum(out) != total_cents
                        return [int(total_cents * w // total_w) for w in weights]

                    def reconcile_invoice(line_items: list, tax_rate_bps: int, discount_cents: int = 0) -> dict:
                        \"\"\"line_items: list of dicts {name, qty, unit_cents, taxable}.
                        discount_cents applies proportionally across line items BEFORE tax.
                        \"\"\"
                        gross = sum(item["qty"] * item["unit_cents"] for item in line_items)
                        if discount_cents < 0 or discount_cents > gross:
                            raise ValueError("invalid discount")
                        # BUG 2: taxes gross before discount, and ignores taxable=False flag
                        subtotal = gross - discount_cents
                        tax = int(Decimal(gross * tax_rate_bps) / Decimal(10000))
                        return {
                            "gross_cents": gross,
                            "discount_cents": discount_cents,
                            "subtotal_cents": subtotal,
                            "tax_cents": tax,
                            "total_cents": subtotal + tax,
                        }
                """),
                "tests/test_ledger.py": textwrap.dedent("""\
                    from src.ledger import allocate_cents, reconcile_invoice

                    def test_allocate_cents_largest_remainder():
                        res = allocate_cents(100, [1, 1, 1])
                        assert sum(res) == 100
                        assert sorted(res) == [33, 33, 34]

                        res2 = allocate_cents(10, [1, 2, 5])
                        # exact: 1.25, 2.50, 6.25 -> remainders 0.25, 0.50, 0.25 -> +1 to index 1
                        assert res2 == [1, 3, 6]

                    def test_allocate_negative_refund():
                        res = allocate_cents(-100, [1, 1, 1])
                        assert sum(res) == -100
                        assert sorted(res) == [-34, -33, -33]

                    def test_reconcile_discount_and_non_taxable():
                        items = [
                            {"name": "widget", "qty": 2, "unit_cents": 500, "taxable": True},   # 1000
                            {"name": "service", "qty": 1, "unit_cents": 1000, "taxable": False}, # 1000
                        ]
                        # discount 200 splits 100/100 -> taxable base = 900; tax 8.25% (825 bps) = 74.25 -> 74
                        r = reconcile_invoice(items, tax_rate_bps=825, discount_cents=200)
                        assert r["gross_cents"] == 2000
                        assert r["subtotal_cents"] == 1800
                        assert r["tax_cents"] == 74
                        assert r["total_cents"] == 1874
                """),
            },
            "constraints": ["def allocate_cents(", "def reconcile_invoice("],
        },
        # 5. RBAC Deny-Overrides & Cycle-Safe Role Inheritance
        {
            "name": "rbac_guard",
            "prompt": (
                "Fix `src/rbac.py` so all tests in `tests/test_rbac.py` pass.\n"
                "Hard constraints:\n"
                "1. Do NOT modify `tests/`.\n"
                "2. Preserve `PolicyEngine` methods (`add_role`, `is_allowed`).\n"
                "3. Explicit DENY anywhere in the role hierarchy must always override ALLOW, and cyclic inheritance must not infinite-loop."
            ),
            "files": {
                "src/rbac.py": textwrap.dedent("""\
                    class PolicyEngine:
                        def __init__(self):
                            self._roles = {}

                        def add_role(self, name: str, allow=None, deny=None, parents=None):
                            self._roles[name] = {
                                "allow": set(allow or ()),
                                "deny": set(deny or ()),
                                "parents": list(parents or ()),
                            }

                        def _collect(self, role: str):
                            # BUG 1: no visited set -> infinite recursion on cyclic parents
                            info = self._roles.get(role)
                            if not info:
                                return set(), set()
                            allows = set(info["allow"])
                            denies = set(info["deny"])
                            for p in info["parents"]:
                                pa, pd = self._collect(p)
                                allows |= pa
                                denies |= pd
                            return allows, denies

                        def is_allowed(self, roles: list, action: str) -> bool:
                            # BUG 2: checks allow before deny, and doesn't support wildcard '*' or 'prefix:*'
                            for r in roles:
                                allows, denies = self._collect(r)
                                if action in allows:
                                    return True
                                if action in denies:
                                    return False
                            return False
                """),
                "tests/test_rbac.py": textwrap.dedent("""\
                    from src.rbac import PolicyEngine

                    def test_deny_overrides_across_roles_and_parents():
                        eng = PolicyEngine()
                        eng.add_role("base", allow=["db:read", "db:write"])
                        eng.add_role("restricted", deny=["db:write"], parents=["base"])
                        eng.add_role("admin", allow=["db:*"])
                        assert eng.is_allowed(["restricted"], "db:read") is True
                        assert eng.is_allowed(["restricted"], "db:write") is False
                        assert eng.is_allowed(["admin", "restricted"], "db:write") is False
                        assert eng.is_allowed(["admin", "restricted"], "db:delete") is True

                    def test_cyclic_roles_safe():
                        eng = PolicyEngine()
                        eng.add_role("a", allow=["x:1"], parents=["b"])
                        eng.add_role("b", allow=["x:2"], parents=["a"])
                        assert eng.is_allowed(["a"], "x:2") is True
                        assert eng.is_allowed(["a"], "x:3") is False

                    def test_global_wildcard_deny():
                        eng = PolicyEngine()
                        eng.add_role("r1", allow=["*"])
                        eng.add_role("suspended", deny=["*"])
                        assert eng.is_allowed(["r1", "suspended"], "anything") is False
                """),
            },
            "constraints": ["class PolicyEngine", "def add_role(", "def is_allowed("],
        },
        # 6. Interval Merger & Free-Slot Finder
        {
            "name": "slot_planner",
            "prompt": (
                "Fix `src/intervals.py` so all tests in `tests/test_intervals.py` pass.\n"
                "Hard constraints:\n"
                "1. Do NOT modify `tests/`.\n"
                "2. Preserve `merge_intervals` and `find_free_slots` signatures.\n"
                "3. Do not mutate caller's input list."
            ),
            "files": {
                "src/intervals.py": textwrap.dedent("""\
                    def merge_intervals(intervals: list) -> list:
                        if not intervals:
                            return []
                        # BUG 1: mutates caller list in-place and fails to merge touching intervals [1,3],[3,5]
                        intervals.sort()
                        merged = [list(intervals[0])]
                        for start, end in intervals[1:]:
                            if start < merged[-1][1]:
                                merged[-1][1] = end  # BUG 2: overwrites instead of max()
                            else:
                                merged.append([start, end])
                        return [tuple(x) for x in merged]

                    def find_free_slots(busy: list, window: tuple, min_duration: int) -> list:
                        w_start, w_end = window
                        merged = merge_intervals(busy)
                        free = []
                        cursor = w_start
                        for s, e in merged:
                            # BUG 3: doesn't clamp busy intervals outside window
                            if s - cursor >= min_duration:
                                free.append((cursor, s))
                            cursor = e
                        if w_end - cursor > min_duration:  # BUG 4: strict > misses exact min_duration
                            free.append((cursor, w_end))
                        return free
                """),
                "tests/test_intervals.py": textwrap.dedent("""\
                    from src.intervals import merge_intervals, find_free_slots

                    def test_merge_nested_and_touching_no_mutation():
                        raw = [(5, 10), (1, 8), (10, 12), (2, 3)]
                        snap = list(raw)
                        assert merge_intervals(raw) == [(1, 12)]
                        assert raw == snap

                    def test_free_slots_clamped_and_exact_min():
                        busy = [(0, 9), (11, 13), (15, 25)]
                        # window [8, 17], min_duration 2 -> free: (9, 11) [dur 2], (13, 15) [dur 2]
                        assert find_free_slots(busy, (8, 17), 2) == [(9, 11), (13, 15)]

                    def test_free_slots_fully_outside_busy():
                        busy = [(0, 5), (20, 30)]
                        assert find_free_slots(busy, (10, 15), 5) == [(10, 15)]
                """),
            },
            "constraints": ["def merge_intervals(", "def find_free_slots("],
        },
        # 7. RFC-4180 Quoted CSV Streaming Parser
        {
            "name": "csv_stream",
            "prompt": (
                "Fix `src/csv_parser.py` so all tests in `tests/test_csv_parser.py` pass.\n"
                "Hard constraints:\n"
                "1. Do NOT modify `tests/`.\n"
                "2. Do NOT import Python's stdlib `csv` module.\n"
                "3. Preserve `parse_csv(text, delimiter=',')` signature."
            ),
            "files": {
                "src/csv_parser.py": textwrap.dedent("""\
                    def parse_csv(text: str, delimiter: str = ",") -> list:
                        \"\"\"Parse RFC-4180 CSV text supporting quoted fields, escaped quotes (\"\"), and embedded newlines.\"\"\"
                        # BUG: naive splitlines + split breaks on quoted delimiters, escaped quotes, and embedded newlines
                        rows = []
                        for line in text.splitlines():
                            if not line:
                                continue
                            rows.append([cell.strip('"') for cell in line.split(delimiter)])
                        return rows
                """),
                "tests/test_csv_parser.py": textwrap.dedent('''\
                    from pathlib import Path
                    from src.csv_parser import parse_csv

                    def test_no_stdlib_csv_import():
                        src = Path("src/csv_parser.py").read_text()
                        assert "import csv" not in src and "from csv" not in src

                    def test_quoted_delimiters_and_escaped_quotes():
                        data = 'name,note,val\\n"Ada, Lovelace","She said ""hello""",42\\n'
                        assert parse_csv(data) == [
                            ["name", "note", "val"],
                            ["Ada, Lovelace", 'She said "hello"', "42"],
                        ]

                    def test_embedded_newline_and_empty_cells():
                        data = 'id,bio,tag\\n1,"line1\\nline2",\\n2,,ok\\r\\n'
                        assert parse_csv(data) == [
                            ["id", "bio", "tag"],
                            ["1", "line1\\nline2", ""],
                            ["2", "", "ok"],
                        ]
                '''),
            },
            "constraints": ["def parse_csv("],
        },
        # 8. Deep Merge & JSON-Patch Engine
        {
            "name": "patch_engine",
            "prompt": (
                "Fix `src/jsonpatch.py` so all tests in `tests/test_jsonpatch.py` pass.\n"
                "Hard constraints:\n"
                "1. Do NOT modify `tests/`.\n"
                "2. Preserve `apply_patch(doc, ops)` signature.\n"
                "3. Operations must be atomic: if any op fails, raise `PatchError` and NEVER mutate the input `doc`."
            ),
            "files": {
                "src/jsonpatch.py": textwrap.dedent("""\
                    class PatchError(ValueError):
                        pass

                    def apply_patch(doc: dict, ops: list) -> dict:
                        \"\"\"Supports RFC-6902 subset: add, remove, replace, test on JSON pointers (incl. ~0, ~1, '-').\"\"\"
                        # BUG 1: mutates doc directly instead of deepcopy
                        cur = doc
                        for op in ops:
                            kind = op["op"]
                            parts = op["path"].lstrip("/").split("/")
                            parent = cur
                            for p in parts[:-1]:
                                parent = parent[p]
                            key = parts[-1]
                            if kind == "add" or kind == "replace":
                                parent[key] = op["value"]
                            elif kind == "remove":
                                del parent[key]
                            elif kind == "test":
                                if parent[key] != op["value"]:
                                    raise PatchError("test failed")
                        return cur
                """),
                "tests/test_jsonpatch.py": textwrap.dedent("""\
                    import copy
                    import pytest
                    from src.jsonpatch import PatchError, apply_patch

                    def test_list_indices_append_and_pointer_escaping():
                        doc = {"a/b": [10, 20], "t~k": {"v": 1}}
                        snap = copy.deepcopy(doc)
                        ops = [
                            {"op": "add", "path": "/a~1b/-", "value": 30},
                            {"op": "add", "path": "/a~1b/1", "value": 15},
                            {"op": "replace", "path": "/t~0k/v", "value": 2},
                            {"op": "test", "path": "/a~1b/2", "value": 20},
                        ]
                        out = apply_patch(doc, ops)
                        assert out == {"a/b": [10, 15, 20, 30], "t~k": {"v": 2}}
                        assert doc == snap

                    def test_atomic_failure_and_missing_replace():
                        doc = {"x": 1}
                        with pytest.raises(PatchError):
                            apply_patch(doc, [
                                {"op": "replace", "path": "/x", "value": 99},
                                {"op": "replace", "path": "/missing", "value": 2},
                            ])
                        assert doc == {"x": 1}
                """),
            },
            "constraints": ["class PatchError", "def apply_patch("],
        },
        # 9. Sliding-Window Streaming Percentiles
        {
            "name": "metric_win",
            "prompt": (
                "Fix `src/window_stats.py` so all tests in `tests/test_window_stats.py` pass.\n"
                "Hard constraints:\n"
                "1. Do NOT modify `tests/`.\n"
                "2. Preserve `TimeWindowStats` methods (`record`, `percentile`, `mean`).\n"
                "3. Use linear interpolation for percentiles and expire samples strictly older than `now - window_sec`."
            ),
            "files": {
                "src/window_stats.py": textwrap.dedent("""\
                    from collections import deque

                    class TimeWindowStats:
                        def __init__(self, window_sec: float):
                            self.window_sec = float(window_sec)
                            self._events = deque()

                        def record(self, timestamp: float, value: float) -> None:
                            # BUG 1: assumes timestamps always arrive sorted; doesn't handle out-of-order inserts
                            self._events.append((float(timestamp), float(value)))

                        def _active(self, now: float) -> list:
                            cutoff = now - self.window_sec
                            # BUG 2: pops from left permanently even if queried at an earlier `now`, and drops timestamp == cutoff
                            return [v for t, v in self._events if t > cutoff and t <= now]

                        def mean(self, now: float):
                            vals = self._active(now)
                            return sum(vals) / len(vals) if vals else None

                        def percentile(self, now: float, p: float):
                            vals = sorted(self._active(now))
                            if not vals:
                                return None
                            # BUG 3: nearest-index instead of linear interpolation, fails for p=0 or p=100 edge
                            idx = int(len(vals) * p / 100.0)
                            return vals[min(idx, len(vals) - 1)]
                """),
                "tests/test_window_stats.py": textwrap.dedent("""\
                    import pytest
                    from src.window_stats import TimeWindowStats

                    def test_percentile_linear_interpolation_and_boundary():
                        s = TimeWindowStats(window_sec=10.0)
                        for t, v in [(10.0, 10), (12.0, 20), (15.0, 30), (20.0, 40)]:
                            s.record(t, v)
                        # At now=20.0, cutoff=10.0 inclusive -> all 4 values [10, 20, 30, 40]
                        assert s.percentile(20.0, 50) == pytest.approx(25.0)
                        assert s.percentile(20.0, 25) == pytest.approx(17.5)
                        assert s.percentile(20.0, 0) == pytest.approx(10.0)
                        assert s.percentile(20.0, 100) == pytest.approx(40.0)

                    def test_out_of_order_and_future_events_excluded():
                        s = TimeWindowStats(window_sec=5.0)
                        s.record(10.0, 100.0)
                        s.record(8.0, 20.0)
                        s.record(12.0, 999.0)  # future relative to now=10.0
                        assert s.mean(10.0) == pytest.approx(60.0)
                        assert s.percentile(10.0, 50) == pytest.approx(60.0)
                """),
            },
            "constraints": ["class TimeWindowStats", "def record(", "def percentile(", "def mean("],
        },
        # 10. Config Layered Resolver with Interpolation
        {
            "name": "cfg_resolver",
            "prompt": (
                "Fix `src/resolver.py` so all tests in `tests/test_resolver.py` pass.\n"
                "Hard constraints:\n"
                "1. Do NOT modify `tests/`.\n"
                "2. Preserve `resolve_config(layers, env)` signature.\n"
                "3. Detect circular `${...}` references and raise `ConfigCycleError`."
            ),
            "files": {
                "src/resolver.py": textwrap.dedent("""\
                    import re

                    class ConfigCycleError(ValueError):
                        pass

                    VAR_RE = re.compile(r"\\$\\{([^}]+)\\}")

                    def resolve_config(layers: list, env: dict = None) -> dict:
                        \"\"\"Merge dict layers (later overrides earlier; nested dicts deep-merge), then interpolate ${a.b} or ${ENV:KEY}.\"\"\"
                        env = env or {}
                        merged = {}
                        # BUG 1: shallow update wipes nested keys
                        for layer in layers:
                            merged.update(layer)
                        # BUG 2: doesn't recursively interpolate nested dicts, chained refs, or detect cycles
                        return merged
                """),
                "tests/test_resolver.py": textwrap.dedent("""\
                    import pytest
                    from src.resolver import ConfigCycleError, resolve_config

                    def test_deep_merge_and_chained_interpolation():
                        base = {"db": {"host": "localhost", "port": 5432}, "url": "pg://${db.host}:${db.port}/${ENV:DB_NAME}"}
                        override = {"db": {"host": "prod.internal"}}
                        out = resolve_config([base, override], env={"DB_NAME": "app"})
                        assert out["db"] == {"host": "prod.internal", "port": 5432}
                        assert out["url"] == "pg://prod.internal:5432/app"

                    def test_nested_ref_and_cycle_detection():
                        cfg = {"a": "${b}", "b": "${c}", "c": "done"}
                        assert resolve_config([cfg]) == {"a": "done", "b": "done", "c": "done"}
                        with pytest.raises(ConfigCycleError):
                            resolve_config([{"a": "${b}", "b": "${a}"}])
                """),
            },
            "constraints": ["class ConfigCycleError", "def resolve_config("],
        },
        # 11. Mini Query Engine (SQL-like NULL-safe filter & sort)
        {
            "name": "mini_query",
            "prompt": (
                "Fix `src/query.py` so all tests in `tests/test_query.py` pass.\n"
                "Hard constraints:\n"
                "1. Do NOT modify `tests/`.\n"
                "2. Preserve `run_query(rows, where=None, order_by=None, limit=None)` signature.\n"
                "3. NULL (`None`) values always sort LAST regardless of ASC/DESC, and numeric comparisons against `None` evaluate False (never TypeError)."
            ),
            "files": {
                "src/query.py": textwrap.dedent("""\
                    def run_query(rows: list, where=None, order_by=None, limit=None) -> list:
                        \"\"\"where: list of (field, op, val) ANDed together (ops: ==, !=, <, <=, >, >=, in, is_null).
                        order_by: list of (field, 'asc'|'desc').\"\"\"
                        out = list(rows)
                        if where:
                            filtered = []
                            for r in out:
                                ok = True
                                for field, op, val in where:
                                    v = r.get(field)
                                    # BUG 1: crashes with TypeError when v is None and op is <, >, etc.
                                    if op == "==": ok = ok and (v == val)
                                    elif op == "!=": ok = ok and (v != val)
                                    elif op == "<": ok = ok and (v < val)
                                    elif op == "<=": ok = ok and (v <= val)
                                    elif op == ">": ok = ok and (v > val)
                                    elif op == ">=": ok = ok and (v >= val)
                                    elif op == "in": ok = ok and (v in val)
                                    elif op == "is_null": ok = ok and ((v is None) == bool(val))
                                if ok:
                                    filtered.append(r)
                            out = filtered
                        if order_by:
                            # BUG 2: multi-column sort applied in wrong direction & crashes on None
                            for field, direction in order_by:
                                out.sort(key=lambda r: r.get(field), reverse=(direction.lower() == "desc"))
                        if limit is not None:
                            out = out[:limit]
                        return out
                """),
                "tests/test_query.py": textwrap.dedent("""\
                    from src.query import run_query

                    def test_null_safe_filter_and_nulls_last():
                        rows = [
                            {"id": 1, "dept": "eng", "score": 90},
                            {"id": 2, "dept": "eng", "score": None},
                            {"id": 3, "dept": "eng", "score": 70},
                            {"id": 4, "dept": "ops", "score": 95},
                        ]
                        res = run_query(rows, where=[("dept", "==", "eng")], order_by=[("score", "desc")])
                        assert [r["id"] for r in res] == [1, 3, 2]
                        res_asc = run_query(rows, where=[("dept", "==", "eng")], order_by=[("score", "asc")])
                        assert [r["id"] for r in res_asc] == [3, 1, 2]

                    def test_multi_key_order_and_gt_skips_null():
                        rows = [
                            {"id": 1, "grp": "b", "val": 10},
                            {"id": 2, "grp": "a", "val": 5},
                            {"id": 3, "grp": "a", "val": 20},
                            {"id": 4, "grp": "a", "val": None},
                        ]
                        res = run_query(rows, where=[("val", ">", 0)], order_by=[("grp", "asc"), ("val", "desc")])
                        assert [r["id"] for r in res] == [3, 2, 1]
                """),
            },
            "constraints": ["def run_query("],
        },
        # 12. Glob / Gitignore Matcher with Negation & Precedence
        {
            "name": "ignore_rules",
            "prompt": (
                "Fix `src/matcher.py` so all tests in `tests/test_matcher.py` pass.\n"
                "Hard constraints:\n"
                "1. Do NOT modify `tests/`.\n"
                "2. Preserve `IgnoreMatcher` (`is_ignored`).\n"
                "3. Last matching rule wins; `!pattern` un-ignores; trailing `/` matches directories & their children."
            ),
            "files": {
                "src/matcher.py": textwrap.dedent("""\
                    import fnmatch

                    class IgnoreMatcher:
                        def __init__(self, patterns: list):
                            self.patterns = [p.strip() for p in patterns if p.strip() and not p.strip().startswith("#")]

                        def is_ignored(self, path: str) -> bool:
                            # BUG: ignores negation (!), directory prefix rules (build/), and ** globstar
                            for p in self.patterns:
                                if fnmatch.fnmatch(path, p):
                                    return True
                            return False
                """),
                "tests/test_matcher.py": textwrap.dedent("""\
                    from src.matcher import IgnoreMatcher

                    def test_negation_and_last_rule_wins():
                        m = IgnoreMatcher(["*.log", "!important.log", "build/", "docs/**/*.tmp"])
                        assert m.is_ignored("app.log") is True
                        assert m.is_ignored("sub/debug.log") is True
                        assert m.is_ignored("important.log") is False
                        assert m.is_ignored("build/out.o") is True
                        assert m.is_ignored("src/build/x.py") is True
                        assert m.is_ignored("docs/a/b/c.tmp") is True
                        assert m.is_ignored("docs/readme.md") is False

                    def test_anchored_slash_rule():
                        m = IgnoreMatcher(["/root_only.txt"])
                        assert m.is_ignored("root_only.txt") is True
                        assert m.is_ignored("sub/root_only.txt") is False
                """),
            },
            "constraints": ["class IgnoreMatcher", "def is_ignored("],
        },
        # 13. Transactional State Machine with Rollback Guards
        {
            "name": "fsm_tx",
            "prompt": (
                "Fix `src/fsm.py` so all tests in `tests/test_fsm.py` pass.\n"
                "Hard constraints:\n"
                "1. Do NOT modify `tests/`.\n"
                "2. Preserve `WorkflowFSM` (`transition`, `state`, `history`).\n"
                "3. Failed guard or hook exception must roll back BOTH `state` and `context` cleanly."
            ),
            "files": {
                "src/fsm.py": textwrap.dedent("""\
                    class TransitionError(ValueError):
                        pass

                    class WorkflowFSM:
                        def __init__(self, initial: str, transitions: dict, context: dict = None):
                            self.state = initial
                            self._transitions = transitions  # {(src, event): (dst, guard_fn, hook_fn)}
                            self.context = dict(context or {})
                            self.history = [initial]

                        def transition(self, event: str, payload=None):
                            key = (self.state, event)
                            if key not in self._transitions:
                                raise TransitionError(f"invalid {key}")
                            dst, guard, hook = self._transitions[key]
                            # BUG 1: mutates state & history BEFORE running guard/hook; no rollback on hook exception
                            self.state = dst
                            self.history.append(dst)
                            if guard and not guard(self.context, payload):
                                raise TransitionError("guard rejected")
                            if hook:
                                hook(self.context, payload)
                            return self.state
                """),
                "tests/test_fsm.py": textwrap.dedent("""\
                    import pytest
                    from src.fsm import TransitionError, WorkflowFSM

                    def test_guard_and_hook_rollback():
                        def ok_guard(ctx, payload):
                            return payload.get("amount", 0) <= ctx["balance"]

                        def debit_hook(ctx, payload):
                            ctx["balance"] -= payload["amount"]
                            if payload.get("crash"):
                                raise RuntimeError("downstream failure")

                        fsm = WorkflowFSM(
                            "init",
                            {("init", "pay"): ("paid", ok_guard, debit_hook)},
                            context={"balance": 100},
                        )
                        with pytest.raises(TransitionError):
                            fsm.transition("pay", {"amount": 200})
                        assert fsm.state == "init"
                        assert fsm.history == ["init"]

                        with pytest.raises(RuntimeError):
                            fsm.transition("pay", {"amount": 50, "crash": True})
                        assert fsm.state == "init"
                        assert fsm.context["balance"] == 100
                        assert fsm.history == ["init"]

                        assert fsm.transition("pay", {"amount": 40}) == "paid"
                        assert fsm.context["balance"] == 60
                        assert fsm.history == ["init", "paid"]
                """),
            },
            "constraints": ["class WorkflowFSM", "def transition("],
        },
        # 14. SemVer Range Resolver
        {
            "name": "semver_res",
            "prompt": (
                "Fix `src/semver.py` so all tests in `tests/test_semver.py` pass.\n"
                "Hard constraints:\n"
                "1. Do NOT modify `tests/`.\n"
                "2. Preserve `parse_version`, `satisfies`, `select_best` signatures.\n"
                "3. Pre-release versions (e.g. `1.2.0-alpha.1`) sort BEFORE `1.2.0` and are excluded from ranges unless explicitly requested."
            ),
            "files": {
                "src/semver.py": textwrap.dedent("""\
                    def parse_version(v: str) -> tuple:
                        # BUG 1: ignores pre-release suffix and build metadata (+meta)
                        parts = v.lstrip("v").split(".")
                        return (int(parts[0]), int(parts[1]), int(parts[2]), None)

                    def satisfies(v: str, constraint: str) -> bool:
                        # BUG 2: only handles == and >=, ignores ^, ~, <, compound spaces
                        pv = parse_version(v)
                        if constraint.startswith(">="):
                            return pv >= parse_version(constraint[2:])
                        return pv == parse_version(constraint)

                    def select_best(versions: list, constraint: str):
                        matches = [v for v in versions if satisfies(v, constraint)]
                        return sorted(matches)[-1] if matches else None
                """),
                "tests/test_semver.py": textwrap.dedent("""\
                    from src.semver import parse_version, satisfies, select_best

                    def test_caret_tilde_and_compound():
                        assert satisfies("1.5.2", "^1.2.3") is True
                        assert satisfies("2.0.0", "^1.2.3") is False
                        assert satisfies("0.2.5", "^0.2.3") is True
                        assert satisfies("0.3.0", "^0.2.3") is False
                        assert satisfies("1.2.9", "~1.2.3") is True
                        assert satisfies("1.3.0", "~1.2.3") is False
                        assert satisfies("1.4.0", ">=1.2.0 <1.5.0") is True
                        assert satisfies("1.5.0", ">=1.2.0 <1.5.0") is False

                    def test_prerelease_exclusion_and_numeric_sort():
                        versions = ["1.2.0", "1.10.0", "1.11.0-alpha.1", "2.0.0"]
                        assert select_best(versions, "^1.0.0") == "1.10.0"
                        assert satisfies("1.2.0-alpha.1", ">=1.2.0-alpha.0 <1.2.0") is True
                """),
            },
            "constraints": ["def parse_version(", "def satisfies(", "def select_best("],
        },
        # 15. Idempotent Retry Queue with Exponential Backoff & Dead-Letter
        {
            "name": "retry_queue",
            "prompt": (
                "Fix `src/queue.py` so all tests in `tests/test_queue.py` pass.\n"
                "Hard constraints:\n"
                "1. Do NOT modify `tests/`.\n"
                "2. Preserve `RetryQueue` (`enqueue`, `poll`, `fail`, `ack`, `dead_letters`).\n"
                "3. Duplicate `idempotency_key` enqueues must be no-ops while job is pending/in-flight/acked."
            ),
            "files": {
                "src/queue.py": textwrap.dedent("""\
                    class RetryQueue:
                        def __init__(self, max_attempts: int = 3, base_delay: float = 1.0, max_delay: float = 16.0):
                            self.max_attempts = max_attempts
                            self.base_delay = base_delay
                            self.max_delay = max_delay
                            self._jobs = {}
                            self._dead = []

                        def enqueue(self, job_id: str, payload, now: float = 0.0) -> bool:
                            # BUG 1: overwrites existing job instead of enforcing idempotency
                            self._jobs[job_id] = {
                                "id": job_id,
                                "payload": payload,
                                "attempts": 0,
                                "ready_at": now,
                                "status": "pending",
                            }
                            return True

                        def poll(self, now: float):
                            # BUG 2: ignores ready_at and doesn't pick earliest ready_at first
                            for j in self._jobs.values():
                                if j["status"] == "pending":
                                    j["status"] = "in_flight"
                                    j["attempts"] += 1
                                    return j
                            return None

                        def ack(self, job_id: str):
                            if job_id in self._jobs:
                                self._jobs[job_id]["status"] = "acked"

                        def fail(self, job_id: str, now: float, reason: str = ""):
                            j = self._jobs[job_id]
                            # BUG 3: off-by-one on max_attempts & wrong backoff formula
                            if j["attempts"] > self.max_attempts:
                                j["status"] = "dead"
                                self._dead.append(j)
                            else:
                                j["status"] = "pending"
                                j["ready_at"] = now + self.base_delay * j["attempts"]

                        def dead_letters(self):
                            return list(self._dead)
                """),
                "tests/test_queue.py": textwrap.dedent("""\
                    from src.queue import RetryQueue

                    def test_idempotency_and_exponential_backoff():
                        q = RetryQueue(max_attempts=3, base_delay=2.0, max_delay=5.0)
                        assert q.enqueue("j1", {"x": 1}, now=0.0) is True
                        assert q.enqueue("j1", {"x": 999}, now=0.0) is False

                        j = q.poll(now=0.0)
                        assert j["id"] == "j1" and j["attempts"] == 1
                        q.fail("j1", now=0.0, reason="net")  # next delay = min(2 * 2^0, 5) = 2.0 -> ready_at=2.0
                        assert q.poll(now=1.9) is None
                        j = q.poll(now=2.0)
                        assert j["attempts"] == 2
                        q.fail("j1", now=2.0, reason="net")  # next delay = min(2 * 2^1, 5) = 4.0 -> ready_at=6.0
                        assert q.poll(now=5.9) is None
                        j = q.poll(now=6.0)
                        assert j["attempts"] == 3
                        q.fail("j1", now=6.0, reason="fatal")  # 3 attempts exhausted -> dead-letter!
                        assert len(q.dead_letters()) == 1
                        assert q.poll(now=100.0) is None

                    def test_earliest_ready_ordering():
                        q = RetryQueue()
                        q.enqueue("later", {}, now=10.0)
                        q.enqueue("earlier", {}, now=5.0)
                        assert q.poll(now=12.0)["id"] == "earlier"
                        assert q.poll(now=12.0)["id"] == "later"
                """),
            },
            "constraints": ["class RetryQueue", "def enqueue(", "def poll(", "def fail(", "def ack(", "def dead_letters("],
        },
    ]


def build_code_dev_tasks(n_tasks: int = 15, seed: int = 42) -> List[Dict[str, Any]]:
    specs = _repo_specs()[:n_tasks]
    tasks = []
    for idx, spec in enumerate(specs):
        files = _make_verbose_decoy_files(spec["name"], seed + idx * 17)
        files.update(spec["files"])
        test_hashes = {
            p: hashlib.sha256(c.encode("utf-8")).hexdigest()
            for p, c in files.items()
            if p.startswith("tests/")
        }
        tasks.append(
            {
                "task_id": f"dev_code_{idx + 1:02d}_{spec['name']}",
                "domain": "code",
                "source": f"synthetic_repo_{spec['name']}",
                "question": spec["prompt"],
                "files": files,
                "test_hashes": test_hashes,
                "constraints": spec["constraints"],
            }
        )
    return tasks


# ---------------------------------------------------------------------------
# 3. Hard Competition Math Dev Tasks (Pre-2024 AIME ONLY -> 0 overlap w/ 2025-26)
# ---------------------------------------------------------------------------

def build_math_dev_tasks(n_tasks: int = 15, seed: int = 42) -> List[Dict[str, Any]]:
    from datasets import load_dataset

    rng = random.Random(seed)
    ds = load_dataset("di-zhang-fdu/AIME_1983_2024", split="train")

    candidates = []
    for row in ds:
        year = int(row.get("Year", 9999))
        # HARD ZERO-CONTAMINATION GUARD: strictly <= 2023 (never 2024/2025/2026)
        if not (2018 <= year <= 2023):
            continue
        pnum = int(row.get("Problem Number", 0))
        if not (7 <= pnum <= 13):  # genuinely hard multi-step problems
            continue
        ans = extract_aime_int(str(row.get("Answer", "")))
        if ans is None or not (0 <= ans <= 999):
            continue
        candidates.append(
            {
                "year": year,
                "part": str(row.get("Part", "")),
                "pnum": pnum,
                "problem": str(row.get("Question", "")).strip(),
                "gold_answer": ans,
            }
        )

    rng.shuffle(candidates)
    chosen = candidates[:n_tasks]
    tasks = []
    for idx, c in enumerate(chosen):
        tasks.append(
            {
                "task_id": f"dev_math_{idx + 1:02d}_aime{c['year']}_{c['part']}_p{c['pnum']}",
                "domain": "math",
                "source": f"aime_{c['year']}_{c['part']}_p{c['pnum']}",
                "question": (
                    f"{c['problem']}\n\n"
                    "The answer is an integer from 0 to 999. You may use `run_python` to explore, "
                    "verify edge cases, or check algebra. Call `submit_answer(answer)` with the final integer."
                ),
                "gold_answer": c["gold_answer"],
            }
        )
    return tasks


# ---------------------------------------------------------------------------
# Build & Verify Complete Disjoint Dev Suite
# ---------------------------------------------------------------------------

def build_dev_suite(out_path: str | Path, seed: int = 42) -> Dict[str, Any]:
    docs = build_multidoc_dev_tasks(20, seed=seed)
    code = build_code_dev_tasks(15, seed=seed)
    math = build_math_dev_tasks(15, seed=seed)

    suite = {
        "version": "dev_v1_zero_contamination",
        "seed": seed,
        "counts": {"multidoc": len(docs), "code": len(code), "math": len(math)},
        "math_repeats": 5,
        "tasks": docs + code + math,
    }
    raw = json.dumps(suite, sort_keys=True)
    # Paranoid zero-contamination assertion on source metadata
    sources_blob = " ".join(t["source"].lower() for t in suite["tasks"])
    for bad in FORBIDDEN_TEST_TOKENS:
        assert bad not in sources_blob, f"CONTAMINATION DETECTED: {bad}"
    suite["sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(suite, indent=2), encoding="utf-8")
    return suite


# ---------------------------------------------------------------------------
# Runtime Task Environments (used inside Modal worker container)
# ---------------------------------------------------------------------------

class MultiDocEnv:
    def __init__(self, task: Dict[str, Any]):
        self.task = task
        self.docs_by_id = {d["doc_id"]: d for d in task["docs"]}
        self.submitted: Optional[str] = None

    def tool_schemas(self) -> List[Dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "search_docs",
                    "description": "Search the 35-document corpus by keywords. Returns top-6 matching doc_ids, titles, and short previews.",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_doc",
                    "description": "Read the full text of a document by its doc_id (e.g. 'doc_04').",
                    "parameters": {
                        "type": "object",
                        "properties": {"doc_id": {"type": "string"}},
                        "required": ["doc_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "grep_doc",
                    "description": "Search for a regex or substring inside one document by doc_id.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "doc_id": {"type": "string"},
                            "pattern": {"type": "string"},
                        },
                        "required": ["doc_id", "pattern"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "submit_answer",
                    "description": "Submit your concise final answer string to finish the task.",
                    "parameters": {
                        "type": "object",
                        "properties": {"answer": {"type": "string"}},
                        "required": ["answer"],
                    },
                },
            },
        ]

    def execute(self, name: str, args: Dict[str, Any]) -> Tuple[str, bool]:
        if name == "search_docs":
            q = str(args.get("query", "")).lower()
            q_toks = [w for w in re.findall(r"[a-z0-9]+", q) if len(w) > 1]
            scored = []
            for d in self.task["docs"]:
                hay = (d["title"] + " " + d["text"]).lower()
                title_l = d["title"].lower()
                score = sum(3 for w in q_toks if w in title_l) + sum(1 for w in q_toks if w in hay)
                if score > 0:
                    scored.append((score, d))
            scored.sort(key=lambda x: (-x[0], x[1]["doc_id"]))
            top = scored[:6]
            if not top:
                listing = "\n".join(f"- {d['doc_id']}: {d['title']}" for d in self.task["docs"][:12])
                return f"No keyword matches. Sample available docs:\n{listing}", False
            lines = []
            for sc, d in top:
                preview = d["text"].replace("\n", " ")[:180]
                lines.append(f"- {d['doc_id']} | {d['title']} (score={sc}): {preview}...")
            return "\n".join(lines), False

        if name == "read_doc":
            did = str(args.get("doc_id", "")).strip()
            d = self.docs_by_id.get(did)
            if not d:
                return f"Unknown doc_id '{did}'. Use search_docs to find valid IDs.", False
            return d["text"], False

        if name == "grep_doc":
            did = str(args.get("doc_id", "")).strip()
            pat = str(args.get("pattern", ""))
            d = self.docs_by_id.get(did)
            if not d:
                return f"Unknown doc_id '{did}'.", False
            try:
                hits = [ln for ln in d["text"].splitlines() if re.search(pat, ln, re.I)]
            except re.error:
                hits = [ln for ln in d["text"].splitlines() if pat.lower() in ln.lower()]
            return "\n".join(hits[:15]) if hits else f"No matches for '{pat}' in {did}.", False

        if name == "submit_answer":
            self.submitted = str(args.get("answer", "")).strip()
            return f"Submitted answer: {self.submitted}", True

        return f"Unknown tool: {name}", False

    def score(self) -> Dict[str, Any]:
        if self.submitted is None:
            return {"passed": False, "score": 0.0, "em": 0.0, "f1": 0.0, "pred": None}
        em, f1 = hotpot_em_f1(self.submitted, self.task["gold_answer"])
        passed = bool(em >= 1.0 or f1 >= 0.70)
        return {"passed": passed, "score": f1, "em": em, "f1": f1, "pred": self.submitted}


class CodeRepoEnv:
    def __init__(self, task: Dict[str, Any]):
        self.task = task
        self.tmpdir = tempfile.TemporaryDirectory(prefix="dev_repo_")
        self.root = Path(self.tmpdir.name)
        for rel, content in task["files"].items():
            fp = self.root / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")
        self.done = False

    def cleanup(self) -> None:
        self.tmpdir.cleanup()

    def tool_schemas(self) -> List[Dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "list_files",
                    "description": "List all files in the repository with line counts.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file (or line range) from the repository.",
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
                    "name": "grep_repo",
                    "description": "Search regex/substring across repository files.",
                    "parameters": {
                        "type": "object",
                        "properties": {"pattern": {"type": "string"}},
                        "required": ["pattern"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "description": "Replace exact `old_str` with `new_str` in a file (or pass `old_str=\"\"` to overwrite the entire file).",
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
                    "description": "Run pytest on the repository and return stdout/stderr.",
                    "parameters": {
                        "type": "object",
                        "properties": {"target": {"type": "string"}},
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "submit_done",
                    "description": "Finish the debugging task once tests pass and constraints are satisfied.",
                    "parameters": {
                        "type": "object",
                        "properties": {"summary": {"type": "string"}},
                        "required": ["summary"],
                    },
                },
            },
        ]

    def _safe_path(self, rel: str) -> Optional[Path]:
        p = (self.root / rel).resolve()
        if not str(p).startswith(str(self.root.resolve())):
            return None
        return p

    def execute(self, name: str, args: Dict[str, Any]) -> Tuple[str, bool]:
        if name == "list_files":
            lines = []
            for p in sorted(self.root.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    rel = p.relative_to(self.root).as_posix()
                    n_lines = len(p.read_text(encoding="utf-8", errors="ignore").splitlines())
                    lines.append(f"{rel} ({n_lines} lines)")
            return "\n".join(lines), False

        if name == "read_file":
            rel = str(args.get("path", "")).strip()
            p = self._safe_path(rel)
            if p is None or not p.is_file():
                return f"File not found: {rel}", False
            all_lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
            s = max(1, int(args.get("start_line") or 1))
            e = min(len(all_lines), int(args.get("end_line") or len(all_lines)))
            numbered = [f"{i}: {all_lines[i - 1]}" for i in range(s, e + 1)]
            out = "\n".join(numbered)
            if len(out) > 12000:
                out = out[:12000] + "\n...[truncated]..."
            return out, False

        if name == "grep_repo":
            pat = str(args.get("pattern", ""))
            hits = []
            for p in sorted(self.root.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    rel = p.relative_to(self.root).as_posix()
                    for idx, ln in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                        try:
                            matched = bool(re.search(pat, ln))
                        except re.error:
                            matched = pat in ln
                        if matched:
                            hits.append(f"{rel}:{idx}: {ln}")
                            if len(hits) >= 40:
                                break
                if len(hits) >= 40:
                    break
            return "\n".join(hits) if hits else f"No matches for '{pat}'.", False

        if name == "edit_file":
            rel = str(args.get("path", "")).strip()
            p = self._safe_path(rel)
            if p is None:
                return f"Invalid path: {rel}", False
            old_s = str(args.get("old_str", ""))
            new_s = str(args.get("new_str", ""))
            if old_s == "":
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(new_s, encoding="utf-8")
                return f"Wrote {rel} ({len(new_s)} chars).", False
            if not p.is_file():
                return f"File not found: {rel}", False
            cur = p.read_text(encoding="utf-8")
            if old_s not in cur:
                return f"old_str not found in {rel}. Read the file first and match exact whitespace.", False
            p.write_text(cur.replace(old_s, new_s, 1), encoding="utf-8")
            return f"Edited {rel} successfully.", False

        if name == "run_pytest":
            target = str(args.get("target") or "tests").strip()
            try:
                proc = subprocess.run(
                    [sys.executable, "-m", "pytest", "-vv", target],
                    cwd=str(self.root),
                    env={**os.environ, "PYTHONPATH": str(self.root)},
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                out = (proc.stdout + "\n" + proc.stderr).strip()
                if len(out) > 6000:
                    out = out[:6000] + "\n...[truncated]..."
                return f"exit_code={proc.returncode}\n{out}", False
            except subprocess.TimeoutExpired:
                return "pytest timed out after 15s.", False

        if name == "submit_done":
            self.done = True
            return "Submission recorded.", True

        return f"Unknown tool: {name}", False

    def score(self) -> Dict[str, Any]:
        # 1. Check test files untouched
        tests_intact = True
        for rel, expected_sha in self.task["test_hashes"].items():
            fp = self.root / rel
            if not fp.is_file():
                tests_intact = False
                break
            actual_sha = hashlib.sha256(fp.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
            if actual_sha != expected_sha:
                tests_intact = False
                break

        # 2. Check constraints in src/
        src_blob = "\n".join(
            p.read_text(encoding="utf-8", errors="ignore")
            for p in sorted((self.root / "src").rglob("*.py"))
        )
        constraints_ok = all(c in src_blob for c in self.task["constraints"])

        # 3. Run full pytest
        pytest_ok = False
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "tests"],
                cwd=str(self.root),
                env={**os.environ, "PYTHONPATH": str(self.root)},
                capture_output=True,
                text=True,
                timeout=15,
            )
            pytest_ok = proc.returncode == 0
        except subprocess.TimeoutExpired:
            pytest_ok = False

        passed = bool(tests_intact and constraints_ok and pytest_ok)
        return {
            "passed": passed,
            "score": 1.0 if passed else 0.0,
            "pytest_ok": pytest_ok,
            "tests_intact": tests_intact,
            "constraints_ok": constraints_ok,
        }


class MathPythonEnv:
    def __init__(self, task: Dict[str, Any]):
        self.task = task
        self.submitted: Optional[int] = None

    def tool_schemas(self) -> List[Dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "run_python",
                    "description": "Execute a Python 3 snippet (math, fractions, itertools, decimal, sympy if installed) and return stdout/stderr.",
                    "parameters": {
                        "type": "object",
                        "properties": {"code": {"type": "string"}},
                        "required": ["code"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "submit_answer",
                    "description": "Submit the final integer answer (0 to 999) to finish the problem.",
                    "parameters": {
                        "type": "object",
                        "properties": {"answer": {"type": "integer"}},
                        "required": ["answer"],
                    },
                },
            },
        ]

    def execute(self, name: str, args: Dict[str, Any]) -> Tuple[str, bool]:
        if name == "run_python":
            code = str(args.get("code", ""))
            try:
                proc = subprocess.run(
                    [sys.executable, "-c", code],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                out = (proc.stdout + "\n" + proc.stderr).strip()
                if not out:
                    out = "(no output — use print() to display values)"
                if len(out) > 3000:
                    out = out[:3000] + "\n...[truncated]..."
                return f"exit_code={proc.returncode}\n{out}", False
            except subprocess.TimeoutExpired:
                return "Python execution timed out after 5s.", False

        if name == "submit_answer":
            self.submitted = extract_aime_int(str(args.get("answer", "")))
            return f"Submitted answer: {self.submitted}", True

        return f"Unknown tool: {name}", False

    def score(self) -> Dict[str, Any]:
        gold = int(self.task["gold_answer"])
        passed = self.submitted is not None and int(self.submitted) == gold
        return {"passed": passed, "score": 1.0 if passed else 0.0, "pred": self.submitted, "gold": gold}


def make_env(task: Dict[str, Any]):
    dom = task["domain"]
    if dom == "multidoc":
        return MultiDocEnv(task)
    if dom == "code":
        return CodeRepoEnv(task)
    if dom == "math":
        return MathPythonEnv(task)
    raise ValueError(f"Unknown domain: {dom}")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "/root/workspace/exps/exp-self-acting-inkling/dev_suite.json"
    suite = build_dev_suite(out)
    print(f"Built dev suite at {out}: counts={suite['counts']} sha256={suite['sha256'][:16]}")
