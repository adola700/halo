#!/usr/bin/env python3
"""Three-Arm Context Management Harness for Inkling-2-Mini (vLLM OpenAI API).

Arms (apples-to-apples under identical hard context budget B in {8192, 16384}):
  1. harness_auto : Standard wrapper auto-compacts older events at >= 80% budget.
  2. nooa_middle  : NVIDIA arXiv:2611.34147 prompted baseline (collapse_events(start, end) + reopen_event).
  3. self_acting  : Our KV-Cache-Exact self-tools:
                    - collapse_tail(from_event_id, summary_text)   [100% prefix cache hit]
                    - fork_subtask(goal, plan)                     [copy-on-write KV branch]
                    - reopen_or_grep(event_id_or_query)            [100% append-only recall, fixes SWA-1024]
                    - pin_ledger(active_rules, tried_and_failed, key_findings) [append-only anti-loop state]

Hardware-exact KV telemetry:
  Logs vLLM's exact `usage.prompt_tokens` and `usage.prompt_tokens_details.cached_tokens`
  on every request (including auto-compact & fork_subtask calls — zero hidden compute!).
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from dev_tasks import extract_aime_int, make_env

SELF_TOOLS_NOOA = [
    {
        "type": "function",
        "function": {
            "name": "collapse_events",
            "description": "Compact event IDs [start_id..end_id] into summary_text; originals archived.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_id": {"type": "integer"},
                    "end_id": {"type": "integer"},
                    "summary_text": {"type": "string"},
                },
                "required": ["start_id", "end_id", "summary_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reopen_event",
            "description": "Fetch verbatim text of archived event_id.",
            "parameters": {
                "type": "object",
                "properties": {"event_id": {"type": "integer"}},
                "required": ["event_id"],
            },
        },
    },
]

SELF_TOOLS_OURS = [
    {
        "type": "function",
        "function": {
            "name": "collapse_tail",
            "description": "Prefix-cache-exact rewind: collapse events [from_event_id..NOW] into summary_text (originals archived).",
            "parameters": {
                "type": "object",
                "properties": {
                    "from_event_id": {"type": "integer"},
                    "summary_text": {"type": "string"},
                },
                "required": ["from_event_id", "summary_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fork_subtask",
            "description": "Run a 1-4 step noisy exploration in an isolated KV-prefix child; returns only compact verdict.",
            "parameters": {
                "type": "object",
                "properties": {
                    "goal": {"type": "string"},
                    "hint": {"type": "string"},
                },
                "required": ["goal"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reopen_or_grep",
            "description": "Append-only recall: fetch archived event_id or grep query across all past events.",
            "parameters": {
                "type": "object",
                "properties": {
                    "event_id": {"type": "integer"},
                    "query": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pin_ledger",
            "description": "Append-only tail note of active_rules, tried_and_failed, and key_findings.",
            "parameters": {
                "type": "object",
                "properties": {
                    "active_rules": {"type": "string"},
                    "tried_and_failed": {"type": "string"},
                    "key_findings": {"type": "string"},
                },
                "required": ["key_findings"],
            },
        },
    },
]

SELF_TOOL_NAMES = {
    "collapse_events",
    "reopen_event",
    "collapse_tail",
    "fork_subtask",
    "reopen_or_grep",
    "pin_ledger",
}


@dataclass
class TurnEvent:
    event_id: int
    label: str  # e.g. "e3" or "e2..e5"
    messages: List[Dict[str, Any]]
    raw_text: str
    is_summary: bool = False
    archived_ids: List[int] = field(default_factory=list)


def _est_chars(messages: List[Dict[str, Any]]) -> int:
    total = 0
    for m in messages:
        total += len(str(m.get("content") or "")) + 24
        if m.get("tool_calls"):
            total += len(json.dumps(m["tool_calls"]))
    return total


def _parse_eid(val: Any, default: int = 1) -> int:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    m = re.search(r"-?\d+", str(val or ""))
    return int(m.group(0)) if m else default


def _flatten_event_text(messages: List[Dict[str, Any]]) -> str:
    parts = []
    for m in messages:
        role = m.get("role", "")
        if m.get("content"):
            parts.append(f"[{role}] {m['content']}")
        if m.get("tool_calls"):
            for tc in m["tool_calls"]:
                fn = tc.get("function", {})
                parts.append(f"[tool_call] {fn.get('name')}({fn.get('arguments')})")
    return "\n".join(parts)


def call_vllm(
    base_url: str,
    model: str,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    max_tokens: int = 1280,
    temperature: float = 0.2,
    seed: int = 42,
    timeout_s: int = 180,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "chat_template_kwargs": {"reasoning_effort": "medium"},
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    last_err = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="ignore")
            last_err = f"HTTP {e.code}: {body[:400]}"
            if e.code == 400:
                raise RuntimeError(last_err)
            time.sleep(1.5 * (attempt + 1))
        except Exception as e:
            last_err = str(e)
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"vLLM call failed after 3 attempts: {last_err}")


def _extract_usage(resp: Dict[str, Any]) -> Tuple[int, int, int]:
    u = resp.get("usage") or {}
    pt = int(u.get("prompt_tokens") or 0)
    ct = int(u.get("completion_tokens") or 0)
    details = u.get("prompt_tokens_details") or {}
    cached = int(details.get("cached_tokens") or 0)
    return pt, cached, ct


def _system_prompt(arm: str, domain: str, max_prompt_tokens: int) -> str:
    domain_hint = {
        "multidoc": (
            "You are a precise research agent working over a 35-document corpus. "
            "Use `search_docs`, `read_doc`, and `grep_doc` to verify multi-hop facts, "
            "then call `submit_answer` with the concise exact answer."
        ),
        "code": (
            "You are a precise software-engineering agent debugging a Python repository. "
            "Inspect files and `run_pytest`, fix all bugs cleanly while obeying EVERY hard constraint "
            "(never modify `tests/`), re-run `run_pytest` to confirm 0 failures, then call `submit_done`."
        ),
        "math": (
            "You are an expert competition math solver. Use `run_python` to test hypotheses, "
            "compute exact values, or verify derivations. When confident, call `submit_answer` with the integer (0-999)."
        ),
    }[domain]

    base = (
        f"{domain_hint}\n"
        f"Context budget: your prompt is strictly capped at {max_prompt_tokens} tokens. "
        "Each turn is tagged with an event ID like [Event e3] and shows current context usage."
    )

    if arm == "harness_auto":
        return base + "\nIf context gets full, the harness automatically summarizes older events."

    if arm == "nooa_middle":
        return (
            base
            + "\nYou manage your own context using `collapse_events(start_id, end_id, summary_text)` "
            "and `reopen_event(event_id)`. Consider compacting completed/noisy event ranges once context "
            "usage approaches 75-85% so you never hit the limit. Keep critical facts, filenames, "
            "constraints, and verified numbers inside your summary_text."
        )

    if arm == "self_acting":
        return (
            base
            + "\nContext tools (KV-cache exact):\n"
            "- `collapse_tail(from_event_id, summary_text)`: fold noisy/dead-end tail into a compact lesson at 75-85% usage or after a dead-end.\n"
            "- `fork_subtask(goal, hint)`: delegate noisy file/log/search probes to a 1-4 step child branch.\n"
            "- `reopen_or_grep(event_id, query)`: recall archived events or grep past turns verbatim.\n"
            "- `pin_ledger(active_rules, tried_and_failed, key_findings)`: pin rules & failed edits at tail so you never loop."
        )

    if arm == "proactive_self_acting":
        return (
            base
            + "\nProactive Working-Memory Discipline (DO NOT wait for context to fill up — keep active context lean ~4K-10K tok!):\n"
            "- `collapse_tail(from_event_id, summary_text)`: IMMEDIATELY fold ONLY the last 1-4 noisy/dead-end turns "
            "(e.g., a long `read_file`, verbose `grep_repo`, or failed `run_pytest` traceback) into exact `file:lines`, "
            "root cause, and failed-attempt lesson. NEVER wipe verified earlier milestones with `from_event_id=1`.\n"
            "- `fork_subtask(goal, hint)`: Run noisy multi-file searches or test probes in a 1-4 step child branch; only the verdict enters main context.\n"
            "- `reopen_or_grep(event_id, query)`: Append-only exact recall from archived turns if you ever need verbatim lines.\n"
            "- `pin_ledger(active_rules, tried_and_failed, key_findings)`: Pin exact rules & tried-and-failed edits at the tail.\n"
            "- Act decisively: once you locate the buggy lines, fold noisy exploration and make your first `edit_file` + `run_pytest` early."
        )

    raise ValueError(f"Unknown arm: {arm}")


def run_episode(
    task: Dict[str, Any],
    arm: str,
    budget_tokens: int,
    base_url: str,
    model: str,
    seed: int = 42,
    max_turns: int = 18,
    temperature: float = 0.2,
    env_override: Any = None,
    return_trace: bool = False,
    dynamic_max_tokens: bool = False,
) -> Dict[str, Any]:
    """Run one complete multi-turn agent episode under the chosen context arm & budget."""
    t0 = time.time()
    env = env_override if env_override is not None else make_env(task)
    reserve_gen = 1024 if budget_tokens <= 4096 else (2048 if budget_tokens <= 16384 else 2560)
    max_prompt_tokens = max(2048, budget_tokens - reserve_gen)
    task_tools = env.tool_schemas()

    if arm == "harness_auto":
        tools = task_tools
    elif arm == "nooa_middle":
        tools = task_tools + SELF_TOOLS_NOOA
    elif arm in ("self_acting", "proactive_self_acting"):
        tools = task_tools + SELF_TOOLS_OURS
    else:
        raise ValueError(f"Unknown arm: {arm}")

    sys_msg = {"role": "system", "content": _system_prompt(arm, task["domain"], max_prompt_tokens)}
    user_msg = {"role": "user", "content": f"[Task]\n{task['question']}"}

    events: List[TurnEvent] = []
    archive: Dict[int, str] = {}
    next_event_id = 1

    # Dynamic char->token ratio calibrated from vLLM's exact usage
    chars_per_token = 3.5
    tool_schema_overhead_tok = 350 + 90 * len(tools)

    # Telemetry
    total_prompt_tok = 0
    total_cached_tok = 0
    total_lcp_cached_tok = 0
    total_completion_tok = 0
    vllm_calls = 0
    cached_prefixes: List[List[str]] = []  # Prefix-tree pool of serialized messages seen so far (models APC/Radix/MLX)
    raw_usage_sample: Optional[Dict[str, Any]] = None
    compact_calls = 0
    first_compact_usage_pct: Optional[float] = None
    reopen_calls = 0
    fork_calls = 0
    ledger_calls = 0
    overflow_count = 0
    overflow_fail = False
    tool_parse_errors = 0
    repeated_tool_calls = 0
    seen_tool_sigs = set()
    event_log: List[Dict[str, Any]] = []
    full_turn_trace: List[Dict[str, Any]] = []
    final_assistant_text = ""

    def build_messages() -> List[Dict[str, Any]]:
        msgs = [sys_msg, user_msg]
        for ev in events:
            msgs.extend(ev.messages)
        return msgs

    def est_prompt_tokens(msgs: Optional[List[Dict[str, Any]]] = None) -> int:
        m = msgs if msgs is not None else build_messages()
        return int(_est_chars(m) / chars_per_token) + tool_schema_overhead_tok

    def _serialize_msg_units(msgs: List[Dict[str, Any]]) -> List[str]:
        return [json.dumps(m, sort_keys=True) for m in msgs]

    def record_usage(resp: Dict[str, Any], msgs: List[Dict[str, Any]]) -> Tuple[int, int, int]:
        nonlocal total_prompt_tok, total_cached_tok, total_lcp_cached_tok, total_completion_tok
        nonlocal vllm_calls, chars_per_token, raw_usage_sample
        pt, cached, ct = _extract_usage(resp)
        if raw_usage_sample is None and vllm_calls >= 1:
            raw_usage_sample = resp.get("usage")
        # Exact message-level longest common prefix match against all prior requests (RadixAttention / MLX cache)
        units = _serialize_msg_units(msgs)
        best_match_chars = 0
        total_chars = max(1, sum(len(u) for u in units))
        for prev in cached_prefixes:
            m_chars = 0
            for a, b in zip(units, prev):
                if a == b:
                    m_chars += len(a)
                else:
                    break
            if m_chars > best_match_chars:
                best_match_chars = m_chars
        lcp_frac = best_match_chars / total_chars
        lcp_cached = int(round(pt * lcp_frac))
        cached_prefixes.append(units)

        total_prompt_tok += pt
        total_cached_tok += cached
        total_lcp_cached_tok += lcp_cached
        total_completion_tok += ct
        vllm_calls += 1
        if pt > tool_schema_overhead_tok + 100:
            raw_c = _est_chars(msgs)
            est_ratio = raw_c / max(1, pt - tool_schema_overhead_tok)
            if 1.8 <= est_ratio <= 6.0:
                chars_per_token = 0.5 * chars_per_token + 0.5 * est_ratio
        return pt, cached, ct

    def harness_auto_compact() -> None:
        nonlocal compact_calls, first_compact_usage_pct
        if len(events) <= 4:
            return
        usage_pct = 100.0 * est_prompt_tokens() / max_prompt_tokens
        if first_compact_usage_pct is None:
            first_compact_usage_pct = round(usage_pct, 1)
        compact_calls += 1

        to_compact = events[:-4]
        kept_tail = events[-4:]
        first_id = to_compact[0].event_id
        last_id = to_compact[-1].event_id
        blob = "\n---\n".join(f"[{e.label}]\n{e.raw_text}" for e in to_compact)
        if len(blob) > 16000:
            blob = blob[:16000] + "\n...[truncated]..."

        sum_msgs = [
            {
                "role": "system",
                "content": (
                    "Summarize these earlier agent events concisely (<= 220 words). "
                    "Preserve exact filenames, entity names, numbers, constraints, verified findings, "
                    "and failed attempts."
                ),
            },
            {"role": "user", "content": blob},
        ]
        try:
            resp = call_vllm(base_url, model, sum_msgs, tools=None, max_tokens=450, temperature=0.0, seed=seed)
            record_usage(resp, sum_msgs)
            summary = (resp["choices"][0]["message"].get("content") or "").strip()
        except Exception as e:
            summary = f"(Auto-summary fallback: {e})"

        archived_ids = []
        for e in to_compact:
            if not e.is_summary:
                archive[e.event_id] = e.raw_text
                archived_ids.append(e.event_id)
            else:
                archived_ids.extend(e.archived_ids)

        lbl = f"e{first_id}..e{last_id}"
        summary_ev = TurnEvent(
            event_id=first_id,
            label=lbl,
            messages=[{"role": "user", "content": f"[Harness Summary of {lbl}]\n{summary}"}],
            raw_text=summary,
            is_summary=True,
            archived_ids=archived_ids,
        )
        events[:] = [summary_ev] + kept_tail

    def enforce_hard_budget() -> bool:
        """Returns False if episode hits 3 overflow fallbacks (NVIDIA failure rule)."""
        nonlocal overflow_count, overflow_fail
        est = est_prompt_tokens()
        if arm == "harness_auto" and est >= int(0.80 * max_prompt_tokens) and len(events) > 4:
            harness_auto_compact()
            est = est_prompt_tokens()

        if est > max_prompt_tokens:
            overflow_count += 1
            if overflow_count >= 3:
                overflow_fail = True
                return False
            # Fallback: drop oldest non-system events until under budget
            while len(events) > 1 and est_prompt_tokens() > int(0.92 * max_prompt_tokens):
                dropped = events.pop(0)
                if not dropped.is_summary:
                    archive[dropped.event_id] = dropped.raw_text
        return True

    def run_fork_subtask(goal: str, hint: str, parent_msgs: List[Dict[str, Any]]) -> str:
        """Execute 1-4 isolated turns sharing the exact parent KV prefix; return compact verdict."""
        child_msgs = list(parent_msgs) + [
            {
                "role": "user",
                "content": (
                    f"[FORKED SUBTASK — max 4 tool steps]\n"
                    f"Goal: {goal}\n"
                    f"{('Hint: ' + hint) if hint else ''}\n"
                    "Use ONLY the task tools to gather exact facts/test this hypothesis, then reply in plain text "
                    "(<= 180 words) with exact verified findings, filenames/doc_ids, numbers, or dead-end reason. "
                    "Do NOT call submit_answer/submit_done inside a fork."
                ),
            }
        ]
        child_tools = [
            t for t in task_tools if t["function"]["name"] not in ("submit_answer", "submit_done")
        ]
        verdict = ""
        for step in range(4):
            if est_prompt_tokens(child_msgs) > max_prompt_tokens:
                break
            try:
                resp = call_vllm(
                    base_url,
                    model,
                    child_msgs,
                    tools=child_tools if step < 3 else None,
                    max_tokens=768,
                    temperature=temperature,
                    seed=seed + 100 + step,
                )
            except Exception as e:
                verdict = f"Fork error: {e}"
                break
            record_usage(resp, child_msgs)
            cmsg = resp["choices"][0]["message"]
            tcalls = cmsg.get("tool_calls") or []
            clean_asst: Dict[str, Any] = {"role": "assistant", "content": cmsg.get("content") or ""}
            if tcalls:
                clean_asst["tool_calls"] = tcalls
            child_msgs.append(clean_asst)

            if not tcalls:
                verdict = (cmsg.get("content") or "").strip()
                break

            for tc in tcalls:
                fn_name = tc["function"]["name"]
                try:
                    fn_args = json.loads(tc["function"].get("arguments") or "{}")
                except Exception:
                    fn_args = {}
                if fn_name in ("submit_answer", "submit_done"):
                    out_txt = "Do not submit inside fork_subtask; return your findings in plain text instead."
                else:
                    out_txt, _ = env.execute(fn_name, fn_args)
                if len(out_txt) > 4500:
                    out_txt = out_txt[:4500] + "\n...[truncated]..."
                child_msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": out_txt})

        if not verdict:
            verdict = "Subtask ended after 4 steps without a final text summary."
        if len(verdict) > 1600:
            verdict = verdict[:1600] + "...[truncated]"
        return verdict

    done = False
    turns_taken = 0
    try:
        for turn in range(1, max_turns + 1):
            turns_taken = turn
            if not enforce_hard_budget():
                break

            msgs = build_messages()
            if dynamic_max_tokens:
                cur_est = est_prompt_tokens(msgs)
                turn_gen_cap = min(6144, max(1024, budget_tokens - cur_est - 384))
            else:
                turn_gen_cap = reserve_gen
            try:
                resp = call_vllm(
                    base_url,
                    model,
                    msgs,
                    tools=tools,
                    max_tokens=turn_gen_cap,
                    temperature=temperature,
                    seed=seed + turn,
                )
            except RuntimeError as e:
                # If prompt still exceeded exact model limit, count overflow and drop oldest
                if "context" in str(e).lower() or "length" in str(e).lower() or "token" in str(e).lower():
                    overflow_count += 1
                    if overflow_count >= 3 or not events:
                        overflow_fail = True
                        break
                    dropped = events.pop(0)
                    if not dropped.is_summary:
                        archive[dropped.event_id] = dropped.raw_text
                    continue
                raise

            pt, cached, ct = record_usage(resp, msgs)
            msg = resp["choices"][0]["message"]
            content = (msg.get("content") or "").strip()
            reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
            tcalls = msg.get("tool_calls") or []
            if content:
                final_assistant_text = content

            event_log.append(
                {
                    "turn": turn,
                    "prompt_tok": pt,
                    "cached_tok": cached,
                    "comp_tok": ct,
                    "tools": [tc["function"]["name"] for tc in tcalls],
                    "args": [str(tc["function"].get("arguments") or "")[:120] for tc in tcalls],
                }
            )

            # No tool call: gently nudge once, or terminate if final turn
            if not tcalls:
                ev_id = next_event_id
                next_event_id += 1
                asst_m = {"role": "assistant", "content": content or "(empty)"}
                nudge = (
                    f"[Event e{ev_id}] Please call a tool to continue or call "
                    f"`{'submit_done' if task['domain'] == 'code' else 'submit_answer'}` to finish."
                )
                usr_m = {"role": "user", "content": nudge}
                events.append(
                    TurnEvent(
                        event_id=ev_id,
                        label=f"e{ev_id}",
                        messages=[asst_m, usr_m],
                        raw_text=_flatten_event_text([asst_m, usr_m]),
                    )
                )
                if return_trace:
                    tr_asst = dict(asst_m)
                    if reasoning:
                        tr_asst["reasoning_content"] = reasoning
                    full_turn_trace.append(
                        {
                            "event_id": ev_id,
                            "turn": turn,
                            "prompt_tok": pt,
                            "comp_tok": ct,
                            "tok_delta": int(_est_chars([asst_m, usr_m]) / chars_per_token),
                            "tools": [],
                            "args": [],
                            "out_preview": nudge[:300],
                            "messages": [tr_asst, usr_m],
                        }
                    )
                continue

            # Snapshot prefix BEFORE this turn (needed by fork_subtask & collapse_tail)
            prefix_msgs_before_turn = list(msgs)

            # Check if this turn is a pure collapse call (so we can cleanly rewrite history!)
            asst_clean: Dict[str, Any] = {"role": "assistant", "content": content}
            asst_clean["tool_calls"] = tcalls

            tool_results_msgs: List[Dict[str, Any]] = []
            did_tail_collapse = False
            tail_collapse_payload: Optional[Tuple[int, str]] = None
            did_middle_collapse: Optional[Tuple[int, int, str]] = None

            for tc in tcalls:
                fn_name = tc["function"]["name"]
                raw_arg_s = tc["function"].get("arguments") or "{}"
                try:
                    fn_args = json.loads(raw_arg_s)
                    if not isinstance(fn_args, dict):
                        raise ValueError("arguments must be JSON object")
                except Exception:
                    tool_parse_errors += 1
                    fn_args = {}

                sig = (fn_name, json.dumps(fn_args, sort_keys=True))
                if fn_name not in SELF_TOOL_NAMES:
                    if sig in seen_tool_sigs:
                        repeated_tool_calls += 1
                    seen_tool_sigs.add(sig)

                # --- Dispatch Self-Acting Context Tools ---
                if fn_name == "collapse_events" and arm == "nooa_middle":
                    usage_pct = 100.0 * pt / max_prompt_tokens
                    if first_compact_usage_pct is None:
                        first_compact_usage_pct = round(usage_pct, 1)
                    compact_calls += 1
                    s_id = _parse_eid(fn_args.get("start_id"), 1)
                    e_id = _parse_eid(fn_args.get("end_id"), next_event_id - 1)
                    s_txt = str(fn_args.get("summary_text", "")).strip()
                    did_middle_collapse = (s_id, e_id, s_txt)
                    out_str = f"Collapsed events e{s_id}..e{e_id}. Originals archived."

                elif fn_name == "reopen_event" and arm == "nooa_middle":
                    reopen_calls += 1
                    req_id = _parse_eid(fn_args.get("event_id"), -1)
                    if req_id in archive:
                        out_str = f"[Reopened archived e{req_id}]\n{archive[req_id]}"
                    else:
                        # Also allow reading an active event by ID
                        hit = next((e.raw_text for e in events if e.event_id == req_id), None)
                        out_str = f"[Event e{req_id}]\n{hit}" if hit else f"Event e{req_id} not found."

                elif fn_name == "collapse_tail" and arm in ("self_acting", "proactive_self_acting"):
                    usage_pct = 100.0 * pt / max_prompt_tokens
                    if first_compact_usage_pct is None:
                        first_compact_usage_pct = round(usage_pct, 1)
                    compact_calls += 1
                    from_id = _parse_eid(fn_args.get("from_event_id"), 1)
                    s_txt = str(fn_args.get("summary_text", "")).strip()
                    did_tail_collapse = True
                    tail_collapse_payload = (from_id, s_txt)
                    out_str = f"Collapsed tail e{from_id}..NOW into prefix-exact summary."

                elif fn_name == "fork_subtask" and arm in ("self_acting", "proactive_self_acting"):
                    fork_calls += 1
                    goal = str(fn_args.get("goal", "")).strip()
                    hint = str(fn_args.get("hint", "")).strip()
                    verdict = run_fork_subtask(goal, hint, prefix_msgs_before_turn)
                    out_str = f"[Subtask Verdict | goal={goal}]\n{verdict}"

                elif fn_name == "reopen_or_grep" and arm in ("self_acting", "proactive_self_acting"):
                    reopen_calls += 1
                    req_id = fn_args.get("event_id")
                    q = str(fn_args.get("query") or "").strip()
                    if req_id is not None and str(req_id).strip() != "":
                        rid = _parse_eid(req_id, -1)
                        if rid in archive:
                            out_str = f"[Reopened archived e{rid}]\n{archive[rid]}"
                        else:
                            hit = next((e.raw_text for e in events if e.event_id == rid), None)
                            out_str = f"[Event e{rid}]\n{hit}" if hit else f"Event e{rid} not found."
                    elif q:
                        all_records = dict(archive)
                        for e in events:
                            if not e.is_summary:
                                all_records[e.event_id] = e.raw_text
                        hits = []
                        for eid in sorted(all_records):
                            for ln in all_records[eid].splitlines():
                                try:
                                    m = bool(re.search(q, ln, re.I))
                                except re.error:
                                    m = q.lower() in ln.lower()
                                if m:
                                    hits.append(f"[e{eid}] {ln[:220]}")
                                    if len(hits) >= 25:
                                        break
                            if len(hits) >= 25:
                                break
                        out_str = "\n".join(hits) if hits else f"No matches for '{q}' across event history."
                    else:
                        out_str = "Pass either `event_id` (int) or `query` (string)."

                elif fn_name == "pin_ledger" and arm in ("self_acting", "proactive_self_acting"):
                    ledger_calls += 1
                    rules = str(fn_args.get("active_rules", "")).strip()
                    failed = str(fn_args.get("tried_and_failed", "")).strip()
                    findings = str(fn_args.get("key_findings", "")).strip()
                    out_str = (
                        f"[PINNED LEDGER]\n"
                        f"- Rules: {rules or '(unchanged)'}\n"
                        f"- Tried & Failed: {failed or '(none)'}\n"
                        f"- Key Findings: {findings}"
                    )

                else:
                    out_str, is_done = env.execute(fn_name, fn_args)
                    if is_done:
                        done = True

                if len(out_str) > 8000:
                    out_str = out_str[:8000] + "\n...[truncated]..."

                tool_results_msgs.append({"role": "tool", "tool_call_id": tc["id"], "name": fn_name, "content": out_str})

            # Apply tail-collapse (KV-cache-exact: truncates tail cleanly, keeps prefix 100% identical!)
            if did_tail_collapse and tail_collapse_payload is not None and not done:
                from_id, s_txt = tail_collapse_payload
                kept_prefix = []
                collapsed = []
                for e in events:
                    if e.event_id < from_id:
                        kept_prefix.append(e)
                    else:
                        collapsed.append(e)
                if collapsed:
                    last_id = collapsed[-1].event_id
                    archived_ids = []
                    for e in collapsed:
                        if not e.is_summary:
                            archive[e.event_id] = e.raw_text
                            archived_ids.append(e.event_id)
                        else:
                            archived_ids.extend(e.archived_ids)
                    lbl = f"e{collapsed[0].event_id}..e{last_id}"
                else:
                    lbl = f"e{from_id}"
                    archived_ids = []

                ev_id = next_event_id
                next_event_id += 1
                est_after = est_prompt_tokens([sys_msg, user_msg] + [m for e in kept_prefix for m in e.messages])
                pct_after = int(round(100.0 * est_after / max_prompt_tokens))
                sum_msg = {
                    "role": "user",
                    "content": (
                        f"[Event e{ev_id} | Collapsed Tail {lbl} -> Archived]\n"
                        f"{s_txt}\n"
                        f"[Context: ~{est_after} / {max_prompt_tokens} tok ({pct_after}%)]"
                    ),
                }
                events[:] = kept_prefix + [
                    TurnEvent(
                        event_id=ev_id,
                        label=f"e{ev_id}({lbl})",
                        messages=[sum_msg],
                        raw_text=s_txt,
                        is_summary=True,
                        archived_ids=archived_ids,
                    )
                ]
                continue

            # Append normal event with live event ID & context usage meter
            ev_id = next_event_id
            next_event_id += 1
            turn_msgs = [asst_clean] + tool_results_msgs
            turn_tok_delta = int(_est_chars(turn_msgs) / chars_per_token)
            est_now = est_prompt_tokens(build_messages() + turn_msgs)
            pct_now = int(round(100.0 * est_now / max_prompt_tokens))
            if arm == "proactive_self_acting":
                if pct_now >= 80:
                    warn = " [WARNING: >=80% — collapse recent noisy tail now!]"
                elif turn_tok_delta >= 1200 or ("exit_code=1" in tool_results_msgs[-1]["content"] and turn_tok_delta >= 500):
                    warn = f" [+{turn_tok_delta} tok — consider collapse_tail(from_event_id={max(1, ev_id-2)}) once findings noted]"
                else:
                    warn = ""
            else:
                warn = " [WARNING: >=80% — compact now!]" if pct_now >= 80 else ""
            # Annotate last tool message with event ID & context meter
            tool_results_msgs[-1]["content"] = (
                f"[Event e{ev_id}]\n{tool_results_msgs[-1]['content']}\n"
                f"[Context: ~{est_now} / {max_prompt_tokens} tok ({pct_now}%){warn}]"
            )
            events.append(
                TurnEvent(
                    event_id=ev_id,
                    label=f"e{ev_id}",
                    messages=turn_msgs,
                    raw_text=_flatten_event_text(turn_msgs),
                )
            )
            if return_trace:
                tr_asst = dict(asst_clean)
                if reasoning:
                    tr_asst["reasoning_content"] = reasoning
                full_turn_trace.append(
                    {
                        "event_id": ev_id,
                        "turn": turn,
                        "prompt_tok": pt,
                        "comp_tok": ct,
                        "tok_delta": turn_tok_delta,
                        "tools": [tc["function"]["name"] for tc in tcalls],
                        "args": [str(tc["function"].get("arguments") or "")[:200] for tc in tcalls],
                        "out_preview": tool_results_msgs[-1]["content"][:300],
                        "messages": [tr_asst] + tool_results_msgs,
                    }
                )

            # Apply NOOA middle-collapse in place if called (replaces [s_id..e_id], leaves trailing events!)
            if did_middle_collapse is not None and not done:
                s_id, e_id, s_txt = did_middle_collapse
                new_events: List[TurnEvent] = []
                inserted = False
                archived_ids = []
                for e in events:
                    if s_id <= e.event_id <= e_id and e.event_id != ev_id:
                        if not e.is_summary:
                            archive[e.event_id] = e.raw_text
                            archived_ids.append(e.event_id)
                        else:
                            archived_ids.extend(e.archived_ids)
                        if not inserted:
                            lbl = f"e{s_id}..e{e_id}"
                            new_events.append(
                                TurnEvent(
                                    event_id=s_id,
                                    label=lbl,
                                    messages=[{"role": "user", "content": f"[Collapsed {lbl} -> Archived]\n{s_txt}"}],
                                    raw_text=s_txt,
                                    is_summary=True,
                                    archived_ids=archived_ids,
                                )
                            )
                            inserted = True
                    else:
                        new_events.append(e)
                events[:] = new_events

            if done:
                break

        # Fallback extraction ONLY if math/doc ran out of turns after writing a final answer in text
        if not done and task["domain"] == "math" and final_assistant_text:
            parsed = extract_aime_int(final_assistant_text)
            if parsed is not None:
                env.submitted = parsed

        score_info = env.score()
        if overflow_fail:
            score_info["passed"] = False
            score_info["score"] = 0.0

        uncached_prefill = max(0, total_prompt_tok - total_cached_tok)
        kv_hit_rate = (total_cached_tok / total_prompt_tok) if total_prompt_tok > 0 else 0.0
        lcp_uncached = max(0, total_prompt_tok - total_lcp_cached_tok)
        lcp_hit_rate = (total_lcp_cached_tok / total_prompt_tok) if total_prompt_tok > 0 else 0.0

        result = {
            "task_id": task["task_id"],
            "domain": task["domain"],
            "arm": arm,
            "budget_tokens": budget_tokens,
            "seed": seed,
            "passed": bool(score_info["passed"]),
            "score": float(score_info["score"]),
            "score_details": score_info,
            "turns": turns_taken,
            "vllm_calls": vllm_calls,
            "wall_s": round(time.time() - t0, 2),
            "total_prompt_tokens": total_prompt_tok,
            "total_cached_tokens": total_cached_tok,
            "total_uncached_prefill_tokens": uncached_prefill,
            "total_lcp_cached_tokens": total_lcp_cached_tok,
            "total_lcp_uncached_tokens": lcp_uncached,
            "total_completion_tokens": total_completion_tok,
            "kv_cache_hit_rate": round(kv_hit_rate, 4),
            "lcp_cache_hit_rate": round(lcp_hit_rate, 4),
            "raw_usage_sample": raw_usage_sample,
            "compact_calls": compact_calls,
            "first_compact_usage_pct": first_compact_usage_pct,
            "reopen_calls": reopen_calls,
            "fork_calls": fork_calls,
            "ledger_calls": ledger_calls,
            "overflow_count": overflow_count,
            "overflow_fail": overflow_fail,
            "tool_parse_errors": tool_parse_errors,
            "repeated_tool_calls": repeated_tool_calls,
            "event_log": event_log,
        }
        if return_trace:
            result["trace"] = {
                "sys_msg": sys_msg,
                "user_msg": user_msg,
                "tools": tools,
                "turns": full_turn_trace,
                "archive": archive,
            }
        return result
    finally:
        if hasattr(env, "cleanup"):
            env.cleanup()
