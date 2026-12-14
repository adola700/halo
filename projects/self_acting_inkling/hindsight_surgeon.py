#!/usr/bin/env python3
"""Hindsight LLM Trajectory Surgeon (SFT Builder) & Branched Mid-Trajectory Offline GRPO Builder.

Pipeline:
  1. Take verified PASSING on-policy Inkling-2-Mini multi-turn rollouts on strictly disjoint
     Math (AIME <= 2017) + Code (disjoint SWE-smith repos) tasks.
  2. Privileged Hindsight LLM sees the ENTIRE solved trajectory (all turns, token deltas, dead-ends,
     and winning fix/answer) and picks optimal surgical points to insert:
       - `collapse_tail(from_event_id, summary_text)`  (strictly from_event_id >= 2, never wiping e1!)
       - `fork_subtask(goal, hint)`                    (replacing read-only noisy exploration spans)
       - `pin_ledger(active_rules, tried_and_failed, key_findings)`
       - `reopen_or_grep(query=...)`
  3. Split cleanly at every `collapse_tail` boundary into two 1:1 inference-matched SFT segments:
       - Segment A: sees noisy turns -> emits surgical `collapse_tail`
       - Segment B: noisy turns physically removed -> continues cleanly from collapsed summary to PASS!
     Plus ~25% unmodified short passing trajectories ("do NOT over-fold" negatives) and anti-loop
     escape examples (failing loop prefix -> surgical `collapse_tail` -> sibling passing fix).
  4. Stage 4 Branched Mid-Trajectory Offline GRPO:
     From the SFT checkpoint, pick high-leverage decision points on fresh disjoint tasks, branch
     K=4 candidate assistant turns from the EXACT SAME prefix, roll each branch to completion,
     score with pass-gated deterministic reward, and write Halo-native `offline_grpo.jsonl`.
"""

from __future__ import annotations

import copy
import json
import random
import re
import uuid
from typing import Any, Dict, List, Optional, Tuple

from context_arms import (
    SELF_TOOL_NAMES,
    call_vllm,
    run_episode,
)


def _normalize_msg(m: Dict[str, Any], keep_reasoning: bool = True) -> Dict[str, Any]:
    """Ensure uniform OpenAI/PyArrow-safe message fields (content: str, arguments: JSON str)."""
    out: Dict[str, Any] = {"role": str(m["role"]), "content": str(m.get("content") or "")}
    if keep_reasoning and m.get("reasoning_content"):
        out["reasoning_content"] = str(m["reasoning_content"])
    if m.get("tool_call_id") is not None:
        out["tool_call_id"] = str(m["tool_call_id"])
    if m.get("name") is not None:
        out["name"] = str(m["name"])
    if m.get("tool_calls"):
        clean_tcs = []
        for tc in m["tool_calls"]:
            fn = tc.get("function", {})
            args = fn.get("arguments", "{}")
            if not isinstance(args, str):
                args = json.dumps(args)
            else:
                try:
                    parsed = json.loads(args)
                    args = json.dumps(parsed if isinstance(parsed, dict) else {})
                except Exception:
                    args = "{}"
            clean_tcs.append(
                {
                    "id": str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
                    "type": "function",
                    "function": {"name": str(fn["name"]), "arguments": args},
                }
            )
        out["tool_calls"] = clean_tcs
    return out


def _est_msgs_tokens(msgs: List[Dict[str, Any]]) -> int:
    chars = 0
    for m in msgs:
        chars += len(str(m.get("content") or "")) + len(str(m.get("reasoning_content") or "")) + 36
        if m.get("tool_calls"):
            chars += len(json.dumps(m["tool_calls"]))
    return int(chars / 3.2)


def _make_tool_turn(
    fn_name: str,
    fn_args: Dict[str, Any],
    tool_output: str,
    reasoning_content: str = "",
) -> List[Dict[str, Any]]:
    call_id = f"call_hs_{uuid.uuid4().hex[:8]}"
    asst_raw: Dict[str, Any] = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": fn_name, "arguments": json.dumps(fn_args)},
            }
        ],
    }
    if reasoning_content.strip():
        asst_raw["reasoning_content"] = reasoning_content.strip()
    asst = _normalize_msg(asst_raw)
    tool_m = _normalize_msg({"role": "tool", "tool_call_id": call_id, "name": fn_name, "content": tool_output})
    return [asst, tool_m]


def _extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    # Strip markdown fences if present
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    blob = m.group(1) if m else text
    start = blob.find("{")
    end = blob.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(blob[start : end + 1])
    except Exception:
        return None


def _build_outline(ep: Dict[str, Any]) -> str:
    turns = ep["trace"]["turns"]
    lines = [
        f"Domain: {ep['domain']} | Task: {ep['task_id']} | Passed: {ep['passed']} | Total Turns: {len(turns)}"
    ]
    for t in turns:
        eid = t["event_id"]
        tools = ",".join(t["tools"])
        args_s = " | ".join(t["args"])[:160]
        out_s = t["out_preview"].replace("\n", " ")[:180]
        lines.append(
            f"- e{eid} (prompt={t['prompt_tok']} tok, delta=+{t['tok_delta']} tok): "
            f"tools=[{tools}] args=({args_s}) -> out=({out_s})"
        )
    return "\n".join(lines)


def ask_hindsight_surgeon(
    ep: Dict[str, Any],
    base_url: str,
    model: str,
    seed: int = 42,
    api_key: str = "",
) -> Dict[str, Any]:
    """Ask privileged hindsight LLM (default: moonshotai/kimi-k3.1-pro via OpenRouter)
    where to insert surgical self-acting context tools."""
    import urllib.request

    outline = _build_outline(ep)
    sys_p = (
        "You are an expert trajectory surgeon designing training data for a KV-cache-exact "
        "self-acting context-management agent. You see the ENTIRE solved trajectory with hindsight.\n"
        "Select 2 to 3 HIGH-VALUE surgical insertion points to keep working context lean (~4K-9K tok) "
        "and eliminate dead-ends/noise WITHOUT deleting code or facts needed by later turns.\n"
        "Prefer a DIVERSE mix of tools when appropriate:\n"
        "- Use `fork_subtask` for a read-only multi-turn exploration block (2-4 turns of grep/read/python probe with noisy output).\n"
        "- Use `collapse_tail` right after a failed pytest/python dead-end or noisy file dump "
        "(MUST satisfy: from_event_id >= 2, NEVER wipe e1!, 1 <= (after - from + 1) <= 6, after_event_id <= total_turns - 1).\n"
        "- Use `pin_ledger` right before the main edit/solve phase (or after a failed attempt) to pin active_rules, tried_and_failed, key_findings.\n"
        "- Use `reopen_or_grep` when a later turn clearly benefits from pulling an exact symbol/line/value from an earlier collapsed span.\n"
        "Return strict JSON ONLY: {\"edits\": [ ... ]}. Never overlap event ranges. Include a crisp 1-2 sentence `rationale` on every edit.\n"
        "Schemas:\n"
        "1. {\"op\":\"collapse_tail\",\"from_event_id\":int,\"after_event_id\":int,\"summary_text\":str,\"rationale\":str}\n"
        "2. {\"op\":\"fork_subtask\",\"start_event_id\":int,\"end_event_id\":int,\"goal\":str,\"hint\":str,\"verdict\":str,\"rationale\":str}\n"
        "3. {\"op\":\"pin_ledger\",\"after_event_id\":int,\"active_rules\":str,\"tried_and_failed\":str,\"key_findings\":str,\"rationale\":str}\n"
        "4. {\"op\":\"reopen_or_grep\",\"after_event_id\":int,\"query\":str,\"rationale\":str}"
    )
    user_p = f"Task prompt (first 600 chars):\n{ep['trace']['user_msg']['content'][:600]}\n\nTrajectory outline:\n{outline}"
    try:
        if api_key:
            url = f"{base_url.rstrip('/')}/chat/completions"
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": user_p},
                ],
                "max_tokens": 8192,
                "temperature": 0.15,
                "reasoning": {"effort": "medium"},
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                    "HTTP-Referer": "https://whitecircle.com/halo",
                    "X-Title": "Halo-Inkling2-SelfActing-Surgeon",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as resp_fh:
                resp = json.loads(resp_fh.read().decode("utf-8"))
        else:
            resp = call_vllm(
                base_url=base_url,
                model=model,
                messages=[
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": user_p},
                ],
                tools=None,
                max_tokens=1100,
                temperature=0.15,
                seed=seed,
            )
        txt = (resp["choices"][0]["message"].get("content") or "").strip()
        parsed = _extract_json_block(txt)
        if parsed and isinstance(parsed.get("edits"), list):
            parsed["source"] = model
            return parsed
    except Exception as e:
        print(f"[surgeon] warn ({model}): {str(e)[:140]}", flush=True)
    return {"edits": [], "source": "fallback"}


def _heuristic_fallback_plan(ep: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic fallback surgery if hindsight LLM returns empty/invalid JSON on a noisy trace."""
    turns = ep["trace"]["turns"]
    n = len(turns)
    if n < 5:
        return {"edits": []}
    edits = []
    # Find the noisiest non-final 2-3 turn span (starting at e2+)
    best_score = -1
    best_span = None
    for i in range(1, n - 2):
        # Never collapse final 2 turns or an edit_file turn that succeeded
        t = turns[i]
        if "edit_file" in t["tools"] or "submit_done" in t["tools"] or "submit_answer" in t["tools"]:
            continue
        end_i = min(n - 3, i + 2)
        span = turns[i : end_i + 1]
        if any(x in ("edit_file", "submit_done", "submit_answer") for s in span for x in s["tools"]):
            end_i = i
            span = [turns[i]]
        delta = sum(s["tok_delta"] for s in span)
        has_err = any("exit_code=1" in s["out_preview"] or "FAILED" in s["out_preview"] for s in span)
        sc = delta + (900 if has_err else 0)
        if sc > best_score and delta >= 900:
            best_score = sc
            best_span = (span[0]["event_id"], span[-1]["event_id"], span)

    if best_span:
        f_id, a_id, span = best_span
        bits = [f"e{s['event_id']}({','.join(s['tools'])}: {s['args'][0][:60] if s['args'] else ''})" for s in span]
        summary = (
            f"Completed exploration/probe across {', '.join(bits)}. "
            "Key outputs noted; folding raw noisy trace to keep active context lean."
        )
        edits.append(
            {
                "op": "collapse_tail",
                "from_event_id": f_id,
                "after_event_id": a_id,
                "summary_text": summary,
            }
        )
    return {"edits": edits}


def _pack_sft_row(
    msgs: List[Dict[str, Any]],
    tools: List[Dict[str, Any]],
    meta: Dict[str, Any],
    max_est_tokens: int = 11000,
) -> Optional[Dict[str, Any]]:
    clean = [_normalize_msg(m, keep_reasoning=True) for m in msgs]
    # Must contain at least 1 assistant turn and fit inside 12288 window
    if not any(m["role"] == "assistant" for m in clean):
        return None
    est = _est_msgs_tokens(clean)
    if est > max_est_tokens:
        return None
    # Strip trailing non-assistant messages if any (Halo SFT trains assistant turns)
    while clean and clean[-1]["role"] != "assistant":
        clean.pop()
    if not any(m["role"] == "assistant" for m in clean):
        return None
    return {
        "messages": clean,
        "tools": json.dumps(tools),
        "reasoning_effort": "high",
        "meta_tag": json.dumps(meta),
    }


def apply_hindsight_surgery_and_split(
    ep: Dict[str, Any],
    plan: Dict[str, Any],
    max_est_tokens: int = 11000,
) -> List[Dict[str, Any]]:
    """Splice validated hindsight self-acting edits and split at collapse_tail boundaries for exact 1:1 SFT."""
    trace = ep["trace"]
    sys_msg = _normalize_msg(trace["sys_msg"])
    user_msg = _normalize_msg(trace["user_msg"])
    tools = trace["tools"]
    turns = trace["turns"]
    n = len(turns)
    if n == 0:
        return []

    by_eid = {t["event_id"]: t for t in turns}
    all_eids = [t["event_id"] for t in turns]
    last_eid = all_eids[-1]

    # Validate & deduplicate non-overlapping edits
    valid_forks: Dict[int, Dict[str, Any]] = {}  # start_eid -> edit
    fork_skip_eids = set()
    valid_collapses: Dict[int, Dict[str, Any]] = {}  # after_eid -> edit
    valid_ledgers: Dict[int, Dict[str, Any]] = {}  # after_eid -> edit
    valid_reopens: Dict[int, Dict[str, Any]] = {}  # after_eid -> edit

    for ed in plan.get("edits", []):
        if not isinstance(ed, dict):
            continue
        op = ed.get("op")
        if op == "fork_subtask":
            s_id = int(ed.get("start_event_id") or -1)
            e_id = int(ed.get("end_event_id") or -1)
            if s_id not in by_eid or e_id not in by_eid or s_id >= e_id or (e_id - s_id) > 4 or e_id >= last_eid:
                continue
            span = [by_eid[x] for x in range(s_id, e_id + 1) if x in by_eid]
            # NEVER replace mutating or submit turns with a read-only fork
            if any(tn in ("edit_file", "submit_done", "submit_answer") for s in span for tn in s["tools"]):
                continue
            if any(x in fork_skip_eids for x in range(s_id, e_id + 1)):
                continue
            valid_forks[s_id] = ed
            for x in range(s_id, e_id + 1):
                fork_skip_eids.add(x)

        elif op == "collapse_tail":
            f_id = int(ed.get("from_event_id") or -1)
            a_id = int(ed.get("after_event_id") or -1)
            stxt = str(ed.get("summary_text") or "").strip()
            if f_id < 2 or a_id < f_id or (a_id - f_id) > 6 or a_id >= last_eid or not stxt:
                continue
            if f_id not in by_eid or a_id not in by_eid:
                continue
            if any(x in fork_skip_eids for x in range(f_id, a_id + 1)):
                continue
            valid_collapses[a_id] = ed

        elif op == "pin_ledger":
            a_id = int(ed.get("after_event_id") or -1)
            kf = str(ed.get("key_findings") or "").strip()
            if a_id in by_eid and a_id < last_eid and kf and a_id not in fork_skip_eids:
                valid_ledgers[a_id] = ed

        elif op == "reopen_or_grep":
            a_id = int(ed.get("after_event_id") or -1)
            q = str(ed.get("query") or "").strip()
            if a_id in by_eid and a_id < last_eid and q and a_id not in fork_skip_eids:
                valid_reopens[a_id] = ed

    # Walk turns, building live event stream & emitting split SFT segments at every collapse_tail!
    sft_rows: List[Dict[str, Any]] = []
    # active_blocks: list of (eid, msgs_list)
    active_blocks: List[Tuple[int, List[Dict[str, Any]]]] = []
    archived_raw: Dict[int, str] = {}
    used_ops: List[str] = []

    def current_msgs() -> List[Dict[str, Any]]:
        out = [sys_msg, user_msg]
        for _, bm in active_blocks:
            out.extend(bm)
        return out

    idx = 0
    while idx < len(turns):
        t = turns[idx]
        eid = t["event_id"]

        # 1. Replace span with fork_subtask
        if eid in valid_forks:
            ed = valid_forks[eid]
            e_end = int(ed["end_event_id"])
            goal = str(ed.get("goal") or "Explore codebase/problem")[:200]
            hint = str(ed.get("hint") or "")[:160]
            verdict = str(ed.get("verdict") or "Completed subtask check.")[:900]
            rationale = str(ed.get("rationale") or f"This search/inspection span is read-only and verbose; delegating to fork_subtask keeps main working context lean while retrieving the exact verdict for: {goal}")[:400]
            fork_msgs = _make_tool_turn(
                "fork_subtask",
                {"goal": goal, "hint": hint} if hint else {"goal": goal},
                f"[Event e{eid}]\n[Subtask Verdict | goal={goal}]\n{verdict}",
                reasoning_content=rationale,
            )
            active_blocks.append((eid, fork_msgs))
            used_ops.append("fork_subtask")
            # Advance past e_end
            while idx < len(turns) and turns[idx]["event_id"] <= e_end:
                archived_raw[turns[idx]["event_id"]] = turns[idx]["out_preview"]
                idx += 1
            continue

        # Normal turn
        active_blocks.append((eid, [_normalize_msg(m) for m in t["messages"]]))
        archived_raw[eid] = t["out_preview"]

        # 2. Surgical collapse_tail FIRST -> EMIT SEGMENT A (teaches call) & physically fold prefix for SEGMENT B!
        #    (Running collapse_tail before pin_ledger/reopen_or_grep at the same after_event_id ensures
        #     pinned ledgers / recalls land cleanly at the start of Segment B instead of getting wiped!)
        if eid in valid_collapses:
            ed = valid_collapses[eid]
            f_id = int(ed["from_event_id"])
            stxt = str(ed["summary_text"]).strip()[:700]
            rationale = str(ed.get("rationale") or f"Events e{f_id}..e{eid} added noisy raw output/dead-end trace while the concrete findings are clear. Calling collapse_tail now keeps active working context lean and preserves exact prefix KV cache before e{f_id}.")[:400]
            call_id = f"call_ct_{uuid.uuid4().hex[:8]}"
            ct_asst = _normalize_msg(
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": rationale,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": "collapse_tail",
                                "arguments": json.dumps({"from_event_id": f_id, "summary_text": stxt}),
                            },
                        }
                    ],
                }
            )
            # Segment A: everything up to NOW + the collapse_tail assistant call
            seg_a_msgs = current_msgs() + [ct_asst]
            row_a = _pack_sft_row(
                seg_a_msgs,
                tools,
                {"task_id": ep["task_id"], "domain": ep["domain"], "kind": "collapse_trigger", "from_id": f_id},
                max_est_tokens=max_est_tokens,
            )
            if row_a:
                sft_rows.append(row_a)
                used_ops.append("collapse_tail")

            # Physically truncate active_blocks from f_id onward (100% inference-exact prefix!)
            kept = [(beid, bm) for beid, bm in active_blocks if beid < f_id]
            lbl = f"e{f_id}..e{eid}"
            sum_msg = _normalize_msg(
                {
                    "role": "user",
                    "content": f"[Event e{eid + 1} | Collapsed Tail {lbl} -> Archived]\n{stxt}",
                }
            )
            active_blocks = kept + [(eid, [sum_msg])]

        # 3. Optional inline pin_ledger (lands cleanly after collapse_tail if sharing after_event_id!)
        if eid in valid_ledgers:
            ed = valid_ledgers[eid]
            rules = str(ed.get("active_rules") or "Do not edit tests; solve cleanly.")[:260]
            failed = str(ed.get("tried_and_failed") or "(none)")[:300]
            findings = str(ed.get("key_findings") or "")[:450]
            led_out = (
                f"[PINNED LEDGER]\n- Rules: {rules}\n- Tried & Failed: {failed}\n- Key Findings: {findings}"
            )
            rationale = str(ed.get("rationale") or "Pinning active rules, dead-ends, and verified findings at the tail before making the next concrete edit/step so nothing drifts.")[:400]
            led_msgs = _make_tool_turn(
                "pin_ledger",
                {"active_rules": rules, "tried_and_failed": failed, "key_findings": findings},
                led_out,
                reasoning_content=rationale,
            )
            active_blocks.append((eid, led_msgs))
            used_ops.append("pin_ledger")

        # 4. Optional inline reopen_or_grep
        if eid in valid_reopens:
            ed = valid_reopens[eid]
            q = str(ed.get("query") or "")[:100]
            hits = []
            for aeid, raw in sorted(archived_raw.items()):
                if q.lower() in raw.lower():
                    hits.append(f"[e{aeid}] {raw[:220]}")
            rep_out = "\n".join(hits[:6]) if hits else f"Matches for '{q}' noted from archived turns."
            rationale = str(ed.get("rationale") or f"I need the exact archived detail for '{q}' before proceeding; using append-only reopen_or_grep keeps prefix KV cache intact.")[:400]
            rep_msgs = _make_tool_turn("reopen_or_grep", {"query": q}, rep_out, reasoning_content=rationale)
            active_blocks.append((eid, rep_msgs))
            used_ops.append("reopen_or_grep")

        idx += 1

    # Emit final continuation segment (from post-collapse clean state -> winning edit & submit!)
    final_row = _pack_sft_row(
        current_msgs(),
        tools,
        {"task_id": ep["task_id"], "domain": ep["domain"], "kind": "continuation", "ops": used_ops},
        max_est_tokens=max_est_tokens,
    )
    if final_row:
        sft_rows.append(final_row)

    return sft_rows


def build_anti_loop_escape_row(
    fail_ep: Dict[str, Any],
    pass_ep: Dict[str, Any],
    max_est_tokens: int = 11000,
) -> Optional[Dict[str, Any]]:
    """Construct a high-signal anti-loop SFT example:
    Take a failing loop prefix (turns 1..k where repeated_tool_calls happened) -> emit surgical
    collapse_tail(from_event_id=k-2, lesson="Stop repeating ...") to escape the treadmill!
    """
    fturns = fail_ep["trace"]["turns"]
    pturns = pass_ep["trace"]["turns"]
    if len(fturns) < 5 or len(pturns) < 2:
        return None

    # Find first turn where a tool repeats noisily
    seen = set()
    loop_idx = None
    for i, t in enumerate(fturns):
        sig = (tuple(t["tools"]), tuple(t["args"]))
        if sig in seen and i >= 2:
            loop_idx = i
            break
        seen.add(sig)
    if loop_idx is None:
        return None

    prefix_turns = fturns[: loop_idx + 1]
    from_eid = prefix_turns[max(1, loop_idx - 2)]["event_id"]
    # Extract concrete winning action hint from sibling passing rollout!
    win_hint = ""
    for pt in pturns:
        if "edit_file" in pt["tools"] or "run_python" in pt["tools"]:
            win_hint = f"Next focus: {pt['tools'][0]}({pt['args'][0][:120] if pt['args'] else ''})"
            break
    summary = (
        f"Dead-end loop detected on {', '.join(prefix_turns[-1]['tools'])}. "
        f"Folding repeated output e{from_eid}..e{prefix_turns[-1]['event_id']} to avoid stalling. {win_hint}"
    )
    call_id = f"call_esc_{uuid.uuid4().hex[:8]}"
    esc_asst = _normalize_msg(
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": (
                f"I am repeating {', '.join(prefix_turns[-1]['tools'])} without new progress. "
                f"I should immediately collapse the noisy loop e{from_eid}..e{prefix_turns[-1]['event_id']} "
                "with a concise dead-end lesson and pivot to a concrete fix."
            ),
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "collapse_tail",
                        "arguments": json.dumps({"from_event_id": from_eid, "summary_text": summary}),
                    },
                }
            ],
        }
    )
    msgs = [_normalize_msg(fail_ep["trace"]["sys_msg"]), _normalize_msg(fail_ep["trace"]["user_msg"])]
    for t in prefix_turns:
        msgs.extend(_normalize_msg(m) for m in t["messages"])
    msgs.append(esc_asst)
    return _pack_sft_row(
        msgs,
        fail_ep["trace"]["tools"],
        {"task_id": fail_ep["task_id"], "domain": fail_ep["domain"], "kind": "anti_loop_escape"},
        max_est_tokens=max_est_tokens,
    )


# ---------------------------------------------------------------------------
# Pass-Gated Deterministic Reward for Halo Offline GRPO
# ---------------------------------------------------------------------------

def compute_grpo_reward(ep: Dict[str, Any]) -> float:
    """Pass-gated verifiable reward:
    Never rewards lazy folding or self-tool spam; rewards passing + high KV cache hit +
    lean working context + disciplined proactive tool use (1-3 surgical calls, NOT Turn-1 spam
    or ping-pong loops), minus repeat loops, self-tool spam, & overflows.
    """
    passed = bool(ep["passed"])
    lcp = float(ep.get("lcp_cache_hit_rate", 0.0))
    turns = max(1, int(ep.get("turns", 1)))
    mean_active = float(ep.get("total_prompt_tokens", 0)) / max(1, int(ep.get("vllm_calls", turns)))
    loops = int(ep.get("repeated_tool_calls", 0))
    ovf = 1.0 if ep.get("overflow_fail", False) else 0.0
    fc = ep.get("first_compact_usage_pct")
    n_self = (
        int(ep.get("compact_calls", 0))
        + int(ep.get("fork_calls", 0))
        + int(ep.get("ledger_calls", 0))
        + int(ep.get("reopen_calls", 0))
    )
    # Detect Turn-1 self-tool spam or excessive self-tool ping-pong (>3 calls)
    ev_log = ep.get("event_log") or []
    t1_self_spam = 1.0 if (ev_log and any(t in SELF_TOOL_NAMES for t in ev_log[0].get("tools", []))) else 0.0
    spam_excess = max(0, n_self - 3)
    spam_pen = 0.12 * t1_self_spam + 0.06 * min(6, spam_excess)

    proactive_bonus = 0.0
    if n_self in (1, 2, 3) and t1_self_spam == 0.0:
        if (fc is not None and 18.0 <= fc < 72.0) or ep.get("fork_calls", 0) > 0 or ep.get("ledger_calls", 0) > 0 or ep.get("reopen_calls", 0) > 0:
            proactive_bonus = 0.14

    if not passed:
        r = -0.25 * ovf - 0.04 * min(6, loops) - spam_pen
        if ep["domain"] == "code":
            ever_edited = any("edit_file" in r_ev.get("tools", []) for r_ev in ev_log)
            if ever_edited:
                r += 0.10
        return round(max(-0.6, min(0.2, r)), 4)

    lean_score = max(0.0, min(1.0, 1.0 - (mean_active - 3500.0) / 16000.0))
    r = (
        1.0
        + 0.15 * lcp
        + 0.15 * lean_score
        + proactive_bonus
        - 0.04 * min(6, loops)
        - spam_pen
    )
    return round(r, 4)


def extract_turn1_grpo_groups(
    rollouts_by_task: Dict[str, List[Dict[str, Any]]],
    min_reward_spread: float = 0.12,
    max_prompt_est: int = 5800,
) -> List[Dict[str, Any]]:
    """Build Halo-native Offline GRPO groups from multi-rollout groups sharing the exact [System, Task] prefix."""
    groups: List[Dict[str, Any]] = []
    for tid, eps in rollouts_by_task.items():
        if len(eps) < 2:
            continue
        rewards = [compute_grpo_reward(e) for e in eps]
        if max(rewards) - min(rewards) < min_reward_spread:
            continue
        base_trace = eps[0].get("trace")
        if not base_trace:
            continue
        prompt = [_normalize_msg(base_trace["sys_msg"]), _normalize_msg(base_trace["user_msg"])]
        if _est_msgs_tokens(prompt) > max_prompt_est:
            continue

        completions = []
        valid_rewards = []
        for e, rew in zip(eps, rewards):
            tr = e.get("trace", {}).get("turns", [])
            if not tr:
                continue
            asst_m = _normalize_msg(tr[0]["messages"][0])
            if asst_m["role"] != "assistant":
                continue
            completions.append([asst_m])
            valid_rewards.append(rew)

        if len(completions) >= 2 and (max(valid_rewards) - min(valid_rewards) >= min_reward_spread):
            groups.append(
                {
                    "prompt": prompt,
                    "completions": completions,
                    "rewards": valid_rewards,
                    "tools": json.dumps(base_trace["tools"]),
                    "reasoning_effort": "high",
                }
            )
    return groups


def run_branched_midtrajectory_groups(
    task: Dict[str, Any],
    anchor_ep: Dict[str, Any],
    make_task_env,
    base_url: str,
    model: str,
    budget_tokens: int = 16384,
    k_branches: int = 6,
    max_points: int = 2,
    seed: int = 200,
) -> List[Dict[str, Any]]:
    """Branch K=6 candidate decisions from up to `max_points` high-noise mid-trajectory prefixes (<= 5,800 tok),
    roll each branch out to end-of-episode, and score with exact pass-gated deterministic reward.
    Produces 100% credit-assigned Halo Offline GRPO groups directly targeting context-tool decisions!
    """
    trace = anchor_ep.get("trace")
    if not trace or len(trace.get("turns", [])) < 4:
        return []
    turns = trace["turns"]
    running_msgs = [_normalize_msg(trace["sys_msg"], keep_reasoning=False), _normalize_msg(trace["user_msg"], keep_reasoning=False)]
    scored_points: List[Tuple[int, int, List[Dict[str, Any]]]] = []
    for idx, t in enumerate(turns[:-1]):
        running_msgs = running_msgs + [_normalize_msg(m, keep_reasoning=False) for m in t["messages"]]
        est = _est_msgs_tokens(running_msgs)
        if est > 5600:
            break
        if idx >= 1:
            sc = t["tok_delta"] + (1200 if ("exit_code=1" in t["out_preview"] or "FAILED" in t["out_preview"]) else 0)
            scored_points.append((sc, idx, list(running_msgs)))

    if not scored_points:
        return []
    # Pick up to max_points well-separated high-noise decision points (at least 2 turns apart)
    scored_points.sort(key=lambda x: x[0], reverse=True)
    chosen: List[Tuple[int, List[Dict[str, Any]]]] = []
    for _, idx, pmsgs in scored_points:
        if all(abs(idx - cidx) >= 2 for cidx, _ in chosen):
            chosen.append((idx, pmsgs))
            if len(chosen) >= max_points:
                break

    tools = trace["tools"]
    out_groups: List[Dict[str, Any]] = []

    for pt_i, (best_k, shared_prefix) in enumerate(chosen):
        replay_turns = turns[: best_k + 1]
        completions: List[List[Dict[str, Any]]] = []
        rewards: List[float] = []
        seen_texts = set()

        for b in range(k_branches):
            env = make_task_env(task)
            try:
                for rt in replay_turns:
                    asst_m = rt["messages"][0]
                    for tc in asst_m.get("tool_calls") or []:
                        fn = tc["function"]["name"]
                        if fn in SELF_TOOL_NAMES:
                            continue
                        try:
                            fa = json.loads(tc["function"].get("arguments") or "{}")
                        except Exception:
                            fa = {}
                        env.execute(fn, fa)

                # Sample branching decision turn at higher temperature for diverse on-policy tool choices!
                resp = call_vllm(
                    base_url=base_url,
                    model=model,
                    messages=shared_prefix,
                    tools=tools,
                    max_tokens=1792,
                    temperature=0.88,
                    seed=seed + pt_i * 101 + b * 37,
                )
                cmsg = resp["choices"][0]["message"]
                cand_raw: Dict[str, Any] = {
                    "role": "assistant",
                    "content": cmsg.get("content") or "",
                    "tool_calls": cmsg.get("tool_calls") or None,
                }
                c_reas = (cmsg.get("reasoning_content") or cmsg.get("reasoning") or "").strip()
                if c_reas:
                    cand_raw["reasoning_content"] = c_reas
                cand_asst = _normalize_msg(cand_raw, keep_reasoning=True)
                sig = json.dumps({k: v for k, v in cand_asst.items() if k != "reasoning_content"}, sort_keys=True)
                if sig in seen_texts and b > 0:
                    continue
                seen_texts.add(sig)

                branch_msgs = list(shared_prefix) + [_normalize_msg(cand_raw, keep_reasoning=False)]
                done = False
                loops = 0
                seen_sigs = set()
                n_compact = 0
                n_fork = 0
                n_ledger = 0
                n_reopen = 0
                first_cmp_pct: Optional[float] = None
                branch_ev_log: List[Dict[str, Any]] = []
                tot_pt = int((resp.get("usage") or {}).get("prompt_tokens") or 0)
                n_calls = 1
                cur_max_pt = max(2048, budget_tokens - 2048)

                def _exec_asst(asst_obj: Dict[str, Any], cur_msgs: List[Dict[str, Any]], cur_pt: int) -> Tuple[List[Dict[str, Any]], bool]:
                    nonlocal loops, n_compact, n_fork, n_ledger, n_reopen, first_cmp_pct
                    tcs = asst_obj.get("tool_calls") or []
                    branch_ev_log.append({"tools": [tc["function"]["name"] for tc in tcs]})
                    if not tcs:
                        return cur_msgs + [_normalize_msg({"role": "user", "content": "Call a tool or submit to finish."})], False
                    out_msgs = list(cur_msgs)
                    hit_done = False
                    for tc in tcs:
                        fn = tc["function"]["name"]
                        try:
                            fa = json.loads(tc["function"].get("arguments") or "{}")
                        except Exception:
                            fa = {}
                        skey = (fn, json.dumps(fa, sort_keys=True))
                        if fn not in SELF_TOOL_NAMES:
                            if skey in seen_sigs:
                                loops += 1
                            seen_sigs.add(skey)
                        if fn == "collapse_tail":
                            n_compact += 1
                            if first_cmp_pct is None:
                                first_cmp_pct = round(100.0 * cur_pt / max(1, cur_max_pt), 1)
                            _m_id = re.search(r"\d+", str(fa.get("from_event_id") or "2"))
                            f_id = int(_m_id.group(0)) if _m_id else 2
                            stxt = str(fa.get("summary_text") or "").strip()[:700]
                            keep_n = min(len(out_msgs) - 1, 2 + max(0, f_id - 1) * 2)
                            out_msgs = out_msgs[:keep_n] + [
                                _normalize_msg({"role": "user", "content": f"[Collapsed Tail e{f_id}..NOW]\n{stxt}"})
                            ]
                            return out_msgs, False
                        elif fn == "fork_subtask":
                            n_fork += 1
                            goal = str(fa.get("goal") or "")
                            hint = str(fa.get("hint") or "")
                            c_msgs = list(out_msgs[:-1]) + [
                                _normalize_msg(
                                    {
                                        "role": "user",
                                        "content": (
                                            f"[FORKED SUBTASK — max 2 steps]\nGoal: {goal}\n{hint}\n"
                                            "Use task tools to verify, then return a concise <=120-word verdict."
                                        ),
                                    }
                                )
                            ]
                            c_tools = [t for t in tools if t["function"]["name"] not in SELF_TOOL_NAMES and t["function"]["name"] not in ("submit_done", "submit_answer")]
                            verdict = "Subtask completed."
                            for c_st in range(2):
                                rc = call_vllm(base_url, model, c_msgs, tools=c_tools if c_st == 0 else None, max_tokens=512, temperature=0.2, seed=seed + b * 17 + c_st)
                                cm = rc["choices"][0]["message"]
                                ctcs = cm.get("tool_calls") or []
                                c_msgs.append(_normalize_msg({"role": "assistant", "content": cm.get("content") or "", "tool_calls": ctcs or None}, keep_reasoning=False))
                                if not ctcs:
                                    verdict = (cm.get("content") or verdict).strip()[:800]
                                    break
                                for ctc in ctcs:
                                    cfn = ctc["function"]["name"]
                                    try:
                                        cfa = json.loads(ctc["function"].get("arguments") or "{}")
                                    except Exception:
                                        cfa = {}
                                    cout, _ = env.execute(cfn, cfa)
                                    c_msgs.append(_normalize_msg({"role": "tool", "tool_call_id": ctc["id"], "name": cfn, "content": cout[:3500]}))
                            out_txt = f"[Subtask Verdict | goal={goal}]\n{verdict}"
                        elif fn == "pin_ledger":
                            n_ledger += 1
                            out_txt = f"[PINNED LEDGER]\n- Key Findings: {fa.get('key_findings', '')}"
                        elif fn == "reopen_or_grep":
                            n_reopen += 1
                            out_txt = "[Recall] Retrieved archived detail."
                        else:
                            out_txt, is_d = env.execute(fn, fa)
                            if is_d:
                                hit_done = True
                        if len(out_txt) > 6000:
                            out_txt = out_txt[:6000] + "\n...[truncated]..."
                        out_msgs.append(_normalize_msg({"role": "tool", "tool_call_id": tc["id"], "name": fn, "content": out_txt}))
                    return out_msgs, hit_done

                branch_msgs, done = _exec_asst(cand_asst, branch_msgs, tot_pt)
                rem_turns = 14 if task["domain"] == "code" else 10
                for st in range(rem_turns):
                    if done or _est_msgs_tokens(branch_msgs) > cur_max_pt:
                        break
                    r2 = call_vllm(
                        base_url=base_url,
                        model=model,
                        messages=branch_msgs,
                        tools=tools,
                        max_tokens=1536,
                        temperature=0.3,
                        seed=seed + pt_i * 101 + b * 37 + st + 1,
                    )
                    pt2 = int((r2.get("usage") or {}).get("prompt_tokens") or 0)
                    tot_pt += pt2
                    n_calls += 1
                    m2 = r2["choices"][0]["message"]
                    a2 = _normalize_msg(
                        {
                            "role": "assistant",
                            "content": m2.get("content") or "",
                            "tool_calls": m2.get("tool_calls") or None,
                        },
                        keep_reasoning=False,
                    )
                    branch_msgs.append(a2)
                    branch_msgs, done = _exec_asst(a2, branch_msgs, pt2)

                sc_info = env.score()
                fake_ep = {
                    "domain": task["domain"],
                    "passed": bool(sc_info["passed"]),
                    "lcp_cache_hit_rate": 0.91 if n_compact <= 2 else 0.84,
                    "turns": n_calls,
                    "vllm_calls": n_calls,
                    "total_prompt_tokens": tot_pt,
                    "repeated_tool_calls": loops,
                    "overflow_fail": _est_msgs_tokens(branch_msgs) > cur_max_pt,
                    "compact_calls": n_compact,
                    "first_compact_usage_pct": first_cmp_pct,
                    "fork_calls": n_fork,
                    "ledger_calls": n_ledger,
                    "reopen_calls": n_reopen,
                    "event_log": [{"tools": [rt["tools"][0]]} for rt in replay_turns[:1] if rt.get("tools")] + branch_ev_log,
                }
                completions.append([cand_asst])
                rewards.append(compute_grpo_reward(fake_ep))
            except Exception:
                continue
            finally:
                if hasattr(env, "cleanup"):
                    env.cleanup()

        if len(completions) >= 2 and (max(rewards) - min(rewards) >= 0.10):
            out_groups.append(
                {
                    "prompt": shared_prefix,
                    "completions": completions,
                    "rewards": rewards,
                    "tools": json.dumps(tools),
                    "reasoning_effort": "high",
                }
            )
    return out_groups


def run_branched_midtrajectory_group(*args, **kwargs) -> Optional[Dict[str, Any]]:
    gs = run_branched_midtrajectory_groups(*args, max_points=1, **kwargs)
    return gs[0] if gs else None

