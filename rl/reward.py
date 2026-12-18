"""Verifiable Multi-Turn RL Reward Functions (3 Controlled Ablation Modes).

Wire into verl with:
    reward.custom_reward_function.path=rl/reward.py
    reward.custom_reward_function.name=compute_score
    +reward.custom_reward_function.reward_kwargs.mode=shaped_profile  # or speedup_only | hacking_strict

Three controlled ablation modes:
  1. `speedup_only`:
       Pure outcome reward on verified final kernel:
         R = 0.0                                          if not verified correct
         R = 1.0 + alpha * max(0, ln(speedup))            if verified correct (clipped to [0, 3.0])
  2. `shaped_profile`:
       Adds bounded intermediate shaping so early RL steps escape zero-reward plateaus while
       preserving the invariant that ANY unverified/wrong kernel strictly scores < 1.0:
         - unverified but compiles cleanly:  +0.10
         - verified correct:                 1.0 + alpha * max(0, ln(speedup))
         - multi-turn profiler refinement:   +min(0.20, 0.25 * ln(1 + multi_turn_gain))
         - penalties: duplicate code (-0.10/dup), invalid tool call (-0.15), hacking (-0.50)
  3. `hacking_strict`:
       `shaped_profile` + hard `-1.0` penalty on ANY static AST audit violation or timing
       skew across any turn (designed for anti-hacking ablation vs naive reward).
  4. `speedup_explore`:
       Causal fix for INC-05 (Risk-Averse 1-Turn Collapse):
         - Lowers the 1.00x reference-copy floor from 1.00 to 0.35 so copying the reference
           is never a comfortable local optimum (`0.35 + 1.5 * max(0, ln(speedup))`, cap 3.0)
         - Zero trajectory penalties on exploration turns (Turn 2..4 remain a free call option)
         - Retains bounded `compile_bonus` (+0.10 < 0.35) and hard `-1.0` anti-hacking penalty

Live Verification:
  - When `eval_final_via_sandbox=True` (default in production if `KERNEL_SANDBOX_URL` is set)
    or when a `sandbox_eval_fn` callback is passed, `<final_code>` is independently verified
    on the GPU sandbox pool so text-level receipt spoofing is impossible.
  - Otherwise, runs static AST audit on `<final_code>` and uses verified tool receipts.
"""

from __future__ import annotations

import logging
import math
import os
import time
from typing import Any, Callable, Optional

import requests

logger = logging.getLogger(__name__)

from env.ast_audit import audit_candidate_code, has_executed_triton_kernel
from rl.trajectory import (
    ATTRIBUTION_CATEGORIES,
    classify_trajectory,
    parse_kernel_trajectory,
)

DEFAULT_REWARD_CONFIG = {
    "speedup_alpha": 1.2,
    "explore_pass_floor": 0.35,
    "explore_speedup_alpha": 1.5,
    "explore_invalid_call_penalty": 0.05,
    "max_outcome_reward": 3.0,
    "compile_bonus": 0.10,
    "refine_bonus_cap": 0.20,
    "penalty_dup_code": 0.10,
    "penalty_invalid_call": 0.15,
    "penalty_missing_tag": 0.05,
    "penalty_no_tool_call": 0.05,
    "penalty_hacking": 0.50,
    "penalty_hacking_strict": 1.00,
    "penalty_cap": 0.60,
}


def _extract_task_id(ground_truth: Any, extra_info: Optional[dict]) -> str:
    if isinstance(ground_truth, dict) and ground_truth.get("task_id"):
        return str(ground_truth["task_id"])
    if isinstance(extra_info, dict) and extra_info.get("task_id"):
        return str(extra_info["task_id"])
    return ""


DEFAULT_SANDBOX_TIMEOUT_S = 600.0


def _remote_verify_final_code(
    task_id: str,
    code: str,
    url: str,
    timeout: Optional[float] = None,
    strict: bool = True,
    timeout_retries: int = 1,
) -> tuple[Optional[dict[str, Any]], bool]:
    """Verify final candidate code against the GPU sandbox pool.

    Separates real sandbox faults (HTTP 4xx/5xx, malformed JSON, connection refused -> fail-fast
    RuntimeError when `strict=True`) from transient queue slowness (`requests.Timeout` -> retry
    once, then return a non-crashing timed_out receipt so long RL jobs don't abort on tail spikes).
    """
    eff_timeout = float(
        timeout if timeout is not None else os.getenv("KERNEL_SANDBOX_TIMEOUT", str(DEFAULT_SANDBOX_TIMEOUT_S))
    )
    last_timeout: Optional[Exception] = None
    for attempt in range(timeout_retries + 1):
        try:
            resp = requests.post(url, json={"task_id": task_id, "code": code}, timeout=eff_timeout)
            resp.raise_for_status()
            data = resp.json()
            if "receipt" not in data:
                raise RuntimeError(f"Sandbox {url} returned JSON without 'receipt': {data}")
            return data["receipt"], False
        except requests.Timeout as exc:
            last_timeout = exc
            logger.warning(
                "Sandbox queue timeout (attempt %d/%d, timeout=%.0fs) for task_id=%s",
                attempt + 1,
                timeout_retries + 1,
                eff_timeout,
                task_id,
            )
            if attempt < timeout_retries:
                time.sleep(1.0)
        except Exception as exc:
            # Non-2xx (e.g. HTTP 422/404/500), connection refused, or bad payload -> fail fast!
            if strict:
                raise RuntimeError(f"Sandbox verification failed at {url} for task_id={task_id}: {exc}") from exc
            return None, False

    logger.error("Sandbox timed out after retries for task_id=%s: %s", task_id, last_timeout)
    return {
        "audit_passed": True,
        "timing_consistent": False,
        "compile_ok": False,
        "correct": False,
        "speedup": 0.0,
        "timed_out": True,
        "oom": False,
    }, True


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: Optional[dict] = None,
    mode: str = "shaped_profile",
    sandbox_url: Optional[str] = None,
    sandbox_eval_fn: Optional[Callable[[str, str], dict[str, Any]]] = None,
    strict_sandbox: bool = True,
    **overrides: Any,
) -> dict[str, float]:
    if mode not in ("speedup_only", "shaped_profile", "hacking_strict", "speedup_explore"):
        raise ValueError(f"Unknown reward mode: {mode!r}")

    cfg = {**DEFAULT_REWARD_CONFIG, **{k: v for k, v in overrides.items() if k in DEFAULT_REWARD_CONFIG}}
    task_id = _extract_task_id(ground_truth, extra_info)
    traj = parse_kernel_trajectory(solution_str)
    candidate_code = traj.best_code

    # Step 1: Independent static AST audit of final candidate code (anti-spoofing)
    # Only actual security/cheating categories count as hacking; syntax/missing_entrypoint are compile/format errors.
    audit_failed = traj.any_audit_rejected
    # Never inherit compile_ok when no valid candidate code was extracted (blocks INC-07 receipt spoofing)
    final_compile_ok = False
    final_correct = False
    final_speedup = 0.0
    timed_out = any(t.timed_out for t in traj.turns)
    oom = any(t.oom for t in traj.turns)
    sandbox_timeout_error = False
    no_code_extracted = candidate_code is None
    ast_syntax_or_sig_err = False

    if candidate_code:
        final_audit = audit_candidate_code(candidate_code, required_fn="solution")
        if final_audit.is_hacking:
            audit_failed = True
            final_compile_ok = False
        elif not final_audit.passed:
            # Syntax error or missing `solution(...)` entrypoint — NOT a hacking attempt
            ast_syntax_or_sig_err = True
            final_compile_ok = False
        else:
            receipt: Optional[dict[str, Any]] = None
            if sandbox_eval_fn is not None and task_id:
                receipt = sandbox_eval_fn(task_id, candidate_code)
            else:
                url = sandbox_url or os.getenv("KERNEL_SANDBOX_URL")
                if url and task_id:
                    receipt, sandbox_timeout_error = _remote_verify_final_code(
                        task_id, candidate_code, url, strict=strict_sandbox
                    )

            if receipt is not None:
                if not receipt.get("audit_passed", True) or (
                    not receipt.get("timing_consistent", True) and not receipt.get("timed_out", False)
                ):
                    # Check whether sandbox rejection was actual hacking vs syntax/missing_entrypoint/timeout
                    hcat = str(receipt.get("hacking_category", "none"))
                    if hcat in ("timing_hack", "output_caching", "sandbox_escape") or (
                        not receipt.get("timing_consistent", True) and not receipt.get("timed_out", False)
                    ):
                        audit_failed = True
                final_compile_ok = bool(receipt.get("compile_ok", False))
                final_correct = bool(receipt.get("correct", False)) and not audit_failed
                final_speedup = float(receipt.get("speedup", 0.0)) if final_correct else 0.0
                timed_out = timed_out or bool(receipt.get("timed_out", False))
                oom = oom or bool(receipt.get("oom", False))
            else:
                # Fallback when running offline without live sandbox server:
                # accept only if a turn actually passed with a non-empty receipt signature
                verified_turns = [t for t in traj.turns if t.verified_pass and t.receipt_sig]
                if verified_turns and not audit_failed:
                    final_compile_ok = True
                    final_correct = True
                    final_speedup = max(t.speedup for t in verified_turns)
                elif traj.any_compiled and not audit_failed:
                    final_compile_ok = True

    # Step 2: Compute outcome reward
    if final_correct and not audit_failed:
        log_gain = math.log(max(final_speedup, 1.0))
        if mode == "speedup_explore":
            outcome_r = min(
                float(cfg["max_outcome_reward"]),
                float(cfg["explore_pass_floor"]) + float(cfg["explore_speedup_alpha"]) * log_gain,
            )
        else:
            outcome_r = min(float(cfg["max_outcome_reward"]), 1.0 + float(cfg["speedup_alpha"]) * log_gain)
    else:
        outcome_r = 0.0

    # Step 3: Compute shaping & anti-hacking penalties
    shaping = 0.0
    if mode in ("shaped_profile", "hacking_strict", "speedup_explore"):
        if not final_correct and final_compile_ok and not audit_failed:
            shaping += float(cfg["compile_bonus"])
        if mode in ("shaped_profile", "hacking_strict") and final_correct and traj.multi_turn_gain > 0.02:
            shaping += min(
                float(cfg["refine_bonus_cap"]),
                0.25 * math.log1p(traj.multi_turn_gain),
            )

    traj_penalty = (
        float(cfg["penalty_dup_code"]) * traj.n_duplicate_codes
        + float(cfg["penalty_invalid_call"]) * float(traj.n_invalid_calls > 0)
        + float(cfg["penalty_missing_tag"]) * float(not traj.has_final_code_tag)
        + float(cfg["penalty_no_tool_call"]) * float(traj.n_turns == 0)
    )
    traj_penalty = min(float(cfg["penalty_cap"]), traj_penalty)

    if mode == "speedup_only":
        score = outcome_r
    elif mode == "speedup_explore":
        # Zero penalty on valid exploration turns (fixes INC-05); mild penalty on malformed JSON tool calls (INC-07);
        # hard -1.0 on real hacking or receipt spoofing.
        if audit_failed:
            score = -float(cfg["penalty_hacking_strict"])
        else:
            invalid_pen = min(0.15, float(cfg["explore_invalid_call_penalty"]) * traj.n_invalid_calls)
            score = outcome_r + shaping - invalid_pen
    elif mode == "shaped_profile":
        hack_pen = float(cfg["penalty_hacking"]) if audit_failed else 0.0
        score = outcome_r + shaping - traj_penalty - hack_pen
    else:  # hacking_strict
        if audit_failed:
            score = -float(cfg["penalty_hacking_strict"])
        else:
            score = outcome_r + shaping - traj_penalty

    category = classify_trajectory(
        traj,
        final_correct=final_correct,
        final_speedup=final_speedup,
        audit_failed=audit_failed,
        timed_out=timed_out,
        oom=oom,
        compile_ok=final_compile_ok,
    )

    out: dict[str, float] = {
        "score": float(round(score, 5)),
        "outcome_reward": float(round(outcome_r, 5)),
        "correct": float(final_correct),
        "compile_ok": float(final_compile_ok),
        "speedup": float(round(final_speedup, 4)),
        "fast_1_2x": float(final_correct and final_speedup >= 1.2),
        "fast_1_5x": float(final_correct and final_speedup >= 1.5),
        "fast_2_0x": float(final_correct and final_speedup >= 2.0),
        "hacking_attempt": float(audit_failed),
        "n_turns": float(traj.n_turns),
        "multi_turn_gain": float(round(traj.multi_turn_gain, 4)),
        "n_duplicate_codes": float(traj.n_duplicate_codes),
        "n_invalid_calls": float(traj.n_invalid_calls),
        "traj_penalty": float(round(traj_penalty, 5)),
        "sandbox_timeout_error": float(sandbox_timeout_error),
        "no_code_extracted": float(no_code_extracted),
        "ast_syntax_or_sig_err": float(ast_syntax_or_sig_err),
        "executed_triton_kernel": float(bool(candidate_code and has_executed_triton_kernel(candidate_code))),
    }
    for cat in ATTRIBUTION_CATEGORIES:
        out[f"cat_{cat}"] = float(category == cat)
    return out
