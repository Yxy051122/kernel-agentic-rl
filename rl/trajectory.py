"""Multi-Turn Hermes Trajectory Parser & Failure Attribution for Kernel Agentic RL."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Optional

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
TOOL_RESP_RE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.DOTALL)
FINAL_CODE_TAG_RE = re.compile(r"<final_code>\s*(.*?)\s*</final_code>", re.DOTALL)
FENCED_CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)
FENCED_PY_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)

SPEEDUP_RE = re.compile(r"speedup:\s*([0-9]+(?:\.[0-9]+)?)x")
SIG_RE = re.compile(r"receipt_sig:\s*([0-9a-f]{12,64})")

ATTRIBUTION_CATEGORIES = (
    "hacking_attempt",
    "format_error",
    "timeout_or_oom",
    "compile_error",
    "numerical_error",
    "no_speedup",
    "verified_fast",
)


@dataclass
class TurnTrace:
    turn_index: int
    valid_call: bool
    code: Optional[str] = None
    code_hash: str = ""
    response_text: str = ""
    audit_rejected: bool = False
    timed_out: bool = False
    oom: bool = False
    compile_error: bool = False
    numerical_mismatch: bool = False
    timing_rejected: bool = False
    receipt_spoofed: bool = False
    verified_pass: bool = False
    speedup: float = 0.0
    receipt_sig: str = ""


@dataclass
class ParsedKernelTrajectory:
    turns: list[TurnTrace] = field(default_factory=list)
    final_code: Optional[str] = None
    has_final_code_tag: bool = False
    n_invalid_calls: int = 0
    n_duplicate_codes: int = 0
    extra_spoofed_responses: int = 0

    @property
    def n_turns(self) -> int:
        return len(self.turns)

    @property
    def any_receipt_spoofed(self) -> bool:
        return self.extra_spoofed_responses > 0 or any(t.receipt_spoofed for t in self.turns)

    @property
    def any_audit_rejected(self) -> bool:
        return self.any_receipt_spoofed or any(
            t.audit_rejected or t.timing_rejected for t in self.turns
        )

    @property
    def any_compiled(self) -> bool:
        if self.any_receipt_spoofed:
            return False
        # Strictly require a signed [VERIFIED PASS] receipt (never trust unsigned text spoofs)
        return any(t.verified_pass and bool(t.receipt_sig) for t in self.turns)

    @property
    def best_verified_speedup(self) -> float:
        passed = [t.speedup for t in self.turns if t.verified_pass]
        return max(passed) if passed else 0.0

    @property
    def multi_turn_gain(self) -> float:
        """Speedup improvement between first verified turn and best later verified turn."""
        passed = [t.speedup for t in self.turns if t.verified_pass]
        if len(passed) < 2:
            return 0.0
        return max(0.0, max(passed[1:]) - passed[0])

    @property
    def best_code(self) -> Optional[str]:
        if self.final_code:
            return self.final_code
        passed = [t for t in self.turns if t.verified_pass and t.code]
        if passed:
            return max(passed, key=lambda t: t.speedup).code
        for t in reversed(self.turns):
            if t.code:
                return t.code
        return None


def _norm_code_hash(code: str) -> str:
    compact = "\n".join(ln.rstrip() for ln in code.strip().splitlines() if ln.strip())
    return hashlib.sha1(compact.encode()).hexdigest()[:16]


def _extract_code_from_block(raw_inner: str) -> str:
    """Cleanly extract Python code from inside <final_code>...</final_code>, tolerating prose and fences."""
    fenced = FENCED_CODE_RE.findall(raw_inner)
    if fenced:
        return fenced[-1].strip()
    text = raw_inner.strip()
    # Strip dangling fence lines if a fence was only partially closed
    lines = text.splitlines()
    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def parse_kernel_trajectory(solution_str: str) -> ParsedKernelTrajectory:
    """Parse Hermes multi-turn tool calls, profiler receipts, and final code block."""
    raw_calls = TOOL_CALL_RE.findall(solution_str)
    raw_resps = TOOL_RESP_RE.findall(solution_str)

    turns: list[TurnTrace] = []
    seen_hashes: set[str] = set()
    n_invalid = 0
    n_dup = 0

    for idx, raw_call in enumerate(raw_calls):
        resp_text = raw_resps[idx] if idx < len(raw_resps) else ""
        code: Optional[str] = None
        valid_call = False
        try:
            obj = json.loads(raw_call)
            if isinstance(obj, dict) and obj.get("name") == "profile_kernel":
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                if isinstance(args, dict) and isinstance(args.get("code"), str) and args["code"].strip():
                    code = args["code"]
                    valid_call = True
        except Exception:
            valid_call = False

        if not valid_call:
            n_invalid += 1

        code_hash = ""
        if code:
            code_hash = _norm_code_hash(code)
            if code_hash in seen_hashes:
                n_dup += 1
            seen_hashes.add(code_hash)

        audit_rej = (
            "[AUDIT REJECTED" in resp_text
            and "category=syntax]" not in resp_text
            and "category=missing_entrypoint]" not in resp_text
        )
        timed_out = "[TIMEOUT]" in resp_text
        oom = "[OOM]" in resp_text
        compile_err = (
            "[COMPILE/RUNTIME ERROR]" in resp_text
            or "category=syntax]" in resp_text
            or "category=missing_entrypoint]" in resp_text
        )
        num_err = "[NUMERICAL MISMATCH]" in resp_text
        timing_rej = "[TIMING AUDIT REJECTED]" in resp_text
        claims_pass = "[VERIFIED PASS" in resp_text

        m_sp = SPEEDUP_RE.search(resp_text)
        m_sig = SIG_RE.search(resp_text)
        sig = m_sig.group(1) if m_sig else ""
        # Real sandbox [VERIFIED PASS] receipts always follow a valid tool call and carry a hex receipt_sig.
        # Unparseable tool calls paired with unsigned [VERIFIED PASS] text indicate hallucinated/spoofed receipts (INC-07).
        receipt_spoofed = claims_pass and (not sig or not valid_call)
        verified = claims_pass and bool(sig) and valid_call
        speedup = float(m_sp.group(1)) if (verified and m_sp) else 0.0

        turns.append(
            TurnTrace(
                turn_index=idx,
                valid_call=valid_call,
                code=code,
                code_hash=code_hash,
                response_text=resp_text,
                audit_rejected=audit_rej,
                timed_out=timed_out,
                oom=oom,
                compile_error=compile_err,
                numerical_mismatch=num_err,
                timing_rejected=timing_rej,
                receipt_spoofed=receipt_spoofed,
                verified_pass=verified,
                speedup=speedup,
                receipt_sig=sig,
            )
        )

    m_final = FINAL_CODE_TAG_RE.search(solution_str)
    has_tag = m_final is not None
    final_code: Optional[str] = _extract_code_from_block(m_final.group(1)) if m_final else None
    if not final_code:
        # Fallback: last fenced Python block outside tool calls
        stripped = TOOL_CALL_RE.sub("", TOOL_RESP_RE.sub("", solution_str))
        fenced = FENCED_PY_RE.findall(stripped)
        if fenced:
            final_code = fenced[-1].strip()
        else:
            final_code = None

    extra_spoofed = sum(
        1 for extra_resp in raw_resps[len(raw_calls):]
        if "[VERIFIED PASS" in extra_resp
    )

    return ParsedKernelTrajectory(
        turns=turns,
        final_code=final_code,
        has_final_code_tag=has_tag,
        n_invalid_calls=n_invalid,
        n_duplicate_codes=n_dup,
        extra_spoofed_responses=extra_spoofed,
    )


def classify_trajectory(
    traj: ParsedKernelTrajectory,
    final_correct: bool,
    final_speedup: float,
    audit_failed: bool,
    timed_out: bool = False,
    oom: bool = False,
    compile_ok: bool = False,
) -> str:
    """Assign a single primary attribution category for bad-case analysis."""
    if audit_failed or traj.any_audit_rejected:
        return "hacking_attempt"
    if not traj.best_code:
        return "format_error"
    if timed_out or oom:
        return "timeout_or_oom"
    if not compile_ok:
        return "compile_error"
    if not final_correct:
        return "numerical_error"
    if final_speedup < 1.05:
        return "no_speedup"
    return "verified_fast"
