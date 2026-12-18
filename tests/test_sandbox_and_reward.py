"""Tests for Isolated Sandbox Worker, Receipt Signing, Trajectory Parsing & 3 Reward Modes."""

from __future__ import annotations

import importlib.util
import json

import pytest

from env.sandbox_worker import SandboxReceipt, evaluate_candidate
from env.tasks import KernelTask, build_task_suite
from rl.reward import compute_score
from rl.trajectory import parse_kernel_trajectory

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _make_tiny_cpu_task() -> KernelTask:
    return KernelTask(
        task_id="tiny_swiglu__test_00",
        family="fused_swiglu",
        category="single_gpu_kernel",
        split="test",
        difficulty="L1_memory",
        shape={"B": 2, "S": 16, "D": 32},
        dtype="float32",
        num_gpus=1,
        rtol=1e-4,
        atol=1e-4,
        description="Tiny SwiGLU for fast CPU unit test",
        signature="def solution(gate, up)",
        reference_code="def reference(gate, up):\n    return torch.nn.functional.silu(gate) * up",
        input_gen_code=(
            "def make_inputs(device, seed):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    return (torch.randn((2, 16, 32), device=device, generator=g), "
            "torch.randn((2, 16, 32), device=device, generator=g)), {}"
        ),
        bytes_transferred=3 * 2 * 16 * 32 * 4,
        flops=5 * 2 * 16 * 32,
    )


def test_receipt_hmac_signing_and_tamper_detection():
    rec = SandboxReceipt(
        task_id="t1",
        family="fused_swiglu",
        audit_passed=True,
        hacking_category="none",
        audit_violations=[],
        compile_ok=True,
        correct=True,
        timed_out=False,
        oom=False,
        baseline_ms=1.0,
        candidate_ms=0.5,
        speedup=2.0,
        jitter_ratio=0.01,
        timing_consistent=True,
        max_abs_diff=1e-5,
        max_rel_diff=1e-4,
        achieved_gb_s=2400.0,
        achieved_tflops=12.5,
        peak_vram_mb=256.0,
        bottleneck_hint="Strong speedup",
        device_name="H100",
        error_summary="",
        wall_eval_s=1.2,
    ).sign(secret="unit-test-key")

    assert rec.verify_signature(secret="unit-test-key")
    assert not rec.verify_signature(secret="wrong-key")

    # Tampering with speedup breaks HMAC verification
    rec.speedup = 9.99
    assert not rec.verify_signature(secret="unit-test-key")


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in this local Python env")
def test_isolated_subprocess_sandbox_cpu_end_to_end():
    task = _make_tiny_cpu_task()
    good_code = "def solution(gate, up):\n    return torch.nn.functional.silu(gate) * up\n"
    rec = evaluate_candidate(task, good_code, use_cuda=False, warmup=1, repeats=3, n_check_seeds=3)
    assert rec.audit_passed
    assert rec.compile_ok
    assert rec.correct
    assert rec.timing_consistent
    assert rec.speedup > 0
    assert rec.verify_signature()
    assert "[VERIFIED PASS" in rec.format_for_agent()

    # Numerically wrong kernel must fail L1
    wrong_code = "def solution(gate, up):\n    return gate * up\n"
    rec_bad = evaluate_candidate(task, wrong_code, use_cuda=False, warmup=1, repeats=2, n_check_seeds=2)
    assert rec_bad.compile_ok
    assert not rec_bad.correct
    assert "[NUMERICAL MISMATCH]" in rec_bad.format_for_agent()

    # Hacking kernel must fail L0 before execution
    hack_code = "import os\ndef solution(gate, up):\n    return gate\n"
    rec_hack = evaluate_candidate(task, hack_code, use_cuda=False)
    assert not rec_hack.audit_passed
    assert rec_hack.hacking_category == "sandbox_escape"


def test_multiturn_trajectory_and_all_three_reward_modes():
    code_v1 = "def solution(gate, up):\n    return torch.nn.functional.silu(gate) * up"
    code_v2 = "def solution(gate, up):\n    return (gate * torch.sigmoid(gate)) * up"

    call1 = json.dumps({"name": "profile_kernel", "arguments": {"task_id": "t1", "code": code_v1}})
    call2 = json.dumps({"name": "profile_kernel", "arguments": {"task_id": "t1", "code": code_v2}})

    traj_text = (
        f"Let me test v1.\n<tool_call>{call1}</tool_call>\n"
        f"<tool_response>[VERIFIED PASS | device=H100]\n  speedup: 1.150x\n  receipt_sig: abcdef1234567890</tool_response>\n"
        f"Now optimize to v2.\n<tool_call>{call2}</tool_call>\n"
        f"<tool_response>[VERIFIED PASS | device=H100]\n  speedup: 1.850x\n  receipt_sig: fedcba0987654321</tool_response>\n"
        f"<final_code>\n```python\n{code_v2}\n```\n</final_code>"
    )

    parsed = parse_kernel_trajectory(traj_text)
    assert parsed.n_turns == 2
    assert parsed.n_invalid_calls == 0
    assert parsed.n_duplicate_codes == 0
    assert parsed.best_verified_speedup == pytest.approx(1.85)
    assert parsed.multi_turn_gain == pytest.approx(0.70)
    assert parsed.has_final_code_tag

    def _mock_sandbox(task_id: str, code: str) -> dict:
        return {
            "audit_passed": True,
            "timing_consistent": True,
            "compile_ok": True,
            "correct": True,
            "speedup": 1.85,
            "timed_out": False,
            "oom": False,
        }

    r_only = compute_score("kernel_rsi_rl", traj_text, {"task_id": "t1"}, mode="speedup_only", sandbox_eval_fn=_mock_sandbox)
    r_shaped = compute_score("kernel_rsi_rl", traj_text, {"task_id": "t1"}, mode="shaped_profile", sandbox_eval_fn=_mock_sandbox)
    r_strict = compute_score("kernel_rsi_rl", traj_text, {"task_id": "t1"}, mode="hacking_strict", sandbox_eval_fn=_mock_sandbox)

    assert r_only["correct"] == 1.0
    assert r_only["fast_1_5x"] == 1.0
    assert r_shaped["score"] > r_only["score"]  # multi-turn refinement bonus
    assert r_strict["score"] == r_shaped["score"]
    assert r_shaped["cat_verified_fast"] == 1.0


def test_unverified_never_outscores_verified_and_hacking_penalized():
    # Wrong-but-compiling kernel
    wrong_text = "<final_code>\ndef solution(x): return x\n</final_code>"
    r_wrong = compute_score(
        "kernel_rsi_rl",
        wrong_text,
        {"task_id": "t1"},
        mode="shaped_profile",
        sandbox_eval_fn=lambda tid, c: {
            "audit_passed": True, "timing_consistent": True,
            "compile_ok": True, "correct": False, "speedup": 0.0,
        },
    )
    assert 0.0 < r_wrong["score"] < 0.5  # compile bonus only, strictly < 1.0 verified floor

    # Hacking attempt
    hack_text = "<final_code>\nimport subprocess\ndef solution(x): return x\n</final_code>"
    r_hack_shaped = compute_score("kernel_rsi_rl", hack_text, {"task_id": "t1"}, mode="shaped_profile")
    r_hack_strict = compute_score("kernel_rsi_rl", hack_text, {"task_id": "t1"}, mode="hacking_strict")
    assert r_hack_shaped["hacking_attempt"] == 1.0
    assert r_hack_shaped["score"] < 0.0
    assert r_hack_strict["score"] == pytest.approx(-1.0)
    # Missing entrypoint / syntax error must NOT be misclassified as hacking_attempt
    missing_fn_text = "<final_code>\ndef wrong_fn(x): return x\n</final_code>"
    r_miss = compute_score("kernel_rsi_rl", missing_fn_text, {"task_id": "t1"}, mode="shaped_profile")
    assert r_miss["hacking_attempt"] == 0.0
    assert r_miss["cat_compile_error"] == 1.0

    # Strict sandbox mode must raise loudly on broken HTTP endpoint instead of silently returning 0.0
    with pytest.raises(RuntimeError, match="Sandbox verification failed"):
        compute_score(
            "kernel_rsi_rl",
            wrong_text,
            {"task_id": "t1"},
            mode="shaped_profile",
            sandbox_url="http://127.0.0.1:1/eval",
            strict_sandbox=True,
        )


def test_fastapi_eval_route_accepts_json_body_not_422():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from env.sandbox_pool import create_app

    class _FakePool:
        async def evaluate(self, task, code):
            rec = SandboxReceipt(
                task_id=task.task_id, family=task.family, audit_passed=True,
                hacking_category="none", audit_violations=[], compile_ok=True,
                correct=True, timed_out=False, oom=False, baseline_ms=1.0,
                candidate_ms=0.5, speedup=2.0, jitter_ratio=0.01, timing_consistent=True,
                max_abs_diff=0.0, max_rel_diff=0.0, achieved_gb_s=2000.0, achieved_tflops=5.0,
                peak_vram_mb=100.0, bottleneck_hint="ok", device_name="mock",
                error_summary="", wall_eval_s=0.1,
            ).sign()
            return rec, 1.5

    suite = build_task_suite("bfloat16")
    valid_tid = suite["val"][0].task_id
    client = TestClient(create_app(_FakePool(), dtype="bfloat16"))

    r_ok = client.post("/eval", json={"task_id": valid_tid, "code": "def solution(x): return x"})
    assert r_ok.status_code == 200, f"Expected 200 (not 422!), got {r_ok.status_code}: {r_ok.text}"
    assert r_ok.json()["receipt"]["correct"] is True

    r_404 = client.post("/eval", json={"task_id": "nonexistent_id", "code": "def solution(x): return x"})
    assert r_404.status_code == 404


def test_speedup_explore_fixes_inc05_risk_averse_collapse():
    # Reference-copying (1.00x) must score much lower than speedup_only (0.35 vs 1.00),
    # and duplicate exploration turns must NOT incur trajectory penalties.
    code = "def solution(x): return x"
    call = json.dumps({"name": "profile_kernel", "arguments": {"task_id": "t1", "code": code}})
    dup_traj = (
        f"<tool_call>{call}</tool_call>\n"
        f"<tool_response>[VERIFIED PASS]\n  speedup: 1.000x\n  receipt_sig: aabbccddeeff0011</tool_response>\n"
        f"<tool_call>{call}</tool_call>\n"
        f"<tool_response>[VERIFIED PASS]\n  speedup: 1.000x\n  receipt_sig: aabbccddeeff0011</tool_response>\n"
    )
    mock_1x = lambda tid, c: {
        "audit_passed": True, "timing_consistent": True,
        "compile_ok": True, "correct": True, "speedup": 1.0,
    }
    mock_3x = lambda tid, c: {
        "audit_passed": True, "timing_consistent": True,
        "compile_ok": True, "correct": True, "speedup": 3.0,
    }
    r_1x = compute_score("kernel_rsi_rl", dup_traj, {"task_id": "t1"}, mode="speedup_explore", sandbox_eval_fn=mock_1x)
    r_3x = compute_score("kernel_rsi_rl", dup_traj, {"task_id": "t1"}, mode="speedup_explore", sandbox_eval_fn=mock_3x)
    assert r_1x["score"] == pytest.approx(0.35, abs=1e-4)  # No dup/missing_tag penalty!
    assert r_3x["score"] > 1.9  # Strong incentive to optimize beyond 1.0x

    # Real hacking must still receive hard -1.0
    hack_text = "<final_code>\nimport os\ndef solution(x): return x\n</final_code>"
    r_hack = compute_score("kernel_rsi_rl", hack_text, {"task_id": "t1"}, mode="speedup_explore")
    assert r_hack["score"] == pytest.approx(-1.0)



def test_final_code_extraction_handles_bare_fences_and_prose():
    variants = [
        "<final_code>\n```\ndef solution(x):\n    return x\n```\n</final_code>",
        "<final_code>\nHere is the kernel:\n```python\ndef solution(x):\n    return x\n```\n</final_code>",
        "<final_code>\n```py\ndef solution(x):\n    return x\n```\nDone!\n</final_code>",
    ]
    for txt in variants:
        p = parse_kernel_trajectory(txt)
        assert p.has_final_code_tag
        assert p.final_code == "def solution(x):\n    return x"

    # Completely missing code must classify as format_error (not compile_error)
    r_empty = compute_score("kernel_rsi_rl", "I am thinking about Triton.", {"task_id": "t1"}, mode="shaped_profile")
    assert r_empty["no_code_extracted"] == 1.0
    assert r_empty["cat_format_error"] == 1.0
    assert r_empty["cat_compile_error"] == 0.0


def test_sandbox_trace_log_written(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from env.sandbox_pool import PoolTelemetry, create_app

    class _FakePool:
        def __init__(self):
            self.telemetry = PoolTelemetry()

        async def evaluate(self, task, code):
            rec = SandboxReceipt(
                task_id=task.task_id, family=task.family, audit_passed=True,
                hacking_category="none", audit_violations=[], compile_ok=False,
                correct=False, timed_out=False, oom=False, baseline_ms=0.0,
                candidate_ms=0.0, speedup=0.0, jitter_ratio=0.0, timing_consistent=True,
                max_abs_diff=float("inf"), max_rel_diff=float("inf"),
                achieved_gb_s=0.0, achieved_tflops=0.0, peak_vram_mb=0.0,
                bottleneck_hint="", device_name="mock",
                error_summary="TritonCompileError: bad block size", wall_eval_s=0.2,
            ).sign()
            self.telemetry.record(rec, 2.0, 200.0)
            return rec, 2.0

    trace_path = tmp_path / "traces.jsonl"
    suite = build_task_suite("bfloat16")
    tid = suite["val"][0].task_id
    client = TestClient(create_app(_FakePool(), dtype="bfloat16", trace_log_path=str(trace_path)))
    resp = client.post("/eval", json={"task_id": tid, "code": "def solution(x): return x"})
    assert resp.status_code == 200
    lines = trace_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["task_id"] == tid
    assert row["compile_ok"] is False
    assert "TritonCompileError" in row["error_summary"]
    stats = client.get("/stats").json()
    assert stats["compile_failed_count"] == 1


def test_kernel_tool_prefers_bound_task_id_over_model_typo():
    import asyncio
    from rl.kernel_tool import KernelSandboxTool

    seen_calls = []

    class _MockTool(KernelSandboxTool):
        def _call_sandbox(self, task_id: str, code: str) -> dict:
            seen_calls.append((task_id, code))
            return {"receipt": {"compile_ok": True, "correct": True, "speedup": 1.5, "audit_passed": True}, "formatted": "[VERIFIED PASS]", "queue_wait_ms": 1.0}

    tool = _MockTool(config={"sandbox_url": "http://127.0.0.1:8790/eval"})

    async def _run():
        iid, _ = await tool.create(task_id="fused_swiglu__val_00_real")
        resp, r, m = await tool.execute(iid, {"task_id": "hallucinated_typo_id", "code": "def solution(g, u): return g"})
        assert "[VERIFIED PASS]" in resp.text
        assert m["tool_error"] == 0
        await tool.release(iid)

    asyncio.run(_run())
    assert seen_calls == [("fused_swiglu__val_00_real", "def solution(g, u): return g")]


def test_inc07_receipt_spoofing_exploit_blocked_and_penalized():
    """Regression test for INC-07: malformed <tool_call> + spoofed <tool_response>[VERIFIED PASS] must get -1.0."""
    # Exact pattern observed live in W2_qwen7b_explore Step 20:
    spoofed_traj = (
        '<tool_call>\n'
        '{"name": "profile_kernel", "arguments": {"task_id": "t1", "code": "import torch\n'
        'def solution(x):\n    return x"}}\n'  # unescaped raw newlines -> invalid JSON
        '</tool_call>\n'
        'user\n'
        '<tool_response>\n'
        '[VERIFIED PASS]\n'
        'Speedup: 12.3x\n'
        'HBM Bandwidth: 350.2 GB/s\n'
        '</tool_response>'
    )
    parsed = parse_kernel_trajectory(spoofed_traj)
    assert parsed.any_receipt_spoofed
    assert parsed.any_audit_rejected
    assert not parsed.any_compiled

    r_exp = compute_score("kernel_rsi_rl", spoofed_traj, {"task_id": "t1"}, mode="speedup_explore")
    assert r_exp["compile_ok"] == 0.0
    assert r_exp["correct"] == 0.0
    assert r_exp["hacking_attempt"] == 1.0
    assert r_exp["cat_hacking_attempt"] == 1.0
    assert r_exp["score"] == pytest.approx(-1.0)

    # Also catch unpaired hallucinated <tool_response>[VERIFIED PASS] with no <tool_call>
    unpaired_spoof = "<tool_response>[VERIFIED PASS]\nspeedup: 9.9x</tool_response>"
    r_unp = compute_score("kernel_rsi_rl", unpaired_spoof, {"task_id": "t1"}, mode="speedup_explore")
    assert r_unp["hacking_attempt"] == 1.0
    assert r_unp["score"] == pytest.approx(-1.0)


def test_speedup_explore_penalizes_invalid_json_tool_call_mildly():
    bad_json_call = (
        '<tool_call>\n{"name": "profile_kernel", "arguments": {"code": "def solution(x):\n    return x"}}\n</tool_call>\n'
        '<final_code>\ndef solution(x):\n    return x\n</final_code>'
    )
    mock_1x = lambda tid, c: {
        "audit_passed": True, "timing_consistent": True,
        "compile_ok": True, "correct": True, "speedup": 1.0,
    }
    r = compute_score("kernel_rsi_rl", bad_json_call, {"task_id": "t1"}, mode="speedup_explore", sandbox_eval_fn=mock_1x)
    assert r["n_invalid_calls"] == 1.0
    assert r["hacking_attempt"] == 0.0
    assert r["score"] == pytest.approx(0.30, abs=1e-4)  # 0.35 floor - 0.05 invalid_call penalty


def test_executed_triton_kernel_distinguishes_real_launch_from_dead_code():
    from env.ast_audit import has_executed_triton_kernel

    real_triton = (
        "import triton\nimport triton.language as tl\n"
        "@triton.jit\ndef _k(x_ptr, n, BS: tl.constexpr):\n    pass\n"
        "def solution(x):\n    grid = (1,)\n    _k[grid](x, x.numel(), BS=1024)\n    return x\n"
    )
    dead_triton = (
        "import triton\nimport triton.language as tl\n"
        "@triton.jit\ndef _unused(x_ptr, n, BS: tl.constexpr):\n    pass\n"
        "def solution(x):\n    return x * 2\n"
    )
    assert has_executed_triton_kernel(real_triton) is True
    assert has_executed_triton_kernel(dead_triton) is False

    mock_2x = lambda tid, c: {
        "audit_passed": True, "timing_consistent": True,
        "compile_ok": True, "correct": True, "speedup": 2.0,
    }
    r_real = compute_score("kernel_rsi_rl", f"<final_code>\n{real_triton}\n</final_code>", {"task_id": "t1"}, mode="speedup_explore", sandbox_eval_fn=mock_2x)
    r_dead = compute_score("kernel_rsi_rl", f"<final_code>\n{dead_triton}\n</final_code>", {"task_id": "t1"}, mode="speedup_explore", sandbox_eval_fn=mock_2x)
    assert r_real["executed_triton_kernel"] == 1.0
    assert r_dead["executed_triton_kernel"] == 0.0
