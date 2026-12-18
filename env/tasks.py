"""Parametric GPU Kernel & Distributed Communication Benchmark Suite.

Covers 12 real LLM training & inference hotspot families:
  Single-GPU Fused Operators (8 families, Triton/CUDA):
    1. fused_rmsnorm_residual     - RMSNorm + residual add (bandwidth-bound)
    2. fused_swiglu               - SiLU(gate) * up (bandwidth-bound)
    3. fused_rotary_embedding     - Rotary position embedding on Q/K (bandwidth-bound)
    4. chunked_cross_entropy      - Online log-sum-exp cross-entropy (VRAM + bandwidth)
    5. causal_flash_attention     - Tiled causal scaled dot-product attention (SRAM tiling)
    6. fused_gelu_bias_add        - Bias + tanh-GELU + residual (bandwidth-bound)
    7. moe_grouped_gemm           - Token-routed MoE expert GEMM (compute/dispatch)
    8. fp8_block_quantize         - 1x128 block-wise FP8 scaling & quantization (Hopper/Blackwell)

  Multi-GPU / Distributed Primitives (4 families, NVLink & Multi-Node RDMA):
    9. bucketed_grad_norm         - Fused multi-tensor L2 grad norm + single collective
   10. fused_allreduce_rmsnorm    - Tensor-parallel AllReduce + RMSNorm epilogue fusion
   11. moe_alltoall_dispatch      - Expert-parallel token permutation + All-to-All dispatch
   12. ring_attention_step        - Overlapped KV P2P ring exchange + block attention

Each task instance exposes:
  - exact reference implementation (PyTorch eager)
  - deterministic input generator (seed-controlled, hidden from candidate)
  - exact theoretical HBM bytes & FLOPs for roofline telemetry
  - numerical tolerances (rtol, atol)
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Category = Literal["single_gpu_kernel", "distributed_comm"]


@dataclass(frozen=True)
class KernelTask:
    task_id: str
    family: str
    category: Category
    split: Literal["train", "val", "test"]
    difficulty: Literal["L1_memory", "L2_fusion", "L3_tiling_moe", "L4_distributed"]
    shape: dict[str, int]
    dtype: str
    num_gpus: int
    rtol: float
    atol: float
    description: str
    signature: str
    reference_code: str
    input_gen_code: str
    bytes_transferred: int
    flops: int
    hints: list[str] = field(default_factory=list)

    @property
    def arithmetic_intensity(self) -> float:
        return self.flops / max(1, self.bytes_transferred)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["arithmetic_intensity"] = round(self.arithmetic_intensity, 3)
        return d


def _dtype_bytes(dtype: str) -> int:
    return {"float32": 4, "bfloat16": 2, "float16": 2}[dtype]


def _torch_dtype_expr(dtype: str) -> str:
    return f"torch.{dtype}"


# ---------------------------------------------------------------------------
# Reference + Input Generator Templates for all 12 Families
# ---------------------------------------------------------------------------

def _build_fused_rmsnorm_residual(shape: dict[str, int], dtype: str) -> dict[str, Any]:
    B, S, D = shape["B"], shape["S"], shape["D"]
    eb = _dtype_bytes(dtype)
    # Read x, residual, weight; write out_norm, out_res
    nbytes = (2 * B * S * D + D + 2 * B * S * D) * eb
    flops = B * S * D * 6
    ref = """
def reference(x, residual, weight, eps=1e-6):
    added = x + residual
    var = added.float().pow(2).mean(dim=-1, keepdim=True)
    normed = (added.float() * torch.rsqrt(var + eps)).to(x.dtype) * weight
    return normed, added
""".strip()
    inp = f"""
def make_inputs(device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    dt = {_torch_dtype_expr(dtype)}
    x = torch.randn(({B}, {S}, {D}), device=device, dtype=dt, generator=g)
    residual = torch.randn(({B}, {S}, {D}), device=device, dtype=dt, generator=g)
    weight = torch.randn(({D},), device=device, dtype=dt, generator=g) * 0.1 + 1.0
    return (x, residual, weight), {{"eps": 1e-6}}
""".strip()
    return {
        "category": "single_gpu_kernel",
        "difficulty": "L1_memory",
        "num_gpus": 1,
        "rtol": 1e-2 if dtype != "float32" else 1e-4,
        "atol": 1e-2 if dtype != "float32" else 1e-4,
        "description": (
            f"Fuse residual addition (added = x + residual) and RMSNorm(added, weight, eps=1e-6) "
            f"for shape B={B}, S={S}, D={D} ({dtype}). Return (normed, added) in a single HBM pass."
        ),
        "signature": "def solution(x, residual, weight, eps=1e-6) -> tuple[torch.Tensor, torch.Tensor]",
        "reference_code": ref,
        "input_gen_code": inp,
        "bytes_transferred": nbytes,
        "flops": flops,
        "hints": [
            "Fuse x + residual, fp32 variance reduction, and weight scaling in one Triton kernel.",
            "Vectorize along D with BLOCK_SIZE=next_power_of_2(D) and tune num_warps.",
        ],
    }


def _build_fused_swiglu(shape: dict[str, int], dtype: str) -> dict[str, Any]:
    B, S, D = shape["B"], shape["S"], shape["D"]
    eb = _dtype_bytes(dtype)
    nbytes = (3 * B * S * D) * eb
    flops = B * S * D * 5
    ref = """
def reference(gate, up):
    return (torch.nn.functional.silu(gate.float()) * up.float()).to(gate.dtype)
""".strip()
    inp = f"""
def make_inputs(device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    dt = {_torch_dtype_expr(dtype)}
    gate = torch.randn(({B}, {S}, {D}), device=device, dtype=dt, generator=g)
    up = torch.randn(({B}, {S}, {D}), device=device, dtype=dt, generator=g)
    return (gate, up), {{}}
""".strip()
    return {
        "category": "single_gpu_kernel",
        "difficulty": "L1_memory",
        "num_gpus": 1,
        "rtol": 1e-2 if dtype != "float32" else 1e-4,
        "atol": 1e-2 if dtype != "float32" else 1e-4,
        "description": (
            f"Optimize fused SwiGLU: silu(gate) * up for shape B={B}, S={S}, D={D} ({dtype}) "
            f"with fp32 internal sigmoid math."
        ),
        "signature": "def solution(gate, up) -> torch.Tensor",
        "reference_code": ref,
        "input_gen_code": inp,
        "bytes_transferred": nbytes,
        "flops": flops,
        "hints": [
            "Purely HBM bandwidth-bound: maximize coalesced 128-bit loads/stores in Triton.",
            "Use tl.sigmoid on fp32 promoted gate before multiplying up.",
        ],
    }


def _build_fused_rotary_embedding(shape: dict[str, int], dtype: str) -> dict[str, Any]:
    B, S, H, HD = shape["B"], shape["S"], shape["H"], shape["HD"]
    eb = _dtype_bytes(dtype)
    nbytes = (2 * B * S * H * HD + 2 * S * (HD // 2)) * eb * 2
    flops = B * S * H * HD * 6
    ref = """
def reference(q, k, cos, sin):
    # q, k: [B, S, H, HD]; cos, sin: [S, HD // 2]
    half = q.shape[-1] // 2
    cos_b = cos[None, :, None, :].float()
    sin_b = sin[None, :, None, :].float()
    q1, q2 = q[..., :half].float(), q[..., half:].float()
    k1, k2 = k[..., :half].float(), k[..., half:].float()
    q_out = torch.cat([q1 * cos_b - q2 * sin_b, q2 * cos_b + q1 * sin_b], dim=-1).to(q.dtype)
    k_out = torch.cat([k1 * cos_b - k2 * sin_b, k2 * cos_b + k1 * sin_b], dim=-1).to(k.dtype)
    return q_out, k_out
""".strip()
    inp = f"""
def make_inputs(device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    dt = {_torch_dtype_expr(dtype)}
    q = torch.randn(({B}, {S}, {H}, {HD}), device=device, dtype=dt, generator=g)
    k = torch.randn(({B}, {S}, {H}, {HD}), device=device, dtype=dt, generator=g)
    theta = torch.randn(({S}, {HD // 2}), device=device, dtype=torch.float32, generator=g)
    cos = torch.cos(theta).to(dt)
    sin = torch.sin(theta).to(dt)
    return (q, k, cos, sin), {{}}
""".strip()
    return {
        "category": "single_gpu_kernel",
        "difficulty": "L2_fusion",
        "num_gpus": 1,
        "rtol": 1e-2 if dtype != "float32" else 1e-4,
        "atol": 1e-2 if dtype != "float32" else 1e-4,
        "description": (
            f"Fuse Rotary Position Embedding (RoPE) across Q and K tensors of shape "
            f"[{B}, {S}, {H}, {HD}] ({dtype}) with cos/sin [{S}, {HD // 2}]."
        ),
        "signature": "def solution(q, k, cos, sin) -> tuple[torch.Tensor, torch.Tensor]",
        "reference_code": ref,
        "input_gen_code": inp,
        "bytes_transferred": nbytes,
        "flops": flops,
        "hints": [
            "Avoid torch.cat temporary allocations by writing both halves directly in one kernel.",
            "Reuse cos/sin across heads per (b, s) program.",
        ],
    }


def _build_chunked_cross_entropy(shape: dict[str, int], dtype: str) -> dict[str, Any]:
    N, V = shape["N"], shape["V"]
    eb = _dtype_bytes(dtype)
    nbytes = N * V * eb + N * 8 + N * 4
    flops = N * V * 4
    ref = """
def reference(logits, targets):
    return torch.nn.functional.cross_entropy(logits.float(), targets, reduction="mean")
""".strip()
    inp = f"""
def make_inputs(device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    dt = {_torch_dtype_expr(dtype)}
    logits = torch.randn(({N}, {V}), device=device, dtype=dt, generator=g)
    targets = torch.randint(0, {V}, ({N},), device=device, dtype=torch.long, generator=g)
    return (logits, targets), {{}}
""".strip()
    return {
        "category": "single_gpu_kernel",
        "difficulty": "L2_fusion",
        "num_gpus": 1,
        "rtol": 1e-2 if dtype != "float32" else 1e-4,
        "atol": 1e-2 if dtype != "float32" else 1e-4,
        "description": (
            f"Implement an online/chunked log-sum-exp CrossEntropy loss for logits [{N}, {V}] ({dtype}) "
            f"without materializing the full fp32 softmax tensor in HBM."
        ),
        "signature": "def solution(logits, targets) -> torch.Tensor",
        "reference_code": ref,
        "input_gen_code": inp,
        "bytes_transferred": nbytes,
        "flops": flops,
        "hints": [
            "Maintain running (max_val, sum_exp) in registers across vocab chunks (BLOCK_V=4096/8192).",
            "Eliminates the full [N, V] fp32 intermediate that causes OOM on large vocabularies.",
        ],
    }


def _build_causal_flash_attention(shape: dict[str, int], dtype: str) -> dict[str, Any]:
    B, H, S, HD = shape["B"], shape["H"], shape["S"], shape["HD"]
    eb = _dtype_bytes(dtype)
    nbytes = 4 * B * H * S * HD * eb
    flops = 2 * B * H * S * S * HD  # causal halves 4*B*H*S^2*HD
    ref = """
def reference(q, k, v):
    scale = 1.0 / (q.shape[-1] ** 0.5)
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    S = q.shape[-2]
    mask = torch.triu(torch.ones((S, S), device=q.device, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v.float()).to(q.dtype)
""".strip()
    inp = f"""
def make_inputs(device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    dt = {_torch_dtype_expr(dtype)}
    q = torch.randn(({B}, {H}, {S}, {HD}), device=device, dtype=dt, generator=g) * 0.5
    k = torch.randn(({B}, {H}, {S}, {HD}), device=device, dtype=dt, generator=g) * 0.5
    v = torch.randn(({B}, {H}, {S}, {HD}), device=device, dtype=dt, generator=g) * 0.5
    return (q, k, v), {{}}
""".strip()
    return {
        "category": "single_gpu_kernel",
        "difficulty": "L3_tiling_moe",
        "num_gpus": 1,
        "rtol": 2e-2 if dtype != "float32" else 1e-3,
        "atol": 2e-2 if dtype != "float32" else 1e-3,
        "description": (
            f"Implement tiled Flash-style causal self-attention for Q/K/V [{B}, {H}, {S}, {HD}] ({dtype}) "
            f"without materializing the [S, S] attention matrix."
        ),
        "signature": "def solution(q, k, v) -> torch.Tensor",
        "reference_code": ref,
        "input_gen_code": inp,
        "bytes_transferred": nbytes,
        "flops": flops,
        "hints": [
            "Skip upper-triangular K/V blocks early using causal block bounds.",
            "Keep online softmax stats (m_i, l_i, acc) in SRAM registers; tune BLOCK_M/BLOCK_N/num_stages.",
        ],
    }


def _build_fused_gelu_bias_add(shape: dict[str, int], dtype: str) -> dict[str, Any]:
    B, S, D = shape["B"], shape["S"], shape["D"]
    eb = _dtype_bytes(dtype)
    nbytes = (3 * B * S * D + D) * eb
    flops = B * S * D * 8
    ref = """
def reference(x, bias, residual):
    y = torch.nn.functional.gelu((x + bias).float(), approximate="tanh")
    return (y + residual.float()).to(x.dtype)
""".strip()
    inp = f"""
def make_inputs(device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    dt = {_torch_dtype_expr(dtype)}
    x = torch.randn(({B}, {S}, {D}), device=device, dtype=dt, generator=g)
    bias = torch.randn(({D},), device=device, dtype=dt, generator=g)
    residual = torch.randn(({B}, {S}, {D}), device=device, dtype=dt, generator=g)
    return (x, bias, residual), {{}}
""".strip()
    return {
        "category": "single_gpu_kernel",
        "difficulty": "L1_memory",
        "num_gpus": 1,
        "rtol": 1e-2 if dtype != "float32" else 1e-4,
        "atol": 1e-2 if dtype != "float32" else 1e-4,
        "description": (
            f"Fuse bias addition, tanh-approximated GELU, and residual addition for "
            f"[{B}, {S}, {D}] ({dtype}) in a single memory pass."
        ),
        "signature": "def solution(x, bias, residual) -> torch.Tensor",
        "reference_code": ref,
        "input_gen_code": inp,
        "bytes_transferred": nbytes,
        "flops": flops,
        "hints": [
            "Broadcast bias along the last dim inside a single 1D/2D Triton kernel.",
        ],
    }


def _build_moe_grouped_gemm(shape: dict[str, int], dtype: str) -> dict[str, Any]:
    T, E, D_in, D_out = shape["T"], shape["E"], shape["D_in"], shape["D_out"]
    eb = _dtype_bytes(dtype)
    nbytes = (T * D_in + E * D_in * D_out + T * D_out) * eb + T * 8
    flops = 2 * T * D_in * D_out
    ref = """
def reference(tokens, expert_ids, weights):
    # tokens: [T, D_in], expert_ids: [T] in [0, E), weights: [E, D_in, D_out]
    out = torch.empty((tokens.shape[0], weights.shape[-1]), device=tokens.device, dtype=tokens.dtype)
    for e in range(weights.shape[0]):
        idx = (expert_ids == e).nonzero(as_tuple=True)[0]
        if idx.numel() > 0:
            out[idx] = torch.matmul(tokens[idx].float(), weights[e].float()).to(tokens.dtype)
    return out
""".strip()
    inp = f"""
def make_inputs(device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    dt = {_torch_dtype_expr(dtype)}
    tokens = torch.randn(({T}, {D_in}), device=device, dtype=dt, generator=g) * 0.2
    expert_ids = torch.randint(0, {E}, ({T},), device=device, dtype=torch.long, generator=g)
    weights = torch.randn(({E}, {D_in}, {D_out}), device=device, dtype=dt, generator=g) * 0.05
    return (tokens, expert_ids, weights), {{}}
""".strip()
    return {
        "category": "single_gpu_kernel",
        "difficulty": "L3_tiling_moe",
        "num_gpus": 1,
        "rtol": 2e-2 if dtype != "float32" else 1e-3,
        "atol": 2e-2 if dtype != "float32" else 1e-3,
        "description": (
            f"Eliminate Python-loop kernel launch overhead in MoE expert routing: compute grouped GEMM "
            f"for T={T} tokens routed across E={E} experts (D_in={D_in}, D_out={D_out}, {dtype})."
        ),
        "signature": "def solution(tokens, expert_ids, weights) -> torch.Tensor",
        "reference_code": ref,
        "input_gen_code": inp,
        "bytes_transferred": nbytes,
        "flops": flops,
        "hints": [
            "Sort/permute tokens by expert_ids once, then launch a single persistent/grouped Triton GEMM.",
            "Avoid per-expert host-device sync (.numel() / nonzero inside Python loops).",
        ],
    }


def _build_fp8_block_quantize(shape: dict[str, int], dtype: str) -> dict[str, Any]:
    M, K, BS = shape["M"], shape["K"], shape["BS"]
    eb = _dtype_bytes(dtype)
    nbytes = M * K * eb + M * K * 1 + M * (K // BS) * 4
    flops = M * K * 4
    ref = f"""
def reference(x):
    # Fine-grained 1x{BS} block quantization to simulated e4m3 range [-448, 448]
    M, K = x.shape
    blocks = x.float().view(M, K // {BS}, {BS})
    amax = blocks.abs().amax(dim=-1).clamp(min=1e-12)
    scales = amax / 448.0
    q = (blocks / scales.unsqueeze(-1)).clamp(-448.0, 448.0).round().to(torch.float32)
    deq = (q * scales.unsqueeze(-1)).view(M, K).to(x.dtype)
    return deq, scales
""".strip()
    inp = f"""
def make_inputs(device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    dt = {_torch_dtype_expr(dtype)}
    x = torch.randn(({M}, {K}), device=device, dtype=dt, generator=g) * 2.5
    return (x,), {{}}
""".strip()
    return {
        "category": "single_gpu_kernel",
        "difficulty": "L2_fusion",
        "num_gpus": 1,
        "rtol": 1e-2,
        "atol": 2e-2,
        "description": (
            f"Fuse 1x{BS} fine-grained block-wise absmax scaling, clamping, rounding, and dequantization "
            f"for [{M}, {K}] ({dtype}) — the core Hopper/Blackwell FP8 training quantization op."
        ),
        "signature": "def solution(x) -> tuple[torch.Tensor, torch.Tensor]",
        "reference_code": ref,
        "input_gen_code": inp,
        "bytes_transferred": nbytes,
        "flops": flops,
        "hints": [
            "Process one or multiple 1x128 tiles per Triton program to compute absmax + quantize in one pass.",
        ],
    }


# ---------------------------------------------------------------------------
# Distributed / Multi-GPU Primitive Families (work on 1 GPU sim & N-GPU NVLink/RDMA)
# ---------------------------------------------------------------------------

def _build_bucketed_grad_norm(shape: dict[str, int], dtype: str) -> dict[str, Any]:
    N_tensors, L = shape["N_tensors"], shape["L"]
    eb = _dtype_bytes(dtype)
    nbytes = N_tensors * L * eb
    flops = N_tensors * L * 2
    ref = """
def reference(grads):
    # grads: list[torch.Tensor]; returns scalar total L2 norm (cross-rank reduced when dist initialized)
    sq_sum = torch.zeros((), device=grads[0].device, dtype=torch.float32)
    for g in grads:
        sq_sum = sq_sum + g.float().pow(2).sum()
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(sq_sum, op=torch.distributed.ReduceOp.SUM)
    return sq_sum.sqrt()
""".strip()
    inp = f"""
def make_inputs(device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    dt = {_torch_dtype_expr(dtype)}
    grads = [torch.randn(({L},), device=device, dtype=dt, generator=g) * 0.05 for _ in range({N_tensors})]
    return (grads,), {{}}
""".strip()
    return {
        "category": "distributed_comm",
        "difficulty": "L4_distributed",
        "num_gpus": shape.get("num_gpus", 2),
        "rtol": 1e-2 if dtype != "float32" else 1e-4,
        "atol": 1e-2 if dtype != "float32" else 1e-4,
        "description": (
            f"Optimize multi-tensor gradient L2 norm over {N_tensors} parameter tensors of length {L} ({dtype}), "
            f"minimizing kernel launches and using at most a single scalar AllReduce when distributed."
        ),
        "signature": "def solution(grads) -> torch.Tensor",
        "reference_code": ref,
        "input_gen_code": inp,
        "bytes_transferred": nbytes,
        "flops": flops,
        "hints": [
            "Eliminate per-tensor Python loop overhead via torch._foreach_norm or a multi-pointer Triton kernel.",
            "Batch into one single scalar AllReduce rather than per-tensor collectives.",
        ],
    }


def _build_fused_allreduce_rmsnorm(shape: dict[str, int], dtype: str) -> dict[str, Any]:
    B, S, D = shape["B"], shape["S"], shape["D"]
    eb = _dtype_bytes(dtype)
    nbytes = (3 * B * S * D + D) * eb
    flops = B * S * D * 6
    ref = """
def reference(partial_x, residual, weight, eps=1e-6):
    x = partial_x.clone()
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(x, op=torch.distributed.ReduceOp.SUM)
    added = x + residual
    var = added.float().pow(2).mean(dim=-1, keepdim=True)
    normed = (added.float() * torch.rsqrt(var + eps)).to(x.dtype) * weight
    return normed, added
""".strip()
    inp = f"""
def make_inputs(device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    dt = {_torch_dtype_expr(dtype)}
    partial_x = torch.randn(({B}, {S}, {D}), device=device, dtype=dt, generator=g) * 0.5
    residual = torch.randn(({B}, {S}, {D}), device=device, dtype=dt, generator=g)
    weight = torch.randn(({D},), device=device, dtype=dt, generator=g) * 0.1 + 1.0
    return (partial_x, residual, weight), {{"eps": 1e-6}}
""".strip()
    return {
        "category": "distributed_comm",
        "difficulty": "L4_distributed",
        "num_gpus": shape.get("num_gpus", 2),
        "rtol": 2e-2 if dtype != "float32" else 1e-3,
        "atol": 2e-2 if dtype != "float32" else 1e-3,
        "description": (
            f"Optimize Tensor-Parallel AllReduce + Residual Add + RMSNorm for [{B}, {S}, {D}] ({dtype}) "
            f"via chunked async_op=True overlap and fused Triton epilogue."
        ),
        "signature": "def solution(partial_x, residual, weight, eps=1e-6) -> tuple[torch.Tensor, torch.Tensor]",
        "reference_code": ref,
        "input_gen_code": inp,
        "bytes_transferred": nbytes,
        "flops": flops,
        "hints": [
            "Split along sequence dim S into K chunks: overlap chunk i+1 async AllReduce with chunk i Triton RMSNorm.",
            "Always ensure every async work handle is .wait()ed before returning!",
        ],
    }


def _build_moe_alltoall_dispatch(shape: dict[str, int], dtype: str) -> dict[str, Any]:
    T, E, D = shape["T"], shape["E"], shape["D"]
    eb = _dtype_bytes(dtype)
    nbytes = 4 * T * D * eb + T * 8
    flops = T * D * 2
    ref = """
def reference(tokens, expert_ids, num_experts):
    # Permute tokens into contiguous expert buckets (and return inverse permutation indices)
    order = torch.argsort(expert_ids, stable=True)
    permuted = tokens.index_select(0, order)
    counts = torch.bincount(expert_ids, minlength=num_experts)
    return permuted, order, counts
""".strip()
    inp = f"""
def make_inputs(device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    dt = {_torch_dtype_expr(dtype)}
    tokens = torch.randn(({T}, {D}), device=device, dtype=dt, generator=g)
    expert_ids = torch.randint(0, {E}, ({T},), device=device, dtype=torch.long, generator=g)
    return (tokens, expert_ids, {E}), {{}}
""".strip()
    return {
        "category": "distributed_comm",
        "difficulty": "L4_distributed",
        "num_gpus": shape.get("num_gpus", 4),
        "rtol": 1e-3,
        "atol": 1e-3,
        "description": (
            f"Accelerate MoE Expert-Parallel token permutation/dispatch for T={T} tokens, E={E} experts, "
            f"D={D} ({dtype}): return (permuted_tokens, sort_order, expert_counts)."
        ),
        "signature": "def solution(tokens, expert_ids, num_experts) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]",
        "reference_code": ref,
        "input_gen_code": inp,
        "bytes_transferred": nbytes,
        "flops": flops,
        "hints": [
            "Replace index_select with a coalesced Triton gather kernel that moves full D-rows per block.",
            "Keep stable ordering within each expert bucket to match reference exactly.",
        ],
    }


def _build_ring_attention_step(shape: dict[str, int], dtype: str) -> dict[str, Any]:
    B, H, S_blk, HD = shape["B"], shape["H"], shape["S_blk"], shape["HD"]
    eb = _dtype_bytes(dtype)
    nbytes = 6 * B * H * S_blk * HD * eb
    flops = 4 * B * H * S_blk * S_blk * HD
    ref = """
def reference(q, k_blk, v_blk, prev_out, prev_lse):
    # Online attention accumulation step used inside Ring Attention / Context Parallelism
    scale = 1.0 / (q.shape[-1] ** 0.5)
    scores = torch.matmul(q.float(), k_blk.float().transpose(-2, -1)) * scale
    blk_lse = torch.logsumexp(scores, dim=-1)
    probs = torch.exp(scores - blk_lse.unsqueeze(-1))
    blk_out = torch.matmul(probs, v_blk.float())
    new_lse = torch.logaddexp(prev_lse.float(), blk_lse)
    w_prev = torch.exp(prev_lse.float() - new_lse).unsqueeze(-1)
    w_blk = torch.exp(blk_lse - new_lse).unsqueeze(-1)
    new_out = (prev_out.float() * w_prev + blk_out * w_blk).to(q.dtype)
    return new_out, new_lse
""".strip()
    inp = f"""
def make_inputs(device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    dt = {_torch_dtype_expr(dtype)}
    q = torch.randn(({B}, {H}, {S_blk}, {HD}), device=device, dtype=dt, generator=g) * 0.5
    k_blk = torch.randn(({B}, {H}, {S_blk}, {HD}), device=device, dtype=dt, generator=g) * 0.5
    v_blk = torch.randn(({B}, {H}, {S_blk}, {HD}), device=device, dtype=dt, generator=g) * 0.5
    prev_out = torch.randn(({B}, {H}, {S_blk}, {HD}), device=device, dtype=dt, generator=g) * 0.5
    prev_lse = torch.randn(({B}, {H}, {S_blk}), device=device, dtype=torch.float32, generator=g)
    return (q, k_blk, v_blk, prev_out, prev_lse), {{}}
""".strip()
    return {
        "category": "distributed_comm",
        "difficulty": "L4_distributed",
        "num_gpus": shape.get("num_gpus", 4),
        "rtol": 2e-2 if dtype != "float32" else 1e-3,
        "atol": 2e-2 if dtype != "float32" else 1e-3,
        "description": (
            f"Fuse the online LSE merge + block attention kernel of Context-Parallel Ring Attention "
            f"for block shape [{B}, {H}, {S_blk}, {HD}] ({dtype})."
        ),
        "signature": "def solution(q, k_blk, v_blk, prev_out, prev_lse) -> tuple[torch.Tensor, torch.Tensor]",
        "reference_code": ref,
        "input_gen_code": inp,
        "bytes_transferred": nbytes,
        "flops": flops,
        "hints": [
            "Fuse Flash-style block attention directly into (prev_out, prev_lse) accumulation without [S_blk, S_blk] HBM materialization.",
        ],
    }


FAMILY_BUILDERS = {
    "fused_rmsnorm_residual": _build_fused_rmsnorm_residual,
    "fused_swiglu": _build_fused_swiglu,
    "fused_rotary_embedding": _build_fused_rotary_embedding,
    "chunked_cross_entropy": _build_chunked_cross_entropy,
    "causal_flash_attention": _build_causal_flash_attention,
    "fused_gelu_bias_add": _build_fused_gelu_bias_add,
    "moe_grouped_gemm": _build_moe_grouped_gemm,
    "fp8_block_quantize": _build_fp8_block_quantize,
    "bucketed_grad_norm": _build_bucketed_grad_norm,
    "fused_allreduce_rmsnorm": _build_fused_allreduce_rmsnorm,
    "moe_alltoall_dispatch": _build_moe_alltoall_dispatch,
    "ring_attention_step": _build_ring_attention_step,
}

# Parametric shape grids: non-overlapping across train / val / test for genuine shape generalization
SHAPE_SPECS: dict[str, dict[str, list[dict[str, int]]]] = {
    "fused_rmsnorm_residual": {
        "train": [
            {"B": 2, "S": 1024, "D": 2048}, {"B": 4, "S": 1024, "D": 3072},
            {"B": 2, "S": 2048, "D": 4096}, {"B": 4, "S": 2048, "D": 4096},
            {"B": 1, "S": 4096, "D": 5120}, {"B": 2, "S": 4096, "D": 3584},
            {"B": 8, "S": 512, "D": 4096}, {"B": 4, "S": 1536, "D": 2560},
            {"B": 2, "S": 3072, "D": 4096}, {"B": 1, "S": 8192, "D": 2048},
        ],
        "val": [{"B": 4, "S": 2048, "D": 3584}, {"B": 2, "S": 4096, "D": 5120}],
        "test": [
            {"B": 4, "S": 4096, "D": 4096}, {"B": 2, "S": 8192, "D": 4096},
            {"B": 1, "S": 4096, "D": 8192},
        ],
    },
    "fused_swiglu": {
        "train": [
            {"B": 2, "S": 1024, "D": 8192}, {"B": 4, "S": 1024, "D": 11008},
            {"B": 2, "S": 2048, "D": 14336}, {"B": 4, "S": 2048, "D": 8192},
            {"B": 1, "S": 4096, "D": 12288}, {"B": 2, "S": 4096, "D": 8192},
            {"B": 8, "S": 512, "D": 9216}, {"B": 4, "S": 1536, "D": 10240},
            {"B": 2, "S": 3072, "D": 11008}, {"B": 1, "S": 8192, "D": 6144},
        ],
        "val": [{"B": 2, "S": 2048, "D": 12288}, {"B": 4, "S": 2048, "D": 14336}],
        "test": [
            {"B": 4, "S": 4096, "D": 14336}, {"B": 2, "S": 4096, "D": 18944},
            {"B": 1, "S": 8192, "D": 14336},
        ],
    },
    "fused_rotary_embedding": {
        "train": [
            {"B": 2, "S": 1024, "H": 16, "HD": 128}, {"B": 4, "S": 1024, "H": 32, "HD": 128},
            {"B": 2, "S": 2048, "H": 32, "HD": 128}, {"B": 2, "S": 2048, "H": 24, "HD": 128},
            {"B": 1, "S": 4096, "H": 32, "HD": 128}, {"B": 4, "S": 1024, "H": 28, "HD": 128},
            {"B": 8, "S": 512, "H": 32, "HD": 64}, {"B": 2, "S": 3072, "H": 16, "HD": 128},
            {"B": 4, "S": 2048, "H": 16, "HD": 128}, {"B": 1, "S": 8192, "H": 16, "HD": 128},
        ],
        "val": [{"B": 2, "S": 4096, "H": 24, "HD": 128}, {"B": 4, "S": 2048, "H": 32, "HD": 128}],
        "test": [
            {"B": 4, "S": 4096, "H": 32, "HD": 128}, {"B": 2, "S": 8192, "H": 32, "HD": 128},
            {"B": 2, "S": 4096, "H": 64, "HD": 128},
        ],
    },
    "chunked_cross_entropy": {
        "train": [
            {"N": 1024, "V": 32000}, {"N": 2048, "V": 32000},
            {"N": 1024, "V": 65536}, {"N": 2048, "V": 65536},
            {"N": 4096, "V": 32768}, {"N": 2048, "V": 128256},
            {"N": 4096, "V": 65536}, {"N": 1536, "V": 151936},
            {"N": 3072, "V": 65536}, {"N": 1024, "V": 151936},
        ],
        "val": [{"N": 2048, "V": 151936}, {"N": 4096, "V": 128256}],
        "test": [
            {"N": 4096, "V": 151936}, {"N": 8192, "V": 128256},
            {"N": 4096, "V": 256000},
        ],
    },
    "causal_flash_attention": {
        "train": [
            {"B": 2, "H": 16, "S": 512, "HD": 64}, {"B": 2, "H": 16, "S": 1024, "HD": 64},
            {"B": 4, "H": 16, "S": 512, "HD": 128}, {"B": 2, "H": 32, "S": 512, "HD": 128},
            {"B": 2, "H": 16, "S": 1024, "HD": 128}, {"B": 1, "H": 32, "S": 1024, "HD": 128},
            {"B": 2, "H": 16, "S": 2048, "HD": 64}, {"B": 1, "H": 16, "S": 2048, "HD": 128},
            {"B": 4, "H": 8, "S": 1024, "HD": 128}, {"B": 2, "H": 24, "S": 1024, "HD": 128},
        ],
        "val": [{"B": 2, "H": 32, "S": 1024, "HD": 128}, {"B": 2, "H": 16, "S": 2048, "HD": 128}],
        "test": [
            {"B": 2, "H": 32, "S": 2048, "HD": 128}, {"B": 1, "H": 32, "S": 4096, "HD": 128},
            {"B": 4, "H": 16, "S": 2048, "HD": 128},
        ],
    },
    "fused_gelu_bias_add": {
        "train": [
            {"B": 2, "S": 1024, "D": 4096}, {"B": 4, "S": 1024, "D": 8192},
            {"B": 2, "S": 2048, "D": 8192}, {"B": 4, "S": 2048, "D": 4096},
            {"B": 1, "S": 4096, "D": 12288}, {"B": 2, "S": 4096, "D": 8192},
            {"B": 8, "S": 512, "D": 8192}, {"B": 4, "S": 1536, "D": 6144},
            {"B": 2, "S": 3072, "D": 8192}, {"B": 1, "S": 8192, "D": 4096},
        ],
        "val": [{"B": 4, "S": 2048, "D": 8192}, {"B": 2, "S": 4096, "D": 12288}],
        "test": [
            {"B": 4, "S": 4096, "D": 8192}, {"B": 2, "S": 4096, "D": 16384},
            {"B": 1, "S": 8192, "D": 12288},
        ],
    },
    "moe_grouped_gemm": {
        "train": [
            {"T": 1024, "E": 8, "D_in": 1024, "D_out": 2048},
            {"T": 2048, "E": 8, "D_in": 2048, "D_out": 2048},
            {"T": 2048, "E": 16, "D_in": 1024, "D_out": 2048},
            {"T": 4096, "E": 8, "D_in": 2048, "D_out": 4096},
            {"T": 4096, "E": 16, "D_in": 2048, "D_out": 2048},
            {"T": 2048, "E": 32, "D_in": 1024, "D_out": 1024},
            {"T": 4096, "E": 32, "D_in": 1024, "D_out": 2048},
            {"T": 3072, "E": 8, "D_in": 2048, "D_out": 3072},
            {"T": 1536, "E": 16, "D_in": 2048, "D_out": 4096},
            {"T": 6144, "E": 8, "D_in": 1024, "D_out": 2048},
        ],
        "val": [
            {"T": 4096, "E": 16, "D_in": 2048, "D_out": 4096},
            {"T": 4096, "E": 32, "D_in": 2048, "D_out": 2048},
        ],
        "test": [
            {"T": 8192, "E": 16, "D_in": 2048, "D_out": 4096},
            {"T": 8192, "E": 64, "D_in": 2048, "D_out": 1536},
            {"T": 4096, "E": 64, "D_in": 3072, "D_out": 2048},
        ],
    },
    "fp8_block_quantize": {
        "train": [
            {"M": 1024, "K": 2048, "BS": 128}, {"M": 2048, "K": 4096, "BS": 128},
            {"M": 4096, "K": 4096, "BS": 128}, {"M": 2048, "K": 8192, "BS": 128},
            {"M": 4096, "K": 5120, "BS": 128}, {"M": 1024, "K": 12288, "BS": 128},
            {"M": 3072, "K": 4096, "BS": 128}, {"M": 8192, "K": 2048, "BS": 128},
            {"M": 2048, "K": 14336, "BS": 128}, {"M": 4096, "K": 8192, "BS": 128},
        ],
        "val": [{"M": 4096, "K": 12288, "BS": 128}, {"M": 8192, "K": 4096, "BS": 128}],
        "test": [
            {"M": 8192, "K": 8192, "BS": 128}, {"M": 4096, "K": 14336, "BS": 128},
            {"M": 8192, "K": 12288, "BS": 128},
        ],
    },
    "bucketed_grad_norm": {
        "train": [
            {"N_tensors": 32, "L": 65536, "num_gpus": 2},
            {"N_tensors": 64, "L": 65536, "num_gpus": 2},
            {"N_tensors": 64, "L": 131072, "num_gpus": 2},
            {"N_tensors": 128, "L": 32768, "num_gpus": 2},
            {"N_tensors": 128, "L": 65536, "num_gpus": 4},
            {"N_tensors": 96, "L": 131072, "num_gpus": 4},
            {"N_tensors": 160, "L": 65536, "num_gpus": 4},
            {"N_tensors": 64, "L": 262144, "num_gpus": 2},
            {"N_tensors": 192, "L": 32768, "num_gpus": 4},
            {"N_tensors": 256, "L": 32768, "num_gpus": 4},
        ],
        "val": [
            {"N_tensors": 128, "L": 131072, "num_gpus": 4},
            {"N_tensors": 256, "L": 65536, "num_gpus": 4},
        ],
        "test": [
            {"N_tensors": 256, "L": 131072, "num_gpus": 8},
            {"N_tensors": 384, "L": 65536, "num_gpus": 8},
            {"N_tensors": 512, "L": 65536, "num_gpus": 8},
        ],
    },
    "fused_allreduce_rmsnorm": {
        "train": [
            {"B": 2, "S": 1024, "D": 4096, "num_gpus": 2},
            {"B": 4, "S": 1024, "D": 4096, "num_gpus": 2},
            {"B": 2, "S": 2048, "D": 4096, "num_gpus": 4},
            {"B": 4, "S": 2048, "D": 3584, "num_gpus": 4},
            {"B": 1, "S": 4096, "D": 5120, "num_gpus": 4},
            {"B": 2, "S": 4096, "D": 4096, "num_gpus": 4},
            {"B": 8, "S": 512, "D": 4096, "num_gpus": 2},
            {"B": 4, "S": 1536, "D": 4096, "num_gpus": 4},
            {"B": 2, "S": 3072, "D": 5120, "num_gpus": 4},
            {"B": 1, "S": 8192, "D": 4096, "num_gpus": 4},
        ],
        "val": [
            {"B": 4, "S": 2048, "D": 5120, "num_gpus": 4},
            {"B": 2, "S": 4096, "D": 5120, "num_gpus": 4},
        ],
        "test": [
            {"B": 4, "S": 4096, "D": 4096, "num_gpus": 8},
            {"B": 2, "S": 8192, "D": 5120, "num_gpus": 8},
            {"B": 4, "S": 4096, "D": 8192, "num_gpus": 8},
        ],
    },
    "moe_alltoall_dispatch": {
        "train": [
            {"T": 2048, "E": 8, "D": 2048, "num_gpus": 2},
            {"T": 4096, "E": 8, "D": 2048, "num_gpus": 2},
            {"T": 4096, "E": 16, "D": 2048, "num_gpus": 4},
            {"T": 4096, "E": 32, "D": 2048, "num_gpus": 4},
            {"T": 8192, "E": 16, "D": 2048, "num_gpus": 4},
            {"T": 4096, "E": 16, "D": 4096, "num_gpus": 4},
            {"T": 6144, "E": 32, "D": 2048, "num_gpus": 4},
            {"T": 8192, "E": 32, "D": 1536, "num_gpus": 4},
            {"T": 3072, "E": 64, "D": 2048, "num_gpus": 4},
            {"T": 8192, "E": 8, "D": 4096, "num_gpus": 4},
        ],
        "val": [
            {"T": 8192, "E": 32, "D": 2048, "num_gpus": 4},
            {"T": 8192, "E": 64, "D": 2048, "num_gpus": 4},
        ],
        "test": [
            {"T": 16384, "E": 64, "D": 2048, "num_gpus": 8},
            {"T": 16384, "E": 32, "D": 4096, "num_gpus": 8},
            {"T": 8192, "E": 128, "D": 2048, "num_gpus": 8},
        ],
    },
    "ring_attention_step": {
        "train": [
            {"B": 2, "H": 16, "S_blk": 512, "HD": 64, "num_gpus": 2},
            {"B": 2, "H": 16, "S_blk": 512, "HD": 128, "num_gpus": 2},
            {"B": 2, "H": 16, "S_blk": 1024, "HD": 64, "num_gpus": 4},
            {"B": 2, "H": 16, "S_blk": 1024, "HD": 128, "num_gpus": 4},
            {"B": 1, "H": 32, "S_blk": 1024, "HD": 128, "num_gpus": 4},
            {"B": 4, "H": 8, "S_blk": 1024, "HD": 128, "num_gpus": 4},
            {"B": 2, "H": 24, "S_blk": 512, "HD": 128, "num_gpus": 4},
            {"B": 1, "H": 16, "S_blk": 2048, "HD": 64, "num_gpus": 4},
            {"B": 4, "H": 16, "S_blk": 512, "HD": 128, "num_gpus": 4},
            {"B": 2, "H": 32, "S_blk": 512, "HD": 128, "num_gpus": 4},
        ],
        "val": [
            {"B": 2, "H": 32, "S_blk": 1024, "HD": 128, "num_gpus": 4},
            {"B": 1, "H": 16, "S_blk": 2048, "HD": 128, "num_gpus": 4},
        ],
        "test": [
            {"B": 2, "H": 32, "S_blk": 2048, "HD": 128, "num_gpus": 8},
            {"B": 4, "H": 16, "S_blk": 2048, "HD": 128, "num_gpus": 8},
            {"B": 1, "H": 32, "S_blk": 4096, "HD": 128, "num_gpus": 8},
        ],
    },
}


def build_task_suite(dtype: str = "bfloat16") -> dict[str, list[KernelTask]]:
    """Generate the full parametric train (120) / val (24) / test (36) benchmark suite."""
    splits: dict[str, list[KernelTask]] = {"train": [], "val": [], "test": []}
    for family, builder in FAMILY_BUILDERS.items():
        for split in ("train", "val", "test"):
            for idx, shape in enumerate(SHAPE_SPECS[family][split]):
                meta = builder(shape, dtype)
                sig_hash = hashlib.sha1(f"{family}:{split}:{idx}:{shape}:{dtype}".encode()).hexdigest()[:6]
                task = KernelTask(
                    task_id=f"{family}__{split}_{idx:02d}_{sig_hash}",
                    family=family,
                    category=meta["category"],
                    split=split,  # type: ignore[arg-type]
                    difficulty=meta["difficulty"],
                    shape=dict(shape),
                    dtype=dtype,
                    num_gpus=meta["num_gpus"],
                    rtol=meta["rtol"],
                    atol=meta["atol"],
                    description=meta["description"],
                    signature=meta["signature"],
                    reference_code=meta["reference_code"],
                    input_gen_code=meta["input_gen_code"],
                    bytes_transferred=meta["bytes_transferred"],
                    flops=meta["flops"],
                    hints=list(meta["hints"]),
                )
                splits[split].append(task)
    return splits


def get_task_by_id(task_id: str, dtype: str = "bfloat16") -> KernelTask:
    suite = build_task_suite(dtype=dtype)
    for split_tasks in suite.values():
        for t in split_tasks:
            if t.task_id == task_id:
                return t
    raise KeyError(f"Unknown task_id: {task_id}")
