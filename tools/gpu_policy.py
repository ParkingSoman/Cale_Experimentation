"""Executable GPU routing, precision, sharding, and determinism policy.

Replaces prose guardrails previously repeated across GEMINI.md,
.agents/skills/uva-gpu-cluster/SKILL.md, and experiment-hygiene.md.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Final, Sequence

# Cards strictly slower than local Apple M5 (24 GB MPS bf16) or incompatible (< sm_75).
BANNED_GPUS: Final[frozenset[str]] = frozenset({
    "a16",
    "rtx_4000",
    "rtx_2080ti",
    "a4000",
    "tesla_p100",
    "gtx_1080ti",
})

PRIMARY_BETTER_THAN_MAC_GPUS: Final[tuple[str, ...]] = (
    "h100_94gb",
    "a100_80gb",
    "a100_40gb",
    "a40",
)

WIDEN_ALLOWED_GPUS: Final[tuple[str, ...]] = PRIMARY_BETTER_THAN_MAC_GPUS + (
    "rtx_6000",
    "rtx_5080",
    "rtx_4000_ada",
    "a4500",
)

ALLOWED_GPU_SET: Final[frozenset[str]] = frozenset(WIDEN_ALLOWED_GPUS)
MAX_UPLOAD_MIB: Final[float] = 85.0
MIN_NATIVE_BF16_SM_MAJOR: Final[int] = 8


def recommended_gpu_constraint(widen: bool = False) -> str:
    """Return the Slurm pipe-delimited GPU constraint honoring the Apple M5 floor."""
    cards = WIDEN_ALLOWED_GPUS if widen else PRIMARY_BETTER_THAN_MAC_GPUS
    return "|".join(cards)


def validate_gpu_constraint(constraint: str) -> list[str]:
    """Parse and validate a pipe-delimited UVA GPU constraint string.

    Raises ValueError if empty, if any banned card appears, or if any unknown card
    outside the Better-Than-Mac allowlist is requested.
    """
    raw_cards = [c.strip().lower() for c in constraint.split("|") if c.strip()]
    if not raw_cards:
        raise ValueError("GPU constraint cannot be empty.")
    banned = [c for c in raw_cards if c in BANNED_GPUS]
    if banned:
        raise ValueError(
            f"Banned GPU(s) below Apple M5 floor or <sm_75: {banned}. "
            f"Allowed: {WIDEN_ALLOWED_GPUS}"
        )
    unknown = [c for c in raw_cards if c not in ALLOWED_GPU_SET]
    if unknown:
        raise ValueError(
            f"Unapproved GPU card(s) outside Better-Than-Mac tier: {unknown}. "
            f"Allowed: {WIDEN_ALLOWED_GPUS}"
        )
    return raw_cards


def supports_native_bf16(device: Any = None) -> bool:
    """True only on Ampere+ (sm >= 8) CUDA with bf16 support, or MPS.

    Prevents Turing Quadro RTX 6000 (sm_75) false-positive bf16 DeltaNet conv1d crashes.
    """
    import torch

    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return True
        else:
            return False
    dev = torch.device(device)
    if dev.type == "mps":
        return True
    if dev.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(dev)
    return major >= MIN_NATIVE_BF16_SM_MAJOR and bool(torch.cuda.is_bf16_supported())


def set_exact_determinism() -> None:
    """Disable TF32 and enable deterministic cuDNN kernels for 0.0 cross-run diff."""
    import torch

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def assert_upload_within_limit(path: str | Path, max_mib: float = MAX_UPLOAD_MIB) -> float:
    """Verify a file is safely below UVA's 90 MiB per-file tunnel upload cap."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Upload artifact does not exist: {p}")
    size_mib = p.stat().st_size / (1024.0 * 1024.0)
    if size_mib > max_mib:
        raise ValueError(
            f"Artifact {p.name} is {size_mib:.2f} MiB, exceeding the {max_mib:.1f} MiB "
            "safe upload limit (UVA tunnel cap is 90 MiB). Shard with clone_for_shard_save()."
        )
    return size_mib


def clone_for_shard_save(tensor_slice: Any) -> Any:
    """Return a CPU-resident owned copy so torch.save never leaks parent storage or GPU device tags."""
    return tensor_slice.detach().cpu().clone()


def validate_memory_gb(memory_gb: Any) -> float:
    """Validate finite positive Slurm memory_gb (rejects bool, NaN, inf, <= 0)."""
    if isinstance(memory_gb, bool) or not isinstance(memory_gb, (int, float)) or not math.isfinite(memory_gb) or memory_gb <= 0:
        raise ValueError(f"memory_gb must be a finite positive number, got {memory_gb!r}")
    return float(memory_gb)


def deterministic_top_subspace(X: Any, k: int) -> Any:
    """Pure-PyTorch deterministic top-k right singular basis (d, k) with 0.0 cross-run diff.

    Runs exact float64 SVD (falling back to CPU for Apple MPS tensors which lack float64),
    enforces 1 <= k <= min(n, d) to avoid arbitrary nullspace vectors, and canonicalizes column signs.
    """
    import torch

    if not torch.is_tensor(X) or X.ndim != 2:
        raise ValueError("X must be a 2D torch.Tensor.")
    n, d = X.shape
    max_k = min(n, d)
    if isinstance(k, bool) or not isinstance(k, int) or k < 1 or k > max_k:
        raise ValueError(f"k must be an integer in [1, {max_k}], got {k!r}")
    set_exact_determinism()
    with torch.no_grad():
        work = X.detach()
        if work.device.type == "mps":
            work = work.cpu()
        _, _, vh = torch.linalg.svd(work.to(torch.float64), full_matrices=False)
        basis = vh[:k].T.contiguous()
        # Canonicalize each column sign by its largest-magnitude entry for bit-exact repeatability.
        pivot_idx = basis.abs().argmax(dim=0)
        pivot_vals = basis[pivot_idx, torch.arange(k, device=basis.device)]
        signs = torch.where(pivot_vals < 0, -1.0, 1.0)
        basis = (basis * signs.unsqueeze(0)).to(dtype=X.dtype, device=X.device)
        return basis.contiguous()


def sync_qwen_layer_idx(block: Any, new_idx: int) -> None:
    """Atomically update layer_idx on a Qwen3.5 block and its attention submodules."""
    block.layer_idx = new_idx
    if hasattr(block, "self_attn") and block.self_attn is not None:
        block.self_attn.layer_idx = new_idx
    if hasattr(block, "linear_attn") and block.linear_attn is not None:
        block.linear_attn.layer_idx = new_idx


def safe_topk_sorted_indices(ranked: Sequence[int], k: int) -> list[int]:
    """Slice top-k BEFORE sorting indices (prevents the sorted(ranked)[:k] bug)."""
    if k < 0:
        raise ValueError("k must be non-negative")
    return sorted(ranked[:k])


def assert_half_symmetry(temps_a: Sequence[float], temps_b: Sequence[float], tol: float = 1e-5) -> None:
    """Verify Half A and Half B share identical mean temperature."""
    if not temps_a or not temps_b:
        raise ValueError("Temperature sequences must be non-empty.")
    mean_a = sum(temps_a) / len(temps_a)
    mean_b = sum(temps_b) / len(temps_b)
    if abs(mean_a - mean_b) >= tol:
        raise ValueError(
            f"Half-A/Half-B temperature asymmetry detected: mean_a={mean_a:.6f} vs mean_b={mean_b:.6f}"
        )
