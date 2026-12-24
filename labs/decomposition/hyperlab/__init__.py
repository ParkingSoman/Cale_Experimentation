"""HyperLab: 5-Second End-to-End <3B Reasoning Core Iteration Engine for Apple M5.

100% isolated from the live `decomposition/` pipeline (zero modifications to existing
scripts, zero touches to `native.lock`). Combines 7 mathematically exact speed multipliers:
  1. PackedBucketed1Shot MoE (3 width buckets -> eliminates 16-tile decode fallback)
  2. Immutable Teacher Oracle Vault (0.0s teacher forward on cached corpora)
  3. Zero-Sync Fused `gather_qmm` Channel Selector (eliminates 235k mx.eval stalls)
  4. Matrix-Free Sparse-MoE Metal Block-Jacobi PCG Solver (<1e-4 vs FP64 Cholesky, 0 P x P matrix)
  5. Hierarchical KV + DeltaNet + PLE Prefix Tree (0 cross-turn re-prefill, shared tool prefix)
  6. Continuous Multi-Turn Batched Arena (B=12 Caveman v2, B=18 Tier-1, B=6 Topia G1-G6)
  7. Embedded oQ3e-mtp Lightning MTP Speculative Tail Accelerator (lossless T=0.0 greedy)
"""

from pathlib import Path

HYPERLAB_DIR = Path(__file__).resolve().parent
DECOMP_DIR = HYPERLAB_DIR.parent
HYPERLAB_OUT = DECOMP_DIR / "out/neuron_tree/nt_fast/hyperlab"
VAULT_ROOT = HYPERLAB_OUT / "vaults"
CKPT_ROOT = HYPERLAB_OUT / "ckpts"
RUN_ROOT = HYPERLAB_OUT / "runs"

D_MODEL = 2048
N_LAYERS = 40
N_EXPERTS = 256
N_CHANNELS = 512

__all__ = [
    "HYPERLAB_DIR",
    "DECOMP_DIR",
    "HYPERLAB_OUT",
    "VAULT_ROOT",
    "CKPT_ROOT",
    "RUN_ROOT",
    "D_MODEL",
    "N_LAYERS",
    "N_EXPERTS",
    "N_CHANNELS",
]
