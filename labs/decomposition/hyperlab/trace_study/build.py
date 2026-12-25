"""Selector-only intervention. Fit every variant on the identical unaugmented A split."""

import json
import time
import hashlib
import numpy as np
from .. import CKPT_ROOT, VAULT_ROOT, D_MODEL, N_LAYERS, N_EXPERTS
from ..redistribute_6b_lab import BB_RAW_40L_B, select_per_layer_floor4_masks_np
from ..studio_cache import (
    ensure_compact_hot_vault,
    ensure_teacher_act_cache_40_mlx,
    load_or_compute_hx_40_mlx,
)
from .layer import reconstruct


def norm(x):
    x = np.asarray(x, dtype=np.float64)
    assert np.isfinite(x).all() and (x >= 0).all()
    sums = x.sum((1, 2), keepdims=True)
    assert (sums > 0).all()
    return x / sums


def build(e, parent, name, out):
    from ..hyper_builder import ensure_parent_switch_mlp, BuildSpec, save_hyper_ckpt
    from ..hardware_profile import maybe_clear_cache

    start = time.monotonic()
    ckpt = CKPT_ROOT / ("trace_v1_" + name)
    assert not ckpt.exists(), f"refusing to overwrite {ckpt}"
    vault = ensure_compact_hot_vault(VAULT_ROOT / "vault_69babafcc456")
    assert vault.meta["position_version"] == 2
    assert vault.n_A == 55038 and (vault.pos_a >= 192).sum() == 37488
    path = out / ("scores_" + name)
    base = norm(vault.score_energy_40)
    if name == "base":
        meta = dict(ids=[], counts=[], lengths=[])
        scores = base
    else:
        meta = json.loads((path / "meta.json").read_text())
        k = {"py1": 1, "py4": 4, "py8": 8}.get(name, 16)
        assert (
            meta["complete"]
            and sum(meta["counts"]) == 512 * k
            and len(set(meta["ids"])) == k
        )
        donor = np.load(path / "score_rec_energy_40.npy")
        scores = base + 0.5 * norm(donor)
    counts = np.full(N_LAYERS, 32768)

    def mask(x):
        return select_per_layer_floor4_masks_np(x.astype(np.float32), counts, floor=4)

    drop = mask(scores)
    assert np.all((~drop).sum((1, 2)) == 32768) and (~drop).sum(2).min() >= 4
    np.save(out / f"mask_{name}.npy", drop)
    swapped = int((drop & ~mask(base)).sum())
    print("SELECT", name, swapped, "changed of", counts.sum(), flush=True)
    opts = dict(
        max_vault_tokens=32768,
        hess_mode="p0",
        a_hess=0.0,
        rec_cache_dir=None,
        cache_root=out / "fit_cache",
    )
    hx = load_or_compute_hx_40_mlx(vault, damp_x=0.05, **opts)
    teacher = ensure_teacher_act_cache_40_mlx(parent, vault, **opts)
    sample = np.linspace(0, vault.n_A - 1, 32768, dtype=np.int64)
    live = np.ones(N_EXPERTS, dtype=bool)
    packed = {}
    nnz = 0
    eye = np.eye(D_MODEL, dtype=np.float32)
    for li in range(N_LAYERS):
        data = vault.layer_train(li)
        obs, sw = reconstruct(
            ensure_parent_switch_mlp(parent[li]),
            data["x_q"][sample],
            data["x_s"][sample],
            data["top8_idx"][sample],
            data["top8_w"][sample],
            data["inv_rms"][sample].astype(np.float64) ** 2,
            eye,
            drop[li],
            hx[li],
            teacher.layer(li),
            1.0,
            1.0,
            5.0,
            6,
        )
        assert np.array_equal(drop[li], obs.drop_mask)
        nnz += int(obs.nnz_gu + obs.nnz_dn)
        packed[li] = dict(sw=sw, live_r_mask=live, dW_sh=None)
        del obs
        if li % 10 == 9:
            print("FIT", li + 1, round(time.monotonic() - start, 2), flush=True)
    maybe_clear_cache(force=True)
    budget = dict(
        total_B=round(BB_RAW_40L_B + nnz / 1e9, 4),
        total_keep_ch=int(counts.sum()),
        bits_routed=6,
        donor=name,
        swapped=swapped,
        fit_tokens=32768,
        mask_sha256=hashlib.sha256(drop.tobytes()).hexdigest(),
        ch_per_layer=counts.tolist(),
        build_s=round(time.monotonic() - start, 2),
        selection=meta,
    )
    assert abs(budget["total_B"] - 9.9956) < 0.001
    spec = BuildSpec(
        tag=ckpt.name,
        schedule="flat_trace_study",
        routed_mode="nofallback",
        min_ch_per_expert=4,
        max_vault_tokens=32768,
        bits_routed=6,
        save_packed=True,
    )
    save_hyper_ckpt(ckpt, packed, spec, budget, layer_stats=[])
    budget["bytes"] = sum(p.stat().st_size for p in ckpt.iterdir() if p.is_file())
    (out / f"build_{name}.json").write_text(json.dumps(budget, indent=2))
    print("SAVED", ckpt, budget["total_B"], budget["bytes"])
