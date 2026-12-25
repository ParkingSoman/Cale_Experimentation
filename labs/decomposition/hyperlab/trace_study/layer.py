"""Common coupled OBS reconstruction used by redistribution and the trace study."""


def reconstruct(
    sw_orig,
    x_q,
    x_s,
    top8_idx,
    top8_w,
    tok_w,
    G_eye,
    mask,
    hx,
    teacher_acts,
    dgu_l,
    ddn_l,
    down_refit_alpha,
    pack_bits,
):
    from ..fast_obs import coupled_moe_obs_layer_fast
    from ..hyper_moe import pack_bucketed_1shot
    from ..redistribute_6b_lab import TIGHT_BUCKETS

    obs_res = coupled_moe_obs_layer_fast(
        (x_q, x_s),
        top8_idx,
        top8_w,
        sw_orig=sw_orig,
        tok_weights=tok_w,
        G_pull=G_eye,
        drop_mask=mask,
        keep_channels_total=None,
        min_ch_per_expert=4,
        channel_selector="obs",
        precomputed_channel_scores=None,
        precomputed_hx=hx,
        precomputed_a_orig_sorted=teacher_acts,
        return_gpu_weights=True,
        density_gu=dgu_l,
        density_dn=ddn_l,
        damp_x=0.05,
        damp_act=0.25,
        coupled_down_refit=True,
        down_refit_alpha=float(down_refit_alpha),
        scale_comp=True,
        scale_mode="global_norm",
        compute_weight_spectra=False,
        use_gpu=True,
    )
    sw_new = pack_bucketed_1shot(
        sw_orig,
        obs_res.drop_mask,
        obs_res.W_down,
        gate_override=obs_res.W_gate,
        up_override=obs_res.W_up,
        bits=pack_bits,
        gu_bits=pack_bits,
        group_size=64,
        boundaries=TIGHT_BUCKETS,
    )

    return obs_res, sw_new
