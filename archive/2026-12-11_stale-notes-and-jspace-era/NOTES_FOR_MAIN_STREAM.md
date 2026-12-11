# Verified Insights from the Zero-Text Stream (`ZT-Iter 1–19A`)

> **Isolation note:** Written strictly inside `research/qwen4_35b_lab/zero_text_stream/`. Zero sibling files or `qwen4_lab` resources touched. All numbers below are verified from downloaded JSONs in `research/qwen4_35b_lab/zero_text_stream/out/`.

## 1. The Autoregressive Repetition-Loop Cure (`rep4: 0.544 -> 0.012`)
- **Finding (`zt_iter16_autopsy_iter15b_oproj_and_bands.json`):** Turning **OFF** prefill-fitted `o_proj / out_proj` co-adaptation (and leaving `shared_expert.down_proj` pristine!) immediately eliminated our repetition loops:
  - `C0_Full_AsIs` (`o_proj=ON, sh_down=ON`): `rep4 = 0.544` (severe loops across Seating, Nerva, Python, Trivia), `33.3% choice/top1`, `CF = 50% (+0.26)`.
  - `C2_Pure_EP` (`o_proj=OFF, sh_down=OFF`): **`rep4 = 0.012`** (`0.00 / 0.00 / 0.00 / 0.06 / 0.00` across 5 live Socratic prompts!), AND accuracy **improved** to **`38.9% choice/top1`, `CF = 67% (+0.75)`, `CS = 50% (+0.54)`, `TRIV = 0.0% (p = 0.0030)`**.
- **Why:** DeltaNet `out_proj` sits inside a recurrent state update. A prefill-fitted `dW_o_proj` improves prefill `in_cos`, but creates a sticky autoregressive feedback attractor during `T = 1` greedy decode. Keeping `out_proj / o_proj` (and `shared_expert`) untouched fixes looping immediately.
- **Second loop guard:** On `out_scale`, keeping `max_out_scale <= 1.12` (`rms_power = 0.35`, `out_scale ~ 1.02–1.08`) kept `C2_Pure_EP` loop-free (`rep4 = 0.012`), whereas uncalibrated `out_scale = 1.0` (`C3`) brought back a Python loop (`rep4 = 0.43`).

## 2. Smooth Super-Teacher Curve (`130%–150%` of 35B Teacher + Built-In Trivia Suppression)
- Verified on the 26-probe microscope (`zt_iter14`, `zt_iter15a`) vs unpruned 35B `Top-8` Teacher (`55.6% ch / 55.6% t1 / 0.518 p / +2.12 m`):
  - `Ora_T050_Full40`: **`72.2% ch / 72.2% t1 / 0.648 p / +4.06 m`** (`130%` of teacher)
  - `Ora_T075_Full40`: **`77.8% ch / 83.3% t1 / 0.806 p / +4.68 m`** (`150%` of teacher)
  - `Ora_T085_Full40`: **`77.8% ch / 83.3% t1 / 0.805 p / +5.63 m`** (`2.66×` teacher margin)
  - `Ora_T075_F20_T125Mir_B20` (`T=0.75` on `L00–19`, `T=1.25 + Mir=1.28` on `L20–39`): **`77.8% ch / 77.8% t1 / 0.789 p / +5.27 m`**, cutting even **unpruned** trivia from `100% -> 12.5%`!
- **Layer-Band Asymmetry (`zt_iter16`, `zt_iter17a`):**
  - Our `< 2.94B` ExactPrune **`L10–39` (`30/40` layers!) ALONE** already scores **`61.1% ch / 61.1% t1 / 0.587 p` (`110%` of 35B teacher) + `0.0%` trivia (`p = 0.0252`)** (`CF = 67% (+2.70), CS = 67% (+2.45), DED = 50%`)!
  - **`L00–09` is the sole capacity bottleneck:** `T = 0.75` blurs `L00–09` (`22% top1`), whereas **`T = 0.50` (`M = 4,608`)** jumped isolated `L00–09` to **`66.7% ch / 44.4% t1 / 0.505 p / +2.12 m`**, and exact `Top-8 + min_per_expert=8` pushed full-40L splice to **`44.4% ch/t1, CS = 67%, CF = 50%, TRIV = 0.0%`**.

## 3. Full-Rank `ExactPrune` Inside Native `UniSwiGLUCoreOp`
- Keeping exact pretrained `(G_m, U_m)` + exact 1-hot parent router `r_mat` (`full_router_probs=True`, `c_route=empty`) + scale-invariant (`p = 0.75`) ridge `W_0` + tightly anchored `D_init + Delta_D` packs 100% identically (`< 1e-5`, `det = 0.0`, `no_dc = 0.0`) into `UniSwiGLUCoreOp`, solves in `~6s/layer`, and eliminates `(G, U, R)` regression overfitting.
- **Note on `h_ora` re-anchoring:** Always re-anchor `h_ora := h_rcm` (never `h_rcm := h_ora`, which teleports the RCM back to teacher and masks front-layer drift).

## 4. Backbone Low-Rank SVD (`QKVZ` Only — `+0.407B` Honest Params Freed!) + Coverage Warning
- **Discovery (`zt_iter18a_backbone_svd_xray.json`):** Activation-weighted SVD at `99.0%` energy on **ONLY `in_proj_qkv` (`-146M`), `in_proj_z` (`-150M`, mean rank `552`), and `q_proj` (`-111M`, mean rank `550`)** — leaving `out_proj / o_proj` completely untouched — frees **`0.407B` honest parameters** via native `LowRankLinear` (`bb_{nm}_B / A`) AND jumped the 35B teacher from `55.6% (+2.12)` to **`66.7% ch / 66.7% t1 / 0.621 p / +3.36 m` (`100%` counterfactual!)**.
- **CRITICAL WARNING (`ZT-Iter 18B`):** Calibrating causal Backbone SVD on a narrow/stylized corpus (`192` dreams) shifted formatting tokens (`top1: 66.7% -> 27.8%` even while `choice_acc` stayed `61.1%`!). Always calibrate `bb_lowrank` on a **broad, unstyled / full-vocabulary** covariance (not narrow stylized chat) — we are testing pure zero-dreaming full-vocab geometry right now in `ZT-Iter 19A`.
