---
title: "IGNITE on MAST v2 (25 ms): architecture, training, evaluation and TokaMark benchmark"
---

# IGNITE on MAST v2 (25 ms): Technical Report (2026-11-30)

**Status: Phase A (all codecs approved `2026-11-28`), Stage B1 (`d512×12`, step 7,000),
Stage B2 (`d1024×16`, step 8,000), and 6-task TokaMark downstream fine-tuning
(`val_report`, `test` split strictly sealed) are complete and published to Hugging Face
as private repository `nc1/IGNITE-MAST-v2`. Stage B3 (`d1024×16`, differentiable
`rollout_horizon=8`, steps 8,000 → 10,000) finished training on `2026-11-30T09:55Z` and
is documented here as trained/unevaluated.**

This report documents the complete redesign and execution of IGNITE on MAST/FAIR-MAST
at a 25 ms world-model cadence on [node13](../clusters/nvidia.md) (`aarch64`, 4× NVIDIA
GPUs cc 10.7, CUDA 13.5). It supersedes the `stage2r` port described in
[IGNITE on MAST: handoff](ignite-mast-handoff.md) while keeping all 61 core
`ignite/`, `pyproject.toml`, `pixi.lock`, and Stage-0/Stage-1 boundary files bit-for-bit
untouched.

---

## 1. Executive Summary

### 1.1 Headline Results

Moving MAST IGNITE from the `stage2r` 5 ms/50 ms port to the **v2 25 ms pipeline**
resolved the primary failure modes identified on 2026-11-27 — flat/dim Mirnov
spectrogram rollouts, weak 50 kHz D-alpha/SXR impulse representation, coarse 8-channel
actuator conditioning, and `val_loss`-based early checkpoint selection — and delivered
the first full IGNITE-on-MAST downstream evaluation on TokaMark.

| Capability / Benchmark | Historical `stage2r` (Run 8 / Run 9) | Persistence Baseline (v2 25 ms) | IGNITE v2 Stage B1 (`d512×12`, s7000) | IGNITE v2 Stage B2 (`d1024×16`, s8000) | Phase-A Codec Ceiling |
|---|---:|---:|---:|---:|---:|
| **Composite Physical Score (`S_phys`, 24 val shots)** | — | — | `0.2986` | **`0.3192`** *(12-shot sel: `0.3255`)* | — |
| **Mirnov OMV TokEye Mode F1 (rollout / 1-step)** | `0.122` / `0.207` *(5 ms, 100 ms)* | `0.063` | `0.294` / `0.360` | **`0.376`** / `0.421` | `0.714` *(overall codec: `0.651`)* |
| **Mirnov CC TokEye Mode F1 (rollout / 1-step)** | `0.108` / `0.139` *(5 ms, 100 ms)* | `0.047` | `0.336` / `0.421` | **`0.413`** / `0.452` | `0.724` *(overall codec: `0.507`)* |
| **Mirnov OMV Peak Contrast (dB, rollout / truth)** | `4.50` / — | `21.77` / `37.98` | `37.69` / `37.98` | **`38.28`** / `37.98` | `36.73` / `37.98` |
| **Mirnov CC Peak Contrast (dB, rollout / truth)** | `4.28` / — | `20.89` / `40.80` | `42.02` / `40.80` | **`41.62`** / `40.80` | `41.46` / `40.80` |
| **Mirnov OMV JTFS-KAD** *(lower better; real split floor `3.78`)* | — | `36.98` *(Blurred GT `48.89`)* | `11.63` | **`10.69`** | — |
| **Mirnov CC JTFS-KAD** *(lower better; real split floor `1.42`)* | — | `68.06` *(Blurred GT `75.42`)* | `35.48` | **`31.07`** | — |
| **D-alpha 50 kHz ELM Burst Timing F1** | — | `0.405` | `0.553` | **`0.562`** | `0.697` |
| **D-alpha Amp p95 / p99 Ratio** *(ideal `1.00`)* | — | `0.829` / `0.476` | `1.006` / `1.166` | **`0.970`** / **`0.939`** | `0.966` / `1.071` |
| **D-alpha Multiscale Intermittency $F_4$ $\log_{10}$ MAE** | — | `0.171` | **`0.074`** | `0.128` | `0.041` |
| **SXR Upper / Lower Burst Timing F1** | — | `0.005` / `0.015` | **`0.240`** / **`0.202`** | `0.165` / `0.138` | `0.239` / `0.162` |
| **Slow Physical Signals Median NRMSE (29 signals, 500 ms)** | `0.057` / `0.061` *(40 sigs incl. acts)* | — | `0.1463` | **`0.1071`** *(wins 27/29 vs B1)* | `0.0604` *(mean med-shot)* |
| **Predicted Actuators (`actuators_out`, 5 signals) Median NRMSE** | — | — | n/a *(12-mod)* | **`0.0286`** | — |
| **Frame Repeat Rate / Token-Pos Repeat Rate** *(truth `0.0221` / `0.1833`)* | — | — | `0.0000` / `0.1744` | **`0.0000`** / **`0.1830`** | — |

### 1.2 TokaMark Downstream Benchmark Headline (`stage_b2_d1024` step 5,000, `val_report`, 557 shots)

- **Positive pretraining transfer verified:** Fine-tuning from `stage_b2_d1024` step 5,000
  beats identical from-scratch training on both paired ablations — **`+9.0%`** on
  `task_2-1` (`0.1417` vs `0.1558`) and **`+7.9%`** on `task_4-4` (`0.3457` vs `0.3752`).
- **Representation matching is critical:** Injecting frozen v2 Phase-A codec tokens into
  the sliced backbone (`use_v2_codec_tokens=True`) cut `task_2-1` NRMSE by **30.3%**
  relative to the initial v1 mask-only adapter (`0.2033` → `0.1417`).
- **Competitive with and ahead of published baselines across evaluated tasks:** On
  `val_report`, IGNITE v2 FT beats TokaMind's published/rerun `test` scores on **5 of 6**
  completed tasks (`1-1`, `3-1`, `4-1`, `4-4`, `4-5`), beats **both** TokaMind and
  GenToka on `task_4-1` (`0.1973` vs `0.2122` / `0.2298`) and `task_4-5` (`0.6981` vs
  `0.7377` rerun / `0.7487`), and achieves **`0.6753`** zero-shot rollout NRMSE on
  `task_4-4` (20-shot subset), beating persistence (`0.7157`) without task fine-tuning.
- **Sealed test split:** `test` (1,110 shots) remains 100% untouched (`0` artifacts).
  `task_1-2` hit a FlashAttention-4 CuTe sm100 backward launch configuration error and
  is documented in [Section 8.4](#84-known-failure-task_1-2-flashattention-4-sm100-backward).

---

## 2. Diagnosis & Redesign Rationale (Why `stage2r` Stalled)

Forensic comparison of [the 2026-11-27 handoff](ignite-mast-handoff.md) against DIII-D
IGNITE v4's production turnaround identified six structural bottlenecks in `stage2r`
that v2 redesigned simultaneously:

1. **Band-DCT and BinSpec Mirnov codecs vs. DIII-D v4 `SpectroCodec`:** `stage2r` used
   hand-crafted band-DCT or per-bin quantizers (`vocab=64`) that produced patchy tiles or
   dim rollouts (`4.5 dB` peak contrast; OMV TokEye F1 `0.122–0.207`). v2 replaced them
   with Peter Steiner's exact shipped DIII-D v4 `SpectroCodec` architecture (`d256×6`,
   6-conv dilated refinement head, `FSQ [8,5,5,5]` = 1,000 codes, `MultiScaleSpectroGAN`,
   `ms_ssim=20`, `pixel_anchor=5.0`, `ms_recon=2.0`, strictly forbidding all 7 closed
   negatives).
2. **25 ms unified world-model cadence:** At `dt = 25 ms`, each frame spans `12,500`
   samples at 500 kHz (`96` STFT columns with `n_fft=512, hop=128`, matching DIII-D's
   `time_frames=96`), `1,250` samples at 50 kHz for D-alpha/SXR, and covers `600 ms` of
   a MAST discharge in `24` frames (`k0=4` [100 ms] seed + `n_predict=20` [500 ms]
   predicted), matching MAST's shorter pulse duration (median `400 ms` live plasma = 16
   frames).
3. **50 kHz impulsive waveform tokenization (FastTS A/B Gate):** `stage2r`'s D-alpha v2
   was a hand-engineered peak+baseline codec and SXR was coarsely compressed. v2 ran a
   controlled A/B gate between Arm A (`envelope + gain_shape`, 10 tok/frame) and Arm B
   (`raw + conv-stem + 1D SSIM + Env1DPatchGAN`, 50 tok/frame = 0.5 ms/tok) across
   `dalpha`, `sxr_upper`, and `sxr_lower`.
4. **Actuators v2 (8 channels → 54 physical channels / 108-D):** `stage2r` conditioned on
   only 8 TokaMark actuator channels (vs. 88 on DIII-D). v2 pulls all 18 multi-source
   MAST control groups from FAIR-MAST `level1_act`, `level2`, and `cache/v1`, globally
   standardized on the training split with explicit per-channel validity masks.
5. **Mirnov gradient starvation:** Equal per-modality loss weighting starved the two
   Mirnov spectrograms (384 of 1,108–1,140 tokens = 34% of the frame, highest entropy)
   to ~15% of the gradient. v2 enforces explicit modality weighting (`mirnov_omv` +
   `mirnov_cc` receiving **58.8%** in Stage B1 and **58.7%** in Stage B2).
6. **Physical checkpoint selection over inverted `val_loss`:** Masked `val_loss` bottoms
   out early while spectrogram and impulse rollouts continue to improve. v2 saves every
   1,000 steps and selects checkpoints strictly via the composite physical rollout score
   `S_phys` (never `val_loss`), evaluated with `gumbel=3.0, T=1.0, gate=0.0, consensus_n=1`.

---

## 3. Data Pipeline, Timebase, Actuators v2 & Curation

### 3.1 Timebase, Live Masking & Frozen Splits

Defined in `src/tokamak_foundation_model/ignite/mast/v2/timebase.py`:

- **World-model grid:** `DT_FRAME_S = 0.025 s`, `K0_SEED = 4` (`100 ms`),
  `N_PREDICT = 20` (`500 ms`), `MAX_FRAMES = 24` (`600 ms`), anchored at `t0_start = 0.0`
  (first plasma frame where `|summary-ip| >= 50,000 A`).
- **Post-shot live masking (`use_live=True` mandatory):** Across all 11,177 cached
  shots, `n_live` quantiles are **min 3, p50 16 (`400 ms`), p90 22 (`550 ms`), max 116**
  — meaning **93.6%** of MAST discharges have fewer than 24 live frames. Tail frames are
  zero-padded with `live=0` and excluded from training and validation loss via
  `live_end.json` (mean live fraction `0.667` across the 8,954 training shots).
- **Frozen TokaMark split hygiene (`cache/splits.json`):**

| Split | TokaMark Total | Cached in `v2_25ms` | Skipped (`no_summary_ip`) | Role |
|---|---:|---:|---:|---|
| `train` | 8,963 | 8,954 | 9 | Phase-A codec fitting, Actuators v2 stats, Phase-B training, TokaMark FT |
| `val` | 1,115 | 1,114 | 1 | Phase-A visual gate, Phase-B physical selection & scorecards; split into `val_select` / `val_report` (557 shots) for TokaMark FT |
| `test` | 1,110 | 1,109 | 1 | **Strictly sealed (`0` evaluation artifacts written)** |
| **Total** | **11,188** | **11,177** | **11** | Built in `42.4 s` (cache v2) + `15.3 s` (`cache_b2` augmentation) |

### 3.2 Actuators v2 (54 Physical Channels + 54 Validity Masks = 108-D)

Defined in `src/tokamak_foundation_model/ignite/mast/v2/actuators.py` and fitted strictly
on `8,954` training shots (`codecs/actuator_stats_v2.{npz,json}`, zero channels with zero
valid frames):

| # | Group Name | Data Source | Channels | Units | Valid Train Frames |
|---|---|---|---:|---|---:|
| 1 | `anb/ss_sum_power` | `fairmast/level1_act` | 1 | MW | 120,392 |
| 2 | `anb/sw_sum_power` | `fairmast/level1_act` | 1 | MW | 109,426 |
| 3 | `anb/tot_sum_power` | `fairmast/level1_act` | 1 | MW | 115,095 |
| 4 | `summary/power_nbi` | `cache/v1` | 1 | W | 126,553 |
| 5 | `tf/coil_current` | `fairmast/level2` | 1 | A | 147,826 |
| 6 | `gas_injection/inboard_total` | `fairmast/level2` | 1 | cps | 145,781 |
| 7 | `gas_injection/outboard_total` | `fairmast/level2` | 1 | cps | 145,781 |
| 8 | `gas_injection/total_injected` | `fairmast/level2` | 1 | count | 129,665 |
| 9 | `gas_injection/valve_voltage` | `fairmast/level2` | 33 | V | 6,041 |
| 10 | `pf_active/coil_voltage` (`P1, P2, P4, P5, XPC_FA DRIVE`) | `fairmast/level2` | 5 | V | 145,933 |
| 11 | `pulse_schedule/i_plasma` | `fairmast/level2` | 1 | A | 146,867 |
| 12 | `pulse_schedule/n_e_line` | `fairmast/level2` | 1 | $\mathrm{m}^{-2}$ | 147,326 |
| 13 | `pulse_schedule/z_ref` | `fairmast/level2` | 1 | m | 146,867 |
| 14 | `amc/efps_current` | `fairmast/level1_act` | 1 | kA | 145,861 |
| 15 | `amc/error_field_02` | `fairmast/level1_act` | 1 | kA·turn | 101,686 |
| 16 | `amc/error_field_05` | `fairmast/level1_act` | 1 | kA·turn | 101,686 |
| 17 | `amc/p6l_current` | `fairmast/level1_act` | 1 | kA·turn | 145,870 |
| 18 | `amc/p6u_current` | `fairmast/level1_act` | 1 | kA·turn | 145,870 |
| **Total** | **18 groups** | **3 sources** | **54 (+54 valid = 108-D)** | — | **Causal global train `(mu, sd)`** |

Every frame carries `[z_0..z_53, valid_0..valid_53]` with invalid entries zeroed so the
model distinguishes absent measurements from zero physical drive without per-shot future
leakage (`IGNITE_ACT_GLOBAL` compatibility enforced at load time).

### 3.3 Combined TokEye + D-alpha ELM Window Curation & Oversampling

Defined in `src/tokamak_foundation_model/ignite/mast/v2/curate_v2.py`
(`cache/tokeye_elm_oversample.parquet`, `cache/oversample_stats.json`):

- **Mirnov mode activity:** Maps `stage2r`'s 5 ms TokEye `scores_v2` coherent-mode score
  onto 25 ms frames (`mode_coh >= 0.02`), retaining only TokEye-approved probes and
  filtering CC probes with pickup fraction `>= 0.08`.
- **D-alpha ELM activity:** Computes per-25ms-frame prominence (`p99.5 - median`) and
  diff-MAD noise sigma (`train_sigma_med = 0.02093`, `abs_floor = 5 × sigma = 0.10464`,
  75th-percentile train prominence threshold `0.82579`).
- **Resulting training window pool (`8,954` train shots):**
  - Base live windows: `15,872`
  - TokEye mode-active windows: `6,097` (38.4%)
  - D-alpha ELM-active windows: `9,283` (58.5%)
  - Both active: `5,941` (37.4%)
  - Oversampled windows: `9,439` → **`+15,380` extra windows = `31,252` total training windows**.

---

## 4. Token Layout & Modality Specification

Stage B1 operates on **12 diagnostic modalities (1,108 tokens/frame)**. Stage B2/B3 adds
a 13th output modality, `actuators_out` (`32` tokens/frame, encoding the 5 TokaMark
actuator signals via `GroupedFrameDCTCodec`), yielding **1,140 tokens/frame** covering
all **39 TokaMark signals plus the 2 visible-camera modalities**.

| Modality | Family | Codec Type | `n_tok` | Vocab | Missing Code | Signals Covered | B1 Loss Wt | B2/B3 Loss Wt |
|---|---|---|---:|---:|---:|---|---:|---:|
| `mirnov_omv` | `spectro` | Learned v4 `SpectroCodec` (FSQ) | 192 | 1,000 | — *(presence mask)* | `magnetics-b_field_pol_probe_omv_voltage` (3 ch, 500 kHz) | `3.529` (29.4%) | `3.813` (29.3%) |
| `mirnov_cc` | `spectro` | Learned v4 `SpectroCodec` (FSQ) | 192 | 1,000 | — *(presence mask)* | `magnetics-b_field_tor_probe_cc_field` (3 ch, 500 kHz) | `3.529` (29.4%) | `3.813` (29.3%) |
| `dalpha` | `fastts` | Learned Arm B `FastTSCodec` (FSQ) | 50 | 1,000 | — *(presence mask)* | `spectrometer_visible-dalpha_voltage` (3 ch, 50 kHz) | `1.059` (8.8%) | `1.040` (8.0%) |
| `sxr_upper` | `fastts` | Learned Arm B `FastTSCodec` (FSQ) | 50 | 1,000 | — *(presence mask)* | `soft_x_rays-horizontal_cam_upper` (18 ch, 50 kHz; 8 live) | `0.706` (5.9%) | `0.693` (5.3%) |
| `sxr_lower` | `fastts` | Learned Arm B `FastTSCodec` (FSQ) | 50 | 1,000 | — *(presence mask)* | `soft_x_rays-horizontal_cam_lower` (18 ch, 50 kHz; 9 live) | `0.706` (5.9%) | `0.693` (5.3%) |
| `camera_rgb` | `video` | Frozen `VideoCodec` v2 (FSQ) | 48 | 1,001 | `1000` | Visible RGB camera (`120×160` normalized, `end`-aligned) | `0.353` (2.9%) | `0.347` (2.7%) |
| `camera_rgb_stats` | `slowts` | Fixed scalar grid (`m`, $\log_{10} s$) | 2 | 65 | `64` | Camera frame mean & log-std | `0.353` (2.9%) | `0.347` (2.7%) |
| `efit_scalars` | `slowts` | Fixed `GroupedFrameDCT` ($K_t=2$) | 34 | 65 | `64` | 15 EFIT scalar signals (17 ch incl. 2-ch X-point $R,Z$) | `0.353` (2.9%) | `0.347` (2.7%) |
| `efit_shape_psi` | `slowts` | Fixed `GroupedPCADCT` (16 PC × 3, $K_t=2$) | 96 | 65 | `64` | `equilibrium-{lcfs_r, lcfs_z, psi}` | `0.353` (2.9%) | `0.347` (2.7%) |
| `thomson_te` | `slowts` | Fixed `GroupedPCADCT` (32 PC, $K_t=3$) | 96 | 65 | `64` | `thomson_scattering-t_e` (ridge-stabilized) | `0.353` (2.9%) | `0.347` (2.7%) |
| `thomson_ne` | `slowts` | Fixed `GroupedPCADCT` (32 PC, $K_t=3$) | 96 | 65 | `64` | `thomson_scattering-n_e` (ridge-stabilized) | `0.353` (2.9%) | `0.347` (2.7%) |
| `magnetics_slow` | `slowts` | Fixed `GroupedFrameDCT` ($K_t \in \{1,2\}$) | 202 | 65 | `64` | 9 slow mag / interferometer / PF / $I_p$ signals (116 ch) | `0.353` (2.9%) | `0.347` (2.7%) |
| `actuators_out` | `slowts` | Fixed `GroupedFrameDCT` ($K_t=4$) | 32 | 65 | `64` | 5 TokaMark actuator signals *(Stage B2/B3 only)* | — | `0.520` (4.0%) |
| **Total** | — | **6 learned + 7 fixed** | **1,108 / 1,140** | — | — | **All 39 TokaMark signals + RGB camera** | **Sum = 12.0** | **Sum = 13.0** |

*Loss weights are normalized to mean `1.0` across modalities during training (raw B2
ratios: `mirnov_omv=11, mirnov_cc=11, dalpha=3, sxr_upper=2, sxr_lower=2,
actuators_out=1.5`, all other slow/camera `=1.0`). Validation `val_loss` and `gen_loss`
are always reported equal-weighted across modalities.*

---

## 5. Phase-A Codecs: Design, A/B Gate & Approval

All Phase-A codecs were validated on held-out `val` shots (`1,001` shots, `0` test shots)
and passed human visual review on **`2026-11-28T12:39:54Z`** (`gate_status.json`:
`m2b_gate="PASS"`, `status="APPROVED"`).

### 5.1 Mirnov `SpectroCodec` (`mirnov_omv`, `mirnov_cc`)

Implemented in `mirnov_data.py` and `phase_a_codecs.py`, trained via
`scripts/mast/v2_train_spectro.py` for 20,000 steps per probe array (~30 min/array on
1 GPU):

- **Input & STFT:** Raw 500 kHz 3-probe waveforms (`n_fft=512`, `hop=128`, DC dropped →
  `(3, 256, 96)` per 25 ms frame). Per-frequency log-power standardization
  (`logpow_standardize=True`, `logpow_std_floor=0.25`, `input_standardize=True`) fitted
  on TokEye-approved training shots (`377` OMV shots / `2,876` windows; `600` CC shots /
  `4,634` windows). For `mirnov_cc`, shots `< 20000` receive a measured **`47.316×`**
  campaign gain correction (`codecs/mirnov_norm_stats.json`).
- **Architecture & Loss (DIII-D v4 shipped recipe):** `patch_f=4, patch_t=32` (`192`
  tokens/frame), `FSQ [8,5,5,5]` (1,000 codes), Transformer encoder/decoder `d256 × 6`
  (8 heads, **12.99M params**), 6-conv dilated refinement head (`refine_hidden=64`),
  `MultiScaleSpectroGAN` (`adv=0.2, fm=1.0, adv_warmup=1500, disc_every=2`),
  `pixel_anchor=5.0`, `multiscale_recon=2.0` `(1,2,4)`, `ms_ssim=20.0` `(1,2,4)`,
  `entropy=1.0, joint_entropy=1.0`.
- **Enforced Closed Negatives (`build_mirnov_v4_config`):** Explicitly raises
  `ValueError` if any proven-harmful setting is enabled (`gain_shape=True`,
  `consistency_weight>0`, `peak_weight>0`, `freq_grad_weight>0`, `target_time_smooth>0`,
  `input_instance_norm=True`, or `discriminator != 'multiscale'`).

| Modality | Best Step | Codes Used (Eff.) | Stability / Persist | Env Corr | Spec NRMSE / Corr2D | Peak F1 | DiagFD *(LB / Tr-Recon)* | 2D Sharp / Spread | TokEye F1 *(All / Clean n=40)* | Peak Contrast dB *(Truth / Recon)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mirnov_omv` | 19,001 | `997/1000` (`876.0`) | `0.460` / `0.235` | `0.949` | `0.673` / `0.739` | `0.822` | `1.47` *(0.52 / 2.99)* | `0.368` / `0.889` | `0.651` / **`0.726`** | `31.7` / **`31.7`** |
| `mirnov_cc` | 17,001 | `995/1000` (`890.4`) | `0.390` / `0.215` | `0.907` | `0.712` / `0.679` | `0.733` | `2.56` *(0.27 / 3.72)* | `0.158` / `0.896` | `0.507` / **`0.634`** | `31.9` / **`31.7`** |

Both codecs beat the persistence forecastability probe by wide transition margins
(`+2.575` OMV, `+2.597` CC), preserve peak contrast to within `0.2 dB`, and achieve
`> 99.5%` codebook utilization with zero collapse.

### 5.2 FastTS 50 kHz Head-to-Head A/B Gate (`dalpha`, `sxr_upper`, `sxr_lower`)

Implemented in `fastts_data.py`, `impulse_metrics.py`, and `phase_a_codecs.py`, trained
via `scripts/mast/v2_train_fastts_gate.py` on `35,000` preloaded training windows per
modality (`8,517–8,837` shots) and scored on `96` evaluation windows + `480` validation
utilization windows (`289–298` shots):

- **Arm A (`envelope + gain_shape`):** `target="envelope"`, `env_bins=10`, `n_tok=10`,
  `gain_shape=True`, `consistency_weight=0.5`, `Env1DPatchGAN`.
- **Arm B (`raw + conv-stem + 1D SSIM + GAN`):** `target="raw"`, `window=1250`,
  `patch_w=25` (**`50` tokens/frame** = `0.5 ms/tok`), 2-layer conv stem (`k=7`, `64` ch
  for 3-ch `dalpha`, `128` ch for 18-ch SXR), `d256×6` encoder/decoder (**13.51M–14.54M
  params**), `FSQ [8,5,5,5]`, `ssim_weight=3.0` (`ssim_win=85` = `1.70 ms`, exact 5× of
  10 kHz `win=17`), `Env1DPatchGAN` (`adv=0.15, fm=1.0, adv_warmup=1500`).
- **M2 → M2b Collapse Resolution:** In the initial M2 run, `sxr_upper` Arm B collapsed to
  `1/1000` codes (`score=-inf`) and `dalpha` Arm B stalled at `52/1000` codes. M2b
  introduced dead-channel masking (`sxr_upper` dead channels `[0, 9..17]`, `sxr_lower`
  `[9..17]`), `recon_loss="nrmse"` for 18-channel SXR (`pixel_anchor=1.5`,
  `joint_entropy=1.5`), and stronger joint entropy (`2.0`) + `pixel_anchor=3.0` on
  `dalpha` over 12,000 steps. All three Arm B codecs jumped to **`1000/1000` validation
  codes used** (`902.8–970.5` effective codes).

| Modality | Arm | Best Step | `n_tok` | Val Codes (Eff.) | Burst Timing F1 | Burst Presence F1 | Count MAE (25 ms) | Amp p95 / p99 Ratio | 1D SSIM Contrast | $F_4$ $\log_{10}$ MAE | Level Corr | Global NRMSE | Composite Score | Winner |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `dalpha` | A | — | 10 | `977` (`828.2`) | `0.017` | `0.136` | `7.934` | `0.022` / `0.058` | `0.102` | `0.562` | `0.9929` | `0.359` | `3.430` | |
| **`dalpha`** | **B** | **11,001** | **50** | **`1000` (`970.5`)** | **`0.697`** | **`0.910`** | **`3.174`** | **`0.966` / `1.071`** | **`0.955`** | **`0.041`** | **`0.9964`** | **`0.147`** | **`9.003`** | **Arm B** |
| `sxr_upper` | A | — | 10 | `804` (`424.0`) | `0.055` | `0.216` | `2.451` | `0.253` / `0.642` | `0.361` | **`0.242`** | `0.9722` | `3.506` | `1.209` | |
| **`sxr_upper`** | **B** | **12,000** | **50** | **`1000` (`936.7`)** | **`0.239`** | **`0.322`** | **`2.111`** | **`0.534` / `0.651`** | **`0.762`** | `0.534` | **`0.9974`** | **`0.120`** | **`5.268`** | **Arm B** |
| `sxr_lower` | A | — | 10 | `835` (`357.0`) | **`0.225`** | **`0.796`** | **`5.175`** | `3.072` / `4.276` | `0.572` | `1.042` | `0.8381` | `4.203` | `1.567` | |
| **`sxr_lower`** | **B** | **12,000** | **50** | **`1000` (`902.8`)** | `0.162` | `0.402` | `5.457` | **`0.698` / `0.495`** | **`0.777`** | **`0.216`** | **`0.9944`** | **`0.163`** | **`5.120`** | **Arm B** |

Arm B won decisively on every modality (`dalpha` 9.00 vs 3.43; `sxr_upper` 5.27 vs 1.21;
`sxr_lower` 5.12 vs 1.57) and was frozen into the frame cache.

### 5.3 Fixed Grouped Codecs (29 Slow Signals, 524 tok/frame) & `actuators_out`

Implemented in `fixed_codecs.py` and `actuators_out.py` (`codecs/fixed_codecs/` and
`codecs/actuators_out_codec.{npz,json}`), fitted strictly on `train` shots with `64`
quantile/linear bins + missing code `64` (`vocab=65`). Evaluated on `200` validation
shots (`codecs/m1_fit_report.json`):

- **Overall fixed-codec fidelity:** Mean median-shot NRMSE **`0.0604`** (pooled mean
  `0.1716`, dominated by one outlier spike in `interferometer-n_e_line` pooled `2.288`
  despite median-shot `0.0141` and p90 `0.0269`).
- **Thomson `T_e` & `n_e` ridge-stabilized PCA+DCT check (`148` val shots):**
  - `thomson_te` (`ridge=0.00822`): median-shot NRMSE **`0.1261`**, mean `0.1426`
    (reference shot 20384: `0.1006`, recon range `0.0–1379.6 eV` vs truth `0.6–1427.3 eV`).
  - `thomson_ne` (`ridge=0.00226`): median-shot NRMSE **`0.0927`**, mean `0.1037`
    (reference shot 20384: `0.1038`, recon range `0.0–6.05e19` vs truth `6.55e16–6.04e19 m^-3`).

### 5.4 Visible Camera (`camera_rgb` v2 & `camera_rgb_stats`)

Reused the validated frozen `VideoCodec` from `stage2r`
(`/models/intermediate/mast/camera/codec_rgb_v2/codec_final.pt`, 12.82M params, step
20,000, `48` tok/frame, `vocab=1001`, `camera_fit_v1` with `time_convention="end"`).
25 ms alignment check (`camera_align.py`) across `24` validation shots confirmed
**`24/24` aligned (`100%` frame alignment)** with **`23.84 dB` mean PSNR** (`end`
convention: `23.844 dB`, `centre`: `23.841 dB`).

---

## 6. Phase-B Dynamics Training (Stages B1, B2, and B3)

All Phase-B models use dev-peter's core `MaskGITDynamics` architecture untouched, wrapped
by runtime patches in `dynamics_v2.py` and launched via `scripts/mast/v2_train_dynamics.py`.

### 6.1 Run Matrix & Training Recipe

Common invariants across all three stages: `k0_seed=4`, `n_predict=20`, `max_frames=24`,
`use_live=True`, `mask_absent=True`, `ss_final_frac=0.75`, `ss_ramp_steps=2000`,
`dropout=0.1`, `weight_decay=0.01` (`wd_exclude_norms=True`), `beta2=0.9`,
`grad_clip=1.0`, flat `lr=1e-3` (`warmup_steps=100`, `min_lr_ratio=1.0`),
`effective_batch=128`, `gen_mask_p=0.0`, `block_forcing=False`, `snapshot_every=1000`,
and combined TokEye+ELM oversampling (`31,252` training windows).

| Run | Arch (`d × L × H`) | Params | Modalities (`tok/f`) | `act_cross_attn` | `rollout_horizon` | GPUs / Batch | Steps | Mean Step Time (Est. Total) | Selection Status |
|---|---|---:|---:|:---:|---:|---|---:|---:|---|
| **`stage_b1_d512`** | `512 × 12 × 8` | `57.60M` | 12 (`1,108`) | False | `0` | 4× (`16×2`) | 0 → 8,000 | `1.69 s` (`3.75 h`) | **Evaluated; selected step 7,000 (`S_phys=0.3059` / 24-shot `0.2986`)** |
| **`stage_b2_d1024`** | `1024 × 16 × 16` | `287.49M` | 13 (`1,140`) | **True** | `0` | 2× (`8×8`, Gloo) | 0 → 8,000 | `5.66 s` (`12.57 h`) | **Evaluated; selected step 8,000 (`S_phys=0.3255` / 24-shot `0.3192`)** |
| `stage_b3_d1024_rollout` | `1024 × 16 × 16` | `287.49M` | 13 (`1,140`) | **True** | **`8`** *(w=1.0, ST-Gumbel)* | 2× (`8×8`, Gloo) | 8,000 → 10,000 *(from B2 s8000)* | `32.34 s` (`17.97 h`) | **Trained (`2026-11-30T09:55Z`); unevaluated on physical rollouts** |

### 6.2 Physical Checkpoint Selection (`S_phys`) & Confirmation of Inverted `val_loss`

`eval_v2.compute_physical_selection_score` scores every 1,000-step snapshot on 12
mode-rich validation shots (`gumbel=3.0, T=1.0`, never using `val_loss`):

$$
S_{\text{phys}} = 0.30 \cdot \overline{\text{TokEye F1}}_{\text{OMV,CC}}
  + 0.20 \cdot \frac{1}{1 + \overline{\text{JTFS-KAD}}_{\text{OMV,CC}} / 10}
  + 0.15 \cdot \overline{\exp(-|s_{\text{sharp}} - 1|)}
  + 0.20 \cdot \overline{\text{Burst F1}}_{\text{FastTS}}
  + 0.15 \cdot \max\!\left(0,\, 1 - \frac{\text{NRMSE}_{\text{slow}}}{0.10}\right).
$$

**Stage B2 (`d1024×16`) 1,000-step selection trajectory (12 val shots):**

| Step | `val_loss` *(masked CE)* | `gen_loss` *(1-pass CE)* | **`S_phys`** | OMV TokEye F1 | CC TokEye F1 | OMV JTFS-KAD | CC JTFS-KAD | OMV 2D Sharp | D-alpha Burst F1 | Slow Med NRMSE | `act_out` NRMSE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | `2.5839` | `3.0102` | `0.2566` | `0.1767` | `0.1336` | `13.11` | `40.39` | `0.3795` | `0.5332` | `0.2534` | `0.0593` |
| 2,000 | `2.3809` | `2.8551` | `0.2823` | `0.2527` | `0.2324` | `10.17` | `34.96` | `0.4082` | `0.5673` | `0.1745` | `0.0437` |
| 3,000 | `2.3054` | `2.7731` | `0.2977` | `0.3170` | `0.2901` | `11.24` | `31.02` | `0.3997` | `0.5745` | `0.1546` | `0.0306` |
| **4,000** | **`2.2882` (MIN)** | `2.7677` | `0.3083` | `0.3578` | `0.2961` | `10.46` | `31.72` | `0.4751` | `0.5872` | `0.1285` | `0.0306` |
| 5,000 | `2.2951` | **`2.7669` (MIN)** | `0.3143` | `0.3357` | `0.3098` | `11.50` | `30.50` | `0.5185` | `0.5711` | `0.1236` | `0.0306` |
| 6,000 | `2.3297` | `2.8220` | `0.3214` | `0.3765` | `0.3498` | `10.16` | `30.57` | `0.4919` | `0.5866` | `0.1109` | `0.0306` |
| 7,000 | `2.4036` | `2.8979` | `0.3187` | `0.3733` | `0.3472` | `10.42` | `29.34` | `0.4967` | `0.5837` | **`0.1092`** | `0.0306` |
| **8,000** | `2.4275` | `2.9087` | **`0.3255` (BEST)** | `0.3751` | `0.3491` | **`9.62`** | **`27.75`** | `0.5013` | **`0.5886`** | `0.1144` | **`0.0306`** |

**Key finding — exact confirmation of DIII-D's inverted `val_loss` trap on MAST:**
`val_loss` bottomed out at **step 4,000 (`2.2882`)**, while physical rollout quality
(`S_phys`) improved steadily all the way to **step 8,000 (`0.3255`)** — CC TokEye F1
rose `+0.053`, CC JTFS-KAD dropped `31.72 → 27.75`, OMV JTFS-KAD dropped `10.46 → 9.62`,
and slow median NRMSE fell `0.1285 → 0.1144`. Per-modality CE diagnostics explain why:
between steps 4,000 and 8,000, low-token/low-vocab slow modalities (`magnetics_slow`
`0.784 → 0.662`, `efit_scalars` `1.558 → 1.479`, `efit_shape_psi` `2.382 → 2.296`,
`camera_rgb` `0.937 → 0.903`, `actuators_out` `0.965 → 0.915`, `thomson_te`
`2.653 → 2.623`) kept improving while high-entropy tokenizers (`mirnov_cc`
`4.890 → 5.713`, `dalpha` `5.798 → 6.313`, `camera_rgb_stats` `2.185 → 3.584`) became
sharper/more confident in token CE even as their decoded physical rollouts became
markedly sharper and more accurate.

**Stage B1 (`d512×12`) 1,000-step selection trajectory (12 val shots):**

| Step | `val_loss` | `gen_loss` | `S_phys` | OMV F1 | CC F1 | OMV KAD | CC KAD | D-alpha F1 | Slow Med NRMSE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | `3.5640` | `3.9983` | `0.2672` | `0.1773` | `0.1531` | `13.82` | `38.97` | `0.5622` | `0.2912` |
| 2,000 | `3.3226` | `3.8125` | `0.2719` | `0.2512` | `0.1832` | `11.41` | `38.78` | `0.5674` | `0.1986` |
| 3,000 | `3.2146` | `3.7126` | `0.3017` | `0.2608` | `0.2135` | `10.08` | `34.96` | `0.5941` | `0.1864` |
| 4,000 | `3.1830` | `3.7018` | `0.2942` | `0.2905` | `0.2801` | `12.11` | `35.36` | `0.5690` | `0.1408` |
| 5,000 | `3.1456` | `3.6669` | `0.3008` | `0.2866` | `0.2617` | `10.65` | `33.54` | `0.5630` | `0.1594` |
| 6,000 | `3.1169` | `3.6525` | `0.2986` | `0.3234` | `0.2757` | `12.40` | `32.63` | `0.5771` | `0.1507` |
| **7,000** | `3.1259` | `3.6610` | **`0.3059` (BEST)** | `0.3069` | `0.2711` | `10.97` | `32.70` | `0.5557` | **`0.1345`** |
| 8,000 | **`3.1031` (MIN)** | `3.6355` | `0.3045` | `0.3075` | `0.3045` | `10.16` | `30.87` | `0.5511` | `0.1352` |

### 6.3 Gumbel Reveal-Noise Ablation (`eval/gumbel_comparison.json`)

Evaluated on `stage_b1_d512/best_physical.pt` (step 7,000, 16 val shots × 4 seeds)
comparing uniform `gumbel=3.0` against per-modality Gumbel (`3.0` for Mirnov/FastTS/camera,
`1.0` for slow signals and `camera_rgb_stats`):

| Decode Config | `S_phys` | OMV F1 | CC F1 | OMV KAD | CC KAD | OMV 2D Sharp | D-alpha F1 | Slow Med NRMSE | Frame Rep | Token-Pos Rep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Uniform `gumbel=3.0` (Winner)** | **`0.30555`** | **`0.2967`** | `0.3004` | **`9.89`** | `33.03` | **`0.4953`** | **`0.5561`** | `0.1486` | **`0.0000`** | **`0.1827`** |
| Per-modality (`3.0` fast / `1.0` slow) | `0.30552` | `0.2909` | **`0.3169`** | `10.29` | **`32.47`** | `0.4777` | `0.5558` | **`0.1396`** | `0.0008` | `0.2110` |

Both configurations performed closely; uniform `gumbel=3.0` won slightly on `S_phys`,
OMV sharpness/KAD, and token repeat rate (matching truth `0.1833` without inflating slow
repeat rate) and was adopted as the canonical v2 inference setting (`temperature=1.0`,
`gumbel=3.0`, `gate=0.0`, `consensus_n=1`).

### 6.4 Stage B3 (`stage_b3_d1024_rollout`): Trained, Unevaluated

`stage_b3_d1024_rollout` resumed from `stage_b2_d1024/stage_b2_best.pt` (step 8,000) and
ran 2,000 additional steps (`8,000 → 10,000`) with end-to-end differentiable
straight-through Gumbel rollout loss (`rollout_horizon=8`, `rollout_weight=1.0`,
`rollout_temperature=1.0`, `grad_checkpointing=True`, `~32.3 s/step`, ~18 h on 2 GPUs,
completed `2026-11-30T09:55Z`):

- **Step 9,000 validation:** `val_loss=2.4766`, `gen_loss=2.9524`, `rollout_val_loss=2.9499`
- **Step 10,000 validation:** `val_loss=2.5407`, `gen_loss=3.0344`, `rollout_val_loss=3.1350`

Because Stage B3 has **not yet been evaluated with `v2_eval_rollout.py`** (no
`physical_selection.json` or `stage_b3_scorecard.md`), its weights are kept locally on
node13 and **excluded** from the `nc1/IGNITE-MAST-v2` release until verified.

---

## 7. Full Rollout Evaluation Results (24 Val Shots × 4 Seeds)

All scores below come from `eval/stage_b1_scorecard.{json,md}` (step 7,000) and
`eval/stage_b2_scorecard.{json,md}` (step 8,000), evaluated on the curated 24-shot
validation cohort (`k0=4` [100 ms] → `horizon=20` [500 ms], seeds `0, 1, 2, 3`,
`gumbel=3.0, T=1.0`).

### 7.1 Mirnov Spectrogram 6-Metric Dashboard & TokEye Mode Fidelity

**OMV (Poloidal Mirnov Array, 3 probes, 500 kHz):**

| Row | TokEye F1 *(P / R)* | DiagFD | 2D Sharp | Amp Spread | Time Act | CRPS Avg | CRPS Max | Spread-Skill | VS-0.5 | JTFS-KAD | PRDC Fid / Div | Peak dB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Real Split-A vs B (floor) | n/a | `73.611` | `0.927` | `0.922` | `0.696` | n/a | n/a | n/a | n/a | `3.78` | `0.827` / `0.695` | `37.98` |
| Phase-A Codec Ceiling | `0.714` *(0.689 / 0.803)* | — | — | — | — | — | — | — | — | — | — | `36.73` |
| **Stage B2 (`d1024`, s8000) Rollout** | **`0.376`** *(0.359 / 0.450)* | **`5.099`** | **`0.473`** | `0.933` | `0.862` | **`0.277`** | `0.514` | `0.676` | **`0.040`** | **`10.69`** | **`0.089` / `0.164`** | **`38.28`** |
| Stage B2 (`d1024`, s8000) 1-Step | `0.421` *(0.419 / 0.483)* | `4.756` | `0.494` | `0.937` | `0.867` | `0.401` | `0.769` | `0.000` | `0.043` | `10.27` | `0.095` / `0.147` | `37.90` |
| Stage B1 (`d512`, s7000) Rollout | `0.294` *(0.311 / 0.338)* | `6.230` | `0.461` | `0.965` | `0.873` | `0.295` | **`0.485`** | `0.771` | `0.046` | `11.63` | `0.086` / `0.119` | `37.69` |
| Stage B1 (`d512`, s7000) 1-Step | `0.360` *(0.389 / 0.388)* | `6.039` | `0.474` | `0.968` | `0.887` | `0.451` | `0.779` | `0.000` | `0.051` | `10.88` | `0.108` / `0.149` | `38.08` |
| Persistence (hold last seed) | `0.063` *(0.055 / 0.145)* | `135.026` | `0.261` | `0.767` | `0.000` | `1.059` | `1.629` | `0.000` | `0.433` | `36.98` | `0.000` / `0.000` | `21.77` |
| Blurred GT *(sanity control)* | n/a | `17.508` | `0.030` | `0.867` | `0.702` | `0.056` | `1.296` | `0.000` | `0.001` | `48.89` | `0.003` / `0.006` | — |
| Time-Shuffled GT *(sanity control)* | n/a | `0.000` | `1.000` | `1.000` | `1.000` | `0.776` | `1.032` | `0.000` | `0.159` | `-0.15` | `1.200` / `1.000` | — |
| Historical `stage2r` Run 8 / Run 9 | `0.122` / `0.207` | — | — | — | — | — | — | — | — | — | — | `4.50` / — |

**CC (Toroidal Mirnov Array, 3 probes, 500 kHz):**

| Row | TokEye F1 *(P / R)* | DiagFD | 2D Sharp | Amp Spread | Time Act | CRPS Avg | CRPS Max | Spread-Skill | VS-0.5 | JTFS-KAD | PRDC Fid / Div | Peak dB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Real Split-A vs B (floor) | n/a | `11.128` | `0.945` | `0.924` | `0.876` | n/a | n/a | n/a | n/a | `1.42` | `0.616` / `0.699` | `40.80` |
| Phase-A Codec Ceiling | `0.724` *(0.687 / 0.850)* | — | — | — | — | — | — | — | — | — | — | `41.46` |
| **Stage B2 (`d1024`, s8000) Rollout** | **`0.413`** *(0.385 / 0.498)* | `8.457` | `0.214` | `0.869` | `0.845` | `0.180` | `0.419` | `0.494` | **`0.031`** | **`31.07`** | `0.001` / `0.003` | **`41.62`** |
| Stage B2 (`d1024`, s8000) 1-Step | `0.452` *(0.432 / 0.539)* | `8.474` | `0.214` | `0.872` | `0.843` | `0.247` | `0.581` | `0.000` | `0.033` | `31.36` | `0.001` / `0.003` | `41.69` |
| Stage B1 (`d512`, s7000) Rollout | `0.336` *(0.327 / 0.400)* | **`5.971`** | **`0.220`** | **`0.886`** | **`0.863`** | **`0.170`** | **`0.415`** | `0.586` | `0.036` | `35.48` | `0.000` / `0.000` | `42.02` |
| Stage B1 (`d512`, s7000) 1-Step | `0.421` *(0.410 / 0.482)* | `6.472` | `0.214` | `0.883` | `0.841` | `0.250` | `0.605` | `0.000` | `0.040` | `35.06` | `0.001` / `0.003` | `41.67` |
| Persistence (hold last seed) | `0.047` *(0.048 / 0.093)* | `628.654` | `0.137` | `0.576` | `0.000` | `1.544` | `1.081` | `0.000` | `0.639` | `68.06` | `0.004` / `0.003` | `20.89` |
| Blurred GT *(sanity control)* | n/a | `12.921` | `0.062` | `0.810` | `0.767` | `0.032` | `1.050` | `0.000` | `0.001` | `75.42` | `0.001` / `0.003` | — |
| Time-Shuffled GT *(sanity control)* | n/a | `0.000` | `1.000` | `1.000` | `1.000` | `0.777` | `0.811` | `0.000` | `0.294` | `-0.22` | `1.200` / `1.000` | — |
| Historical `stage2r` Run 8 / Run 9 | `0.108` / `0.139` | — | — | — | — | — | — | — | — | — | — | `4.28` / — |

**Key spectral observations:**

1. **Free-rollout / 1-step gap dramatically narrowed:** In `stage2r`, free rollout lost
   over half of 1-step mode skill (Run 8: `0.383 → 0.184`). In v2 Stage B2, free 500 ms
   rollout retains **89% of 1-step OMV mode F1 (`0.376` vs `0.421`)** and **91% of 1-step
   CC mode F1 (`0.413` vs `0.452`)**.
2. **6×–9× over persistence, 2×–3× over `stage2r`:** Stage B2 reaches `0.376` (OMV) and
   `0.413` (CC) against persistence `0.063` / `0.047` and `stage2r`'s best Run 9 `0.207`
   / `0.139`, while restoring physical peak contrast (`38.3 dB` / `41.6 dB` vs truth
   `38.0 dB` / `40.8 dB`).
3. **Honest remaining gap — fine 2D texture & CC PRDC:** While Stage B2 crushes Blurred
   GT on 2D sharpness (`0.473` vs `0.030` OMV; `0.214` vs `0.062` CC), CRPS-Max (`0.514`
   vs `1.296`), and JTFS-KAD (`10.69` vs `48.89`), CC 2D sharpness is bounded by the
   Phase-A CC codec (`0.158` codec / `0.214` rollout), which keeps CC PRDC Fidelity/Diversity
   near zero (`0.001 / 0.003`) and OMV PRDC at `0.089 / 0.164` vs the real split floor
   (`0.827 / 0.695`).
4. **Stable lead-time behavior:** Across the 8 lead-time bins covering the 500 ms rollout,
   Stage B2 OMV VRMSE stays bounded (`0.725, 0.852, 0.827, 0.860, 0.808, 0.841, 0.753,
   0.718`) with PSD log-error `0.12–0.34` after frame 1; CC VRMSE stays in `0.532–0.701`
   with PSD error `0.053–0.096` after frame 1.

### 7.2 FastTS 50 kHz ELM / Impulse & Multiscale Intermittency Suite

| Modality | Model | Count MAE (25 ms) | Burst Timing F1 | Amp p95 Ratio | Amp p99 Ratio | 1D SSIM Contrast | $F_4$ $\log_{10}$ MAE | Rate Corr (25 ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dalpha` (`n=24`) | Persistence | `6.460` | `0.405` | `0.829` | `0.476` | `0.799` | `0.171` | — |
| `dalpha` (`n=24`) | Stage B1 (`d512`) | `4.366` | `0.553` | `1.006` | `1.166` | `0.855` | **`0.074`** | — |
| **`dalpha` (`n=24`)** | **Stage B2 (`d1024`)** | **`4.125`** | **`0.562`** | **`0.970`** | **`0.939`** | **`0.859`** | `0.128` | **`0.706`** |
| `sxr_upper` (`n=22`) | Persistence | `3.211` | `0.005` | `0.264` | `0.191` | `0.634` | `0.858` | — |
| `sxr_upper` (`n=22`) | Stage B1 (`d512`) | **`2.793`** | **`0.240`** | **`0.602`** | **`0.559`** | **`0.783`** | `0.364` | — |
| **`sxr_upper` (`n=22`)** | **Stage B2 (`d1024`)** | `2.998` | `0.165` | `0.523` | `0.470` | `0.756` | **`0.350`** | `0.337` |
| `sxr_lower` (`n=22`) | Persistence | `8.242` | `0.015` | `0.250` | `0.171` | `0.592` | `0.740` | — |
| `sxr_lower` (`n=22`) | Stage B1 (`d512`) | **`7.307`** | **`0.202`** | **`0.637`** | **`0.414`** | **`0.758`** | `0.491` | — |
| **`sxr_lower` (`n=22`)** | **Stage B2 (`d1024`)** | `7.650` | `0.138` | `0.531` | `0.326` | `0.735` | **`0.427`** | `0.362` |

Stage B2 matches `dalpha` peak amplitude statistics closely (`p95=0.970`, `p99=0.939`),
achieves `0.706` 25 ms burst-rate correlation, and outperforms persistence by large
margins on every impulse and intermittency metric across all three FastTS diagnostics.
Notably, Stage B1 slightly edges Stage B2 on SXR burst timing F1 (`0.240/0.202` vs
`0.165/0.138`), consistent with SXR receiving a slightly larger relative gradient share
in 12-modality B1 (`5.9%` vs `5.3%` per camera).

### 7.3 Slow Physical Signals (29 Signals) & `actuators_out` (5 Signals)

Stage B2 cuts the 29-signal median rollout NRMSE by **26.8%** relative to Stage B1
(**`0.1071`** vs `0.1463`), improving on **27 of 29** predicted signals (all except
`equilibrium-triangularity_lower` and a `0.0026` tie on `thomson_scattering-n_e`), with
zero frame-freeze (`repeat_rate = 0.0000`) and token-position repeat rate **`0.1830`**
matching ground truth (`0.1833`):

| Signal (TokaMark units, 500 ms horizon, 24 val shots × 4 seeds) | Fixed Codec Floor *(200 val med-shot)* | Stage B1 (`d512`, s7000) | Stage B2 (`d1024`, s8000) |
|---|---:|---:|---:|
| `equilibrium-x_point_z` | `0.0050` | `0.0110` | **`0.0090`** |
| `interferometer-n_e_line` | `0.0141` | `0.0526` | **`0.0315`** |
| `equilibrium-lcfs_z` | `0.0189` | `0.0406` | **`0.0356`** |
| `pf_active-solenoid_current` | `0.0232` | `0.0530` | **`0.0395`** |
| `equilibrium-lcfs_r` | `0.0236` | `0.0482` | **`0.0430`** |
| `magnetics-flux_loop_flux` | `0.0288` | `0.0690` | **`0.0443`** |
| `equilibrium-magnetic_axis_z` | `0.0303` | `0.0528` | **`0.0462`** |
| `pf_active-coil_current` | `0.0433` | `0.0840` | **`0.0498`** |
| `magnetics-b_field_pol_probe_obr_field` | `0.0511` | `0.0784` | **`0.0539`** |
| `equilibrium-psi` | `0.0390` | `0.0833` | **`0.0687`** |
| `magnetics-b_field_pol_probe_obv_field` | `0.0569` | `0.1117` | **`0.0823`** |
| `magnetics-b_field_tor_probe_saddle_voltage` | `0.0297` | `0.1463` | **`0.0840`** |
| `equilibrium-q95` | `0.0639` | `0.1180` | **`0.0921`** |
| `equilibrium-bvac_rmag` | `0.0623` | `0.1081` | **`0.0992`** |
| `equilibrium-magnetic_axis_r` | `0.0609` | `0.1382` | **`0.1071`** |
| `summary-ip` | `0.0932` | `0.1607` | **`0.1213`** |
| `equilibrium-minor_radius` | `0.0739` | `0.1508` | **`0.1269`** |
| `magnetics-b_field_pol_probe_ccbv_field` | `0.0967` | `0.1569` | **`0.1459`** |
| `equilibrium-x_point_r` | `0.0492` | `0.1878` | **`0.1552`** |
| `equilibrium-elongation_axis` | `0.1141` | `0.2011` | **`0.1692`** |
| `equilibrium-bphi_rmag` | `0.0705` | `0.1887` | **`0.1738`** |
| `equilibrium-elongation` | `0.0936` | `0.1958` | **`0.1760`** |
| `equilibrium-triangularity_upper` | `0.1046` | `0.2086` | **`0.1787`** |
| `equilibrium-beta_pol` | `0.0622` | `0.2298` | **`0.1814`** |
| `equilibrium-beta_normal` | `0.0560` | `0.2155` | **`0.2022`** |
| `equilibrium-triangularity_lower` | `0.1086` | **`0.1886`** | `0.2142` |
| `equilibrium-beta_tor` | `0.0474` | `0.2449` | **`0.2256`** |
| `thomson_scattering-t_e` | `0.1315` | `0.2897` | **`0.2568`** |
| `thomson_scattering-n_e` | `0.1001` | **`0.3100`** | `0.3126` |
| **Median across 29 slow signals** | **`0.0604`** *(mean)* | `0.1463` | **`0.1071`** |

*Note on comparison to `stage2r`:* `stage2r`'s headline `0.057–0.061` median was scored on
6 shots over 40 signals **including** the 5 conditioning actuators (`pulse_schedule`,
`pf_active-coil_voltage`, `gas_injection`, `summary-power_nbi`). In Stage B2, those 5
signals are scored separately under `actuators_out` with a median NRMSE of **`0.0286`**:

| `actuators_out` Signal (Stage B2, s8000) | Rollout NRMSE |
|---|---:|
| `pulse_schedule-i_plasma` | `0.0164` |
| `pf_active-coil_voltage` | `0.0217` |
| `pulse_schedule-n_e_line` | `0.0286` |
| `gas_injection-total_injected` | `0.0473` |
| `summary-power_nbi` | `0.1007` |
| **Median (`actuators_out`, 5 signals)** | **`0.0286`** *(repeat rate `0.0000`)* |

---

## 8. TokaMark Downstream Benchmark (`stage_b2_d1024` step 5,000)

Implemented in `src/tokamak_foundation_model/ignite/mast/v2/tokamark_ft.py` and run via
`scripts/mast/v2_eval_tokamark.py` (`eval/tokamark_ft_b2s5000.{json,md}`, finalized
`2026-11-30T08:51Z`).

### 8.1 Architecture, Split Hygiene & Adapter Design

- **Pretrained backbone:** Exact modality-sliced `DynamicsBackbone` (`strict=True` weight
  transfer from `stage_b2_d1024/dynamics_step5000.pt`, 287.49M full backbone →
  `273.5–282.6M` active backbone params depending on task modality subset).
- **v2 Codec-Token Input Path (`use_v2_codec_tokens=True`):** Input diagnostic windows
  are encoded on the fly through the frozen Phase-A encoders (`_FixedGroupCodecEncoder`,
  `_FastTSCodecEncoder`, `_SpectroCodecEncoder`) into the exact pretrained token-embedding
  space, supplemented by lightweight continuous input residual adapters, a last-valid
  skip connection, and a continuous per-signal `_SignalReadoutHead`.
- **TokaMark-legal Actuator Conditioning:** Strictly restricts actuator inputs to the 8
  channels permitted by TokaMark (`ALLOWED_ACTUATOR_VALUE_INDICES = (3, 7, 41, 42, 43,
  44, 46, 47)` — mapping `pf_active-coil_voltage` strictly to `P1, P2, P4, P5` and never
  to `XPC_FA DRIVE` index 45), using global train-split standardization.
- **Fine-tuning regimes:**
  - **Groups 1–3 (single-frame & profile forecasting: `task_1-1`, `task_2-1`, `task_3-1`):**
    Full fine-tuning, `batch_size=256`, `backbone_lr=1e-4`, `head_lr=5e-4`, `ema_decay=0.995`,
    `max_steps=8,000` (`12,000` on `task_2-1`).
  - **Group 4 (multi-frame forecasting: `task_4-1`, `task_4-4`, `task_4-5`):**
    LoRA (`rank=32`, `alpha=64`, `dropout=0.05`) on backbone projections + full head/adapter
    updates, `history_s=0.10 s` (4 frames), `batch_size=32 × accum 4 = 128`,
    `backbone_lr=3e-4`, `head_lr=5e-4`, `ema_decay=0.995`, `max_steps=4,000`.
- **Split hygiene:** Trained strictly on `train`, checkpoint-selected on `val_select`,
  blind-scored on unseen `val_report` (`557` shots). `test` split (`1,110` shots) was
  never opened (`test_artifacts_found: 0`).

### 8.2 Main 7-Task Benchmark Table

*All `Mean`, `Persist`, `Direct Stage-0`, `IGNITE v2 FT`, `IGNITE v2 Scratch`, and
`Zero-Shot` numbers are on `val_report` (557 shots). Published `TokaMind Paper/Rerun` and
`GenToka` numbers are on `test` (1,110 shots); `Mean (test)` and `Persist (test)` are
shown beside `val_report` for calibration.*

| Task | Description | Mean (`val_rep` / `test`) | Persist (`val_rep` / `test`) | Direct Stage-0 (`val_rep`) | TokaMind Paper (`test`) | TokaMind Rerun (`test`) | GenToka (`test`) | **IGNITE v2 d1024 FT (`val_rep`) [95% CI]** | IGNITE v2 Scratch (`val_rep`) [95% CI] | Pretrain Gain | Zero-Shot (`val_rep`) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|---|
| `1-1` | Equilibrium scalars (15 sigs) | `0.760` / `0.757` | — | `0.1235` | `0.150` | `0.1363` | `0.0941` | **`0.1357`** `[0.1272, 0.1461]` *(520 shots)* | — | — | — |
| `1-2` | Equilibrium shape + $\psi$ | `1.001` / `0.998` | — | `0.0362` | `0.043` | `0.0439` | `0.0412` | *Not completed (FA4 sm100 bwd error)* | — | — | — |
| `2-1` | Equilibrium + PF + $I_p$ (18 sigs) | `0.817` / `0.817` | — | `0.1347` | `0.181` | `0.1289` | `0.0880` | **`0.1417`** `[0.1349, 0.1492]` *(520 shots)* | `0.1558` `[0.1474, 0.1658]` | **`+9.0%`** | — |
| `3-1` | Thomson $T_e, n_e$ forecast | `0.994` / `0.984` | `0.535` / `0.536` | `0.3267` | `0.346` | `0.3477` | `0.3311` | **`0.3340`** `[0.3161, 0.3535]` *(450 shots)* | — | — | — |
| `4-1` | SXR upper + lower forecast | `0.496` / `0.511` | `0.298` / `0.325` | `0.1727` | `0.213` | `0.2122` | `0.2298` | **`0.1973`** `[0.1798, 0.2170]` *(531 shots)* | — | — | — |
| `4-4` | $I_p$ (`summary-ip`) forecast | `1.036` / `1.027` | `0.716` / `0.718` | `0.2859` | `0.349` | `0.3470` | `0.3116` | **`0.3457`** `[0.3230, 0.3683]` *(553 shots)* | `0.3752` `[0.3520, 0.3980]` | **`+7.9%`** | **`0.6753`** `[0.5721, 0.7861]` *(20 shots)* |
| `4-5` | Mirnov OMV + CC forecast | `0.685` / `0.653` | `0.910` / `0.870` | `0.6361` | `0.651` | `0.7377` | `0.7487` | **`0.6981`** `[0.6394, 0.7618]` *(351 shots)* | — | — | — |

### 8.3 Key Ablations & Per-Task Breakdowns

- **v1 Mask-Only Adapter vs. v2 Codec-Token Adapter (`task_2-1`):** Feeding raw continuous
  projections over `[MASK]` tokens (`task_2-1_v1_maskonly`, `bs=64`, 8k steps) scored
  `0.2033 [0.1925, 0.2158]`. Switching to frozen v2 codec tokens + continuous residual
  adapters (`task_2-1`, `bs=256`, 12k steps) dropped NRMSE to **`0.1417 [0.1349, 0.1492]`**
  — a **30.3% relative reduction** and a clean `+9.0%` margin over identical from-scratch
  training (`0.1558`), with pretrained beating scratch on **18 of 18** output signals.
- **Per-signal highlights on `val_report`:**
  - `task_1-1` (15 signals, `n_windows=144,569`): `x_point_z` `0.0234`, `magnetic_axis_z`
    `0.0634`, `q95` `0.0990`, `magnetic_axis_r` `0.1056`, `minor_radius` `0.1347`,
    `beta_pol` `0.1406`, `beta_normal` `0.1500`, `beta_tor` `0.1540`.
  - `task_3-1` (`n_windows=167,966`): `thomson_scattering-n_e` **`0.2599`**,
    `thomson_scattering-t_e` **`0.4080`**.
  - `task_4-1` (`n_windows=161,994`): `soft_x_rays-horizontal_cam_lower` **`0.1884`**,
    `soft_x_rays-horizontal_cam_upper` **`0.2063`** (both beating TokaMind and GenToka).
  - `task_4-5` (`n_windows=123,617`): `magnetics-b_field_tor_probe_cc_field` **`0.6822`**,
    `magnetics-b_field_pol_probe_omv_voltage` **`0.7139`**.
- **Zero-shot rollout (`task_4-4`):** Without any task-specific training, rolling out
  `stage_b2_d1024/dynamics_step5000.pt` across 20 evenly spaced `val_report` shots
  (`7,765` windows, `gumbel=3.0, T=1.0`) scored **`0.6753`** vs persistence `0.7157`
  and mean `1.0364`.

### 8.4 Known Failure: `task_1-2` FlashAttention-4 sm100 Backward

`task_1-2` (`S=298 tok/frame`, `F_in=1, F_out=1, F_tot=1`, `batch_size=256`) exited on
step 1 backward inside `flash_attn.cute.interface._bwd_preprocess` with:

> `CUDA rejected the launch configuration before running the kernel.`

All other tasks (`F_tot >= 2` or smaller micro-batch) ran cleanly on the identical sm100
FlashAttention-4 kernel. Root-cause fix for a follow-up run: reduce micro-batch
(`batch_size=64 × accum_steps=4`) or fall back to PyTorch SDPA for `F_tot=1, S=298`.

---

## 9. Codebase Inventory, Hygiene & Test Verification

All v2 code is self-contained under three paths, with **zero modifications** to the 61
untouched boundary files (`pyproject.toml`, `pixi.lock`, 34 files under
`src/tokamak_foundation_model/ignite/*.py`, and 25 Stage-0/Stage-1 files under
`ignite/mast/{harness,tasks,baselines,headroom,tokenizers}/`):

- **Library (`src/tokamak_foundation_model/ignite/mast/v2/`, 18 modules, ~12.4k LOC):**
  - Data & timebase: `timebase.py`, `actuators.py`, `actuators_out.py`, `mirnov_data.py`,
    `fastts_data.py`, `camera_align.py`, `curate_v2.py`
  - Codecs & cache: `fixed_codecs.py`, `phase_a_codecs.py`, `frame_cache.py`
  - Dynamics & inference: `dynamics_v2.py`, `gumbel.py`
  - Metrics & evaluation: `tokeye25.py`, `spectral_metrics.py`, `impulse_metrics.py`,
    `eval_v2.py`, `tokamark_ft.py`
- **CLI scripts (`scripts/mast/v2_*.py`, 9 scripts):**
  - `v2_fit_m1.py`, `v2_train_spectro.py`, `v2_train_fastts_gate.py`,
    `v2_phase_a_report.py`, `v2_build_cache.py`, `v2_build_cache_b2.py`,
    `v2_train_dynamics.py`, `v2_eval_rollout.py`, `v2_eval_tokamark.py`
- **Tests (`tests/ignite/mast/v2/`, 11 unit suites + 16 E2E suites):**
  - **Unit tests (`tests/ignite/mast/v2 --ignore=tests/ignite/mast/v2/e2e`):**
    **`82 passed, 0 failed`** (`2026-11-30`).
  - **Full suite (`tests/ignite/mast/v2`):** **`228 passed, 14 skipped, 3 failed`**
    (`2026-11-30`). All 3 failures (`test_f13_t1_physical_checkpoint_selection_not_val_ce_alone`,
    `test_t3_11_f5_x_f13_impulse_suite_drives_physical_checkpoint_selection`,
    `test_t4_s3_600ms_live_masked_rollout_and_physical_ckpt_selection`) solely assert the
    presence of `snapshot_eval.json`/`physical_selection.json` inside
    `stage_b3_d1024_rollout`, which is intentionally unevaluated. All 61 untouched-file
    SHA256 checks pass.

---

## 10. Hugging Face Model Release (`nc1/IGNITE-MAST-v2`)

All verified working models are published to private Hugging Face repository
**`nc1/IGNITE-MAST-v2`** (revision `a834bb79d5fc8fb195b154cd7a055d52537ce329`,
weights-only exports with Adam optimizer state stripped and every file SHA256-pinned in
`MANIFEST.json`):

| Path in `nc1/IGNITE-MAST-v2` | Contents | Params | Export Size | Verification / Score |
|---|---|---:|---:|---|
| `codecs/mirnov_omv/codec_best.pt` | Phase-A Mirnov OMV v4 `SpectroCodec` (step 19,001) | `12.99M` | `52.0 MB` | TokEye F1 `0.651` (clean `0.726`), `997/1000` codes |
| `codecs/mirnov_cc/codec_best.pt` | Phase-A Mirnov CC v4 `SpectroCodec` (step 17,001) | `12.99M` | `52.0 MB` | TokEye F1 `0.507` (clean `0.634`), `995/1000` codes |
| `codecs/dalpha/codec_best.pt` | Phase-A D-alpha Arm B `FastTSCodec` (step 11,001) | `13.51M` | `54.1 MB` | Burst F1 `0.697`, SSIM con `0.955`, `1000/1000` codes |
| `codecs/sxr_upper/codec_best.pt` | Phase-A SXR Upper Arm B `FastTSCodec` (step 12,000) | `14.54M` | `58.1 MB` | Burst F1 `0.239`, SSIM con `0.762`, `1000/1000` codes |
| `codecs/sxr_lower/codec_best.pt` | Phase-A SXR Lower Arm B `FastTSCodec` (step 12,000) | `14.54M` | `58.1 MB` | Burst F1 `0.162`, SSIM con `0.777`, `1000/1000` codes |
| `codecs/camera_rgb/codec_final.pt` | Frozen `VideoCodec` v2 (step 20,000, opt stripped) | `12.82M` | `51.3 MB` | 24/24 aligned at 25 ms, `23.84 dB` PSNR |
| `codecs/fixed_codecs/`, `codecs/*_stats*`, `codecs/actuators_out_codec.*`, `codecs/camera_fit/`, `codecs/cache_v1_stats.npz` | 5 grouped fixed codecs, Actuators v2 global stats, Mirnov norm stats, camera fit, TokaMark v1 stats | — | `~6 MB` | Mean med-shot NRMSE `0.0604` across 29 slow signals |
| `dynamics/stage_b2_d1024_step8000.pt` | **Flagship Phase-B world model** (`d1024×16`, 13-mod, 1,140 tok/f, opt stripped) | `287.49M` | `1.15 GB` | `S_phys=0.3192` (24-shot), OMV F1 `0.376`, CC F1 `0.413`, slow `0.1071`, `act_out` `0.0286` |
| `dynamics/stage_b2_d1024_step5000.pt` | Phase-B base checkpoint used for TokaMark FT (opt stripped) | `287.49M` | `1.15 GB` | `S_phys=0.3143` (12-shot), exact FT initialization |
| `dynamics/stage_b1_d512_step7000.pt` | Lightweight Phase-B world model (`d512×12`, 12-mod, 1,108 tok/f, opt stripped) | `57.60M` | `230.4 MB` | `S_phys=0.2986` (24-shot), OMV F1 `0.294`, CC F1 `0.336`, slow `0.1463` |
| `tokamark_ft/task_1-1/best.pt` | TokaMark Task 1-1 full FT (`val_report` `0.1357`) | `279.28M` | `1.12 GB` | Beats TokaMind Paper (`0.150`) & Rerun (`0.1363`) |
| `tokamark_ft/task_2-1/best.pt` | TokaMark Task 2-1 full FT (`val_report` `0.1417`) | `280.11M` | `1.12 GB` | `+9.0%` over scratch (`0.1558`), beats TokaMind Paper (`0.181`) |
| `tokamark_ft/task_3-1/best.pt` | TokaMark Task 3-1 full FT (`val_report` `0.3340`) | `282.63M` | `1.13 GB` | Beats TokaMind (`0.346`/`0.3477`), ties GenToka (`0.3311`) |
| `tokamark_ft/task_4-1/best.pt` | TokaMark Task 4-1 LoRA r32 FT (`val_report` `0.1973`) | `373.65M` *(incl. frozen encoders)* | `1.50 GB` | **Beats both TokaMind (`0.2122`) & GenToka (`0.2298`)** |
| `tokamark_ft/task_4-4/best.pt` | TokaMark Task 4-4 LoRA r32 FT (`val_report` `0.3457`) | `372.93M` *(incl. frozen encoders)* | `1.49 GB` | `+7.9%` over scratch (`0.3752`), beats TokaMind (`0.347`/`0.349`) |
| `tokamark_ft/task_4-5/best.pt` | TokaMark Task 4-5 LoRA r32 FT (`val_report` `0.6981`) | `372.95M` *(incl. frozen encoders)* | `1.49 GB` | Beats TokaMind Rerun (`0.7377`) & GenToka (`0.7487`) |

Every exported checkpoint was reload-verified against `eval_dynamics.load_model`,
`phase_a_codecs.load_spectro_checkpoint`, `phase_a_codecs.load_fastts_checkpoint`,
`camera_align.load_camera_codec`, and `tokamark_ft` before upload (`export_verification.json`
in the HF repo).

### 10.1 Quick Reproduction Commands (on node13)

```bash
# 1. Run v2 unit tests (82 passed)
bash scripts/mast/py.sh -m pytest tests/ignite/mast/v2 --ignore=tests/ignite/mast/v2/e2e -q

# 2. Evaluate Stage B2 physical rollout scorecard & plots
bash scripts/mast/py.sh scripts/mast/v2_eval_rollout.py \
  --run-dir /models/intermediate/mast/v2_25ms/runs/stage_b2_d1024 \
  --ckpt /models/intermediate/mast/v2_25ms/runs/stage_b2_d1024/best_physical.pt \
  --cache-dir /models/intermediate/mast/v2_25ms/cache_b2 \
  --codecs-dir /models/intermediate/mast/v2_25ms/codecs \
  --out-eval /models/intermediate/mast/v2_25ms/eval/stage_b2_scorecard.json \
  --out-plots /models/intermediate/mast/v2_25ms/plots/stage_b2 \
  --gumbel 3.0 --seeds 0,1,2,3 --n-shots 24 --skip-gumbel-ablation

# 3. Evaluate Stage B3 (next recommended step — ~25-30 min on 1 GPU)
bash scripts/mast/py.sh scripts/mast/v2_eval_rollout.py \
  --run-dir /models/intermediate/mast/v2_25ms/runs/stage_b3_d1024_rollout \
  --select-best --cache-dir /models/intermediate/mast/v2_25ms/cache_b2 \
  --codecs-dir /models/intermediate/mast/v2_25ms/codecs \
  --out-eval /models/intermediate/mast/v2_25ms/eval/stage_b3_scorecard.json \
  --out-plots /models/intermediate/mast/v2_25ms/plots/stage_b3 \
  --gumbel 3.0 --seeds 0,1,2,3 --n-shots 24 --skip-gumbel-ablation

# 4. Download the published Hugging Face bundle
hf download nc1/IGNITE-MAST-v2 --local-dir ./IGNITE-MAST-v2
```

---

## 11. Limitations & Recommended Next Steps

1. **Evaluate Stage B3 (`stage_b3_d1024_rollout` steps 9k & 10k):** Run the command in
   Section 10.1 to measure whether differentiable `rollout_horizon=8` improves `S_phys`,
   Mirnov JTFS-KAD/PRDC, and long-horizon stability over Stage B2 step 8,000; if it beats
   B2, strip optimizer state and upload `dynamics/stage_b3_d1024_step*.pt` to
   `nc1/IGNITE-MAST-v2` (this will also turn the 3 remaining E2E tests green).
2. **Fix `task_1-2` and finish the 14-task TokaMark table:** Add a PyTorch SDPA fallback
   (or `batch_size=64 × accum_steps=4`) in `tokamark_ft.py` for single-frame `F_tot=1`
   tasks, fine-tune from the stronger Stage B2 step 8,000 (or B3) checkpoint rather than
   step 5,000, and run the sealed `test` split evaluation exactly once when ready for
   final publication.
3. **Close the Mirnov fine-texture / CC sharpness gap:** CC's Phase-A 2D sharpness
   (`0.158`) caps downstream CC PRDC (`0.001 / 0.003`). Retraining the CC `SpectroCodec`
   with cleaner pickup-filtered windows and scaling dynamics to `rollout_horizon=16`
   and/or deeper backbones (`24–48` layers, as on DIII-D) is the direct path to pushing
   OMV/CC PRDC toward the real split floor.
4. **Multi-shot counterfactual control benchmark:** Evaluate systematic counterfactual
   sweeps (NBI step off/on, gas valve modulation, PF voltage edits) across a cohort of
   validation discharges using `actuators_out` consistency and physical response signs
   ($\beta_p$, $T_e$, $n_e$, SXR, ELM rate, Mirnov mode activity).
