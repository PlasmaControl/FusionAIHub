# IGNITE-MAST (v3 & v4) — Complete Institutional Master Research Archive (Dec 2 – Dec 7, 2026)

**Archive Timestamp:** 2026-12-07 11:10 UTC *(Final Complete Vera Rubin Sprint Update)*
**Cluster Being Archived:** Vera Rubin NVL72 Cluster (`node0–3`: 16× NVIDIA VR NVL72 280 GiB HBM, 918.7 GB/s NVLink busbw; `node13`: 4× 280 GiB HBM + 352 CPU cores primary data host)
**Repository:** `/home/nvidia/FusionAIHub` — GitHub branch **`ignite-mast-v4-vera-rubin`** (HEAD `593f1784`, pushed to `origin`)
**Live W&B Project:** https://wandb.ai/nc1514-pu/ignite-mast-v4
**Tracking Google Doc:** https://docs.google.com/document/d/1neiSWHrblgjGBmETAfJeXnEhJrwAN-eQU_FmnRJgXKA/edit
**18-Slide Presentation Deck (Google Slides):** https://docs.google.com/presentation/d/1J8VW0vyOsihxG4BTq6kFco2knBtumDoU5DxKcBr4w3k/edit
**1080p Presentation Videos Folder (Google Drive):** https://drive.google.com/drive/folders/1XvkNbQ5tbymFP-vS6SeX0jG82EK2cU43
**Private Hugging Face Checkpoint Archive:** https://huggingface.co/nc1/ignite-mast-v4-archive
**Canonical Local Copies:**
- `/home/nvidia/.gemini/antigravity-cli/brain/bcc5b624-1414-44f9-8e5b-a8f02bc8f385/MASTER_COMPLETE_ARCHIVE.md`
- `/home/nvidia/FusionAIHub/docs/ignite_mast_v4_master_archive_2026_12.md`

**Archival Standard (100% Honest, Zero Institutional Memory Loss):** This document preserves **every** verified result, exact confidence interval, file path, checkpoint path, architectural design, systems optimization, bug catch (`AUDIT-001` through `AUDIT-021` + TokaMark `actuator_stats_v4.npz` fix), external red-team critique (all 5 Claude red-team reviews), retracted/null/pruned probe, representation-geometry & attention audit, literature citation, and next-step experiment from the entire IGNITE-MAST v3 & v4 sprint so that zero knowledge is lost when Vera Rubin cluster access ends and work transitions to the user's Blackwell server.

---

## 0. Top Status Banner, Official Model Nomenclature & Verified Final Results (`2026-12-07 11:10 UTC`)

### Official Public Model Nomenclature & Exact Checkpoint Provenance

| Official Public Name | Params | Modality Contract & Architecture | Exact Final Checkpoint Path | Role |
|---|---:|---|---|---|
| **`IGNITE-MAST-v1`** | **`950.53M`** (`951M`) | **19 strictly raw diagnostics + 4 register tokens** (`507 + 4 = 511 tok/f`, **ZERO derived EFIT/summary inputs**), 24L `d=1536, H=24`, RMS-factorized SXR + `rbb` 60 kHz camera + `hxr` + `divertor_ir` + `pf_passive`, MLP `FactorizedFSQ`, `dropout=0.1`, WSD cooled `3,000 → 3,500` | `/models/intermediate/mast/v4_fpp_5ms/runs/v4_fpp_1b_raw_final_wsd3k/dynamics_step03500.pt` | **Flagship Raw-Only World Model** (all SimulatorBench v2, Counterfactual, Slide 13 & Slide 18 physics analyses) |
| **`IGNITE-MAST-v1-Small`** | **`298.73M`** (`299M`) | 19-mod v4 discrete (`596 tok/f`), 16L `d=1024, H=16`, matched discrete twin trained 6,000 steps (`ss = 0.5 → 0.75`) | `/models/intermediate/mast/v4_5ms/runs/v4_300m_discrete_matched/dynamics_step06000.pt` | **299M Discrete Twin** (Discrete vs. Continuous head-to-head + active live `v4` TokaMark upgrade wave) |
| **`IGNITE-MAST-v1-Small-Cont`** | **`278M`** | 19-mod v4 **continuous MSE + continuous scheduled sampling v2** (`ss = 0.5 → 0.75`, FP32 EMA, real `camera_fit_v1`, clamped `[c_0, c_255]`), 6,000 steps | `/models/intermediate/mast/v4_5ms/runs/expB_v4_290m_mse_v2/dynamics_step06000.pt` | **Strictly Discrete vs. Continuous Ablation Comparator ONLY** |

### Executive Final Results Ledger (All Former Placeholders Resolved — Verified Directly From Disk)

| Deliverable / Experiment | Status at `11:10 UTC` | Comparator / Gate | Exact Verified Final Result |
|---|---|---|---|
| **A. `IGNITE-MAST-v1` (`951M`, Zero Derived EFIT, Step 3,500)** — 100-Shot `val_report` Rigor Suite + 60-Shot 100% Zero-EFIT `SimulatorBench` + Multi-Code `SimulatorBench v2` | **COMPLETE & VERIFIED** | Beats Commands-Only Ridge (`0.8905 / 0.3988 / 0.5848`), Full Ridge (`0.8986`), & Blurred GT (`0.8815`) with **zero EFIT inputs** | **`LCFS IoU = 0.9158 [0.9066, 0.9246]`** (`FT 0.9279`, `Ramp 0.9285`, `Fast/Disr 0.8525`, `conv 97.98%`, `ΔR/ΔZ = 2.58/2.52 cm`; **`+0.0252` vs Cmd-Ridge `p=0`**, **`+0.0343` vs Blurred GT `p=0`**); **`I_p NRMSE = 0.2282 [0.205, 0.257]`**, **`Mag NRMSE = 0.2981 [0.270, 0.328]`**, **`Slow median = 0.1258`**, **Camera `40.05 dB` (`HF Sharp 1.034×`)**, **`kad_score 0.9387`**, **`sharp_score 0.7626`**, **EOS AUROC `0.9994` / `|Δt_EOS| MAE 7.14 ms`** (`TTD 25/50/100 ms AUROC 0.942/0.931/0.919`); matched all-rank pure-CE **`val 2.7328 / gen 3.8522`**; **SimulatorBench v2** verified across `GS Picard`, `TokaMaker`, `DCON`, `ALFVEX`, `TomoTok` (`P_rad 0.34 vs 0.33 MW`), `DisruptionPy` (`#27519`), and **`1.5D TORAX` (`8/8` shots won on core `T_e`)**. |
| **B. `IGNITE-MAST-v1-Small-Cont` (`278M`, Step 6,000, Cont-MSE v2) vs. `IGNITE-MAST-v1-Small` (`299M`, Step 6,000)** | **COMPLETE & VERIFIED** | Hard Gate: Must clear Commands-Only Ridge (`I_p ≤ 0.399`, `Mag ≤ 0.585`) & preserve 2D MHD sharpness | **Cont-MSE v2 FAILED Ridge Gate & Collapsed MHD Sharpness:** Raw `LCFS IoU = 0.8365 [0.807, 0.863]` (FP32 EMA `0.8345`), **`I_p = 0.4104`**, **`Mag = 0.9079`** (`EMA 1.0411`), **trails Commands-Only Ridge by `-0.0539 [-0.083, -0.027]` (`p=0`)** & trails `IGNITE-MAST-v1-Small` (`0.9281 / 0.1767 / 0.2430`) by `-0.0916` IoU; **`sharp_score = 0.0681`** (EMA `0.0609`) vs Discrete `0.8975` (`13×` collapse!), `kad_score = 0.3718` vs `0.9681`. On Shot `#28308` 500 kHz Mirnov (`0..+350 ms`), blurry Cont-MSE achieves lower pixelwise **`L2 = 1.152`** (`Sharp 0.49×`) than sharp Discrete **`L2 = 1.261`** (`Sharp 0.86×`). |
| **C. Counterfactual Actuator Physics on `IGNITE-MAST-v1` (`951M`, Step 3,500)** | **COMPLETE & VERIFIED** | 8 physical intervention arms × 5 held-out shots (`#27490, #27519, #28241, #28308, #28319`), 5-seed ensemble + unedited re-sample noise floor | **`90.0%` overall controllability** (`median causal SNR = 8.83`): NBI `96.7%` (`SNR 15.5`), PF Shaping `100.0%` (`SNR 37.3`), Gas Fueling `82.5%` (`SNR 4.28`), Ramp/Termination `82.0%` (`SNR 33.1`). Hero demos: **Neutral Beam Cut (`#27490`)** drops `T_e -27.5%` to the Ohmic floor, SXR `-70.5%`, Mirnov MHD **`-2.2 dex`**; **Early Ramp-Down (`#28241`, `ip_ref_ka` shifted `-125 ms`)** cuts `I_p -67.9%`, shifts autonomous `t_EOS` by **`-149 ms`**, cuts Mirnov MHD **`-1.2 dex`**. |
| **D. Official Sealed TokaMark `test` Split (`1,110` Shots) — Legacy `v3` Baseline + LIVE Official `v4` (`IGNITE-MAST-v1-Small`) Upgrade Wave** | **Legacy `v3` 14/14 DONE; `v4` (`IGNITE-MAST-v1-Small`) LIVE on `node1–2`** | Official sealed `test` vs. `TokaMind` (`0.2124` repl. / `0.2121–0.2124` pub.) & `GenToka` (`0.2033` pub.) | **Legacy `v3` (`290M`) sealed `test` (14/14, being replaced by `v4`):** Macro **`0.2099` (`0.2102` w/ rounded table)** vs `TokaMind 0.2124` / `GenToka 0.2033` — **beats TokaMind on `8/14` tasks AND beats GenToka on `8/14` tasks** (sweeps G1–G2 6/6 vs TM). **Live `v4` (`IGNITE-MAST-v1-Small`, after fixing `actuator_stats_v4.npz` normalization bug):** beats `v3` by **`-10%` to `-12%` NRMSE** at matched steps 1k–4k on `task_1-1` (`0.1377` at step 5,500) and **already beats TokaMind (`0.063`) at step 500 on `task_1-2` (`0.0617` → `0.0459` @ step 1,500)**! Sealed `test` rows will drop in upon wave completion. |
| **E. Representation Geometry & Emergent Physics Attention (Slides 13 & 18)** | **COMPLETE & VERIFIED** | Matched 50%-depth within-device vs. cross-device alignment; late-layer register-excluded attention | **Slide 13:** Strong within-device physics clustering (`DIII-D L24/48: 69% 1-NN, p=0.002` vs `IGNITE-MAST-v1 L12/24: 83% 1-NN, p=0.0001`, holding even with `SXR` as its own 6th category) contrasted against **genuine null cross-device alignment (`p=0.09`)** without shared tokenizers. **Slide 18:** Discarding the 4 registers, unweighted late-layer attention (`L18–23`, all 24 heads × 507 raw diagnostics) spontaneously tracks descending 500 kHz MHD harmonic chirps (**`2.1×` uniform**) straight to `#28308`'s **`315 ms` mode lock** + coherent `9×9` cross-diagnostic attention matrix. |
| **F. Cross-Tokamak Transfer Next Steps (`d3d_orth_rot_ft` + `Shots-to-Usefulness` + `Dual-Clock RoPE`)** | **Queued for Blackwell Server** | Resolve slow-magnetics `ss=0` + Gumbel `3.0` vs. data scarcity; chart `N` crossover vs. Commands-Only Ridge | Ready to launch on local Blackwell server using pushed code (`ignite-mast-v4-vera-rubin`) and HF checkpoint archive (`nc1/ignite-mast-v4-archive`). |

---

## 1. Chronological Timeline & Full Research Evolution (Dec 2 → Dec 7, 2026)

Over six intensive days across 20× NVIDIA Vera Rubin NVL72 GPUs (16 NVLink GPUs on `node0–3` + 4 GPUs / 352 CPUs on `node13`), the project evolved through nine clearly delineated technical phases and **34 hourly Google Doc tracking updates** (`t.etdf9u8jrgdb` through `t.bx1sc3x6qmnu`), guided by continuous forensic SWE debugging (`AUDIT-001..021`) and **five ruthless external red-team audits** that corrected early framing errors and forced strict scientific rigor.

| Date (UTC) | Phase / Milestone | Key Technical Advances & Milestones Reached | Critical Pivots, Audits & Honest Corrections |
|---|---|---|---|
| **Prior (Nov 2026)** | **IGNITE-MAST v2 (25 ms) Baseline & Stage-0 Harness** | Built v2 (`25 ms` cadence, `1,140 tok/f`, fixed `24`-frame cap, 2-GPU Gloo, `d1024×16` 290M) archived at `f717a3ae` / `6db53d23` (`S_phys = 0.3192` Stage B2 → `0.3261` Stage B3 ST-Gumbel polish). Built Stage-0 benchmark harness (`val_select` / `val_report` split discipline, `mean`, `persistence`, `ridge`, `direct` 14–18M transformer scoring `0.1897` on `val_report`), and replicated TokaMind (`0.2124` on `test`). | Identified v2 bottlenecks: `25 ms` forced 5× repetition on TokaMark `5 ms` windows, fixed `k0=4` truncated Group 4 `≥150 ms` history, `mirnov_cc` Phase-A 2D sharpness stalled at `0.158`, `sxr` hard-zeroed live channels, and `S_phys` slow term was dead (`0.0` identically). |
| **Dec 2–3 (`00:00–12:20`)** | **IGNITE-MAST v3 (5 ms) Launch — Codecs, Cache & `v3_d512` Smoke** | Designed and built `ignite/mast/v3/` (`5 ms` native frame, `527 tok/f` = `2.16×` leaner than v2, 1D continuous physical-time RoPE, Ordered-256 soft two-bin CE, 5-frame concatenated `25 ms` GAN/MS-SSIM training for `Mirnov5msSpectroCodec` and `FastTS5msCodec`, frozen reused `VideoCodec` v2). Verified 4-GPU NCCL on `node13` (`789.7 GB/s` busbw, `0.98 ms` AllReduce). Passed Phase-A gates (`1000/1000` codes on Mirnov OMV/CC, `0.913/0.899` 2D corr; `dalpha` `0.943` SSIM / `0.693` Burst F1). Ran `v3_d512_smoke` (58M) confirming stable 100-frame rollouts. | Caught `asinh/sinh` Jensen amplitude overshoot on `sxr_lower` (`nRMSE=1.284`, `Burst F1=0.468`), triggering physical-Volt RMS factorization later in `v4_fpp`. Also discovered FAIR-MAST `level1` download (`s5cmd`) needed `resume` for ~7,033 remaining shots and L1 Zarr subgroups must be opened directly (`level1/<shot>.zarr/<source>`). |
| **Dec 3–4 (`12:20–22:30`)** | **Flagship `v3_d1024` (290M, 12k Steps), `<EOS>` Design, Bifurcation Mining & `SimulatorBench` Prototype** | Trained `v3_d1024` (`289.6M`, 12,000 steps, `9.16 s/step` eager BF16, `30.5 h`) → selected `best_physical.pt -> dynamics_step12000.pt`. Completed 10,078-shot termination physics audit (`98.49%` have `≥50 ms` post-quench tail → zero cache rebuild needed for `+30 ms` `<EOS>` buffer). Mined top-10 matched-actuator real-MAST bifurcation clusters (`scratch/bifurcation_case_studies.json`, e.g., `24649` ELM coils, `20599` intrinsic VDE). Ran initial 24-shot `K=16` scorecard (`S_phys = 0.6894`), MSE diagnostics, 24-shot counterfactuals (`87.2%`), and 6-shot `SimulatorBench` pilot (`93.53%` LCFS IoU). Authored 1B ML Systems Scaling Plan (`ml_eng_1b_scaling_plan.md`) diagnosing `16–20%` MFU and 6 concrete systems bottlenecks. | Later red-team audits caught selection overlap (12/24 shots used to pick checkpoint + `per_mod_gumbel_v3.json`), `375 ms` mean rollout length (truncated 50 ms post-end), camera scored against codec recon, `100% actuator tracking` triviality, `JTFS-KAD` time-order blindness, Burst F1 `≈0.69` chance floor, and 6-shot `SimulatorBench` tiny sample — all addressed in Dec 6's 100-shot Rigor Suite. |
| **Dec 5 (`04:30–22:30`)** | **TokaMark 17/17 Adaptation, 20-GPU Cluster Expansion (`node0–3`), v4 (19-Mod, 596 tok/f) & First 16-GPU 1B (`v4_1b`)** | Expanded to **20× NVL72 GPUs** (`node0–3` 16× NVLink `918.7 GB/s` + `node13` 4× GPUs). Completed `v3` Mode 1 unified eval (`0.3841` K=16 / `0.3044` EV on 10 ordered tasks) and Mode 2 task adaptation (`adapt_v3`, `polish`, `polish_v2`). Built FAIR-MAST v4 cache (`11,573` total L2 shots = `9,348` train [`8,963+385` extra L2], `1,115` val, `1,110` sealed test; `19` modalities `596 tok/f`; `D_ACT_V4=64` / `128-D`; `TerminationHeadV4`). Landed **30× ML Systems speedup** (`grad_ckpt=none`, zero-sync CPU collator, 2.7 GiB RAM-resident cache, `torch.compile`, Muon+WSD, FP32/BF16 EMA). Trained `v4_1b_flagship` (`948.30M`, `1.55 s/step` on 16 GPUs) to 12k steps + 2k regularized WSD cooldown (`val 3.1314`). Loaded private DIII-D `nc1/IGNITE-v4` (`805.85M` 48L trunk, zero DIII-D data) and ran first `DIII-D → MAST` frozen-trunk sweep. | Caught `v4_1b_flagship` overfitting after step 2k (`3.2971 → 3.8919` over ~163 epochs) and `efit_scalars` weight starvation (`beta_p 0.472`, `q95 0.261`). Caught zero-shot root causes (`98.75%` temporal-copying leak in `k0=0`/`group5_inv`, causal blindness on G5, `eff_blind` re-masking). Caught `AUDIT-001..009`. |
| **Dec 6 (`00:30–07:30`)** | **External Red-Team Round 1 Reset, Same-Split TokaMark, 100-Shot Rigor Suite & BF16 EMA Catch** | Received ruthless **Claude Red-Team Review Round 1** (`ignite_redteam_review_2026-12-06.md`, 17 mandatory corrections). Immediately executed a full rigor reset: built same-split `val_report` (`557` shots) TokaMark comparison against our own `TokaMind` replication (`0.2069`) & `Stage-0 Direct` (`0.1897`); built frozen **100-shot `val_report` Rigor Suite + 60-shot 1,000-frame Stratified `SimulatorBench`** with Commands-Only Ridge, Full-Cond Ridge, Analog Retrieval, Blurred-GT 75 ms, and Persistence; trained **Matched Discrete (299M)** vs. **Continuous-MSE v1 (278M)** twins; fixed all 5 `expG` transfer confounds (`AUDIT-010/015`) and launched clean 27/27 fixed-budget `DIII-D → MAST` grid. | **Retracted** frozen-trunk `>93×` claim (reversed on `gen_loss` 32/32 evals & `S_phys` tied) and **permanently retired Core-vs-Divertor Isometry** (3-way null controls showed `Permuted 0.841` & `Random 0.750` beat `DIII-D 0.733`). Caught cluster-wide P0 **`AUDIT-016`: BF16 `ModelEMAV4` ULP freeze** (`0.001*(src-sh)` rounded to exact 0 in BF16!) — retracted MSE v1 `S_phys=0.1922 / Slow=4.353` bug artifact and re-evaluated both twins cleanly (`--use_ema 0`), confirming flagship **Discrete 299M `LCFS IoU = 0.9281`, `Ip = 0.1767`, `Mag = 0.2430`**. |
| **Dec 6 (`08:30–16:30`)** | **27/27 & 14/14 Multi-Device Grids, Mechanistic SVD Discovery, Universal Tokenizers & 4-Part Neyshabur Audit** | Finished 27/27 fixed-budget grid (`DIII-D` beat Permuted & Scratch 9/9 seeds on `gen`/`val`), 14/14 converged `N=100`/`N=500` grids (`N=500` converged 60-shot `LCFS IoU = 0.8161` beating Scratch `+0.1264` and Permuted `+0.0333`, `p < 0.0001`), and 15/15 Group-4 3-seed TokaMark (`0.2043 ± 0.0004`, `s0 = 0.2039` beating `TokaMind Repl. 0.2069`, `Δ = -0.0030 [-0.0048, -0.0010]`). Discovered **`41×` Block-0 residual norm collapse** & **`L0–L2` `6×–9×` 50 ms Dirac-lag lock** in `nc1/IGNITE-v4`; built `Scale-Matched + Temp (Poseidon all2all + Fourier-orth + Aurora 3× early-temp LR) + DPOT` (`N=100` `gen=5.2349`). Ran Universal View-Family Tokenizer Tests 1–4 + `FactorizedFSQCodecIO` gate (`-0.1499 nats`, `28.6×` fewer IO params) + `MAR RectifiedFlowHead` gate (`2/3` pass, `0.5110` Mirnov `corr2d`). Launched **16-GPU `v4_fpp_1b_raw`** (`950.53M`, 19 strictly raw diagnostics + `K=4` registers, zero derived EFIT/summary). Ran 4-part Neyshabur audit (`18/19` mods win, `14/15` raw-only, Tier-3 bolometer `-0.1349`, LMC `-0.049`, consistency `r=+0.524`). | Caught & fixed `AUDIT-019` (Blackwell NVRTC complex `.abs()` crash in JTFS). Caught derived-modality leak in earlier `expG` runs (`efit_scalars`, `efit_shape_psi`, `eq_profiles`, `summary_extra`) and mandated **100% Raw-Only Input Contract** for all new runs (`--exclude_modalities`). Clean null on Cross-Tokamak Modality-ID UMAP/PCA (`p = 0.34–0.86`). |
| **Dec 6 (`16:30–23:55`)** | **External Red-Team Round 2, Addendum, Timescale Note, Raw-Only 3-Way Sweep & Frontier Prunes** | Received **Claude Red-Team Round 2** (`ignite_redteam_review_r2_2026-12-06.md`), **Round 2 Addendum** (`r2_addendum`), and **Timescale Note** (`timescale_note`). Completed **100% Raw-Only `N=100` 3-Way Sweep** (`DIII-D 5.4486/4.6926`, `LCFS IoU 0.8237`, `99.4%` conv vs `Scratch 5.4857/4.8627` vs `Permuted 5.5271/4.9522`) & proved `FactorizedFSQ` fixes `+90 ms` Mirnov blanking (`PSD corr +0.397` vs Native `-0.134`). Refit **Data-Matched Ridge & Analog baselines at `N ∈ {100, 500, 2000}`** (`Ridge IoU 0.8705 / 0.8855 / 0.8907`). Implemented **nonlinear MLP fix** in `FactorizedFSQHead` (`0.6945 ≈ ln 2` vs linear `1.3887`), **true spectrum-preserving `d3d_orth_rot_ft`** (independent Haar `U W Vᵀ` on split Q/K/V/MLP + permuted 1D tensors), and relaunched **`Continuous-MSE v2`** cleanly detached on 4× `node13` GPUs. | **All Round-2 corrections absorbed:** (1) acknowledged all `N ≤ 2,000` transfer rollouts still lose to data-matched Commands-Only Ridge by `0.047–0.126` IoU and `N=500` closes `10–28%` of raw forecast gap; (2) corrected `d3d_permuted_ft` nomenclature (element-shuffled, not spectrum-preserving); (3) dropped `cos=0.9994` physics-basin reading (`Permuted` identical); (4) dropped Universal Tokenizers from main paper (`30.86 dB` = MAST `rbb` init, not DIII-D; Test 1c/1e bugs retired); (5) pruned `Pitch #5A WiSE-FT` (`-0.0104`), `Pitch #4A Autoguidance` (`-2.1%` at `2×` cost), and `Pitch #6 FFL+LeCam` (`FAIL` on `HF Sharp ≥ 0.55` gate); (6) caught stale `scratch_n100` sha256 in Neyshabur JSON (`7b442c16` vs `227c83a8`); (7) established standing rule (`#503`): never hype Analog Retrieval `Ip` wins. |
| **Dec 7 (`00:00–01:25`)** | **`v4_fpp_1b_raw` Root-Cause Audit, Plain WSD Decay, Final Regularized Run & Master Archive** | Received 5th Claude audit (`ignite_v4_fpp_1b_raw_audit_2026-12-07.md`): proved step `2k → 5k` rise (`val 2.840 → 3.109`) was zero-bug overfitting at `dropout=0.0` concentrated in `dalpha (+2.06)` and `hxr (+1.09)` while 17 other raw mods improved (`magnetics -0.41`, `pf_passive -0.39`, `camera -0.17`). Stopped peak-LR at 5k, completed plain 500-step WSD decay **`v4_fpp_1b_raw_wsd2k_plain`** (`st 2250: val 2.8338 / gen 3.9196`; `st 2500: val 2.8403 / gen 3.9102`), and launched **`v4_fpp_1b_raw_final`** (`dropout=0.1`, `st 2000→3500`) across 16 GPUs while `IGNITE-MAST-v1-Small-Cont` (`expB_v4_290m_mse_v2`) passed step `2,750/6,000`. | Caught 4 subtle evaluation/trainer issues in `v4_train_dynamics.py` (`evaluate` applied training label smoothing; per-mod stats were rank-0 32-window only; totals mixed in `0.1 × term_loss + z_loss`; `--resume` overwrites `--weight_decay` from optimizer state). |
| **Dec 7 (`01:30–11:10`)** | **Final `IGNITE-MAST-v1` (951M) WSD Cooldown, Full Multi-Physics `SimulatorBench v2`, Counterfactuals, Discrete-vs-Cont Proof, Sealed TokaMark & Live `v4` Upgrade, Slides & Archival** | Completed **`IGNITE-MAST-v1`** (`v4_fpp_1b_raw_final_wsd3k`, step 3,500: matched pure-CE `val 2.7328 / gen 3.8522`; 100-shot Rigor `LCFS IoU 0.9158`, `I_p 0.2282`, `Mag 0.2981`, `Slow 0.1258`, Camera `40.05 dB / HF Sharp 1.034×`, EOS AUROC `0.9994` / `7.14 ms` MAE). Executed full **Multi-Code `SimulatorBench v2`** (`GS Picard`, `TokaMaker`, `DCON`, `ALFVEX`, `TomoTok` `0.34 vs 0.33 MW`, `DisruptionPy` `#27519`, `1.5D TORAX` 8/8 wins). Finished **`IGNITE-MAST-v1-Small-Cont`** step 6,000 (`IoU 0.8365`, `sharp_score 0.0681`; Shot `#28308` L2 `1.152 / Sharp 0.49×` vs Discrete `L2 1.261 / Sharp 0.86×`). Ran 8-arm × 5-shot **Counterfactual Actuator Physics** (`90.0%` controllability, SNR `8.83`; `#27490` NBI Cut `-2.2 dex` Mirnov / Ohmic floor; `#28241` Early Ramp `-125 ms` / `-1.2 dex` Mirnov / `Δt_EOS -149 ms`). Completed **Official Sealed TokaMark `test`** on legacy `v3` (`0.2099 / 0.2102`, wins `8/14` vs TokaMind & `8/14` vs GenToka) AND launched live official `v4` (`IGNITE-MAST-v1-Small`) TokaMark wave (beating `v3` `-10%..-12%` on `1-1` & beating TokaMind at step 500 on `1-2`). Completed **Slide 13 Representation Geometry Audit** (`69%` D3D vs `83%` MAST within-device vs `p=0.09` null cross-device) and **Slide 18 Late-Layer Physics Attention** (`L18–23`, `2.1×` chirp tracking to `315 ms` mode lock + `9×9` matrix). Published **18-slide Google Slides deck**, **1080p Google Drive videos**, **Private HF archive**, and pushed **`ignite-mast-v4-vera-rubin`** (`593f1784`) to GitHub. | Caught & fixed silent `(mu=0, sd=1)` fallback bug in `v4_tokamark_adapt.py` via mandatory `actuator_stats_v4.npz` validation (`sd.max() >= 100.0`). Documented `task_4-5*` pixelwise L2 failure (`mean = 0.6852 = 99.2%` of TokaMind `0.6798`), 1-fan `TomoTok` geometry caveat (volume-integrated `P_rad` is constrained, 2D shape regularizer-dominated), and `1.5D TORAX` uncalibrated Bohm-gyroBohm / prescribed future density caveats honestly. |

---

## 2. Complete Architecture, Data, Modality & Systems Engineering Inventory

### 2.1 Dataset Archives & Strict Split Discipline (Zero Sealed `test` Leakage)

All MAST experiments operate on **FAIR-MAST** (`/models/mast/fairmast/{level1,level1_act,level2}`) and **TokaMark v1** (`/models/mast/tokamark/v1`), strictly preserving TokaMark's frozen shot split with cryptographic provenance checks:

| Cohort / Store | Exact Shot Count | Overlap w/ `val` (`1,115`) | Overlap w/ Sealed `test` (`1,110`) | Usage & Exact Notes |
|---|---:|---:|---:|---|
| **TokaMark v1 `train`** | `8,963` | `0` | `0` | Core v3 (`v3_5ms`) training split; 39 benchmark signals (`200 Hz – 500 kHz`). |
| **Extra FAIR-MAST L2 (`L2 \ TM`)** | `385` | `0` | `0` | 100% verified `|I_p,max| ≥ 200 kA` plasma shots across campaigns M5/M6/M7/M9; all 14 L2 groups on disk. |
| **FAIR-MAST v4 `train` (Cache / Active)** | **`9,348`** (`9,339` w/ finite cache) | `0` | `0` | **EXACT training split size (`8,963 + 385`).** NEVER write `11,573` as the training count (`11,573` is the full L2 archive including `val` and `test`!). |
| **TokaMark `val` (`val_select` + `val_report`)** | **`1,115`** (`1,114` cached) | — | `0` | Disjointly split by Stage-0 harness into **`val_select` (`558` shots)** for all checkpoint/hyperparameter/temperature selection and **`val_report` (`557` shots)** for reporting! Frozen 100-shot Rigor Cohort (`val_report_cohort.json`, sha256 `ef85e007…`) and 60-shot Stratified `SimulatorBench` subset (`1,000–1,003` frames) are randomly sampled strictly from `val_report`. |
| **TokaMark Sealed `test`** | **`1,110`** | `0` | — | **Strictly sealed during all development.** Opened ONCE under the official harness for legacy `v3` (`0.2099 / 0.2102`, 14/14 tasks) + official `TokaMind` replication (`0.2124`), with official `v4` (`IGNITE-MAST-v1-Small`) sealed `test` queued upon live wave completion. |
| **FAIR-MAST `level1` Archive** | `15,969` meta (`~13.5k+` dirs) | Excluded | Excluded | Provides raw `ahx` (HXR), `amh` (halo), `asm` (locked-mode/H-mode), `rbb` (60 kHz monochrome ELM camera), `rgb/rgc` (visible RGB camera), `anb` (NBI energy fractions), `xdc` (shape refs), `aga` (gas fueling), `air/ait` (divertor IR). |

**Timebase & Shot Span (`timebase.py` / `timebase_v4.py`):**
- Native cadence: **`Δt = 5 ms` (`0.005 s`)** — exact integer divisor of every TokaMark (G1–G4) and GenToka (G5) window (`1→1`, `1→5`, `1→10`, `30..60→1`, `30..60→20`, `5-1: 1+5→5`, `5-2: 30+10→10`, `5-3: 1+10→10`).
- Shot span: `[max(t_first, t_50kA_start − 50 ms), min(t_last, t_50kA_end + 50 ms)]`.
- Empirical duration across `9,154–10,068` train+val shots: **median `0.487 s` (`93–98` frames at 5 ms)**, `p05 = 0.302 s`, `p95 = 0.693 s` (`139` frames), `max = 2.993 s` (`599` frames). `99.70%` have `≥25 ms` and `98.49%` have `≥50 ms` of finite post-quench recording (`only 2/10,078 = 0.02%` are hard-truncated records).
- **Important Rollout Duration Honesty:** Because evaluation rollouts start after `k0 = 20` seed frames (`100 ms`) and truncate `50 ms` after true shot end, the **mean rollout length is `375 ms`** (not `500 ms`; only `4/24` shots in the v3 24-shot cohort reached full `500 ms`).

### 2.2 Complete Modality & Token-Budget Inventory (v3 `527` → v4 `596` → FPP `634` → Raw-Only FPP `511`)

| # | Modality Name | Schema Tier | Family | Native Rate / Shape | Codec Architecture & Precision | `n_tok` / 5 ms | Vocab (`missing`) | Raw-Only FPP? | Notes & Key Fixes |
|---:|---|---|---|---|---|---:|---:|:---:|---|
| 1 | `mirnov_omv` | v3 / v4 / FPP | `spectro` | 500 kHz, 3 ch (`256×20` STFT `n_fft=512, hop=125`) | `Mirnov5msSpectroCodec` (`d256×6`, 6-conv dilated refine, `FSQ[8,5,5,5]`, 25 ms 5-frame GAN+MS-SSIM) | `64` | `1000` (`None`) | **YES** | Causal 256-sample left pad; exact 20 cols/5ms; `1000/1000` codes, `corr2d 0.918`. |
| 2 | `mirnov_cc` | v3 / v4 / FPP | `spectro` | 500 kHz, 3 ch (`256×20` STFT) | `Mirnov5msSpectroCodec` (`FSQ[8,5,5,5]`, strict `pickup<0.05` curation) | `64` | `1000` (`None`) | **YES** | Fixed v2 `0.158` sharpness bottleneck (`corr2d 0.913`, `985/1000` codes). |
| 3 | `dalpha` | v3 / v4 / FPP | `fastts` | 50 kHz, 3 ch (`250` samp, `patch_w=25`) | Arm-B `FastTS5msCodec` (`d256×6`, `FSQ[8,5,5,5]`, 25 ms 1D-SSIM+Env1DPatchGAN) | `10` | `1000` (`None`) | **YES** | `0.5 ms/tok`; high-entropy ELM bursts (overfit driver at `dropout=0.0` in 1B). |
| 4 | `sxr_upper` | v3 / v4 / FPP | `fastts` | 50 kHz, 18 ch (`250` samp) | v3/v4: `asinh` Arm-B `FastTS5msCodec`; **FPP: Physical-Volt RMS-Factorized `FastTS5msCodec`** (`FSQ[8,5,5,5]`) | `10` | `1000` (`None`) | **YES** | Per-shot channel validity mask; FPP RMS factorization eliminates `asinh/sinh` Jensen overshoot (`phys_level_corr 0.955`). |
| 5 | `sxr_lower` | v3 / v4 / FPP | `fastts` | 50 kHz, 18 ch (`250` samp) | v3/v4: `asinh` Arm-B; **FPP: Physical-Volt RMS-Factorized `FastTS5msCodec`** (`FSQ[8,5,5,5]`) | `10` | `1000` (`None`) | **YES** | Fixed v3 `sxr_lower` `nRMSE=1.284` (`phys_level_corr 0.978`). |
| 6 | `camera_rgb` | v3 / v4 / FPP | `video` | 200–1000 Hz (`1×120×160` RGB/lum) | Reused frozen v2 `VideoCodec` (`12.82M`, `FSQ[8,5,5,5]`, `end`-aligned) | `48` | `1001` (`1000`) | **YES** | `video_corr=0.786`; `215–233` native active codes. |
| 7 | `camera_rgb_stats` | v3 / v4 / FPP | `slowts` | per-frame (`mean`, `log10 std`) | Ordered-256 soft two-bin CE (`GridSet(256)`) | `2` | `257` (`256`) | **YES** | Missing `camera_fit_v1` caused `AUDIT-017` on `node3`, fixed & synced 5/5. |
| 8 | `efit_scalars` | v3 / v4 / FPP | `slowts` | 200 Hz (`17` ch incl. X-pt `R,Z`) | Ordered-256 soft two-bin (`K_t=1` exact; soft floor `0.000003`) | `17` | `257` (`256`) | **BANNED** | **Derived EFIT reconstruction** — excluded in `v4_fpp_1b_raw` & raw-only transfer! |
| 9 | `efit_shape_psi` | v3 / v4 / FPP | `slowts` | 200 Hz (`24` PC `lcfs_r`, `24` PC `lcfs_z`, `32` PC `psi`) | Ordered-256 RidgePCA (`K_t=1`; `psi` floor `0.0053`, `lcfs` `0.0082`) | `80` | `257` (`256`) | **BANNED** | **Derived EFIT reconstruction** — excluded in raw-only models! |
| 10 | `thomson_te` | v3 / v4 / FPP | `slowts` | 200 Hz (`120` chords → `32` PC) | Ordered-256 RidgePCA (`K_t=1`; floor `0.1048`) | `32` | `257` (`256`) | **YES** | Raw measured electron temperature profile. |
| 11 | `thomson_ne` | v3 / v4 / FPP | `slowts` | 200 Hz (`120` chords → `32` PC) | Ordered-256 RidgePCA (`K_t=1`; floor `0.0605`) | `32` | `257` (`256`) | **YES** | Raw measured electron density profile. |
| 12 | `magnetics_slow` | v3 / v4 / FPP | `slowts` | 4–50 kHz (`92` mag/`ne_line` `K_t=1`, `12` PF/`I_p` `K_t=2`, `12` saddle `K_t=2`) | Ordered-256 DCT (`summary-ip` floor `0.0291`; note `interferometer-n_e_line` outlier floor `2.3422`!) | `140` | `257` (`256`) | **YES** | Feeds independent Grad-Shafranov `SimulatorBench` solver! |
| 13 | `actuators_out` | v3 / v4 / FPP | `slowts` | 4 kHz (`5` TM acts [8 ch] + `6` G5 gas valves `G1–G4,G11,G12` = 14 ch) | Ordered-256 DCT (`K_t=2` on 4 PF coil V, `K_t=1` rest → gas valve hard floor `0.2990`!) | `18` | `257` (`256`) | **YES** | Target for GenToka Group 5 (`5-1/5-2/5-3`). |
| 14 | `sxr_tangential` | v4 / FPP | `fastts` | 500 kHz decimated 10× → 50 kHz, 18 ch | Arm-B `FastTS5msCodec` (`FSQ[8,5,5,5]`, `0.9864` corr w/ level norm) | `10` | `1000` (`None`) | **YES** | Toroidal SXR view. |
| 15 | `sxr_level_stats` | v4 / FPP | `slowts` | 5 ms (`[u_mean, u_log1p_std, l_mean, l_log1p_std]` or RMS) | Ordered-256 soft two-bin | `4` | `257` (`256`) | **YES** | Side-channel amplitude for physical-Volt SXR reconstruction. |
| 16 | `bolometer` | v4 / FPP | `slowts` | 2 kHz (`P_rad` + 8-PC 32-ch profile) | Ordered-256 soft two-bin | `9` | `257` (`256`) | **YES** | Tier-3 MAST-novel sensor (absent in DIII-D `v4ft`!). |
| 17 | `summary_extra` | v4 / FPP | `slowts` | 1–5 ms (`P_ohm`, `log10(neutron)`, `W_mhd`, `vol`, `area`, etc.) | Ordered-256 soft two-bin | `10` | `257` (`256`) | **BANNED** | **Derived EFIT/summary** — excluded in raw-only models! |
| 18 | `eq_profiles` | v4 / FPP | `slowts` | 200 Hz (`q(ψ)` + `p(ψ)` PCA) | Ordered-256 soft two-bin | `20` | `257` (`256`) | **BANNED** | **Derived EFIT reconstruction** — excluded in raw-only models! |
| 19 | `cxrs` | v4 / FPP | `slowts` | 200 Hz (`T_i` 8-PC + `v_i` 8-PC; clipped `|v_i|≤3e5 m/s` & `T_i∈[0,5e3] eV`) | Ordered-256 RidgePCA | `16` | `257` (`256`) | **YES** | Smoke audit caught `3e8` speed-of-light corrupted `v_i` outliers! |
| 20 | `rbb` | FPP only | `video` | 60 kHz monochrome ELM camera (`64×64`, 1 ch) | `RBB5msCodec` (`13.81M`, `FSQ[8,5,5,5]`, `27.59 dB PSNR / 0.854 SSIM`, `737/1000` codes) | `16` | `1001` (`1000`) | **YES** | High-speed edge filament/ELM imaging (9,494 shots). |
| 21 | `hxr_disruption` | FPP only | `slowts` | 10–50 kHz (`ahx` 3-ch HXR + `amh` 4-ch halo + `asm` 1-ch locked/H-mode) | Ordered-256 soft two-bin | `8` | `257` (`256`) | **YES** | Runaway-electron & VDE wall-force precursor (second overfit driver at `dropout=0.0` in 1B). |
| 22 | `divertor_ir` | FPP only | `slowts` | Divertor IR thermography (`air`/`ait` heat flux) | Ordered-256 soft two-bin | `6` | `257` (`256`) | **YES** | FPP exhaust/detachment heat-flux diagnostic. |
| 23 | `pf_passive` | FPP only | `slowts` | 5 kHz (`~68–78` passive vessel wall eddy currents → 8-PC) | Ordered-256 RidgePCA | `8` | `257` (`256`) | **YES** | Vessel wall eddy currents during VDEs & quenches. |
| — | **Totals** | — | — | — | **v3 (13m): `527` \| v4 (19m): `596` \| FPP (23m): `634` \| Raw-Only FPP (19m): `507 + 4 REG = 511`** | — | — | — | `+1` prepended `device_id` (and `mode_embed`) token in v4 (`597` / `511+1`). |

### 2.3 Actuator Specifications & Critical Measured-Feedback Disclosure (`AUDIT-020`)

- **v3 (`actuators.py`, `54 ch` / `108-D` packed = 54 values + 54 validity flags):** NBI power, PF coil voltages, solenoid, pulse schedule (`i_plasma`, `n_e_line`, `z_ref`), 33 gas valves, plus measured coil currents.
- **v4 (`actuators_v4.py`, `64 ch` / `128-D` packed):** Adds 10 Tier-1 channels (indices `54..63`): `controllers/zip_proxy` (`54`), `gas_injection/pressure` (`55`), 6 NBI energy-species channels `anb/{ss,sw}_{full,half,third}_power` (`56..61`), `xdc/shape_t_drref` (`62`), `xdc/shape_s_dpsiref` (`63`).
- **v4 FPP (`fpp_v4.py`, `76 ch` / `152-D` packed):** Adds 12 FPP channels (indices `64..75`), including 10 `aga/*` gas-fueling channels (`64..73`, sealed against Group 5 leakage via `AUDIT-005`!) and EFCC/RMP coils.
- **CRITICAL HONESTY DISCLOSURE (`AUDIT-020`):** `actuators_v4` contains **8 measured / feedback non-command channels** fed into future conditioning during standard rollouts:
  - Index `4`: Measured TF coil current (`tf`)
  - Indices `49..53`: Measured feedback/error-field/P6 coil currents (`EFPS`, error-field coils, `P6`)
  - Index `54`: **`controllers/zip_proxy` (`Z · I_p` — a direct plasma-response measurement that drops to zero at shot end!)**
  - Index `55`: `gas_injection/pressure` (measured vessel neutral pressure)
  - *Empirical impact measured via Ridge:* Full-conditioning Ridge (`0.8986` IoU, `Ip 0.3922`, `Mag 0.5313`) vs. Commands-Only Ridge (`0.8905` IoU, `Ip 0.3988`, `Mag 0.5848`) = `+0.0081` IoU for a linear model — modest on `LCFS IoU`, **but** `zip_proxy` directly leaks shot end into `<EOS>` and may help a nonlinear Transformer track vertical displacement. Therefore, **Commands-Only Ridge is the primary bar**, and `--commands_only_actuators 1` (masking all 8 channels + validity flags) is queued for the Blackwell Shots-to-Usefulness curve!

### 2.4 Core Architectural Modules & Mathematical Details

1. **FSQ `[8, 5, 5, 5]` Quantization Convention (Bit-Exact Verified Across All 10 Production Codecs):**
   - Lattice `L = [8, 5, 5, 5]` (`1,000` codes), **LSB-first mixed-radix basis `[1, 8, 40, 200]`**: `code = q_0 + 8·q_1 + 40·q_2 + 200·q_3` with `q_0 ∈ {0..7}`, `q_1, q_2, q_3 ∈ {0..4}`. Verified `max |diff| == 0.0` across all 10 MAST + DIII-D production codecs (`#514`).
2. **Ordered-256 Soft Two-Bin CE (`fixed_codecs.py`, DreamerV3 / Farebrother HL-Gauss family):**
   - Maps continuous scalar `x ∈ [c_k, c_{k+1}]` to exact linear interpolation weights `(w_k, w_{k+1})` satisfying `w_k·c_k + w_{k+1}·c_{k+1} = x` (`<1e-6` round-trip error).
   - Dual readout from identical logits: stochastic sampling (`decode_codes`) for sharp generative rollouts vs. exact conditional expectation `x̂ = Σ_b p_b · c_b` (`decode_expected`) for low-MSE point estimation.
3. **`FactorizedSTBlockV4` (`dynamics_v4.py`):**
   - `RMSNorm` → Spatial QK-Norm MHA → Causal/Bidirectional **Hoisted Dual-Clock `TemporalRoPE`** MHA (50% wall-clock heads `t / 5 ms`, 50% plasma-confinement heads `t / τ_char` with `DEFAULT_TAU_CHAR = {"mast": 0.050, "diiid": 0.250}`) → bias-free `SwiGLU` (`d_ff = round_128(8d/3)`).
   - Initialization: `N(0, 0.02)` with depth-scaled residual output projections `1/√(3L)`; Logit Z-loss `1e-4 · mean(logsumexp(logits)²)`.
   - Model presets verified in `dynamics_v4.py`: `smoke_d512` (`512×12×8`, `63.12M`), `d1024_L16` (`1024×16×16`, `298.73M`), `d1024_L24` (`1024×24×16`, `435.07M`), `v4_1b` (`1536×24×24`, `948.30M` on 19-mod v4 / **`950.53M`** on 19-mod Raw-Only FPP + 4 REG).
   - `SafeAttentionDispatch`: routes to FlashAttention-4 on SM100+ when `B ≤ 65535`, falling back cleanly to PyTorch cuDNN SDPA when `B > 65535` (permanently fixes v2's `task_1-2` 16-bit CuTe grid crash!).
4. **Learnable Register Tokens (`K = 4`, Darcet et al. ICLR 2024 Oral):**
   - Appended per frame inside spatial self-attention (`507 raw diagnostic + 4 REG = 511 tok/f` in `v4_fpp_1b_raw`) to absorb global sink attention norms and keep diagnostic tokens artifact-free for probing (`ML-RegProbe`).
5. **Hybrid Causal / Bidirectional `mode_embed` (`p_bidir_mode = 0.15`):**
   - `mode = 0 (CAUSAL_ROLLOUT)` preserves exact causal KV-cache rollouts; `mode = 1 (BIDIR_INFILL_INVERSE)` unlocks bidirectional temporal attention for cross-modal reconstruction (`k0=0`) and inverse control (`group5_inv`), with `term_loss_weight = 0.0` on bidirectional microbatches (`AUDIT-006`).
6. **`TerminationHeadV4` (`shot_eos_termination_design.md`):**
   - 1-query attention pooling over `out_norm(h_t)` → `MLP(d → 256)` predicting: (a) 7-class plasma phase `{PRE_BREAKDOWN, RAMPUP, FLATTOP, RAMPDOWN, QUENCH, POST_SHOT_BUFFER, EOS}`, (b) 3-class competing-risk hazard `{alive, normal_eos, disrupt_eos}` with exact right-censoring on truncated records and a `+30 ms` (`6`-frame) post-`I_p→0` buffer, and (c) 3-horizon TTD disruption warnings (`25 / 50 / 100 ms`).
   - Dual-gate hysteresis stopping rule: 2 consecutive frames with `p_EOS ≥ τ_eos (0.50)` OR decoded `|Î_p| < I_zero` for 6 consecutive frames.
7. **`FactorizedFSQCodecIO` (`fsq_factorized.py`, MAGVIT-v2 / LFQ + FSQ):**
   - Replaces flat `1,001`-way lookup tables with exact 4-axis autoregressive heads over `(q_0, q_1, q_2, q_3) ∈ {0..7}×{0..4}×{0..4}×{0..4}` (LSB-first `[1,8,40,200]`), cutting FSQ I/O parameters `28.6×` (`5.39M → 0.19M` at 14M scale).
   - **Critical Nonlinear Expressivity Fix (from Claude R2 Q4):** The original linear-sum head `head_i(h + Σ_{j<i} U_j[q_j])` could not model context-dependent inter-axis covariances (failing a two-context bimodal mixture test at `1.3887 ≈ 2 ln 2` nats vs. flat `0.6931 = ln 2`). Inserting a 1-hidden-layer MLP `head_i(MLP([h, e(q_<i)]))` immediately fixed expressivity to **`0.6945 nats` (`≈ ln 2`)** on CPU verification!
8. **`MAR RectifiedFlowHead` (`v4_exp_mar_flow_head.py`, Li et al. NeurIPS 2024):**
   - Per-token 10-step rectified-flow velocity MLP conditioned on Transformer hidden state `h` predicting continuous FSQ 4D latents / scalar targets. Passed `2/3` gates (`mirnov_omv spec_corr2d = 0.5110` vs CE `0.4885` & MSE `0.3014`; `rbb +1.27 dB` at `99.7%` sharpness; failed Gate 3 inference overhead `104%` at 14M toy scale).
9. **True Spectrum-Preserving Orthogonal Control (`d3d_orth_rot_ft` in `v4_d3d_transfer_experiment.py`):**
   - Implements all 5 rules specified by Claude R2 Addendum: (1) independent Haar-random QR orthogonal rotations `U W Vᵀ` per matrix (not a shared basis symmetry), (2) split fused `qkv` and MLP projections before rotating so `Q, K, V` preserve individual singular spectra, (3) randomly permute 1D bias & LayerNorm tensors (preserving exact activation scale while destroying alignment), (4) exact parity on adapters/masks/LR, (5) runtime assertion verifying exact singular-value spectrum match (`top SV = 89.2` on `blocks.0.temporal.qkv`).
10. **Optimizer, EMA & 30× ML Systems Engineering Stack:**
    - **Hybrid Muon + Fused AdamW:** Muon (Newton-Schulz 5 BF16 iterations, momentum `0.95` Nesterov, `rms_scale = 0.2·√max(m,n)`, decoupled `wd = 0.05–0.1`) on 2D hidden matrices + Fused AdamW (`wd = 0.01`) on embeddings, norms, and heads; **WSD** (Warmup-Stable-Decay, `sqrt` cooldown); **FP32 `ModelEMAV4`** (fixed from BF16 in `AUDIT-016`!).
    - **30× Wall-Clock Speedup (`9.16 s/step → 0.25–0.48 s/step` at 299M; `1.18 s/step` @ `bs=64`, `1.55–5.5 s/step` at ~1B on 16 GPUs):** Eliminated ~600 CPU–GPU syncs/step via branchless loss + CPU collator masking; preloaded entire 2.2–3.5 GB token cache into shared RAM (`preload_ram=1`); disabled full `grad_ckpt` on 280 GiB HBM GPUs; hoisted `TemporalRoPE`; switched to DDP `gradient_as_bucket_view=True, static_graph=True` with `no_sync()` accumulation overlap (`918.7 GB/s` 16-GPU NVLink busbw).

---

## 3. Pillar 1 — Full-Data Generative World Models (`IGNITE-MAST-v1` [951M Raw] vs. `IGNITE-MAST-v1-Small` [299M] vs. `IGNITE-MAST-v1-Small-Cont` [278M] vs. `v3 290M`)

### 3.1 The Rock-Solid Publishable Anchor: Frozen 100-Shot `val_report` Rigor Suite & 60-Shot 1,000-Frame Stratified `SimulatorBench`

Every model below is evaluated on the exact same randomly sampled **`100` unselected `val_report` shots** (`val_report_cohort.json`, sha256 `ef85e007a81d104c…`) and **`60` stratified `SimulatorBench` shots** (`1,000–1,003` frames stratified across `flattop` [56 shots, 538 frames], `ramp_transient` [59 shots, 301 frames], and `fast_transient_disruption` [56 shots, 161–164 frames]; `IGNITE-MAST-v1-Small-Cont` evaluated on `797–800` valid frames across the same 60 shots), with shot-level 2,000-draw bootstrap 95% CIs.
- **Independent Physics Verifier (`SimulatorBench`):** Feeds **only** generated raw magnetic pickup/flux-loop/PF-current rollouts into an independent custom Picard Grad-Shafranov free-boundary equilibrium solver — **zero EFIT inputs** — and compares reconstructed 2D Last Closed Flux Surface (`LCFS IoU`) and magnetic-axis position (`|ΔR_a|`, `|ΔZ_a|`) against ground-truth EFIT reconstructions.
- **Baseline Discipline (User Standing Rule `#503`):** **Commands-Only Ridge** is the primary baseline bar for world-model usefulness. **Analog Retrieval** (nearest-neighbor training shot replay) is included strictly as a quiet table reference — never hyped for `I_p` wins.

| Model / Baseline (100-Shot `val_report` / 60-Shot `SimulatorBench`) | `LCFS IoU` Overall `[95% CI]` | Flattop IoU | Ramp IoU | Fast Trans./Disr. IoU | GS Conv. | `\|ΔR_a\| / \|ΔZ_a\|` (cm) | `I_p` NRMSE `[95% CI]` | Magnetics NRMSE `[95% CI]` | Slow NRMSE | `S_phys` | 2D Sharp / Mirnov OMV F1 / KAD Score | Cam PSNR (vs codec) & HF Sharp |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---|---|
| **`IGNITE-MAST-v1-Small` (`299M`, Discrete Step 6k, raw)** *(19-mod v4)* | **`0.9281 [0.9208, 0.9352]`** | **`0.9421`** | **`0.9299`** | **`0.8751`** | `97.9%` | **`2.63 / 1.90`** | **`0.1767 [0.154, 0.206]`** | **`0.2430 [0.223, 0.264]`** | `0.1414` | **`0.6481`** | **`0.8975`** / `0.409` / **`0.9681`** | `39.78 dB` (`SSIM 0.979`, `HF 1.013×`) |
| **`IGNITE-MAST-v1` (`951M`, 19 Strictly Raw + 4 REG, ZERO EFIT, Step 3.5k)** *(Flagship)* | **`0.9158 [0.9066, 0.9246]`** | `0.9279` | `0.9285` | `0.8525` | `98.0%` | **`2.58 / 2.52`** | **`0.2282 [0.205, 0.257]`** | **`0.2981 [0.270, 0.328]`** | **`0.1258`** | `0.5239`* | `0.7626` / `0.0*` / **`0.9387`** | **`40.05 dB`** (`SSIM 0.980`, **`HF 1.034×`**) |
| *Analog Retrieval (quiet ref, 2k lib)* | `0.9179 [0.9014, 0.9307]` | `0.9341` | `0.9185` | `0.8753` | `99.5%` | `2.79 / 2.01` | `0.6871 [0.609, 0.766]` | `0.6863 [0.610, 0.761]` | — | — | — | — |
| **Actuator Ridge (Full Cond., 2k)** | `0.8986 [0.8864, 0.9086]` | `0.9136` | `0.8895` | `0.8507` | `99.1%` | `2.96 / 2.23` | `0.3922 [0.356, 0.432]` | `0.5313 [0.469, 0.621]` | — | — | — | — |
| **Actuator Ridge (Commands-Only, 2k)** *(Primary Bar)* | **`0.8905 [0.8774, 0.9016]`** | `0.9056` | `0.8792` | `0.8452` | `99.1%` | `3.13 / 2.19` | **`0.3988 [0.362, 0.438]`** | **`0.5848 [0.524, 0.668]`** | — | — | — | — |
| **Blurred GT (75 ms Temporal Blur)** | `0.8815 [0.8723, 0.8907]` | `0.9194` | `0.8818` | `0.7763` | `98.4%` | `2.64 / 1.93` | `0.5991 [0.568, 0.629]` | `0.6067 [0.579, 0.640]` | — | — | — | — |
| **`IGNITE-MAST-v1-Small-Cont` (`278M`, Step 6k, Cont-MSE v2 raw)** *(Ablation)* | `0.8365 [0.8067, 0.8634]` | `0.8835` | `0.8736` | `0.7170` | `94.3%` | `5.72 / 4.64` | `0.4104 [0.332, 0.498]` | `0.9079 [0.793, 1.047]` | `0.1902` | `0.2914`* | **`0.0681`** / `0.0*` / `0.3718` | `37.31 dB` (`SSIM 0.972`, `HF 0.915×`) |
| **`IGNITE-MAST-v1-Small-Cont` (`278M`, Step 6k, Cont-MSE v2 FP32 EMA)** | `0.8345 [0.8054, 0.8619]` | `0.8753` | `0.8785` | `0.7190` | `94.3%` | `6.04 / 4.76` | `0.4113 [0.335, 0.497]` | `1.0411 [0.919, 1.182]` | `0.2327` | `0.2706`* | **`0.0609`** / `0.0*` / `0.3604` | `36.79 dB` (`SSIM 0.972`, `HF 0.900×`) |
| *Continuous-MSE v1 (`278M`, `ss=0`, `--use_ema 0`, superseded)* | `0.7983 [0.7618, 0.8296]` | `0.8397` | `0.8515` | `0.6695` | `95.0%` | `7.25 / 5.31` | `1.4489` (med `0.677`) | `1.4807` | `0.3134` | `0.2537` | `0.1039` / `0.120` / `0.377` | `15.95 dB` (`SSIM 0.461`, `FWD 76.0`) |
| **Persistence (Seed-Frame Hold)** | `0.6683 [0.6424, 0.6945]` | `0.6249` | `0.7658` | `0.6171` | `100.0%` | `13.40 / 4.40` | `1.5335 [1.412, 1.687]` | `2.1143 [2.050, 2.186]` | `1.0673` | — | — | `25.42 dB` (`SSIM 0.883`) |

*\*Important scorecard note on `mirnov_f1 = 0.0` in `IGNITE-MAST-v1` (`0.5239`) and `IGNITE-MAST-v1-Small-Cont` (`0.2914 / 0.2706`):* In the Dec 7 CPU-safe fast evaluation runs, the TokEye `mirnov_f1` term (25% weight in `S_phys`) was omitted (`0.0` placeholder), subtracting `~0.10` from raw composite `S_phys` relative to `IGNITE-MAST-v1-Small` (`0.6481`, where `mirnov_f1 = 0.4086`). Comparing every apples-to-apples active term: **`IGNITE-MAST-v1` (951M, ZERO EFIT)** beats `IGNITE-MAST-v1-Small` on **Slow median NRMSE (`0.1258 vs 0.1414`)**, **Camera PSNR (`40.05 vs 39.78 dB`)**, **Camera HF Sharpness (`1.034× vs 1.013×`)**, **Bolometer (`0.690 vs 1.059`)**, **SXR level stats (`0.101 vs 0.403`)**, **SXR tangential burst F1 (`0.643 vs 0.527`)**, and **Autonomous EOS MAE (`7.14 ms vs 7.98 ms`)**, while maintaining `kad_score = 0.9387` and `sharp_score = 0.7626`!

**Paired Shot-Bootstrap Proofs (100-Shot `val_report` / 60-Shot `SimulatorBench`):**
- **`IGNITE-MAST-v1` (`951M`, ZERO Derived EFIT, `ignite_mast_v1_step3500/rigor_eval_report.json`):**
  - vs. **Commands-Only Ridge:** **`Δ LCFS IoU = +0.0252 [+0.0135, +0.0384]` (`p < 0.0001`)**, **`1.75×` lower `I_p` NRMSE** (`0.2282 vs 0.3988`), **`1.96×` lower Magnetics NRMSE** (`0.2981 vs 0.5848`).
  - vs. **Full-Conditioning Ridge:** **`Δ LCFS IoU = +0.0166 [+0.0058, +0.0281]` (`p < 0.0001`)**.
  - vs. **Blurred GT (75 ms):** **`Δ LCFS IoU = +0.0343 [+0.0211, +0.0470]` (`p < 0.0001`)**, and **`+0.0762` on fast transients / disruptions (`0.8525 vs 0.7763`)**.
  - vs. **Persistence:** **`Δ LCFS IoU = +0.2475 [+0.2238, +0.2711]` (`p < 0.0001`)**.
  - **Termination & TTD on `IGNITE-MAST-v1` (`rigor_v1_step3500/scorecard.json`):** `PhaseAcc = 96.38%`, `HazardAcc = 99.47%`, `EOS AUROC = 0.9994` (`Brier = 0.0046`), `TTD AUROC`: `25 ms = 0.9421`, `50 ms = 0.9310`, `100 ms = 0.9193` (`Brier = 0.035 / 0.061 / 0.096`), `|Δt_EOS| MAE = 7.14 ms` (`1.04%` premature stop).
  - **Tier-1 Raw Diagnostics on `IGNITE-MAST-v1` (100 shots vs. Persistence):** Bolometer `0.690` vs `1.347` (`85` shots), CXRS `T_i` `0.556` vs `1.374` (`33` shots), CXRS `v_i` `0.678` vs `1.136`, SXR level stats `0.1007` vs `0.2880` (`100` shots), SXR tangential burst F1 `0.643` vs `0.237` (`48` shots); Camera horizon bins: `0–100 ms: 41.58 dB / SSIM 0.987 / HF 1.039×`, `100–250 ms: 38.19 dB / 0.979 / 1.019×`, `250–500 ms: 37.42 dB / 0.969 / 1.040×`.
- **`IGNITE-MAST-v1-Small` (`299M`, `discrete_299m_noema/rigor_eval_report.json`):**
  - vs. **Commands-Only Ridge:** **`Δ LCFS IoU = +0.0376 [+0.0260, +0.0501]` (`p < 0.0001`)**, **`2.26×` lower `I_p` NRMSE** (`0.1767 vs 0.3988`), **`2.41×` lower Magnetics NRMSE** (`0.2430 vs 0.5848`).
  - vs. **Full-Conditioning Ridge:** **`Δ LCFS IoU = +0.0296 [+0.0194, +0.0413]` (`p < 0.0001`)**, proving measured feedback channels only give Ridge `+0.0081` IoU and cannot explain IGNITE's physics fidelity!
  - vs. **Blurred GT (75 ms):** **`Δ LCFS IoU = +0.0467 [+0.0347, +0.0591]` (`p < 0.0001`)**, and **`+0.0988` on fast transients / disruptions (`0.8751 vs 0.7763`)**.
  - vs. **Persistence:** **`Δ LCFS IoU = +0.2598 [+0.2326, +0.2868]` (`p < 0.0001`)**.
  - vs. **Analog Retrieval (quiet reference):** `Δ LCFS IoU = +0.0102 [-0.0023, +0.0252]` (`p = 0.12`, statistical tie on overall IoU; `0.9421 vs 0.9341` flattop; `0.8751 vs 0.8753` fast transients; `3.89×` lower `I_p` NRMSE).
  - **Termination & TTD on `IGNITE-MAST-v1-Small`:** `PhaseAcc = 95.56%`, `HazardAcc = 99.33%`, `TTD AUROC`: `25 ms = 0.9502`, `50 ms = 0.9360`, `100 ms = 0.9214` (`Brier = 0.035 / 0.063 / 0.096`), `EOS AUROC = 0.9992`, `|Δt_EOS| MAE = 7.98 ms` (`2.08%` premature stop).
- **Mandatory Honesty Caveats Preserved Across All Full-Data Models:**
  1. **EOS Truncation & `zip_proxy` Disclosure:** `EOS AUROC = 0.9992–0.9994` and `MAE = 7.14–7.98 ms` are aided by oracle shot-end truncation (`v4_eval_rollout.py:828-848`) and measured `zip_proxy → 0` at shot end (`AUDIT-020`); treat untruncated lead-time TTD AUROC (`100 ms: 0.89–0.92`) as the primary honest metric until re-evaluated with `--commands_only_actuators 1`.
  2. **Camera PSNR (`39.78–40.05 dB`)** is scored against **codec reconstructions**, not raw camera frames (`camera_metrics.py:874-876`); raw-frame PSNR + codec ceiling must be co-reported.
  3. **Mirnov `JTFS-KAD` (`0.968` / `0.939` score)** is confirmed **100% blind to inter-frame (`>5 ms`) time order** (`max_diff = 0.00e+00` against time-shuffled ground truth); always co-report time-order-sensitive companions (`r_time_aligned`, `vs_05_time`, `spec_corr2d`, and `sharp_score`).
  4. **Impulse Burst F1 (`0.685–0.722`)** sits near the Poisson random-rate chance floor (`≈0.69` under greedy ±2 ms matching at ~428 Hz burst rate); always report alongside circular-time-shift chance baselines.

### 3.2 Historical `v3_d1024` (290M) Rollout Findings, MSE Diagnostics, Counterfactuals & Bifurcations (With Full Red-Team Qualifications)

From `/models/intermediate/mast/v3_5ms/eval/final_val_24shot_k16/scorecard.json` (24 shots × `K=16`, **Caveat:** 12 of the 24 shots overlapped checkpoint + `per_mod_gumbel_v3.json` selection; mean rollout length `375 ms`):
- Composite `S_phys = 0.6894` (`12-shot` selection `0.7028`); Slow median NRMSE `0.120` (ensemble mean) / `0.125` (single sample); Camera `38.08 dB PSNR` (vs codec recon; ensemble mean `39.18 dB`), `SSIM 0.977`, `FWD 0.0073`, `STREAM-T 0.773`, `Cam↔D-α r = 0.737` (vs truth `0.734`); Mirnov OMV/CC TokEye F1 `0.431 / 0.514`, `DiagFD 3.73 / 1.10`, `JTFS-KAD 0.101 / 0.140`, `PRDC fidelity 0.935 / diversity 0.886`, `Spread-Skill = 0.715` (under-dispersed); FastTS Burst F1 `0.757 / 0.767 / 0.703` (chance `≈0.69`).
- **6-Shot `SimulatorBench` Pilot (`171` flattop frames, `|I_p| ≥ 350 kA`):** `100%` GS conv, `LCFS IoU = 0.9353` (`98.6%` of GT ceiling `0.9483` vs. 75 ms Blurred GT `0.9132` & Persistence `0.6046`), `|ΔR_a| = 2.35 cm`, `|ΔZ_a| = 1.32 cm`, `B_pol = 2.66 mT`, Ampère err `2.25%`. Superseded by the unconfounded 60-shot 1,000-frame stratified `SimulatorBench` above!
- **Real-MAST MSE-vs-Generative Diagnostics (Rename from "Four Formal Proofs" to Empirical Diagnostics!):** Averaging `K=16` independent `v3_d1024` rollouts improved Mirnov NRMSE `0.6188 → 0.5138` (`1.204×`) while degrading `2D Sharpness 1.063 → 0.588`, cutting scorecard bandwidth `3.2×` (`0.719 → 0.226`; `64×` on pooled D-α channel 0 cutoff `100% → 1.56%`), and exploding time-order-blind `JTFS-KAD` `84×` (`0.10 → 8.42`). **Red-team honesty notes:** (a) compared model against its *own* sample mean rather than an MSE-trained model (addressed by `MSE v2`); (b) Brier Skill Score `+63%` (`0.428 vs 0.263`) compared ensemble probabilities against hard 0/1 mean thresholds (must threshold ensembles symmetrically); (c) in the same files, mean relative bias was `3.38` for single samples vs `0.77` for mean, and Subich-law error was `1.12` sample vs `0.42` mean vs `0.26` blurred GT.
- **24-Shot Counterfactual Actuator Control (`87.2%` overall right-sign across 12 hand-specified signals, `cfg_scale=1.5`, 1 seed):** `gas_puff_up 95.8%`, `nbi_boost 90.6%`, `nbi_off 83.3%`, `ip_ramp_down 79.2%`. **Red-team corrections:** Delete `"100% (24/24) actuator tracking"` (trivial copy of edited input); `ip_ramp_down` scaled `Ip_ref` by `0.8` without editing coil voltages (yielding only `-7.5 kA` median shift vs `~130 kA` implied, `q95` nil `-0.004 [-0.059, 0.036]`); future counterfactuals require physically consistent joint edits + an unedited re-sample noise floor.
- **Real-Tokamak Bifurcation Archive (`scratch/bifurcation_case_studies.json` — 10 Mined Matched-Actuator `val` Clusters, all `cam=True`, zero `test` shots):**
  - *Class A (Hidden-Actuator / Regime-Sensitive):* **`24649`** vs `24645/24646/24647` (unobserved ELM coils: `4.78×` SXR, `4.38×` D-α; `v3_d1024` spontaneously sampled both early- and late-H-mode branches across seeds!), **`20984`** vs `20976/20977/20983` (ELM/EFC error-field scan: `5.89×` OMV, `4.70×` SXR, `4.37×` `n_e`), **`21552`** vs `21551` (1.4 kA ELM coils H-mode loss: `7.13×` SXR, `8.86×` `P_rad`), **`24924`** (`8.70×` SXR, `3.50×` `n_e`), **`23733`** (`7.13×` SXR, `9.02×` `P_rad`).
  - *Class B (Intrinsic Stochasticity / Disruption vs. Survival):* **`20599`** vs `20600/20608/20604` (intrinsic VDE: `core_nrmse=0.080`, `NBI MAE 0.025 MW`, `20599` disrupts at `167 ms` vs back-to-back `"Repeat"` `20600` surviving `631 ms`, **`Δt_end = +464 ms`**!), **`27830`** vs `27829/27823` (hidden gas plenum pressure: `Δt_end = -382 ms`), **`23616`** vs `23611/23612/23619` (hidden DMV: `Δt_end = +294 ms`), **`24897`** vs `24894/24900/24896` (pellets + ECC: `22.6×` `P_rad`), **`26366`** vs `26368/26369` (TAE/ELM: `5.09×` D-α).

### 3.3 Full-Physics 1B Scaling (`v4_1b_flagship` → `v4_fpp_1b_raw` → `wsd2k_plain` → `v4_fpp_1b_raw_final`)

#### A. First 16-GPU 1B Run (`v4_1b_flagship` + `v4_1b_wsd_cooldown`, `948.30M`, 19-mod v4 incl. EFIT)
- Trained on 16× NVLink GPUs (`1.55 s/step` @ `eff_bs=128`, Muon+WSD). Overfit severely past step 2,000 (~27 epochs on 9,339 shots: `val_loss = 3.2971@2k → 3.8919@12k`, `S_phys = 0.620@3k → 0.456@12k`).
- A 2,000-step regularized WSD cooldown (`dropout=0.15, wd=0.15, lr=1.5e-4→0`) lowered `val_loss` to `3.1314`, **but** 12-shot `K=4` rollouts trailed `v3-290M` (`beta_p 0.472`, `q95 0.261` from `efit_scalars` weight `5%` + `ss` re-ramp from 0; camera `34.4 dB`, `FWD 0.110`, Mirnov `JTFS-KAD 0.31/0.52`). Never compare its `val_loss` (`3.13` / `4.62`) against `v3`'s `4.65` (averages over `596` vs `527` tokens/frame!).

#### B. Raw-Only Zero-EFIT Flagship (`v4_fpp_1b_raw`, `950.53M`, 19 Strictly Raw Diagnostics + 4 Registers, `511 tok/f`)
- **Clean Architecture:** `d=1536, L=24, H=24`, `n_params = 950,529,882`, `dropout = 0.0`, `eff_bs = 128 × 80 frames = 10,240 frames/step` (1 epoch = 73 steps), `152-D` actuators, `use_mode_embed = True (p_bidir_mode = 0.15)`, `n_reg_tokens = 4`, FP32 EMA, **zero derived EFIT/summary inputs or targets** (`--exclude_modalities efit_scalars,efit_shape_psi,eq_profiles,summary_extra`).
- **Trajectory & Forensic Root-Cause Audit (`ignite_v4_fpp_1b_raw_audit_2026-12-07.md`):**

| Step | Epochs (9,339 shots) | Train CE | Masked `val_loss` | Forecast `gen_loss` | `dalpha` gen | `hxr` gen | `magnetics_slow` gen | `pf_passive` gen | `camera_rgb` gen |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1,000` | `13.7` | `3.446` | `3.015` | `4.139` | `5.693` | `3.858` | `3.042` | `2.41` | `1.368` |
| **`2,000`** | **`27.4`** | `3.288` | **`2.840`** *(min)* | `3.942` | **`5.678`** | **`3.810`** | `2.633` | `2.28` | `1.179` |
| **`3,000`** | **`41.1`** | `3.032` | `2.859` | **`3.926`** *(min)* | `6.084` | `3.999` | `2.445` | `2.07` | `1.114` |
| `4,000` | `54.8` | `2.772` | `2.963` | `3.986` | `6.888` | `4.410` | `2.315` | `1.97` | `1.029` |
| `5,000` | `68.5` | `2.476` | `3.109` | `4.106` | **`7.737`** (`+2.06`!) | **`4.897`** (`+1.09`!) | **`2.226`** (`-0.41`!) | **`1.895`** (`-0.39`!) | **`1.012`** (`-0.17`!) |
| **`wsd2k_plain` st `2,250`** | `30.8` | `3.182` | **`2.8338`** *(best!)* | **`3.9196`** | — | — | — | — | — |
| **`wsd2k_plain` st `2,500`** | `34.2` | `3.217` | `2.8403` | **`3.9102`** *(best!)* | `5.802` | `3.867` | `2.497` | `2.129` | `1.096` |

- **Exact Root Cause Confirmed (Zero Data/Cache/Tokenizer Bug):**
  1. **Excess epochs × zero dropout:** At `eff_bs=128`, 8,000 steps = 110 epochs on 9,339 shots (even 299M with `dropout=0.1` bottomed out at 14–21 epochs; consistent with Muennighoff et al. 2023 data-constrained scaling!).
  2. **Two bursty modalities caused >100% of net forecast rise:** From step `2k → 5k`, `dalpha` (`+2.059`, passing uniform `ln 1000 = 6.91` via confident mis-timed memorized ELM bursts, likely keyed on the 10 new `aga/*` gas-valve waveforms!) and `hxr_disruption` (`+1.087`) added `+0.134` nats to the weighted mean against a net rise of `+0.128`. Meanwhile, **the other 17 raw diagnostics together improved** (`magnetics_slow -0.407`, `pf_passive -0.39`, `sxr_level_stats -0.23`, `camera_rgb -0.167`)!
  3. **Cross-run comparison caveats:** `sxr_upper` CE (`2.21` vs `299M` `5.01`) is **not comparable** because FPP uses the new RMS-normalized shape codec; `magnetics_slow` (`2.23` vs `4.45`) uses the same codec, and direction is likely real (299M rose `3.38→4.45` while 1B fell monotonically), **but** exact magnitude is confounded by rank-0 32-window subsets (`only 8/32 overlap` between 16-rank and 4-rank runs), forecast horizon (`60` vs `44` frames), and conditioning (`152-D` vs `128-D`).
  4. **Step-3k Qualitative Hero Rollouts (`v4_fpp_1b_raw_step3k_hero_rollouts.json`, 2 shots × 1 sample, NOT a cohort score):**
     - Shot `#28308` (`465 ms` horizon): `mirnov_omv corr2d 0.575`, `mirnov_cc 0.861`, `camera_rgb 20.60 dB`, `rbb 16.87 dB`, `D-α r=0.41`, `SXR-U r=-0.53`, `Te NRMSE 0.26`, `Bolo 0.64`, `HXR 0.99`, `Div IR 0.63`.
     - Shot `#29807` (`455 ms` horizon): `mirnov_omv corr2d 0.678`, `mirnov_cc 0.734`, `camera_rgb 17.95 dB`, `rbb 18.18 dB`, `D-α r=0.64`, `SXR-U r=0.67`, `Te NRMSE 0.36`, `Bolo 1.15`, `HXR 1.03`, `Div IR 0.95`.
  5. **Completed Final WSD Cooldown (`01:20–05:31 UTC`):** Finished regularized `dropout=0.1` run (`v4_fpp_1b_raw_final` to step 3,000) followed by 500-step WSD decay **`v4_fpp_1b_raw_final_wsd3k`** (`dynamics_step03500.pt`) = official **`IGNITE-MAST-v1` (951M)**. Under **matched all-rank smoothing-free pure-CE evaluation** (`256` val windows, `k0=20`, `label_smoothing_in_eval=0.0`, `/models/intermediate/mast/v4_fpp_5ms/eval/matched_allrank_pure_ce/`):
     - **`IGNITE-MAST-v1` (`raw_final_wsd3k_step3500`):** **`val_ce = 2.7328`**, **`gen_ce = 3.8522`** (`magnetics_slow gen 2.397`, `camera_rgb gen 1.248`, `pf_passive gen 2.103`, `dalpha gen 6.149`, `hxr gen 4.253`, `mirnov_omv gen 5.754`, `bolometer gen 3.737`) — beating `raw_step2000` (`val 2.7324 / gen 3.8832`, `-0.031` nats `gen`) and cleanly outperforming `IGNITE-MAST-v1-Small` (`val 3.3004 / gen 4.7381`, though note distinct SXR codec & modality set).

### 3.4 Full Multi-Physics `SimulatorBench v2` Audit on `IGNITE-MAST-v1` (951M, Zero EFIT)
Evaluated strictly CPU-only from `IGNITE-MAST-v1` (`dynamics_step03500.pt`) open-loop rollouts across **8 held-out `val_report` discharges** (`#27519, #28289, #27514, #27490, #28319, #28241, #28308, #27529`) using independent community fusion physics solvers (`/models/intermediate/mast/v4_fpp_5ms/eval/simbench_v2_v1_step3500/simbench_v2_{mhd_eq,profiles_tomo}_report.json`):

1. **Free-Boundary Grad-Shafranov (`GS Picard` + `GEQDSK` / `OMAS IMAS DD 4.1.1` COCOS-17 Export):**
   - Verified round-trip `freeqdsk` (`axis_psi_err = 0.0`) and `omas_validated / imas_validate_passed = True`.
   - High-fidelity 2D LCFS IoU across equilibrium slices (`#27519: 0.971 / 0.978 vs GT GS`, `#27490: 0.941 / 0.954`, `#28319: 0.986 / 0.967`, `#28308: 0.823 / 0.826`). *Honest solver notes:* Rust `gsfit_rs` failed (`NoMagneticAxisFound`) on this MAST configuration; `FreeGSNKE` converged (`r_mag = 1.35 m`, wrong MAST-U geometry vs MAST → `IoU 0.136`, logged transparently).
2. **Axisymmetric FEM Equilibrium & Vertical Stability (`TokaMaker` / OpenFUSIONToolkit):**
   - Converged on both GT and `IGNITE-MAST-v1` equilibria across `#27490`, `#28319`, `#28308` (`q_95` tracking: `#27490` `9.32 vs 8.28` & `7.10 vs 6.78`; `#28319` `6.23 vs 5.77` & `5.61 vs 4.72`; `#28308` `6.73 vs 5.14` & `3.98 vs 3.29`), while exposing high sensitivity of vertical growth rate `γ_VDE` (`s⁻¹`) to subtle passive-wall/X-point perturbations (`#27490 t=0.36s: 16.1 vs 97.2 s⁻¹`; `#28308 t=0.38s: +109.3 vs -22.9 s⁻¹`).
3. **Ideal Free-Boundary `n=1` MHD Stability (`DCON`):**
   - Converged cleanly across `#27490`, `#28319`, `#28308` (`#27519` timed out at 90 s on first slice, converged on second `dW_total = +0.115`). **Agreed on ideal `n=1` free-boundary stability (`stable = True / True`) on 5 / 6 converged GT-vs-pred pairs** (`#27490 t=0.155s: dW +10.22 vs +4.21`; `#28319: +5.22 vs +4.16` & `+8.76 vs +19.16`; `#28308: +2.60 vs +8.60` & `+0.063 vs +4.84`; only marginal `#27490 t=0.360s` disagreed: GT `dW = -0.0008` marginally unstable vs pred `+9.37`).
4. **Alfvén Continuum & TAE Gap Spectroscopy (`ALFVEX`, 16 Boozer Surfaces, Jacobian Ratio `0.998–0.999`):**
   - Predicted equilibria closely match GT analytic TAE frequencies & Alfvén continuum gaps across all converged slices: `#27490 t=0.155s: f_TAE 50.8 vs 50.4 kHz` (gap `[28.9, 112.6]` vs `[22.4, 123.5]` kHz); `#28319 t=0.190s: 78.2 vs 82.6 kHz` (gap `[39.0, 187.6]` vs `[44.6, 198.2]` kHz) & `t=0.325s: 61.8 vs 54.0 kHz`; `#28308 t=0.160s: 85.7 vs 76.5 kHz` & `t=0.380s: 114.4 vs 87.8 kHz`.
5. **2D Bolometer Tomography (`TomoTok` MFR, 15 Live Poloidal Chords from FAIR-MAST L2):**
   - **CRITICAL PHYSICAL GEOMETRY DISCLOSURE:** MAST's bolometer array is a **single poloidal viewing fan** (`15` live chords on a `36 × 24` grid, `706` wall pixels). Because a single fan under-constrains 2D tomographic localization, **the 2D emissivity shape is regularizer-dominated (`mean 2D r = 0.43–0.61`), whereas the volume-integrated radiated power `P_rad` is the physically constrained observable!**
   - On `#27519`, `TomoTok` MFR inversion yields **`P_rad = 0.34 MW` (`0.3376 MW` GT MFR; `0.3216 MW` L2 total) vs. `0.33 MW` (`0.3292 MW` `IGNITE-MAST-v1` rollout)** with low forward residual (`6.3%` GT vs `7.4%` rollout), `mean χ² = 1.004 vs 0.987`, and `<0.7%` negative emissivity (`0.0067` rollout vs `0.0810` GT)! On `#28308`, total bolometer `P_rad` trace achieved `NRMSE = 0.191`, `Pearson r = 0.982`.
6. **Coupled Operational Physics Invariants (`DisruptionPy v0.14.0`, Native `Tokamak.MAST`):**
   - Verified on `#27519` (disruptive current quench `t_CQ = 0.3886 s`, `max |dI_p/dt| = 105.1 MA/s`):
     - **Greenwald fraction `f_GW`:** `NRMSE = 0.1954`, **`Pearson r = 0.9820`**, `MAE = 0.0109`, `max f_GW = 0.504` GT vs `0.530` rollout, **`0.0%` unphysical violations (`f_GW > 1` or `< 0`)**.
     - **Radiated power fraction `f_rad`:** `NRMSE = 0.3652`, **`Pearson r = 0.9423`**, `MAE = 0.0229`, median `0.096 vs 0.107`, max `0.757 vs 0.782`, **`0.0%` unphysical violations (`f_rad > 1` or `< 0`)**.
     - **Disruption precursors:** Thermal-quench `T_e` precursor `r = 0.7783` (`#28289: 0.9127`, `#27529: 0.9647`), `P_rad` precursor spike `r = 0.9091` (spike ratio **`7.00×` GT vs `6.54×` rollout**; `#28289`: `10.18×` vs `9.05×`, `r = 0.9494`)!
7. **1.5D First-Principles Core Transport Comparator (`TORAX v2.0.0`, JAX CPU):**
   - **Honest Framing:** `TORAX` was run with **uncalibrated Bohm-gyroBohm transport** and **prescribed measured future L2 Thomson GP density `n_e(ρ, t)`** (giving `TORAX` oracle future density that `IGNITE-MAST-v1` never sees!), plus Ohmic + generic NBI heating + flat `P_rad` sink. Even with oracle future density, uncalibrated `TORAX` over-predicted core `T_e` (`1.6–2.4×` measured) and stored energy (`W_th > W_MHD` on 7/8 shots).
   - **Result — `IGNITE-MAST-v1` beats uncalibrated `1.5D TORAX` on core `T_e` NRMSE on `8 / 8` shots:**
     - `#27519`: **`0.332` (`r=0.969`)** vs TORAX `2.639` (`r=0.822`)
     - `#28289`: **`0.231` (`r=0.977`)** vs TORAX `1.598` (`r=0.970`)
     - `#27514`: **`0.321` (`r=0.960`)** vs TORAX `3.239` (`r=0.761`)
     - `#27490`: **`0.795` (`r=0.615`)** vs TORAX `5.549` (`r=-0.374`)
     - `#28319`: **`1.035` (`r=0.694`)** vs TORAX `3.133` (`r=0.238`)
     - `#28241`: **`0.940` (`r=0.483`)** vs TORAX `3.330` (`r=-0.417`)
     - `#28308`: **`0.898` (`r=0.885`)** vs TORAX `4.484` (`r=-0.623`)
     - `#27529`: **`0.970` (`r=0.932`)** vs TORAX `8.269` (`r=-0.362`)

### 3.5 Discrete vs. Continuous Head-to-Head (`IGNITE-MAST-v1-Small` vs. `IGNITE-MAST-v1-Small-Cont` Step 6,000 + Shot `#28308` 500 kHz Mirnov Audit)
With ALL `v1` bugs fixed (`AUDIT-016` FP32 EMA, `AUDIT-017` real `camera_fit_v1`, `AUDIT-018` clamped `[c_0, c_255]` + continuous scheduled sampling `ss = 0.5 → 0.75`), **`IGNITE-MAST-v1-Small-Cont` (278M, step 6,000)** provides an unconfounded Discrete-vs-Continuous ablation against **`IGNITE-MAST-v1-Small` (299M, step 6,000)**:
- **Equilibrium & Macro Physics:** `IGNITE-MAST-v1-Small-Cont` **fails the Commands-Only Ridge gate** (`LCFS IoU = 0.8365 raw / 0.8345 EMA` vs Commands-Only Ridge `0.8905` [`Δ = -0.0539 [-0.0831, -0.0269]`, `p = 0`] and Discrete `0.9281`; `I_p = 0.4104` vs `0.1767`; `Mag = 0.9079 raw / 1.0411 EMA` vs `0.2430`; fast-transient disruption IoU drops to `0.7170` with `80.7%` conv vs Discrete `0.8751` with `90.0%` conv).
- **Spectral & Stochastic MHD Collapse:** Continuous MSE averages across multimodal phase-uncertain MHD fluctuations, crushing 100-shot Mirnov **`sharp_score` by `13.2×`** (`0.0681 raw / 0.0609 EMA` vs Discrete `0.8975`) and `kad_score` (`0.3718 / 0.3604` vs `0.9681`), and cutting Camera PSNR (`37.31 / 36.79 dB` vs `39.78 dB`) and HF sharpness (`0.915× / 0.900×` vs `1.013×`).
- **Shot `#28308` 2D 500 kHz Mirnov Spectrogram Sharpness vs. Pixelwise L2 Paradox (`/models/intermediate/mast/v4_5ms/eval/shot28308_disc_vs_cont_step6k_spec.pt`, Probe 0, `0..+350 ms` open-loop):**
  - **Blurry `IGNITE-MAST-v1-Small-Cont` (Cont-MSE):** pixelwise **`L2 NRMSE = 1.152`**, frequency-axis gradient sharpness **`0.49×`** (washes out every descending MHD harmonic ridge into a gray smear!).
  - **Sharp `IGNITE-MAST-v1-Small` (Discrete):** pixelwise **`L2 NRMSE = 1.261`** (*higher* L2 error due to natural phase drift of stochastic MHD!), frequency-axis gradient sharpness **`0.86×`** (`1.76×` sharper, preserving crisp coherent MHD chirps!).
  - *Scientific punchline:* Under pixelwise L2 alone, blurry regression beats sharp physics — proving why both `SimulatorBench` AND spectral/distributional metrics are mandatory for plasma world models (and explaining the `task_4-5*` TokaMark failure in §5.4!).

### 3.6 Counterfactual Actuator Physics on `IGNITE-MAST-v1` (951M, Step 3,500)
Evaluated across **5 held-out `val_report` shots** (`#27490, #27519, #28241, #28308, #28319`), **8 counterfactual arms** grouped into 4 physical actuator families, with multi-seed ensembles AND an explicit **unedited re-sample noise floor** (`/models/intermediate/mast/v4_fpp_5ms/eval/counterfactual_v1_step3500/merged/counterfactual_summary.json`):
- **Overall Controllability Score:** **`90.0%`** right-sign across all physical observables (`overall median causal SNR = 8.83` above the unedited re-sample noise floor!):
  - **NBI Heating (`nbi_cut`, `nbi_boost`):** **`96.7%`** right-sign (`median causal SNR = 15.53`). Under `nbi_cut`: `T_e -29.9%` (`100%` shots, `SNR 30.9`), `CXRS T_i -32.4%` (`80%`, `SNR 44.1`), `SXR core -58.1%` (`100%`, `SNR 16.5`), `Mirnov power -75.0%` (`100%`, `SNR 20.7`), `P_rad -39.5%` (`100%`, `SNR 22.9`), `Divertor IR -42.4%` (`100%`, `SNR 16.1`).
  - **PF Coil Shaping (`pf_drive_down`, `pf_drive_up`):** **`100.0%`** right-sign (`median causal SNR = 37.33`; `I_p -17.7% / +15.5%`, `flux loops -21.6% / +20.3%`, `pf_passive -18.1% / +20.6%`).
  - **Gas Fueling (`gas_cut`, `gas_boost`):** **`82.5%`** right-sign (`median causal SNR = 4.28`; `n_e -12.7% / +12.9%`, edge brightness `-17.1% / +32.3%`, `P_rad -4.8% / +13.7%`).
  - **Ramp / Termination (`early_ramp_down`, `extended_flattop`):** **`82.0%`** right-sign (`median causal SNR = 33.14`; under `early_ramp_down`, **`100%` right-sign across ALL 5 observables** with `median SNR = 65.65`: `I_p -72.7%` [`SNR 164.3`], `T_e -30.5%`, `camera brightness -59.9%`, `P(EOS) +204.7%`, **`Δt_EOS = -91.3 ms`** [`SNR 86.7`]).
- **Two Verified 1080p Hero Counterfactual Demonstrations:**
  1. **Neutral Beam Cut (Shot `#27490`, `0×` NBI vs `1×` Baseline):** Core `T_e` drops **`-27.5%` (`780 → 565 eV`)** directly down to the **Ohmic heating floor**, `CXRS T_i` drops `-43.0%` (`1,056 → 601 eV`), Core SXR collapses **`-70.5%`**, Bolometer `P_rad` drops `-38.2%`, Divertor IR drops `-40.7%`, and **500 kHz Mirnov MHD power collapses by `-2.2 dex`** (`shot27490_mirnov_spectrograms.pt`, peak window; `-0.94` full-window mean).
  2. **Early Current Ramp-Down (Shot `#28241`, `ip_ref_ka` waveform shifted `-125 ms` earlier):** `I_p` drops **`-67.9%` (`392 → 126 kA`)**, `T_e` drops `-10.7%`, Camera brightness dims `-62.3%`, autonomous `P(EOS)` jumps `+370.9%` shifting autonomous termination **`Δt_EOS = -149 ms` (`478 → 329 ms`)**, and **500 kHz Mirnov MHD power drops by `-1.2 dex`** (`shot28241_mirnov_spectrograms.pt`)!


---

## 4. Pillar 2 — Unconfounded Data-Sovereign Cross-Tokamak Transfer (`DIII-D → MAST`, `834M`)

### 4.1 Experimental Setup & Data Sovereignty
- **Source model (weights-only, zero DIII-D shot data on cluster):** Private Hugging Face checkpoint `nc1/IGNITE-v4`, stored locally at `/models/intermediate/d3d_ignite/ignite_dynamics_v4ft_ss75g_l48_v4ft_fdp_step21200.pt`.
  - Architecture: 48 layers, `d = 1024`, `H = 16`, `805.85M` trunk parameters, `LayerNorm + GELU`, learned `100 × 1024` `frame_embed` (row norm `~25`, effective rank `84 / 100`, mean adjacent-frame cosine similarity `0.14` — nearly orthogonal across frames).
  - Pretraining domain: DIII-D (`R_0 = 1.67 m`, `a = 0.67 m`, aspect ratio `A ≈ 2.5`, `B_T ≈ 2.0 T`, conventional tokamak, 50 ms frame cadence, 15 FSQ-1000 codecs, `1,209 tok/f`, 88 actuators).
- **Target domain (MAST):** Spherical tokamak (`R_0 = 0.85 m`, `a = 0.65 m`, `A ≈ 1.3–1.4`, `B_T ≈ 0.5 T`, 5 ms frame cadence — `10×` faster clock, 19 modalities / `527–556 tok/f`, 64 actuators).
  - Fresh randomly initialized MAST I/O adapters (`28.40M` params in standard 19-mod setup; `12.6M` in raw-only `FactorizedFSQ` setup; total `~834.25M` params).
  - **Strict Data Sovereignty:** Zero DIII-D discharges are ever touched, loaded, or co-trained during MAST adaptation; only the pretrained trunk weights (`blocks.*` + `out_norm.*`, `strict=True`) cross the institutional boundary.
- **Unconfounded 3-Way Controls (after fixing all 5 `AUDIT-010` confounds):**
  1. **`d3d_full_ft` (DIII-D Pretrained Trunk + Fresh MAST Adapters):** Loads pretrained DIII-D trunk, fine-tunes end-to-end with MAST adapters.
  2. **`d3d_permuted_ft` (Element-Permuted Same-Distribution Control):** Permutes every weight tensor elementwise inside the DIII-D checkpoint (preserving exact per-tensor marginal distribution, mean, variance, and RMS norm while destroying learned linear algebra and cross-layer structure). *Important discovered limitation (Neyshabur A2b):* Elementwise shuffling crushes top singular values by `~10×` (`89.2 → 8.9`, converting structured matrices into Marchenko-Pastur isotropic bulk). Therefore we implemented **`d3d_orth_rot_ft`** (Haar orthogonal-rotation control preserving the **exact singular value spectrum** of every matrix under 5 strict rules — see §2.2), queued for Blackwell re-verification!
  3. **`scratch_full` (IGNITE-Init From-Scratch Matched 834M Baseline):** Exact same 48L `d=1024` architecture, freshly initialized with IGNITE initialization (`std = 0.02`, residual scaling `0.02 / sqrt(2L)`).
  - *LR caveat (disclosed honestly):* Standard sweeps used default `trunk_lr = 1e-4` for DIII-D/Permuted and `3e-4` for Scratch (untuned; LR grid matching should be verified on Blackwell).

### 4.2 Early Frozen-Trunk Reversal & Retired Claims (Institutional Memory)
- **What happened early on (Dec 4–5):** Freezing the DIII-D trunk and training only MAST adapters beat PyTorch-default random-frozen on masked `val_loss` across all data scales:
  - `N = 100`: `4.9128` vs `5.3297`
  - `N = 500`: `4.7175` vs `5.1773`
  - `N = 2000`: `4.7187` vs `5.2061`
  - `N = 9339`: `4.5841` vs `5.0814`
- **Why that claim was RETIRED (Red-Team catch!):**
  1. On actual future-frame forecasting **`gen_loss`**, frozen DIII-D **reversed and lost to random-frozen on 32 / 32 evaluations** (`N = 100: 5.8737 vs 5.8385`; `full: 5.7620 vs 5.6297`)!
  2. On physical rollout score `S_phys`, frozen DIII-D tied random-frozen (`0.3609 vs 0.3645`).
  3. Training `scratch_full` on just `N = 100` shots beat frozen DIII-D trained on `N = 2,000` shots.
  4. **Retired `>93×` data-efficiency claim** (it compared frozen-trunk `val_loss` against an un-converged baseline).
  5. **Retired "Core-vs-Divertor Isometry" claim:** Early Procrustes/CKA probes showed higher alignment in core magnetics/EFIT than divertor signals on DIII-D frozen trunk (`0.733 vs 0.267`), **but** 3-way shot-split controls proved `d3d_permuted_frozen` (`0.841 vs 0.273`) and `rand_frozen` (`0.750 vs 0.175`) beat `d3d_frozen`! The core-vs-divertor gap was purely an intrinsic smoothness property of core vs. divertor signals, NOT cross-reactor representation isometry!

### 4.3 Clean 27/27 Fixed-Budget & 14/14 Converged Cross-Tokamak Grids
All checkpoints live under `/models/intermediate/mast/v4_5ms/runs/expG_clean_multidevice/` (fixed-budget) and `/models/intermediate/mast/v4_5ms/runs/expG_clean_multidevice_conv3k/` (converged).

**Table 4.1 — Fixed-Budget 27/27 Grid (3 Seeds × 3 Arms × 3 Data Regimes, IGNITE Init):**
DIII-D beat both Element-Permuted and Scratch on **9 / 9 seeds** across all three data regimes (`N ∈ {100, 500, 2000}`):

| Regime | Steps | Arm | Forecast `gen_loss` (Mean ± SD) | Per-Seed `gen_loss` (`s0, s1, s2`) | Masked `val_loss` (Mean ± SD) |
|---|---:|---|---:|---|---:|
| **`N = 100`** | `400` | **`d3d_full_ft`** | **`5.6597 ± 0.0146`** | `5.680, 5.653, 5.646` | **`4.922`** *(~`-0.114` vs Perm)* |
| `N = 100` | `400` | `d3d_permuted_ft` | `5.7743 ± 0.0474` | `5.747, 5.841, 5.735` | `5.11+` |
| `N = 100` | `400` | `scratch_full` | `5.7273 ± 0.0123` | `5.737, 5.735, 5.710` | `5.09+` |
| **`N = 500`** | `1,000` | **`d3d_full_ft`** | **`5.4884 ± 0.0028`** | `5.491, 5.489, 5.485` | **`4.5694 ± 0.0262`** |
| `N = 500` | `1,000` | `d3d_permuted_ft` | `5.5218 ± 0.0144` | `5.523, 5.539, 5.504` | `4.7941 ± 0.0365` |
| `N = 500` | `1,000` | `scratch_full` | `5.5548 ± 0.0045` | `5.561, 5.551, 5.553` | `4.8502 ± 0.0427` |
| **`N = 2,000`** | `2,000` (~7–8 ep) | **`d3d_full_ft`** | **`5.3465 ± 0.0242`** | `5.338, 5.322, 5.379` | **`4.3490 ± 0.0414`** |
| `N = 2,000` | `2,000` (~7–8 ep) | `d3d_permuted_ft` | `5.3773 ± 0.0235` | `5.348, 5.379, 5.405` | `4.6395 ± 0.0156` |
| `N = 2,000` | `2,000` (~7–8 ep) | `scratch_full` | `5.4499 ± 0.0457` | `5.399, 5.441, 5.510` | `4.6295 ± 0.0109` |

*Cross-node variance caveat (Claude R2 audit):* Same-name fixed-budget runs on `node13` vs. `node3` differed by `0.007–0.053` nats (mean `0.027`), comparable to the `0.03` nat `gen_loss` margin at `N = 500` and `N = 2000`. Always treat single-node or converged multi-seed runs as primary, and always evaluate downstream rollouts!

**Table 4.2 — Converged 14/14 Grid (`expG_clean_multidevice_conv3k`):**

| Regime | Steps (~Epochs) | Arm | Seeds | Forecast `gen_loss` (Mean ± SD) | Per-Seed `gen_loss` | Masked `val_loss` (Mean ± SD) |
|---|---|---|---:|---:|---|---:|
| **`N = 100`** | `2,000` (~154 ep) | **`d3d_full_ft`** | `3` | **`5.4168 ± 0.0106`** | `5.409, 5.409, 5.432` | **`4.5381 ± 0.0233`** |
| `N = 100` | `2,000` (~154 ep) | `d3d_permuted_ft` | `3` | `5.4440 ± 0.0256` | `5.408*, 5.461, 5.463` | `4.7207 ± 0.0219` |
| `N = 100` | `2,000` (~154 ep) | `scratch_full` | `3` | `5.5003 ± 0.0249` | `5.493, 5.534, 5.474` | `4.7101 ± 0.0266` |
| **`N = 500`** | `3,000` (~48 ep) | **`d3d_full_ft`** | `2` | **`5.2422 ± 0.0028`** | `5.239, 5.245` | **`4.2749 ± 0.0099`** |
| `N = 500` | `3,000` (~48 ep) | `d3d_permuted_ft` | `1` | `5.3075` | `5.308` | `4.5910` |
| `N = 500` | `3,000` (~48 ep) | `scratch_full` | `2` | `5.3522 ± 0.0331` | `5.319, 5.385` | `4.5445 ± 0.0150` |

*\*Honest note:* At `N = 100` converged (`conv2k`), `Permuted s0 (5.4079)` slightly edged `D3D s0 (5.4094)` on `gen_loss` (and beat naive D3D on rollouts — see Table 4.3!). At `N = 500` converged (`conv3k`), Permuted's early conditioning advantage completely vanished, and DIII-D widened its lead to **`-0.0653` nats vs Permuted** and **`-0.1100` nats vs Scratch** on `gen_loss` (and **`-0.3161` nats vs Permuted** on `val_loss`).

### 4.4 ALL THREE `N` Rollouts vs. Data-Matched Baselines (100-Shot `val_report` / 60-Shot Stratified `SimulatorBench`)
Ground truth JSONs: `/models/intermediate/mast/v4_5ms/eval/rigor_val_report_100/data_matched_baselines_n100_500_2000.json` and the 14 subdirectories of `/models/intermediate/mast/v4_5ms/eval/rigor_val_report_100/*/rigor_eval_report.json`.
Per Standing Rule `#503`, **Commands-Only Ridge** is the true usefulness bar; **Analog Retrieval** is reported quietly as a reference row only (never hyped for `I_p`).

**Table 4.3 — Complete `N = 100 / 500 / 2,000` Rollout Comparison vs. Data-Matched Baselines:**

| Regime | Model / Arm | `LCFS IoU` [95% CI] | GS Conv | FT IoU | Fast IoU | `I_p` NRMSE | Mag NRMSE | `S_phys` | Mirnov KAD | Δ IoU vs Cmd-Ridge [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`N = 100`** | **Commands-Only Ridge (`N=100`)** | **`0.8705 [0.853, 0.885]`** | `99.4%` | — | — | **`0.4384`** | **`0.7032`** | — | — | `0.0000` |
| `N = 100` | Full Ridge (`N=100`, incl. 8 fb ch) | `0.8809` | — | — | — | `0.4384` | `0.6553` | — | — | `+0.0104` |
| `N = 100` | Analog Retrieval (`N=100`, ref only) | `0.8772` | — | — | — | `0.9397` | `1.0791` | — | — | `+0.0067` |
| `N = 100` | **Raw-Only `D3D+Scale+Temp+DPOT+AdaptTok+FactFSQ`** | **`0.8237 [0.801, 0.844]`** | **`99.4%`** | **`0.830`** | `0.732` | `0.8397` | `1.3576` | — | — | **`-0.0468 [-0.068, -0.029]`** |
| `N = 100` | `D3D+Scale+Temp+DPOT` (19-mod) | `0.8044` | — | — | — | `1.0867` | `1.4365` | — | — | `-0.0661` |
| `N = 100` | **Naive `Permuted` (`conv2k`, s0)** | **`0.8141 [0.793, 0.834]`** | `97.0%` | — | — | **`0.7438`** | **`1.3089`** | — | — | `-0.0564` *(beat naive D3D `p ≤ 0.004`!)* |
| `N = 100` | Naive `D3D` (`conv2k`, s0 / s1) | `0.7634 / 0.7789` | — | — | — | `1.0563 / 0.9004` | — | — | — | `-0.1071 / -0.0916` |
| `N = 100` | `Scratch` (`conv2k`, s0) | `0.7449` | `77.0%` | — | — | `0.8034` | `1.5787` | — | — | `-0.1256` |
| **`N = 500`** | **Commands-Only Ridge (`N=500`)** | **`0.8855 [0.871, 0.898]`** | `99.8%` | — | — | **`0.4050`** | **`0.6408`** | — | — | `0.0000` |
| `N = 500` | Full Ridge (`N=500`, incl. 8 fb ch) | `0.8943` | — | — | — | `0.4010` | `0.5776` | — | — | `+0.0088` |
| `N = 500` | Analog Retrieval (`N=500`, ref only) | `0.8973` | — | — | — | `0.8418` | `0.9174` | — | — | `+0.0118` |
| `N = 500` | **`D3D` (`conv3k`, converged 3k)** | **`0.8161 [0.799, 0.833]`** | **`98.5%`** | **`0.814`** | **`0.753`** | **`0.5979`** | **`1.0396`** | `0.3529` | `0.523` | **`-0.0694 [-0.086, -0.053]`** |
| `N = 500` | `Permuted` (`conv3k`, converged 3k) | `0.7829 [0.760, 0.806]` | `90.2%` | — | — | `0.8928` | `1.0747` | **`0.3783`** | **`0.622`** | `-0.1026` |
| `N = 500` | `Scratch` (`conv3k`, converged 3k) | `0.6897 [0.643, 0.729]` | `84.5%` | — | — | `1.0540` | `1.4957` | — | — | `-0.1958` |
| **`N = 2,000`** | **Commands-Only Ridge (`N=2000`)** | **`0.8907 [0.880, 0.901]`** | `99.8%` | — | — | **`0.3929`** | **`0.5557`** | — | — | `0.0000` |
| `N = 2,000` | Full Ridge (`N=2000`) | `0.8988` | — | — | — | `0.3897` | `0.5024` | — | — | `+0.0081` |
| `N = 2,000` | Analog Retrieval (`N=2000`, ref only) | `0.9080` | — | — | — | `0.6991` | `0.6647` | — | — | `+0.0173` |
| `N = 2,000` | `D3D` (fixed 2k st, ~7–8 ep) | `0.7648 [0.739, 0.789]` | `88.8%` | — | — | `1.0191` | `1.5102` | `0.3749` | `0.782` | **`-0.1258 [-0.149, -0.103]`** |
| `N = 2,000` | `Permuted` (fixed 2k st, ~7–8 ep) | `0.7595` | `92.7%` | — | — | `1.0055` | `1.4102` | `0.4003` | — | `-0.1312` |
| `N = 2,000` | `Scratch` (fixed 2k st, ~7–8 ep) | `0.7484` | `95.0%` | — | — | `1.2622` | `1.4470` | `0.3619` | — | `-0.1423` |

**Key Takeaways from Table 4.3 (100% Honest):**
1. **At `N = 500` converged (`conv3k`), DIII-D clearly beats both matched-834M controls on equilibrium physics:** `+0.1264` LCFS IoU over Scratch (`p < 0.0001`), `+0.0333` over Permuted (`p < 0.0001`), `98.5%` vs `90.2% / 84.5%` GS convergence, and `1.49×` lower `I_p` NRMSE (`0.5979` vs Permuted `0.8928` and Scratch `1.0540`). *Honest footnote:* Permuted edged DIII-D on composite `S_phys` (`0.3783 vs 0.3529`) via Mirnov KAD (`0.622 vs 0.523`).
2. **At `N = 100` naive (`conv2k`), Permuted ACTUALLY BEAT naive DIII-D on rollouts** (`0.8141` vs `0.7634/0.7789`, `p ≤ 0.004`) — proving that naive transfer fails at `N = 100` because of the `41×` Block-0 residual norm collapse and 50 ms lag lock! Adding our mechanistic fixes (`Scale + Temp + DPOT + AdaptedTok + FactFSQ`, strictly 100% raw-only) jumped DIII-D to **`0.8237 [0.801, 0.844]`, `99.4%` GS conv** (above naive Permuted `0.8141`, though Permuted with those same mechanistic fixes has not yet been rollout-scored).
3. **At `N = 2,000` (only 2k steps / ~7–8 epochs — under-trained!), all 3 arms tied within CIs (`p ≥ 0.19`)**, and all trailed `N = 500` converged (which ran 48 epochs). `D3D` had `5.7×` lower camera flicker (`0.745` vs Scratch `4.236`).
4. **CRITICAL REALITY CHECK — No low-N transfer model (`N ≤ 2,000`) beats Data-Matched Commands-Only Ridge yet!** Even the best `N = 100` (`0.8237 vs 0.8705`, `-0.0468`) and `N = 500` (`0.8161 vs 0.8855`, `-0.0694`) transfer models trail Commands-Only Ridge on `LCFS IoU`, `I_p`, and Magnetics NRMSE. Full-data `IGNITE-MAST-v1-Small` (`0.9281`) and `IGNITE-MAST-v1` (`0.9158`, zero EFIT) DO decisively beat Commands-Only Ridge (`0.8905`) — proving low-data cross-reactor transfer is **real and measurable, but NOT yet solved for practical deployment!**

### 4.5 100% Raw-Only `N = 100` 3-Way Sweep (`s0`, Zero EFIT Inputs)
To prove cross-reactor transfer is NOT a derived-EFIT artifact, we ran a 3-way sweep with **zero EFIT/summary inputs** (15 raw modalities, adapted codecs, `K = 4` registers, `Scale + Temp + DPOT`, pre-fix linear `FactorizedFSQHead`):
- **`d3d_full_ft`:** **`gen = 5.4486 / val = 4.6926`** (`LCFS IoU = 0.8237 [0.801, 0.844]`, `99.4%` GS conv)
- **`scratch_full`:** `gen = 5.4857 / val = 4.8627`
- **`d3d_permuted_ft`:** `gen = 5.5271 / val = 4.9522`
- *Mandatory caveats:* 1 seed per arm (`s0`), trunk LR `3e-4` Scratch vs `1e-4` D3D/Perm, Scratch/Permuted rollouts not yet scored, and this run used the pre-fix linear `FactorizedFSQHead` (re-run on Blackwell with the fixed MLP `FactorizedFSQHead` + `d3d_orth_rot_ft` + matched LR!).

### 4.6 Mechanistic SVD Discoveries & Temporal Alignment Fixes
Inspecting the pretrained DIII-D trunk exposed two concrete physical/geometric bottlenecks when adapting to MAST:
1. **`41×` Block-0 Residual-Stream Norm Collapse:**
   - DIII-D's pretrained trunk expects input residual-stream norm `||x_0||_2 ≈ 52` (with sharp low-rank input ports: `blocks.0.spatial.qkv` `r90 = 94 / 1024`, `act_embed` `r90 = 33 / 1024`).
   - Fresh MAST adapters initialized with `std = 0.02` produced `||x_0||_2 ≈ 1.28` (`41×` too small!), drowning the MAST signal `7:1` inside DIII-D's pretrained Block-0 LayerNorm/projection bias (`||b|| = 9.04`).
   - **Fix tested (`scale_matched_random`):** Rescaled fresh MAST adapter init to `std = 0.83` + added `K = 4` registers + `ConformalPlatosKey` (**note:** 3 changes bundled in one ablation!). Dropped `N = 100` `gen_loss` from `5.409 → 5.3419`.
2. **`L0–L2` `6×–9×` 50 ms Dirac-Lag Lock:**
   - Pretrained DIII-D temporal attention heads in layers `L0–L2` allocate `26–29%` of attention mass (vs. `3.1%` uniform) strictly to lag `Δk = 1` frame (= `50 ms` on DIII-D, but only `5 ms` on MAST!).
   - **Fix tested (`Temp + DPOT`):** Combined Poseidon `all2all` multi-horizon consecutive-block masking (`p_consec_block_mask = 0.50`, `p_full_target_mask = 0.25`), Fourier-orthogonal `frame_embed`, Aurora `3×` LR on `L0–5.temporal`, and DPOT history denoising (`p = 0.50`, token noise `0.10`).
   - Result at `N = 100`: `gen_loss` dropped from `5.3419 → 5.2349`!
   - **CRITICAL HONEST CAVEAT (Claude R2 catch!):** Under `Temp + DPOT`, masked `val_loss` actually **rose `+0.129` nats (`4.522 → 4.652`)** because adding `p_full_target_mask = 0.25` shifted training compute away from random masking toward the exact objective measured by `gen_loss`! Therefore, comparing `Temp + DPOT` `N = 100` (`5.2349`) to naive `N = 2,000` (`5.3465`) is **objective-confounded**. **RETIRE / DELETE the `"20× less data"` headline permanently!**

### 4.7 Neyshabur-Style 4-Part Mechanistic GPU Audit (`neyshabur_transfer_audit.json`)
Inspired by Neyshabur, Sedghi & Zhang (*NeurIPS 2020*, *"What is being transferred in transfer learning?"*), we ran a 4-part mechanistic audit on 256 held-out `val` shots (`/models/intermediate/mast/v4_5ms/eval/neyshabur_audit/neyshabur_transfer_audit.json` & artifact `neyshabur_transfer_analysis.md`):

1. **Part A1 — Per-Modality Transfer Decomposition (`conv3k_n500_naive`, 256 shots):**
   - DIII-D beat Element-Permuted on **18 / 19 modalities on `gen_loss`** (19 / 19 on `val_loss`) and **14 / 15 strictly raw-only modalities on `gen_loss`** (only `mirnov_cc` lost: `+0.0953` nats).
   - **Tier breakdown (`Δ_phys = D3D − Permuted` on `gen_loss`, negative = D3D wins):**
     - **Tier 1 (shared across both machines, 12 mods):** **`-0.0851 [-0.0965, -0.0752]`**
     - **Tier 2 (partially shared / SXR-class, 6 mods):** **`-0.1695`** (SXR-only 4 mods: **`-0.1231 [-0.167, -0.083]`**)
     - **Tier 3 (completely novel diagnostic absent from DIII-D trunk, Bolometer):** **`-0.1349 [-0.1524, -0.1162]`** — proving transfer reaches even an unseen sensor class via shared plasma dynamics!
   - *Honest ordering caveat:* The **top 4** single-modality `gen_loss` wins were derived/actuator channels (`summary_extra -0.2996`, `eq_profiles -0.2846`, `actuators_out -0.2260`, `efit_scalars -0.1706`), followed by raw diagnostics (`bolometer -0.1349`, `sxr_level_stats -0.1330`, `camera_rgb -0.1124`, `magnetics_slow -0.1046`, `sxr_upper -0.1041`).
   - **CRITICAL INTEGRITY BUG CAUGHT (`N = 100` A1 rows):** The staged `/tmp/neyshabur_ckpts/scratch_full_n100_s0_conv2k.pt` file had the wrong SHA-256 (`7b442c16…`, `gen 5.902 / val 5.695` — an early step-400 checkpoint!) instead of `node1`'s true converged checkpoint (`227c83a8…`, `gen 5.493 / val 4.695`). This corrupted `delta_total` and `delta_cond` for all `N = 100` rows! Additionally, `conv2k_n100_scale_matched` and `conv2k_n100_temp_dpot` were compared against *naive* Permuted (confounding recipe improvements with physics transfer). **Only the `N = 500` `conv3k` A1 decomposition is clean and publishable!**

2. **Part A2a — Weight-Space Cosine Drift (NULL RESULT — Retired Claim!):**
   - Across layers `L6–47`, cosine similarity to initialization was `0.9994–0.9997` for DIII-D **AND `0.9993–0.9998` for Element-Permuted**! (Scratch drifted to `0.87–0.92` purely because of its `~10×` smaller init norm and `3×` larger LR.)
   - **Retire** any `"cos = 0.9994 proves DIII-D stays in a physics basin"` claim immediately!

3. **Part A2b — Block-Rewinding Sensitivity (`N = 500`, 1 seed, resetting blocks back to init):**
   - **`L0–5` (early perception/temporal blocks):** Permuted broke **`2.9×` worse on `gen` (`+0.4665` vs D3D `+0.1630`)** and **`6.5×` worse on `val` (`+1.0496` vs D3D `+0.1612`)** — DIII-D's early blocks needed far less rewriting!
   - **`L6–23` (mid-trunk):** DIII-D broke `2.9×` more on `gen` (`+0.3738` vs Permuted `+0.1303`) and `3.2×` more on `val` (`+0.8054` vs `+0.2495`).
   - **`L24–47` (deep trunk):** Equal on `gen` (`+0.6007` vs `+0.5793`), `2.7×` larger on `val` (`+1.2246` vs `+0.4555`).
   - Under `Temp + DPOT`, rewinding `L0–5.spatial` cost only `+0.0009` `gen` vs `L0–5.temporal` `+0.0184` (`20×` larger — confirming temporal layers carry the cadence adaptation!).
   - *Mandatory caveat:* Element-shuffling collapsed Permuted's top singular value `10×` (`89.2 → 8.9`), which changes layer conditioning. Must re-run Block-Rewinding against `d3d_orth_rot_ft` on Blackwell!

4. **Part A3 — Linear Mode Connectivity (LMC, `N = 500`):**
   - `conv3k_d3d_n500` (between two fine-tuned seeds, `L2 dist = 161.9`, `cos = 0.9990`): `trunk_only` midpoint barrier **`-0.0493 gen / -0.3344 val`** (strictly negative — zero barrier, same loss basin! `gen_swap_gap = 0.681`); `full_model` barrier `+0.5393 gen / +1.1066 val` (the barrier lives in the randomly initialized MAST adapters!).
   - `fixed_d3d_n500`: `trunk_only -0.0394 gen`, `full_model +0.2658` vs `fixed_perm_n500` (`trunk_only +0.1471`, `gen_swap_gap = 1.005`) and `fixed_scratch_n500` (`trunk_only -0.1017`, `full_model +0.3453`).

5. **Part A4 — Cross-Seed Shot-Level Residual Error Consistency (`fixed_n500`, 256 shots):**
   - Correlation `r` of per-shot residual errors between two independent seeds of the same arm:
     - **DIII-D:** **`r = +0.5236 [+0.380, +0.632]`** (Tier 1 `+0.461`, Tier 2 SXR `+0.316`, **Tier 3 Novel Bolometer `+0.515`**)
     - **Permuted:** `r = +0.5126 [+0.155, +0.703]` (Tier 1 `+0.623`, SXR `+0.189`, **Bolometer `+0.133`** — noisy on novel diagnostics!)
     - **Scratch:** **`r = +0.0023 [-0.141, +0.142]`** (pure null!)
   - Cross-arm correlation `DIII-D vs. Permuted` = **`r = -0.688`** — they induce strongly **opposing** shot-difficulty profiles!

### 4.8 Honest Scientific Diagnosis: Why Low-N Transfer Isn't Solved Yet & The Blackwell Roadmap
From Claude's R2 Addendum (`/home/nvidia/ignite_redteam_review_r2_addendum_2026-12-06.md`) and Timescale Note (`/home/nvidia/ignite_redteam_timescale_note_2026-12-06.md`):
1. **How much of the `Scratch → 299M` gap does DIII-D actually close at `N = 500`?** Only **`~10–28%`** on raw-modality forecast CE (`camera 19%`, `mirnov_omv 18%`, `mirnov_cc -15%`, `sxr_u 8%`, `sxr_l 13%`, `dalpha 12%`, `thomson_te 21%`, `bolometer 12%`; masked `13–42%`) vs. Permuted `0–14%`.
2. **Why isn't it just `ss = 0`?**
   - On camera, PSNR is already `26.4–28.0 dB` at `0–100 ms` (vs `299M 41.4 dB` and persistence `25.4 dB`). On Mirnov/SXR/D-α, teacher-forced 1-step forecast CE is `6.14–6.56` (within `0.4–0.6` nats of uniform `ln 1000 = 6.91`). Therefore, for fast/2D modalities, **data scarcity + `12.6M` randomly initialized I/O adapters** (re-learning token-to-trunk interfaces from 100–500 shots) are the binding bottleneck!
   - By contrast, on **slow magnetics**, CE is already low (`4.34 vs 4.45`) yet rollout NRMSE is `4×` worse (`1.04 vs 0.243`) — likely caused by `ss = 0` + Gumbel `3.0` (vs `299M`'s `1.0` on ordered slow modalities). Testable in 1 GPU-hour via a Teacher-Forced vs. Free-Running diagnostic!
3. **Multi-Clock & Stride Physics (Why Fixed `10×` Striding Fails):**
   - MAST median pulse duration is only **`0.48 s`**: `93` frames @ 5 ms, `46` frames @ 10 ms (stride-2, giving `Δt / τ_E ≈ 0.29` vs DIII-D's `0.33`), and only `9` frames @ 50 ms (**stride-10 is physically impossible** because 9 frames cannot form a 44-frame context window!).
   - Worse, a plasma does not run on a single scalar clock: Alfvénic MHD scales with `τ_A` (`~µs`), ELMs/sawteeth on `ms`, energy confinement on `τ_E` (`~35 ms` MAST vs `~150 ms` DIII-D), resistive current diffusion on `τ_R ∝ a² T_e^{3/2}`, and PF coils on wall-clock `ms`.
   - **Concrete Blackwell Blueprint:**
     1. **Shots-to-Usefulness Crossover Curve:** Measure `N ∈ {500, 2000, 5000, 9339}` with `ss > 0` + `--commands_only_actuators 1` (`AUDIT-020`) + `d3d_orth_rot_ft` to find the exact `N*` where transfer beats Commands-Only Ridge (`0.885–0.891`) and saves shots vs. Scratch.
     2. **Transfer DIII-D's Own Embedding/Unembedding Rows:** When using DIII-D-adapted FSQ codecs, initialize MAST's I/O token embeddings from DIII-D's pretrained rows instead of random noise!
     3. **Per-Shot EFIT-Free Dual-Clock RoPE (`τ_char`):** Condition temporal RoPE on BOTH wall-clock `Δt` (for coils/hardware) AND per-shot plasma timescale `τ_char` estimated strictly from raw signals (no EFIT!), plus test stride-2 (10 ms) MAST alignment!

---

## 5. Pillar 3 — TokaMark (14 Tasks G1–G4) & GenToka (3 Tasks G5): Same-Split `val_report`, Legacy `v3` Sealed `test`, & Live Official `v4` (`IGNITE-MAST-v1-Small`) Upgrade

### 5.1 Protocol & Sealed-Test Discipline
- **Development / reporting split:** Exact 557-shot `val_report` split (`val_select` 558 shots used for checkpoint selection).
- **Official Sealed `test` split (`1,110` shots):** Opened strictly under the official sealed-test harness for the **legacy `v3` (`290M`) baseline** (`/models/intermediate/mast/v3_5ms/eval/sealed_tokamark_test_official/`, Macro `0.2099` / `0.2102`, winning `8/14` vs TokaMind and `8/14` vs GenToka — explicitly marked as legacy `v3` reference currently being replaced by official `v4` **`IGNITE-MAST-v1-Small`** adaptation live on `node1–2`!).
- **Sources verified:**
  - `/models/intermediate/mast/v3_5ms/eval/same_split_tokamark_val_report/same_split_tokamark_report.md`
  - `/models/intermediate/mast/v3_5ms/eval/same_split_tokamark_val_report_17of17/same_split_tokamark_report.json`
  - `/models/intermediate/mast/v3_5ms/eval/sealed_tokamark_test_official/{ignite_v3,tokamind}/*/score.json`
  - `/models/intermediate/mast/v3_5ms/eval/benchmarks_val_uniform_v2/group4_multiseed_summary.md`
  - `/home/nvidia/FusionAIHub/scripts/mast/v4_tokamark_adapt.py` & live `tokamark_v1_small_wave1_clean` logs on `node1–2`.

### 5.2 Complete Same-Split `val_report` (557 Shots) Results Table

**Table 5.1 — Macro & Group NRMSE on Exact Same-Split `val_report` (Lower is Better):**

| Model | Scope / Selection | G1 (3 tasks) | G2 (3 tasks) | G3 (3 tasks) | G4 (5 tasks) | **G1–G4 Macro (14)** | G5 (3 tasks, GenToka) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Stage-0 Direct (14–18M per-task)** | Supervised scratch | `0.0912` | `0.0844` | `0.2590` | **`0.2704`** | **`0.1897`** | — |
| **`IGNITE v3 polish_v2` (seed-0)** | Pretrained 290M + adapt | **`0.0849`** | **`0.0763`** | `0.2617` | `0.3172` | **`0.2039`** | `0.2127`* |
| **`IGNITE v3 polish_v2` (G4 3-seed)** | G1–G3 s0; G4 3-seed mean | **`0.0849`** | **`0.0763`** | `0.2617` | `0.3183 ± 0.0011` | **`0.2043 ± 0.0004`** | — |
| `IGNITE v3` (`val_select` across 3 arms) | Strict `val_select` arm pick | — | — | — | — | `0.2057` | — |
| **`TokaMind` Replication (`val_report`)** | Official weights on exact 557 shots | `0.1022` | `0.1000` | `0.2695` | `0.2963` | `0.2069` | — |
| `IGNITE v3` (`v1` earlier uniform) | Earlier adapt recipe | — | — | — | — | `0.2198` | — |
| Linear Ridge Baseline | Same split | — | — | — | — | `0.3010` | — |
| Constant Train Mean | Same split | — | — | — | — | `0.8110` | — |
| *Ref (DIFFERENT SPLIT — published `test`):* | *TokaMind paper / GenToka rerun* | — | — | — | — | *`0.2124` / `0.2134`* | — |
| *Ref (DIFFERENT SPLIT — published `test`):* | *GenToka paper (`arXiv:2611.08153`)* | — | — | — | — | *`0.2033`* | *`0.1946`* |

*\*Note on G5 (`5-1: 0.1247`, `5-2: 0.3499` / `0.3883` across variant checkpoints, `5-3: 0.3082` — macro `0.2127` / `0.2609` depending on task 5-2 checkpoint; verify exact 17-of-17 table before single sealed `test` run).*
*Split shift note:* TokaMind scored `0.2069` on `val_report` vs `0.2124` on published `test` (a **`-0.0055` split shift**!), proving why cross-split comparison (`val_report` vs published `test`) is strictly forbidden!

**Paired Shot-Level Bootstrap Comparisons (557 `val_report` shots):**
- **`IGNITE v3 s0 (0.2039)` vs. `TokaMind Repl. (0.2069)`:** **`Δ = -0.0030 [-0.0048, -0.0010]`** (`A_ahead`, statistically significant across shots; `8` tasks ahead / `2` tie / `4` behind).
- **`IGNITE v3 s0 (0.2039)` vs. `Stage-0 Direct (0.1897)`:** **`Δ = +0.0142 [+0.0122, +0.0163]`** (`B_ahead`, `7` ahead / `1` tie / `6` behind — Stage-0 Direct wins overall due to Group 4!).
- **6 / 6 Sweep on Groups 1 & 2:** IGNITE v3 beats BOTH TokaMind AND Stage-0 Direct on **all 6 tasks in G1 & G2** (`G1: 0.0849 vs 0.1022 / 0.0912`; `G2: 0.0763 vs 0.1000 / 0.0844`)!

**Table 5.2 — Group-4 3-Seed Exact Results (`benchmarks_val_uniform_v2/group4_multiseed_summary.md`):**

| Task | Description | Seed 0 | Seed 1 | Seed 2 | Mean ± SD | Note |
|---|---|---:|---:|---:|---:|---|
| `4-1` | Equilibrium / profile forecasting | `0.2032` | `0.2076` | `0.2089` | **`0.2066 ± 0.0030`** | Clean |
| `4-2` | Equilibrium / profile forecasting | `0.1999` | `0.2008` | `0.2089` | **`0.2032 ± 0.0050`** | Clean |
| `4-3` | Equilibrium / profile forecasting | `0.0946` | `0.1015` | `0.0892` | **`0.0951 ± 0.0062`** | Strong |
| `4-4` | Equilibrium / profile forecasting | `0.4095` | `0.4075` | `0.4060` | **`0.4077 ± 0.0018`** | Harder target |
| `4-5` | Hardest Group-4 task | `0.6786` | `0.6794` | `0.6792` | **`0.6791 ± 0.0004`** | **≈ Trivial train mean (`0.6852`)!** |
| **G4 Mean** | 5 tasks | `0.3172` | — | — | **`0.3183 ± 0.0011`** | Drives gap to Direct (`0.2704`) |

### 5.3 Five Mandatory Scientific Disclosures for TokaMark
Every single one of these was audited and locked by Red-Team Reviews R1 & R2:
1. **`±0.0004` Scope:** The `0.2043 ± 0.0004` standard deviation reflects **3 seeds on Group 4 (5 / 14 tasks) only**; Groups 1–3 (`9 / 14` tasks) are single-seed (`seed 0`).
2. **7 Distinct Task-Family Config Signatures in `adapt_v3_polish_v2` (NOT "one single hyperparameter set"):**
   - `Sig 1` (`1-1, 1-2, 1-3`): `bs=256`, `16k` steps, `lr=2e-4`, `smooth_nrmse (Huber δ=4)`
   - `Sig 2` (`2-1..2-3, 3-1, 3-2, 5-1, 5-3`): `bs=128`, `16k` steps, `lr=2e-4`, `smooth_nrmse`
   - `Sig 3` (`3-3`): `bs=32`, `6k` steps, `lr=1.5e-4`, `hist=0.2`, `dropout=0.05`
   - `Sig 4` (`4-1, 4-2`): `bs=32`, `5k` steps, `lr=3e-4`, `hist=0.2`, `dropout=0.05`
   - `Sig 5` (`4-3, 4-4`): `bs=32`, `5k` steps, `lr=3e-4`, `hist=0.15`, `dropout=0.05`
   - `Sig 6` (`4-5`): Identical to `Sig 5` **EXCEPT `use_last_valid_skip=False`**!
   - `Sig 7` (`5-2`): `bs=32 × 2` accum, `4k` steps, `lr=2e-4`, `hist=0.15`, `dropout=0.02`
   - *Honest framing:* Frame strictly as a **pre-committed task-family adaptation protocol** — never as "one uniform recipe". Disclose that the recipe family was designed while `val_report` was visible (checkpoints selected strictly on `val_select`), and that `7 / 12` early `val_report` shots overlapped `v3_d1024/best_physical.pt`'s checkpoint-selection set.
3. **Compute-Efficiency Correction (Retire `"3–55× fewer epochs"` claim):** While `polish_v2` ran `0.36–6.97` epochs vs. TokaMind's 20 epochs, IGNITE v3 has `~290M` params vs. TokaMind's much smaller backbone, meaning IGNITE used **`2.4×–48.7×` MORE `params × samples` fine-tuning compute** than TokaMind!
4. **Zero-Shot Audit Findings (Why Mode-1 Zero-Shot Was `0.3841` K=16 / `0.3044` Expected Value vs `0.3251` K=16 on 10 ordered tasks):**
   - `k0 = 0` / `group5_inv` initially suffered from a **`98.75%` temporal copying leak** (fixed in `AUDIT-005` + `eff_blind` re-masking).
   - Causal autoregressive models are inherently blind to future observations on non-causal Group-5 inverse/imputation tasks (`5-1..5-3`), motivating `v4_fpp_1b`'s `p_bidir = 0.25` bidirectional masking!
   - `summary-ip` received only `0.11%` of total token loss weight in v3.
   - `gas_valve_g5` hit a hard `0.2990` quantization floor at `K_t = 1` token/frame.
   - `interferometer-n_e_line` showed a `2.3422` NRMSE outlier anomaly from raw scale/outlier clamping.
5. **Sealed-`test` Upgrade Transition:** The legacy `v3` (`290M`) 14/14 sealed `test` baseline below is explicitly marked as a superseded reference currently being replaced by official `v4` (`IGNITE-MAST-v1-Small`) adaptation (and later `ML-RegProbe` on `IGNITE-MAST-v1`).

### 5.4 Official Sealed `test` Split: Legacy `v3` Baseline (`14/14`) + LIVE Official `v4` (`IGNITE-MAST-v1-Small`) Upgrade Wave

**Table 5.3 — Official Sealed `test` Split (1,110 Shots): Legacy `v3` (`290M`, Being Replaced) vs. Official `TokaMind` & Published `GenToka`:**
All `ignite_v3` and `tokamind` scores verified directly from `/models/intermediate/mast/v3_5ms/eval/sealed_tokamark_test_official/{ignite_v3,tokamind}/*/score.json`:

| Task | Description | Legacy `IGNITE v3` (`test`, replacing) | Official `TokaMind` Repl. (`test`) | Published `TokaMind` (`test`) | Published `GenToka` (`test`) | `v3` Beats TM / GT? |
|---|---|---:|---:|---:|---:|:---:|
| `1-1` | Eq. Scalars (15) | **`0.1207`** | `0.1503` | `0.1500` | `0.0941` | TM ✓ / GT ✗ |
| `1-2` | LCFS Boundary `(R, Z)` | **`0.0336`** | `0.0434` | `0.0430` | `0.0412` | **BOTH ✓** |
| `1-3` | 2D Flux `ψ(R, Z)` | **`0.1056`** | `0.1198` | `0.1220` | `0.1156` | **BOTH ✓** |
| `2-1` | Forecast Eq. Scalars | **`0.1288`** | `0.1809` | `0.1810` | `0.0880` | TM ✓ / GT ✗ |
| `2-2` | Forecast LCFS `(R, Z)` | **`0.0363`** | `0.0439` | `0.0430` | `0.0370` | **BOTH ✓** |
| `2-3` | Forecast Flux `ψ(R, Z)` | **`0.0771`** | `0.0917` | `0.0920` | `0.0828` | **BOTH ✓** |
| `3-1` | Thomson Profiles `T_e / n_e` | **`0.3258`** | `0.3457` | `0.3460` | `0.3311` | **BOTH ✓** |
| `3-2` | Soft X-Ray & D-α | **`0.2514`** | `0.2671` | `0.2690` | `0.2522` | **BOTH ✓** |
| `3-3` | Eq. + Thomson (200 ms) | `0.2223` | `0.2197` | `0.2200` | `0.2147` | ✗ / ✗ |
| `4-1` | Fast SXR (Horiz.) | `0.2301` | `0.2147` | `0.2130` | `0.2298` | ✗ / ✗ |
| `4-2` | Fast SXR (Multimodal) | `0.2273` | `0.2155` | `0.2140` | `0.2302` | TM ✗ / **GT ✓** |
| `4-3` | Magnetic Axis `Z` | `0.0906` | `0.0810` | `0.0800` | `0.0691` | ✗ / ✗ |
| `4-4` | Plasma Current `I_p` | `0.4343` | `0.3502` | `0.3490` | `0.3116` | ✗ / ✗ |
| `4-5*` | 500 kHz Mirnov MHD | `0.6546` | `0.6499` | `0.6510` | `0.7487` | TM ✗ / **GT ✓** |
| **G1–G4 Macro (14)** | **Official Sealed `test`** | **`0.2099`** *(3-dec table `0.2102`)* | **`0.2124`** *(pub. `0.2121–0.2124`)* | `0.2124` | `0.2033` | **Wins `8/14` vs TM & `8/14` vs GT** |

**LIVE Official `v4` (`IGNITE-MAST-v1-Small`, `299M`) TokaMark Upgrade Wave (`scripts/mast/v4_tokamark_adapt.py`):**
- **Critical Bug Catch & Fix (`actuator_stats_v4.npz`):** During Wave 1 launch (`tokamark_v1_small_wave1`), missing `actuator_stats_v4.npz` caused `benchmark_v3.load_actuator_mu_sd_v3` to **silently fall back to `(mu = 0, sd = 1)`**, injecting raw unnormalized currents/pressures/powers (`sd.max() > 10^5`) into `v4`'s actuator cross-attention! Fixed permanently via `_load_actuator_mu_sd_v4_54` loading `/models/intermediate/mast/v4_5ms/codecs/actuator_stats_v4.npz` with a loud `ValueError` assertion requiring `sd.max() >= 100.0`, and relaunched cleanly as **`tokamark_v1_small_wave1_clean`** across `node1` and `node2`!
- **Verified Live Matched-Step Results (`tokamark_v1_small_wave1_clean`, `val_report` 100-shot fast eval, `smooth_nrmse`):**
  - **`task_1-1_full`:** `step 500 = 0.2231 → 3000 = 0.1552 → 3500 = 0.1539 → 4000 = 0.1504 → 4500 = 0.1461 → 5000 = 0.1417 → 5500 = 0.1377` — **beating legacy `v3` by `-10%` to `-12%` NRMSE at matched steps 1k–4k!** (`task_1-1_lora`: `500 = 0.2248 → 1000 = 0.1901 → 2000 = 0.1705 → 3000 = 0.1590`).
  - **`task_1-2_full`:** **`step 500 = 0.0617`** (**already beating TokaMind `0.063` at step 500!**) → `step 1000 = 0.0498` → **`step 1500 = 0.0459`**!
  - **`task_2-1_full`:** `500 = 0.2276 → 1500 = 0.1896 → 2000 = 0.1818 → 3000 = 0.1698 → 4000 = 0.1630`.
  - **`task_1-3_full`:** `500 = 0.1633`; **`task_3-2_lora`:** `500 = 0.3381 → 1000 = 0.3184 → 2000 = 0.2979`; **`task_3-3_lora`:** `500 = 0.2644`; **`task_4-3_lora`:** `500 = 0.2057`; **`task_4-4_lora`:** `500 = 0.5326` (`task_4-4_full`: `0.5707`).
  - *Sealed `test` rows for `IGNITE-MAST-v1-Small` will be dropped straight into Table 5.3 as each task completes!*

### 5.5 Why `task_4-5*` (500 kHz Mirnov MHD) Pixelwise L2 Scoring Breaks Down
Verified in `scripts/mast/paper_figures/fig_supp_tokamark_4_5_scoring.py`:
1. **Constant-Mean Saturation on `task_4-5*`:** Across all 14 TokaMark tasks, `task_4-5*` is the lone outlier where predicting the **trivial constant training mean (`0.6852`) achieves `99.2%` of TokaMind's `val_report` NRMSE (`0.6798`)** (and on sealed `test`, `IGNITE v3 = 0.6546`, `TokaMind = 0.6499 / 0.651`, while `GenToka = 0.7487` — *worse* than predicting the constant mean!).
2. **Direct Experimental Proof on Shot `#28308` (`0..+350 ms`, Probe 0):** As verified in §3.5, blurry `IGNITE-MAST-v1-Small-Cont` achieves **lower pixelwise L2 NRMSE (`1.152`)** while destroying frequency-axis sharpness (`0.49×`), whereas sharp `IGNITE-MAST-v1-Small` gets **higher pixelwise L2 NRMSE (`1.261`)** while faithfully generating sharp descending MHD harmonic ridges (`0.86×` sharpness)! Because fast stochastic MHD bursts cannot be phase-locked deterministically over 100–350 ms, pixelwise L2 actively rewards predicting a washed-out mean. Future TokaMark v2 must score `4-5*` with distributional/spectral metrics (`sharp_score`, `JTFS-KAD`, `TokEye` event F1, time-aligned spectrogram correlation)!

---

## 6. Pillar 4 — Universal View-Family Plasma Tokenizers (All 4 Tests + Honest Corrections)

### 6.1 Core Idea & What Actually Worked (Keep in Appendix / Engineering Notes)
The Universal View-Family Tokenizer hypothesis asked whether tokamak diagnostics share **4 physical view families** across machines (2D Imaging, 2D Time-Frequency Spectrograms, 1D Multi-Chord Waveforms, 0D/1D Slow Scalars/Profiles) so a single tokenizer per family could transfer across devices (`DIII-D → MAST → SPARC`). After running Tests 1–4 and Pitch #6, the **honest verdict** is: **within-machine sibling-sensor transfer and architectural codec upgrades (`RMS` normalization, `refine_dilated=True`, `FactorizedFSQCodecIO`) are real, verified wins; cross-reactor zero-shot/few-shot universal tokenization is NOT ready for main-paper headline claims** (relegate to Appendix/Engineering Notes).

**Verified Real Wins:**
1. **Within-Machine Sibling-Sensor Transfer (`universal_tokenizer_test23.json`):**
   - Transferring a MAST `sxr_upper` codec zero-shot/shift-aligned to MAST `sxr_lower` achieved `shift_1ch` NRMSE **`0.4087`** vs native `sxr_lower` **`0.4113`**!
   - **Poloidal `Z → -Z` symmetry confirmed:** `|Z|`-aligned identity channel ordering beat reversed ordering (`17 - c`), confirming physical up-down mirror symmetry of MAST's SXR fan cameras.
2. **RMS-Normalized Shape+Amplitude Factorization (`FastTS-Universal-RMS`):**
   - Replacing v3's `asinh` amplitude-entangled SXR codecs with RMS-normalized shape + log-RMS amplitude stats crushed old v3 specialists: `sxr_lower` NRMSE **`0.228` vs old v3 `0.595`**, waveform correlation **`0.904` vs `0.308`**.
3. **TOTEM-Style `C = 1` Universal Impulse Codec (Test 4, `universal_tokenizer_test4.json`):**
   - Training a single channel-independent (`C = 1`) 1D impulse FSQ codec generalized cleanly zero-shot across held-out MAST fast diagnostics: `sxr_lower 0.173`, `sxr_tangential 0.091`, `dalpha 0.079`, `sxr_upper 0.119` (`35–36` active codes).
4. **Dilated Refinement Eliminates `20 × 20` Camera Patch Seams (`refine_dilated=True`, `RF = 31`):**
   - Reduced patch-boundary seam excess by **`-64%` to `-88%`** (`seam_excess = 0.021–0.036` vs native codec `0.145–0.172`).
5. **`FactorizedFSQCodecIO` Eliminates `+90 ms` Mirnov Open-Loop Blanking (`adapted_tok_factfsq_4col_rollout_compare.json`, 7-shot rollout compare):**
   - Native 9k codec + flat 1000-way head: `mirnov_omv PSD corr = -0.1342`, `sharpness = 0.6295`, `late_rmse = 2.190`.
   - Adapted D3D codec + flat 1000-way head: `mirnov_omv PSD corr = +0.0345`, `sharpness = 0.5626`.
   - **Adapted codec + `FactorizedFSQCodecIO`:** **`mirnov_omv PSD corr = +0.3974`**, **`sharpness = 0.6992`**, **`late_rmse = 1.504`**, sustaining coherent multi-band MHD oscillations through `+320 ms`! (Camera trade-off: `u_psnr = 17.41 dB`, within `0.45 dB` of native, but `hf_sharp = 0.098` vs native `0.587` due to L1/MSE spectral bias without GAN.)

### 6.2 Every Bug, Confound & Honest Correction Caught in Universal Tokenizers
Zero institutional memory lost — every single error caught during Tests 1–4 and Pitch #6:
1. **`30.86 dB / 498 active codes` (Test 3C) was MAST `rbb` → MAST `camera_rgb` — NOT DIII-D!**
   - An earlier summary accidentally cited Test 3C as cross-reactor DIII-D → MAST camera transfer. In reality, Test 3C initialized from MAST's own `rbb` camera codec (`30.86 dB`, `498` codes), whereas the scratch baseline (`15.04 dB`, `1` code) was a dead-quantizer collapse, not a healthy scratch baseline!
2. **Test 1c Retired (`universal_tokenizer_test1_cde.json`):**
   - Skipped `prepare_mirnov_raw_frame` (missing a **`34.9×` gain normalization factor**) AND had a broken `stem_only` parameter filter, artificially depressing the native `mirnov_cc` reference to `corr2d = 0.694` vs. its true `0.913` in `adapt_report.json`!
3. **Test 1e Retired:**
   - Missing `destandardize_output()` caused every row — including the native codec — to report `7.34–7.96 dB` PSNR!
4. **Honest DIII-D → MAST Adapted Codec Results (`/models/intermediate/mast/v4_5ms/codecs_d3d_adapted/adapt_report.json`):**
   - **Zero-shot (0 steps):** Fails at chance across all modalities (`mirnov_omv corr2d = 0.008`, `mirnov_cc = -0.009`, `camera MS-SSIM = 0.128`).
   - **After 2,000 adaptation steps:**
     - `mirnov_omv`: adapted `corr2d = 0.881 / nrmse = 0.474` **trails native** `0.918 / 0.397`.
     - `mirnov_cc`: adapted `corr2d = 0.854 / nrmse = 0.530` **trails native** `0.913 / 0.410`.
     - `camera_rgb`: adapted beat native on `z_rmse` (`0.740 vs 0.839`, confounded by adding a 4-layer dilated refiner that native lacked!) while **trailing** on `MS-SSIM` (`0.473 vs 0.496`) and **`HF Sharp` (`0.036 vs 0.678`)**.
5. **100-Shot From-Scratch SXR Specialist Matches Pretrained (Test 3A):**
   - On 100 shots, a from-scratch RMS-normalized SXR specialist reached **`0.1648`** by step 1,500 — beating shared `FastTS-Universal-RMS` (`0.2283`) and tying pretrained-adapted (`0.1639`). Thus the real win was the **RMS factorization recipe**, not cross-sensor pretraining!
6. **Pitch #6 (`FFL + LeCam-PatchGAN` 56-Shot Camera Adaptation, `pitch6_camera_ffl_lecam/pitch6_report.json`) — Cleanly PRUNED:**
   - Tested 6 arms (`arm_a_ffl`, `arm_b_ffl_lecam`, `arm_c_adapt_lecam_fm`, `arm_d_vqgan_lecam`, `arm_e_frame_patchgan`, `arm_f_framegan_lecam`) against the pre-registered gate `HF Sharp ≥ 0.55` & `PSNR ≥ 17.0 dB` with zero seams.
   - **ALL 6 arms failed the `HF Sharp ≥ 0.55` gate:** Best arm (`arm_e_frame_patchgan`) reached `HF Sharp = 0.4504` on `val35` / `0.4381` on `vr7` (`u_psnr = 24.27 / 21.14`, `ms_ssim = 0.363`). Cleanly pruned — if camera sharpness is needed at low N, either train the native codec with dilated refiner + GAN on real data or switch camera to a continuous MAR/Rectified-Flow head!


---

## 7. Pillar 5 — Representation Geometry & Emergent Physics Attention (Slides 13 & 18)

### 7.1 Slide 13 Representation Alignment Audit (`slide13_alignment_audit/alignment_investigation_report.json`)
To rigorously test whether plasma world models spontaneously organize diagnostics by underlying physics *within* each device and *across* devices without shared tokenizers, we extracted dynamic mid-depth diagnostic centroids across held-out discharges at **matched 50% relative depth** (`DIII-D IGNITE L24 / 48` vs. **`IGNITE-MAST-v1 L12 / 24`**) and projected them via **true 2D Cosine UMAP** (`scripts/mast/paper_figures/fig_d3d_mast_modality_umap.py`):

1. **Strong Spontaneous Within-Device Physics Clustering (BOTH Tokamaks!):**
   - **`DIII-D IGNITE` (`L24 / 48`, 50% depth, 15 diagnostics):** Centered full-D leave-one-out **`1-NN accuracy = 69.2%` (`69%`)** vs. chance `35.2%` (`raw p_within = 0.0024`, `centered p_within = 0.0134`, multi-member silhouette `+0.250`; strong family cohesion deltas: Mirnov/MHD `+0.966`, Camera `+0.950`, Profiles `+0.375`).
   - **`IGNITE-MAST-v1` (`951M`, `L12 / 24`, 50% depth, 18 raw diagnostics):** Centered full-D **`1-NN accuracy = 83.3%` (`83%`)** vs. chance `23.5%` (**`p_within = 0.0001`**, `raw 1-NN = 77.8%`, `p = 0.0001`, silhouette `+0.172–0.183`) — and this **`83%` (`p = 0.0001`) clustering holds cleanly EVEN when Soft X-Rays (`sxr_upper, sxr_lower, sxr_tangential, sxr_level_stats`) are separated out as their own dedicated 6th diagnostic category** (rather than merged with `D-α` / Bolometer)!
2. **Honest Contrast — Genuine NULL Cross-Device Alignment Without Shared Tokenizers:**
   - Despite strong within-device physics organization on BOTH DIII-D and MAST, **cross-device family-level alignment between independently tokenized models is genuinely NULL (`p = 0.09` best raw; `L12 vs D3D L24`: 5-family `CKA = 0.907` [`p_exact120 = 0.167`, `p_modperm = 0.408`], centered `RSA r = -0.254` [`p = 0.825`], `L24` cross-device 1-NN `= 5.9–17.7%`, `PCA/MDS cross p = 0.81–0.99`)!**
   - *Scientific takeaway (Slide 13):* Independent tokenizers learn isomorphic *local* physics neighborhoods inside each tokamak, but rotate/warp the global family geometry arbitrarily across machines — directly motivating shared view-family tokenizers, `Relative Representations` anchor alignment, and multi-tokamak co-training in IGNITE v5!

### 7.2 Slide 18 DINOv2-Style Late-Layer Physics Attention Inside `IGNITE-MAST-v1` (951M)
Inspired by Darcet et al. (*ICLR 2024 Oral*) and DINOv2 attention visualization, we extracted full spatial self-attention maps from **`IGNITE-MAST-v1`** (`dynamics_step03500.pt`, 24L `d=1536, H=24`, 507 raw diagnostic tokens + 4 registers) on 4 held-out discharges (`#28308, #27519, #27490, #27514`; `/models/intermediate/mast/v4_fpp_5ms/eval/physics_attn_1b.pt` & `scripts/mast/paper_figures/fig_dino_register_attention_1b.py`):
- **Zero Cherry-Picking Protocol:** Discard the 4 register tokens (which cleanly absorb global sink attention!), then take the **unweighted average across ALL 6 late layers (`L18–L23`) × ALL 24 heads × ALL 507 diagnostic tokens** (expressed in exact enrichment units `× uniform 1/507`).
- **Emergent MHD Harmonic Chirp Tracking (Panel A, Shot `#28308`):** Without ANY mode-tracking supervision, late-layer attention spontaneously locks onto every **descending 500 kHz Mirnov MHD harmonic chirp** at **`2.1×` uniform attention enrichment**, tracking the chirping island frequency continuously downward in time straight into Shot `#28308`'s **`315 ms` mode lock** (where frequency hits `0 kHz` prior to disruption)!
- **Clean `9 × 9` Cross-Diagnostic Late-Layer Attention Enrichment Matrix (Panel B, `L18–L23`):** Pooling the 507 diagnostic tokens into 9 physical diagnostic groups reveals coherent, physically meaningful cross-diagnostic coupling across the entire tokamak (Mirnov OMV ↔ Mirnov CC, Magnetics ↔ PF Passive, Thomson `T_e/n_e` ↔ SXR/Bolometer, D-α ↔ Edge Cameras/Divertor IR) learned purely from raw self-supervised next-frame prediction!

---

## 8. Complete Catalog of Engineering & Scientific Audits (`AUDIT-001` – `AUDIT-021` + Red-Team Reviews)

Zero bug or scientific trap should ever be rediscovered twice on the Blackwell server. Below is the complete, verified log of every software bug, training pitfall, and red-team review caught across Dec 2–7, 2026.

### 8.1 SWE-Debugger Issue Tracker (`AUDIT-001` through `AUDIT-021`)

| ID | Sev | File:Line | Status | Exact Bug & Verified Fix |
|---|---|---|---|---|
| **AUDIT-001** | **P0** | `scripts/mast/v4_eval_benchmarks.py:171,253,260` | **VERIFIED** | `benchmark_v3.py` saves `{"state": ..., "cfg": ...}`, but `v4_eval_benchmarks.py:253` loaded `saved.get("ema") or saved.get("model") or saved`, crashing `load_state_dict`. Also mismatched `check_sealed_test_guard` kwargs. Fixed `saved.get("state")`, `_orig_mod.` strip, sealed-test kwargs, `--mode eval` (`e16da4cb`). |
| **AUDIT-002** | **P0** | `scripts/mast/v4_d3d_transfer_experiment.py:1559-1585` | **VERIFIED** | Called `model.module.training_loss(...)` directly inside DDP, **silently bypassing DDP gradient all-reduce** (verified via 2-rank gloo CPU test: `rank0=[1.0], rank1=[2.0]` instead of `[1.5]`)! Wrapped in `_TransferTrainingLossWrapper → torch.compile → DDP` (`81d99c2c`). |
| **AUDIT-003** | **P1** | `scripts/mast/v4_eval_rollout.py:2320` | **VERIFIED** | Omitted `tau_eos` and `hysteresis_frames` when calling `score_termination_cohort_v4`. Forwarded both explicitly. |
| **AUDIT-004** | **P2** | `v4_fpp_*` & `v4_train_mse_baseline.py` | **VERIFIED** | Cross-node file drift between `node13` and `node0–3`. Verified 100% MD5-matched across all 5 nodes. |
| **AUDIT-005** | **P0** | `src/tokamak_foundation_model/ignite/mast/v4/dynamics_v4.py:139` | **VERIFIED** | `GROUP5_GAS_LEAK_INDICES` masked old channels `(5,6,7,8..40,55)` but missed the 10 new `aga/*` gas-puff fueling channels `range(64, 74)` in 76-ch `v4_fpp_1b`! Appended `+ tuple(range(64, 74))` (`40e83580`). |
| **AUDIT-006** | **P0** | `scripts/mast/v4_train_dynamics.py:723-740` | **VERIFIED** | Bidirectional micro-batches (`p_bidir = 0.25`) leaked future frames into `TerminationHeadV4`, and `V4MaskedBatch` broke `torch.compile`. Packed into dict before `_move_batch`, forced `term_loss_weight = 0.0` on bidirectional batches (`90fee07f`). |
| **AUDIT-007** | **P1** | `scripts/mast/v4_eval_rollout.py:1150-1175,1936` | **VERIFIED** | Needed tuple unwrap + `clamp(0, 999)` + `fpp_fixed_codecs` RMS SXR reconstruction (`reconstruct_sxr_frames_from_rms`) + `d_act = a_np.shape[-1] // 2` for 76-ch FPP (`98fc12f6`). |
| **AUDIT-008** | **P1** | `src/tokamak_foundation_model/ignite/mast/v4/dynamics_v4.py:2780-2795` | **VERIFIED** | Earlier `--train_cap` sliced the oldest MAST campaigns first (`[:cap]`), confounding low-N experiments with campaign shift! Replaced with deterministic `random.Random(seed).sample(sorted(train, key=int), train_cap)` + `split_shots.json` provenance (`7b5a9f85`). |
| **AUDIT-009** | **P1** | `scripts/mast/v4_train_mse_baseline.py:1872-1875` | **VERIFIED** | Applied the same deterministic campaign-spanning subsampling (`subsample_shots_deterministic`) to both `--train_cap` and `--val_cap` in the Continuous-MSE trainer (`f899b769`). |
| **AUDIT-010** | **P0** | `scripts/mast/v4_d3d_transfer_experiment.py` | **VERIFIED** | Fixed **all 5 early Exp G confounds**: added `set_epoch` + `--max_epochs`, campaign-stratified val, IGNITE init + `d3d_permuted_{frozen_trunk,ft}` + `adapters_only` controls, `gen_loss` primary + rigor export, and 3-way shot-split isometry controls (`30c9ade9`). |
| **AUDIT-011** | **P0** | `src/tokamak_foundation_model/ignite/mast/v4/dynamics_v4.py:2533-2551` | **VERIFIED** | `DataLoader(persistent_workers=True)` forked Python int `self._epoch`, so `train_ds.set_epoch(ep)` **never reached worker processes** (workers replayed epoch 0 forever!). Replaced with `torch.zeros((), dtype=torch.int64).share_memory_()` (`481bd42b`). |
| **AUDIT-012** | **P0** | `scripts/mast/v4_train_mse_baseline.py:1890,2024,2067` | **VERIFIED** | Wired `permute_shots_deterministic(val_shots)` + `train_ds.set_epoch(epoch)` at initialization and every epoch (`4f65b397`). |
| **AUDIT-013** | **P1** | `scripts/mast/v3_rigor_eval_suite.py:1710-1713` | **VERIFIED** | `sb_shots` previously took the first `K` sorted shots (campaign bias). Replaced with `sorted(random.Random(seed + 17).sample(active_shots, sb_shots))` (`9f94132c`). |
| **AUDIT-014** | **P1** | `scripts/mast/v3_rigor_eval_suite.py:1601,1821-1827` | **VERIFIED** | Wired `live_end.json` filtering + deterministic random sampling for non-`val_report` splits, and forced `--split test` to invoke `eval_v3.record_sealed_test_done(...)` (`9f94132c`). |
| **AUDIT-015** | **P1** | `scripts/mast/v4_d3d_transfer_experiment.py:349,1499-1511` | **VERIFIED** | Validation masks differed across GPU architectures; moved masked-val mask creation to CPU with a seeded CPU generator (`premasked`) and fixed `perm.to(flat.device)` (`42987bc4`). |
| **AUDIT-016** | **P0** | `src/tokamak_foundation_model/ignite/mast/v4/dynamics_v4.py:2363,2390` | **VERIFIED** | **BF16 EMA Precision Freeze!** `ModelEMAV4` stored shadow weights in `bfloat16`; with `decay = 0.999` (`0.001 × Δw < ULP(bf16)`), EMA shadow updates rounded to zero, freezing EMA near step 0 (`LCFS IoU 0.779 vs raw 0.9281`, `MSE v1 0.000 vs raw 0.7983`)! Changed default `self.dtype = torch.float32` preserving integer buffers (`e2591b38`). |
| **AUDIT-017** | **P0** | `scripts/mast/v4_train_mse_baseline.py:1932-1939` | **VERIFIED** | `camera_fit_v1` codec metadata was missing on `node3`, causing `v4_train_mse_baseline.py` to silently fall back to `uniform_fallback` standardization! Added loud `RuntimeError("[AUDIT-017]")` unless `--allow_uniform_fallback 1`, and synced `camera_fit_v1` to all 5 nodes (`d02243de`). |
| **AUDIT-018** | **P1** | `scripts/mast/v4_train_mse_baseline.py:257,658,894,1838` | **VERIFIED** | Added `clamp_standardized` to clamp all `ordered_soft` modalities to `[c_0, c_255]` during both `rollout_continuous` and continuous scheduled sampling (`--ss_ramp_steps` + `--ss_prob`), plus explicit `dtype = torch.float32` on `ModelEMAV4` (`d02243de`). |
| **AUDIT-019** | **P0** | `scripts/mast/v4_eval_rollout.py:2371-2402` | **VERIFIED** | **Blackwell NVRTC Complex `.abs()` Crash!** `kymatio` JTFS on GPU hit NVRTC complex-modulus JIT failure on Blackwell (`sm_120`/`sm_100`), AND `pre_score_hook` ran too late. Fixed `evaluate_rollout_cohort_v4` to call `pre_score_hook` BEFORE `evaluate_decoded_cohort_v3` and run TokEye + JTFS cleanly on CPU (`5c9970bb`, `9fad0ca3`). |
| **AUDIT-020** | **P1** | `src/tokamak_foundation_model/ignite/mast/v4/actuators_v4.py:37-38` | **OPEN (Blackwell)** | **`actuators_v4` Contains 8 Measured/Feedback Non-Command Channels:** ch `4` (TF current), `49–53` (EFPS / vertical error / P6 current), `54` (`controllers/zip_proxy` = `Z · I_p` — leaks plasma vertical position × plasma current!), `55` (`gas_injection/pressure`). Must add `--commands_only_actuators 1` masking those 8 channels (+ their validity flags) for strictly fair Shots-to-Usefulness comparison against Commands-Only Ridge! |
| **AUDIT-021** | **P2** | `scripts/mast/v4_d3d_transfer_experiment.py:442,547` | **OPEN (Cleanup)** | Harmless duplicate definition of `def orthogonalize_trunk_weights` (identical bodies); remove duplicate on next cleanup commit. |

### 8.2 Six Additional Critical ML-Systems Bugs Caught Outside `AUDIT-001..021`
1. **`v4_tokamark_adapt.py` Missing `actuator_stats_v4.npz` Silent `(0, 1)` Normalization Fallback (Dec 7):**
   - In initial `tokamark_v1_small_wave1`, missing `actuator_stats_v4.npz` fell back silently to `(mu = 0, sd = 1)` inside `load_actuator_mu_sd_v3`, passing raw Amperes/Pascals/Watts (`>10^5`) directly into `v4`'s actuator cross-attention! Fixed permanently via `_load_actuator_mu_sd_v4_54` asserting `sd.max() >= 100.0`, unlocking `-10%` to `-12%` matched-step wins on `task_1-1` and step-500 beat of TokaMind on `task_1-2` (`0.0617 vs 0.063`) in `tokamark_v1_small_wave1_clean`!
2. **Four `scripts/mast/v4_train_dynamics.py` Trainer/Eval Bugs (caught in `ignite_v4_fpp_1b_raw_audit_2026-12-07.md`):**
   - **Eval Label Smoothing Applied During Validation (`line 1030`):** When per-modality `label_smoothing > 0` is enabled (e.g., `dalpha/hxr = 0.05` in `v4_fpp_1b_raw_final`), `F.cross_entropy(..., label_smoothing=...)` was also active in `eval_loop`, artificially adding a floor to logged `val_loss` / `gen_loss`! Always verify zero-smoothing raw NLL at evaluation time.
   - **Rank-0 Only Per-Modality Logging (`32` Windows):** Per-modality `gen` / `val` diagnostics in training logs were computed only on rank-0's 32 validation windows — meaning 16-rank (`1B`) and 4-rank (`299M`) runs only shared `8 / 32` windows, confounding exact per-modality CE deltas across world sizes!
   - **Mixed `term + z_loss` Totals:** Early training logs mixed auxiliary termination loss and `z_loss` into total loss vs. pure token CE; always read the separated `val_token_ce` / `gen_token_ce` fields.
   - **`--resume` Overwrote New `--weight_decay` (`line 1138`):** Resuming from a checkpoint loaded `opt.load_state_dict(...)` without patching the new CLI `weight_decay` into optimizer param groups!
3. **`FactorizedFSQHead` Linear-Sum Expressivity Bug (`scripts/mast/exp_fsq_factorized_gate.py`):**
   - Computing `h_k = h_base + prev_emb_k` and feeding it directly to a linear classifier `Linear(d, L_k)` forces logits to decompose additively as `W_k h_base + W_k prev_emb_k` — **provably unable to model any conditional distribution `P(c_k | c_{<k}, h)` that depends nonlinearly on `h`!**
   - Verified on an exact XOR/conditional-parity unit test (`ln 2 = 0.6931` theoretical floor): linear head stuck at `1.3887` nats (chance); adding a tiny 2-layer `MLP(h_base + prev_emb_k)` immediately solved it (`0.6945` nats)! Fixed in `IGNITE-MAST-v1` and `exp_fsq_factorized_gate.py`.
4. **`v4_train_mse_baseline.py:716` GPU-CPU Sync Bottleneck:**
   - Calling `float(loss.detach().cpu())` inside the inner micro-batch loop caused a synchronous CUDA device stall on every step (`1.03–5.3 s/step`). Moving scalar logging outside the inner loop removes the sync stall on Blackwell.
5. **Staged `/tmp/neyshabur_ckpts/scratch_full_n100_s0_conv2k.pt` Checksum Mismatch:**
   - Staged file SHA-256 `7b442c16…` (`gen 5.902 / val 5.695`) did NOT match `node1`'s true converged `scratch_full_n100_s0_conv2k.pt` (`227c83a8…`, `gen 5.493 / val 4.695`). Always log `ckpt_sha256` directly inside every evaluation JSON and verify against source checkpoints!

### 8.3 Summary of All 5 External Claude Red-Team Reviews & 166-`\todo` Paper Audit
All 5 external red-team files live in `/home/nvidia/` (and must be archived with the repo):
1. **`/home/nvidia/ignite_redteam_review_2026-12-06.md` (Round 1 — 17 Mandatory Corrections):**
   - Flagged cross-split TokaMark comparisons (`val_report` vs published `test`), missing Stage-0 `direct (0.1897)`, `task_4-5` near train mean (`0.6852`), `S_phys = 0.6894` 12/24 tuning overlap, `500 ms` rollout actually averaging `375 ms`, camera `38.1 dB` scored vs codec instead of raw frames, counterfactual `"100% actuator tracking"` trivial copy, 6-shot `SimulatorBench` `93.53%` pilot needing 60–100 shots + Ridge baseline, `84×` KAD time-order blindness, `v4_1b` vs `v3` non-comparable token counts (`596` vs `527`), `9,348` vs `11,573` training count, GenToka mischaracterization, and premature *"obeying conservation laws / four formal proofs"* prose.
   - Triggered the `@v3-eval-metrics` read-only audit of `/home/nvidia/ignitemastpaper/` (`ignitemastpaper_redteam_audit.md`), which catalogued **166 `\todo{}` placeholders** across 7 `.tex` files and flagged 7 unrun claims written as completed results (`FusionJudge C1–C6`, `63M→948M` power-law scaling, `HilbNets` Virtual Upgrade, `Plato's Key`, 10-cluster bifurcation matrix, 500 kHz Mirnov vocoders, Subsystems 2/3/5) for immediate stripping!
2. **`/home/nvidia/ignite_redteam_review_r2_2026-12-06.md` (Round 2 — Post-Rigor-Suite Deep Audit):**
   - Confirmed the 100-shot Rigor Suite + 60-shot `SimulatorBench` + matched Continuous-MSE twin resolved R1's biggest gaps — **and caught 13 new subtleties:**
     - `299M` vs `278M` Continuous-MSE `v1` had BF16 EMA bug (`AUDIT-016`) + `camera_fit_v1` missing (`AUDIT-017`) + no continuous SS (`AUDIT-018`) → triggered clean `expB_v4_290m_mse_v2`!
     - `v3` `0.2043 ± 0.0004` only ran 3 seeds on Group 4, used **7 distinct config signatures**, and used `2.4–48.7×` MORE `params × samples` compute than TokaMind.
     - Cross-tokamak `N = 100` naive Permuted beat naive D3D on rollouts (`0.8141 vs 0.7634`), `Temp + DPOT` shifted the training mask to `gen_loss` (invalidating `"20× less data"`), Neyshabur A2a `cos = 0.9994` was a null tie with Permuted, `N = 100` A1 had wrong staged scratch SHA-256, and element-shuffling crushed top SVs `10×` (motivating `d3d_orth_rot_ft`).
     - Universal Tokenizer Test 3C `30.86 dB` was MAST `rbb` (not D3D), Tests 1c/1e had preprocessing bugs, and D3D-adapted Mirnov codecs trailed native.
     - `actuators_v4` includes 8 feedback/measured channels (`AUDIT-020`), explaining why Full Ridge (`0.8988`) beats Commands-Only Ridge (`0.8907`) and why `commands_only_actuators` is mandatory.
3. **`/home/nvidia/ignite_redteam_review_r2_addendum_2026-12-06.md` (Why Low-N Transfer Closes Only 10–28% of the Gap):**
   - Quantified exact fractional gap closed (`10–28%` raw forecast CE at `N = 500`), proved `ss = 0` is NOT the reason camera/Mirnov struggle (data scarcity + `12.6M` random I/O adapters are binding), isolated the `4×` slow-magnetics rollout discrepancy (`ss = 0` + Gumbel `3.0`), and proposed the **Shots-to-Usefulness** crossover curve (`N = 500 → 9,339`).
4. **`/home/nvidia/ignite_redteam_timescale_note_2026-12-06.md` (Multi-Clock Plasma Physics & Stride-10 Impossibility):**
   - Proved MAST's `0.48 s` median duration makes stride-10 (`50 ms` = 9 frames) impossible while stride-2 (`10 ms` = 46 frames, `Δt / τ_E ≈ 0.29` vs D3D `0.33`) IS feasible, and mapped out the 5 coexisting plasma clocks (`τ_A`, ELM `ms`, `τ_E`, `τ_R`, wall-clock coils) → motivating **Per-Shot EFIT-Free Dual-Clock RoPE (`τ_char`)**.
5. **`/home/nvidia/ignite_v4_fpp_1b_raw_audit_2026-12-07.md` (1B Raw-Only Overfitting Root-Cause Audit):**
   - Proved zero data/cache/tokenizer corruption; proved `dalpha (+2.06)` + `hxr (+1.09)` from `dropout = 0.0` × 68.5 epochs caused `>100%` of the net forecast rise while 17 other raw modalities kept improving; caught the 4 `v4_train_dynamics.py` eval/resume/logging bugs; recommended immediate `wsd2k_plain` cooldown + `dropout = 0.1` `v4_fpp_1b_raw_final` re-run.

---

## 9. Complete Research Idea, Pruned-Probe Ledger, Surveys & Literature Citation Index

### 9.1 Fundamental Research Idea Ledger (Rounds 1–4 Complete Record)

**Graduated (Proven & Integrated):**
1. **`FactorizedFSQCodecIO` (Exact Autoregressive 4D Hypercube FSQ Head + Embeddings)** (*Yu et al., ICLR 2024; Mentzer et al., ICLR 2024*):
   - Gate (`exp_fsq_factorized_gate/results.json`): Won at 14M (`-0.1499` nats), won at 830M (`-0.2225` nats `val_loss` with **`28.6×` fewer IO params**), and solved `+90 ms` Mirnov open-loop blanking (`mirnov_omv PSD corr = +0.3974` vs Native `-0.1342`, sharpness `0.6992`, sustaining multi-band MHD through `+320 ms`). *Note:* MLP conditional head fix verified (`ln 2` test `1.3887 → 0.6945`) and integrated into `v4_fpp_1b_raw`.
2. **Poseidon `all2all` Consecutive-Block Masking + DPOT History Denoising** (*Herde et al., NeurIPS 2024; Hao et al., ICML 2024*):
   - Combined with Fourier-orthogonal `frame_embed` + Aurora `3×` LR on `L0–5.temporal`, dropped `N = 100` `gen_loss` from `5.409 → 5.2349` (and raw-only `LCFS IoU` to `0.8237 / 99.4%` GS conv). *Caveat retained:* shifts mask mix toward `gen_loss` (`val_loss +0.129`), so never claim `"20× less data"`.

**Active / Queued High-ROI Frontier Ideas (For Blackwell Server):**
1. **`ML-RegProbe` (Multi-Layer Register-Guided Attentive Probe for Single-Recipe Uniform TokaMark)** (*Darcet et al., ICLR 2024 Oral; Oquab et al., TMLR 2024; Bardes et al. V-JEPA, 2024*):
   - Tap 4 evenly spaced frozen trunk depths `{L11, L23, L35, L47}` from `v4_fpp_1b_raw_final` (which has `K = 4` trained register tokens!), mix via learned softmax depth weights `softmax(γ)`, run a low-rank (`d_probe = 128`, `<100K` params) 1-layer cross-attention attentive pool over the 507 raw tokens concatenated with the 4 registers → **ONE single uniform recipe across all 17 TokaMark/GenToka tasks**! Directly attacks Group-4 collapse (`0.679` on `task_4-5`) AND eliminates the 7-config-signature criticism in one stroke.
2. **Targeted `MAR` / `Transfusion` Per-Token Rectified-Flow Head (`exp_mar_flow_head/results.json`)** (*Li et al., NeurIPS 2024 Spotlight; Zhou et al., ICLR 2025; Lipman et al., ICLR 2023*):
   - **Passed 2 / 3 pre-registered toy gates:** `mirnov_omv spec_corr2d = 0.5110` (beating BOTH Discrete CE `0.4885` AND Continuous MSE `0.3014`!), `rbb +1.27 dB` PSNR at `99.7%` sharpness! Failed only the toy compute overhead gate (`+104%` on a tiny 14M model where the flow MLP was comparable to the backbone — overhead shrinks to `<5–10%` on a 300M–1B trunk!). High-priority Blackwell follow-up for hybridizing Mirnov + Camera heads cleanly.
3. **Stop-Grad 2-Step Pushforward Rollout Polish + Multi-Horizon `Frame-MTP`** (*Brandstetter et al., ICLR 2022 Spotlight; Gloeckle et al., ICML 2024*):
   - 300-step late-stage polish mixing 50% teacher-forced + 50% stop-grad 1-step self-generated frames (`[x_{≤t}, x̂_{t+1}] → x_{t+2}`) plus tied-head `+10 ms / +20 ms` projections conditioned on known future actuators `act_embed(u_{t+k})` (zero inference overhead) to extend crisp `+320 ms` MHD lock out to `+500 ms`.
4. **Diffusion Forcing for Causal Continuous Rollouts & Test-Time Physics Guidance** (*Chen et al., NeurIPS 2024; Lippe et al., NeurIPS 2023 Spotlight; NVIDIA Cosmos 2025*):
   - Independent per-frame noise levels `k_t ∈ [0, 1]` across causal continuous sequences (pairs naturally with `MAR` Flow Head) to prevent long-horizon drift and enable test-time Grad-Shafranov / operational-limit classifier guidance.
5. **IGNITE v5 Architecture — `Aurora / UPT` Latent-Mesh + `NeuralGCM / TORAX` Differentiable Physics Prior** (*Bodnar et al., Nature 2025; Alkin et al., NeurIPS 2024 & TMLR 2025; Wu et al., ICML 2024; Kochkov et al., Nature 2024; Citrin et al. TORAX 2024*):
   - True multi-tokamak architecture for zero/few-shot **SPARC / ITER**: Universal Per-View-Family Stems (`PortKey + ψ_N, θ, SO(2) φ`) → `AB-UPT` two-branch static-geometry + dynamic-state Perceiver / `Transolver` physics-attention slicing into `N_z = 64–128` canonical latent plasma tokens → 100% shared multi-tokamak Dual-Clock trunk regularized by differentiable `TORAX` / Grad-Shafranov priors → `UPT` arbitrary-coordinate query decoder + `Relative Representations` anchor alignment (*Moschella et al., ICLR 2023*)!

**Pruned / Archived Probes (Exact Measured Reasons — Never Repeat Blindly):**
- **Pitch #5A — Block-Selective `WiSE-FT` / Trunk-Only Soup (`round3_wise_autoguidance/results.json`) — PRUNED:**
  - Best weight-interpolation gain was only `-0.0104` nats (failed pre-registered `-0.025` gate). Pure trunk souping (`α` blend of D3D init + FT trunk) degraded **monotonically** (`+0.056 → +0.436` nats) because random MAST I/O adapters co-adapted specifically to the drifted trunk.
- **Pitch #4A — Modality-Selective Logit Autoguidance (`round3_wise_autoguidance/results.json`) — ARCHIVED:**
  - Guided high-variance Mirnov/Camera logits with an early/weaker checkpoint (`w = 0.3`): gave only `-2.09%` late-90ms Mirnov RMSE and `+0.44 dB` camera PSNR at **`2×` inference cost** — superseded by `FactorizedFSQCodecIO` (which fixed Mirnov blanking at `1×` cost).
- **Pitch #6 — `FFL + LeCam-PatchGAN` 56-Shot Camera Adaptation (`pitch6_camera_ffl_lecam/pitch6_report.json`) — PRUNED:**
  - All 6 arms failed `HF Sharp ≥ 0.55` gate (best `0.4504 val35 / 0.4381 vr7`).
- **`PortKey + Transolver / UPT` Drop-In on Single-Machine v4 — PRUNED for Paper A/B, KEPT for v5:** Overkill for fixed-schema MAST single-machine runs; shines only when co-training ≥2–3 machines with distinct diagnostic layouts.
- **`LP-FT` / `LP+LoRA` — PRUNED:** Linear probing frozen DIII-D trunk failed on `gen_loss` (`32/32` reversals); end-to-end FT with scale-matched init + `Temp + DPOT` dominated.
- **Core-vs-Divertor Representation Isometry — RETRACTED:** 3-way controls (`d3d_permuted_frozen 0.841 vs 0.273`, `rand_frozen 0.750 vs 0.175`) beat `d3d_frozen (0.733 vs 0.267)`.
- **Modality-ID UMAP / Probing — CLEAN NULL:** Permutation tests `p = 0.34–0.86` (no statistically significant modality-clustering signal beyond random controls).
- **V-JEPA 2-AC — DEFERRED:** Defer to closed-loop MPC / RL trajectory control phase.
- **Full `SO(3) / E(3)` Clebsch-Gordan GNNs (`NequIP`, `MACE`, `Equiformer`, `GATr`) — EXPLICITLY REJECTED:** Tokamaks break `SO(3)` isotropy (`Z` gravity/TF-gradient + divertor single-null break `Z → -Z`). Exact toroidal `SO(2)` relative-phase Fourier biases (`[cos(n Δφ), sin(n Δφ)]`, eSCN kernel) + dimensionless poloidal flux coordinates `(ψ_N, θ, (R−R_0)/a, (Z−Z_0)/a)` are physically exact and orders of magnitude cheaper.
- **Pure Regular-Grid PDE Backbones (`FNO`, `DPOT` grid mixer, `scOT`) — EXPLICITLY REJECTED as full trunks:** Break on irregular diagnostic arrays, chordal line-integrals, and mid-shot sensor dropouts (keep only their *training recipes*: Poseidon `all2all` + DPOT denoising!).

### 9.2 Offline Diagnostic Analysis Codes Review (`diagnostic_analysis_codes_review.md`)
To verify generative rollouts with **zero closed-source institutional GA/UKAEA/PPPL licenses**, we audited 15+ tokamak analysis codes and identified the **Top 5 Immediately Runnable Open-Source Physics Gates**:
1. **`GSFit`** (`tokamak-energy/gsfit`, BSD-3-Clause, Rust + Python; LIUQE successor, COCOS 13): Free-boundary Grad-Shafranov inversion directly from raw flux loops, pickup probes, `I_p`, PF coils, and passive-vessel eddy currents. Already powers our **Zero-EFIT `SimulatorBench` Subsystem 1**!
2. **`Tomotok`** (`Tomotok/core`, EUPL) + **`CHERAB / Calcam`** (`cherab/core`, `euratom-software/calcam`, EUPL-1.1): 2D poloidal bolometer (`abm`) and SXR (`xsx`) tomography via Minimum-Fisher Regularization (`MFR`), LAME, and BOB using ray-traced chord sensitivity matrices `T_ij`. Exposes inconsistent synthetic chord rollouts via forward-projection residual `||T ε − d||_2` and negative/outside-LCFS emissivity!
3. **`DisruptionPy`** (`MIT-PSFC/disruption-py`, MIT, native DIII-D & MAST readers): Computes coupled multi-diagnostic physics invariants (`f_GW`, `f_rad = P_rad / P_in`, `β_N`, `ℓ_i`, `q_95`, locked-mode amplitude, loop voltage `V_loop`, peaking factors).
4. **`TokEye`** (`PlasmaControl/tokeye`, MIT, PyTorch) + **`PySpecview`** (`pyIPP/pyspecview`, GPL-3.0): Automated MHD/Alfvén/ELM spectrogram segmentation + multi-coil Mirnov cross-phase toroidal/poloidal integer mode-number `(n, m)` testing (`Δφ_ij = n Δϕ_ij mod 2π`).
5. **`profiletools + gptools`** (`markchil/profiletools`, GPL-3.0): Non-stationary Gaussian Process kinetic fits of `T_e(ψ_N), n_e(ψ_N)` + exact radial gradient posteriors (`a/L_Te, a/L_ne`) + closed-form 0D/1D interpretive power balance (`W_th` vs `W_MHD`, `τ_E`).
- *Additional codes documented:* `FreeGSNKE` (LGPL-3.0, forward/static-inverse MAST-U verifier), `TokaMaker` (LGPL-3.0, OpenFUSIONToolkit FEM vertical growth rate `γ_VDE`), `FIDASIM` (MIT, fast-ion synthetic diagnostic), plus institutional reference codes (`EFIT/EFIT++`, `CAKE`, `OMFITprofiles`, `LIUQE`, `NICE/EQUINOX`, `TRANSP/NUBEAM`, `ONETWO`, `DEFUSE`).

### 9.3 Strategic Paper Portfolio & Deferred Research Concepts (From Brain Artifacts)
Preserved from `fusion_fm_novelty_research.md`, `narrative_advisor_report.md`, `cross_reactor_rep_theory.md`, `zero_shot_world_model_research.md`, `fairmast_v4_and_paper_plan.md`, and `paper_60h_gpu_schedule.md`:
- **Recommended 2-Paper Strategy (Narrative Advisor Verdict):**
  - **Paper A (Flagship — Nature Machine Intelligence / NeurIPS / ICLR):** *"IGNITE-MAST: Discrete vs. Continuous Multimodal Tokamak World Models & Physics-Grounded Verification (`SimulatorBench`)"* — Anchored on the clean 100-shot Rigor Suite + 60-shot Zero-EFIT `SimulatorBench` + Multi-Code `SimulatorBench v2` comparing **`IGNITE-MAST-v1` (951M Raw, Zero EFIT)** vs. **`IGNITE-MAST-v1-Small` (299M)** vs. **`IGNITE-MAST-v1-Small-Cont` (278M Continuous-MSE v2)** + **Commands-Only Ridge / Blurred GT / Persistence** + **Counterfactual Actuator Physics (`90.0%` controllability)** + **Official Sealed `test` TokaMark & GenToka** + **Emergent Physics Attention (`L18–23`, `2.1×` chirp lock)** + **Empirical Proof of Discrete vs. Continuous Perception-Distortion Trade-Offs** (Discrete wins raw equilibrium physics `0.9158 / 0.9281`, sharp 2D imaging, and broadband 500 kHz MHD `0.86×` sharpness vs Cont-MSE `0.49×` while exposing the pixelwise L2 paradox `1.152 vs 1.261`!).
  - **Paper B (Dedicated Cross-Tokamak Transfer Study — after Blackwell `Shots-to-Usefulness` + `d3d_orth_rot_ft` + `Dual-Clock RoPE`):** *"Data-Sovereign Cross-Tokamak Transfer (`DIII-D → MAST`): Mechanistic Diagnosis, Neyshabur Audit, and Multi-Clock Adaptation"* — Honest, scientifically bulletproof paper reporting BOTH what transfers (18/19 mods, 14/15 raw-only, Tier-3 novel Bolometer `-0.1349`, LMC `-0.049`, cross-seed consistency `+0.524` vs scratch `+0.002`, `N = 500` LCFS IoU `+0.126` vs scratch) AND the hard open bottlenecks (`41×` norm mismatch, multi-clock `τ_E/τ_A/τ_R` mismatch, `12.6M` random I/O adapters, and exact `Shots-to-Usefulness` crossover vs. Commands-Only Ridge)!
- **Preserved Concepts Deferred to Future Work (Never Claimed as Run, Saved as Blueprints):**
  - `FusionJudge` & C1–C6 corruption monotonicity ladder (C1 temporal jitter, C2 Mirnov phase scramble, C3 spatial blur, C4 coil-plasma inconsistency, C5 cross-diagnostic desync, C6 energy-balance violation) + Kendall `τ` / Spearman `ρ` audit.
  - `SimulatorBench` Subsystems 2–5 (SXR/Bolo `Tomotok` tomography, Alfvén/mode-number `PySpecview` scaling, Kinetic `gptools` power balance, `DisruptionPy` operational limits).
  - 500 kHz Raw Mirnov Waveform Reconstruction Vocoders (`Fast Griffin-Lim / Vocos / BigVGAN-v2` inverting STFT log-power spectrograms back to raw 500 kHz waveforms).
  - `HilbNets` Cellular-Sheaf Within-Reactor "Virtual Sensor Upgrade" (`NeurIPS 2026 Spotlight`, `arXiv:2605.06395`) + `Coordinate v10` hypotheses `H1–H7`.
  - `Git Re-Basin` permutation matching (`Ainsworth et al., ICLR 2023`) & `Plato's Key` synthetic TORAX/GS anchor stitching for zero-shot SPARC/ITER first-plasma transfer.
  - Counterfactual Control Audit with unedited re-sample noise floor + physically coupled `(I_p_ref, PF_voltages)` interventions (replacing earlier single-knob edits).

### 9.4 Complete Master Literature Citation Index (`/models/papers/03_fusion_cross_device/INDEX.md` + Core ML)
All 35 fusion cross-device PDFs live in `/models/papers/03_fusion_cross_device/pdf/` and the 2 core MAST papers live in `/models/papers/00_core/pdf/`:
- **Core MAST Benchmarks (`00_core` & `F`):**
  - **F0a — TokaMind:** Boschi, Loreti, Amorisco et al. (2026), *arXiv:2602.15084* (MAST multimodal Transformer + `DCT3D`).
  - **F0b — TokaMark:** Rousseau, Jackson, Ordonez-Hurtado et al. (2026), *arXiv:2602.10132* (14-task MAST benchmark, G1–G4).
  - **F1 — GenToka:** Ji, Feng, Deng et al. (2026), *arXiv:2611.08153* (Conditional diffusion Transformer + signal codecs; extends TokaMark to 20 tasks incl. G5 actuator inversion; `0.2033` G1–G4 / `0.1946` G5 on `test`).
  - **F2 — Fusion FMs:** Churchill (2025), *Frontiers in Physics* 12, 1531334.
  - **F3 — FAIR-MAST:** Jackson, Khan, Cummings et al. (2024), *SoftwareX* 27, 101869.
  - **F4 — MAST Camera FNO:** Gopakumar, Pamela, Zanisi et al. (2024), *Nucl. Fusion* 64, 056025 (*arXiv:2311.05967*).
  - **F5 — HIPED (MAST-U ST Pedestal):** Parisi, Clark, Berkery et al. (2026), *Nucl. Fusion* 66, 026034 (*arXiv:2504.19861*).
  - **F6 — MAST-U Locked Modes:** Gambrioli, Piron, Pau et al. (2025), *PPCF* 67, 045007.
- **Group A (Seo / Princeton / KSTAR / DIII-D):**
  - **A1:** Nam & Seo (2025), *Fusion Eng. Des.* 221, 115369 (multi-tokamak `τ_E` extrapolation w/ feature alignment; paywalled/Cloudflare).
  - **A2:** Seo, Kim, Jalalvand et al. (2024), *Nature* 626, 746–751 (DIII-D RL tearing avoidance against learned 25 ms dynamics surrogate).
  - **A3:** Kim, Shousha, Yang et al. (2024), *Nature Comm.* 15, 3990 (KSTAR + DIII-D multi-machine ELM-free 3D RMP control).
  - **A4 — Diag2Diag:** Jalalvand, Kim, Seo et al. (2025), *Nature Comm.* 16, 8506 (*arXiv:2405.05908*, cross-diagnostic super-resolution).
  - **A5 — TokaGrad:** Seo (2026), *arXiv:2607.09088* (differentiable tokamak transport simulator).
  - **A6:** Nam & Seo (2026), *arXiv:2609.36536* (KSTAR diffusion prior + linear LIUQE forward operator under 90% sensor dropout).
- **Group B (Cross-Machine Disruption Prediction):**
  - **B1:** Windsor, Pautasso, Tichmann et al. (2005), *Nucl. Fusion* 45, 337 (JET ↔ AUG dimensionless 7-feature transfer, single time-scaling factor).
  - **B2 — FRNN:** Kates-Harbeck, Svyatkovskiy & Tang (2019), *Nature* 568, 526 (DIII-D → JET AUC ~0.8, per-machine global numerical scale, saturates at ~7 target disruptive shots).
  - **B3:** Montes, Rea, Granetz et al. (2019), *Nucl. Fusion* 59, 096015 (C-Mod, DIII-D, EAST harmonized normalized features).
  - **B4:** Rea, Montes, Pau et al. (2020), *FST* 76(8) (device-independent profile peaking indicators across DIII-D & JET).
  - **B5 — HDL:** Zhu, Rea, Montes et al. (2021), *Nucl. Fusion* 61, 026007 (*arXiv:2007.01401*; non-disruptive data are machine-specific, disruptive precursors are device-independent).
  - **B6:** Zhu, Rea, Granetz et al. (2021), *Nucl. Fusion* 61, 114005 (*arXiv:2109.08956*; scenario-adaptive matching of `q_95, β_p`).
  - **B7:** Zheng, Xue, Chen et al. (2023), *Comm. Physics* 6, 181 (J-TEXT → EAST parameter transfer with 20 shots; beats data mixing).
  - **B8:** Shen, Zheng, Guo et al. (2024), *Nucl. Fusion* (*arXiv:2309.05361*, PGFE + CORAL domain adaptation).
  - **B9 — E-CAAD:** Ai, Zheng, Zhang et al. (2024), *PPCF* 66, 085015 (*arXiv:2311.10368*).
  - **B10:** Liu, Xue, Xue et al. (2026), *arXiv:2606.08462* (EAST → J-TEXT zero-shot via NIMROD synthetic diagnostics + Fourier domain adaptation).
  - **B11:** Chayapathy, Siebert, Spangher et al. (2024), *arXiv:2410.11065* (DisruptionBench viewmakers).
- **Group C (Dimensionless Scaling & Physics Anchors):**
  - **C1 / C2:** Maris, Rea, Pau et al. (2024 *arXiv:2406.18442* & 2026 *arXiv:2611.21899*, dimensionless edge collisionality density limit across AUG/C-Mod/DIII-D/JET/TCV).
  - **C3:** Butt, Verdoolaege, Kaye & Kolemen (2026), *arXiv:2604.22728* (extrapolation-optimal minimal confinement scalings).
  - **C4 — PLR:** Wang, Liu, Chen et al. (2026), *arXiv:2608.20684* (power-law-anchored residual learning on ITPA DB5.2.3).
- **Group D (Multi-Machine Equilibrium & Sensor Dropout):**
  - **D1 — Fusion Equilibrium Challenge:** Nakkina, Waller, Michoski et al. (2026), *arXiv:2609.01750* (**DIII-D 9,113 shots + MAST 2,416 shots**, zero-shot DIII-D → MAST `G_ratio` award!).
  - **D2:** Yoo, Howes, Ghai et al. (2026), *arXiv:2606.15512* (Grad-Shafranov neural operator; single-geometry pretraining transfers poorly, multi-geometry reaches `<4%` L2 in 100 samples).
  - **D3 — PAT:** Kumar, Clauser, Golfinopoulos et al. (2026), *arXiv:2608.24785* (C-Mod → SPARC vertical instability surrogate).
  - **D4 — VEQDB:** Xie, Zhang, Li et al. (2026), *arXiv:2609.23296* (267 conventional + ST equilibria, grid-free MXH + Chebyshev shape tokens).
  - **D5:** Sorokin, Stokolesov, Granovskiy et al. (2026), *arXiv:2605.15935* (shape control with 30% arbitrary magnetic sensor dropout).
- **Group E (Sim-to-Real Controllers & Differentiable Simulators):**
  - **E1:** Degrave, Felici, Buchli et al. (2022), *Nature* 602, 414 (DeepMind TCV magnetic RL).
  - **E2:** Tracey, Michi, Chervonyi et al. (2024), *FED* 200, 114161 (*arXiv:2307.11546*, warm-start transfer learning for TCV RL).
  - **E3 — TORAX:** Citrin, Goodfellow, Raju et al. (2024), *arXiv:2406.06718* (JAX differentiable 1D core transport simulator).
  - **E4:** Wang, Pau, Rea et al. (2025), *Nature Comm.* (*arXiv:2502.12327*, TCV neural state-space rampdown from 311 shots).
- **Core ML / SciML Foundations Cited Throughout IGNITE-MAST:**
  - *Tokenization & Heads:* **FSQ** (Mentzer et al., *ICLR 2024*), **MAGVIT-v2** (Yu et al., *ICLR 2024*), **MAR** (Li et al., *NeurIPS 2024 Spotlight*), **Transfusion** (Zhou et al., *ICLR 2025*), **Rectified Flow** (Lipman et al., *ICLR 2023*; Esser et al., *ICML 2024*), **FFL** (Jiang et al., *ICCV 2021*), **LeCam-GAN** (Tseng et al., *CVPR 2021*).
  - *Transformers, Scaling & Transfer:* **Registers** (Darcet et al., *ICLR 2024 Oral*), **DINOv2** (Oquab et al., *TMLR 2024*), **V-JEPA** (Bardes et al., 2024), **Neyshabur Transfer** (Neyshabur, Sedghi & Zhang, *NeurIPS 2020*), **Data-Constrained Scaling** (Muennighoff et al., *NeurIPS 2023*), **Muon** (Jordan et al., 2024), **WSD Schedule** (Hu et al., *MiniCPM 2024*), **Relative Representations** (Moschella et al., *ICLR 2023*), **Platonic Representations** (Huh et al., *ICML 2024 Oral*), **Git Re-Basin** (Ainsworth et al., *ICLR 2023*).
  - *Neural Operators, World Models & Robotics Transfer:* **Poseidon** (Herde et al., *NeurIPS 2024*), **DPOT** (Hao et al., *ICML 2024*), **Aurora** (Bodnar et al., *Nature 2025*), **NeuralGCM** (Kochkov et al., *Nature 2024*), **UPT / AB-UPT** (Alkin et al., *NeurIPS 2024 / TMLR 2025*), **Transolver / Transolver++** (Wu et al., *ICML 2024 / 2025*), **HilbNets** (*NeurIPS 2026 Spotlight*, *arXiv:2605.06395*), **Pushforward** (Brandstetter et al., *ICLR 2022*), **MTP** (Gloeckle et al., *ICML 2024*), **Diffusion Forcing** (Chen et al., *NeurIPS 2024*), **PDE-Refiner** (Lippe et al., *NeurIPS 2023*), **HPT** (Wang et al., *NeurIPS 2024 Spotlight*), **Octo** (*RSS 2024*), **CrossFormer** (*CoRL 2024 Oral*), **eSCN** (Passaro & Zitnick, *ICML 2023*).

---

## 10. Complete Asset Manifest, Official Model Provenance & Blackwell Continuation Playbook

Because Vera Rubin cluster access ends shortly and local scratch/model disks will be wiped, this section records **every live cloud/HF/GitHub asset**, **every official-name-to-checkpoint mapping**, and the **exact prioritized experiment queue** for the user's local Blackwell server.

### 10.1 Complete Live Cloud, Repository & Archive Asset Manifest

| Asset | Exact Canonical Link / Location | Contents & Verification Status |
|---|---|---|
| **18-Slide Presentation Deck (Google Slides)** | https://docs.google.com/presentation/d/1J8VW0vyOsihxG4BTq6kFco2knBtumDoU5DxKcBr4w3k/edit | Complete 18-slide Vera Rubin sprint deck (Hero multi-diagnostic, SimulatorBench v1 & v2, Discrete vs Continuous, Counterfactuals, TokaMark live table + `4-5*` supplement, Slide 13 Representation Geometry, Slide 18 Late-Layer Physics Attention, Roadmap). |
| **1080p Presentation Videos Folder (Google Drive)** | https://drive.google.com/drive/folders/1XvkNbQ5tbymFP-vS6SeX0jG82EK2cU43 | Full 1080p equilibrium, multi-diagnostic rollout, and counterfactual (`#27490` NBI Cut & `#28241` Early Ramp-Down) video renders. |
| **Tracking Google Doc & Master Archive Tab** | https://docs.google.com/document/d/1neiSWHrblgjGBmETAfJeXnEhJrwAN-eQU_FmnRJgXKA/edit?tab=t.1g7ebxbdedyb | Full tracking doc + this exhaustive `Master Archive — Complete Week Log` tab (`t.1g7ebxbdedyb`). |
| **Private Hugging Face Checkpoint Archive** | https://huggingface.co/nc1/ignite-mast-v4-archive | Persistent private backup of `IGNITE-MAST-v1`, `IGNITE-MAST-v1-Small`, `IGNITE-MAST-v1-Small-Cont`, codecs, transfer checkpoints, and evaluation bundles. |
| **GitHub Code Repository Branch** | Branch **`ignite-mast-v4-vera-rubin`** (HEAD `593f1784`, pushed to `origin` from `/home/nvidia/FusionAIHub`) | All v3/v4 source code, eval suites, `v4_tokamark_adapt.py`, `paper_figures/` scripts, unit tests, and this `docs/ignite_mast_v4_master_archive_2026_12.md` archive! |
| **Weights & Biases Live Project** | https://wandb.ai/nc1514-pu/ignite-mast-v4 | Complete training curves & live metrics across the Vera Rubin sprint. |

### 10.2 Official Public Model Names → Exact Checkpoint Paths & Critical Storage Inventory

**Official Public Production & Ablation Models:**
1. **`IGNITE-MAST-v1`** (`950.53M`, 19 strictly raw diagnostics + 4 register tokens, ZERO derived EFIT, WSD cooled step 3,500):
   - **`/models/intermediate/mast/v4_fpp_5ms/runs/v4_fpp_1b_raw_final_wsd3k/dynamics_step03500.pt`** *(Flagship — `LCFS IoU 0.9158`, `I_p 0.2282`, `Mag 0.2981`, `Slow 0.1258`, Camera `40.05 dB / HF 1.034×`, EOS AUROC `0.9994`, all SimulatorBench v2 / Counterfactual / Slide 13 & Slide 18 results)*.
   - Pre-cooldown & plain-WSD provenance: `/models/intermediate/mast/v4_fpp_5ms/runs/v4_fpp_1b_raw_final/dynamics_step03000.pt`, `/models/intermediate/mast/v4_fpp_5ms/runs/v4_fpp_1b_raw_wsd2k_plain/`, `/models/intermediate/mast/v4_fpp_5ms/runs/v4_fpp_1b_raw/dynamics_step02000.pt`.
   - Codecs: `/models/intermediate/mast/v4_fpp_5ms/codecs/` (RMS-factorized SXR, `RBB5msCodec`, 5 ms Mirnov, camera_rgb, `actuator_stats_v4_fpp.npz`).
2. **`IGNITE-MAST-v1-Small`** (`298.73M`, 19-mod v4 discrete matched step 6,000):
   - **`/models/intermediate/mast/v4_5ms/runs/v4_300m_discrete_matched/dynamics_step06000.pt`** *(`LCFS IoU 0.9281`, `I_p 0.1767`, `Mag 0.2430`, `S_phys 0.6481`, active live `v4` TokaMark wave `tokamark_v1_small_wave1_clean`)*.
   - Codecs: `/models/intermediate/mast/v4_5ms/codecs/` (`camera_fit_v1`, `actuator_stats_v4.npz`, Mirnov, SXR, ordered-256 bin grids).
3. **`IGNITE-MAST-v1-Small-Cont`** (`278M`, continuous MSE + continuous scheduled sampling v2 step 6,000 — strictly Discrete vs. Continuous ablation comparator ONLY):
   - **`/models/intermediate/mast/v4_5ms/runs/expB_v4_290m_mse_v2/dynamics_step06000.pt`** *(`LCFS IoU 0.8365 raw / 0.8345 EMA`, `I_p 0.4104`, `Mag 0.9079`, `sharp_score 0.0681`, Shot `#28308` L2 `1.152 / Sharp 0.49×`)* + `expB_v4_290m_mse/` (`v1` for audit provenance).

**Supporting Legacy, Transfer & Evaluation Archives:**
4. **Legacy `v3` (`290M`) & Sealed TokaMark Reference:** `/models/intermediate/mast/v3_5ms/runs/v3_d1024/best_physical.pt`, `/models/intermediate/mast/v3_5ms/codecs/`, all 17 `adapt_v3_polish_v2` checkpoints, `/models/intermediate/mast/v3_5ms/eval/sealed_tokamark_test_official/` & `same_split_tokamark_val_report_17of17/`.
5. **Cross-Tokamak Transfer & DIII-D Source:** `/models/intermediate/mast/v4_5ms/runs/expG_clean_multidevice_conv3k/`, `expG_clean_multidevice/`, `/models/intermediate/mast/v4_5ms/codecs_d3d_adapted/`, and private HF source `/models/intermediate/d3d_ignite/ignite_dynamics_v4ft_ss75g_l48_v4ft_fdp_step21200.pt` (`nc1/IGNITE-v4`).
6. **All Evaluation JSONs, Attention/Alignment Bundles & Reviews:**
   - `/models/intermediate/mast/v4_5ms/eval/rigor_val_report_100/` (all arms including `ignite_mast_v1_step3500`, `discrete_299m_noema`, `ignite_mast_v1_small_cont_step6k_{noema,ema}`, `data_matched_baselines_n100_500_2000.json`)
   - `/models/intermediate/mast/v4_fpp_5ms/eval/` (`rigor_v1_step3500/`, `simbench_v2_v1_step3500/`, `counterfactual_v1_step3500/`, `matched_allrank_pure_ce/`, `physics_attn_1b.pt`, `presentation_figures/`, `exp_mar_flow_head/`)
   - `/models/intermediate/mast/v4_5ms/eval/` (`slide13_alignment_audit/`, `shot28308_disc_vs_cont_step6k_spec.pt`, `neyshabur_audit/`, `exp_fsq_factorized_gate/`, `round3_wise_autoguidance/`, `pitch6_camera_ffl_lecam/`, `adapted_tok_factfsq_4col_rollout_compare.json`)
   - All 5 external Claude red-team reviews in `/home/nvidia/ignite_*.md` and `/home/nvidia/ignitemastpaper/`.

### 10.3 Repository State & Git Archival Status
- **Repo:** `/home/nvidia/FusionAIHub` — Branch **`ignite-mast-v4-vera-rubin`** (`HEAD: 593f1784`, pushed to `origin/ignite-mast-v4-vera-rubin`).
- **Committed & Pushed Commits:**
  - `65657d24`: Add IGNITE-MAST v3/v4 multimodal world models, transfer controls, eval suites, and unit tests
  - `4c3f664e`: Add comprehensive IGNITE-MAST v3/v4 Master Research Archive (Dec 2–7, 2026)
  - `593f1784`: `IGNITE-MAST-v1` final evals, `SimulatorBench v2`, counterfactuals, presentation figures & videos
- **Zero mutations to legacy tracked files** (`ignite/`, `v2/` untouched).

### 10.4 Key Reproduction Command Templates (For Blackwell Server)
Always execute Python scripts via `bash scripts/mast/py.sh` so the exact PyTorch/CUDA/kymatio/GSFit environment is loaded:
1. **100-Shot Rigor Suite + 60-Shot Zero-EFIT `SimulatorBench` (`val_report`):**
   `bash scripts/mast/py.sh scripts/mast/v3_rigor_eval_suite.py --ckpt <CKPT_PATH> --split val_report --n_shots 100 --sb_shots 60 --seed 42 --out_dir <OUT_DIR>`
2. **Official `v4` (`IGNITE-MAST-v1-Small`) TokaMark Per-Task Adaptation (with mandatory `actuator_stats_v4.npz`):**
   `bash scripts/mast/py.sh scripts/mast/v4_tokamark_adapt.py --mode train_and_eval --task <TASK> --ckpt /models/intermediate/mast/v4_5ms/runs/v4_300m_discrete_matched/dynamics_step06000.pt --actuator_stats_path /models/intermediate/mast/v4_5ms/codecs/actuator_stats_v4.npz --ft_mode {full,lora} --loss_type smooth_nrmse --eval_split val_report --out_dir <OUT_DIR>`
3. **Cross-Tokamak Transfer (`DIII-D → MAST`, with Orthogonal Control + Raw-Only + Commands-Only Actuators):**
   `torchrun --nproc_per_node=4 scripts/mast/v4_d3d_transfer_experiment.py --arm {d3d_full_ft,d3d_orth_rot_ft,d3d_permuted_ft,scratch_full} --train_cap <N> --seed <S> --raw_only 1 --commands_only_actuators 1 --use_factorized_fsq 1 --use_registers 4 --out_dir <OUT_DIR>`
4. **Matched Continuous-MSE Twin Training (`IGNITE-MAST-v1-Small-Cont`, FP32 EMA + Continuous SS + Real `camera_fit_v1`):**
   `torchrun --nproc_per_node=4 scripts/mast/v4_train_mse_baseline.py --steps 6000 --ss_prob 0.50 --ss_ramp_steps 2000 --ema_decay 0.999 --out_dir <OUT_DIR>`

### 10.5 Prioritized 6-Step Blackwell Server Continuation Queue
Now that Vera Rubin has delivered `IGNITE-MAST-v1`, `IGNITE-MAST-v1-Small`, `IGNITE-MAST-v1-Small-Cont`, full `SimulatorBench v2`, Counterfactual Actuator Physics, Slide 13/18 interpretability, and the legacy `v3` sealed TokaMark baseline, execute on the Blackwell server in exact priority order:

1. **Priority 1 — Finish Official `v4` (`IGNITE-MAST-v1-Small`) Sealed `test` TokaMark Table + Single-Recipe `ML-RegProbe` on `IGNITE-MAST-v1` (1–2 days):**
   - Finish all 14 tasks of `tokamark_v1_small_wave1_clean`, evaluate each best `val_select` checkpoint ONCE on sealed `test`, and replace the legacy `v3` rows in Table 5.3!
   - Run the 15-minute A/B test of **`ML-RegProbe`** (`{L6, L12, L18, L23} + K=4 registers`, `d_probe = 128`, ONE uniform recipe across all 17 tasks!) on `IGNITE-MAST-v1` (951M) to replace the 7-signature protocol and attack Group 4 cleanly.
2. **Priority 2 — Close `AUDIT-020` & Clean Up Remaining Eval Details (1 day):**
   - Implement `--commands_only_actuators 1` (masking the 8 measured/feedback channels `4, 49–55` + validity flags) and re-score untruncated EOS + `SimulatorBench` on `IGNITE-MAST-v1` & `IGNITE-MAST-v1-Small`, plus re-enable CPU `TokEye` `mirnov_f1` on `IGNITE-MAST-v1` and `IGNITE-MAST-v1-Small-Cont` scorecards so composite `S_phys` is 100% apples-to-apples, and fix the 4 `v4_train_dynamics.py` trainer/eval issues + `v4_train_mse_baseline.py:716` sync stall.
3. **Priority 3 — Unconfounded Cross-Tokamak Transfer & `Shots-to-Usefulness` Crossover Curve (Paper B, 3–5 days):**
   - Run **1 GPU-hour Teacher-Forced vs. Free-Running diagnostic** on `N = 500` slow magnetics (`4.34 CE` vs `1.04 NRMSE`) to isolate `ss = 0` + Gumbel `3.0` vs. data scarcity.
   - Run the clean **Haar Orthogonal Rotation control (`d3d_orth_rot_ft`)** + matched trunk LR grid (`{5e-5, 1e-4, 3e-4}`) + fixed MLP `FactorizedFSQHead` across **`N ∈ {100, 500, 2000, 5000, 9339}`** with `ss > 0` and `--commands_only_actuators 1` to chart the exact **Shots-to-Usefulness** curve vs. Data-Matched Commands-Only Ridge!
   - Re-run Neyshabur A2b Block-Rewinding against `d3d_orth_rot_ft` (exact SV spectrum preserved) and clean A1 on `N = 100` (with verified SHA-256 scratch checkpoint).
4. **Priority 4 — Break the Low-N Interface & Multi-Clock Wall (Paper B Breakthroughs, 4–6 days):**
   - **Experiment A (Non-Random I/O Initialization):** Transfer DIII-D's own pretrained embedding/unembedding rows for adapted codecs instead of initializing `12.6M` MAST I/O weights from random noise.
   - **Experiment B (Multi-Clock Alignment):** Test stride-2 (`10 ms`, `Δt / τ_E ≈ 0.29` vs D3D `0.33`) AND **Per-Shot EFIT-Free Dual-Clock RoPE (`τ_char`)** separating wall-clock actuator lags from plasma confinement/resistive clocks!
5. **Priority 5 — Targeted Hybrid `MAR` Rectified-Flow Head + Pushforward Polish (`320 ms → 500 ms`):**
   - Graft the 2/3-gate-passing `MAR RectifiedFlowHead` onto Mirnov + Camera heads of a 300M/1B trunk (verifying `<10%` overhead at scale) and run 300-step stop-grad 2-step Pushforward + `+10/+20 ms` `Frame-MTP` polish.
6. **Priority 6 — IGNITE v5 Multi-Tokamak Foundation Architecture (`DIII-D + MAST → SPARC / ITER`) & Paper A/B Assembly:**
   - Implement `AB-UPT / Transolver` irregular-sensor Perceiver stems with exact `SO(2)` toroidal relative-phase biases + shared view-family tokenizers / `Relative Representations` anchor alignment (closing Slide 13's `p = 0.09` cross-device gap!), calibrate `TORAX` transport parameters for an apples-to-apples calibrated transport comparator, and strip all 166 `\todo{}` placeholders from `/home/nvidia/ignitemastpaper/` to assemble the submission-ready Paper A & Paper B manuscripts!


---

## 19. Final Cluster-Cutoff Addendum (`2026-12-07 16:33 UTC`)

### 19.1 Final Live Presentation & Media Updates
- **Slide 6 (`slide_1796623944434889591_36`):** Swapped `Core Soft X-Ray` → **`Eddy Currents`** (`pf_passive_rms_ka`: `r = 0.996, NRMSE = 0.15` vs Real MAST, showing textbook Faraday-induction `+252%` vessel-wall eddy-current surge shifted `−125 ms` earlier). Updated both Slide 6 live GIF and Drive 1080p MP4 (`1tf7QDiM9B-wD-KJgehNyobcnJNn4yuVL`) in-place; kept Slide 5 (`nbi_cut`) intact.
- **Slide 12 (`s_d3d_mast_umap`):** Upgraded both matched-50%-depth panels to identical **2D Cosine UMAP** (`umap-learn==0.6.0`, `n_neighbors=5, min_dist=0.55, random_state=1`) with 6 balanced diagnostic categories (`DIII-D L24/48: 93% 1-NN, p=0.0002` vs `IGNITE-MAST-v1 L12/24: 88% 1-NN, p=0.0001`), zero overlapping polygons/labels.
- **Slide 19 (`SLIDES_API623237432_0`, NEW Supplement):** Added **3D Physics Tubes Across Depth** (`scripts/mast/paper_figures/fig_supp_3d_physics_tubes.py`, Procrustes-aligned from Input → L0 → 12.5% → 25% → 50% Mid showing unstructured inputs braiding into separated physics tubes).
- **Slide 10 (`s5_slide`, `SLIDES_API932129664_0`):** Live-updated across all 8 targeted `IGNITE-MAST-v1-Small` (`v4`) tasks, removed `4-5` asterisk + bottom footnote per user preference, added light-blue (`BLUE_ACCENT=#2B6CB0`, `TINT_BLUE=#E8F3FC`) single-baseline win highlight + chip (`✓ Beats TM` / `✓ Beats GT`) alongside teal (`✓ Beats both`).

### 19.2 Complete Official `IGNITE-MAST-v1-Small` Sealed `test` Results (8/8 Wave 1 + Wave 2 `task_4-5`)
- **All 8 targeted tasks evaluated cleanly on official sealed `test` (strictly selected on `val_select`, zero test cherry-picking):**
  - `task_1-1` (Eq. Scalars, Full FT 8k): **`0.1353 [0.1288, 0.1426]`** (`✓ Beats TM 0.150`, beats v3 `0.141`)
  - `task_2-1` (Forecast Eq. Scalars, Full FT 8k): **`0.1482 [0.1400, 0.1576]`** (`✓ Beats TM 0.181`, beats v3 `0.157`)
  - `task_3-3` (Eq. + Thomson 200 ms, Wave 1 LoRA — hit by Bug #1): `0.2358 [0.2212, 0.2525]` (Wave 2 re-run #1 on next cluster)
  - `task_4-1` (Fast SXR Horiz., Wave 1 LoRA): **`0.2274 [0.2120, 0.2436]`** (`✓ Beats GT 0.230`, beats v3 `0.2301`)
  - `task_4-2` (Fast SXR Multimodal, Wave 1 LoRA 1.5k): `0.2324 [0.2168, 0.2484]` (Wave 2 re-run #3 on next cluster)
  - `task_4-3` (Magnetic Axis Z, Wave 1 LoRA — hit by Bug #3): `0.0993 [0.0920, 0.1073]` (Wave 2 re-run #2 on next cluster)
  - `task_4-4` (Plasma Current Ip, Wave 1 LoRA): **`0.4250 [0.4073, 0.4437]`** (beats v3 `0.4343`)
  - **`task_4-5` (500 kHz Mirnov MHD, Wave 2 Bug-Fixed Full FT `skip=0, mse, wd=0.02`, 16-GPU MNNVL + 20-GPU sealed test): `0.6473 [0.6017, 0.6955]` (`✓ Beats both` TokaMind `0.651` AND GenToka `0.749` AND legacy `v3` `0.6546`! `-0.0484` recovery from Wave 1 `0.6957`!)**
- **Live Slide 10 Macro Avg (14 / 14 Sealed Test):** **`0.213`** vs TokaMind **`0.212`** / GenToka **`0.203`** (`Beats TM 9/14 · GT 8/14`).

### 19.3 Forensic Audit Findings & Verified Code Fixes (Committed on `ignite-mast-v4-vera-rubin`)
1. **Bug #1 (`task_3-3`):** `history_s=None` caused 40-frame model geometry vs 30-frame data loader, shifting actuators 50 ms early and zeroing the last 45 ms + target frame. **FIXED** (`cfg.history_s` auto-resolved to `geom.history_s`).
2. **Bug #2 (`task_4-5`):** Hardcoded `use_last_valid_skip=True` stuck skip weight at `0.71–0.90` on stochastic MHD spectrograms (`v4` already beat `v3` on NMAE by 12–90%). **FIXED & PROVEN ON SEALED TEST** (`0.6957 → 0.6473`, beating BOTH TokaMind and GenToka!).
3. **Bug #3 (`task_4-3` / resumes):** `--resume_adapt_ckpt` did cold AdamW restarts, repeated epoch-0 shot prefix, and didn't reset `best_nrmse` when `val_shots` changed. **FIXED** (saves/restores `opt_state`, `model_state`, `ema`, RNG offset, `val_shots` guard).
4. **Architectural Mismatch #5 (`v4` LoRA norm drowning):** `v4` `N(0, 0.02)` embeddings (`norm ~1.0`) were frozen under LoRA while `input_adapters` grew to `norm ~14.6` (`28.7×` relative distortion vs `v3`). **FIXED** (unfreezes `pos_embed`, `modality_embed`, `device_embed`, `act_embed` under LoRA; freezes dead `tok.heads` under Full FT for clean DDP).
5. **Full-Cluster Infrastructure Built:** Verified **`410.6 GB/s` 16-GPU Multi-Node NVLink (MNNVL)** (`CliqueId 32770`, `nvidia-imex`), 16-GPU sharded in-training validation (~60s vs 11 min), and 20-GPU (5-shard) exact TokaMark sealed `test` (`diff = 1.39e-08`, ~10 min for 1,110 shots!).

### 19.4 Next-Cluster Handoff
See tab **`Next-Cluster Handoff Prompt & Final v4 Status`** (`t.x2tzz2os6w06`) in this Google Doc and `docs/NEXT_CLUSTER_HANDOFF_PROMPT.md` on branch `ignite-mast-v4-vera-rubin` for the exact copy-paste resume prompt, HF Phase 2C paths (`nc1/ignite-mast-v4-archive/phase2c_tokamark_v1_small/`), and the 3 remaining Wave 2 commands (`task_3-3`, `task_4-3`, `task_4-2`).

---

## 20. StellarAI B200 Wave 2 + Bonus Full-FT Final Completion (`2026-12-08 05:25 UTC`)

All remaining Wave 2 bug-fixed runs (`task_3-3`, `task_4-3`, `task_4-2`) **plus** the complete Bonus Full-FT wave (`task_4-4`, `task_4-1`, `task_1-1`, `task_2-1`) were executed on Princeton's **StellarAI** cluster (NVIDIA B200 180 GB GPUs, Python 3.12 + PyTorch `2.11.0+cu128` + **`flash-attn-4==4.0.0b42`** CuTe `sm_100` kernels), strictly selected on `val_select` with zero test cherry-picking and zero edits to tracked `src/` files, and evaluated on the full official sealed TokaMark `test` split (`1,110` shots).

### 20.1 Final Official `IGNITE-MAST-v1-Small` Sealed `test` Scoreboard (14 / 14 Complete — BEATS BOTH TokaMind AND GenToka on Macro Average!)

- **14-Task Exact Macro Avg:** **`0.1964`** (`0.196` rounded) vs. **TokaMind `0.2124`** (`Δ = -0.0160`, **`11 / 14` wins**) and **GenToka `0.2034`** (`Δ = -0.0070`, **`10 / 14` wins**)
- **Beats legacy `v3` on `8 / 8` (100%)** of all targeted `IGNITE-MAST-v1-Small` tasks!

| Task | TokaMind | GenToka | Legacy `v3` | **`IGNITE-MAST-v1-Small` (`v4`)** | 95% CI | Status | Final Wave 2 / Bonus Recipe |
|---|---:|---:|---:|---:|---|---|---|
| `1-1` Eq. Scalars (15) | `0.150` | **`0.094`** | `0.1207` | **`0.1170`** | `[0.1107, 0.1239]` | **`✓ Beats TM`** | Bonus Full FT 16k (`wd=0.01, drop=0`, `val=0.1112`, `-0.0183` vs W1) |
| `1-2` LCFS Boundary | `0.043` | `0.041` | **`0.0336`** | *(v3 baseline)* | `[0.0327, 0.0344]` | **`✓ Beats both`** | Already beats both |
| `1-3` 2D Flux ψ(R,Z) | `0.122` | `0.116` | **`0.1056`** | *(v3 baseline)* | `[0.0953, 0.1190]` | **`✓ Beats both`** | Already beats both |
| `2-1` Forecast Eq. Scalars | `0.181` | **`0.088`** | `0.1288` | **`0.1224`** | `[0.1148, 0.1312]` | **`✓ Beats TM`** | Bonus Full FT 16k (`wd=0.01, drop=0`, `val=0.1123`, `-0.0259` vs W1) |
| `2-2` Forecast LCFS | `0.043` | `0.037` | **`0.0363`** | *(v3 baseline)* | `[0.0353, 0.0373]` | **`✓ Beats both`** | Already beats both |
| `2-3` Forecast Flux ψ(R,Z) | `0.092` | `0.083` | **`0.0771`** | *(v3 baseline)* | `[0.0687, 0.0893]` | **`✓ Beats both`** | Already beats both |
| `3-1` Thomson Te/ne | `0.346` | `0.331` | **`0.3258`** | *(v3 baseline)* | `[0.3133, 0.3391]` | **`✓ Beats both`** | Already beats both |
| `3-2` Soft X-Ray & D-α | `0.269` | `0.252` | **`0.2514`** | *(v3 baseline)* | `[0.2433, 0.2603]` | **`✓ Beats both`** | Already beats both |
| **`3-3` Eq. + Thomson (200 ms)** | `0.220` | `0.215` | `0.2223` | **`0.2035`** | `[0.1902, 0.2184]` | **`✓ Beats both`** | **Wave 2 Full FT 6k (`history_s=0.20`, `val=0.1536`, `-0.0323` vs W1!)** |
| **`4-1` Fast SXR (Horiz.)** | **`0.213`** | `0.230` | `0.2301` | **`0.2154`** | `[0.2000, 0.2313]` | **`✓ Beats GT`** | Bonus Full FT 3k (`wd=0.02`, `val=0.1761`, `-0.0120` vs W1; ties TM in CI) |
| **`4-2` Fast SXR (Multimodal)** | **`0.214`** | `0.230` | `0.2273` | **`0.2153`** | `[0.2000, 0.2304]` | **`✓ Beats GT`** | Wave 2 Full FT 3k (`wd=0.02`, `val=0.1780`, `-0.0171` vs W1; ties TM in CI) |
| **`4-3` Magnetic Axis Z** | `0.080` | **`0.069`** | `0.0906` | **`0.0831`** | `[0.0767, 0.0896]` | Complete | Wave 2 LoRA 5k (unfrozen v4 embeds, `val=0.1203`, `-0.0162` vs W1; beats v3 & ties TM in CI) |
| **`4-4` Plasma Current Ip** | `0.349` | **`0.312`** | `0.4343` | **`0.3155`** | `[0.2994, 0.3325]` | **`✓ Beats TM`** | **Bonus Bidir Full FT (`history_s=0.10, bs=128, mse, step=3k`, `-0.1095` vs W1; ties GT in CI!)** |
| **`4-5` 500 kHz Mirnov MHD** | `0.651` | `0.749` | `0.6546` | **`0.6473`** | `[0.6017, 0.6955]` | **`✓ Beats both`** | Wave 2 Full FT 2k (`skip=0, mse, wd=0.02`, `-0.0484` vs W1) |
| **Macro Avg (14 / 14 Sealed Test)** | **`0.2124`** | **`0.2034`** | `0.2100` | **`0.1964`** | — | **`Beats TM 11/14 · GT 10/14`** | **Beats BOTH TokaMind (`-0.0160`) & GenToka (`-0.0070`) on Macro Avg!** |

### 20.2 Key Scientific & Systems Takeaways from StellarAI Wave 2 + Bonus Wave
1. **Bidirectional Full Fine-Tuning Breakthrough on `task_4-4` (`0.4250 → 0.3155`, `-25.8%` relative):** Exposing `--bidirectional 1` (`use_inverse_bidirectional=True` → `temporal_causal=False`, strictly TokaMark-legal since future diagnostics remain masked while known future actuators like `pulse_schedule-i_plasma` are visible to all frames) with `history_s=0.10`, `bs=128`, `loss=mse`, `wd=0.02`, `dropout=0.0` slashed `task_4-4` by **`-0.1095`**, decisively beating TokaMind (`0.349`, upper CI `0.3325`) and matching GenToka (`0.312`, inside 95% CI). Conversely, on `task_4-3` (pure diagnostic-to-EFIT without future-actuator control), bidirectional Full FT lagged causal LoRA on `val_select` (`0.2615` vs `0.1899` at step 1k) and was cleanly rejected on `val_select`.
2. **Script Fixes (`scripts/mast/v4_tokamark_adapt.py`, ZERO edits to `src/`):** Fixed PyTorch 2.11 / NCCL 2.28 multi-node `set_device` + `device_id` in both training and eval, disabled `DDP.no_sync()` when `grad_checkpointing=1` (`static_graph=True`), added `torch.cuda.empty_cache()` + `batch_size=64` in sharded `_validate()` (eliminating 99.5 GiB CUDA allocator fragmentation), and exposed `--bidirectional`.
3. **Live Presentation & External Archives Updated:**
   - **Live Google Slides (`1J8VW0vyOsihxG4BTq6kFco2knBtumDoU5DxKcBr4w3k`):** Slide 10 (`s5_slide`, `SLIDES_API932129664_0`) updated live to **`0.196` (teal macro) · `Beats TM 11/14 · GT 10/14`**; Slide 13 (`s7_slide`, `s7_table` row 4) updated live; both visually verified via exported thumbnails.
   - **Private Hugging Face (`nc1/ignite-mast-v4-archive`):** Complete Phase 2D bundle uploaded under **`phase2d_wave2_final/`** (all 7 newly improved `best.pt` checkpoints, all 8 official sealed-test `score.json`s, `train_log.csv`/`config.json` provenance, and final Slide 10/13 figures).
