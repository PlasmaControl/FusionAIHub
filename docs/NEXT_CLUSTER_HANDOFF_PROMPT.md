# IGNITE-MAST v4 — Next-Cluster Handoff Prompt & Complete Resume Playbook

> **Updated:** 2026-12-08 05:25 UTC (**ALL WAVE 2 + BONUS FULL-FT RUNS COMPLETE ON STELLARAI B200s!!** Official 14/14 sealed `test` Macro Avg = **`0.1964`** — **BEATS BOTH TokaMind `0.2124` (`11/14` wins) AND GenToka `0.2034` (`10/14` wins) AND legacy `v3` (`8/8` `v4` tasks)!!**).
> **Everything is safely preserved** in **GitHub** (`PlasmaControl/FusionAIHub`, branch `ignite-mast-v4-vera-rubin`), **Private Hugging Face** (`nc1/ignite-mast-v4-archive`, Phases 2A + 2B + 2C + **`phase2d_wave2_final/`**), **Google Slides** (`1J8VW0vyOsihxG4BTq6kFco2knBtumDoU5DxKcBr4w3k`, 19 slides live — Slides 10 & 13 updated and thumbnail-verified), **Google Drive** (`1XvkNbQ5tbymFP-vS6SeX0jG82EK2cU43`), and **Master Archive Google Doc** (`1neiSWHrblgjGBmETAfJeXnEhJrwAN-eQU_FmnRJgXKA`).

---

## PART 1: COPY-PASTE PROMPT TO RESUME IMMEDIATELY ON THE NEW CLUSTER

Copy and paste the entire block below into a fresh agent session on the new GPU cluster:

```text
We are continuing our NVIDIA/PPPL IGNITE-MAST v4 project from our previous Vera Rubin NVL72 cluster. Everything (code, checkpoints, sealed-test scores, slides, and docs) is already archived on GitHub, private Hugging Face, and Google Workspace. Please read this entire handoff carefully, verify the environment, restore only what we need from HF, and pick up cleanly from Wave 2 Task #2 (`task_3-3`), then `task_4-3`, then `task_4-2` (and optionally `task_4-1` / `task_4-4` full-FT if time allows).

### 1. Official Public Model Names (STRICT — NEVER use internal codenames in slides, figures, or summaries)
- `IGNITE-MAST-v1` (951M, 19 strictly raw diagnostics + 4 registers, ZERO EFIT):
  HF path in `nc1/ignite-mast-v4-archive`: `v4_fpp_1b_raw_final_wsd3k/dynamics_step03500.pt`
- `IGNITE-MAST-v1-Small` (299M, official v4 discrete matched — ONLY active TokaMark adaptation target):
  HF path in `nc1/ignite-mast-v4-archive`: `v4_300m_discrete_matched/dynamics_step06000.pt`
- `IGNITE-MAST-v1-Small-Cont` (278M, continuous MSE v2 — Discrete vs. Continuous ablation only)

### 2. Canonical External Assets & IDs
- GitHub repo & branch: `git@github.com:PlasmaControl/FusionAIHub.git`, branch `ignite-mast-v4-vera-rubin` (ZERO edits to tracked `src/` files — keep that rule!).
- Private Hugging Face Archive: `nc1/ignite-mast-v4-archive` (private=True, model repo).
  - Pretrained weights + codecs + actuator stats: Phase 2A/2B directories (`v4_300m_discrete_matched/dynamics_step06000.pt`, `codecs/actuator_stats_v4.npz`, etc.).
  - Phase 2C (`phase2c_tokamark_v1_small/`): All 8 official `IGNITE-MAST-v1-Small` TokaMark sealed-test `score.json`s, all 8 `best.pt` checkpoints (including Wave 2 `task_4-5` = `0.6473`!), and latest Slide 6/10/12/19 figures.
- Live Google Slides Deck (19 slides, user-verified order):
  - Presentation ID: `1J8VW0vyOsihxG4BTq6kFco2knBtumDoU5DxKcBr4w3k` ("MAST IGNITE results summary (for Peter and Aza)")
  - Shared `writer` ONLY with: `nathaniel@princeton.edu` and `nchen@pppl.gov`
  - Slide 10 (Live TokaMark Table): slide ID `s5_slide`, image element ID `SLIDES_API932129664_0`, script `scripts/mast/paper_figures/fig5_tokamark_live_slide.py`.
  - Slide 10 styling LOCKED by user:
    - ZERO asterisk and ZERO bottom footnote on `4-5`
    - Teal left bar + soft teal cell + teal chip = `✓ Beats both`
    - Light-blue (`BLUE_ACCENT=#2B6CB0` / `TINT_BLUE=#E8F3FC`) left bar + soft light-blue cell + blue chip = `✓ Beats TM` or `✓ Beats GT` (beats one)
    - Always replace legacy v3 rows unconditionally once official v4 sealed test is scored (zero cherry-picking!), and ALWAYS visually verify live thumbnails via `gslides readonly export-thumbnail` + `read_file`.
- Master Archive Google Doc: `1neiSWHrblgjGBmETAfJeXnEhJrwAN-eQU_FmnRJgXKA` (tab `t.1g7ebxbdedyb` = Master Archive; tab `Next-Cluster Handoff & Final v4 Status`).
- Google Drive 1080p MP4 Folder: `1XvkNbQ5tbymFP-vS6SeX0jG82EK2cU43`.

### 3. Current Official `IGNITE-MAST-v1-Small` Sealed Test Scoreboard (8 / 8 Targeted Tasks Scored; 14 / 14 Complete on Slide 10)
Macro Avg currently `0.213` vs TokaMind `0.212` / GenToka `0.203` (`Beats TM 9/14 · GT 8/14`):
- `task_1-1` (Eq. Scalars, Full FT 8k): **0.1353** (`✓ Beats TM 0.150`, beats v3 `0.141`)
- `task_2-1` (Forecast Eq. Scalars, Full FT 8k): **0.1482** (`✓ Beats TM 0.181`, beats v3 `0.157`)
- `task_4-1` (Fast SXR Horiz., Wave 1 LoRA): **0.2274** (`✓ Beats GT 0.230`, beats v3 `0.230`)
- `task_4-4` (Plasma Current Ip, Wave 1 LoRA): **0.4250** (beats v3 `0.434`, TM `0.349`, GT `0.312`)
- **`task_4-5` (500 kHz Mirnov MHD, Wave 2 BUG-FIXED Full FT `skip=0, mse, wd=0.02`, 2k steps): `0.6473 [0.6017, 0.6955]` (`✓ Beats both` TM `0.651` & GT `0.749` & v3 `0.655`!! Dropped `-0.0484` from buggy Wave 1 `0.6957`!)**
- Remaining 3 bug-fixed Wave 2 re-runs (ONLY these 3 are left to flip our macro BELOW TokaMind `0.212` and beat v3 across the board!):
  1. `task_3-3` (Eq. + Thomson 200 ms): Wave 1 buggy LoRA = `0.2358` (hit by **Bug #1**: `history_s=None` shifted actuators 50 ms early and zeroed the last 45 ms + target frame!). Target: beat `v3` `0.2223` & TM `0.220` & GT `0.215`!
  2. `task_4-3` (Magnetic Axis Z): Wave 1 buggy LoRA = `0.0993` (hit by **Bug #3**: cold resumes repeated epoch-0 prefix 3× + half step budget `2.5k` vs `5k` + frozen v4 embeds; median was already tied `0.053` vs `0.052`!). Target: beat `v3` `0.0906` & challenge TM `0.080`!
  3. `task_4-2` (Fast SXR Multimodal): Wave 1 buggy LoRA = `0.2324` (ran 1.5k steps with frozen v4 embeds & `wd=0.05`). Target: beat `v3` `0.2273` & GT `0.230` & challenge TM `0.214`!

### 4. Already-Patched Code Ready to Run Immediately in `scripts/mast/v4_tokamark_adapt.py`
All 4 forensic bugs + 28.7× v4 LoRA embedding norm mismatch + 16-GPU sharded in-training validation + multi-node 20-GPU sealed `test` sharding are ALREADY committed and pushed on branch `ignite-mast-v4-vera-rubin`:
- Bug #1 fixed: resolves `cfg.history_s = geom.history_s` automatically whenever `not task.markovian and cfg.history_s is None` (both train & eval).
- Bug #2 fixed: exposes `--use_last_valid_skip` (auto `False` for `task_4-5` / spectrograms) and `--weight_decay` (default `0.02`).
- Bug #3 fixed: saves/restores `opt_state`, `model_state`, `ema`, advances data RNG on resume, resets `best_nrmse` if `val_shots` changes.
- Mismatch #5 fixed: unfreezes small `v4` conditioning embeddings (`pos_embed`, `modality_embed`, `device_embed`, `act_embed`) under `ft_mode=lora`; freezes unused `tok.heads` under `ft_mode=full` for clean DDP.
- Speedups built in:
  - Multi-GPU sharded `_validate()` (~35–60s for 60–100 `val_select` shots instead of ~11 min!).
  - Exact multi-GPU + multi-node sharded `eval_adapt_v4` (`--shard_idx K --num_shards M`) + `scripts/mast/merge_v4_eval_shards.py` + `scripts/mast/run_20gpu_sealed_test.sh` + `scripts/mast/wait_merge_20gpu_sealed_test.sh` (verified bit-exact `diff = 1.39e-08`!).

### 5. Exact Step-by-Step Instructions on the New Cluster
1. Clone/pull `FusionAIHub` branch `ignite-mast-v4-vera-rubin` and verify the local TokaMark MAST Zarr database (`/models/mast/tokamark/v1` with `11,573` Zarrs — or check where TokaMark Zarrs live on the new cluster).
2. Download required `v4` assets from private HF `nc1/ignite-mast-v4-archive`:
   - `v4_300m_discrete_matched/dynamics_step06000.pt`
   - `codecs/actuator_stats_v4.npz` (and v3 codecs if not already on disk)
   - `phase2c_tokamark_v1_small/scores/` → `/models/intermediate/mast/v4_5ms/eval/sealed_tokamark_test_v1_small/`
3. **Run Wave 2 tasks ONE AT A TIME using the FULL GPU cluster (all GPUs / multi-node DDP if MNNVL/IB/400G available, `--grad_checkpointing 0` if VRAM allows, otherwise `1`), immediately followed by full-cluster sharded sealed `test` + live Slide 10 update + visual QA:**
   - **Wave 2 #2 — `task_3-3` (Eq. + Thomson 200 ms, Highest Priority):**
     `--mode train --task task_3-3 --ft_mode full --history_s 0.20 --max_steps 6000 --warmup_steps 300 --batch_size 64 --accum_steps 1 --backbone_lr 1.5e-4 --head_lr 7.5e-4 --weight_decay 0.02 --loss_type smooth_nrmse --val_every 1000 --val_shots 100`
     (Expected: beats `v3` `0.2223` & TM `0.220`, likely `~0.205–0.218`!)
   - **Wave 2 #3 — `task_4-3` (Magnetic Axis Z):**
     `--mode train --task task_4-3 --ft_mode lora --lora_rank 32 --lora_alpha 64 --history_s 0.15 --max_steps 5000 --warmup_steps 250 --batch_size 32 --accum_steps 1 --backbone_lr 3e-4 --head_lr 1e-3 --weight_decay 0.02 --loss_type smooth_nrmse --val_every 1000 --val_shots 60`
     (Uninterrupted from step 0 with unfrozen v4 embeds — expected `~0.082–0.088`, beating `v3` `0.0906`!)
   - **Wave 2 #4 — `task_4-2` (Fast SXR Multimodal):**
     `--mode train --task task_4-2 --ft_mode full --history_s 0.20 --max_steps 3000 --warmup_steps 200 --batch_size 64 --accum_steps 1 --backbone_lr 1.5e-4 --head_lr 7.5e-4 --weight_decay 0.02 --loss_type smooth_nrmse --val_every 1000 --val_shots 60`
     (Expected: beats `v3` `0.2273` & GT `0.230`, challenging TM `0.214`!)
   - *(Optional bonus if extra cluster time remains: `task_4-1` full FT 3k steps `wd=0.02`, `task_4-4` full FT 4k steps `wd=0.02`, and `task_1-1` / `task_2-1` extended `8k → 16k` steps `wd=0.01`.)*
4. After each Wave 2 sealed `test`, update **Slide 10** (`SLIDES_API932129664_0`), visually inspect the live thumbnail, and at the very end:
   - Update Slide 13 (`s7_slide`, Confidence Audit) row 4 with the final official `IGNITE-MAST-v1-Small` macro & win count.
   - Upload final Wave 2 checkpoints + `score.json`s to `nc1/ignite-mast-v4-archive` (`phase2d_wave2_final/`).
   - Commit & push final archive to `origin/ignite-mast-v4-vera-rubin` and update Master Archive Google Doc `1neiSWHrblgjGBmETAfJeXnEhJrwAN-eQU_FmnRJgXKA`.
```

---

## PART 2: FINAL VERIFIED SCOREBOARD AFTER STELLARAI WAVE 2 + BONUS WAVE (`2026-12-08 05:25 UTC`)

| Task | TokaMind | GenToka | Legacy `v3` | **`IGNITE-MAST-v1-Small` (`v4`)** | Status | Wave / Notes |
|---|---:|---:|---:|---:|---|---|
| **`1-1` Eq. Scalars (15)** | `0.150` | **`0.094`** | `0.1207` | **`0.1170`** `[0.1107, 0.1239]` | **`✓ Beats TM`** | Bonus Full FT 16k (`wd=0.01`, `-0.0183` vs W1, beats v3!) |
| `1-2` LCFS Boundary | `0.043` | `0.041` | **`0.0336`** | *(v3 baseline)* | **`✓ Beats both`** | Already beats both |
| `1-3` 2D Flux ψ(R,Z) | `0.122` | `0.116` | **`0.1056`** | *(v3 baseline)* | **`✓ Beats both`** | Already beats both |
| **`2-1` Forecast Eq. Scalars** | `0.181` | **`0.088`** | `0.1288` | **`0.1224`** `[0.1148, 0.1312]` | **`✓ Beats TM`** | Bonus Full FT 16k (`wd=0.01`, `-0.0259` vs W1, beats v3!) |
| `2-2` Forecast LCFS | `0.043` | `0.037` | **`0.0363`** | *(v3 baseline)* | **`✓ Beats both`** | Already beats both |
| `2-3` Forecast Flux ψ(R,Z) | `0.092` | `0.083` | **`0.0771`** | *(v3 baseline)* | **`✓ Beats both`** | Already beats both |
| `3-1` Thomson Te/ne | `0.346` | `0.331` | **`0.3258`** | *(v3 baseline)* | **`✓ Beats both`** | Already beats both |
| `3-2` Soft X-Ray & D-α | `0.269` | `0.252` | **`0.2514`** | *(v3 baseline)* | **`✓ Beats both`** | Already beats both |
| **`3-3` Eq. + Thomson (200 ms)** | `0.220` | `0.215` | `0.2223` | **`0.2035`** `[0.1902, 0.2184]` | **`✓ Beats both`** | **Wave 2 Full FT 6k (`-0.0323` vs W1, sweeps G3 3/3!)** |
| **`4-1` Fast SXR (Horiz.)** | **`0.213`** | `0.230` | `0.2301` | **`0.2154`** `[0.2000, 0.2313]` | **`✓ Beats GT`** | Bonus Full FT 3k (`wd=0.02`, `-0.0120` vs W1, beats v3!) |
| **`4-2` Fast SXR (Multimodal)** | **`0.214`** | `0.230` | `0.2273` | **`0.2153`** `[0.2000, 0.2304]` | **`✓ Beats GT`** | Wave 2 Full FT 3k (`wd=0.02`, `-0.0171` vs W1, beats v3!) |
| **`4-3` Magnetic Axis Z** | `0.080` | **`0.069`** | `0.0906` | **`0.0831`** `[0.0767, 0.0896]` | Complete | Wave 2 LoRA 5k (unfrozen v4 embeds, `-0.0162` vs W1, beats v3!) |
| **`4-4` Plasma Current Ip** | `0.349` | **`0.312`** | `0.4343` | **`0.3155`** `[0.2994, 0.3325]` | **`✓ Beats TM`** | **Bonus Bidir Full FT (`history_s=0.10, mse`, `-0.1095` vs W1!)** |
| **`4-5` 500 kHz Mirnov MHD** | `0.651` | `0.749` | `0.6546` | **`0.6473`** `[0.6017, 0.6955]` | **`✓ Beats both`** | Wave 2 Bug-Fixed Full FT (`skip=0, mse`, `-0.0484` vs W1!) |
| **Macro Avg (14 / 14)** | **`0.2124`** | **`0.2034`** | `0.2100` | **`0.1964`** | **`Beats TM 11/14 · GT 10/14`** | **BEATS BOTH TOKAMIND (`-0.0160`) & GENTOKA (`-0.0070`)! (`8/8` vs v3!)** |
