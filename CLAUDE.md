# FusionAIHub — notes for Claude

A foundation model of DIII-D tokamak plasmas. Active work is **IGNITE**: frozen per-modality
codecs (Phase A) turn every diagnostic into discrete tokens, and a MaskGIT dynamics model
(Phase B) rolls frames forward under actuator control (NBI, ECH, coils, ...). Everything else in
`src/` is the older FAITH/E2E line and is legacy.

Development started on OLCF Frontier (AMD MI250X, ROCm, `/lustre/orion/fus187/...`) and moved
to Princeton **StellarAI** (NVIDIA B200) in October 2026. Frontier is retired. Write new work for
StellarAI.

## Environment and tests

- pixi, Python 3.11. The package is `faith` (hatchling); its code lives in
  `src/tokamak_foundation_model`. On StellarAI always use the `stellarai` env (torch 2.11 +
  cu128). Envs `default`/`fdp`/`frontier` exist in `pyproject.toml` for other machines.
- Always pass `--frozen`. A newer pixi re-resolving rewrites `pixi.lock` in format only, so
  do not commit such a diff.
- Tests (CPU, about 3 min, no conftest):
  `pixi run --frozen -e stellarai python -m pytest tests -q`
  The Phase-B tests (`tests/ignite/test_phaseb_*.py`) are the fast check for dynamics changes.
  - Tests that need data or checkpoints skip themselves when the files are missing.
  - Known failures, all legacy e2e and unrelated to IGNITE (as of 2026-10-26):
    - `test_spectrogram_integration::test_split_spectro_target_by_step_*`:
      `scripts/training/train_e2e_stage2_delta.py` imports `train_e2e_stage1` as a sibling
      module.
    - `test_full_model::test_training_learns_actuator_conditioning` (cos_sim 0.91 vs 0.9).
    - `test_spectrogram_tokenizer::test_frequency_selectivity` is flaky at its 0.9 threshold.
- Login node: heavy Python gets OOM-killed silently (exit 137). Use
  `srun -N1 --account=kolemen --partition=cpu --mem=96G ...` or a GPU job.
  Scripts that compute nodes run must sit on shared storage (`/scratch/gpfs`), never `/tmp`.

## Layout

| Path | What |
|---|---|
| `src/tokamak_foundation_model/ignite/` | **Active.** IGNITE codecs and dynamics (see below). Reuses no FAITH model code, only `data/` and external libraries (rule in `ignite/__init__.py`). |
| `src/tokamak_foundation_model/data/` | HDF5 loader shared by everything: `data_loader.py` (`TokamakH5Dataset`, `SIGNAL_CONFIGS`, `MOVIE_CONFIGS`) and `multi_file_dataset.py` (`TokamakMultiFileDataset`, samplers, `filter_*_present_files`). `config/` is Hydra, used only by `scripts/data_preparation/prepare_data.py`. |
| `src/tokamak_foundation_model/{e2e,models,trainer,utils}` | Legacy (FAITH E2E stage 1/2/3, Aurora, AE baselines). Don't extend them. |
| `scripts/slurm_stellarai/` | **Current launchers**: `launch_ss75g_<run>.sh` (incl. `l48` = 48 layers, `live_unroll` = rollout loss), `ckpt_scorecard.sh`, `scorecard_watch.sh`, `rollout15_examples.sh`, `rollout_val_sweep.sh`, `_stellarai_common.sh`. |
| `scripts/slurm_frontier/` | Frontier launchers. **Still required on StellarAI**: `launch_ss75full.sh` (the canonical recipe, documenting every env knob), `train_dynamics.sh`, `eval_dynamics.sh`, `rollout15_examples.sh` and `_srun_rank_wrapper.sh` are chain targets of the StellarAI scripts. The rest (`train_e2e_*`, `eval_e2e_*`, `mode_audit_*`, `poc_*`, `_specport_*`) are legacy. |
| `scripts/data_fetching_fdp/` | DIII-D shot fetch over the Fusion Data Platform (run on a login node; has a README). |
| `scripts/data_preparation/` | Raw shots to `{shot}_processed.h5`, stats, and cache helpers (`extend_frame_cache.py`, `scan_*`). |
| `scripts/{slurm,slurm_rocm,training,data_fetching_omega}`, `archive/` | Legacy. |
| `analysis/` | Scorecard, rollout scoring, demo figures and videos (below). Many older scripts hardcode Frontier paths. |
| `docs/IGNITE_DESIGN.md` | IGNITE architecture and decision log; module docstrings cite its §s. `IGNITE_CODEC_RETRAIN_SPEC.md` covers the spectro codec retrain. The other docs are legacy E2E plans. |

### `ignite/` modules
- **Codec configs**: `config.py` is the single source of truth for codec dataclasses and
  shape contracts (`SpectroCodecConfig`, `VideoCodecConfig`, `FastTSCodecConfig`,
  `SlowTSCodecConfig`).
- **Codecs**, one family per file group:
  - spectrogram: `nets.py`, `quantizer.py` (FSQ), `codec.py`, `discriminator.py`, `losses.py`, `data.py`
  - video: `video_*.py`
  - slow time series: `slow_ts_*.py`
  - fast time series (filterscopes): `fastts_*.py`; `fastts_train.py` is its trainer
- **Codec training and acceptance**: `train_codec.py` (DDP codec trainer and the `_DDPState`
  DDP helper), `gate.py` (codec acceptance gate), `spike.py` (small probe trainer plus
  `discover_shots`).
- **Dynamics model**:
  - `dynamics_config.py`: `FROZEN_MODALITIES` gives the canonical frame order.
  - `frame_layout.py`: `FrameTokenizer` and the FSQ code↔coords helpers.
  - `dynamics.py`: `DynamicsBackbone` with factorized space/time blocks.
  - `maskgit.py`: `MaskGITDynamics`, with `training_loss`, `rollout_loss` (the
    straight-through Gumbel unroll), `generate_frame` and `rollout`.
- **`train_dynamics.py`**:
  - Builds the frame-code cache (`--precompute`, `--build_presence`, `--patch_actuators`)
    and trains.
  - `TrainConfig` fields declared with `_option(...)` become CLI flags automatically
    (`_add_config_flags`), so the field help strings are the flag docs.
  - To add a training knob, add a field here, a `--flag` line in
    `scripts/slurm_frontier/train_dynamics.sh`, and its env default in `launch_ss75full.sh`.
- **`eval_dynamics.py`**: rollouts, decoding, figures, actuator scenarios
  (`--actuator_mode scale:pinj=0@50`), CFG guidance, consensus.
- **Expected frames** (added 2026-10-26):
  - `MaskGITDynamics.rollout(return_mean=True)` also returns each predicted frame's
    expected FSQ coordinates, `(B, F, n_tok, n_levels)` in `[0, 1]`, given the sampled
    history. They come from the first, fully masked decode step and add no forward pass.
  - The sampled rollout is unchanged.
  - Requires a categorical head, every vocabulary equal to `prod(fsq_levels)`, and
    `consensus_n == 1`; see `can_return_mean`.
  - Archives store them as `mean__<m>` / `realmean__<m>` (float16). Read them back with
    `eval_dynamics.archived()`.
  - `decode_flat` takes either long codes or float coordinates. The coordinates map
    affinely to the decoder input, fitted per codec and checked to be exact.

### Codecs (frozen `ignite_codecs_v4`)
- Encoder and decoder are both `x_transformers.Encoder` stacks (bidirectional
  self-attention, no causal mask, no cross-attention). The decoder mirrors the encoder:
  same depth and width, patch embedding in, linear patch head out.
- Differences per family:

  | Family | Modalities | Width × depth (enc and dec) | Output head |
  |---|---|---|---|
  | Spectrogram | ece, bes, mhr, co2, mirnov | d256 × 6 | linear `to_pixels` per patch, unpatchify, then a residual 6-conv dilated refinement head (zero-init last conv) |
  | Video | tangtv | d256 × 6 | linear `to_pixels`, unpatchify, residual 4-conv refinement head |
  | Slow-TS | ts_*, cer_*, mse | d128 × 4 | linear `to_signal` per patch, unpatchify |
  | Fast-TS | filterscopes (envelope) | d256 × 6 | gain/shape split: 3 gain tokens → MLP `gain_head`, shape tokens → linear `to_pixels` + `shape_unmix` |

- No decoder uses noise injection.
- All codecs use FSQ levels (8,5,5,5), giving 1000 codes per token.
- Dynamics output heads (`frame_layout.FrameTokenizer.heads`):
  - Each modality has its own `nn.Linear(d_model, 1000)`, shared across that modality's
    token positions.
  - They are applied after the backbone's final LayerNorm (`out_norm`).
  - Untied from the input code embeddings.
  - The optional latent head (`latent_head`) outputs `2 × n_levels` (a Gaussian per FSQ
    level) instead.

CLIs are argparse: `python -m tokamak_foundation_model.ignite.<module>`.

## IGNITE on StellarAI

Data, all under `/scratch/gpfs/EKOLEMEN/ps9551/ignite/` (`DATA_ROOT` = `.../ignite/models`):
- `models/ignite_codecs_v4/<modality>/codec_best.pt`: the frozen codecs. Pass
  `CODEC_TMPL=$DATA_ROOT/ignite_codecs_v4/{m}/codec_best.pt`; the cache's
  `_codec_manifest.json` still holds Lustre paths.
- `models/ignite_prod_v4/frame_codes/`: the cache, one `<shot>.pt` per shot
  (`codes`, `actuators`, `n_frames`, `vocabs`) plus `_codec_manifest.json` and `_presence.json`.
- `models/ignite_prod_v4/act_global/`: dataset-wide actuator normalisation (`IGNITE_ACT_GLOBAL`).
  It is stored in the checkpoint as `cfg_act_global`, and eval refuses a set/unset mismatch.
- `models/ignite_prod_v4/runs/<run>/` holds:
  - `dynamics_latest.pt` (resume point) and `dynamics_best.pt` (best masked CE)
  - `dynamics_step<N>.pt` (frozen snapshots)
  - `split_shots.json`, `loss_history.jsonl`, `scorecard_<step>/`
- `tend_all.json` (`LIVE_END_JSON`), `demo_figures/`.
- Coverage (checked 2026-10-26):
  - The cache holds 8,751 shots and covers the whole split: train 7,877, val 441,
    test 436, 15 pinned.
  - `act_global` covers the whole cache (8,753 entries since 2026-11-04, incl. 199597
    and 186114). Seven test shots (204033, 204036, 204060, 204222, 204557, 204728,
    204777) were rebuilt from an FDP re-fetch whose coil channels (`rmp`, `i_coil`)
    differ from the cache; see `scratch/fdp_actglobal_missing_20261104/NOTE.md`.
  - `tend_all.json` (from `analysis/shot_duration.py`, a noise-floor consensus of TS,
    bolometer, neutron and CO2 signals) is wrong by more than 1 s on about 1 in 5 shots
    (checked 2026-11-08 against the plasma current: 204876 disrupts at ~1.7 s but has 5.48;
    192883 runs to ~8.2 s but has 4.11). `backfill_act_global.py --co2-tend --tend-only`
    writes the plasma-current end time (`ip_end`: first drop of |Ip| below 10% of its
    peak after the peak) to `<models_dir>/plasma_end/` and `<models_dir>/tend_ip.json`,
    for the training cache and the FDP caches. On the 3,334 cache shots in both tables the
    median difference is 0.01 s, but 550 differ by more than 1 s.
  - About 22% of the cache has no plasma (Ip peak below 100 kA): 1,664 train, 96 val,
    85 test shots. Checked on raw traces (2026-11-08): BT ~0 (field off) or BT on with
    Ip of a few kA (coil tests, failed breakdowns). `tend_all.json` gives 302 of them an
    end time; the others count as live to the end. Their spectrogram codes still change
    from frame to frame (noise), so "codes change" does not mean plasma.
  - `ignite_prod_v4/tend_ip_fallback.json` (`--merge --fallback tend_all.json`): the
    Ip end where there is one, `tend_all.json` for the rest (no plasma, no raw file).
    `ss75g_l48_spec3_h16` trains on it from leg 28076 on (2026-11-09; 24079 is held,
    superseded).
  - CO2 is flat in 3,947 cache shots (`scratch/co2_prod_check/flat.json`): 3,752 of the
    3,754 shots 190000–193999 and 195 above 200000. Their raw files on tigerdata hold no
    CO2 at all (no BCI path, no `DEN*UF`), but FDP PTDATA does (190599: four live
    channels). Re-encoding from 2026-11-09 (`--co2-tend --shots <flat.json shots>`, log
    `scratch/co2_tend_backfill/prod_co2.log`). A full pass redoes shots whose record
    came from `--tend-only` (no `co2_checked`). Shots whose `DEN*UF` are missing from
    FDP's PTDATA index (about 1 in 13 FDP shots) have no CO2 and are recorded as such.
    Shots without a readable raw file (48 missing on tigerdata, 193197 truncated) are
    re-encoded from the CO2 fetch alone and keep their `tend_all.json` end time.
    203409 fails: its CO2 is shorter than its entry's 219 frames.
  - `tend_all.json` has only 3,828 shots, so 3,441 of 7,877 training shots have a plasma
    end time. The rest count as live to the end: no post-shot masking, and only start
    windows 0–9. Every StellarAI run trains this way.
  - There is no `_presence.json`, so `MASK_ABSENT=1` needs `BUILD_PRESENCE=1` first.
  - The cache spans shots 190000–204999 (no shot in 199500–199700). Paper use-case shots:
    200729 is pinned to val, and so are the detachment shots 201081/201085 (`PIN_VAL` default; moved from train to val in `ss75g_l48_spec3_h16` from leg 36014 on, 2026-11-10); 190735/190736 are pinned to train and val (the paper must not
    call them held out, and the user does not want their training membership mentioned);
    203213 is one of the 32 in-training skill shots.
  - `act_global/<shot>.pt` = `{actuators_raw (float32), actuators_global (float16)}` with
    `global = (raw - mu) / sd` from `act_global_stats.npz` (training-set stats; channels
    with `present=False` are 0). The Frontier builder was not ported;
    `scratch/fdp_eval_shots_20261103/build_actglobal.py` rebuilds entries from a
    `{shot}_processed.h5` via `train_dynamics._raw_actuators`.
  - `preprocessing_stats.pt` is per channel and dataset-wide (TS `log_standardize`,
    CER/MSE `standardize`). cer_rot T01 and T03 have corrupt stats (mean ~-1e26, std
    ~1e28), so the codec sees those two chords as a constant.
- Raw HDF5 shots are not in the cache dir, but most raw files are on
  `/tigerdata/EKOLEMEN/d3d_fusion_data/<shot>.h5` (readable from StellarAI login nodes).
  Evals run with `IGNITE_EVAL_RAW_GT=0`.
- New shots (FDP, `scripts/data_fetching_fdp/`, README there):
  - `run_async.sh` (login node, `setsid nohup`) drives two campaigns: ascending
    205000–207888 -> `models/ignite_fdp_205000_v4/frame_codes`, descending 189999→100000
    -> `models/ignite_fdp_below190000_v4/frame_codes`. Since 2026-11-09 the plans also
    cover the training cache's gap 194000–199999: ascending does 194000–196999 after
    207888, descending does 199999→197000 after 180000 (tokens land in those two dirs).
    Each fetch of a shot already on tigerdata leaves the old file as an old version
    (~70 TB for 180000–199999); usage was 357/500 TB after support's purge on 11-09. Status:
    `scratch/fdp_async_control/status.json`, `driver.log`. Restarted 2026-11-03 22:32
    after a stall since 10-29 (about 110 shots encoded by then). These tokens are NOT
    in the training cache or split yet; the user will add them to train/val later
    (they also need `act_global` entries).
  - CO2 below shot ~190000 (no MDSplus BCI path) comes from the PTDATA fallback
    `DEN{R0,V1,V2,V3}UF`. Until 2026-11-08 `fetch_shot._repair_ptdata` replaced those
    reads with an all-zero TDI `PTDATA2()` read, so CO2 was flat in every FDP shot
    fetched before then that lacked BCI. Fixed (an all-zero TDI read never replaces
    data); the staged read matches BCI (r >= 0.985, same scale). Existing token entries
    are re-encoded by `backfill_act_global.py --co2-tend`. The kept read must carry a
    `repaired:` tag: a leftover `defect:` note in the fetch log fails the shot in
    `validate_pipeline.validate_fetch_log` (that failed 332 shots on 2026-11-08/09 and
    stopped both campaigns at their then-cumulative 200-failure limit). Since 2026-11-09
    a lane stops only on a run of failures: 40 of its last 50 finished shots
    (`async_pipeline.RECENT_*`, `recent_failed` in `status.json`; normal is ~8/50).
    A driver that restarts every 2 min with nothing in flight is at that limit. Every shot
    checks the plan's `source_sha256` before fetching, so editing a pinned file
    (`fetch_shot*.{py,sh}`, `mds_reader.py`, ...) fails each new shot until both plans
    are updated: update them in the same step (this stopped both lanes 22:55-23:33 on
    2026-11-09; 84 shots requeued). `supervise.sh` runs `reset_crashed.py` before each
    driver start, which requeues BrokenProcessPool failures up to 3 times. From
    2026-11-09 ~20:00 read-pool workers were SIGKILLed from outside (no OOM kill; cause
    unknown); `fetch_shot_fast.sh` now reruns such a pass with one worker.
  - `scratch/fdp_async_control/keeper.sh` (login-node loop, every 10 min, stop with
    `touch .../STOP_KEEPER`) restarts `supervise.sh` and `renew_token.sh` if they die
    and lists problems (no shot published for 2 h, a lane not `running`, token < 1 h,
    TigerData > 480 TB) in `alerts_now.txt` / `ALERTS.log`. No crontab on StellarAI
    and no ssh from compute nodes, so after a login-node reboot start `keeper.sh`
    by hand (it starts the rest). After the 2026-11-10 maintenance (login node rebooted ~06:30)
    this also needed `scorecard_watch.sh` restarted; in-flight shots resumed from
    `fetched`, but tigerdata was slow for ~30 min (archive copies ~7 MB/s), which held up
    the encode `srun` forks until the copies finished. The token is replaced only after it expires (about 20:43 daily),
    so both lanes show `waiting_for_token` for about an hour before that (the pipeline
    admits no shot with under 1 h left); the keeper alerts only if renewal fails or
    is 20 min overdue.
  - Archives owned by another user (kb0246, mode 600) cannot be replaced (rename gives
    EIO); `async_pipeline.archive_job` now writes those to `d3d_fusion_data/fdp_refetch/`.
  - The FDP token (`~/.fdp/token` -> `cache/d3d.token`) lasts 24 h and is renewed
    automatically (from 2026-11-05) by `scratch/fdp_async_control/renew_token.sh`, a
    login-node loop (log `renew_token.log`, stop with `touch .../STOP_RENEW`). It calls
    `renew_token.py`, which answers pelican's credential-file password prompt through a
    pseudo-terminal from `~/.config/pelican/.credential-password` (mode 600, written by
    the user; never print it). pelican ignores `--no-password` and `--credential-file`
    in `token setup` (7.26.3). If the refresh token expires, the user must log in again
    in a terminal (`pixi run fdp login` in `fdp-demo`); the log then shows rc!=0.
  - The controller's own scratch cap is 40 TB (`async_pipeline.py`, raised from 35 TB on
    2026-11-05); the fileset quota is 50 TiB. Most of the fileset (20.9 TB of our 22.7 TiB)
    is `ps9551/passive_micer/` (CER spectra, unrelated to IGNITE), not the FDP pipeline.
  - A failed shot keeps only its logs and `report.json`; `drop_failed_h5` deletes its
    H5s (the raw stays only while an archive job holds it). About a third to a half of
    fetches fail (BrokenProcessPool in the FDP client, MDS errors).
  - 199597 and 186114 (paper shots missing from the cache) are being fetched,
    preprocessed and encoded by `scratch/fdp_eval_shots_20261103/run.sh <shot>` (logs
    `<shot>.out`, `work/<shot>/`). Then: copy `work/<shot>/frame_codes/<shot>.pt` into
    `ignite_prod_v4/frame_codes/`, run `build_actglobal.py work/<shot>`, and add both to
    `val` in `runs/ss75g_l48_spec3_h16/split_shots.json` only (changing the split of a
    running run reshuffles its 256 fixed val windows).

Launch chain: `sbatch scripts/slurm_stellarai/launch_ss75g_<run>.sh` → exports env vars →
`exec scripts/slurm_frontier/launch_ss75full.sh` → `train_dynamics.sh` (sources `CLUSTER_ENV`,
i.e. `_stellarai_common.sh`) → `srun _srun_rank_wrapper.sh python -m ...train_dynamics`. No
torchrun.
- Settings: 8 tasks × 8 GPUs per node, `--account=kolemen` or `nstx-u`, 12 h legs.
  Logs go to `logs/%x_%j.out` in the repo (gitignored).
- Next leg: `sbatch -d afterany:<jobid> <same launcher>`, which resumes from
  `OUT_DIR/dynamics_latest.pt`.
- Fork a run with `WARM_FROM=<run dir>` (first leg copies its latest checkpoint and split).
- Keep `nodes × 8 × BATCH_SIZE × ACCUM_STEPS` equal to the run's effective batch
  (128 or 256) when changing the node count.
- `sbatch --export` splits values on commas, so comma lists (shot lists, `PIN_TRAIN`) live
  inside the scripts.
- Smoke-test a launcher on one GPU in about 5 min:
  `sbatch -N1 --ntasks-per-node=1 --gpus-per-node=1 -t 0:45:00 --export=ALL,OUT_DIR=<scratch dir>,STEPS=<resume step+20>,CKPT_EVERY=10,SNAPSHOT_EVERY=0,VAL_WINDOWS=8 <launcher>`
  Then delete `OUT_DIR`, because each checkpoint is 3.6 GB (10 GB at 48 layers).
  - Validation and `dynamics_latest.pt` both happen every `CKPT_EVERY` steps (default
    200). The final step doesn't save, so a smoke run needs `CKPT_EVERY` < `STEPS`.
- Throughput and memory per GPU on B200, d1024, micro-batch 2, gradient checkpointing:

  | Run | Setup | Time per step | Memory |
  |---|---|---|---|
  | 16 layers (`live_aug`) | 64 GPUs | 1.8 s | — |
  | 16 layers, block forcing + depth-2 forecasts + accumulation 4 (`evt`) | 32 GPUs | ~20 s | — |
  | 16 layers + rollout loss, horizon 8 (`live_unroll`) | 64 GPUs | 4.8 s (3.0 s of it the unroll) | 44 GB |
  | **48 layers** (`launch_ss75g_l48.sh`) | 8 GPUs, smoke job 6101 | 5.2 s (early, before scheduled sampling ramps in) | 72 GB of 180 GB |
  | 48 layers, 2 nodes, accumulation 4 | 16 GPUs, job 6668 | 20.4 s | 75 GB |
  | 48 layers, 4 nodes, accumulation 2 | 32 GPUs, job 6647 | 10.4 s | 78 GB |

  At 78 GB, depth is not limited by memory. A 48-layer checkpoint is 10 GB.
- `ss75g_l48_spec3_h16` (job 10089, started 2026-11-03 ~18:00): 48 layers from scratch
  with exactly `ss75g_spec3_h16`'s settings (LR 1e-3, warmup 100, rollout h16 w1 from
  step 0, spec weight 3 via `mod_weights.json`, SNAPSHOT_EVERY 1000, STEPS 40000), via
  `launch_ss75g_l48.sh` + env, 4 nodes, micro-batch 1 × accum 4 (bs 2 would exceed the
  180 GB). 50.9 s/step, 119 GB/GPU, ~850 steps per 12 h leg. Chain further legs with
  the SubmitLine of 13420 (`sacct -j 13420 -o SubmitLine%1500`) and `-d afterany:<prev>`.
  From leg 12509 on it selects on `val_task` (`BEST_METRIC=task,SKILL_GUMBEL=3,
  SKILL_EVERY=400`); from leg 13420 on also `CKPT_EVERY=100` (a 12 h leg is ~850 steps,
  so saving every 200 lost up to ~2 h per timeout). Chain with 13420's SubmitLine.
  The discriminator count is 7,709,843 (not 7,709,876).
  The old `ss75g_l48` run (to step ~16800) was cancelled 2026-11-02.
- Parameter counts: dynamics d1024×48 = 838,046,360; 15 v4 codecs = 129,358,000
  (discriminators 7,709,876 extra, training only); total 967,404,360 ("about 1B").
- `ss75g_l48` layouts. All keep the effective batch at 128, so legs of different sizes
  resume each other's `dynamics_latest.pt` in one chain:

  | Nodes | Command | Steps per 12 h leg |
  |---|---|---|
  | 8 (script default) | `sbatch scripts/slurm_stellarai/launch_ss75g_l48.sh` | about 8,000 (8-node step time not yet measured) |
  | 4 | `sbatch -N4 --export=ALL,ACCUM_STEPS=2 scripts/slurm_stellarai/launch_ss75g_l48.sh` | about 4,150 |
  | 2 | `sbatch -N2 --export=ALL,ACCUM_STEPS=4 scripts/slurm_stellarai/launch_ss75g_l48.sh` | about 2,100 |

  - StellarAI has 20 B200 nodes, and an 8-node job can wait a day for whole free
    nodes. Take a smaller layout when the queue is full.
  - The top-priority pending job holds idle nodes for itself (state `planned` or
    `mixed-` in `sinfo`). A 2-node leg with `--time` short enough to end before that
    job's start (`squeue --start`) backfills onto them at once.
  - Chain it in with `scontrol update JobId=<next leg> Dependency=afterany:<new job>`.
  - A leg that times out loses the steps after its last `CKPT_EVERY` save.
  - QOS limits: jobs up to 4 h go to `gpu-short`, longer ones to `gpu-medium` (up to
    24 h). Each allows 10 jobs per user, counting queued ones, so a long chain plus
    12 h scorecards can fill `gpu-medium`. A 4 h backfill leg can still go on
    `gpu-short` (`--qos=gpu-short --time=4:00:00`).
- The launchers' `D_MODEL`, `DEPTH` and `N_HEADS` are stored in the checkpoint. A run
  cannot warm-start into a different depth, so `ss75g_l48` trains from scratch on
  `ss75g_live`'s `split_shots.json`.

Judging checkpoints: `val_loss` (masked CE on fixed windows) does **not** track rollout
quality. Over 24 scored checkpoints its rank correlation with scorecard skill is +0.41
(`gen_loss` +0.47): higher loss went with better rollouts. Use rollout skill instead:
- In training (2026-10-28), `--skill_every` (`SKILL_EVERY`, default `SNAPSHOT_EVERY` in
  `launch_ss75full.sh`):
  - Rolls out the last `SKILL_SHOTS` (32) validation shots with the scorecard's
    val-stage protocol, one shot per GPU.
  - Logs `val_skill`, `val_skill_mean` (expected frames) and `val_skill_shots` in
    `loss_history.jsonl`.
  - `BEST_METRIC=skill` (the launcher default when skill is on) selects
    `dynamics_best.pt` on it.
  - The same function, `eval_dynamics.profile_skill`, scores the scorecard's `skill`
    column.
  - Cost: about 33 min per shot at 48 layers. While a skill check runs, the NCCL
    timeout is 3 h, because ranks without a shot wait for the others.
- `val_task` (2026-11-04), from the same rollouts (`eval_dynamics.task_skill`):
  - RMSE skill against persistence (last seed frame held) of every recorded modality,
    over the live frames only (`tend_all.json`). A modality whose codes never change
    after the seed counts as not recorded and is skipped.
  - State scored per family (`task_state`): slow-TS in physical units, time-mean per
    channel, all channels; spectrograms as the time-mean frequency profile (F, C, freq);
    filterscopes and cameras as channel means.
  - Aggregate: median over shots per modality (at least 3 shots), then the mean over
    modalities. Logged as `val_task`, `val_task_permod`, `val_task_shots`.
  - `BEST_METRIC=task` selects on it. `SKILL_GUMBEL` (default 0) adds reveal noise to
    these rollouts; with it set, `val_skill` no longer equals the scorecard's `skill`.
  - Checked 2026-11-05: persistence scores exactly 0 on every modality, and a 1-GPU
    launcher smoke run (job 12505) logs and selects on it.
- `VAL_ROLLOUT_HORIZON` (default 8) logs the cheap `rollout_ce` at every validation.
  It is not yet known whether it tracks skill; compare it with `val_skill` before
  relying on it.
- Offline, the full scorecard (skill plus spectrogram hallucination and NBI/ECH
  response), which training does not compute:

- `scripts/slurm_stellarai/ckpt_scorecard.sh` with `RUN`, `CKPT_NAME` and
  `STAGE=val|resp|all` runs a held-out rollout, the hallucination metric, and NBI-off/ECH-off
  responses.
- It writes `runs/<run>/scorecard_<step>/scorecard.json`, scored by
  `analysis/checkpoint_scorecard.py`.
- `scorecard_watch.sh` (a login-node loop) scores new snapshots automatically. Its
  watched runs are set by `RUNS`.
  - Runs listed in `LONG_RUNS` (default `ss75g_l48`) get 12 h jobs instead of
    `gpu-short`, which caps jobs at 4 h. At 48 layers the val stage takes about
    2.5 h and the resp stage about 6 h.
  - A resp job that times out leaves no `resp.done`. Resubmitting `STAGE=resp`
    reruns only the shots that have no archive yet.
  - Stop it before editing the script: bash reads its own script while running.
  - Then restart it with
    `setsid nohup bash scripts/slurm_stellarai/scorecard_watch.sh >> logs/scorecard_watch.log 2>&1 < /dev/null &`.
- `analysis/scorecard_table.py` merges the results.
- Expected-frame scores:
  - The val stage also writes `hallucination_mean.json`.
  - `checkpoint_scorecard.py` adds a `<run>@<step>+mean` row for archives that contain
    expected frames.
  - Compare sampled and mean rows of the same checkpoint, not across checkpoints.
- A stage that dies early can leave partial outputs. A val dir with
  `hallucination.json` counts as done, and `resp.done` is touched even when shots are
  missing. Check the `.err` log before trusting a NaN.
- `sai-n01g4` has a broken GPU (from 2026-10-24) and is excluded in `ckpt_scorecard.sh`.
  Pass `--exclude=sai-n01g4` to multi-node training jobs too, until it is fixed.
- Never `pkill -f` a pattern that also appears in your own command line; it kills your own
  shell.

Spectrogram-weighted runs (from 2026-10-30):
- The loss weights the 15 modalities equally, so the 5 spectrogram modalities (960 of
  ~1017 tokens) get 33% of the gradient. `launch_ss75g_spec.sh` forks `ss75g_live_unroll`
  with them ×`SPEC_WEIGHT` (default 3, i.e. 60%):
  - `ss75g_spec3_h16` (`ROLLOUT_HORIZON=16`, forked at step ~21400, 17 s/step on 4 nodes)
  - `ss75g_spec3_h8` (forked at ~28600, 9.5 s/step)
  - Keep both chains running: 12 h `gpu-medium` legs, `-d afterany:<previous leg>`,
    `--export=ALL,ROLLOUT_HORIZON=16,STEPS=40000` (h16) or `--export=ALL,STEPS=50000` (h8).
- At matched step 22000 (2 seeds, 233 val shot×modality pairs, paired medians) h16
  beats `ss75g_live_unroll` on spectrograms (`claude_scratch/spec_score.py` skill vs
  persistence +0.006 → +0.084; mhr, co2, bes better, ece worse). Profile skill is equal.
- **The actuator response is the open problem.** 204011, ECH off at 3.5 s, core T_e change
  against the same seed under measured actuators (keV):

  | Checkpoint | dT_e |
  |---|---|
  | `ss75g_live_unroll@18000` | −0.53 (8/8 seeds) |
  | `ss75g_live_unroll@22000` | −0.16 |
  | 50/50 weight average of live_unroll and spec3_h16 at 22000 | −0.09 |
  | `ss75g_spec3_h16@22000`, `@24000` | +0.02, +0.01 |
  | `ss75g_spec3_h8@30000` | +0.06 |

  On 204011 the response fades with training and is gone in the spectrogram-weighted runs.
  Across the scorecard's shots it is not: `ss75g_spec3_h16` 22000–25000 gives ECH-off
  dT_e −0.44 to −0.32 keV (Te down on 68–86% of shots), the same range as
  `ss75g_live_unroll` 20000–30000. So the loss is specific to 204011, not general. Never
  promote a checkpoint on skill alone: check the scorecard's NBI/ECH response too.
- Rollout loss helps: `ss75g_live_unroll` 14k–30k scores skill 0.19–0.24 and
  hallucination 0.653–0.664, against `ss75g_live_aug` (no rollout loss) at 30k/40k:
  0.18 and 0.69. Step 18000 is its best (skill 0.244, ECH response on 91% of shots).
  The original demo figures use `ss75g_live_unroll@18000`.
- "One model for every job" (2026-11-03 presentation): `runs/soup_lu18_h16_30/
  dynamics_step30000.pt`, the 1:1 weight average of `ss75g_live_unroll@18000` and
  `ss75g_spec3_h16@30000` (`claude_scratch/avg_ckpt.py`). Gumbel 3, seeds 1–2:
  spectrogram fcorr 0.807 (h16 0.850, lu18k 0.793), ECH-off dT_e on 204011 −0.40 keV,
  201240 −0.87, torque-zero d|v_tor| −85 km/s. Only candidate good on all of them.
- Gumbel reveal noise (`IGNITE_MASKGIT_GUMBEL=3`) is the fix for flat mode lines; all
  current demo rollouts use it (archive tag `_g3`). CFG guidance needs `act_drop_p>0`,
  which no current run has, and doubles the cost.
- `val_loss` in `loss_history.jsonl` weights the 15 modalities equally, so the 33
  profile tokens (4–5 per profile modality) carry 8/15 of it. Its rise after ~4k steps is
  the profile tokens (TS T_e CE 2.5→5.3); token-weighted val CE falls 4.33→3.21 by ~14k
  and then stays flat (3.21–3.26). Plot: `claude_scratch/loss_curve_tw.py` →
  `demo_figures_live_unroll/loss/val_loss_per_token.png`. ~3.2 nats is far above 0
  because spectrogram codes are mostly turbulent texture (87–91% flip per frame).
- Inference: averaging the decoded outputs of N independent sampled rollouts (seeds) is
  the one free gain. Profile skill over a single rollout: +0.077 (N=2), +0.114 (4),
  +0.135 (8, better on 98% of shots). Expected frames (`mean__`) ruin spectrograms
  (motion ratio 6.6), and averaging checkpoint weights adds nothing.

Actuator counterfactuals must be physically possible (user requirement):
- Torque cannot change on its own. Change it through the beam mix:
  - Zero torque: `balance:off=0,1,5,7;counter=2,3;nm_per_mw=-0.979;kv=72@50`
    (30L and 330L stay on; 150L/R, 30R and 330R off; 210L/R counter-injecting).
  - 210 must inject counter-current. In 204989 it injects co-current, so 204989 cannot
    be balanced.
- ECH: 2024–25 shots use only gyrotron channels 5, 7, 8, 10, at ≤0.6 MW each, all near
  that limit. ECH can only go down.
- `linear:<frames>[/<amount>]:<mode>` (`eval_dynamics.apply_actuator_mode`) ramps every
  channel from its measured value into another mode's over `<frames>`. Beam power,
  voltage and torque move together, and later measured events still happen.
  - Example: `linear:20:balance:...@50` (1 s ramp to zero torque)
  - Example: `linear:20/0.5:...` (half way)
- Never hold actuators at their switch value (old `ramp:` mode), and never edit `tinj`
  alone.

Demo and presentation material:
- Figure sets in `/scratch/gpfs/EKOLEMEN/ps9551/ignite/demo_figures_live_unroll/`:
  `single_chord/` (validation from h16@30000 8 seeds, scenarios from lu@18000, data
  `ens8_g3/`) and `single_chord_soup/` (the soup, 4 seeds, data `ens4_soup/`). Rendered
  by `_medoid_all.sh` (env `RUN_NAME STEP TAG N_SEEDS DATA_DIR FIG_DIR [VAL_RUN VAL_STEP
  VAL_TAG]`), rollouts by `claude_scratch/chunk_submit.sh` + `demo_seed_rollouts.sh`.
  Plotting on a login node needs `PYTHONPATH=/scratch/gpfs/EKOLEMEN/ps9551/ignite/pyvendor`
  (seaborn).
- Spectrograms show one seed: `--spectro_member medoid` (closest to the seed mean) or
  `nearest:<modality>` (closest to the measurement on that modality; used for
  `204011_validation_half_mhrseed.png` in both sets — say so when presenting).
- Scenario figures mark the response time: `TIMESCALES` in `demo_controllability_fig.py`
  (τ_φ for torque scenarios, τ_E for ECH, both 100 ms).
- `balance:` torque removal also lowers P_inj (204011: ~11 → 8 MW), since the off beams
  go to 0 and the counter beams only cancel the remaining torque.
- `analysis/render_demo_figures.sh` re-renders everything from saved `*_data.npz` on CPU:
  - static figures: `demo_controllability_fig.py`
  - videos: `demo_rollout_video.py`
  - spectrogram channel choice: `demo_spectro_channels.py`

Open items (state at 2026-11-03 22:40):
- Paper `main.tex` (repo root, untracked; markup `\edit` blue, `\todoval` orange,
  `\todo` red). Done: use-case shots (no "test"/"validation" wording for 200729),
  initial state 1–2 s / prediction 2–6 s, "Evaluation shots" appendix, 1,209 tokens,
  about 1B parameters with both size tables, 48 blocks, transformer decoders, MaskGIT
  sampling with temperature and Gumbel reveal noise, scaling table removed, actuator
  section written. The user does not want TODOs about updating results. Still
  uncorrected: Introduction's "50,000 discharges / 100 hours", Results' "8,600", the
  2018–2026 date range (cache is shots 190000–204999). Backups in `claude_scratch/main_pre_*.tex`.
- Held duplicate demo jobs 10043, 10047 (name `rch`, archives already exist): ask before
  cancelling.
- Chains: `ss75g_spec3_h16` (leg 9552) and `ss75g_spec3_h8` (next leg 9905) keep running;
  `ss75g_l48_spec3_h16` needs its next leg chained.
- 9 stale `.1899xx.h5.async-descending-*.partial` files (~95 GB) in
  `/tigerdata/EKOLEMEN/d3d_fusion_data/`: ours, unneeded, delete only if the user agrees.
- Uncommitted: `analysis/demo_controllability_fig.py` (τ_E, `nearest:` seed choice),
  `scripts/data_fetching_fdp/async_pipeline.py` (archive redirect), CLAUDE.md. Commit
  only when the user asks.

## Conventions

- ruff, line length 88. Numpy-style docstrings. Module docstrings cite the design doc §.
- Comment density: follow the newer files (`maskgit.py`, `frame_layout.py`, `dynamics.py`),
  which use plain, moderate comments. Don't copy the older ignite files' all-caps emphasis
  or job-ID changelogs.
- Launcher scripts: every knob is `${VAR:-default}` with a comment saying what it does.
  Run names are `ss75g_<variant>`.
- Modality names come from `FROZEN_MODALITIES`: `ece`, `bes`, `mhr`, `co2`, `mirnov`,
  `tangtv_lower`, `tangtv_upper`, `ts_*`, `cer_ti`, `cer_rot`, `mse`, `filterscopes`.
- Plots, videos and spectrograms:
  - Colours: truth is **blue**, prediction is **orange**. A changed actuator and the
    prediction it drives share one third colour.
  - Use physical units and no titles, and never write "(codec)".
  - Label every trace with its channel name. CER chords are `T01`–`T48`; the other names
    come from `data/config/modalities/modalities.yaml` and `channels_to_use` in
    `data_loader.py`. The helper is `channel_names()` in `analysis/demo_controllability_fig.py`.
- Commits go on branch `dev-peter`; the remote is `PlasmaControl/FusionAIHub`. Write
  descriptive commit bodies.

## Frontier leftovers to watch for

Hardcoded `/lustre/orion/fus187/...` defaults remain in:
- `ignite/spike.py` (`DEFAULT_DATA_DIR`), `ignite/fastts_train.py` (`DEFAULT_STATS_PATH`)
- `ignite/train_codec.py` (liveness caches), `ignite/eval_dynamics.py` (`_DEFAULT_CACHE`)
- `train_dynamics.smoke()`
- most of `analysis/`
- the `#SBATCH`/default lines of `scripts/slurm_frontier/*.sh` (the StellarAI launchers
  override them via env)

Codec training and cache precompute therefore don't run here without passing paths
explicitly. ROCm-only branches (`torch.version.hip` in `dynamics.py`) and
`_frontier_common.sh` are inert on CUDA.
