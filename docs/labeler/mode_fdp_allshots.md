# Label every shot's MHD modes with omnimode (StellarAI)

Label the MHD modes (toroidal n, with m/n) of every DIII-D plasma shot from 151100 on with
omnimode's equilibrium-free **1.67M Causal RoPE-SwiGLU Ring Transformer surrogate** (default
`--mode surrogate`), then publish the 1 ms databases of `fdp_labels.md` to
`/projects/EKOLEMEN/tokamaksi/diiid/dev/`. Trigger: "label all the modes on StellarAI" or "run
the all-shot mode labels".

- **Labeller (default `--mode surrogate`)**: TokEye 1.0 track finder (`omnimode batch --variant ermap-magrot`,
  with zero EFIT/rotation inputs) followed immediately by the 5-fold × 3-seed Ring Transformer
  ensemble (`labeler.modes.surrogate`, `scripts/labeler/mode_fdp_surrogate.py`, `p_conf = 0.55`).
  The label store is `labels/B0.5-v6-a0.01-fzv6-surrogate-ring/` under
  `$LABELER_ROOT/mode_fdp_surrogate/`.
  *(Legacy physics mode `--mode redesign` runs `ermap-magrot` with EFIT02ER/EFIT02/EFITRT2 +
  ZIPFIT01/02 into `$LABELER_ROOT/mode_fdp/`.)*
- **Inputs (surrogate mode)**: **21 Mirnov probes** (all 16 $\phi = 322^\circ$ poloidal ring
  probes + 5 other midplane toroidal probes) and `Ip`. **Zero EFIT, zero CER/ZIPFIT rotation,
  zero ECE, zero CO2, zero Thomson, zero CAKE.**
- **Route**: FDP's per-shot views. The login node downloads each shot's Mirnov + Ip PTDATA files.
  A CPU job builds `<corpus>/<shot>_processed.h5` (`labeler.modes.fetch`). A GPU job makes the
  TokEye masks. A CPU array runs `omnimode batch` (TokEye track-finding) and scores every
  candidate `|n| = 1-3` track with the Ring Transformer ensemble (~0.2 s/shot on CPU).
- **Driver**: `scripts/labeler/mode_all_shots.py`. The jobs are `scripts/labeler/mode_fdp_*.sbatch`,
  and all of them source `mode_fdp_env.sh`.

## Rules

- **omnimode's seal does not apply here.** Its held-out and quarantined lists are for
  omnimode's own paper, not for these labels (owner, 2026-12-01). `omnimode_env()` and
  `mode_fdp_env.sh` set `OMNIMODE_SEAL_OFF=1`, a switch in omnimode's `protocol/seal.py` that
  empties `seal.held_out()` and `pools.quarantined()`. So `shots` keeps every candidate, and
  `omnimode batch` and `tokeye_masks.py` refuse nothing. This root therefore holds labels for
  omnimode's sealed shots, and omnimode's own evaluations must never read it.
  `mode_fdp_env.sh` still unsets `OMNIMODE_ACCESS`, `OMNIMODE_UNSEALED` and `OMNIMODE_PROTOCOL`.
- **Never push omnimode.** Its checkout is used as it is. The `OMNIMODE_SEAL_OFF` switch is
  omnimode commit b15af51 on `labeller-redesign`, local only (2026-12-01).
- **Never resubmit part of a labels array.** The slices change with the task count. Resubmit a
  whole list (`submit --list ... --start masks`); finished shots are cache hits.
- **Login node** only for `stage` (fdp downloads), `shots`, `pilot`, `status`, `clean`, `redo`,
  `submit`, `compare` (a light read) and the final copy. Everything else runs as a SLURM job.
- **FDP auth.** `stage` stops at the first refused token (exit 3). Run
  `pixi run --frozen -e fdp fdp login`, then rerun `stage`; it resumes.
- **GPU rule.** The masks job's log ends with `GPU utilisation: mean N %`. If the pilot shows
  less than 50 %, stop and report. Do not start the full run.

## 0. Setup (once)

```bash
cd /scratch/gpfs/EKOLEMEN/nc1514/FusionAIHub && git checkout nathan_dev && git pull
printenv LABELER_ROOT       # the jobs default to $REPO/.cache/labeler; use the same
export MODE_FDP_ROOT=$LABELER_ROOT/mode_fdp     # the run root (the default)
export OMNIMODE_REPO=/scratch/gpfs/EKOLEMEN/nc1514/integratedmode   # the default
```

The omnimode clone and its venv. If `uv` is missing, install it first with
`curl -LsSf https://astral.sh/uv/install.sh | sh`.

```bash
git clone git@github.com:PlasmaControl/integratedmode.git "$OMNIMODE_REPO"
cd "$OMNIMODE_REPO" && git checkout labeller-redesign && git log --oneline -1   # 7205c13 or later
uv sync --frozen
# warm the TokEye env: the GPU job runs it offline
uv run --no-project --python 3.13 --with tokeye==1.0.0 --with torch==2.9.1 --with-editable . \
    python -I -c "import tokeye, torch; print(torch.__version__)"
cd /scratch/gpfs/EKOLEMEN/nc1514/FusionAIHub
```

Copy the TokEye and Ring Transformer weights to scratch. Compute nodes do not mount `/projects`.
Both loaders verify `SHA256SUMS`.

```bash
export MODE_FDP_ROOT=$LABELER_ROOT/mode_fdp_surrogate   # default for --mode surrogate
mkdir -p "$MODE_FDP_ROOT/tokeye" "$MODE_FDP_ROOT/surrogate_ring"
rsync -a /projects/EKOLEMEN/tokamaksi/diiid/models/tokeye/ "$MODE_FDP_ROOT/tokeye/"
(cd "$MODE_FDP_ROOT/tokeye" && sha256sum -c SHA256SUMS)
rsync -a /projects/EKOLEMEN/tokamaksi/diiid/models/omnimode_surrogate_ring/ "$MODE_FDP_ROOT/surrogate_ring/"
(cd "$MODE_FDP_ROOT/surrogate_ring" && sha256sum -c SHA256SUMS)
```

## 1. The shot list

```bash
pixi run --frozen -e fdp python scripts/labeler/mode_all_shots.py shots
```

The source is the AE/ELM candidates (`$LABELER_ROOT/ae_fdp_1ms/candidates.csv`: every shot
with a pulse longer than 0.1 s and |Ip| above 100 kA) from 151100 on. Until 2026-12-01 it
also dropped omnimode's sealed lists. Until 2026-11-16 the list was 185000-204999, omnimode's `FRESH_RANGE` (where its sealed
lists can lie), which is not a data limit. A 2026-11-16 index check found all 14 probes, Ip and
at least EFITRT2 from about 151420 to 207000. Before about 151000 FDP holds 4 of the 6 toroidal
probes, and 151100-151350 have no Mirnov. Older shots are 200 kHz; from about 205000 they are
500 kHz over 10 s. The newest candidates (208000 on) have no data in FDP yet. The command prints the count and writes `$MODE_FDP_ROOT/shots.txt`.

## 2. Pilot

The pilot takes four listed shots that StellarAI's full corpus (`/scratch/gpfs/EKOLEMEN/D3D/signals`)
also holds, so the fetched Mirnov data can be compared with it.

```bash
pixi run --frozen -e fdp python scripts/labeler/mode_all_shots.py pilot --n 4
pixi run --frozen -e fdp fdp -D d3d run python scripts/labeler/mode_all_shots.py \
    stage --list "$MODE_FDP_ROOT/batches/pilot.txt" --batch 4 --submit
```

`stage` downloads the four shots and writes `batches/b0000.txt`. It then submits extract (CPU),
then masks (GPU), then labels (CPU array), each step `afterany` the one before. Logs are in
`$LABELER_ROOT/runs/slurm/mode-fdp-*`. When the jobs are done:

```bash
pixi run --frozen -e fdp python scripts/labeler/mode_all_shots.py status
pixi run --frozen -e fdp python scripts/labeler/mode_all_shots.py compare --list "$MODE_FDP_ROOT/batches/pilot.txt"
```

Check these before the full run. If any check fails, stop and report:

- **`status`, stage line.** Every shot is `staged`, and every tree (`efit02er`, `efit02`,
  `efitrt2`, `zipfit01`, `zipfit02`) shows up in most shots. A tree that is never staged means
  the views keep it somewhere `wanted()` does not look. Without the EFIT trees no mode gets an m.
- **`status`, extract line.** It reads `ok`, with equilibria read for most shots. FDP holds
  most shots' Mirnov at 200 kHz; extract upsamples it to 500 kHz by linear interpolation, as
  the D3D/signals corpus build did (owner, 2026-11-15), and logs the native rate as
  `mirnov_khz`. A `mirnov_rate` status means a rate other than 500 or 200 kHz. Report it.
- **`compare`.** The worst correlation is at least 0.999 and the offsets are `[0]`. This is the
  fetched Mirnov data against the corpus on the same shots. For 200 kHz shots this holds only
  when both 500 kHz grids start in phase. The corpus build started its grid at the group's
  earliest probe, ours at the reference probe's first sample, so most shots are a fraction of
  a 2 us step apart, and `compare` reads 0.97-0.998 on identical data. In the 2026-11-15 pilot
  the native 200 kHz samples, rebuilt from our file and interpolated at the corpus's times,
  matched it at 0.99993 or better on all 14 probes of all four shots. That is the check to
  repeat if `compare` fails on 200 kHz shots.
- **masks log.** `GPU utilisation: mean N %` is at least 50, and every task reports
  `0 errors`. Each mask process is CPU-bound (read, decimate, map onto frames) and uses the
  GPU about 1 s in 12, so the job runs 12 processes on the GPU (`PARTS`; 4 gave 25 %). Judge
  the number on a batch of at least about 60 shots; with fewer, the start-up dominates.
- **`status`, labels line.** Statuses are mostly `ok`. `no TokEye mask` or `read error` can be
  retried with `redo`. If most shots read `no window: ...`, the Ip did not give a window.

Also note the minutes per shot: staging is in the `stage` progress lines, extract in its log, and
the labels in each array task's log (about 25 s a shot on Stellar).

## 3. The full run

```bash
pixi run --frozen -e fdp fdp -D d3d run python scripts/labeler/mode_all_shots.py \
    stage --submit --batch 200 --parallel 6 --budget-gb 4000
```

`stage` works through the list in order. Every 200 staged shots it writes the next
`batches/bNNNN.txt` and submits that batch's three jobs. At each batch it also runs `clean`,
which frees the Mirnov copy (about 0.5 GB a shot) of every shot whose label is final. It pauses
while `stage/` and `corpus/` hold more than `--budget-gb`.

It can be stopped and rerun at any time. It skips a shot that is extracted or labelled, a shot
with no view, no Mirnov or no Ip, and a shot already in a batch whose jobs have not yet
extracted it. A batch whose jobs were lost (cancelled, or failed to submit) is resubmitted whole:

```bash
pixi run --frozen -e fdp python scripts/labeler/mode_all_shots.py submit --list "$MODE_FDP_ROOT/batches/b0007.txt"
```

Run it inside `tmux` or `screen`: it is a long login-node loop of downloads, with no compute.

## 4. Retries and status

```bash
pixi run --frozen -e fdp python scripts/labeler/mode_all_shots.py status
pixi run --frozen -e fdp python scripts/labeler/mode_all_shots.py redo --submit   # no TokEye mask, read errors, model errors
pixi run --frozen -e fdp python scripts/labeler/mode_all_shots.py clean           # after the last labels job
```

`redo` writes `batches/redo_<time>.txt` and submits masks, then labels with `--force`. A shot
with a transient extract error is staged again by the next `stage` run.

## 5. Publish to dev

```bash
pixi run --frozen -e fdp python scripts/labeler/mode_all_shots.py publish
# when the job is done (log: mode-fdp-publish_<job>.out):
rsync -a "$MODE_FDP_ROOT/publish/" /projects/EKOLEMEN/tokamaksi/diiid/dev/
```

The publish job writes `mhd_n1`, `mhd_n2` and `mhd_n3` under
`publish/<event>/omnimode_surrogate_ring_fdp_1ms/`, with `spans` (including `source = 'surrogate_ring'`),
`shots`, `valid`, `grid_1ms` and `meta.json` (`mode_fdp_label.py publish --labeller surrogate-ring`).
Its log prints each event's labelled-shot and span counts.

Report to the owner:

- those counts;
- the status counts;
- the pilot's `compare` and GPU lines;
- how many shots had no view, no Mirnov or no Ip.

It goes to `dev/`, never `release/`. Promotion is the owner's call.

## Caveats to pass on

- **Unchecked.** The labels are proposed, not checked. No expert reference set scores this run.
  The `meta.json` source says so.
- **200 kHz Mirnov.** FDP holds about 23 of 24 shots' Mirnov at 200 kHz (2026-11-15 survey).
  They are linearly upsampled to 500 kHz, as omnimode's own corpus (D3D/signals) was, so they
  carry nothing above 100 kHz. Each shot's native rate is in the extract log (`mirnov_khz`).
- **No CAKE.** The er ladder's CAKE rungs are absent. Each track reads EFIT02ER, then EFIT02,
  then EFITRT2. The last two count at half p.
- **No equilibrium.** A mode track with no EFIT02ER, EFIT02 or EFITRT2 slice within 30 ms gets
  no m/n. Its time is not observable (bit 7, `not_observable_ms`), not absent. FDP has none of
  the three trees for about half of the 185000-204999 shots (11 of 24 surveyed on 2026-11-15).
- **Ip windows.** Windows come from the fetched Ip (`omnimode.modes.window`'s corpus fallback),
  not omnimode's catalog, so they can differ from omnimode's own runs on the same shots.
