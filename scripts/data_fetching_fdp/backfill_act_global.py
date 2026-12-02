#!/usr/bin/env python3
"""Backfill token caches whose processed H5s are gone, from the archived raw H5.

Default mode: build ``act_global`` entries. Re-preprocesses only the actuator
groups and writes ``<models_dir>/act_global/<shot>.pt`` with
``async_pipeline.publish_act_global``, which checks the result against the shot's
token entry. Shots that already have an entry are skipped. Run on a compute node::

    srun --account=kolemen --partition=cpu --mem=96G --cpus-per-task=16 \\
        pixi run --frozen -e stellarai python \\
        scripts/data_fetching_fdp/backfill_act_global.py \\
        /scratch/gpfs/EKOLEMEN/ps9551/ignite/models/ignite_fdp_205000_v4

``--co2-tend`` mode: plasma end times, and CO2 codes for shots whose CO2 is flat.
Until 2026-11-08 the fetch replaced the fast CO2 PTDATA channels (``DEN*UF``) with
an all-zero TDI read, so every shot without the MDSplus BCI path has flat CO2
codes. Per shot without ``<models_dir>/plasma_end/<shot>.json``:

1. Login node (FDP token, /tigerdata): the plasma end from the plasma current
   (:func:`ip_end`). If CO2 is flat, re-fetch the four ``DEN*UF`` pointnames and
   copy the raw CO2 signals into a small file.
2. CPU node (``srun``; compute nodes cannot see /tigerdata): preprocess CO2 and
   re-encode it into the token entry.

Run it on a login node; ``--merge`` then writes ``<models_dir>/tend_ip.json``::

    setsid nohup pixi run --frozen -e stellarai python \\
        scripts/data_fetching_fdp/backfill_act_global.py --co2-tend --workers 12 \\
        <models_dir> [<models_dir> ...] > backfill_co2_tend.log 2>&1 < /dev/null &
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import async_pipeline  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts/data_preparation'))
sys.path.insert(0, str(REPO / 'src'))
ARCHIVE = Path('/tigerdata/EKOLEMEN/d3d_fusion_data')
ACT_GROUPS = ('ech_power', 'pinj', 'beam_voltage', 'tinj', 'gas_flow', 'gas_raw',
              'rmp', 'i_coil')
IP_POINTNAMES = (('IP', 1.0), ('IPTIPP', 1.0), ('IPSIP', 1e6))  # name, to amperes
CO2_PTDATA = ('DENR0UF', 'DENV1UF', 'DENV2UF', 'DENV3UF')
FDP_ENV = Path('/scratch/gpfs/EKOLEMEN/ps9551/fdp-demo/.pixi/envs/default')
CODEC_TMPL = ('/scratch/gpfs/EKOLEMEN/ps9551/ignite/models/ignite_codecs_v4/{m}/'
              'codec_best.pt')
# Window shape of a modality's codec input, for the not-recorded code (reencode_groups).
ZERO_WINDOW = {'mse': (72, 5), 'filterscopes': (8, 5)}
# How far (s) a group's last window may reach past its last sample and still count as
# a missing tail (reencode_groups); 0.1 s covers a window's length past its start
# (fast-TS reserves its shift span too). CO2's frame count follows CO2 alone.
TAIL_MARGIN_S = {'co2': 0.0}


def find_raw(shot, raw_dirs=()):
    """The raw H5 of a shot in FDP layout (``/<shot>/<tree>/...``) this user can read.

    A shot still waiting in the archive queue has its raw only in the campaign's
    work dir, and the archive may then still hold an older file in another layout.
    """
    import h5py

    # Archives owned by another user are unreadable; the campaign rewrites those
    # shots to fdp_refetch/ (async_pipeline.archive_job).
    candidates = [Path(d) / f'{shot}.h5' for d in raw_dirs]
    candidates += sorted(REPO.glob(f'scratch/fdp_bulk_*/work/{shot}/raw/{shot}.h5'))
    candidates += [ARCHIVE / 'fdp_refetch' / f'{shot}.h5', ARCHIVE / f'{shot}.h5']
    for path in candidates:
        if not os.access(path, os.R_OK):
            continue
        try:
            with h5py.File(path, 'r') as f:
                if shot in f:
                    return path
        except OSError:
            continue
    raise FileNotFoundError(f'no readable FDP-layout raw H5 for {shot}')


def preprocess(shot, work, groups):
    """Run ``prepare_data`` on ``work/raw/<shot>.h5`` for ``groups`` only."""
    from omegaconf import OmegaConf
    from prepare_data import process_and_write_shot

    cfg = OmegaConf.to_container(OmegaConf.load(
        REPO / 'src/tokamak_foundation_model/data/config/modalities/modalities.yaml'
    ), resolve=True)
    cfg['signals'] = {k: v for k, v in cfg['signals'].items() if k in groups}
    cfg.update(input_data_path=str(work / 'raw'),
               output_data_path=str(work / 'processed'), num_workers=1)
    error = process_and_write_shot(int(shot), cfg)
    if error:
        raise RuntimeError(error)


def build(shot, models_dir, scratch, raw_dirs=(), unchecked=()):
    """Preprocess one shot's actuators into ``scratch`` and publish its entry."""
    work = scratch / shot
    shutil.rmtree(work, ignore_errors=True)
    (work / 'raw').mkdir(parents=True)
    (work / 'processed').mkdir()
    (work / 'frame_codes').mkdir()
    raw = find_raw(shot, raw_dirs)
    # Absolute, since a relative target would resolve against the link's own dir.
    (work / 'raw' / f'{shot}.h5').symlink_to(raw.resolve())
    tokens = models_dir / 'frame_codes'
    shutil.copyfile(tokens / f'{shot}.pt', work / 'frame_codes' / f'{shot}.pt')
    shutil.copyfile(tokens / '_codec_manifest.json',
                    work / 'frame_codes/_codec_manifest.json')
    preprocess(shot, work, ACT_GROUPS)
    target = async_pipeline.publish_act_global(work, shot, models_dir, unchecked)
    shutil.rmtree(work)
    return target


def co2_flat(token_path):
    """True if a token entry's CO2 codes never change, i.e. CO2 was not recorded."""
    import torch

    entry = torch.load(token_path, map_location='cpu', weights_only=False)
    codes = entry['codes']['co2'][:int(entry['n_frames'])]
    return not bool((codes != codes[:1]).any())


def refetch_co2(shot, dest):
    """Fetch the four fast CO2 PTDATA channels into ``dest/<shot>.h5`` (login node).

    Returns the file, or None when no channel is archived or every one is all zero
    (no CO2 that shot).
    """
    import h5py
    import numpy as np

    dest.mkdir(parents=True, exist_ok=True)
    config = dest / 'co2_ptdata.yaml'
    if not config.exists():
        config.write_text('trees:\n  ptdata:\n'
                          + ''.join(f'    - {p}\n' for p in CO2_PTDATA)
                          + 'prefetch_trees: []\n')
    # One output dir per shot: parallel fetches into a shared dir lose each
    # other's shard files.
    stage, outdir = dest / f'stage_{shot}', dest / shot
    outdir.mkdir(exist_ok=True)
    cmd = [str(FDP_ENV / 'bin/fdp'), 'run', str(FDP_ENV / 'bin/python'), '-u',
           str(Path(__file__).resolve().parent / 'fetch_shot.py'), '--shot', shot,
           '--config', str(config), '--output-dir', str(outdir), '--stage-dir', str(stage),
           '--no-retry', '--overwrite']
    env = dict(os.environ, BEARER_TOKEN_FILE=str(Path.home() / '.fdp/token'))
    # The FDP client crashes intermittently (as in a quarter of campaign fetches).
    for attempt in range(3):
        try:
            subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           check=True, timeout=1800, env=env, text=True)
            break
        except subprocess.CalledProcessError as exc:
            # No CO2 archived for this shot: the fetch exits 1 with every channel
            # missing from FDP's PTDATA index.
            if 'NotInIndexx4' in exc.stdout and 'read: 0 written' in exc.stdout:
                shutil.rmtree(outdir, ignore_errors=True)
                return None
            if attempt == 2:
                raise
        finally:
            shutil.rmtree(stage, ignore_errors=True)
    out = outdir / f'{shot}.h5'
    with h5py.File(out, 'r') as f:
        group = f[shot].get('PTDATA', {})
        live = [p for p in CO2_PTDATA
                if p in group and np.any(group[p]['data'][::97])]
    if not live:
        shutil.rmtree(outdir)
        return None
    return out


def extract_raw(shot, raw, fetched, target, groups=('co2',)):
    """Copy the raw signals ``groups`` read into ``target`` (login node).

    Compute nodes cannot see /tigerdata, so they get this small file instead of the
    archive. The CO2 PTDATA channels come from ``fetched`` when it is given;
    ``raw`` may be None (no readable archive), leaving ``fetched`` the only source.
    """
    import h5py
    from omegaconf import OmegaConf

    cfg = OmegaConf.to_container(OmegaConf.load(
        REPO / 'src/tokamak_foundation_model/data/config/modalities/modalities.yaml'
    ), resolve=True)['signals']
    wanted = []
    for name in groups:
        group = cfg[name]
        wanted += [(group['tree'], key) for key in group['input_key']]
        if group.get('fallback'):
            wanted += [(group['fallback']['tree'], key)
                       for key in group['fallback']['input_key']]
    sources = [h5py.File(raw, 'r')] if raw is not None else []
    if fetched is not None:
        sources.insert(0, h5py.File(fetched, 'r'))
    try:
        with h5py.File(target, 'w') as out:
            dest = out.create_group(shot)
            for tree, key in wanted:
                for src in sources:
                    trees = src[shot]
                    name = tree if tree in trees else tree.lower()
                    if name in trees and key in trees[name]:
                        if key not in dest.require_group(name):
                            src.copy(trees[name][key], dest[name], name=key)
                        break
    finally:
        for src in sources:
            src.close()


def ip_end(raw, shot):
    """Plasma end [s] from the plasma current in the raw H5, with its peak [A].

    The end is the first time after the current peak at which |Ip| (pre-shot
    baseline removed) falls below 10% of that peak. Unlike the multi-signal
    noise-floor estimator of ``analysis/shot_duration.py`` (``tend_all.json``),
    which is off by more than 1 s on about a fifth of shots, this follows
    disruptions and long flat-tops alike. ``(None, peak)`` when the peak is below
    100 kA (no plasma) and ``(None, None)`` without a current signal.
    """
    import h5py
    import numpy as np

    with h5py.File(raw, 'r') as f:
        group = f[shot].get('PTDATA', {})
        name, scale = next(((n, k) for n, k in IP_POINTNAMES if n in group),
                           (None, None))
        if name is None:
            return None, None
        t = group[name]['dim0'][:].astype('f8') / 1000.0
        y = group[name]['data'][:].astype('f8') * scale
    pre = (t > -4.0) & (t < -0.5)
    if pre.sum() >= 20:
        y = y - np.median(y[pre])
    y = np.abs(y)
    window = np.flatnonzero((t > 0.0) & (t < 12.0))
    if not window.size:
        return None, None
    i_peak = window[np.nanargmax(y[window])]
    peak = float(y[i_peak])
    if peak < 1e5:
        return None, peak
    below = np.flatnonzero(y[i_peak:] < 0.1 * peak)
    end = t[i_peak + below[0]] if below.size else t[window[-1]]
    return float(end), peak


def run_on_cpu_node(argv, job_name, cpus, mem, time_limit, timeout=None, retries=60):
    """Run this script with ``argv`` on a CPU node (``srun``) and return the result.

    Waits out the per-user QOS submit limit, which the FDP campaign's own CPU jobs
    share, for up to ``retries`` minutes.
    """
    cmd = ['srun', '--account=kolemen', '--partition=cpu', '--nodes=1', '--ntasks=1',
           f'--cpus-per-task={cpus}', f'--mem={mem}', f'--time={time_limit}',
           f'--job-name={job_name}', sys.executable, __file__, *argv]
    for _ in range(retries):
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if 'QOSMaxSubmitJobPerUserLimit' not in result.stderr:
            break
        time.sleep(60)
    return result


def save_entry(token, entry):
    """Replace a token entry atomically."""
    import torch

    tmp = token.with_suffix(f'.pt.tmp.{os.getpid()}')
    torch.save(entry, tmp)
    tmp.replace(token)


def reencode_groups(shot, models_dir, work, groups, tmpl=CODEC_TMPL, extra=(),
                    dry_run=False, backup=True):
    """Preprocess ``groups`` from ``work/raw`` and re-encode them (CPU node).

    The dataset's frame count follows the latest-ending group in the processed file
    (``data_loader._compute_duration``), so a group may stop before the entry's last
    frame. Windows that run past its last sample hold no full window in either
    encoding (the loader re-draws them from a nearby valid chunk), so such a missing
    tail repeats the last frame; any other length mismatch fails rather than
    truncating every modality (which would also break act_global).

    Parameters
    ----------
    shot : str
        Shot number.
    models_dir : Path
        Token cache root (``frame_codes/<shot>.pt``).
    work : Path
        Shot work dir holding ``raw/<shot>.h5``.
    groups : list of str
        Modalities to re-encode.
    tmpl : str, default=CODEC_TMPL
        Codec checkpoint path, ``{m}`` = modality.
    extra : sequence of str, default=()
        Groups preprocessed with ``groups`` but not encoded. The processed time base
        depends on the set of signals: MSE matches the cache only when preprocessed
        with all seven slow-TS groups.
    dry_run : bool, default=False
        Report changes, write nothing.
    backup : bool, default=True
        Keep the previous codes once in ``<models_dir>/reencode_backup/<m>/<shot>.pt``.

    Returns
    -------
    changed : dict of str to float
        Fraction of tokens that changed, per group.
    """
    import h5py
    import torch

    import extend_frame_cache
    from tokamak_foundation_model.ignite import train_dynamics as td

    shutil.rmtree(work / 'processed', ignore_errors=True)
    (work / 'processed').mkdir(parents=True)
    preprocess(shot, work, [*groups, *extra])
    processed = work / 'processed' / f'{shot}_processed.h5'
    tokens = models_dir / 'frame_codes'
    token = tokens / f'{shot}.pt'
    entry = torch.load(token, map_location='cpu', weights_only=False)
    t0 = float(json.loads((tokens / '_codec_manifest.json').read_text())['t0_start'])
    n = int(entry['n_frames'])
    changed = {}
    for m in groups:
        codec, cfg, family = td.load_frozen_codecs([m], tmpl=tmpl)[m]
        codes = extend_frame_cache.encode_shot(codec, cfg, m, family, shot,
                                               str(work / 'processed'), t0, n)
        if codes is not None and codes.shape[0] < n:
            with h5py.File(processed, 'r') as f:
                end = float(f[f'{m}/xdata'][-1])
            margin = TAIL_MARGIN_S.get(m, 0.1)
            if t0 + (codes.shape[0] + 1) * 0.05 + margin > end:
                codes = torch.cat([codes, codes[-1:].expand(n - codes.shape[0], -1)])
        old = entry['codes'][m]
        if codes is None and bool((old == old[:1]).all()) and m in ZERO_WINDOW:
            # Not recorded in this shot: the cache holds the codec's code of an
            # all-zero window (checked for mse and filterscopes with the v4 codecs),
            # so take this codec's code of the same window.
            zero = torch.zeros(1, *ZERO_WINDOW[m])
            codes = td.encode_flat(codec, zero).to(torch.int32).expand(n, -1).clone()
        if codes is None or codes.shape != old.shape:
            shape = None if codes is None else tuple(codes.shape)
            raise RuntimeError(f'{m} gives {shape}, the entry has {tuple(old.shape)}')
        changed[m] = round(float((codes != old).float().mean()), 4)
        if backup and not dry_run:
            path = models_dir / 'reencode_backup' / m / f'{shot}.pt'
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(old.clone(), path)
        entry['codes'][m] = codes.to(old.dtype)
    if not dry_run:
        save_entry(token, entry)
    shutil.rmtree(work / 'processed')
    return changed


def reencode_co2(shot, models_dir, scratch):
    """Re-encode CO2 from ``scratch/<shot>/raw`` (CPU node); True if it is live."""
    import torch

    reencode_groups(shot, models_dir, scratch / shot, ['co2'], backup=False)
    codes = torch.load(models_dir / 'frame_codes' / f'{shot}.pt', map_location='cpu',
                       weights_only=False)['codes']['co2']
    return bool((codes != codes[:1]).any())


def source_rate(raw, shot, group):
    """Highest sampling rate (Hz) among a group's channels in the raw file."""
    import h5py
    import numpy as np
    from omegaconf import OmegaConf

    g = OmegaConf.to_container(OmegaConf.load(
        REPO / 'src/tokamak_foundation_model/data/config/modalities/modalities.yaml'
    ), resolve=True)['signals'][group]
    best = 0.0
    with h5py.File(raw, 'r') as f:
        trees = f[shot]
        tree = g['tree'] if g['tree'] in trees else g['tree'].lower()
        for key in g['input_key']:
            if tree in trees and key in trees[tree] and 'dim0' in trees[tree][key]:
                t = np.asarray(trees[tree][key]['dim0'][:2001], dtype=np.float64)
                if len(t) > 2:
                    best = max(best, 1e3 / float(np.median(np.diff(t))))  # ms
    return best


def _reencode_one(job):
    import torch

    torch.set_num_threads(2)  # one process per shot shares the node
    shot, models_dir, work, groups, tmpl, extra, dry_run = job
    return reencode_groups(shot, Path(models_dir), Path(work), groups, tmpl, extra,
                           dry_run)


def _error(exc):
    return f'{type(exc).__name__}: {exc}'


def reencode_batch(args):
    """CPU node: re-encode every shot of ``--shots`` found under ``--scratch``.

    Prints one ``RESULT {json}`` line per shot for the driver.
    """
    jobs = [(s, str(args.models_dirs[0]), str(args.scratch / s), args.reencode,
             args.codec_tmpl, args.preprocess_with, args.dry_run)
            for s in args.shots if (args.scratch / s / 'raw' / f'{s}.h5').exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(_reencode_one, job): job[0] for job in jobs}
        for future in as_completed(futures):
            record = {'shot': futures[future]}
            try:
                record['changed'] = future.result()
            except Exception as exc:  # keep going; the driver logs each failure
                record['error'] = _error(exc)
            print('RESULT ' + json.dumps(record), flush=True)


def finished_shots(log_path):
    """Shots whose last record in a ``reencode_*.jsonl`` log is not an error."""
    last = {}
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            record = json.loads(line)
            last[record['shot']] = record
    return {shot for shot, record in last.items() if 'error' not in record}


def drive_reencode(args):
    """Login-node driver for ``--reencode``: extract raw signals, encode on CPU nodes.

    Shots go in batches of ``--batch``; the next batch is extracted while the current
    one is encoded. With ``--faster-than``, a shot is re-encoded only if one of the
    groups' channels is sampled faster than that (Hz). Every outcome is appended to
    ``<models_dir>/reencode_<groups>.jsonl``; a rerun skips the shots whose last
    record there is not an error, so it retries the failures.
    """
    from concurrent.futures import ThreadPoolExecutor

    groups, extra = args.reencode, args.preprocess_with
    tag = '_'.join(groups) + ('_dryrun' if args.dry_run else '')
    failed = 0
    for models_dir in args.models_dirs:
        log_path = models_dir / f'reencode_{tag}.jsonl'
        done = finished_shots(log_path)
        stems = [pt.stem for pt in sorted(models_dir.glob('frame_codes/[0-9]*.pt'))]
        shots = [s for s in stems
                 if (args.shots is None or s in args.shots) and s not in done]
        print(f'{models_dir.name}: {len(shots)} shots to check', flush=True)
        scratch = args.scratch / models_dir.name

        def extract(shot):
            """Extract a shot's raw signals; a record if it is skipped or fails."""
            try:
                raw = find_raw(shot, args.raw_dir)
                if args.faster_than:
                    rate = max(source_rate(raw, shot, g) for g in groups)
                    if rate <= args.faster_than * 1.05:
                        return {'shot': shot, 'skipped': f'{rate / 1e3:.0f} kHz'}
                work = scratch / shot
                shutil.rmtree(work, ignore_errors=True)
                (work / 'raw').mkdir(parents=True)
                extract_raw(shot, raw, None, work / 'raw' / f'{shot}.h5',
                            [*groups, *extra])
                return None
            except Exception as exc:
                return {'shot': shot, 'error': _error(exc)}

        def extract_batch(batch):
            with ThreadPoolExecutor(args.workers) as pool:
                return [r for r in pool.map(extract, batch) if r is not None]

        batches = [shots[i:i + args.batch] for i in range(0, len(shots), args.batch)]
        with ThreadPoolExecutor(1) as ahead, log_path.open('a') as log:
            pending = ahead.submit(extract_batch, batches[0]) if batches else None
            for k, batch in enumerate(batches):
                early = pending.result()
                if k + 1 < len(batches):
                    pending = ahead.submit(extract_batch, batches[k + 1])
                for record in early:
                    log.write(json.dumps(record) + '\n')
                todo = [s for s in batch if s not in {r['shot'] for r in early}]
                results = {}
                if todo:
                    argv = [str(models_dir), '--reencode', ','.join(groups),
                            '--reencode-batch', '--workers', str(args.cpus // 2),
                            '--scratch', str(scratch), '--codec-tmpl', args.codec_tmpl,
                            *(['--dry-run'] if args.dry_run else []),
                            *(['--preprocess-with', ','.join(extra)] if extra else []),
                            '--shots', *todo]
                    out = run_on_cpu_node(argv, f'reenc-{groups[0]}', args.cpus, '300G',
                                          '4:00:00', retries=120)
                    for line in out.stdout.splitlines():
                        if line.startswith('RESULT '):
                            record = json.loads(line[len('RESULT '):])
                            results[record['shot']] = record
                n_failed = 0
                for s in todo:
                    record = results.get(
                        s, {'shot': s, 'error': 'no result (batch job failed)'})
                    n_failed += 'error' in record
                    log.write(json.dumps(record) + '\n')
                    shutil.rmtree(scratch / s, ignore_errors=True)
                log.flush()
                failed += n_failed + sum('error' in r for r in early)
                n_skip = sum('skipped' in r for r in early)
                print(f'{time.strftime("%T")} batch {k + 1}/{len(batches)}: '
                      f'{len(todo)} encoded, {n_skip} skipped, {n_failed} failed',
                      flush=True)
    print(f'done, {failed} failed', flush=True)
    return failed


def drive_co2_tend(args):
    """Login-node driver: re-fetch CO2 here, preprocess and encode on CPU nodes."""
    from concurrent.futures import ThreadPoolExecutor

    jobs = []
    for models_dir in args.models_dirs:
        for pt in sorted((models_dir / 'frame_codes').glob('[0-9]*.pt')):
            if args.shots is not None and pt.stem not in args.shots:
                continue
            record = models_dir / 'plasma_end' / f'{pt.stem}.json'
            # A --tend-only record leaves the CO2 check to a later full pass.
            if not record.exists() or not (
                    args.tend_only or json.loads(record.read_text()).get('co2_checked')):
                jobs.append((pt.stem, models_dir))
    print(f'{len(jobs)} shots to do', flush=True)
    fetch_dir = args.scratch / 'co2_fetch'

    def one(job):
        shot, models_dir = job
        # Without a readable archive (missing or truncated) there is no plasma
        # current, so the end time falls back to tend_all.json, but CO2 can still
        # be re-encoded from the fresh PTDATA fetch alone.
        try:
            raw = find_raw(shot, args.raw_dir)
        except FileNotFoundError:
            if args.tend_only:
                raise
            raw = None
        t_end, peak = ip_end(raw, shot) if raw is not None else (None, None)
        record = dict(shot=shot, t_end=t_end, ip_peak_a=peak, co2_reencoded=False,
                      co2_checked=not args.tend_only)
        fetched = None
        if not args.tend_only and co2_flat(models_dir / 'frame_codes' / f'{shot}.pt'):
            fetched = refetch_co2(shot, fetch_dir)
        if fetched is not None:
            work = args.scratch / shot
            shutil.rmtree(work, ignore_errors=True)
            (work / 'raw').mkdir(parents=True)
            try:
                extract_raw(shot, raw, fetched, work / 'raw' / f'{shot}.h5')
                shutil.rmtree(fetched.parent)
                run_on_cpu_node(['--co2-tend-one', shot, '--scratch', str(args.scratch),
                                 str(models_dir)], f'co2-{shot}', 8, '64G', '1:00:00',
                                timeout=7200).check_returncode()
            finally:
                shutil.rmtree(fetched.parent, ignore_errors=True)
                shutil.rmtree(work, ignore_errors=True)
            record.update(co2_reencoded=True, co2_live=not co2_flat(
                models_dir / 'frame_codes' / f'{shot}.pt'))
        out = models_dir / 'plasma_end' / f'{shot}.json'
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(record))
        return record

    failed = {}
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(one, j): j[0] for j in jobs}
        for k, future in enumerate(as_completed(futures), 1):
            shot = futures[future]
            try:
                r = future.result()
                print(f'{shot} t_end={r["t_end"]} co2_reencoded={r["co2_reencoded"]}'
                      f' co2_live={r.get("co2_live")} ({k}/{len(jobs)})', flush=True)
            except Exception as exc:  # keep going; report every failure at the end
                detail = getattr(exc, 'stderr', '') or ''
                failed[shot] = f'{type(exc).__name__}: {exc} {detail[-300:]}'
                print(f'{shot} FAILED {failed[shot]}', flush=True)
    print(f'done: {len(jobs) - len(failed)} ok, {len(failed)} failed', flush=True)
    merge_tend(args.models_dirs)
    return failed


def merge_tend(models_dirs, fallback=None):
    """Write ``<models_dir>/tend_ip.json`` ({shot: t_end}) from the per-shot records.

    With ``fallback`` (an older {shot: t_end} table such as ``tend_all.json``), also
    write ``tend_ip_fallback.json``: the plasma-current end where there is one, the
    fallback's value for every other shot (no plasma, or no raw file).
    """
    old = {str(k): v for k, v in json.loads(fallback.read_text()).items()} if fallback else {}
    for models_dir in models_dirs:
        table = {}
        for path in sorted((models_dir / 'plasma_end').glob('*.json')):
            record = json.loads(path.read_text())
            if record['t_end'] is not None:
                table[str(record['shot'])] = record['t_end']
        (models_dir / 'tend_ip.json').write_text(json.dumps(table, indent=1))
        print(f'{models_dir}/tend_ip.json: {len(table)} shots', flush=True)
        if fallback:
            merged = {**old, **table}
            (models_dir / 'tend_ip_fallback.json').write_text(json.dumps(merged, indent=1))
            print(f'{models_dir}/tend_ip_fallback.json: {len(merged)} shots '
                  f'({len(set(old) - set(table))} from {fallback.name})', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('models_dirs', nargs='+', type=Path,
                   help='Dirs holding frame_codes/; entries go to <dir>/act_global.')
    p.add_argument('--scratch', type=Path, default=REPO / 'scratch/act_global_backfill')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--raw-dir', type=Path, action='append', default=[],
                   help='Extra dirs searched for <shot>.h5 before the archive.')
    p.add_argument('--unchecked', action='append', default=[],
                   help='Actuator group left out of the token-entry check.')
    p.add_argument('--shots', nargs='+', default=None,
                   help='Only these shots (default: every shot without an entry).')
    p.add_argument('--co2-tend', action='store_true',
                   help='Plasma end times and CO2 re-encoding instead of act_global.')
    p.add_argument('--co2-tend-one', default=None, metavar='SHOT',
                   help='Internal: the CPU-node CO2 re-encode of --co2-tend for one shot.')
    p.add_argument('--tend-only', action='store_true',
                   help='--co2-tend without touching any token entry (end times only).')
    p.add_argument('--merge', action='store_true',
                   help='Only rewrite tend_ip.json from plasma_end/.')
    p.add_argument('--fallback', type=Path, default=None,
                   help='With --merge: also write tend_ip_fallback.json, taking this '
                        "table's end time for shots without a plasma-current end.")
    p.add_argument('--reencode', default=None, metavar='GROUP[,GROUP]',
                   help='Re-encode these modalities from the archived raw H5 (login '
                        'node driver; see drive_reencode).')
    p.add_argument('--faster-than', type=float, default=None, metavar='HZ',
                   help='With --reencode: only shots with a channel sampled faster.')
    p.add_argument('--batch', type=int, default=64,
                   help='With --reencode: shots per CPU-node job.')
    p.add_argument('--cpus', type=int, default=32,
                   help='With --reencode: CPUs per CPU-node job.')
    p.add_argument('--dry-run', action='store_true',
                   help='With --reencode: report changed tokens, write nothing.')
    p.add_argument('--codec-tmpl', default=CODEC_TMPL,
                   help='With --reencode: codec checkpoint path, {m} = modality.')
    p.add_argument('--preprocess-with', default=None, metavar='GROUP[,GROUP]',
                   help='With --reencode: also extract and preprocess these groups '
                        '(not encoded), e.g. all slow-TS groups for mse.')
    p.add_argument('--reencode-batch', action='store_true',
                   help='Internal: the CPU-node part of --reencode.')
    args = p.parse_args()
    args.reencode = args.reencode.split(',') if args.reencode else None
    args.preprocess_with = (args.preprocess_with.split(',') if args.preprocess_with
                            else [])
    if args.reencode and args.reencode_batch:
        reencode_batch(args)
        return
    if args.reencode:
        if drive_reencode(args):
            sys.exit(1)
        return
    if args.merge:
        merge_tend(args.models_dirs, args.fallback)
        return
    if args.co2_tend_one:
        print(reencode_co2(args.co2_tend_one, args.models_dirs[0], args.scratch))
        return
    if args.co2_tend:
        if drive_co2_tend(args):
            sys.exit(1)
        return
    jobs = []
    for models_dir in args.models_dirs:
        for pt in sorted((models_dir / 'frame_codes').glob('[0-9]*.pt')):
            if args.shots is not None and pt.stem not in args.shots:
                continue
            if not (models_dir / 'act_global' / pt.name).exists():
                jobs.append((pt.stem, models_dir))
    print(f'{len(jobs)} shots without act_global', flush=True)
    failed = {}
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(build, s, d, args.scratch, args.raw_dir, args.unchecked): s
                   for s, d in jobs}
        for future in as_completed(futures):
            shot = futures[future]
            try:
                print(f'{shot} -> {future.result()}', flush=True)
            except Exception as exc:  # keep going; report every failure at the end
                failed[shot] = f'{type(exc).__name__}: {exc}'
                print(f'{shot} FAILED {failed[shot]}', flush=True)
    print(f'done: {len(jobs) - len(failed)} built, {len(failed)} failed', flush=True)
    if failed:
        print(json.dumps(failed, indent=1))
        sys.exit(1)


if __name__ == '__main__':
    main()
