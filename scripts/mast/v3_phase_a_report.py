"""Validate all 5 ms Phase-A v3 codecs, generate diagnostic plots & report, and write gate summary."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.*is deprecated.*", category=FutureWarning)
    from tokamak_foundation_model.ignite.mast.v2 import spectral_metrics
from tokamak_foundation_model.ignite.mast.v3 import (
    fastts_data_v3,
    fixed_codecs,
    frame_cache,
    mirnov_data_v3,
    phase_a_codecs,
    timebase,
)


def _plot_mirnov_5ms_grid(
    out_path: Path,
    modality: str,
    truths_25ms: np.ndarray,
    recons_25ms: np.ndarray,
    summary: dict[str, Any],
    *,
    n_rows: int = 4,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = min(int(n_rows), int(truths_25ms.shape[0]))
    fig, axs = plt.subplots(k, 2, figsize=(11.0, 3.0 * k), squeeze=False)
    for i in range(k):
        t_img = truths_25ms[i, 0, :155]
        r_img = recons_25ms[i, 0, :155]
        fin = np.isfinite(t_img)
        lo, hi = np.percentile(t_img[fin], [2.0, 99.5]) if fin.any() else (-3.0, 3.0)
        ext = [0.0, 25.0, 0.0, 151.0]
        for j, (title, arr) in enumerate(
            [(f"Truth #{i} (5x5ms causal STFT)", t_img), (f"5 ms Codec Recon #{i}", r_img)]
        ):
            ax = axs[i, j]
            ax.imshow(arr, aspect="auto", origin="lower", extent=ext, cmap="magma", vmin=lo, vmax=hi)
            for bnd in (5.0, 10.0, 15.0, 20.0):
                ax.axvline(bnd, color="w", linestyle=":", linewidth=0.5, alpha=0.45)
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("Time (ms)", fontsize=8)
            if j == 0:
                ax.set_ylabel("Freq (kHz)", fontsize=8)

    fig.suptitle(
        f"MAST v3 5 ms {modality} | ncode={summary.get('n_distinct_codes')}/1000 | "
        f"env={summary.get('envelope_corr', 0.0):.3f} | c2d={summary.get('spec_corr2d', 0.0):.3f} | "
        f"TokEye F1={summary.get('tokeye_f1')}",
        fontsize=10,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def _plot_fastts_5ms_grid(
    out_path: Path,
    modality: str,
    truths_25ms: np.ndarray,
    recons_25ms: np.ndarray,
    ch_masks: np.ndarray,
    summary: dict[str, Any],
    *,
    n_rows: int = 4,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = min(int(n_rows), int(truths_25ms.shape[0]))
    fig, axs = plt.subplots(k, 1, figsize=(11.0, 2.6 * k), squeeze=False)
    t_ms = np.linspace(0.0, 25.0, truths_25ms.shape[-1])
    for i in range(k):
        live = np.flatnonzero(ch_masks[i] > 0.5)
        ch = int(live[np.argmax(truths_25ms[i, live].std(axis=-1))]) if live.size else 0
        ax = axs[i, 0]
        ax.plot(t_ms, truths_25ms[i, ch], label="Truth", linewidth=0.9, color="#0072B2")
        ax.plot(t_ms, recons_25ms[i, ch], label="5 ms Recon", linewidth=0.85, color="#D55E00", alpha=0.85)
        for bnd in (5.0, 10.0, 15.0, 20.0):
            ax.axvline(bnd, color="gray", linestyle=":", linewidth=0.6, alpha=0.5)
        ax.set_title(f"{modality} sample #{i} ch{ch}", fontsize=9)
        ax.set_xlabel("Time (ms)", fontsize=8)
        ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        f"MAST v3 5 ms {modality} (10 tok/f Arm-B) | ncode={summary.get('n_distinct_codes')}/1000 | "
        f"nRMSE={summary.get('fastts_nrmse', 0.0):.3f} | corr={summary.get('waveform_corr', 0.0):.3f}",
        fontsize=10,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--codecs-dir", type=Path, default=timebase.DEFAULT_CODECS_DIR)
    ap.add_argument("--cache-v1", type=Path, default=timebase.CACHE_V1_DEFAULT)
    ap.add_argument("--zarr-root", type=Path, default=mirnov_data_v3.DEFAULT_ZARR_ROOT)
    ap.add_argument("--tokeye-scores", type=Path, default=phase_a_codecs.DEFAULT_TOKEYE_SCORES_DIR)
    ap.add_argument("--tokeye-ckpt", type=Path, default=phase_a_codecs.DEFAULT_TOKEYE_CKPT)
    ap.add_argument("--sxr-liveness", type=Path, default=fastts_data_v3.DEFAULT_SXR_LIVENESS_PATH)
    ap.add_argument("--out-dir", type=Path, default=timebase.DEFAULT_V3_ROOT / "eval" / "phase_a")
    ap.add_argument("--val-seqs", type=int, default=96)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    splits = timebase.load_splits(args.cache_v1)
    val_shots = list(splits["val"])
    test_set = set(splits["test"])
    assert set(val_shots).isdisjoint(test_set)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = args.out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    norm_all = mirnov_data_v3.load_mirnov_norm_stats(args.codecs_dir)
    audit_all = phase_a_codecs.load_tokeye_audit(args.tokeye_scores)
    tokeye_model = None
    if args.tokeye_ckpt.is_file():
        from labeler.events.unet import load_unet

        tokeye_model = load_unet(str(args.tokeye_ckpt), device=args.device).eval()

    report: dict[str, Any] = {
        "schema_version": "mast_v3_phase_a_report_v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dt_s": timebase.DT_FRAME_S,
        "codecs_dir": str(args.codecs_dir),
        "mirnov": {},
        "fastts": {},
        "fixed_codecs": {},
    }

    # 1. Mirnov 5 ms codecs
    for mod in timebase.MIRNOV_MODALITIES:
        ckpt = frame_cache._resolve_best_ckpt(args.codecs_dir / mod)
        codec, cfg, _ = phase_a_codecs.load_spectro_v3_checkpoint(ckpt, device=args.device)
        val_sp, val_m, _ = phase_a_codecs.extract_mirnov_5f_pool_v3(
            val_shots,
            mod,
            cfg,
            tokeye_audit=audit_all.get(mod, {}),
            norm_stats=norm_all[mod],
            eval_true_probe_mask=True,
            zarr_root=args.zarr_root,
            cache_v1_dir=args.cache_v1,
            seqs_per_shot=2,
            max_shots=min(200, len(val_shots)),
            max_seqs=args.val_seqs,
            workers=args.workers,
            seed=777,
            stft_device=args.device,
        )
        ev = phase_a_codecs.evaluate_mirnov_codec_5ms(
            codec, cfg, val_sp, val_m, modality=mod, tokeye_model=tokeye_model, device=args.device
        )
        ev["ckpt_path"] = str(ckpt)
        report["mirnov"][mod] = ev

        with torch.no_grad():
            sub_out = codec.forward_multiframe(val_sp[:8].to(args.device))
            t_cat = val_sp[:8].permute(0, 2, 3, 1, 4).reshape(min(8, val_sp.shape[0]), 3, 256, 100).numpy()
            r_cat = sub_out["recon_cat"].cpu().numpy()
        _plot_mirnov_5ms_grid(plots_dir / f"{mod}_5ms_recon.png", mod, t_cat, r_cat, ev)

    # 2. FastTS 5 ms codecs
    for mod in timebase.FASTTS_MODALITIES:
        ckpt = frame_cache._resolve_best_ckpt(args.codecs_dir / mod)
        codec, cfg, _ = phase_a_codecs.load_fastts_v3_checkpoint(ckpt, device=args.device)
        val_sq, val_cm, _ = phase_a_codecs.extract_fastts_5f_pool_v3(
            val_shots,
            mod,
            cache_v1_dir=args.cache_v1,
            sxr_liveness_path=args.sxr_liveness,
            seqs_per_shot=2,
            max_shots=min(200, len(val_shots)),
            max_seqs=args.val_seqs,
            workers=args.workers,
            seed=777,
        )
        ev = phase_a_codecs.evaluate_fastts_codec_5ms(
            codec, cfg, val_sq, val_cm, modality=mod, device=args.device
        )
        ev["ckpt_path"] = str(ckpt)
        report["fastts"][mod] = ev

        with torch.no_grad():
            sub_out = codec.forward_multiframe(
                val_sq[:8].to(args.device), channel_mask=val_cm[:8].to(args.device)
            )
            _plot_fastts_5ms_grid(
                plots_dir / f"{mod}_5ms_recon.png",
                mod,
                sub_out["target_cat"].cpu().numpy(),
                sub_out["recon_cat"].cpu().numpy(),
                val_cm[:8].numpy(),
                ev,
            )

    # 3. Fixed Ordered-256 summary from m1_fit_report_v3.json if present
    m1_rep = args.codecs_dir / "m1_fit_report_v3.json"
    if m1_rep.is_file():
        report["fixed_codecs"] = json.loads(m1_rep.read_text(encoding="utf-8")).get(
            "fixed_codecs", {}
        )
    else:
        bundle = fixed_codecs.FixedCodecBundleV3.load(args.codecs_dir / "fixed_codecs")
        report["fixed_codecs"] = {"n_tokens": bundle.n_tokens()}

    clean = spectral_metrics.sanitize_json(report)
    json_out = args.out_dir / "phase_a_report_v3.json"
    frame_cache.save_json_atomic(clean, json_out, indent=2)

    lines = [
        "# MAST v3 (5 ms) Phase-A Codec Validation Report",
        "",
        "## Mirnov 5 ms SpectroCodecs (64 tok/f, 5-frame 25 ms eval)",
        "| Modality | Codes | Env Corr | 2D Corr | nRMSE | TokEye F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mod in timebase.MIRNOV_MODALITIES:
        r = clean["mirnov"][mod]
        lines.append(
            f"| `{mod}` | {r.get('n_distinct_codes')}/{r.get('codebook_size')} | "
            f"{r.get('envelope_corr')} | {r.get('spec_corr2d')} | "
            f"{r.get('spec_nrmse')} | {r.get('tokeye_f1')} |"
        )
    lines += [
        "",
        "## FastTS 5 ms Arm-B Codecs (10 tok/f, 5-frame 25 ms eval)",
        "| Modality | Codes | nRMSE | Waveform Corr | Burst Timing F1 | SSIM Contrast |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mod in timebase.FASTTS_MODALITIES:
        r = clean["fastts"][mod]
        imp = r.get("impulse_metrics") or {}
        lines.append(
            f"| `{mod}` | {r.get('n_distinct_codes')}/{r.get('codebook_size')} | "
            f"{r.get('fastts_nrmse')} | {r.get('waveform_corr')} | "
            f"{imp.get('burst_timing_f1')} | {imp.get('fastts_ssim_contrast')} |"
        )

    md_out = args.out_dir / "phase_a_report_v3.md"
    md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[v3_phase_a_report] DONE -> {json_out} & {md_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
