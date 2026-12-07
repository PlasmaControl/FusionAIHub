"""15-Min A/B Gate for Pitch #2: FactorizedFSQCodecIO vs. Flat 1,001-way FSQ IO.

Evaluates on `/models/intermediate/mast/v4_5ms/cache_d3d_adapted` (N=100 train,
N=100 val, strictly raw FSQ modalities: mirnov_omv, mirnov_cc, dalpha,
sxr_upper, sxr_lower, sxr_tangential, camera_rgb; zero derived EFIT/summary).
Both arms share an identical ~18M causal spatial-temporal Transformer (L=6,
D=384, H=6), identical optimizer/schedule, and identical train/val batches.

Usage:
  CUDA_VISIBLE_DEVICES=0 bash scripts/mast/py.sh scripts/mast/v4_exp_fsq_factorized_gate.py \
      --steps 2000 --out_dir /models/intermediate/mast/v4_5ms/eval/exp_fsq_factorized_gate
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from tokamak_foundation_model.ignite.mast.v4 import dynamics_v4 as dv4
from tokamak_foundation_model.ignite.mast.v4.fsq_factorized import (
    FactorizedFSQEmbed,
    FactorizedFSQHead,
)

FSQ_RAW_MODALITIES: tuple[str, ...] = (
    "mirnov_omv",
    "mirnov_cc",
    "dalpha",
    "sxr_upper",
    "sxr_lower",
    "sxr_tangential",
    "camera_rgb",
)


class _RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class _SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int) -> None:
        super().__init__()
        self.w12 = nn.Linear(d, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, d, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class _STBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, ffn_hidden: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.norm_s = _RMSNorm(d)
        self.qkv_s = nn.Linear(d, 3 * d, bias=False)
        self.proj_s = nn.Linear(d, d, bias=False)
        self.norm_t = _RMSNorm(d)
        self.qkv_t = nn.Linear(d, 3 * d, bias=False)
        self.proj_t = nn.Linear(d, d, bias=False)
        self.norm_f = _RMSNorm(d)
        self.ffn = _SwiGLU(d, ffn_hidden)

    def _attn(self, x: Tensor, qkv_l: nn.Linear, proj_l: nn.Linear, causal: bool) -> Tensor:
        b, n, d = x.shape
        qkv = qkv_l(x).reshape(b, n, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        return proj_l(y.transpose(1, 2).reshape(b, n, d))

    def forward(self, x: Tensor) -> Tensor:
        b, t, s, d = x.shape
        xs = self.norm_s(x).reshape(b * t, s, d)
        x = x + self._attn(xs, self.qkv_s, self.proj_s, causal=False).reshape(b, t, s, d)
        xt = self.norm_t(x).permute(0, 2, 1, 3).reshape(b * s, t, d)
        x = x + self._attn(xt, self.qkv_t, self.proj_t, causal=True).reshape(b, s, t, d).permute(0, 2, 1, 3)
        return x + self.ffn(self.norm_f(x))


class FSQGateModel(nn.Module):
    """Identical causal ST-Transformer with either flat 1000-way or FactorizedFSQ IO."""

    def __init__(
        self,
        mods: list[dv4.ModalitySpecV4],
        io_mode: str,
        *,
        d_model: int = 384,
        n_layers: int = 6,
        n_heads: int = 6,
        ffn_hidden: int = 1024,
        max_t: int = 32,
        d_act: int = 152,
    ) -> None:
        super().__init__()
        assert io_mode in ("flat", "factorized")
        self.mods = mods
        self.io_mode = io_mode
        self.s_total = sum(m.n_tok for m in mods)

        if io_mode == "flat":
            self.embeds = nn.ModuleDict({m.name: nn.Embedding(m.codebook_size + 1, d_model) for m in mods})
            self.heads = nn.ModuleDict({m.name: nn.Linear(d_model, 1000) for m in mods})
        else:
            self.embeds = nn.ModuleDict({m.name: FactorizedFSQEmbed(d_model, n_special=2) for m in mods})
            self.heads = nn.ModuleDict({m.name: FactorizedFSQHead(d_model) for m in mods})

        self.slot_embed = nn.Parameter(torch.randn(1, 1, self.s_total, d_model) * 0.02)
        self.time_embed = nn.Parameter(torch.randn(1, max_t, 1, d_model) * 0.02)
        self.act_in = nn.Linear(d_act, d_model)
        self.act_next = nn.Linear(d_act, d_model)
        self.blocks = nn.ModuleList([_STBlock(d_model, n_heads, ffn_hidden) for _ in range(n_layers)])
        self.norm_out = _RMSNorm(d_model)

    def forward_loss(
        self,
        codes: dict[str, Tensor],
        present: Tensor,
        actuators: Tensor,
    ) -> tuple[Tensor, dict[str, float]]:
        parts = [self.embeds[m.name](codes[m.name][:, :-1]) for m in self.mods]
        x = torch.cat(parts, dim=2)  # (B, T-1, S, D)
        t_in = x.shape[1]
        x = x + self.slot_embed + self.time_embed[:, :t_in] + self.act_in(actuators[:, :-1]).unsqueeze(2)
        for blk in self.blocks:
            x = blk(x)
        h = self.norm_out(x) + self.act_next(actuators[:, 1:]).unsqueeze(2)

        off = 0
        per_mod: dict[str, float] = {}
        losses: list[Tensor] = []
        for idx, m in enumerate(self.mods):
            hm = h[:, :, off : off + m.n_tok]
            off += m.n_tok
            tgt = codes[m.name][:, 1:]  # (B, T-1, n_tok)
            p_mask = present[:, idx].view(-1, 1, 1).bool()
            if self.io_mode == "flat":
                valid = p_mask & (tgt >= 0) & (tgt < 1000)
                if m.missing_code is not None:
                    valid = valid & (tgt != int(m.missing_code))
                safe_t = tgt.clamp(0, 999)
                lg = self.heads[m.name](hm).float()
                ce = F.cross_entropy(lg.reshape(-1, 1000), safe_t.reshape(-1), reduction="none").reshape(tgt.shape)
                per_tok = torch.where(valid, ce, torch.zeros_like(ce))
            else:
                per_tok, v_tok = self.heads[m.name].nll(hm, tgt, missing_code=m.missing_code)
                valid = p_mask & v_tok
                per_tok = torch.where(valid, per_tok, torch.zeros_like(per_tok))

            cnt = valid.float().sum()
            if float(cnt.item()) > 0.0:
                ml = per_tok.sum() / cnt
                losses.append(ml)
                per_mod[m.name] = float(ml.item())

        total = torch.stack(losses).mean() if losses else h.sum() * 0.0
        return total, per_mod


def load_shots(
    cache_dir: Path,
    shot_ids: list[str],
    mods: list[dv4.ModalitySpecV4],
    max_shots: int,
    min_frames: int,
    seed: int,
) -> list[dict[str, Any]]:
    ids = list(shot_ids)
    random.Random(seed).shuffle(ids)
    out: list[dict[str, Any]] = []
    for sid in ids:
        if len(out) >= max_shots:
            break
        p = cache_dir / f"{sid}.pt"
        if not p.is_file():
            continue
        d = torch.load(p, map_location="cpu", weights_only=False)
        n_live = int(d.get("n_live", 0))
        if n_live < min_frames:
            continue
        pres = torch.tensor(
            [1 if bool((d.get("present") or {}).get(m.name, False)) else 0 for m in mods],
            dtype=torch.bool,
        )
        if not bool(pres.any()):
            continue
        c_dict = {m.name: d["codes"][m.name][:n_live].to(torch.int16) for m in mods}
        act = torch.nan_to_num(d["actuators"][:n_live].float(), nan=0.0, posinf=0.0, neginf=0.0)
        act = act.clamp(-10.0, 10.0).to(torch.float16)
        out.append({"codes": c_dict, "present": pres, "actuators": act, "n_live": n_live})
    return out


def sample_batch(
    shots: list[dict[str, Any]],
    mods: list[dv4.ModalitySpecV4],
    bs: int,
    t_len: int,
    device: torch.device,
    rng: random.Random,
) -> tuple[dict[str, Tensor], Tensor, Tensor]:
    chosen = [shots[rng.randrange(len(shots))] for _ in range(bs)]
    starts = [rng.randint(0, sh["n_live"] - t_len) for sh in chosen]
    codes = {
        m.name: torch.stack([sh["codes"][m.name][st : st + t_len] for sh, st in zip(chosen, starts)]).to(
            device, torch.long
        )
        for m in mods
    }
    present = torch.stack([sh["present"] for sh in chosen]).to(device)
    acts = torch.stack([sh["actuators"][st : st + t_len] for sh, st in zip(chosen, starts)]).to(
        device, torch.float32
    )
    return codes, present, acts


@torch.no_grad()
def eval_nll(
    model: FSQGateModel,
    val_shots: list[dict[str, Any]],
    mods: list[dv4.ModalitySpecV4],
    t_len: int,
    device: torch.device,
) -> tuple[float, dict[str, float]]:
    model.eval()
    per_mod_sums = {m.name: 0.0 for m in mods}
    per_mod_cnts = {m.name: 0 for m in mods}
    windows = []
    for i, sh in enumerate(val_shots):
        for frac in (0.30, 0.65):
            st = min(max(0, int(frac * (sh["n_live"] - t_len))), sh["n_live"] - t_len)
            windows.append((i, st))
    bs = 16
    for i0 in range(0, len(windows), bs):
        ch = windows[i0 : i0 + bs]
        codes = {
            m.name: torch.stack([val_shots[i]["codes"][m.name][st : st + t_len] for i, st in ch]).to(
                device, torch.long
            )
            for m in mods
        }
        present = torch.stack([val_shots[i]["present"] for i, _ in ch]).to(device)
        acts = torch.stack([val_shots[i]["actuators"][st : st + t_len] for i, st in ch]).to(
            device, torch.float32
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, pm = model.forward_loss(codes, present, acts)
        for k, v in pm.items():
            per_mod_sums[k] += v
            per_mod_cnts[k] += 1
    pm_avg = {k: per_mod_sums[k] / max(1, per_mod_cnts[k]) for k in per_mod_sums if per_mod_cnts[k] > 0}
    mean_nll = sum(pm_avg.values()) / max(1, len(pm_avg))
    return mean_nll, pm_avg


def run_arm(
    io_mode: str,
    mods: list[dv4.ModalitySpecV4],
    train_shots: list[dict[str, Any]],
    val_shots: list[dict[str, Any]],
    d_act: int,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = FSQGateModel(
        mods,
        io_mode,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        ffn_hidden=args.ffn_hidden,
        max_t=args.t_len,
        d_act=d_act,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_io_params = sum(p.numel() for p in model.embeds.parameters()) + sum(
        p.numel() for p in model.heads.parameters()
    )
    print(f"\n[{io_mode}] total={n_params/1e6:.2f}M | io={n_io_params/1e6:.2f}M | steps={args.steps}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    warmup = min(100, max(1, args.steps // 10))

    def _lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, args.steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    t0 = time.time()
    best_val = 1e9
    best_pm: dict[str, float] = {}
    for step in range(1, args.steps + 1):
        model.train()
        lr_now = args.lr * _lr_mult(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        codes, present, acts = sample_batch(train_shots, mods, args.batch_size, args.t_len, device, rng)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            loss, _ = model.forward_loss(codes, present, acts)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % max(1, args.steps // 4) == 0 or step == args.steps:
            val_nll, pm = eval_nll(model, val_shots, mods, args.t_len, device)
            if val_nll < best_val:
                best_val, best_pm = val_nll, pm
            print(
                f"  [{io_mode}] step {step:4d}/{args.steps} | tr={loss.item():.4f} | "
                f"val_nll={val_nll:.4f} (best={best_val:.4f}) | {time.time()-t0:.1f}s",
                flush=True,
            )

    return {
        "io_mode": io_mode,
        "n_params": n_params,
        "n_io_params": n_io_params,
        "train_seconds": round(time.time() - t0, 1),
        "best_val_nll": round(best_val, 4),
        "best_per_mod_nll": {k: round(v, 4) for k, v in best_pm.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=Path, default=Path("/models/intermediate/mast/v4_5ms/cache_d3d_adapted"))
    ap.add_argument("--out_dir", type=Path, default=Path("/models/intermediate/mast/v4_5ms/eval/exp_fsq_factorized_gate"))
    ap.add_argument("--train_shots", type=int, default=100)
    ap.add_argument("--val_shots", type=int, default=100)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--t_len", type=int, default=16)
    ap.add_argument("--d_model", type=int, default=384)
    ap.add_argument("--n_layers", type=int, default=6)
    ap.add_argument("--n_heads", type=int, default=6)
    ap.add_argument("--ffn_hidden", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_mods = dv4.modality_specs_from_v4_manifest(args.cache_dir)
    mods = [m for m in all_mods if m.name in FSQ_RAW_MODALITIES]
    train_ids, val_ids, _ = dv4.resolve_v4_split(args.cache_dir, write=False, log=None)
    train_shots = load_shots(args.cache_dir, train_ids, mods, args.train_shots, args.t_len, seed=args.seed)
    val_shots = load_shots(args.cache_dir, val_ids, mods, args.val_shots, args.t_len, seed=args.seed + 1)
    d_act = int(train_shots[0]["actuators"].shape[-1])
    print(
        f"[FactorizedFSQ Gate] device={device} | mods={[m.name for m in mods]} (S={sum(m.n_tok for m in mods)}) | "
        f"train={len(train_shots)} val={len(val_shots)} d_act={d_act}",
        flush=True,
    )

    res_flat = run_arm("flat", mods, train_shots, val_shots, d_act, args, device)
    res_fact = run_arm("factorized", mods, train_shots, val_shots, d_act, args, device)

    delta_nll = res_fact["best_val_nll"] - res_flat["best_val_nll"]
    io_ratio = res_flat["n_io_params"] / max(1, res_fact["n_io_params"])
    summary = {
        "flat": res_flat,
        "factorized": res_fact,
        "delta_val_nll_fact_minus_flat": round(delta_nll, 4),
        "io_param_reduction_x": round(io_ratio, 1),
        "PASS_improved_nll": bool(delta_nll < -0.02),
    }
    out_json = args.out_dir / "results.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print("\n=== FACTORIZED FSQ GATE SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()
