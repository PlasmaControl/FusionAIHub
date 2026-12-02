"""Optional decoder swap for the figure scripts: fine-tuned decoders and context head.

Active only when ``PAPER_FT_DECODERS=<dir>[:<tag>]`` is set; importing this module then
patches ``eval_dynamics.archived`` and ``eval_dynamics.decode_flat_chunked``.
Tokens, rollouts and every other modality are unchanged: only the step from archived
slow-TS codes (``gt__`` / ``pred__`` / ``real__``) back to signals uses

  - the fine-tuned decoder of that modality (``<dir>/decoders_ft<tag>.pt``: a learned
    input vector per token position and code, plus the codec decoder trained further,
    with the encoder and the token indices frozen), and
  - the causal context head (``<dir>/head_ft<tag>.pt``; frame t reads frames <= t only,
    loading refuses any other head), which reads the fine-tuned
    frame means of all seven slow-TS modalities and the codes of those plus filterscopes
    from the same archive and the same prefix, and adds a per-frame, per-channel shift.

``PAPER_FT_NO_HEAD=1`` keeps the fine-tuned decoders and leaves the context head out.
``<dir>`` also holds ``finetune.py`` and ``train.py`` (the class definitions). Expected
frames (``mean__``) and every other modality decode as before.

``PAPER_FT_SPEC=<dir>:<mod>=<tag>[+<mod>=<tag>...]`` (independently) swaps the
decoder of spectrogram / filterscope modalities for ``<dir>/decoder_ft_<mod><tag>.pt``
(claude_scratch/decoder_spec/finetune_spec.py): same learned per-(position, code) input
plus further-trained codec decoder, one frame at a time (no context head), so frame t's
decode reads only frame t's tokens.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from tokamak_foundation_model.ignite import eval_dynamics as ev
from tokamak_foundation_model.ignite import train_dynamics as td

REPO = Path(__file__).resolve().parents[2]
CODEC_TMPL = ("/scratch/gpfs/EKOLEMEN/ps9551/ignite/models/ignite_codecs_v4/{m}/"
              "codec_best.pt")
SLOWTS_ENV = os.environ.get("PAPER_FT_DECODERS", "")
SPEC_ENV = os.environ.get("PAPER_FT_SPEC", "")
_PREFIXES = ("gt", "pred", "real")
_state = {}


def _load():
    """Load the decoders named by the environment once; return the shared state."""
    if "models" in _state:
        return _state
    _state.update(models={}, head=None, mods=(), ctx=(), cache={}, sources={})
    if SLOWTS_ENV:
        _load_slowts()
    _load_spec()
    return _state


def _load_slowts():
    """Fine-tuned slow-TS decoders and context head of ``PAPER_FT_DECODERS``."""
    folder, _, tag = SLOWTS_ENV.partition(":")
    sys.path.insert(0, folder)
    import finetune as ft  # noqa: E402
    import train as th  # noqa: E402

    codecs = td.load_frozen_codecs(list(ft.MODS), repo=ft.REPO, tmpl=ft.TMPL)
    sd = torch.load(Path(folder) / f"decoders_ft{tag}.pt", map_location="cpu")
    models = {}
    for m in ft.MODS:
        models[m] = ft.FTDecoder(codecs[m][0], 4)
        models[m].load_state_dict(sd[m])
        models[m].eval()
    hs = torch.load(Path(folder) / f"head_ft{tag}.pt", map_location="cpu")
    meta = json.loads((Path(folder) / f"finetune{tag}_meta.json").read_text())
    head = th.build_head(meta, hs)  # refuses a non-causal head
    if os.environ.get("PAPER_FT_NO_HEAD") == "1":  # fine-tuned decoders only
        head = None
    _state.update(models=models, head=head, mods=ft.MODS, ctx=ft.CTX)
    print(f"[ft_decoders] fine-tuned slow-TS decoders + context head from {folder} "
          f"(tag '{tag}')", flush=True)


def _load_spec():
    """Fine-tuned spectrogram / filterscope decoders of ``PAPER_FT_SPEC``."""
    _state.update(spec={}, spec_cache={})
    if not SPEC_ENV:
        return
    folder, _, items = SPEC_ENV.partition(":")
    sys.path.insert(0, str(REPO / "claude_scratch/decoder_head"))
    from finetune import FTDecoder  # noqa: E402

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tmpl = os.environ.get("CODEC_TMPL", CODEC_TMPL)
    for item in items.split("+"):
        mod, _, tag = item.partition("=")
        codec = td.load_frozen_codecs([mod], repo=REPO, tmpl=tmpl)[mod][0]
        path = Path(folder) / f"decoder_ft_{mod}{tag}.pt"
        sd = torch.load(path, map_location="cpu")
        model = FTDecoder(codec, sd["table"].shape[0])
        model.load_state_dict(sd)
        _state["spec"][mod] = (model.to(dev).eval(), dev)
        print(f"[ft_decoders] fine-tuned {mod} decoder {path}", flush=True)


@torch.no_grad()
def _decode_spec(z, prefix, m):
    """(F_all, ...) decode of every frame of one archive's spectrogram/filterscope
    codes."""
    key = (id(z), prefix, m)
    cache = _state["spec_cache"]
    if key not in cache:
        model, dev = _state["spec"][m]
        tok = torch.from_numpy(np.asarray(z[f"{prefix}__{m}"]).astype(np.int64))
        out = torch.cat([model(tok[i:i + 32].to(dev)).float().cpu()
                         for i in range(0, len(tok), 32)]).numpy()
        if len(cache) > 16:
            cache.clear()
        cache[key] = (z, out)
    return cache[key][1]


@torch.no_grad()
def _decode_archive(z, prefix):
    """{modality: (F_all, C, T) normalised decode} of every frame of one archive
    prefix."""
    s = _load()
    key = (id(z), prefix)
    if key in s["cache"]:
        return s["cache"][key]
    out = {}
    for m in s["mods"]:
        tok = torch.from_numpy(np.asarray(z[f"{prefix}__{m}"]).astype(np.int64))
        out[m] = s["models"][m](tok).numpy()
    if s["head"] is not None and all(f"{prefix}__{m}" in z for m in s["ctx"]):
        F = min(v.shape[0] for v in out.values())
        dec = np.concatenate([out[m][:F].mean(-1) for m in s["mods"]], 1)
        tok = np.concatenate([np.asarray(z[f"{prefix}__{m}"])[:F] for m in s["ctx"]], 1)
        res = s["head"](torch.from_numpy(dec).float()[None],
                        torch.from_numpy(tok.astype(np.int64))[None],
                        torch.zeros((1, F), dtype=torch.bool))[0].numpy()
        split = np.cumsum([0] + [out[m].shape[1] for m in s["mods"]])
        out = {m: out[m][:F] + res[:, split[i]:split[i + 1], None]
               for i, m in enumerate(s["mods"])}
    if len(s["cache"]) > 64:
        s["cache"].clear()
    s["cache"][key] = out
    return out


_archived, _decode_flat_chunked = ev.archived, ev.decode_flat_chunked


def archived(codes, key):
    """``eval_dynamics.archived`` that records where swapped modalities' codes are from.

    The storage of the returned codes is mapped to their archive, so that
    :func:`decode_flat_chunked` can decode them with the fine-tuned decoder.
    """
    value = _archived(codes, key)
    prefix, _, mod = key.partition("__")
    if prefix in _PREFIXES and not value.is_floating_point():
        s = _load()
        # Keyed by storage: slices of value share it. Kept with the archive and value
        # itself, so the storage stays alive and its address is not reused meanwhile.
        if mod in s["mods"] or mod in s["spec"]:
            ptr = value.untyped_storage().data_ptr()
            s["sources"][ptr] = (codes, prefix, mod, value)
            if len(s["sources"]) > 4096:
                s["sources"].clear()
    return value


def decode_flat_chunked(codec, flat, device, *args, **kwargs):
    """``eval_dynamics.decode_flat_chunked`` with the fine-tuned decoders where set.

    Codes registered by :func:`archived` (a leading slice of an archived array) decode
    with the fine-tuned decoder; anything else decodes as before.
    """
    s = _load()
    src = (None if flat.is_floating_point()
           else s["sources"].get(flat.untyped_storage().data_ptr()))
    if src is not None:
        z, prefix, m, full = src
        n = flat.shape[0]
        # Only a leading slice of the archived array (what the figure scripts pass); the
        # caller pairs it with that modality's codec.
        if flat.data_ptr() == full.data_ptr() and torch.equal(flat, full[:n]):
            dec = (_decode_spec(z, prefix, m) if m in s["spec"]
                   else _decode_archive(z, prefix)[m])
            if dec.shape[0] >= n:
                return np.ascontiguousarray(dec[:n], dtype=np.float32)
    return _decode_flat_chunked(codec, flat, device, *args, **kwargs)


if SLOWTS_ENV or SPEC_ENV:
    ev.archived, ev.decode_flat_chunked = archived, decode_flat_chunked
