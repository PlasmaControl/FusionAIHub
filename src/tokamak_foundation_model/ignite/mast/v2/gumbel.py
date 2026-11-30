"""Clean per-modality Gumbel reveal-score override for MaskGITDynamics (never edits ignite/)."""

from __future__ import annotations

import contextlib
import contextvars
import threading
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from ... import maskgit

_GREEDY_SCALE: float = 1e6

_PATCH_LOCK = threading.RLock()
_PATCH_REFCOUNT: int = 0
_ORIG_GENERATE_FRAME: Any = None
_GUMBEL_STACK: contextvars.ContextVar[
    tuple[tuple[Mapping[str, float], float, bool], ...]
] = contextvars.ContextVar("_GUMBEL_STACK", default=())


def resolve_gumbel_scales(
    modality_names: Sequence[str],
    gumbel_map: Mapping[str, float],
    default_g: float = 0.0,
    *,
    strict: bool = True,
) -> tuple[float, dict[str, float]]:
    """Compute effective global ``base_g`` and per-modality ``reveal_score`` multipliers.

    When ``base_g > 0``, scaling ``reveal_score`` by ``base_g / g_m`` preserves the exact
    ``argsort`` distribution of ``reveal_score + anneal(g_m) * gumbel``. Modalities with
    ``g_m == 0`` receive ``1e6`` so their reveal order stays effectively greedy.
    """
    names = [str(n) for n in modality_names]
    if strict:
        unknown = set(gumbel_map) - set(names)
        if unknown:
            raise ValueError(
                f"gumbel_map contains unknown modalities: {sorted(unknown)}; "
                f"known={names}"
            )
    d_g = float(default_g)
    if d_g < 0.0:
        raise ValueError(f"default_g must be >= 0, got {default_g}")
    for k, v in gumbel_map.items():
        if float(v) < 0.0:
            raise ValueError(f"gumbel scale for {k!r} must be >= 0, got {v}")

    base_g = max([d_g] + [float(v) for v in gumbel_map.values()])
    factors: dict[str, float] = {}
    for name in names:
        g_m = float(gumbel_map.get(name, d_g))
        if base_g <= 0.0 or abs(g_m - base_g) < 1e-12:
            factors[name] = 1.0
        elif g_m <= 0.0:
            factors[name] = _GREEDY_SCALE
        else:
            factors[name] = base_g / g_m
    return float(base_g), factors


def _make_scaled_output(
    orig_out: Any, modality_names: Sequence[str], factors: Mapping[str, float]
) -> Any:
    """Wrap ``orig_out`` while preserving ``isinstance(..., _CategoricalOutput/_GaussianOutput)``."""
    mods = tuple(modality_names)
    facs = dict(factors)

    class _BaseScaledProxy:
        def __init__(self, wrapped: Any) -> None:
            self._orig = wrapped
            self._idx = 0
            self._current_mod = mods[0] if mods else ""

        def loss(self, *args: Any, **kwargs: Any) -> Any:
            return self._orig.loss(*args, **kwargs)

        def sample(self, *args: Any, **kwargs: Any) -> Any:
            if mods:
                self._current_mod = mods[self._idx % len(mods)]
                self._idx += 1
            return self._orig.sample(*args, **kwargs)

        def sample_flat(self, *args: Any, **kwargs: Any) -> Any:
            return self._orig.sample_flat(*args, **kwargs)

        def mode(self, *args: Any, **kwargs: Any) -> Any:
            return self._orig.mode(*args, **kwargs)

        def reveal_score(self, confidence: Any) -> Any:
            score = self._orig.reveal_score(confidence)
            scale = facs.get(self._current_mod, 1.0)
            return score * scale if scale != 1.0 else score

        def __getattr__(self, item: str) -> Any:
            return getattr(self._orig, item)

    if isinstance(orig_out, maskgit._CategoricalOutput):

        class _CategoricalProxy(_BaseScaledProxy, maskgit._CategoricalOutput):
            pass

        return _CategoricalProxy(orig_out)

    if isinstance(orig_out, maskgit._GaussianOutput):

        class _GaussianProxy(_BaseScaledProxy, maskgit._GaussianOutput):
            def __init__(self, wrapped: Any) -> None:
                _BaseScaledProxy.__init__(self, wrapped)
                self.levels = wrapped.levels

        return _GaussianProxy(orig_out)

    return _BaseScaledProxy(orig_out)


def _wrapped_generate_frame(self: Any, *args: Any, **kwargs: Any) -> Any:
    stack = _GUMBEL_STACK.get()
    with _PATCH_LOCK:
        orig_gen = _ORIG_GENERATE_FRAME
    if orig_gen is None:
        orig_gen = maskgit.MaskGITDynamics.__dict__["generate_frame"]
    if not stack:
        return orig_gen(self, *args, **kwargs)
    gumbel_map, default_g, strict = stack[-1]
    modality_names = [m.name for m in self.cfg.modalities]
    base_g, factors = resolve_gumbel_scales(
        modality_names, gumbel_map, default_g, strict=strict
    )
    if len(args) >= 8:
        args = args[:7] + (base_g,) + args[8:]
    else:
        kwargs["gumbel"] = base_g
    if base_g <= 0.0:
        return orig_gen(self, *args, **kwargs)
    orig_out = self.output
    self.output = _make_scaled_output(orig_out, modality_names, factors)
    try:
        return orig_gen(self, *args, **kwargs)
    finally:
        self.output = orig_out


@contextlib.contextmanager
def per_modality_gumbel(
    gumbel_map: Mapping[str, float],
    default_g: float = 0.0,
    *,
    strict: bool = True,
) -> Iterator[None]:
    """Context manager applying per-modality Gumbel scales on ``MaskGITDynamics.generate_frame``.

    Non-global and re-entrant: uses a ``contextvars.ContextVar`` frame stack and
    refcounted patch on ``MaskGITDynamics.generate_frame`` so nested contexts apply only
    the innermost active override and restore outer/original state in ``finally`` without
    modifying ``ignite/maskgit.py``.
    """
    global _PATCH_REFCOUNT, _ORIG_GENERATE_FRAME
    frame = (dict(gumbel_map), default_g, strict)
    token = _GUMBEL_STACK.set(_GUMBEL_STACK.get() + (frame,))
    patched = False
    try:
        with _PATCH_LOCK:
            if _PATCH_REFCOUNT == 0:
                _ORIG_GENERATE_FRAME = maskgit.MaskGITDynamics.generate_frame
                maskgit.MaskGITDynamics.generate_frame = _wrapped_generate_frame  # type: ignore[method-assign]
            _PATCH_REFCOUNT += 1
            patched = True
        yield
    finally:
        try:
            _GUMBEL_STACK.reset(token)
        finally:
            if patched:
                with _PATCH_LOCK:
                    _PATCH_REFCOUNT -= 1
                    if _PATCH_REFCOUNT == 0 and _ORIG_GENERATE_FRAME is not None:
                        maskgit.MaskGITDynamics.generate_frame = _ORIG_GENERATE_FRAME  # type: ignore[method-assign]
                        _ORIG_GENERATE_FRAME = None
