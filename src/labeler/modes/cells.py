"""The events' whole-ms states for one shot: `mhd_n<K>` and its `m<m>` subcategories.

The states, the span padding (+-2 ms around each 4 ms frame), the merge across gaps of up to
20 ms, the 20 ms minimum and every not-observable rule are those of `labeler.mhd.rows` for the
v5 suggestion tables (0 absent, 1 present, 2 uncertain, 3 not observable); this module only
feeds them the tracks the owner's rules leave (`labeler.modes.tracks`) and takes the
subcategories from the classes the labelled modes carry instead of the five v5 fixed. Two views:

- the suggestion view (`strict` false): the v5 semantics. `mhd_n<K>` is present over every
  non-line track of that n, labelled or not (an n-only abstention still shows an n mode); a
  subcategory is present over its labelled tracks and uncertain over the abstentions whose
  90% credible set holds its class.
- the label view (`strict` true): only labelled modes. `mhd_n<K>` is present over the
  labelled tracks of that n alone, and a subcategory only over its own labelled tracks. A
  track of that n the labeller kept but could not model for want of an equilibrium (`why` in
  `NO_EQ_WHY`: no tree, or no slice within 30 ms) makes its time not observable, for the
  parent and so its subcategories, where no labelled mode is present (owner 2026-11-15): a
  mode is there whose m/n could not be read, so the time is not mode-free. Other unlabelled
  tracks (abstentions, not resonant) stay absent.

The crash table and the q = 1 gate of v5 (`rows.shot_cells(crash=, no_q1=)`) are FusionAIHub
inputs, not omnimode's, and are not applied: a sawtooth shows only as its labelled 1/1 tracks.
"""

from __future__ import annotations

import numpy as np

from labeler.mhd import pipeline, rows

from . import tracks as T

PARENTS = rows.PARENTS
PRESENT, UNCERTAIN, ABSENT, UNSEEN = (
    rows.PRESENT,
    rows.UNCERTAIN,
    rows.ABSENT,
    rows.UNSEEN,
)

#: The `why` of a track the labeller keeps with no equilibrium: omnimode's
#: `modes.pipeline.NO_EQ_WHY` (no tree at all, or no slice within 30 ms of the track).
NO_EQ_WHY = ("no equilibrium", "no equilibrium slice within 30 ms")
#: The `why` of a surrogate-scored track whose top calibrated probability fell below `p_conf`.
LOW_CONF_WHY = ("low confidence",)


def is_surrogate(info: dict) -> bool:
    """True when `info` was produced by the equilibrium-free surrogate labeller."""
    return bool(info.get("surrogate_mode"))


def no_equilibrium(got: pipeline.Shot, n: int) -> list[tuple[float, float]]:
    """`(start, stop)` ms of the tracks of `n` that went unmodelled for want of an equilibrium
    (or, for surrogate shots, fell below `p_conf` with `why` in `LOW_CONF_WHY`), fixed-frequency
    lines left out, each frame padded as a present span is and merged across `rows.MERGE_MS`;
    no minimum length, so every such frame is covered."""
    T = got.tracks
    if not len(T) or "why" not in T:
        return []
    reasons = (*NO_EQ_WHY, *LOW_CONF_WHY) if is_surrogate(got.info) else NO_EQ_WHY
    line = T["line"].astype("boolean").fillna(False).astype(bool) if "line" in T else False
    sel = (T.n.astype(int).abs() == n) & T.why.astype(str).isin(reasons) & ~line
    ids = set(T.family_id[sel])
    if not ids:
        return []
    fr = got.frames[got.frames.family_id.isin(ids)]
    return [(a, b) for a, b, _ in rows.spans(fr.t_ms.values, np.zeros(len(fr)), min_ms=0)]


def _surrogate_child_cells(
    got: pipeline.Shot, parent: rows.Cells, name: str
) -> rows.Cells:
    """Child m/n cells for an equilibrium-free surrogate shot (no EFIT tree/slice gate)."""
    n = int(name.split("/")[1])
    c = rows.Cells(got.info["window"])
    c.state[:] = np.where(parent.state == UNSEEN, UNSEEN, ABSENT)
    inside = parent.state == PRESENT
    T = got.tracks
    if inside.any() and len(T):
        same_n = (T.n.astype(int).abs() == n).values
        col = f"p_{name}"
        if col in T.columns and "set90" in T.columns:
            unsure = (
                same_n
                & T.status.isin(pipeline.UNSURE).values
                & T.set90.astype(str)
                .str.split("|")
                .apply(lambda s: name in s)
                .values
            )
            for a, b, x in rows._track_spans(got, unsure, col):
                c.paint(a, b, UNCERTAIN, x, where=inside)
        res = same_n & (T.status == "m/n").values & (T.label == name).values
        conf_col = "p" if ("p" in T.columns and T["p"].notna().any()) else "p_res"
        for a, b, x in rows._track_spans(got, res, conf_col):
            c.paint(a, b, PRESENT, x, where=inside)
    return c


def children(names) -> dict[str, str]:
    """`{event: class}` for class names such as `"2/1"`, by n then m: `{"mhd_n1.m2": "2/1"}`."""
    ordered = sorted(set(names), key=lambda name: T.parse_class(name)[::-1])
    return {T.event_of(name): name for name in ordered}


def parent_of(event: str) -> str:
    """`mhd_n1` for `mhd_n1.m2` (and for `mhd_n1` itself)."""
    return event.split(".")[0]


def shot_cells(
    got: pipeline.Shot, kids: dict[str, str], *, strict: bool = False
) -> dict[str, rows.Cells]:
    """Every event's cells for the shot: the three parents and the subcategories `kids`.

    `got` is a shot read by `tracks.read_shot` and passed through `tracks.apply_rules` (the
    caller owns that step so it can count what was dropped). `strict`: the label view, see
    the module docstring."""
    blind = got
    if strict:
        got = T.labelled(got)
    out = {event: rows.parent_cells(got, n) for event, n in PARENTS.items()}
    if strict:
        for event, n in PARENTS.items():
            c = out[event]
            for a, b in no_equilibrium(blind, n):
                c.paint(a, b, UNSEEN, where=c.state == ABSENT)
    child_fn = _surrogate_child_cells if is_surrogate(got.info) else rows.child_cells
    for event, name in kids.items():
        out[event] = child_fn(got, out[parent_of(event)], name)
    return out


def present_runs(cells: rows.Cells) -> list[tuple[int, int, float]]:
    """`(start_ms, stop_ms, confidence)` of each run of present cells, half-open on the whole-ms
    grid. The confidence is the largest the run holds, NaN when it holds none."""
    import numpy as np

    on = np.r_[False, cells.state == PRESENT, False].astype(np.int8)
    edges = np.flatnonzero(np.diff(on))
    out = []
    for a, b in zip(edges[::2], edges[1::2], strict=True):
        got = cells.conf[a:b]
        finite = got[np.isfinite(got)]
        out.append(
            (
                cells.lo + int(a),
                cells.lo + int(b),
                float(finite.max()) if len(finite) else float("nan"),
            )
        )
    return out
