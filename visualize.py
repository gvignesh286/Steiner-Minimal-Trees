"""Interactive visualizer: minimum spanning tree vs Steiner tree for points you choose.

    python visualize.py                       # asks how many points, then opens a window
    python visualize.py -n 12                 # 12 random points
    python visualize.py --edges 9             # same as -n 10 (an MST on n points has n - 1 edges)
    python visualize.py -n 12 --seed 3        # a different (reproducible) random layout
    python visualize.py --shape "square"      # a preset shape (see --help for the list)
    python visualize.py -n 8 --save out.png   # write a PNG instead of opening a window

In the window:
  * type a number of points in the box and press Enter to draw a new random layout of that size;
  * "New points" draws another random layout with the same number of points;
  * "Shape" steps through preset shapes where Steiner points save much more than on random
    points (up to the 13.4% maximum), one whose MST angles are all >= 120° yet still improves,
    and three where they save nothing;
  * click inside either tree panel to add a point there;
  * "Clear" empties the canvas so you can place every point yourself by clicking;
  * "Angles" hides or shows the angle labels (useful with many points).

Every angle between neighbouring edges is labelled: red if it is below 120° (a Steiner point
placed there shortens the tree), green if it is 120° or more. The Steiner tree is never longer
than the MST (the MST is itself a Steiner tree with no Steiner points). A red angle guarantees a
saving; all-green MST angles do not guarantee there is none, since a tree of a different shape can
still be shorter (the "V with a gap" shape shows this).

Random points typically save only about 3% (see results/summary.json); big savings need
special layouts such as equilateral triangles, which is what the shapes show.

Every update recomputes both trees and the measurements: the length of each tree, how much
shorter the Steiner tree is (absolute, %, and the Steiner ratio rho = L(Steiner) / L(MST)),
how close that comes to the largest saving thought possible (13.4%, rho = sqrt(3)/2), a check
of the 120-degree rule, run times, and how each stage of the method (one greedy run, then the
best of several restarts, then the exact optimum for n <= 4) improves on the MST. The bottom
right panel plots the tree length after every Steiner point the heuristic inserts.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from steiner.exact_small import exact_smt
from steiner.mst import kruskal
from steiner.pointsets import (equilateral_triangle, hexagonal_lattice_patch, random_uniform, regular_polygon,
                               square_grid, triangular_lattice_patch, unit_square)
from steiner.smt_heuristic import SteinerTree, steiner_tree

BOUND = math.sqrt(3) / 2  # Gilbert-Pollak: rho >= sqrt(3)/2 is conjectured for every point set
MAX_SAVING_PCT = 100 * (1 - BOUND)  # 13.40%
MAX_POINTS = 200
VIEW = (-0.05, 1.05)  # both tree panels show the unit square, where random and clicked points live
SUMMARY = Path(__file__).resolve().parent / "results" / "summary.json"


def _fit(P, margin: float = 0.12) -> np.ndarray:
    """Scale and centre a point set into the unit square (keeping its shape)."""
    P = np.asarray(P, dtype=float)
    lo, hi = P.min(axis=0), P.max(axis=0)
    scale = (1 - 2 * margin) / max(hi - lo)
    return (P - (lo + hi) / 2) * scale + 0.5


# preset layouts: name -> points (each scaled into the unit square)
SHAPES = {
    "equilateral triangle": lambda: _fit(equilateral_triangle()),
    "hexagon + centre": lambda: _fit(hexagonal_lattice_patch(1)),
    "triangular lattice": lambda: _fit(triangular_lattice_patch(4)),
    "square": lambda: _fit(unit_square()),
    "3 x 3 grid": lambda: _fit(square_grid(3)),
    # every MST angle is >= 120 degrees, yet the exact optimum is 3.59% shorter: the two long edges
    # leave from two nearby points and point only ~60 degrees apart, which the MST's angles hide
    "V with a gap": lambda: np.array([[0.12, 0.777], [0.371, 0.238], [0.459, 0.223], [0.88, 0.643]]),
    # layouts where Steiner points do not help at all (every MST angle is already >= 120 degrees)
    "triangle with a 130° angle": lambda: _fit([[0.0, 0.0], [1.0, 0.0], [0.5, 0.5 * math.tan(math.radians(25))]]),
    "points in a straight line": lambda: _fit([[float(k), 0.0] for k in range(5)]),
    "regular hexagon": lambda: _fit(regular_polygon(6)),
}


def random_layout(n: int, layout: int) -> np.ndarray:
    """Random layout number ``layout`` of ``n`` points. Different n give unrelated layouts."""
    return random_uniform(n, rng=np.random.default_rng([layout, n]))


def _random_average(n: int) -> tuple[int, float] | None:
    """(n', mean % saved) from the experiment for the tested size closest to n, if available."""
    try:
        by_n = json.loads(SUMMARY.read_text())["by_n"]
    except (OSError, ValueError, KeyError):
        return None
    m = min((int(k) for k in by_n), key=lambda k: (abs(k - n), k))
    return m, by_n[str(m)]["mean_reduction_pct"]


def tree_check(tree: SteinerTree) -> str:
    """Independent sanity check of a Steiner tree: spans every terminal, connected, |E| = |V| - 1,
    every Steiner point has degree 3, and the reported length equals the sum of the drawn edges."""
    V = len(tree.points)
    adj: list[list[int]] = [[] for _ in range(V)]
    for i, j in tree.edges:
        adj[i].append(j)
        adj[j].append(i)
    seen, stack = {0}, [0]
    while stack:
        for w in adj[stack.pop()]:
            if w not in seen:
                seen.add(w)
                stack.append(w)
    problems = []
    if len(seen) != V:
        problems.append("not connected")
    if len(tree.edges) != V - 1:
        problems.append("has a cycle")
    if any(len(adj[s]) != 3 for s in tree.steiner):
        problems.append("Steiner point degree != 3")
    if abs(sum(math.dist(tree.points[i], tree.points[j]) for i, j in tree.edges) - tree.length) > 1e-9:
        problems.append("length mismatch")
    return "yes ✓" if not problems else "NO: " + ", ".join(problems)


# --------------------------------------------------------------- computation
@dataclass
class Result:
    points: np.ndarray
    mst_edges: list[tuple[int, int]]
    mst_length: float
    mst_seconds: float
    tree: SteinerTree | None  # None when there are fewer than 3 points
    tree_seconds: float
    exact: SteinerTree | None  # exact SMT for 3 <= n <= 4, else None
    restarts: int
    show_angles: bool = True

    @property
    def n(self) -> int:
        return len(self.points)


def solve(points, restarts: int = 16, seed: int = 0) -> Result:
    """MST and heuristic Steiner tree (plus the exact SMT when n <= 4), with timings."""
    P = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(P) < 2:
        return Result(P, [], 0.0, 0.0, None, 0.0, None, restarts)
    t0 = time.perf_counter()
    mst_edges, L_mst = kruskal(P)
    t1 = time.perf_counter()
    tree = steiner_tree(P, restarts=restarts, seed=seed)
    t2 = time.perf_counter()
    exact = exact_smt(P) if 3 <= len(P) <= 4 else None
    return Result(P, mst_edges, L_mst, t1 - t0, tree, t2 - t1, exact, restarts)


def pct_saving(length: float, mst_length: float) -> float:
    p = 100 * (1 - length / mst_length) if mst_length > 0 else 0.0
    return 0.0 if abs(p) < 1e-9 else p  # no "-0.00%" from rounding noise


ANGLE_TOL = 1e-4  # degrees; angles this close below 120° count as 120°
ANGLE_OK = "#16a34a"  # angle >= 120°: no Steiner point can shorten the tree there
ANGLE_LOW = "#dc2626"  # angle < 120°: a Steiner point there shortens the tree


def junction_angles(points, edges) -> list[tuple[int, float, float]]:
    """Angles between neighbouring edges at every vertex where two or more edges meet.

    Returns (vertex, start direction in degrees, angle in degrees) for every angle of at most 180°
    (at a vertex with two edges only the smaller side, which is the one that matters).
    """
    nbrs: list[list[int]] = [[] for _ in range(len(points))]
    for i, j in edges:
        nbrs[i].append(j)
        nbrs[j].append(i)
    out = []
    for v, ns in enumerate(nbrs):
        if len(ns) < 2:
            continue
        p = points[v]
        th = sorted(math.degrees(math.atan2(points[q][1] - p[1], points[q][0] - p[0])) % 360 for q in ns)
        gaps = [(th[k], th[k + 1] - th[k]) for k in range(len(th) - 1)] + [(th[-1], th[0] + 360 - th[-1])]
        keep = [(a, g) for a, g in gaps if g <= 180 + 1e-9]
        if len(ns) == 2:
            keep = keep[:1]  # a straight line has two 180° sides: label one
        out += [(v, a, g) for a, g in keep]
    return out


def smallest_angle(points, edges) -> float | None:
    angles = [g for _, _, g in junction_angles(points, edges)]
    return min(angles) if angles else None


def mst_has_low_angle(res: "Result") -> bool:
    a = smallest_angle(res.points, res.mst_edges)
    return a is not None and a < 120 - ANGLE_TOL


def helps_verdict(res: "Result") -> str:
    """Whether Steiner points shorten this tree, and why (in a few words).

    An MST angle below 120° guarantees a saving (a Steiner point placed there shortens the tree).
    The converse is false: with every MST angle >= 120° no Steiner point can be added to the MST
    directly, but a tree of a different shape can still be shorter (see the "V with a gap" shape).
    """
    t = res.tree
    if t is None:
        return "no: needs 3+ points"
    if t.length < res.mst_length - 1e-12:
        return "yes: the MST has angles < 120°" if mst_has_low_angle(res) else "yes: by reshaping the tree"
    if res.exact is not None:
        return "no: the exact optimum is the MST"
    return "no saving found"

def metrics(res: Result) -> list[tuple[str, str, bool]]:
    """Rows of (measurement, value, highlight) describing the comparison."""
    n = res.n
    rows: list[tuple[str, str, bool]] = [("Points (terminals)", f"{n}", False)]
    if n < 2:
        return rows
    rows.append(("MST: edges / length", f"{len(res.mst_edges)}  /  {res.mst_length:.4f}", False))
    t = res.tree
    if t is None:
        rows.append(("Steiner tree", "same as MST (needs 3+ points)", False))
        return rows
    save_abs = res.mst_length - t.length
    save_pct = pct_saving(t.length, res.mst_length)
    rows += [
        ("Steiner tree: edges / length", f"{len(t.edges)}  /  {t.length:.4f}", False),
        ("Steiner points added (max n - 2)", f"{t.num_steiner}  (max {n - 2})", False),
        ("Length saved", f"{save_abs:.4f}  =  {save_pct:.2f}%", True),
        ("Steiner ratio rho = L(Steiner)/L(MST)", f"{t.ratio:.4f}", True),
        (f"Share of max possible saving ({MAX_SAVING_PCT:.1f}%)", f"{100 * save_pct / MAX_SAVING_PCT:.0f}%",
         False),
    ]
    rows.append(("Can Steiner points help here?", helps_verdict(res), True))
    rows.append(("Valid tree? (connected, no cycles)", tree_check(t), False))
    a_mst, a_smt = smallest_angle(res.points, res.mst_edges), smallest_angle(t.points, t.edges)

    def fmt(a):
        return "none" if a is None else f"{a:.1f}°"

    rows.append(("Smallest angle: MST / Steiner tree", f"{fmt(a_mst)}  /  {fmt(a_smt)}", False))
    greedy = t.traces[0][-1] if t.traces else t.length
    rows += [
        ("Method 1: one greedy run", f"{greedy:.4f}  ({pct_saving(greedy, res.mst_length):.2f}% saved)", False),
        (f"Method 2: best of {res.restarts} restarts",
         f"{t.length:.4f}  ({save_pct:.2f}% saved)", False),
        ("Gain from restarts", f"{pct_saving(t.length, greedy):.2f}% shorter than one run", False),
    ]
    if res.exact is not None:
        gap = max(0.0, 100 * (t.length / res.exact.length - 1))  # clip float noise below 0
        rows.append(("Exact optimum (n ≤ 4)", f"{res.exact.length:.4f}  (heuristic gap {gap:.2f}%)", False))
    avg = _random_average(n)
    if avg is not None:
        rows.append((f"Average for random {avg[0]}-point sets", f"{avg[1]:.2f}% saved (from the experiment)",
                     False))
    rows.append(("Run time: MST / Steiner", f"{1e3 * res.mst_seconds:.1f} ms  /  {1e3 * res.tree_seconds:.0f} ms",
                 False))
    return rows


def headline(res: Result, what: str | None = None) -> str:
    if res.n < 2:
        return "Click in a panel to add points (or type a number and press Enter)"
    what = what or f"{res.n} points"
    if res.tree is None:
        return f"{what}: with only 2 points the shortest network is the single edge"
    t = res.tree
    if t.length >= res.mst_length - 1e-12:
        if res.exact is not None:
            return f"{what}: no saving, the exact optimum is the MST itself"
        return f"{what}: no saving found, the Steiner tree is the MST itself"
    return (f"{what}: the Steiner tree is {pct_saving(t.length, res.mst_length):.1f}% shorter "
            f"than the MST  (ρ = {t.ratio:.4f})")


_ASCII = str.maketrans({"ρ": "rho", "°": " deg", "≤": "<=", "√": "sqrt", "×": "x", "…": "..."})


_ASCII.update(str.maketrans({"✓": "OK", "≥": ">="}))


def print_metrics(res: Result, what: str | None = None) -> None:
    """Print the measurements (plain ASCII, since Windows consoles may not print Greek letters)."""
    print("\n" + headline(res, what).translate(_ASCII))
    for name, value, _ in metrics(res):
        print(f"  {name.translate(_ASCII):<40} {value.translate(_ASCII)}")


# ------------------------------------------------------------------ drawing
def _setup_tree_axes(ax):
    ax.set_xlim(*VIEW)
    ax.set_ylim(*VIEW)
    ax.set_aspect("equal")
    ax.grid(True, color="#eceff3", lw=0.8, zorder=0)


def _label_angles(ax, points, edges, n_points: int, sty) -> bool:
    """Draw and label every angle between neighbouring edges. Returns True if any is below 120°."""
    points = np.asarray(points, dtype=float)
    shortest = np.full(len(points), np.inf)
    for i, j in edges:
        d = math.dist(points[i], points[j])
        shortest[i] = min(shortest[i], d)
        shortest[j] = min(shortest[j], d)
    fs = 7.5 if n_points <= 12 else 6.5 if n_points <= 40 else 5
    scale = fs / 7.5
    half_w, half_h = 0.034 * scale, 0.017 * scale  # rough half size of a label like "120°", in data units
    placed: list[tuple[float, float]] = []
    any_low = False
    for v, a1, ang in junction_angles(points, edges):
        low = ang < 120 - ANGLE_TOL
        any_low |= low
        color = ANGLE_LOW if low else ANGLE_OK
        x, y = points[v]
        r = float(np.clip(0.35 * shortest[v], 0.026, 0.04))  # outside the dot drawn at the vertex
        inset = min(10.0, 0.18 * ang)  # gaps between neighbouring arcs, so they never read as a ring
        th = np.radians(np.linspace(a1 + inset, a1 + ang - inset, 30))
        ax.plot(x + r * np.cos(th), y + r * np.sin(th), color=color, lw=1.3, zorder=7, solid_capstyle="butt")
        mid = math.radians(a1 + ang / 2)
        c, s_ = math.cos(mid), math.sin(mid)
        # push the label outwards along the angle's bisector until it no longer overlaps another label
        tr = r + 0.03 * scale
        for _ in range(12):
            tx, ty = x + tr * c, y + tr * s_
            if all(abs(tx - px) > 2 * half_w or abs(ty - py) > 2 * half_h for px, py in placed):
                break
            tr += 0.022 * scale
        placed.append((tx, ty))
        if tr > r + 0.04 * scale:  # moved out: a thin leader line back to the arc
            ax.plot([x + r * c, tx - half_h * c], [y + r * s_, ty - half_h * s_], color=color, lw=0.6,
                    alpha=0.7, zorder=7)
        text = f"{min(ang, 119.9):.1f}°" if low and ang > 119.5 else f"{ang:.0f}°"
        ax.text(tx, ty, text, color=color, fontsize=fs, ha="center", va="center", zorder=8,
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.85))
    return any_low


def _angle_legend(ax, any_low: bool) -> None:
    if any_low:
        ax.plot([], [], color=ANGLE_LOW, lw=1.4, label="angle < 120° (can be shortened)")
    ax.plot([], [], color=ANGLE_OK, lw=1.4, label="angle ≥ 120°")


def draw(fig, axes, res: Result, what: str | None = None) -> None:
    from steiner import plotting as sty

    ax_mst, ax_smt, ax_tab, ax_conv = axes
    for ax in axes:
        ax.clear()
    for ax in (ax_mst, ax_smt):
        _setup_tree_axes(ax)

    P = res.points
    small = res.n <= 6
    if res.n:
        sty.draw_edges(ax_mst, P, res.mst_edges, kind="mst", label="MST edge")
        sty.draw_terminals(ax_mst, P, label="point (terminal)")
        if res.show_angles:
            _angle_legend(ax_mst, _label_angles(ax_mst, P, res.mst_edges, res.n, sty))
        if small:
            for i, j in res.mst_edges:
                sty.label_edge(ax_mst, P[i], P[j], f"{math.dist(P[i], P[j]):.2f}", offset=0.04, fontsize=8)
    ax_mst.set_title(f"Minimum spanning tree (MST)\n{len(res.mst_edges)} edges · length {res.mst_length:.4f}",
                     fontsize=11)

    t = res.tree
    if t is not None:
        # the MST, faint and dashed underneath, so it is easy to see what the Steiner points changed
        sty.draw_edges(ax_smt, P, res.mst_edges, kind="mst", label="MST (for comparison)", lw=1.2, alpha=0.6,
                       ls=(0, (4, 3)), zorder=1)
        # Steiner points as large rings drawn UNDER the terminals: a Steiner point can sit very close to
        # a terminal (when the angle there is just under 120°), and both must stay visible
        sty.draw_edges(ax_smt, t.points, t.edges, kind="smt", label="Steiner tree edge")
        sty.draw_steiner_points(ax_smt, t.points[t.steiner], size=150, label="Steiner point (added junction)",
                                zorder=5)
        sty.draw_terminals(ax_smt, P, label="point (terminal)", zorder=6)
        if res.show_angles:
            _angle_legend(ax_smt, _label_angles(ax_smt, t.points, t.edges, res.n, sty))
        plural = "" if t.num_steiner == 1 else "s"
        if t.num_steiner == 0:
            head = "Steiner tree = the MST (no Steiner point helps)"
        else:
            head = f"Steiner tree ({t.num_steiner} Steiner point{plural} added)"
        ax_smt.set_title(f"{head}\n{len(t.edges)} edges · length {t.length:.4f} · "
                         f"{pct_saving(t.length, res.mst_length):.2f}% shorter", fontsize=11, color=sty.STEINER)
    else:
        if res.n:
            sty.draw_edges(ax_smt, P, res.mst_edges, kind="smt")
            sty.draw_terminals(ax_smt, P, label=None)
        ax_smt.set_title("Steiner tree\n(needs at least 3 points)", fontsize=11)
    for ax in (ax_mst, ax_smt):
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3, fontsize=7.5,
                      columnspacing=1.0, handlelength=1.6)

    # measurements table
    ax_tab.axis("off")
    rows = metrics(res)
    table = ax_tab.table(cellText=[[name, value] for name, value, _ in rows], colLabels=["Measurement", "Value"],
                         colWidths=[0.55, 0.45], cellLoc="left", bbox=(0, 0, 1, 1))  # fill the panel exactly
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#d1d5db")
        if r == 0:
            cell.set_text_props(fontweight="bold")
            cell.set_facecolor("#f3f4f6")
        elif rows[r - 1][2]:
            cell.set_facecolor("#fdebd9")
            cell.set_text_props(fontweight="bold")
    ax_tab.set_title("Measured improvement", fontsize=11)

    # convergence: % shorter than the MST after every inserted Steiner point
    ax_conv.set_title("Improvement over the MST as Steiner points are inserted", fontsize=11)
    if t is None or not t.traces:
        ax_conv.text(0.5, 0.5, "add at least 3 points", ha="center", va="center", color=sty.MUTED,
                     transform=ax_conv.transAxes)
        ax_conv.set_xticks([])
        ax_conv.set_yticks([])
    else:
        def saved(trace):
            return [pct_saving(L, res.mst_length) for L in trace]

        others = [k for k in range(len(t.traces)) if k not in (0, t.best_restart)]
        for k in others:
            ax_conv.plot(saved(t.traces[k]), color=sty.MST, lw=0.8, alpha=0.5,
                         label=f"other restarts ({len(others)})" if k == others[0] else None)
        tr0 = saved(t.traces[0])
        ax_conv.plot(tr0, color=sty.ACCENT, lw=1.6, marker="o", ms=3, zorder=4,  # on top where they overlap
                     label=f"Method 1: one greedy run ({tr0[-1]:.2f}%)")
        if t.best_restart != 0:
            trb = saved(t.traces[t.best_restart])
            ax_conv.plot(trb, color=sty.STEINER, lw=4, marker="o", ms=5, zorder=3,
                         label=f"Method 2: best restart ({trb[-1]:.2f}%)")
        else:
            ax_conv.plot([], [], color=sty.STEINER, lw=2.2, label="Method 2: best restart = the greedy run")
        ax_conv.axhline(0, color=sty.TERMINAL, ls="--", lw=1, label="MST (0%)")
        if res.exact is not None:
            ex = pct_saving(res.exact.length, res.mst_length)
            ax_conv.axhline(ex, color="#16a34a", ls=":", lw=1.8, label=f"exact optimum ({ex:.2f}%)")
        note = None
        if t.length >= res.mst_length - 1e-12:  # no saving
            if mst_has_low_angle(res):
                note = "No shorter tree was found (0% saved)."
            else:
                ending = ("The exact optimum confirms\nthere is none here (0% saved)." if res.exact is not None
                          else f"None of the {len(t.traces)} restarts found one (0% saved).")
                note = ("Every MST angle is ≥ 120°, so no Steiner point\ncan be added to the MST directly. "
                        "A tree of a\ndifferent shape can sometimes still be shorter.\n" + ending)
        elif not mst_has_low_angle(res):  # saving, although every MST angle is >= 120 degrees
            note = ("Every MST angle is ≥ 120°, so no Steiner point can be\nadded to the MST directly "
                    "(one greedy run saves 0%).\nA tree of a different shape is still shorter:\nthe restarts found it.")
        if note:
            ax_conv.text(0.5, 0.5, note, transform=ax_conv.transAxes, ha="center", va="center", fontsize=8.5,
                         color=sty.TERMINAL, zorder=10,
                         bbox=dict(boxstyle="round,pad=0.4", fc="#f3f4f6", ec="#d1d5db", alpha=0.95))
        longest = max(len(tr) for tr in t.traces)
        ax_conv.set_xlim(-0.3, max(1, longest - 1) + 0.3)
        if t.num_steiner == 0 and max(max(saved(tr)) for tr in t.traces) <= 1e-9:
            ax_conv.set_ylim(-1, 1)
        ax_conv.set_xlabel("Steiner points inserted")
        ax_conv.set_ylabel("% shorter than the MST")
        ax_conv.xaxis.get_major_locator().set_params(integer=True)
        ax_conv.legend(fontsize=7.5, loc="best", frameon=True, facecolor="white", edgecolor="#d1d5db",
                       framealpha=0.95)
        ax_conv.grid(True, color="#eceff3", lw=0.8)

    fig.suptitle(headline(res, what), fontsize=13, fontweight="bold")


def build_figure():
    import matplotlib.pyplot as plt

    from steiner import plotting as sty

    sty.setup()
    fig = plt.figure(figsize=(13, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], left=0.06, right=0.98, top=0.9, bottom=0.14,
                          hspace=0.45, wspace=0.2)
    axes = (fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]),
            fig.add_subplot(gs[1, 1]))
    return fig, axes


# ---------------------------------------------------------------- the app
class App:
    def __init__(self, n: int, seed: int, restarts: int, shape: str | None = None):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button, TextBox

        self.seed, self.restarts = seed, restarts
        self.shape_names = list(SHAPES)
        self.shape_index = -1
        self.what: str | None = None
        self.fig, self.axes = build_figure()
        self.box = TextBox(self.fig.add_axes((0.14, 0.02, 0.07, 0.045)), "Number of points ", initial=str(n))
        self.box.on_submit(self.on_count)
        self.btn_new = Button(self.fig.add_axes((0.23, 0.02, 0.1, 0.045)), "New points")
        self.btn_new.on_clicked(self.on_new)
        self.btn_shape = Button(self.fig.add_axes((0.345, 0.02, 0.1, 0.045)), "Shape")
        self.btn_shape.on_clicked(self.on_shape)
        self.btn_clear = Button(self.fig.add_axes((0.46, 0.02, 0.1, 0.045)), "Clear")
        self.btn_clear.on_clicked(self.on_clear)
        self.show_angles = True
        self.btn_angles = Button(self.fig.add_axes((0.575, 0.02, 0.1, 0.045)), "Angles: on")
        self.btn_angles.on_clicked(self.on_angles)
        self.fig.text(0.69, 0.042, "Click inside a tree panel to add a point there.", fontsize=9,
                      va="center", color="#6b7280")
        if shape is not None:
            self.shape_index = self.shape_names.index(shape)
            self.points = SHAPES[shape]()
            self.what = f"{shape} ({len(self.points)} points)"
        else:
            self.set_random(n)
        self.points = np.asarray(self.points, dtype=float)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.update()
        plt.show()

    def update(self) -> None:
        # keep the box showing the current number of points, without triggering a new layout
        self.box.eventson = False
        self.box.set_val(str(len(self.points)))
        self.box.eventson = True
        self.fig.suptitle("Computing…", fontsize=13, fontweight="bold")
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        res = solve(self.points, self.restarts, self.seed)
        res.show_angles = self.show_angles
        draw(self.fig, self.axes, res, self.what)
        print_metrics(res, self.what)
        self.fig.canvas.draw_idle()

    def set_random(self, n: int) -> None:
        self.points = random_layout(n, self.seed)
        self.what = f"{n} random points (layout #{self.seed})"

    def on_count(self, text: str) -> None:
        try:
            n = int(text.strip())
        except ValueError:
            n = -1
        if not 2 <= n <= MAX_POINTS:
            self.fig.suptitle(f"Please enter a whole number from 2 to {MAX_POINTS}", fontsize=13,
                              fontweight="bold", color="#dc2626")
            self.fig.canvas.draw_idle()
            return
        self.fig._suptitle.set_color("black")
        self.seed += 1  # every request gets a fresh layout
        self.set_random(n)
        self.update()

    def on_new(self, _event) -> None:
        n = len(self.points) if len(self.points) >= 2 else 10
        self.box.set_val(str(n))  # triggers on_count -> a fresh random layout

    def on_shape(self, _event) -> None:
        self.shape_index = (self.shape_index + 1) % len(self.shape_names)
        name = self.shape_names[self.shape_index]
        self.points = SHAPES[name]()
        self.what = f"{name} ({len(self.points)} points)"
        self.update()

    def on_angles(self, _event) -> None:
        self.show_angles = not self.show_angles
        self.btn_angles.label.set_text(f"Angles: {'on' if self.show_angles else 'off'}")
        self.update()

    def on_clear(self, _event) -> None:
        self.points = np.empty((0, 2))
        self.what = None
        self.update()

    def on_click(self, event) -> None:
        toolbar = getattr(self.fig.canvas, "toolbar", None)
        if toolbar is not None and getattr(toolbar, "mode", ""):
            return  # zoom / pan is active
        if event.button != 1 or event.inaxes not in self.axes[:2] or event.xdata is None:
            return
        if len(self.points) >= MAX_POINTS:
            return
        self.points = np.vstack([self.points, [[event.xdata, event.ydata]]])
        self.what = f"{len(self.points)} points (placed by hand)"
        self.update()


# ---------------------------------------------------------------------- CLI
def ask_count(default: int = 10) -> int:
    while True:
        text = input(f"How many points should the network connect? (2-{MAX_POINTS}; the MST will have "
                     f"one fewer edge) [{default}]: ").strip()
        if not text:
            return default
        try:
            n = int(text)
        except ValueError:
            n = -1
        if 2 <= n <= MAX_POINTS:
            return n
        print(f"  please enter a whole number from 2 to {MAX_POINTS}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("-n", "--points", type=int, help="number of random points")
    g.add_argument("--edges", type=int, help="number of MST edges (uses edges + 1 points)")
    g.add_argument("--shape", choices=list(SHAPES), help="a preset shape instead of random points")
    ap.add_argument("--seed", type=int, default=0, help="random layout number (default 0)")
    ap.add_argument("--restarts", type=int, default=16, help="heuristic restarts (default 16)")
    ap.add_argument("--save", metavar="FILE", help="save a PNG and exit instead of opening a window")
    args = ap.parse_args(argv)

    if args.shape is not None:
        n = len(SHAPES[args.shape]())
    elif args.points is not None:
        n = args.points
    elif args.edges is not None:
        n = args.edges + 1
    elif sys.stdin.isatty():
        n = ask_count()
    else:
        n = 10
    if not 2 <= n <= MAX_POINTS:
        ap.error(f"the number of points must be between 2 and {MAX_POINTS}")
    restarts = max(1, args.restarts)

    if args.save:
        import matplotlib

        matplotlib.use("Agg")
        from steiner import plotting as sty

        if args.shape is not None:
            P, what = SHAPES[args.shape](), f"{args.shape} ({n} points)"
        else:
            P, what = random_layout(n, args.seed), f"{n} random points (layout #{args.seed})"
        res = solve(P, restarts, args.seed)
        print_metrics(res, what)
        fig, axes = build_figure()
        draw(fig, axes, res, what)
        sty.save(fig, args.save)
    else:
        App(n, args.seed, restarts, args.shape)


if __name__ == "__main__":
    main()
