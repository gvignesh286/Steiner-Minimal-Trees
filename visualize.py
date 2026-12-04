"""Interactive visualizer: minimum spanning tree vs Steiner tree for points you choose.

    python visualize.py                       # asks how many points, then opens a window
    python visualize.py -n 12                 # 12 random points
    python visualize.py --edges 9             # same as -n 10 (an MST on n points has n - 1 edges)
    python visualize.py -n 12 --seed 3        # a different (reproducible) random layout
    python visualize.py -n 8 --save out.png   # write a PNG instead of opening a window

In the window:
  * type a number of points in the box and press Enter to draw that many random points;
  * "New points" draws a fresh random layout with the same number of points;
  * click inside either tree panel to add a point there;
  * "Clear" empties the canvas so you can place every point yourself by clicking.

Every update recomputes both trees and the measurements: the length of each tree, how much
shorter the Steiner tree is (absolute, %, and the Steiner ratio rho = L(Steiner) / L(MST)),
how close that comes to the largest saving thought possible (13.4%, rho = sqrt(3)/2), a check
of the 120-degree rule, run times, and how each stage of the method (one greedy run, then the
best of several restarts, then the exact optimum for n <= 4) improves on the MST. The bottom
right panel plots the tree length after every Steiner point the heuristic inserts.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass

import numpy as np

from steiner.exact_small import exact_smt
from steiner.mst import kruskal
from steiner.pointsets import random_uniform
from steiner.smt_heuristic import SteinerTree, steiner_tree

BOUND = math.sqrt(3) / 2  # Gilbert-Pollak: rho >= sqrt(3)/2 is conjectured for every point set
MAX_SAVING_PCT = 100 * (1 - BOUND)  # 13.40%
MAX_POINTS = 200
VIEW = (-0.05, 1.05)  # both tree panels show the unit square, where random and clicked points live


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
    return 100 * (1 - length / mst_length) if mst_length > 0 else 0.0


def max_angle_error(tree: SteinerTree) -> float | None:
    """Largest |angle - 120 deg| over all Steiner points (None if there are none)."""
    errs = [abs(a - 120.0) for gaps in tree.steiner_angles() for a in gaps]
    return max(errs) if errs else None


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
    err = max_angle_error(t)
    rows.append(("120° rule: worst angle error",
                 "no Steiner points" if err is None else ("< 0.001° (passes)" if err < 1e-3 else f"{err:.3f}°"),
                 False))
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
    rows.append(("Run time: MST / Steiner", f"{1e3 * res.mst_seconds:.1f} ms  /  {1e3 * res.tree_seconds:.0f} ms",
                 False))
    return rows


def headline(res: Result) -> str:
    if res.n < 2:
        return "Click in a panel to add points (or type a number and press Enter)"
    if res.tree is None:
        return f"{res.n} points: with only 2 points the shortest network is the single edge"
    t = res.tree
    return (f"{res.n} points: the Steiner tree is {pct_saving(t.length, res.mst_length):.1f}% shorter "
            f"than the MST  (ρ = {t.ratio:.4f})")


_ASCII = str.maketrans({"ρ": "rho", "°": " deg", "≤": "<=", "√": "sqrt", "×": "x", "…": "..."})


def print_metrics(res: Result) -> None:
    """Print the measurements (plain ASCII, since Windows consoles may not print Greek letters)."""
    print("\n" + headline(res).translate(_ASCII))
    for name, value, _ in metrics(res):
        print(f"  {name.translate(_ASCII):<40} {value.translate(_ASCII)}")


# ------------------------------------------------------------------ drawing
def _setup_tree_axes(ax):
    ax.set_xlim(*VIEW)
    ax.set_ylim(*VIEW)
    ax.set_aspect("equal")
    ax.grid(True, color="#eceff3", lw=0.8, zorder=0)
    ax.set_xlabel("x")
    ax.set_ylabel("y")


def _angle_arcs(ax, tree: SteinerTree, sty):
    """Mark the three 120-degree angles at every Steiner point."""
    nbrs: dict[int, list[int]] = {s: [] for s in tree.steiner}
    for i, j in tree.edges:
        if i in nbrs:
            nbrs[i].append(j)
        if j in nbrs:
            nbrs[j].append(i)
    for s, ns in nbrs.items():
        p = tree.points[s]
        th = sorted(math.degrees(math.atan2(tree.points[q][1] - p[1], tree.points[q][0] - p[0])) for q in ns)
        for k in range(len(th)):
            a1, a2 = th[k], th[(k + 1) % len(th)]
            if a2 <= a1:
                a2 += 360
            sty.angle_arc(ax, p, a1, a2, r=0.035, inset=12, text=f"{a2 - a1:.0f}°", fontsize=8, text_r=0.075)


def draw(fig, axes, res: Result) -> None:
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
        if small:
            for i, j in res.mst_edges:
                sty.label_edge(ax_mst, P[i], P[j], f"{math.dist(P[i], P[j]):.2f}", offset=0.04, fontsize=8)
    ax_mst.set_title(f"Minimum spanning tree (MST)\n{len(res.mst_edges)} edges · length {res.mst_length:.4f}",
                     fontsize=11)

    t = res.tree
    if t is not None:
        sty.draw_tree(ax_smt, t, kind="smt", label="Steiner tree edge", terminal_label="point (terminal)",
                      steiner_label="Steiner point (added junction)")
        if small:
            _angle_arcs(ax_smt, t, sty)
        plural = "" if t.num_steiner == 1 else "s"
        ax_smt.set_title(f"Steiner tree ({t.num_steiner} Steiner point{plural} added)\n{len(t.edges)} edges · "
                         f"length {t.length:.4f} · {pct_saving(t.length, res.mst_length):.2f}% shorter",
                         fontsize=11, color=sty.STEINER)
    else:
        if res.n:
            sty.draw_edges(ax_smt, P, res.mst_edges, kind="smt")
            sty.draw_terminals(ax_smt, P, label=None)
        ax_smt.set_title("Steiner tree\n(needs at least 3 points)", fontsize=11)
    for ax in (ax_mst, ax_smt):
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8)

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
        ax_conv.plot(tr0, color=sty.ACCENT, lw=1.8, marker="o", ms=3,
                     label=f"Method 1: one greedy run ({tr0[-1]:.2f}%)")
        if t.best_restart != 0:
            trb = saved(t.traces[t.best_restart])
            ax_conv.plot(trb, color=sty.STEINER, lw=2.2, marker="o", ms=3,
                         label=f"Method 2: best restart ({trb[-1]:.2f}%)")
        else:
            ax_conv.plot([], [], color=sty.STEINER, lw=2.2, label="Method 2: best restart = the greedy run")
        ax_conv.axhline(0, color=sty.TERMINAL, ls="--", lw=1, label="MST (0%)")
        if res.exact is not None:
            ex = pct_saving(res.exact.length, res.mst_length)
            ax_conv.axhline(ex, color="#16a34a", ls=":", lw=1.8, label=f"exact optimum ({ex:.2f}%)")
        ax_conv.set_xlabel("Steiner points inserted")
        ax_conv.set_ylabel("% shorter than the MST")
        ax_conv.xaxis.get_major_locator().set_params(integer=True)
        ax_conv.legend(fontsize=7.5, loc="best", frameon=True, facecolor="white", edgecolor="#d1d5db",
                       framealpha=0.95)
        ax_conv.grid(True, color="#eceff3", lw=0.8)

    fig.suptitle(headline(res), fontsize=13, fontweight="bold")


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
    def __init__(self, n: int, seed: int, restarts: int):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button, TextBox

        self.seed, self.restarts = seed, restarts
        self.points = random_uniform(n, seed)
        self.fig, self.axes = build_figure()
        self.box = TextBox(self.fig.add_axes((0.14, 0.02, 0.08, 0.045)), "Number of points ",
                           initial=str(n))
        self.box.on_submit(self.on_count)
        self.btn_new = Button(self.fig.add_axes((0.25, 0.02, 0.12, 0.045)), "New points")
        self.btn_new.on_clicked(self.on_new)
        self.btn_clear = Button(self.fig.add_axes((0.39, 0.02, 0.12, 0.045)), "Clear")
        self.btn_clear.on_clicked(self.on_clear)
        self.fig.text(0.53, 0.042, "Click inside a tree panel to add a point there.", fontsize=9,
                      va="center", color="#6b7280")
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.update()
        plt.show()

    def update(self) -> None:
        self.fig.suptitle("Computing…", fontsize=13, fontweight="bold")
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        res = solve(self.points, self.restarts, self.seed)
        draw(self.fig, self.axes, res)
        print_metrics(res)
        self.fig.canvas.draw_idle()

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
        self.points = random_uniform(n, self.seed)
        self.update()

    def on_new(self, _event) -> None:
        self.seed += 1
        n = len(self.points) if len(self.points) >= 2 else 10
        self.points = random_uniform(n, self.seed)
        self.box.set_val(str(n))  # triggers on_count -> update

    def on_clear(self, _event) -> None:
        self.points = np.empty((0, 2))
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
    ap.add_argument("--seed", type=int, default=0, help="random layout seed (default 0)")
    ap.add_argument("--restarts", type=int, default=16, help="heuristic restarts (default 16)")
    ap.add_argument("--save", metavar="FILE", help="save a PNG and exit instead of opening a window")
    args = ap.parse_args(argv)

    if args.points is not None:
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

        res = solve(random_uniform(n, args.seed), restarts, args.seed)
        print_metrics(res)
        fig, axes = build_figure()
        draw(fig, axes, res)
        sty.save(fig, args.save)
    else:
        App(n, args.seed, restarts)


if __name__ == "__main__":
    main()
