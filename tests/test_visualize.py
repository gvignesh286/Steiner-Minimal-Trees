"""Tests for the interactive visualizer (run headless with the Agg backend)."""

import math
from dataclasses import replace
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import visualize  # noqa: E402
from steiner.pointsets import equilateral_triangle, random_uniform  # noqa: E402
from steiner.smt_heuristic import steiner_tree  # noqa: E402


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("n", [5, 20])
def test_traces_record_the_improvement(n, seed):
    P = random_uniform(n, seed)
    t = steiner_tree(P, restarts=4, seed=seed)
    assert len(t.traces) == 4
    assert t.traces[0][0] == pytest.approx(t.mst_length)  # restart 0 starts from the true MST
    for tr in t.traces:
        assert all(b <= a + 1e-12 for a, b in zip(tr, tr[1:]))  # every insertion shortens the tree
    assert t.traces[t.best_restart][-1] == pytest.approx(t.length)
    assert t.length <= min(tr[-1] for tr in t.traces) + 1e-12


def test_metrics_equilateral_triangle():
    res = visualize.solve(equilateral_triangle())
    rows = {name: value for name, value, _ in visualize.metrics(res)}
    assert res.tree.length == pytest.approx(math.sqrt(3))
    assert rows["Length saved"].endswith("13.40%")
    assert rows["Steiner ratio rho = L(Steiner)/L(MST)"] == "0.8660"
    assert rows["Share of max possible saving (13.4%)"] == "100%"
    assert rows["Smallest angle: MST / Steiner tree"] == "60.0°  /  120.0°"
    assert rows["Can Steiner points help here?"] == "yes: the MST has angles < 120°"
    assert "heuristic gap 0.00%" in rows["Exact optimum (n ≤ 4)"]


def test_junction_angles():
    # a "+" shape: four 90-degree angles at the centre, nothing at the leaves
    P = np.array([[0.5, 0.5], [1, 0.5], [0.5, 1], [0, 0.5], [0.5, 0]])
    angles = visualize.junction_angles(P, [(0, 1), (0, 2), (0, 3), (0, 4)])
    assert [v for v, _, _ in angles] == [0, 0, 0, 0]
    assert [round(g, 6) for _, _, g in angles] == [90, 90, 90, 90]
    # a vertex with two edges: only the smaller side is reported; a straight line gives one 180
    bend = visualize.junction_angles(np.array([[0, 0], [1, 0], [1 + math.cos(2), math.sin(2)]]), [(0, 1), (1, 2)])
    assert len(bend) == 1 and bend[0][2] == pytest.approx(math.degrees(math.pi - 2))
    line = visualize.junction_angles(np.array([[0, 0], [1, 0], [2, 0]]), [(0, 1), (1, 2)])
    assert len(line) == 1 and line[0][2] == pytest.approx(180)


@pytest.mark.parametrize("seed", range(15))
def test_steiner_tree_angles_are_all_at_least_120(seed):
    """Every angle in the drawn Steiner tree is >= 120 degrees (the angles shown in green)."""
    t = steiner_tree(random_uniform(12, seed))
    assert visualize.smallest_angle(t.points, t.edges) >= 120 - visualize.ANGLE_TOL


@pytest.mark.parametrize("name", ["triangle with a 130° angle", "points in a straight line", "regular hexagon"])
def test_shapes_where_steiner_points_do_not_help(name):
    res = visualize.solve(visualize.SHAPES[name]())
    assert res.tree.length == pytest.approx(res.mst_length)  # never longer, and here not shorter either
    assert res.tree.num_steiner == 0
    assert visualize.smallest_angle(res.points, res.mst_edges) >= 120 - visualize.ANGLE_TOL
    exact_known = res.n <= 4
    assert visualize.helps_verdict(res) == ("no: the exact optimum is the MST" if exact_known else "no saving found")
    assert "the MST itself" in visualize.headline(res)


def test_v_with_a_gap_saves_although_every_mst_angle_is_at_least_120():
    """All MST angles >= 120 does NOT mean no saving: reshaping the tree still helps."""
    res = visualize.solve(visualize.SHAPES["V with a gap"]())
    assert visualize.smallest_angle(res.points, res.mst_edges) >= 120
    assert visualize.pct_saving(res.tree.length, res.mst_length) == pytest.approx(3.59, abs=0.01)
    assert visualize.helps_verdict(res) == "yes: by reshaping the tree"


@pytest.mark.parametrize("seed", range(30))
def test_steiner_tree_is_never_longer_than_the_mst(seed):
    res = visualize.solve(random_uniform(7, seed), restarts=4)
    assert res.tree.length <= res.mst_length + 1e-12


@pytest.mark.parametrize("n", [0, 1, 2, 3, 12])
def test_draw_handles_any_point_count(n, tmp_path):
    res = visualize.solve(random_uniform(n, 1), restarts=3)
    fig, axes = visualize.build_figure()
    visualize.draw(fig, axes, res)
    fig.savefig(tmp_path / "out.png")
    visualize.print_metrics(res)


def test_cli_save(tmp_path, capsys):
    out = tmp_path / "vis.png"
    visualize.main(["--edges", "6", "--seed", "4", "--save", str(out)])
    assert out.exists()
    assert "7 random points" in capsys.readouterr().out  # 6 edges -> 7 points
    visualize.main(["--shape", "square", "--save", str(out)])
    assert "square (4 points): the Steiner tree is 8.9% shorter" in capsys.readouterr().out


def test_different_counts_give_unrelated_layouts():
    a, b = visualize.random_layout(8, 3), visualize.random_layout(10, 3)
    assert not np.allclose(a, b[:8])  # 10 points are not "the same 8 plus 2 more"
    assert np.allclose(visualize.random_layout(8, 3), a)  # but each layout is reproducible


@pytest.mark.parametrize("name, saving", [("equilateral triangle", 13.40), ("hexagon + centre", 13.40),
                                          ("triangular lattice", 12.87), ("square", 8.93), ("3 x 3 grid", 6.70),
                                          ("triangle with a 130° angle", 0.00),
                                          ("points in a straight line", 0.00), ("regular hexagon", 0.00)])
def test_shapes(name, saving):
    P = visualize.SHAPES[name]()
    assert P.min() >= 0 and P.max() <= 1  # fits the view
    res = visualize.solve(P)
    assert visualize.pct_saving(res.tree.length, res.mst_length) == pytest.approx(saving, abs=0.01)
    assert visualize.tree_check(res.tree).startswith("yes")


def test_tree_check_catches_broken_trees():
    t = steiner_tree(random_uniform(8, 2))
    assert visualize.tree_check(t).startswith("yes")
    broken = replace(t, edges=t.edges[:-1])  # drop an edge: disconnected
    assert "not connected" in visualize.tree_check(broken)
    wrong = replace(t, length=t.length * 0.9)  # reported length disagrees with the drawing
    assert "length mismatch" in visualize.tree_check(wrong)


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")  # plt.show() in headless tests
def test_app_interactions():
    app = visualize.App(n=6, seed=0, restarts=2)
    app.on_count("9")
    first9 = app.points.copy()
    assert len(app.points) == 9
    app.on_count("not a number")  # rejected, points unchanged
    assert np.allclose(app.points, first9)
    app.on_count("9")  # asking again gives a fresh layout
    assert len(app.points) == 9 and not np.allclose(app.points, first9)
    app.on_new(None)
    assert len(app.points) == 9
    app.on_shape(None)
    assert np.allclose(app.points, visualize.SHAPES["equilateral triangle"]())
    assert app.box.text == "3"
    app.on_shape(None)
    assert len(app.points) == 7  # hexagon + centre
    app.on_angles(None)
    assert not app.show_angles and app.btn_angles.label.get_text() == "Angles: off"
    app.on_angles(None)
    assert app.show_angles
    app.on_clear(None)
    assert len(app.points) == 0
    for x, y in [(0.1, 0.1), (0.9, 0.2), (0.5, 0.8)]:
        app.on_click(SimpleNamespace(button=1, inaxes=app.axes[0], xdata=x, ydata=y))
    assert np.allclose(app.points[-1], [0.5, 0.8]) and len(app.points) == 3
    assert app.box.text == "3"  # the box follows points added by clicking
    app.on_click(SimpleNamespace(button=1, inaxes=app.axes[2], xdata=0.3, ydata=0.3))  # table: ignored
    assert len(app.points) == 3
