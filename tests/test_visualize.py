"""Tests for the interactive visualizer (run headless with the Agg backend)."""

import math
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
    assert rows["120° rule: worst angle error"].startswith("< 0.001°")
    assert "heuristic gap 0.00%" in rows["Exact optimum (n ≤ 4)"]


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
    assert "7 points" in capsys.readouterr().out  # 6 edges -> 7 points


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")  # plt.show() in headless tests
def test_app_interactions():
    app = visualize.App(n=6, seed=0, restarts=2)
    app.on_count("9")
    assert len(app.points) == 9
    app.on_count("not a number")  # rejected, points unchanged
    assert len(app.points) == 9
    app.on_new(None)
    assert len(app.points) == 9 and app.seed == 1
    app.on_clear(None)
    assert len(app.points) == 0
    for x, y in [(0.1, 0.1), (0.9, 0.2), (0.5, 0.8)]:
        app.on_click(SimpleNamespace(button=1, inaxes=app.axes[0], xdata=x, ydata=y))
    assert np.allclose(app.points[-1], [0.5, 0.8]) and len(app.points) == 3
    app.on_click(SimpleNamespace(button=1, inaxes=app.axes[2], xdata=0.3, ydata=0.3))  # table: ignored
    assert len(app.points) == 3
