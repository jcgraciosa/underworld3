"""The surface transfer on a partitioned triangulation, and failures on one rank.

The triangulations are built here and split over the ranks in skewed diagonal
bands (by nearest seed on the sphere), so every rank's bounding box overlaps
the others' and no rank's cells are convex. Baselines:

* P1 reproduces a linear field exactly inside a graded mesh (grading 3 and
  25); a point is flagged outside exactly when scipy's
  ``Delaunay.find_simplex`` finds no cell for it;
* a point outside the surface takes the value at the nearest point of the
  surface (a square, and an L whose notch is outside), found by brute force
  over the polygon's edges;
* on the sphere, points sampled inside known cells, densest at the extremes
  of four patches, take the P1 value of their cell, and a point off a
  spherical cap takes the value at the nearest point of the cap's edge (by
  bisection along each arc);
* each of these holds, and is the same, on 1, 2 and 4 ranks (and in-process
  on as many ranks as pytest runs on);
* an engine on rank 0 that fails partway through a run (in ``set_elevation``,
  ``run``, ``advect`` or its ``elevation``), or a NaN query point on one rank,
  raises on every rank instead of leaving the others in a collective.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import underworld3 as uw
from underworld3.coupling.surface.transfer import SurfaceInterpolator, SurfaceLocator

pytestmark = [pytest.mark.tier_c]

ROOT = Path(__file__).resolve().parents[1]
MPIEXEC = Path(sys.executable).with_name("mpiexec")
needs_mpiexec = pytest.mark.skipif(not MPIEXEC.exists(), reason="needs mpiexec beside the Python interpreter")
BANDS = 4
L_CORNERS = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.5], [0.5, 0.5], [0.5, 1.0], [0.0, 1.0]])


def linear(points):
    return points[:, 0] + 2.0 * points[:, 1]


def graded_mesh(grading):
    """Delaunay triangulation of a coarse grid (x < 5) beside a fine one (x > 5, spacing 0.1) on [0, 10]^2."""
    from scipy.spatial import Delaunay

    n = int(round(5.0 / (0.1 * grading)))
    coarse = np.array([[x, y] for x in np.linspace(0.0, 5.0, n + 1)
                       for y in np.linspace(0.0, 10.0, 2 * n + 1)])
    fine = np.array([[x, y] for x in np.linspace(5.1, 10.0, 50) for y in np.linspace(0.0, 10.0, 101)])
    points = np.vstack((coarse, fine))
    return points, Delaunay(points).simplices


def grid_mesh(notch=False, n=20):
    """The unit square in n x n quads of two triangles each; ``notch`` leaves out (0.5, 1] x (0.5, 1]."""
    g = np.linspace(0.0, 1.0, n + 1)
    points = np.array([[x, y] for y in g for x in g])
    cells = []
    for j in range(n):
        for i in range(n):
            if notch and (i + 0.5) / n > 0.5 and (j + 0.5) / n > 0.5:
                continue
            a, d = j * (n + 1) + i, (j + 1) * (n + 1) + i
            cells += [[a, a + 1, d + 1], [a, d + 1, d]]
    return points, np.array(cells)


def diagonal_bands(points, cells):
    """Band (0..3) of each cell across a skewed diagonal."""
    centre = points[cells].mean(axis=1)
    s = centre[:, 0] - 0.6 * centre[:, 1]
    return np.minimum((BANDS * (s - s.min()) / np.ptp(s)).astype(int), BANDS - 1)


def fibonacci_sphere(n=2000):
    from scipy.spatial import ConvexHull

    k = np.arange(n) + 0.5
    polar, azimuth = np.arccos(1.0 - 2.0 * k / n), np.pi * (1.0 + 5.0**0.5) * k
    points = np.column_stack((np.cos(azimuth) * np.sin(polar), np.sin(azimuth) * np.sin(polar),
                              np.cos(polar)))
    return points, ConvexHull(points).simplices


def sphere_patches(points, cells):
    """Patch (0..3) of each cell: the nearest of four fixed seeds."""
    seeds = np.random.default_rng(1).normal(size=(BANDS, 3))
    return np.argmax(points[cells].mean(axis=1) @ seeds.T, axis=1)


def sphere_samples(points, cells, patch):
    """Points inside known cells and their barycentric coordinates, densest around patch extremes.

    ``x = mu . vertices`` projects to ``p = x / |x|`` on the sphere, so the
    gnomonic barycentric coordinates of ``p`` in its cell are exactly ``mu``.
    """
    rng = np.random.default_rng(2)
    chosen = [np.repeat(np.arange(len(cells)), 10)]
    for k in range(BANDS):
        mine = np.flatnonzero(patch == k)
        used = np.unique(cells[mine])
        for axis in range(3):
            for extreme in (used[np.argmax(points[used, axis])], used[np.argmin(points[used, axis])]):
                around = mine[(cells[mine] == extreme).any(axis=1)]
                chosen.append(np.repeat(around, 200))
    cell = np.concatenate(chosen)
    mu = rng.dirichlet(np.ones(3), size=len(cell))
    x = np.einsum("ij,ijk->ik", mu, points[cells[cell]])
    return x / np.linalg.norm(x, axis=1)[:, None], cell, mu


def sphere_cap(points, cells):
    """The cells with every vertex above z = 0.3."""
    return cells[(points[cells][:, :, 2] > 0.3).all(axis=1)]


def cap_queries():
    """Directions below z = 0.25, which no cell of the cap reaches (z is concave along its arcs)."""
    q = np.random.default_rng(5).normal(size=(3000, 3))
    q /= np.linalg.norm(q, axis=1)[:, None]
    return q[q[:, 2] < 0.25][:500]


def nearest_on_cap(points, cap, query, nodal):
    r"""P1 value at the point of the cap's edge nearest to each query direction.

    Along an arc, :math:`\hat x(t)` with :math:`x = a + t(b - a)`, the
    closeness :math:`p\cdot\hat x` rises and then falls, so bisection on the
    sign of its derivative, that of
    :math:`(p\cdot(b - a))\,|x|^2 - (p\cdot x)(x\cdot(b - a))`, finds the nearest point.
    """
    edges = np.sort(cap[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    unique, count = np.unique(edges, axis=0, return_counts=True)
    boundary = unique[count == 1]
    a, b = points[boundary[:, 0]], points[boundary[:, 1]]
    p = query[:, None]

    def along(t):
        return a + t[..., None] * (b - a)

    lo, hi = np.zeros((len(query), len(boundary))), np.ones((len(query), len(boundary)))
    for _ in range(60):
        t = 0.5 * (lo + hi)
        x = along(t)
        rising = (np.sum(p * (b - a), axis=-1) * np.sum(x * x, axis=-1)
                  > np.sum(p * x, axis=-1) * np.sum(x * (b - a), axis=-1))
        lo, hi = np.where(rising, t, lo), np.where(rising, hi, t)
    t = 0.5 * (lo + hi)
    x = along(t)
    best = np.argmin(np.linalg.norm(p - x / np.linalg.norm(x, axis=-1, keepdims=True), axis=-1), axis=1)
    t = t[np.arange(len(query)), best]
    return (1.0 - t) * nodal[boundary[best, 0]] + t * nodal[boundary[best, 1]]


def nearest_on_l(q):
    """Nearest point of the closed L (unit square without (0.5, 1] x (0.5, 1]) to each of ``q``."""
    inside = (q >= 0.0).all(axis=1) & (q <= 1.0).all(axis=1) & ~((q[:, 0] > 0.5) & (q[:, 1] > 0.5))
    best, best_d = q.copy(), np.where(inside, 0.0, np.inf)
    for a, b in zip(L_CORNERS, np.roll(L_CORNERS, -1, axis=0)):
        t = np.clip(((q - a) @ (b - a)) / ((b - a) @ (b - a)), 0.0, 1.0)
        foot = a + t[:, None] * (b - a)
        d = np.linalg.norm(q - foot, axis=1)
        nearer = ~inside & (d < best_d)
        best[nearer], best_d[nearer] = foot[nearer], d[nearer]
    return best


def outside_queries():
    named = np.array([[-0.1, 0.8], [0.5, 1.2], [1.1, 0.3], [-0.2, -0.3], [1.3, 1.1], [0.8, 0.7], [0.62, 0.9]])
    return np.vstack((named, np.random.default_rng(3).uniform(-0.5, 1.5, size=(2000, 2))))


def graded_queries():
    rng = np.random.default_rng(0)
    interior = rng.uniform(0.01, 9.99, size=(20000, 2))
    ring = rng.uniform(-1.0, 11.0, size=(4000, 2))
    return np.vstack((interior, ring[((ring < 0.0) | (ring > 10.0)).any(axis=1)]))


CASES = ("graded3", "graded25", "square", "l_shape", "sphere", "cap")


def case_setup(name):
    """``(coords, cells, owner, geometry, nodal values, query)`` of a case; the same on every rank."""
    if name.startswith("graded"):
        points, cells = graded_mesh(int(name[len("graded"):]))
        return points, cells, diagonal_bands(points, cells), "box", linear(points), graded_queries()
    if name in ("square", "l_shape"):
        points, cells = grid_mesh(notch=name == "l_shape")
        return points, cells, diagonal_bands(points, cells), "box", linear(points), outside_queries()
    points, cells = fibonacci_sphere()
    nodal = np.random.default_rng(4).uniform(-1.0, 1.0, len(points))
    if name == "sphere":
        patch = sphere_patches(points, cells)
        return points, cells, patch, "sphere", nodal, 1.3 * sphere_samples(points, cells, patch)[0]
    cap = sphere_cap(points, cells)
    return points, cap, sphere_patches(points, cap), "sphere", nodal, cap_queries()


def case_baseline(name):
    """The values and outside flags a case must give, found without the transfer."""
    from scipy.spatial import Delaunay

    points, cells, owner, _, nodal, query = case_setup(name)
    if name.startswith("graded"):
        return linear(np.clip(query, 0.0, 10.0)), Delaunay(points).find_simplex(query) < 0
    if name in ("square", "l_shape"):
        nearest = np.clip(query, 0.0, 1.0) if name == "square" else nearest_on_l(query)
        return linear(nearest), (nearest != query).any(axis=1)
    if name == "sphere":
        _, cell, mu = sphere_samples(points, cells, owner)
        return np.einsum("ij,ij->i", mu, nodal[cells[cell]]), np.zeros(len(query), dtype=bool)
    return nearest_on_cap(points, cells, query, nodal), np.ones(len(query), dtype=bool)


def interpolate(coords, cells, owner, geometry, values, query):
    """P1 values and outside flags at ``query``, spread over the ranks; on every rank, in query order.

    Rank r holds the cells with ``owner % size == r`` and asks for every
    size-th query point, so most points need other ranks' cells.
    """
    comm = uw.mpi.comm
    locator = SurfaceLocator(coords, cells[owner % comm.size == comm.rank], geometry)
    interpolator = SurfaceInterpolator(locator, query[comm.rank::comm.size])
    parts = comm.allgather((interpolator.apply(values), interpolator.outside))
    value, outside = np.empty(len(query)), np.empty(len(query), dtype=bool)
    for rank, (v, o) in enumerate(parts):
        value[rank::comm.size], outside[rank::comm.size] = v, o
    return value, outside


def check(name, value, outside, ranks):
    expected, expected_outside = case_baseline(name)
    wrong = outside != expected_outside
    assert not wrong.any(), f"{name} on {ranks} ranks: {int(wrong.sum())} points flagged against the baseline"
    error = np.abs(value - expected)
    assert error.max() <= 1.0e-12 * max(1.0, np.abs(expected).max()), \
        f"{name} on {ranks} ranks: {int((error > 1.0e-12).sum())} points off, by up to {error.max():.3e}"


@pytest.mark.level_1
@pytest.mark.parametrize("name", CASES)
def test_transfer_meets_the_baseline(name):
    """On the ranks pytest runs on, partitioned when there are several."""
    check(name, *interpolate(*case_setup(name)), uw.mpi.size)


def launch(case, ranks, out, silence):
    """Run this file's worker for ``case`` on ``ranks`` ranks under the hang supervisor."""
    launcher = [] if ranks == 1 else [str(MPIEXEC), "-n", str(ranks)]
    command = [sys.executable, str(ROOT / "scripts/mpi_supervisor.py"), "--silence", str(silence), "--",
               *launcher, sys.executable, "-m", "mpi4py", str(Path(__file__).resolve()), case, str(out)]
    log = out.with_suffix(".log")
    with log.open("w") as fh:
        result = subprocess.run(command, cwd=out.parent, stdout=fh, stderr=subprocess.STDOUT,
                                timeout=8 * silence)
    return result.returncode, log.read_text()


@pytest.fixture(scope="module")
def partitioned(tmp_path_factory):
    if uw.mpi.size != 1:
        pytest.skip("run in serial: it launches its own runs on 1, 2 and 4 ranks")
    directory = tmp_path_factory.mktemp("transfer")
    results = {}
    for ranks in (1, 2, 4):
        out = directory / f"transfer_{ranks}.npz"
        code, log = launch("transfer", ranks, out, silence=120)
        assert code == 0, log[-4000:]
        results[ranks] = dict(np.load(out))
    return results


@pytest.mark.level_2
@needs_mpiexec
@pytest.mark.parametrize("ranks", [1, 2, 4])
@pytest.mark.parametrize("name", CASES)
def test_partitioned_transfer_meets_the_baseline_on_any_rank_count(partitioned, name, ranks):
    value, outside = partitioned[ranks][f"{name}_value"], partitioned[ranks][f"{name}_outside"]
    check(name, value, outside, ranks)
    assert np.abs(value - partitioned[1][f"{name}_value"]).max() <= 1.0e-12


def failure_case(case):
    """Fail on one rank partway through a run; return what this rank raised."""
    from underworld3.coupling.surface import RootSurface
    from underworld3.coupling.surface.engines import SurfaceEngine, box_triangulation

    fail_in = case.removeprefix("fail_")

    class Failing(SurfaceEngine):
        advects = fail_in == "advect"
        calls = 0

        def _count(self, name):
            if name == fail_in:
                self.calls += 1
                if self.calls >= 2:
                    raise RuntimeError(f"engine refused {name}")

        @property
        def elevation(self):
            self._count("elevation")
            return self._h.copy()

        def set_elevation(self, h):
            self._count("set_elevation")
            super().set_elevation(h)

        def advect(self, v_h, dt):
            self._count("advect")

        def run(self, dt):
            self._count("run")
            return {"eroded": 0.0}

    def build():
        points, cells, fixed = box_triangulation((0.0, 2.0, 0.0, 1.0), 0.1)
        return Failing(points, cells, fixed, np.full(len(points), 0.5))

    rank, step = uw.mpi.rank, None
    try:
        if fail_in == "nan":
            points, cells = grid_mesh()
            # interpolate gives the second point, the NaN, to rank 1
            query = np.array([[0.3, 0.4], [np.nan, 0.5]])
            interpolate(points, cells, diagonal_bands(points, cells), "box", linear(points), query)
            return {"rank": rank, "raised": None}
        surface = RootSurface(build)
        n = surface.node_coordinates().shape[0]
        for step in range(4):
            surface.move(np.tile([0.1, 0.0], (n, 1)), np.full(n, 0.01), 0.5)
            surface.erode(0.5)
    except Exception as error:
        return {"rank": rank, "raised": type(error).__name__, "message": str(error)[:300], "step": step}
    return {"rank": rank, "raised": None}


@pytest.mark.level_2
@needs_mpiexec
@pytest.mark.parametrize("fail_in", ["set_elevation", "run", "advect", "elevation", "nan"])
def test_failure_on_one_rank_raises_on_every_rank(fail_in, tmp_path):
    if uw.mpi.size != 1:
        pytest.skip("run in serial: it launches its own run on 2 ranks")
    out = tmp_path / f"fail_{fail_in}.json"
    code, log = launch(f"fail_{fail_in}", 2, out, silence=40)
    assert code == 0, f"the run did not finish (a rank left waiting in a collective?):\n{log[-4000:]}"
    reports = json.loads(out.read_text())
    assert all(r["raised"] for r in reports), reports
    if fail_in == "nan":
        assert reports[1]["raised"] == "ValueError" and "on rank 1" in reports[0]["message"], reports
    else:
        assert "engine refused" in reports[0]["message"] and "on rank 0" in reports[1]["message"], reports
        assert reports[0]["step"] == reports[1]["step"], reports


if __name__ == "__main__":
    case, out = sys.argv[1], Path(sys.argv[2])
    if case == "transfer":
        results = {}
        for name in CASES:
            results[f"{name}_value"], results[f"{name}_outside"] = interpolate(*case_setup(name))
        if uw.mpi.rank == 0:
            np.savez(out, **results)
    else:
        reports = uw.mpi.comm.gather(failure_case(case), root=0)
        if uw.mpi.rank == 0:
            out.write_text(json.dumps(reports))
