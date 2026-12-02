"""``Mesh.extract_surface`` keeps every face of the boundary.

gmsh classifies the nodes on a seam (the meridian where its sphere
parametrisation closes, the point where a circle does) to the seam's curve or
point, not to the surface, so the boundary label of a ``SphericalShell`` or an
``Annulus`` misses them. ``DMPlexCreateSubmesh`` keeps a face only when all of
its vertices are labelled, and the extracted sphere had a hole one cell wide
from pole to pole. Baselines: one surface cell per labelled face, and the
Euler characteristic of the closed surface (2 for a sphere, 0 for a circle).
"""

import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]


def _owned(dm, points):
    """The points of ``points`` this rank owns (not leaves of the point SF)."""
    if uw.mpi.size == 1:
        return np.asarray(points)
    _, leaves, remote = dm.getPointSF().getGraph()
    leaves = np.arange(len(remote)) if leaves is None else np.asarray(leaves)
    return np.setdiff1d(points, leaves)


def _global_count(dm, start, end):
    return uw.mpi.comm.allreduce(_owned(dm, np.arange(start, end)).size)


@pytest.mark.parametrize("builder, euler", [
    (lambda: uw.meshing.SphericalShell(radiusOuter=1.0, radiusInner=0.5, cellSize=0.25), 2),
    (lambda: uw.meshing.Annulus(radiusOuter=1.0, radiusInner=0.5, cellSize=0.2), 0),
], ids=["shell", "annulus"])
def test_every_face_of_the_boundary_becomes_a_cell(builder, euler):
    mesh = builder()
    dm = mesh.dm
    f_start, f_end = dm.getHeightStratum(1)
    label = dm.getLabel("Upper")
    value = mesh.boundaries.Upper.value
    stratum = np.asarray(label.getStratumIS(value).getIndices()) if label.getStratumSize(value) else np.empty(0, int)
    faces = uw.mpi.comm.allreduce(_owned(dm, stratum[(stratum >= f_start) & (stratum < f_end)]).size)

    surface = mesh.extract_surface("Upper")
    sdm = surface.dm
    assert _global_count(sdm, *sdm.getHeightStratum(0)) == faces
    characteristic = sum((-1) ** d * _global_count(sdm, *sdm.getDepthStratum(d)) for d in range(surface.dim + 1))
    assert characteristic == euler


def test_the_parent_label_is_left_as_it_was():
    mesh = uw.meshing.SphericalShell(radiusOuter=1.0, radiusInner=0.5, cellSize=0.25)
    label = mesh.dm.getLabel("Upper")
    value = mesh.boundaries.Upper.value
    before = np.asarray(label.getStratumIS(value).getIndices()).copy()
    labels = mesh.dm.getNumLabels()
    mesh.extract_surface("Upper")
    assert np.array_equal(np.asarray(label.getStratumIS(value).getIndices()), before)
    assert mesh.dm.getNumLabels() == labels
