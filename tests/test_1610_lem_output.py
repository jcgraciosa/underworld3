r"""The surface written beside the tectonic model's output (``LEMCoupler.write_timestep``).

Every backend, coupled to a box under a uniform uplift :math:`U` for two
intervals, writes ``<name>.lem.<index>.h5`` and ``.xdmf``:

* the nodes are the whole surface, once each, draped at the elevation the
  LEM holds, and the triangles tile the box;
* the coupler's fields are what the intervals did: the velocity is
  :math:`(0, 0, U)`, and the change by the surface processes is the change in
  :math:`h` less the uplift, over the last interval and since the start;
* the backend's own records are there (its discharge, at least);
* the XDMF file points at datasets of the h5 file with their shapes;
* :class:`LEMOutput` reads the files back: the surface nodes in the LEM's own
  frame, :math:`(x, y)` in a box and on the sphere of radius :math:`R`, with
  the elevation, the base-level nodes, the nodal areas and every field.

With reference quantities the surface is in the units of the mesh's own output,
so the two overlay in ParaView. This file is also the worker of that check:
``python <this file> units <dir>``.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import h5py
import numpy as np
import pytest
from _surface_reference import cap, gathered_surface, root_sphere

import underworld3 as uw
from underworld3.coupling.lem import (FluvialProcess, HillslopeDiffusion, LEM, LEMBox, LEMCoupler, LEMOutput,
                                      RootLEM, available_backends)
from underworld3.coupling.lem.engines import LEMEngine, box_triangulation

pytestmark = [pytest.mark.level_2, pytest.mark.tier_c]

CASES = {
    "quagmire3": ("quagmire3", {}),
    "fastscape": ("fastscape", {}),
    "fastscape_remote": ("fastscape", {"placement": "remote", "python": sys.executable}),
    "gospl": ("gospl", {}),
    "landlab": ("landlab", {}),
    "landlab_remote": ("landlab", {"placement": "remote", "python": sys.executable}),
}
#: what each backend records besides the coupler's fields
BACKEND_FIELDS = {"quagmire3": {"discharge", "erosion_rate", "deposition_rate"},
                  "fastscape": {"discharge"},
                  "gospl": {"discharge", "erosion_deposition_rate"},
                  "landlab": {"discharge", "drainage_area"}}
COUPLER_FIELDS = {"elevation", "velocity", "uplift_rate", "erosion_deposition", "cumulative_erosion_deposition",
                  "base_level", "node_area"}

EXTENT = (0.0, 2.0, 0.0, 1.0)
UPLIFT = 0.01
DT = 0.05
_STATUS = available_backends()


def _cases():
    return [pytest.param(case, id=case, marks=pytest.mark.skipif(not _STATUS[backend][0],
                                                                 reason=str(_STATUS[backend][1])))
            for case, (backend, _) in CASES.items()]


def _dome(points):
    x, y = points[:, 0], points[:, 1]
    return 0.5 + np.sin(0.5 * np.pi * x) * np.sin(np.pi * y) * (0.2 + 0.05 * x + 0.02 * y)


def _uplift(points):
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    return np.column_stack((np.zeros(len(points)), np.zeros(len(points)), np.full(len(points), UPLIFT)))


def _shared_directory():
    path = tempfile.mkdtemp(prefix=".lem_output_", dir=os.getcwd()) if uw.mpi.rank == 0 else None
    return uw.mpi.comm.bcast(path, root=0)


def _by_position(coords):
    return np.lexsort(np.round(coords[:, :2], 9).T[::-1])


def _read(path):
    """The written surface on every rank: vertices, cells, fields and their units, and the time."""
    content = None
    if uw.mpi.rank == 0:
        with h5py.File(path, "r") as handle:
            content = {"vertices": handle["geometry/vertices"][...], "cells": handle["topology/cells"][...],
                       "fields": {name: handle["fields"][name][...] for name in handle["fields"]},
                       "units": {name: handle["fields"][name].attrs["units"] for name in handle["fields"]},
                       "length_units": handle["geometry/vertices"].attrs["units"],
                       "time": float(handle.attrs["time"]), "time_units": handle.attrs["time_units"]}
    return uw.mpi.comm.bcast(content, root=0)


def _check_xdmf(path, content):
    """Every DataItem of the XDMF file names a dataset of the h5 file, with its shape."""
    datasets = {"geometry/vertices": content["vertices"].shape, "topology/cells": content["cells"].shape}
    datasets.update({f"fields/{name}": value.shape for name, value in content["fields"].items()})
    items = ElementTree.parse(path).getroot().iter("DataItem")
    seen = set()
    for item in items:
        file_name, dataset = item.text.strip().split(":/")
        assert file_name == Path(path).with_suffix(".h5").name
        assert tuple(int(n) for n in item.get("Dimensions").split()) == datasets[dataset]
        seen.add(dataset)
    assert seen == set(datasets)


@pytest.mark.parametrize("case", _cases())
def test_the_written_surface_is_the_surface_and_what_the_intervals_did(case):
    backend, options = CASES[case]
    directory = _shared_directory()
    if backend == "gospl":
        options = {**options, "workdir": os.path.join(directory, "gospl")}
    lem = LEM.create(backend, LEMBox(EXTENT, 0.1, elevation=_dome),
                     rivers=FluvialProcess(K=0.5), hillslope=HillslopeDiffusion(1.0e-3), **options)
    try:
        mesh = uw.meshing.StructuredQuadBox(elementRes=(4, 2, 2), minCoords=(0.0, 0.0, 0.0),
                                            maxCoords=(EXTENT[1], EXTENT[3], 1.0))
        coupler = LEMCoupler(mesh, _uplift, lem, every=2)
        coords, h0, area, fixed, _ = gathered_surface(lem)
        for _ in range(2):
            coupler.step(DT)
        _, h1 = lem.gather()
        for _ in range(2):
            coupler.step(DT)
        _, h2 = lem.gather()
        coupler.write_timestep("run", 3, outputPath=directory)
        path = os.path.join(directory, "run.lem.00003.h5")
        content = _read(path)
        run = LEMOutput("run", outputPath=directory)
        step = run.read(3)
        if uw.mpi.rank == 0:
            _check_xdmf(path.replace(".h5", ".xdmf"), content)
    finally:
        lem.close()
        uw.mpi.comm.barrier()
        if uw.mpi.rank == 0:
            shutil.rmtree(directory, ignore_errors=True)

    vertices, cells, fields = content["vertices"], content["cells"], content["fields"]
    order = _by_position(vertices)
    vertices = vertices[order]
    fields = {name: value[order] for name, value in fields.items()}
    assert vertices.shape[0] == coords.shape[0]
    assert np.abs(vertices[:, :2] - coords).max() < 1.0e-12
    assert np.abs(vertices[:, 2] - h2).max() < 1.0e-12
    assert np.abs(fields["elevation"] - h2).max() < 1.0e-12
    corners = content["vertices"][cells][:, :, :2]
    u, v = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    areas = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    assert abs(areas.sum() - (EXTENT[1] - EXTENT[0]) * (EXTENT[3] - EXTENT[2])) < 1.0e-10
    assert np.unique(cells).size == vertices.shape[0]

    assert set(fields) == COUPLER_FIELDS | BACKEND_FIELDS[backend]
    assert np.abs(fields["velocity"] - [0.0, 0.0, UPLIFT]).max() < 1.0e-15
    assert np.abs(fields["uplift_rate"] - UPLIFT).max() < 1.0e-15
    uplift = np.where(fixed, 0.0, 2.0 * DT * UPLIFT)
    assert np.abs(h2 - h1).max() > 1.0e-4
    assert np.abs(fields["erosion_deposition"] - (h2 - h1 - uplift)).max() < 1.0e-12
    assert np.abs(fields["cumulative_erosion_deposition"] - (h2 - h0 - 2.0 * uplift)).max() < 1.0e-12
    discharge = fields["discharge"]
    assert discharge.min() >= 0.0 and 0.0 < discharge.max() <= 1.001 * area.sum()
    assert content["time"] == pytest.approx(4 * DT) and content["time_units"] == "model"
    assert np.array_equal(fields["base_level"], fixed.astype(float))
    assert np.abs(fields["node_area"] - area).max() < 1.0e-14

    assert run.indices == [3] and step.index == 3
    assert step.geometry == "box" and step.backend == type(lem).__name__ and step.radius is None
    assert step.time == content["time"] and step.time_units == "model"
    assert np.array_equal(step.cells, content["cells"]) and np.array_equal(step.vertices, content["vertices"])
    assert np.array_equal(step.nodes, content["vertices"][:, :2])
    assert np.array_equal(step.elevation, content["fields"]["elevation"])
    assert set(step.fields) == set(content["fields"]) and step.units == content["units"]
    assert all(np.array_equal(step.fields[name], value) for name, value in content["fields"].items())


def test_the_output_is_read_back_on_the_sphere():
    directory = _shared_directory()
    try:
        mesh = uw.meshing.SphericalShell(radiusOuter=1.2, radiusInner=0.7, cellSize=0.3)
        lem = root_sphere(400)
        coupler = LEMCoupler(mesh, lambda points: np.zeros((np.asarray(points).shape[0], 3)), lem)
        coupler.write_timestep("shell", 0, outputPath=directory)
        coords, h, area, fixed, _ = gathered_surface(lem)
        step = LEMOutput("shell", outputPath=directory).read(0)
    finally:
        uw.mpi.comm.barrier()
        if uw.mpi.rank == 0:
            shutil.rmtree(directory, ignore_errors=True)

    assert step.geometry == "sphere" and step.radius == 1.0
    order = np.lexsort(np.round(step.nodes, 9).T[::-1])
    expected = np.lexsort(np.round(coords, 9).T[::-1])
    assert np.abs(step.nodes[order] - coords[expected]).max() < 1.0e-14
    assert np.abs(step.elevation[order] - h[expected]).max() < 1.0e-15
    assert np.abs(step.elevation - cap(step.nodes)).max() < 1.0e-15
    assert np.abs(step.vertices - step.nodes * (1.0 + step.elevation)[:, None]).max() < 1.0e-15
    assert np.abs(step.fields["node_area"].sum() - area.sum()) < 1.0e-12
    assert not step.fields["base_level"].any()


def test_a_missing_run_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="no LEM output 'nothing'"):
        LEMOutput("nothing", outputPath=str(tmp_path))


class _Flat(LEMEngine):
    """No processes: the output check needs a surface, not erosion."""

    def run(self, dt):
        return {"eroded": 0.0, "deposited": 0.0}


def _work_units(directory):
    uw.get_default_model().set_reference_quantities(domain_depth=uw.quantity(1000, "km"),
                                                    plate_velocity=uw.quantity(5, "cm/year"))
    mesh = uw.meshing.StructuredQuadBox(elementRes=(4, 2, 2), minCoords=(0.0, 0.0, 0.0),
                                        maxCoords=(EXTENT[1], EXTENT[3], 1.0))

    def build():
        points, cells, edge = box_triangulation(EXTENT, 0.1)
        return _Flat(points, cells, edge, _dome(points))

    coupler = LEMCoupler(mesh, _uplift, RootLEM(build), every=1)
    coupler.step(DT)
    field = uw.discretisation.MeshVariable("T", mesh, 1, degree=1)
    mesh.write_timestep("run", 0, outputPath=directory, meshVars=[field])
    coupler.write_timestep("run", 0, outputPath=directory)


@pytest.mark.skipif(uw.mpi.size != 1, reason="Run in serial; it launches its own process.")
def test_with_reference_quantities_the_surface_is_in_the_units_of_the_mesh_output(tmp_path):
    result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "units", str(tmp_path)],
                            cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr[-4000:]
    with h5py.File(tmp_path / "run.mesh.00000.h5", "r") as handle:
        mesh_vertices = handle["viz/geometry/vertices"][...]
        mesh_units = handle["viz/geometry/vertices"].attrs["units"]
    content = _read(tmp_path / "run.lem.00000.h5")
    assert content["length_units"] == mesh_units == "kilometer"
    assert np.allclose(content["vertices"][:, :2].max(axis=0), mesh_vertices[:, :2].max(axis=0))
    # the dome: 0.5 model lengths on the edges is 500 km, raised by the interval's uplift inside
    assert content["vertices"][:, 2].min() == pytest.approx(500.0)
    assert content["units"]["elevation"] == "kilometer"
    assert content["units"]["velocity"] == "meter / second"
    # 5 cm/yr for the model's unit velocity
    assert content["fields"]["uplift_rate"].max() == pytest.approx(UPLIFT * 0.05 / 3.15576e7, rel=1.0e-3)
    assert content["time_units"] == "second"


if __name__ == "__main__":
    _work_units(sys.argv[2])
