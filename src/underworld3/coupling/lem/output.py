r"""The LEM written beside the tectonic model's output.

:meth:`LEMCoupler.write_timestep` takes the ``filename``, ``index`` and
``outputPath`` given to :meth:`underworld3.discretisation.Mesh.write_timestep`
and writes

* ``<filename>.lem.<index>.h5``: the surface triangulation draped at its
  elevation, :math:`(x, y, h)` in a box and :math:`(R + h)\hat{\mathbf r}` on a
  sphere, with its fields at the nodes;
* ``<filename>.lem.<index>.xdmf``, for ParaView. Like underworld3's mesh
  files it holds no time value, so the two series step together file by file;
  the model time is in the file's ``time`` information and attribute.

The fields are the ``elevation``; from the coupler, the mean tectonic
``velocity`` over the last coupling interval and its ``uplift_rate`` (normal
component), the change the surface processes made over that interval
(``erosion_deposition``) and since the start of the run
(``cumulative_erosion_deposition``), both at the surface nodes, which do not
move; the ``base_level`` nodes (1 where the LEM holds the elevation) and the
``node_area``; and what the backend records
(:meth:`~.protocol.LEM.output_fields`), e.g. its ``discharge``. The file's
attributes give the ``time``, the ``backend``, the ``geometry`` (with the
``radius`` of a sphere) and ``tectonic_dim``, the dimension of the tectonic model.

Under a 2-D tectonic model :math:`(x, z)` the strip is written in the model's
plane, as :math:`(x, h, y)`: a ribbon along the surface of the 2-D mesh.

With reference quantities, lengths are written in the units of the tectonic
mesh, as its own output is, and the other dimensional fields in SI units.
The surface is gathered on rank 0, which writes both files.

:class:`LEMOutput` reads the files of a run back, from any backend, for
analysis: the nodes in the LEM's own frame, the cells and every field.
"""

import glob
import os
import re
from dataclasses import dataclass

import h5py
import numpy as np

import underworld3 as uw
from underworld3.function.field_projection import (_physical_visualisation_enabled,
                                                   _physical_visualisation_values)

from .transfer import _raise_on_every_rank, unit_vectors

# the dimensions of the fields written; a backend field not named here is written in model units
_LENGTH = {"[length]": 1}
_RATE = {"[length]": 1, "[time]": -1}
_PURE = {}
_DIMENSIONS = {
    "elevation": _LENGTH,
    "erosion_deposition": _LENGTH,
    "cumulative_erosion_deposition": _LENGTH,
    "velocity": _RATE,
    "uplift_rate": _RATE,
    "erosion_rate": _RATE,
    "deposition_rate": _RATE,
    "erosion_deposition_rate": _RATE,
    "discharge": {"[length]": 3, "[time]": -1},
    "drainage_area": {"[length]": 2},
    "node_area": {"[length]": 2},
    "base_level": _PURE,
}


def _physical(values, dimensions, mesh_units):
    """``values`` (model units) as written, and their units: the mesh's for lengths, SI otherwise."""
    if dimensions == _PURE:
        return values, "1"
    if not _physical_visualisation_enabled(mesh_units):
        return values, "model"
    if dimensions == _LENGTH:
        return _physical_visualisation_values(values, mesh_units)
    if dimensions is None:
        return values, "model"
    physical = uw.dimensionalise(np.asarray(values), target_dimensionality=dimensions)
    return np.asarray(physical), str(physical.units)


def _gather(lem, fields):
    """The whole surface on rank 0: node coordinates, cells and nodal fields, ghost copies merged (collective).

    Every rank sends its part of the triangulation; a node held by several ranks
    has the same coordinates and values on each, so the copies merge exactly.
    Returns ``None`` off rank 0.
    """
    error = None
    try:
        coords, cells = lem.triangulation()
        columns = []
        for name, values in fields.items():
            values = np.asarray(values, dtype=float)
            # one column per component, also on a rank that owns no node
            columns += [(name, column) for column in (values[:, None] if values.ndim == 1 else values).T]
    except Exception as caught:
        error = caught
    _raise_on_every_rank(error, "reading the surface for the output failed")
    local = {}
    for name, column in columns:
        local.setdefault(name, []).append(lem.to_triangulation(column))
    local = {name: np.column_stack(parts) for name, parts in local.items()}
    pieces = uw.mpi.comm.gather((np.asarray(coords, dtype=float), np.asarray(cells, dtype=np.int64), local),
                                root=0)
    if uw.mpi.rank != 0:
        return None

    offsets = np.cumsum([0] + [piece[0].shape[0] for piece in pieces])
    coords = np.vstack([piece[0] for piece in pieces])
    cells = np.vstack([piece[1] + offset for piece, offset in zip(pieces, offsets)])
    nodes, first, inverse = np.unique(coords, axis=0, return_index=True, return_inverse=True)
    cells = inverse.reshape(-1)[cells]
    # a cell held by two ranks appears twice; keep its first copy, in its own orientation
    _, keep = np.unique(np.sort(cells, axis=1), axis=0, return_index=True)
    cells = cells[np.sort(keep)]
    values = {name: np.vstack([piece[2][name] for piece in pieces])[first] for name in fields}
    return nodes, cells, values


def _coupler_fields(coupler):
    """The coupler's fields at the owned surface nodes (zero before the first interval)."""
    lem = coupler.lem
    n = lem.elevation().size
    velocity = coupler._interval_velocity
    if velocity is None:
        velocity = np.zeros((n, 3))
    zero = np.zeros(n)
    return {"elevation": lem.elevation(),
            "velocity": velocity,
            "uplift_rate": lem.split_velocity(velocity)[1],
            "erosion_deposition": zero if coupler._interval_change is None else coupler._interval_change,
            "cumulative_erosion_deposition": zero if coupler._total_change is None else coupler._total_change,
            "base_level": np.asarray(lem.fixed_nodes(), dtype=float),
            "node_area": np.asarray(lem.node_area(), dtype=float)}


def write_lem(coupler, filename, index, outputPath=""):
    """Write the coupler's LEM as ``<filename>.lem.<index>.h5`` and ``.xdmf`` (collective)."""
    lem = coupler.lem
    fields = _coupler_fields(coupler)
    backend = lem.output_fields()
    # a rank-0 code has its fields on rank 0 only; every rank must gather the same names
    names = uw.mpi.comm.bcast(sorted(backend), root=0)
    owned = fields["elevation"].size
    for name in names:
        if name in fields:
            raise ValueError(f"the backend's output field {name!r} has the name of one of the coupler's")
        fields[name] = backend.get(name, np.zeros(owned))
    gathered = _gather(lem, fields)

    # rank 0 writes; if it fails, every rank raises rather than wait for it
    error = None
    if uw.mpi.rank == 0:
        try:
            _write(coupler, filename, index, outputPath, *gathered)
        except Exception as caught:
            error = caught
    _raise_on_every_rank(error, "writing the surface failed")


def _write(coupler, filename, index, outputPath, nodes, cells, values):
    """Rank 0's part of :func:`write_lem`: drape the surface and write the h5 and XDMF files."""
    lem = coupler.lem
    h = values["elevation"][:, 0]
    if coupler.geometry == "sphere":
        vertices = unit_vectors(nodes) * (lem.radius + h)[:, None]
        order = [0, 1, 2]
    else:
        vertices = np.column_stack((nodes[:, 0], nodes[:, 1], h))
        # a 2-D model's plane is (x, z): the strip's width goes out of it
        order = [0, 2, 1] if coupler.mesh.cdim == 2 else [0, 1, 2]
    vertices = vertices[:, order]
    values["velocity"] = values["velocity"][:, order]
    mesh_units = coupler.mesh.units
    vertices, length_units = _physical(vertices, _LENGTH, mesh_units)
    time, time_units = _physical(np.array([coupler.time]), {"[time]": 1}, mesh_units)
    attributes = {"time": float(time[0]), "time_units": time_units, "backend": type(lem).__name__,
                  "geometry": coupler.geometry, "tectonic_dim": coupler.mesh.cdim}
    if coupler.geometry == "sphere":
        attributes["radius"] = float(_physical(np.array([lem.radius]), _LENGTH, mesh_units)[0][0])
    base = os.path.join(outputPath, f"{filename}.lem.{index:05d}")
    _write_h5(f"{base}.h5", vertices, length_units, cells, values, mesh_units, attributes)
    _write_xdmf(f"{base}.xdmf", os.path.basename(f"{base}.h5"), vertices.shape[0], cells.shape[0],
                {name: value.shape[1] for name, value in values.items()}, attributes["time"], time_units)


def _write_h5(path, vertices, length_units, cells, values, mesh_units, attributes):
    with h5py.File(path, "w") as handle:
        handle.attrs.update(attributes)
        handle.create_dataset("geometry/vertices", data=vertices).attrs["units"] = length_units
        handle.create_dataset("topology/cells", data=cells)
        for name, value in values.items():
            physical, units = _physical(value if value.shape[1] > 1 else value[:, 0],
                                        _DIMENSIONS.get(name), mesh_units)
            handle.create_dataset(f"fields/{name}", data=physical).attrs["units"] = units


def _write_xdmf(path, h5_name, n_nodes, n_cells, components, time, time_units):
    attributes = []
    for name, count in components.items():
        kind, dimensions = ("Vector", f"{n_nodes} {count}") if count > 1 else ("Scalar", f"{n_nodes}")
        attributes.append(
            f'      <Attribute Name="{name}" AttributeType="{kind}" Center="Node">\n'
            f'        <DataItem Format="HDF" NumberType="Float" Precision="8" Dimensions="{dimensions}">'
            f'{h5_name}:/fields/{name}</DataItem>\n'
            f'      </Attribute>\n')
    with open(path, "w") as handle:
        handle.write(
            '<?xml version="1.0" ?>\n'
            '<Xdmf Version="3.0">\n'
            '  <Domain>\n'
            '    <Grid Name="surface" GridType="Uniform">\n'
            f'      <Information Name="time" Value="{time!r} {time_units}"/>\n'
            f'      <Topology TopologyType="Triangle" NumberOfElements="{n_cells}">\n'
            f'        <DataItem Format="HDF" NumberType="Int" Precision="8" Dimensions="{n_cells} 3">'
            f'{h5_name}:/topology/cells</DataItem>\n'
            '      </Topology>\n'
            '      <Geometry GeometryType="XYZ">\n'
            f'        <DataItem Format="HDF" NumberType="Float" Precision="8" Dimensions="{n_nodes} 3">'
            f'{h5_name}:/geometry/vertices</DataItem>\n'
            '      </Geometry>\n'
            + "".join(attributes) +
            '    </Grid>\n'
            '  </Domain>\n'
            '</Xdmf>\n')


@dataclass(frozen=True)
class LEMStep:
    """One written step of an LEM, in the units it was written in (see :class:`LEMOutput`)."""

    index: int
    time: float
    time_units: str
    backend: str
    geometry: str
    radius: float
    nodes: np.ndarray
    cells: np.ndarray
    vertices: np.ndarray
    fields: dict
    units: dict

    @property
    def elevation(self):
        return self.fields["elevation"]


class LEMOutput:
    r"""The LEM files of a run, ``<filename>.lem.<index>.h5``, read back from any backend.

    Each file is read with h5py on the calling rank alone; no mesh is needed.

    >>> run = LEMOutput("dome", outputPath="output")
    >>> run.indices
    [0, 1, 2]
    >>> step = run.read(run.indices[-1])
    >>> step.nodes, step.elevation, step.fields["discharge"], step.time

    ``step.nodes`` are the surface nodes in the LEM's own frame: :math:`(x, y)`
    in a box or a strip, and points on the sphere of radius ``step.radius``.
    ``step.vertices`` are the nodes draped at their elevation, as ParaView shows
    them, and ``step.cells`` their triangles.
    """

    def __init__(self, filename, outputPath=""):
        self.filename = filename
        self.outputPath = outputPath
        name = re.compile(re.escape(filename) + r"\.lem\.(\d+)\.h5")
        paths = glob.glob(os.path.join(glob.escape(outputPath), f"{glob.escape(filename)}.lem.*.h5"))
        matches = [name.fullmatch(os.path.basename(path)) for path in paths]
        self.indices = sorted(int(match.group(1)) for match in matches if match)
        if not self.indices:
            raise FileNotFoundError(f"no LEM output {filename!r} in {outputPath or '.'!r}")

    def __repr__(self):
        return f"LEMOutput({self.filename!r}, {len(self.indices)} steps {self.indices[0]}..{self.indices[-1]})"

    def __iter__(self):
        return (self.read(index) for index in self.indices)

    def path(self, index):
        return os.path.join(self.outputPath, f"{self.filename}.lem.{int(index):05d}.h5")

    def times(self):
        """``{index: time}`` of the steps, in the units written."""
        times = {}
        for index in self.indices:
            with h5py.File(self.path(index), "r") as handle:
                times[index] = float(handle.attrs["time"])
        return times

    def read(self, index):
        """The :class:`LEMStep` written at ``index``."""
        with h5py.File(self.path(index), "r") as handle:
            attributes = dict(handle.attrs)
            vertices = handle["geometry/vertices"][...]
            cells = handle["topology/cells"][...]
            fields = {name: data[...] for name, data in handle["fields"].items()}
            units = {name: str(data.attrs["units"]) for name, data in handle["fields"].items()}
        # files written before the geometry was recorded are boxes under a 3-D model
        geometry = str(attributes.get("geometry", "box"))
        radius = float(attributes["radius"]) if "radius" in attributes else None
        if geometry == "sphere":
            nodes = vertices * (radius / np.linalg.norm(vertices, axis=1))[:, None]
        elif int(attributes.get("tectonic_dim", 3)) == 2:
            nodes = vertices[:, [0, 2]]
        else:
            nodes = vertices[:, :2]
        return LEMStep(int(index), float(attributes["time"]), str(attributes["time_units"]),
                       str(attributes["backend"]), geometry, radius, nodes, cells, vertices, fields, units)
