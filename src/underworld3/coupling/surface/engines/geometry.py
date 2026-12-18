r"""Meshes of the surface and their nodal areas, in NumPy and SciPy only.

One home for the triangulations, areas and elevation datum of the engines, backends
and tests. It never imports underworld3: the bridge loads it in another Python.
"""

import numpy as np


def elevation_datum(elevation, base):
    r"""The elevation a surface code holds its zero at: the mean of ``elevation[base]``.

    The mean (of every node if ``base`` selects none) goes through :func:`round_datum`.

    Parameters
    ----------
    elevation : ndarray, shape (n,)
        Initial elevation.
    base : ndarray of bool, shape (n,)
        The base-level nodes.

    Returns
    -------
    float
    """
    elevation = np.asarray(elevation, dtype=float)
    mean = float(elevation[base].mean() if np.any(base) else elevation.mean())
    return round_datum(mean, float(np.ptp(elevation)))


def round_datum(mean, relief):
    r"""``mean`` rounded to a multiple of the largest power of two not above ``relief``.

    The datum is 0 near 0 and :math:`h - \text{datum}` is exact far from it; a mean
    summed on another number of ranks gives the same datum.
    """
    if relief == 0.0:
        return mean
    quantum = 2.0 ** np.floor(np.log2(relief))
    return float(quantum * np.round(mean / quantum))


def triangle_areas(points, cells):
    """Area of each triangle, with ``points`` in the plane (n, 2) or in space (n, 3)."""
    p = points[cells]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    if points.shape[1] == 2:
        return 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    return 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)


def lumped_area(points, cells):
    r"""Lumped P1 nodal area :math:`A_i = \sum_{c \ni i} |c| / 3` (as Quagmire's ``nodal_area``)."""
    share = triangle_areas(points, cells) / 3.0
    return sum(np.bincount(cells[:, k], weights=share, minlength=points.shape[0]) for k in range(3))


def base_level_nodes(points, extent, base_level):
    """The nodes of a box that are base level: on its ``"edges"``, its ``"ends"`` (x = x0, x1), or ``"none"``."""
    x0, x1, y0, y1 = extent
    ends = np.isclose(points[:, 0], x0) | np.isclose(points[:, 0], x1)
    if base_level == "ends":
        return ends
    if base_level == "edges":
        return ends | np.isclose(points[:, 1], y0) | np.isclose(points[:, 1], y1)
    if base_level == "none":
        return np.zeros(points.shape[0], dtype=bool)
    raise ValueError(f"a box's base_level is 'edges', 'ends' or 'none', got {base_level!r}")


def box_triangulation(extent, resolution, jitter=0.2, seed=0, lattice="jittered"):
    r"""A Delaunay triangulation of a rectangle, with nodes on its edges.

    Parameters
    ----------
    extent : (x0, x1, y0, y1)
    resolution : float
        Target node spacing.
    jitter : float
        ``lattice="jittered"``: random displacement of interior nodes, as a
        fraction of the spacing, so that flow paths are not aligned with a lattice.
    seed : int
        ``lattice="jittered"``: seed of the jitter; the same arguments give the same mesh.
    lattice : {"jittered", "hex"}
        ``"jittered"``: a regular grid with jittered interior nodes (about a fifth
        of its triangles obtuse). ``"hex"``: staggered rows of near-equilateral
        triangles, with right-angled half cells along two sides and no obtuse
        triangle, so the Voronoi cells tile the rectangle, as a code that adds
        unsigned Voronoi partitions (goSPL) needs; no flow path is parallel to :math:`y`.

    Returns
    -------
    points : ndarray, shape (n, 2)
    cells : ndarray of int, shape (k, 3)
    fixed : ndarray of bool, shape (n,)
        Nodes on the edges of the rectangle (the base level).
    """
    from scipy.spatial import Delaunay

    if lattice == "hex":
        points, edge = _hex_lattice(extent, resolution)
        return points, Delaunay(points).simplices.astype(np.int64), edge
    if lattice != "jittered":
        raise ValueError(f"lattice must be 'jittered' or 'hex', got {lattice!r}")

    x0, x1, y0, y1 = extent
    nx = max(2, int(round((x1 - x0) / resolution)) + 1)
    ny = max(2, int(round((y1 - y0) / resolution)) + 1)
    x, y = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(y0, y1, ny))
    points = np.column_stack((x.ravel(), y.ravel()))
    edge = (np.isclose(points[:, 0], x0) | np.isclose(points[:, 0], x1)
            | np.isclose(points[:, 1], y0) | np.isclose(points[:, 1], y1))
    spacing = np.array([(x1 - x0) / (nx - 1), (y1 - y0) / (ny - 1)])
    rng = np.random.default_rng(seed)
    points[~edge] += jitter * spacing * rng.uniform(-1.0, 1.0, size=(int((~edge).sum()), 2))
    cells = Delaunay(points).simplices.astype(np.int64)
    return points, cells, edge


def _hex_lattice(extent, resolution):
    """Nodes of :func:`box_triangulation`'s ``"hex"`` lattice and the mask of those on the edges."""
    x0, x1, y0, y1 = (float(value) for value in extent)
    nx = max(2, int(round((x1 - x0) / resolution)) + 1)
    even = np.linspace(x0, x1, nx)
    # alternate rows are shifted by half a spacing and closed by a node on each side
    odd = np.concatenate(([x0], 0.5 * (even[:-1] + even[1:]), [x1]))
    # rows of equilateral triangles lie sqrt(3)/2 spacings apart
    ny = max(2, int(round((y1 - y0) / (0.5 * np.sqrt(3.0) * (even[1] - even[0])))) + 1)
    rows, edges = [], []
    for j, y in enumerate(np.linspace(y0, y1, ny)):
        x = even if j % 2 == 0 else odd
        rows.append(np.column_stack((x, np.full(x.size, y))))
        on_edge = np.zeros(x.size, dtype=bool)
        on_edge[[0, -1]] = True
        on_edge[:] |= j in (0, ny - 1)
        edges.append(on_edge)
    return np.vstack(rows), np.concatenate(edges)


def raster_nodes(extent, resolution):
    """Raster nodes of the rectangle, in Landlab's order: rows of constant :math:`y`, from the lower left.

    Parameters
    ----------
    extent : (x0, x1, y0, y1)
    resolution : float
        Target node spacing; each direction is divided at the spacing nearest it.

    Returns
    -------
    points : ndarray, shape (rows * columns, 2)
    shape : (rows, columns)
    """
    x0, x1, y0, y1 = (float(value) for value in extent)
    # three nodes each way leave at least one core node inside the base level
    columns = max(3, int(round((x1 - x0) / resolution)) + 1)
    rows = max(3, int(round((y1 - y0) / resolution)) + 1)
    x, y = np.meshgrid(np.linspace(x0, x1, columns), np.linspace(y0, y1, rows))
    return np.column_stack((x.ravel(), y.ravel())), (rows, columns)


def raster_cells(shape):
    """Each cell of the raster split into two triangles along the diagonal from its lower-left node."""
    rows, columns = shape
    lower_left = (np.arange(rows - 1)[:, None] * columns + np.arange(columns - 1)[None, :]).ravel()
    lower_right, upper_right, upper_left = lower_left + 1, lower_left + columns + 1, lower_left + columns
    return np.vstack((np.column_stack((lower_left, lower_right, upper_right)),
                      np.column_stack((lower_left, upper_right, upper_left)))).astype(np.int64)


def fibonacci_sphere(n, radius=1.0):
    """The convex hull of ``n`` nodes of a Fibonacci lattice on a sphere, triangles wound outward.

    Returns
    -------
    points : ndarray, shape (n, 3)
    cells : ndarray of int, shape (k, 3)
    """
    from scipy.spatial import ConvexHull

    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    rho = np.sqrt(1.0 - z**2)
    phi = np.pi * (1.0 + np.sqrt(5.0)) * i
    points = radius * np.column_stack((rho * np.cos(phi), rho * np.sin(phi), z))
    cells = ConvexHull(points).simplices.astype(np.int64)
    a, b, c = (points[cells[:, k]] for k in range(3))
    inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), a + b + c) < 0.0
    cells[inward] = cells[inward][:, ::-1]
    return points, cells


def sphere_triangulation(radius, resolution):
    """:func:`fibonacci_sphere` with the node spacing ``resolution`` (arc length)."""
    # a triangular lattice of spacing a holds one node per (sqrt(3)/2) a^2
    n = max(12, int(round(4.0 * np.pi * radius**2 / (0.5 * np.sqrt(3.0) * resolution**2))))
    return fibonacci_sphere(n, radius)
