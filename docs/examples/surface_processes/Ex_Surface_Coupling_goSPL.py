# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
r"""
# Surface Processes with goSPL: a Rising Dome

**PHYSICS:** surface processes, Stokes flow
**DIFFICULTY:** intermediate
**RUNTIME:** a few minutes on a laptop

## Description

A buoyant body pushes up the top of a 3-D Stokes box; goSPL erodes the dome
with stream power and hillslope creep, and the eroded surface goes back to the
Stokes model as sticky air. It is the model of `Ex_Surface_Coupling_Box.py`
with figures, ParaView output and a checkpoint to restart from.

goSPL is **distributed**: it runs on a mesh of its own (a hexagonal lattice of
the box), partitioned over the same MPI ranks as the Stokes model, and keeps its
inputs and outputs in a run directory of its own. It needs the goSPL fork with
the coupling patches: branch `uw3-coupling` of github.com/jcgraciosa/gospl,
built as its `UW3_COUPLING.md` says.

Figures go to `output_gospl/` (and inline in a notebook); open
`output_gospl/dome.mesh.*.xdmf` and `output_gospl/dome.surface.*.xdmf` together
in ParaView.

## Parameters

- `uw_steps`: Stokes steps in all, also after a restart
- `uw_restart`: a snapshot written by an earlier run, to continue it (same number of ranks)

```bash
python Ex_Surface_Coupling_goSPL.py
mpiexec -n 2 python Ex_Surface_Coupling_goSPL.py
python Ex_Surface_Coupling_goSPL.py -uw_steps 24 -uw_restart output_gospl/dome.snap.h5
```
"""

# %%
import os
import time
import warnings

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import sympy

import underworld3 as uw
from underworld3.coupling.surface import (BoxSurface, HillslopeDiffusion, StickyAir, StreamPower,
                                          SurfaceCoupler, SurfaceProcess, available_backends)

# the coarse Stokes mesh has no multigrid hierarchy, which uw3 points out at every solve
warnings.filterwarnings("ignore", message="Stokes: the velocity block fell back")

for name, (ok, reason) in available_backends().items():
    uw.pprint(f"{name:10s} {'available' if ok else 'missing: ' + reason}")

# %%
params = uw.Params(uw_steps=16, uw_restart="")

elements = (8, 4, 4)        # Stokes mesh: finer stalls the solver without a multigrid hierarchy
sp_resolution = 0.04        # node spacing of the surface-process mesh
every = 2                   # Stokes steps per coupling interval
L, W = 2.0, 1.0             # box length and width
crust_top, air_top = 0.5, 0.75
K, kappa = 0.05, 2.0e-4     # erodibility, hillslope diffusivity
eta_air = 1.0e-2
ROCK, AIR, SEDIMENT = 0, 1, 2
output = "output_gospl"
snapshot = os.path.join(output, "dome.snap.h5")

if uw.mpi.rank == 0:
    os.makedirs(output, exist_ok=True)


def show(fig, name):
    fig.savefig(os.path.join(output, f"{name}.png"), dpi=120)
    if uw.is_notebook():
        plt.show()
    else:
        plt.close(fig)


# %% [markdown]
r"""
## The surface-process model

The initial surface is a gentle swell draining to the box edges (the base
level), with a little roughness to seed the river network. This cell is the
only one that names goSPL.
"""


# %%
def initial_elevation(points):
    x, y = points[:, 0], points[:, 1]
    return (crust_top + 0.01 * (1.0 - (x - 1.0) ** 2 - 4.0 * (y - 0.5) ** 2)
            + 2.0e-3 * np.sin(17.0 * x + 3.0) * np.cos(13.0 * y + 1.0))


surface = SurfaceProcess(
    "gospl",
    BoxSurface((0.0, L, 0.0, W), resolution=sp_resolution, elevation=initial_elevation),
    rivers=StreamPower(K=K, m=0.5, n=1.0),
    hillslope=HillslopeDiffusion(kappa=kappa),
)
coords0, h0 = surface.gather()
uw.pprint(f"{type(surface).__name__}: placement {surface.placement!r}, {len(h0)} nodes")

# %%
tri = mtri.Triangulation(coords0[:, 0], coords0[:, 1])
points, cells = surface.triangulation()

if uw.mpi.rank == 0:
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.6), constrained_layout=True)
    im = ax[0].tripcolor(tri, h0, shading="gouraud", cmap="terrain")
    fig.colorbar(im, ax=ax[0], label="h")
    ax[0].set_title("initial surface")
    ax[1].triplot(points[:, 0], points[:, 1], cells, lw=0.3, color="0.3")
    ax[1].set_title(f"surface-process mesh ({len(cells)} triangles)")
    for a in ax:
        a.set_aspect("equal")
        a.set_xlabel("x")
    ax[0].set_ylabel("y")
    show(fig, "initial_surface")

# %% [markdown]
r"""
## The Stokes model

Rock below the surface, weak light air above it, on a swarm; the buoyant body
is a fixed function of position, so it keeps pushing the dome up while the
surface erodes.
"""

# %%
mesh = uw.meshing.StructuredQuadBox(elementRes=elements, minCoords=(0.0, 0.0, 0.0),
                                    maxCoords=(L, W, air_top))
v = uw.discretisation.MeshVariable("V", mesh, mesh.dim, degree=2)
p = uw.discretisation.MeshVariable("P", mesh, 1, degree=1)

x, y, z = mesh.X
blob = sympy.exp(-((x - 1.0) ** 2 + (y - 0.5) ** 2 + (z - 0.25) ** 2) / 0.12**2)

swarm = uw.swarm.Swarm(mesh)
# TODO(BUG): the default proxy_location="integration_points" gives wrong masks after
# swarm.advection; "cells" does not
material = uw.swarm.IndexSwarmVariable("material", swarm, indices=3, proxy_location="cells")
swarm.populate(fill_param=3)
particles = np.asarray(swarm.coords)
h_at_particles, _ = surface.elevation_at(particles)
material.array[:, 0, 0] = np.where(particles[:, 2] <= h_at_particles, ROCK, AIR)

solid = material.sym[ROCK] + material.sym[SEDIMENT]
stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
stokes.constitutive_model.Parameters.shear_viscosity_0 = solid + eta_air * material.sym[AIR]
stokes.bodyforce = sympy.Matrix([0.0, 0.0, -(solid - blob)])
stokes.add_dirichlet_bc((0.0, None, None), "Left")
stokes.add_dirichlet_bc((0.0, None, None), "Right")
stokes.add_dirichlet_bc((None, 0.0, None), "Front")
stokes.add_dirichlet_bc((None, 0.0, None), "Back")
stokes.add_dirichlet_bc((None, None, 0.0), "Bottom")
stokes.add_dirichlet_bc((None, None, 0.0), "Top")
stokes.tolerance = 1.0e-4


# %%
def show_section(title, name):
    """Particles and velocity in the vertical section y = W/2 (serial: the particles are each rank's own)."""
    if uw.mpi.size > 1:
        return
    xyz = np.asarray(swarm.coords)
    mat = np.asarray(material.array[:, 0, 0])
    near = np.abs(xyz[:, 1] - 0.5 * W) < 0.06
    fig, ax = plt.subplots(figsize=(12, 3.6), constrained_layout=True)
    for index, label, colour in ((AIR, "air", "#bcdcf0"), (ROCK, "rock", "#b08850"), (SEDIMENT, "sediment", "#e0c040")):
        pick = near & (mat == index)
        ax.scatter(xyz[pick, 0], xyz[pick, 2], s=5, c=colour, label=label)
    coords, h = surface.gather()
    xs = np.linspace(0.0, L, 401)
    profile = mtri.LinearTriInterpolator(mtri.Triangulation(coords[:, 0], coords[:, 1]), h)(xs, np.full_like(xs, 0.5 * W))
    ax.plot(xs, profile, "k", lw=1.5, label="surface-process surface")
    gx, gz = np.meshgrid(np.linspace(0.1, L - 0.1, 20), np.linspace(0.05, crust_top - 0.1, 5))
    grid = np.column_stack((gx.ravel(), np.full(gx.size, 0.5 * W), gz.ravel()))
    vel = np.asarray(uw.function.evaluate(v.sym, grid)).reshape(-1, 3)
    if np.abs(vel).max() > 0.0:
        ax.quiver(grid[:, 0], grid[:, 2], vel[:, 0], vel[:, 2], color="k", width=0.002)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("z")
    ax.set_title(title)
    ax.legend(loc="upper right", markerscale=4)
    show(fig, name)


show_section("y = W/2 at the start (buoyant body centred at x = 1, z = 0.25)", "section_start")

# %% [markdown]
r"""
## The coupler, and the output

Every `every` Stokes steps the coupler samples the velocity at the surface
nodes, moves the surface, lets goSPL erode it, and turns rock above the surface
into air (and air below it into sediment). `zero_net_flux=True` removes the
area-mean vertical velocity a coarse Stokes solve leaves.

`mesh.write_timestep` writes the Stokes fields and `coupler.write_timestep`,
with the same name and index, the surface beside them: draped at its elevation,
with its uplift rate, the change the surface processes made and goSPL's own
discharge and erosion rate.
"""

# %%
coupler = SurfaceCoupler(mesh, v, surface, every=every, zero_net_flux=True,
                         feedback=StickyAir(swarm, material, air_index=AIR, sediment_index=SEDIMENT))


def write(index):
    mesh.write_timestep("dome", index, outputPath=output, meshVars=[v, p])
    coupler.write_timestep("dome", index, outputPath=output)


# %% [markdown]
r"""
## Time loop

`model.load_state` puts back everything the run had at the snapshot: the mesh
variables and the swarm, the solvers' histories, the coupler (its clock, its
record and an interval in progress) and goSPL's surface. The objects must be
built as above, in the same order.
"""

# %%
model = uw.get_default_model()
if params.uw_restart:
    model.load_state(params.uw_restart)
    uw.pprint(f"continued from {params.uw_restart}: t = {coupler.time:.3f}, step {coupler.steps}")
else:
    write(0)
first = coupler.steps

surfaces = [(coupler.time, surface.gather()[1])]
start = time.time()
for step in range(first, params.uw_steps):
    stokes.solve(zero_init_guess=(step == 0))
    dt = min(0.5 * float(stokes.estimate_dt()), 5.0)
    swarm.advection(v.sym, dt)
    info = coupler.step(dt)
    if info["coupled"]:
        write(info["step"])
        surfaces.append((info["time"], surface.gather()[1]))
        uw.pprint(f"t = {info['time']:6.3f}: eroded {info['eroded']:.3e}, dV_SP {info['volume_change']:+.3e}, "
                  f"max|dh_SP| {info['max_abs_dh']:.2e}, particles eroded {info['particles_eroded']}")
uw.pprint(f"{params.uw_steps - first} Stokes steps, {len(coupler.history)} coupling intervals in all, "
          f"in {time.time() - start:.0f} s")

# %% [markdown]
r"""
## Checkpoint

The whole coupled model goes into one snapshot file (and a `.bulk` directory
beside it). To continue the run, pass `-uw_restart output_gospl/dome.snap.h5`
and a larger `-uw_steps`; in a notebook, set them in `uw.Params` above and run
all the cells again after restarting the kernel.
"""

# %%
model.save_state(file=snapshot)

# %% [markdown]
r"""
## Results
"""

# %%
t_end, h_end = surfaces[-1]
if uw.mpi.rank == 0:
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.6), constrained_layout=True)
    im = ax[0].tripcolor(tri, h_end, shading="gouraud", cmap="terrain")
    fig.colorbar(im, ax=ax[0], label="h")
    ax[0].set_title(f"surface at t = {t_end:.2f}")
    change = h_end - h0
    lim = np.abs(change).max()
    im = ax[1].tripcolor(tri, change, shading="gouraud", cmap="RdBu_r", vmin=-lim, vmax=lim)
    fig.colorbar(im, ax=ax[1], label="h - h0")
    ax[1].set_title("change: uplift minus erosion")
    for a in ax:
        a.set_aspect("equal")
        a.set_xlabel("x")
    ax[0].set_ylabel("y")
    show(fig, "final_surface")

# %%
# goSPL's discharge on its own mesh; in parallel each rank holds its part, so see it in ParaView instead
if uw.mpi.size == 1:
    discharge = surface.output_fields()["discharge"]
    nodes = surface.node_coordinates()
    fig, ax = plt.subplots(figsize=(6.5, 3.6), constrained_layout=True)
    im = ax.tripcolor(mtri.Triangulation(nodes[:, 0], nodes[:, 1]), np.log10(np.maximum(discharge, 1.0e-12)),
                      cmap="Blues")
    fig.colorbar(im, ax=ax, label="log10 Q")
    ax.set_title("river network: discharge Q (rain 1, so Q is the upstream area)")
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    show(fig, "discharge")

# %%
if uw.mpi.rank == 0:
    line = np.linspace(0.0, L, 301)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.4), constrained_layout=True)
    for t, h in surfaces:
        ax[0].plot(line, mtri.LinearTriInterpolator(tri, h)(line, np.full_like(line, 0.5 * W)), label=f"t = {t:.2f}")
    ax[0].set_xlabel("x")
    ax[0].set_ylabel("h")
    ax[0].set_title("profile along y = W/2")
    ax[0].legend(fontsize=8)

    times = [r["time"] for r in coupler.history]
    eroded = np.array([r["eroded"] for r in coupler.history])
    change = np.array([r["volume_change"] for r in coupler.history])
    residual = np.array([r["residual"] for r in coupler.history])
    ax[1].plot(times, np.cumsum(eroded), "o-", label="eroded (cumulative)")
    ax[1].plot(times, np.cumsum(change), "s-", label="volume change by erosion (cumulative)")
    ax[1].set_xlabel("t")
    ax[1].set_title(f"budget: largest residual {np.abs(residual).max():.1e}")
    ax[1].legend(fontsize=8)
    show(fig, "profiles_budget")

# %%
show_section(f"y = W/2 at t = {coupler.time:.2f}: the eroded dome, rock turned to air", "section_end")
surface.close()
