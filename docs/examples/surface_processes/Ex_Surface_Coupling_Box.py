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
# Surface Processes on a Rising Dome

**PHYSICS:** surface processes, Stokes flow
**DIFFICULTY:** intermediate
**RUNTIME:** a few minutes on a laptop (`-uw_quick` runs in under a minute)

## Description

A buoyant body held at depth under a crust pushes up the top of a 3-D Stokes
box. A surface-process code erodes the rising dome with stream power and
hillslope creep, and the eroded surface is passed back to the Stokes model.

The surface-process code is chosen by name. The surface and its processes are
described once,

```python
surface = SurfaceProcess(backend, BoxSurface(...), rivers=StreamPower(...),
                         hillslope=HillslopeDiffusion(...))
```

and the same description runs with `quagmire3`, `fastscape`, `gospl` or `landlab`:
only the name changes. Each code keeps the topography on its own mesh of the
surface, which can be finer than the Stokes mesh.

`SurfaceCoupler` runs one coupling interval every `every` Stokes steps:

1. the Stokes velocity is sampled at the surface nodes and averaged over the interval;
2. the surface is advected horizontally and lifted by the vertical velocity;
3. the surface-process code erodes it, which changes it by $\Delta h_{SP}$;
4. the Stokes model receives the new surface.

## Key Concepts

- **`SurfaceProcess`**: a backend-neutral surface-process model; the rivers
  follow $E = K P^d Q^m S^n$ and the hillslopes $\partial_t h = \kappa \nabla^2 h$.
- **Sticky air** (default feedback): rock above the surface becomes air and air
  below it becomes sediment, on the particles of a swarm; the mesh does not move.
- **ALE** (`-uw_feedback ale`): the top of the mesh is moved onto the surface
  and the nodes below it are stretched; the top of the Stokes box is open.
- **Placement**: quagmire3 and goSPL are partitioned over the ranks of the Stokes
  model; fastscape and landlab are serial and run on rank 0 (`root`) or in a
  Python process of their own (`remote`).

## Parameters

- `uw_backend`: `quagmire3`, `fastscape`, `gospl` or `landlab`
- `uw_placement`: `root` or `remote`, for the serial codes
- `uw_feedback`: `sticky_air` or `ale`
- `uw_quick`: a coarse two-step run, to check that everything works

```bash
python Ex_Surface_Coupling_Box.py -uw_backend fastscape -uw_quick
mpiexec -n 4 python Ex_Surface_Coupling_Box.py -uw_feedback ale
```
"""

# %%
import numpy as np
import sympy

import underworld3 as uw
from underworld3.coupling.surface import (ALE, BoxSurface, HillslopeDiffusion, StickyAir,
                                          StreamPower, SurfaceCoupler, SurfaceProcess)

# %% [markdown]
r"""
## Parameters

Units are non-dimensional: the rock has density and viscosity 1, and gravity is 1.
"""

# %%
BACKEND = "quagmire3"      # "quagmire3", "fastscape", "gospl" or "landlab"
PLACEMENT = "root"         # fastscape, landlab: on rank 0 ("root") or in their own Python ("remote")
FEEDBACK = "sticky_air"    # or "ale"
QUICK = False

params = uw.Params(
    uw_backend=BACKEND,
    uw_placement=PLACEMENT,
    uw_feedback=FEEDBACK,
    uw_quick=QUICK,
)
if params.uw_feedback not in ("sticky_air", "ale"):
    raise ValueError(f"uw_feedback must be 'sticky_air' or 'ale', got {params.uw_feedback!r}")
sticky_air = params.uw_feedback == "sticky_air"

if params.uw_quick:
    elements, sp_resolution, n_steps = (8, 4, 4), 0.1, 2
else:
    elements, sp_resolution, n_steps = (16, 8, 8), 0.03, 10

L, W = 2.0, 1.0            # box length (x) and width (y)
crust_top = 0.5            # top of the rock
air_top = 0.75             # top of the sticky air
every = 2                  # Stokes steps per coupling interval

K = 0.05                   # erodibility
kappa = 2.0e-4             # hillslope diffusivity
eta_air = 1.0e-2           # sticky air: weak, but not so weak that the Stokes solve suffers
ROCK, AIR, SEDIMENT = 0, 1, 2

# %% [markdown]
r"""
## The surface-process model

The initial surface is a gentle swell that drains to the edges of the box,
which are the base level, with a small roughness to seed the drainage network.
`G = 0` (no deposition by the rivers) keeps the description valid for every
backend: fastscapelib has no deposition.
"""


# %%
def initial_elevation(points):
    x, y = points[:, 0], points[:, 1]
    return (crust_top + 0.01 * (1.0 - (x - 1.0) ** 2 - 4.0 * (y - 0.5) ** 2)
            + 2.0e-3 * np.sin(17.0 * x + 3.0) * np.cos(13.0 * y + 1.0))


# quagmire3 and goSPL are partitioned over the ranks and have no placement to choose
options = {"placement": params.uw_placement} if params.uw_backend in ("fastscape", "landlab") else {}

surface = SurfaceProcess(
    params.uw_backend,
    BoxSurface((0.0, L, 0.0, W), resolution=sp_resolution, elevation=initial_elevation),
    rivers=StreamPower(K=K, m=0.5, n=1.0),
    hillslope=HillslopeDiffusion(kappa=kappa),
    **options,
)

# %% [markdown]
r"""
## The Stokes model

With sticky air the box holds the crust and a layer of weak, light air above
it, and the materials are carried by a swarm. With ALE the box holds only the
crust, on a tetrahedral mesh, and its top is the surface.

The buoyant body is a fixed function of position, so it keeps pushing the
dome up while the surface erodes.
"""

# %%
# No refinement hierarchy: geometric multigrid on a 4 x 2 x 2 coarse level stalled on the
# sticky-air viscosity jump (50 min for one solve instead of 8 s)
if sticky_air:
    mesh = uw.meshing.StructuredQuadBox(elementRes=elements, minCoords=(0.0, 0.0, 0.0),
                                        maxCoords=(L, W, air_top))
else:
    # TODO(BUG): a second deform of a hexahedral mesh can hang on 2+ ranks: each rank decides alone
    # whether its warped cells need DMLocatePoints, which is collective. Issue not filed yet.
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0, 0.0), maxCoords=(L, W, crust_top),
                                             cellSize=W / elements[1])
v = uw.discretisation.MeshVariable("V", mesh, mesh.dim, degree=2)
p = uw.discretisation.MeshVariable("P", mesh, 1, degree=1)

x, y, z = mesh.X
blob = sympy.exp(-((x - 1.0) ** 2 + (y - 0.5) ** 2 + (z - 0.25) ** 2) / 0.12**2)

if sticky_air:
    swarm = uw.swarm.Swarm(mesh)
    # TODO(BUG): the default proxy_location="integration_points" gives wrong masks after
    # swarm.advection (the Stokes solution changes after a step of 1e-6); "cells" does not
    material = uw.swarm.IndexSwarmVariable("material", swarm, indices=3, proxy_location="cells")
    swarm.populate(fill_param=3)
    # rock below the surface-process model's own surface, so that the first feedback changes nothing
    points = np.asarray(swarm.coords)
    h, _ = surface.elevation_at(points)
    material.array[:, 0, 0] = np.where(points[:, 2] <= h, ROCK, AIR)

    solid = material.sym[ROCK] + material.sym[SEDIMENT]
    density = solid - blob
    viscosity = solid + eta_air * material.sym[AIR]
else:
    density = 1.0 - blob
    viscosity = 1.0

stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
stokes.constitutive_model.Parameters.shear_viscosity_0 = viscosity
stokes.bodyforce = sympy.Matrix([0.0, 0.0, -density])
stokes.add_dirichlet_bc((0.0, None, None), "Left")
stokes.add_dirichlet_bc((0.0, None, None), "Right")
stokes.add_dirichlet_bc((None, 0.0, None), "Front")
stokes.add_dirichlet_bc((None, 0.0, None), "Back")
stokes.add_dirichlet_bc((None, None, 0.0), "Bottom")
if sticky_air:
    stokes.add_dirichlet_bc((None, None, 0.0), "Top")
stokes.tolerance = 1.0e-4

# sticky air drifts at large steps; an open top is stable only for steps shorter than its
# viscous relaxation time eta / (rho g H) = 2 (the "drunken sailor", Kaus et al. 2010)
dt_max = 5.0 if sticky_air else 1.0

# %% [markdown]
r"""
## The coupler

`zero_net_flux=True` removes the area-mean vertical velocity at the surface
nodes. A material surface over a closed, incompressible interior has no net
flux, but a coarse Stokes solution has some, which would lift or sink the
whole surface.
"""

# %%
if sticky_air:
    feedback = StickyAir(swarm, material, air_index=AIR, sediment_index=SEDIMENT)
else:
    feedback = ALE()

coupler = SurfaceCoupler(mesh, v, surface, feedback=feedback, every=every, zero_net_flux=True)

uw.pprint(f"backend {params.uw_backend} ({surface.placement}), feedback {params.uw_feedback}, "
          f"{n_steps} steps")

# %% [markdown]
r"""
## Time loop

`coupler.step(dt)` is called on every rank after every Stokes step. At the end
of an interval it returns the interval's budget: the volumes eroded and
deposited, $\Delta V_{SP} = \int \Delta h_{SP}\, dA$, and what the feedback did.
"""

# %%
for step in range(n_steps):
    stokes.solve(zero_init_guess=(step == 0))
    dt = min(0.5 * float(stokes.estimate_dt()), dt_max)
    if sticky_air:
        swarm.advection(v.sym, dt)
    info = coupler.step(dt)
    if info["coupled"]:
        line = (f"step {info['step']}, t = {info['time']:.3f}: eroded {info['eroded']:.3e}, "
                f"deposited {info['deposited']:.3e}, dV_SP {info['volume_change']:+.3e}, "
                f"max|dh_SP| {info['max_abs_dh']:.2e}")
        if sticky_air:
            line += f", particles eroded/deposited {info['particles_eroded']}/{info['particles_deposited']}"
        uw.pprint(line)

# %% [markdown]
r"""
## Results
"""

# %%
_, h = surface.gather()
uw.pprint(f"after t = {coupler.time:.3f}: surface from {h.min():.4f} to {h.max():.4f}, "
          f"total eroded = {sum(r['eroded'] for r in coupler.history):.4e}, "
          f"dV_SP = {sum(r['volume_change'] for r in coupler.history):+.4e}")
