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
# Surface Processes on a 2-D Model

**PHYSICS:** surface processes, Stokes flow
**DIFFICULTY:** intermediate
**RUNTIME:** under a minute on a laptop

## Description

The dome of `Ex_Surface_Coupling_Box.py` in a vertical section $(x, z)$: a
buoyant body held at depth under a crust pushes up the top of a 2-D Stokes
box, and a surface-process code erodes the rising dome.

Surface-process codes run on two-dimensional surfaces, so the 2-D model is
coupled to a **strip**, a narrow box $x_0 \le x \le x_1$, $0 \le y \le w$,
whose elevation depends on $x$ alone:

```python
surface = SurfaceProcess(backend, StripSurface((0.0, L), resolution, elevation=f), ...)
```

The strip moves with $(v_x, 0, v_z)$, its base level is its two ends, its long
sides are closed, and the Stokes model receives it averaged across its width.

Every coupling interval the Stokes fields and the surface are written side by
side: `mesh.write_timestep(name, index, ...)` and then
`coupler.write_timestep(name, index, ...)` with the same name and index. Open
`output_strip/dome2d.mesh.*.xdmf` and `output_strip/dome2d.surface.*.xdmf`
together in ParaView: the surface is drawn as a ribbon along the top of the
section, its width out of the plane.

## Parameters

- `uw_backend`: `quagmire3`, `fastscape`, `gospl` or `landlab`
- `uw_quick`: a coarse two-interval run, to check that everything works

```bash
python Ex_Surface_Coupling_2D.py -uw_backend fastscape
mpiexec -n 2 python Ex_Surface_Coupling_2D.py
```
"""

# %%
import os

import numpy as np
import sympy

import underworld3 as uw
from underworld3.coupling.surface import (HillslopeDiffusion, StickyAir, StreamPower, StripSurface,
                                          SurfaceCoupler, SurfaceProcess)

# %%
BACKEND = "quagmire3"      # "quagmire3", "fastscape", "gospl" or "landlab"
QUICK = False

params = uw.Params(uw_backend=BACKEND, uw_quick=QUICK)
if params.uw_quick:
    cell_size, sp_resolution, n_steps = 0.1, 0.05, 4
else:
    cell_size, sp_resolution, n_steps = 0.04, 0.02, 20

L = 2.0                    # length of the section
crust_top = 0.5
air_top = 0.75
every = 2                  # Stokes steps per coupling interval
K = 0.05                   # erodibility
kappa = 2.0e-4             # hillslope diffusivity
eta_air = 1.0e-2
ROCK, AIR, SEDIMENT = 0, 1, 2
output = "output_strip"

# %% [markdown]
r"""
## The surface-process model

A gentle swell that drains to both ends, with a small roughness along $x$.
"""


# %%
def initial_elevation(x):
    return crust_top + 0.01 * (1.0 - (x - 1.0) ** 2) + 2.0e-3 * np.sin(17.0 * x + 3.0)


surface = SurfaceProcess(params.uw_backend, StripSurface((0.0, L), sp_resolution, elevation=initial_elevation),
                         rivers=StreamPower(K=K, m=0.5, n=1.0), hillslope=HillslopeDiffusion(kappa=kappa))

# %% [markdown]
r"""
## The Stokes model

Crust under sticky air, materials on a swarm; the box has free-slip walls.
"""

# %%
mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(L, air_top), cellSize=cell_size)
v = uw.discretisation.MeshVariable("V", mesh, mesh.dim, degree=2)
p = uw.discretisation.MeshVariable("P", mesh, 1, degree=1)

x, z = mesh.X
blob = sympy.exp(-((x - 1.0) ** 2 + (z - 0.25) ** 2) / 0.12**2)

swarm = uw.swarm.Swarm(mesh)
# TODO(BUG): the default proxy_location="integration_points" gives wrong masks after
# swarm.advection; "cells" does not
material = uw.swarm.IndexSwarmVariable("material", swarm, indices=3, proxy_location="cells")
swarm.populate(fill_param=3)
points = np.asarray(swarm.coords)
material.array[:, 0, 0] = np.where(points[:, 1] <= initial_elevation(points[:, 0]), ROCK, AIR)

solid = material.sym[ROCK] + material.sym[SEDIMENT]
stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
stokes.constitutive_model.Parameters.shear_viscosity_0 = solid + eta_air * material.sym[AIR]
stokes.bodyforce = sympy.Matrix([0.0, -(solid - blob)])
stokes.add_dirichlet_bc((0.0, None), "Left")
stokes.add_dirichlet_bc((0.0, None), "Right")
stokes.add_dirichlet_bc((None, 0.0), "Bottom")
stokes.add_dirichlet_bc((None, 0.0), "Top")
stokes.tolerance = 1.0e-4

# %% [markdown]
r"""
## The coupler, and the output

The strip is written beside the Stokes fields at the start and after every
interval, with the same name and index.
"""

# %%
coupler = SurfaceCoupler(mesh, v, surface, every=every, zero_net_flux=True,
                         feedback=StickyAir(swarm, material, air_index=AIR, sediment_index=SEDIMENT))
if uw.mpi.rank == 0:
    os.makedirs(output, exist_ok=True)


def write(index):
    mesh.write_timestep("dome2d", index, outputPath=output, meshVars=[v, p])
    coupler.write_timestep("dome2d", index, outputPath=output)


uw.pprint(f"backend {params.uw_backend} ({surface.placement}), {n_steps} steps")

# %%
for step in range(n_steps):
    stokes.solve(zero_init_guess=(step == 0))
    if step == 0:
        write(0)
    dt = min(0.5 * float(stokes.estimate_dt()), 5.0)
    swarm.advection(v.sym, dt)
    info = coupler.step(dt)
    if info["coupled"]:
        write(info["step"])
        uw.pprint(f"step {info['step']}, t = {info['time']:.3f}: eroded {info['eroded']:.3e}, "
                  f"deposited {info['deposited']:.3e}, particles eroded/deposited "
                  f"{info['particles_eroded']}/{info['particles_deposited']}")

# %% [markdown]
r"""
## Results

The profile the Stokes model receives, along the section.
"""

# %%
profile_x = np.linspace(0.0, L, 11)
probe = np.column_stack((profile_x, np.zeros_like(profile_x))) if uw.mpi.rank == 0 else np.zeros((0, 2))
h, _ = coupler.surface_height(probe)
uw.pprint("x:", np.round(profile_x, 2))
uw.pprint("h:", np.round(h, 4))
surface.close()
