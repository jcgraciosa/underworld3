# Surface-Process Examples

Landscape evolution coupled to an underworld3 tectonic model through
`underworld3.coupling.surface`. The surface and its processes are described
once, and the surface-process code that runs them is chosen by name:

```python
from underworld3.coupling.surface import (BoxSurface, HillslopeDiffusion, StreamPower,
                                          SurfaceCoupler, SurfaceProcess, StickyAir)

surface = SurfaceProcess("uwsp", BoxSurface((0.0, 2.0, 0.0, 1.0), resolution=0.03),
                         rivers=StreamPower(K=0.05), hillslope=HillslopeDiffusion(kappa=2.0e-4))
coupler = SurfaceCoupler(mesh, v, surface, feedback=StickyAir(swarm, material, air_index=1,
                                                              sediment_index=2))
for step in range(n_steps):
    stokes.solve()
    swarm.advection(v.sym, dt)
    coupler.step(dt)          # on every rank, after every Stokes step
```

| Example | What it shows |
|---|---|
| `Ex_Surface_Coupling_Box.py` | A buoyant body lifts the top of a 3-D Stokes box; the dome is eroded by stream power and hillslope creep. Sticky-air feedback by default, ALE with `-uw_feedback ale`. Prints the budget of every coupling interval. |

## Backends

| Name | Code | Runs | Notes |
|---|---|---|---|
| `uwsp` | uwsp (Quagmire flow routing on underworld3) | partitioned over the ranks | put the uwsp repository on `PYTHONPATH` |
| `fastscape` | fastscapelib | serial, on rank 0 or in another Python (`placement="remote"`) | `pip install fastscapelib`; no deposition (`StreamPower(G=0)`) |
| `gospl` | goSPL | partitioned over the ranks | |
| `landlab` | Landlab | serial, on rank 0 or in another Python | `pip install landlab`; a raster with D8 routing, base level on the edges; deposition with `StreamPower(G > 0)` |

`underworld3.coupling.surface.available_backends()` says which are installed;
asking for one that is not raises an error that lists them all.

## Running

```bash
python Ex_Surface_Coupling_Box.py                          # uwsp, sticky air, a few minutes
python Ex_Surface_Coupling_Box.py -uw_quick                # coarse two-step check, seconds
python Ex_Surface_Coupling_Box.py -uw_backend fastscape -uw_placement remote
mpiexec -n 4 python Ex_Surface_Coupling_Box.py -uw_feedback ale
```

In a notebook, edit `BACKEND`, `PLACEMENT`, `FEEDBACK` and `QUICK` at the top
of the script instead.
