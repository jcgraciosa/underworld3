# Surface-Process Examples

Landscape evolution coupled to an underworld3 tectonic model through
`underworld3.coupling.lem`. The landscape evolution model (LEM), its
surface and processes, is described once, and the code that runs it is
chosen by name:

```python
from underworld3.coupling.lem import (LEM, FluvialProcess, HillslopeDiffusion, LEMBox,
                                      LEMCoupler, StickyAir)

lem = LEM.create("quagmire3", LEMBox((0.0, 2.0, 0.0, 1.0), resolution=0.03),
                 rivers=FluvialProcess(K=0.05), hillslope=HillslopeDiffusion(kappa=2.0e-4))
coupler = LEMCoupler(mesh, v, lem, feedback=StickyAir(swarm, material, air_index=1,
                                                      sediment_index=2))
for step in range(n_steps):
    stokes.solve()
    swarm.advection(v.sym, dt)
    coupler.step(dt)          # on every rank, after every Stokes step
```

| Example | What it shows |
|---|---|
| `Ex_Surface_Coupling_Box.py` | A buoyant body lifts the top of a 3-D Stokes box; the dome is eroded by stream power and hillslope creep. Sticky-air feedback by default, ALE with `-uw_feedback ale`. Prints the budget of every coupling interval. |
| `Ex_Surface_Coupling_2D.py` | The same dome in a 2-D section $(x, z)$, coupled to a strip. Writes the Stokes fields and the surface side by side after every interval. |
| `Ex_Surface_Coupling_goSPL.py` | The 3-D dome with goSPL, with figures of the surface, the river network and a section, ParaView output and a checkpoint to restart from (`-uw_restart`). |

## Backends

| Name | Code | Runs | Notes |
|---|---|---|---|
| `quagmire3` | quagmire3 (Quagmire flow routing on underworld3) | partitioned over the ranks | `pip install --no-deps` a clone of github.com/NengLu/uwsp (the package is in `src/`) |
| `fastscape` | fastscapelib | serial, on rank 0 or in another Python (`placement="remote"`) | `pip install fastscapelib`; no deposition (`FluvialProcess(G=0)`) |
| `gospl` | goSPL | partitioned over the ranks | the goSPL fork with the coupling patches: branch `uw3-coupling` of github.com/jcgraciosa/gospl, built as its `UW3_COUPLING.md` says |
| `landlab` | Landlab | serial, on rank 0 or in another Python | `pip install landlab`; a raster with D8 routing, base level on the edges or the ends; deposition with `FluvialProcess(G > 0)` |

`underworld3.coupling.lem.available_backends()` says which are installed;
asking for one that is not raises an error that lists them all.

Each backend builds a surface mesh of its own, at the surface's `resolution`.
quagmire3 can instead run on the top of the tectonic mesh, so that its nodes are
the mesh's top vertices, on the same ranks; with `ALE` the top then stays on the
surface node for node:

```python
lem = LEM.create("quagmire3", LEMBox((0.0, 2.0, 0.0, 1.0), resolution=0.1),
                 rivers=FluvialProcess(K=0.05), mesh=mesh.extract_surface("Top"))
coupler = LEMCoupler(mesh, v, lem, feedback=ALE())
```

Every rank must hold part of the top: quagmire3 cannot yet run where a rank holds none of it.

## Time steps

By default the LEM runs after every tectonic step, over that step, with all
the uplift first. Shorter LEM steps alternate uplift and erosion, and cover the
step exactly:

```python
coupler = LEMCoupler(mesh, v, lem, feedback=..., lem_dt=uw.quantity(1, "kyr"))   # or lem_steps=10
```

Each LEM step moves the surface with the step's velocity, then runs the
processes. `every=n` couples every `n` tectonic steps instead, with their mean
velocity, for an LEM that costs more than the Stokes solve.

## 2-D models

Surface-process codes run on two-dimensional surfaces, so a 2-D model
$(x, z)$ couples to a strip, a narrow box whose elevation depends on $x$ alone:

```python
lem = LEM.create("quagmire3", LEMStrip((0.0, L), resolution=0.02, elevation=lambda x: h0(x)), ...)
coupler = LEMCoupler(mesh2d, v, lem, feedback=StickyAir(...))
```

The strip moves with $(v_x, 0, v_z)$. Its base level is its two ends
(`base_level="ends"`, which a `LEMBox` also takes) and its long sides are
closed. The 2-D model receives the strip averaged across its width, as
underworld2 coupled Badlands. Every backend and every feedback works this way.

## Output and restarts

`coupler.write_timestep(name, index, outputPath)`, called with the arguments
given to `mesh.write_timestep`, writes `name.lem.<index>.h5` and `.xdmf`:
the surface draped at its elevation, with the elevation, the mean velocity and
uplift rate of the last interval, the change the surface processes made over
that interval and since the start, the base-level nodes and nodal areas, and
what the backend records (its discharge, and erosion and deposition rates where
it has them). Open it in ParaView beside the mesh's own files; with reference
quantities it is in the same units.

The format is the same for every backend. `LEMOutput(name, outputPath)` reads
it back in Python, and quagmire3's `analysis.LEMRun` puts it on a Quagmire for
river profiles, χ and k_sn maps, basins and sediment budgets:

```python
from underworld3.coupling.lem import LEMOutput
step = LEMOutput("dome", "output").read(10)    # step.nodes, step.elevation, step.fields, step.time

from quagmire3 import analysis
run = analysis.LEMRun("dome", outputPath="output")
network = analysis.RiverNetwork(run.load(10), area_threshold=1.0e-2)
```

`model.save_state(file=...)` saves the coupler and its LEM with the
rest of the model, and `model.load_state(...)` in a new run, after building the
same objects in the same order, carries on as if the run had not stopped.
quagmire3 and goSPL can be restarted; an ALE run cannot yet.

## Running

```bash
python Ex_Surface_Coupling_Box.py                          # quagmire3, sticky air, a few minutes
python Ex_Surface_Coupling_Box.py -uw_quick                # coarse two-step check, seconds
python Ex_Surface_Coupling_Box.py -uw_backend fastscape -uw_placement remote
mpiexec -n 4 python Ex_Surface_Coupling_Box.py -uw_feedback ale
python Ex_Surface_Coupling_2D.py -uw_backend gospl          # output in output_strip/
mpiexec -n 2 python Ex_Surface_Coupling_goSPL.py           # figures and output in output_gospl/
```

In a notebook, edit `BACKEND`, `PLACEMENT`, `FEEDBACK` and `QUICK` at the top
of the script instead.
