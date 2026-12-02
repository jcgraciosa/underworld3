# Discretisation

## Mesh

The computational mesh class that provides the spatial discretisation for finite element calculations.

```{eval-rst}
.. autoclass:: underworld3.discretisation.Mesh
   :members:
   :show-inheritance:
```

## MeshTopology

The vertex graph of a mesh (`mesh.topology`): its cells, edges and boundary vertices, and the lumped area and nodal gradient on it.

```{eval-rst}
.. autoclass:: underworld3.discretisation.MeshTopology
   :members:
```

## MeshVariable

The primary class for field data on meshes.

```{eval-rst}
.. autoclass:: underworld3.discretisation.MeshVariable
   :members:
   :show-inheritance:
```

## Checkpointing

### checkpoint_xdmf

```{eval-rst}
.. autofunction:: underworld3.discretisation.checkpoint_xdmf
```
