"""
    ElasticitySolver(space::FESpace; rtol=1.e-12, maxits=200)

CG + GAMG solver (PETSc) for linear elasticity, with the rigid body modes of `space` as
near null space. Works for serial and distributed matrices.

Thin wrapper around `GridapSolvers.PETScElasticitySolver`, keeping GridapTopOpt's
defaults (`rtol=1.e-12`, `maxits=200`); other tolerances are GridapSolvers' defaults.
"""
function ElasticitySolver(space::FESpace; rtol=1.e-12, maxits=200)
  PETScElasticitySolver(space; rtol, maxiter=maxits)
end
