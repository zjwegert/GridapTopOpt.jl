# Optimisers

In GridapTopOpt we implement optimisation algorithms as [iterators](https://docs.julialang.org/en/v1/manual/interfaces/) that inherit from an abstract type `Optimiser`. A concrete `Optimiser` implementation, say `OptEg`, then implements `iterate(m::OptEg) ↦ (var,state)` and `iterate(m::OptEg,state) ↦ (var,state)`, where `var` and `state` are the available items in the outer loop and internal state of the iterator, respectively. As a result we can iterate over the object `m=OptEg(...)` using `for var in m`. The benefit of this implementation is that the internals of the optimisation method can be hidden in the source code while the explicit `for` loop is still visible to the user. The body of the loop can then be used for auxiliary operations such as writing the optimiser history and other files.

The below describes the implemented optimisers along with the `OptimiserHistory` type. Custom optimisers can be implemented by creating types that inherit from `Optimiser` and extending the interfaces in [Custom optimiser](@ref).

## Lagrangian & Augmented Lagrangian method
```@autodocs
Modules = [GridapTopOpt]
Pages = ["Optimisers/AugmentedLagrangian.jl"]
```

## Hilbertian projection method
```@autodocs
Modules = [GridapTopOpt]
Pages = ["Optimisers/HilbertianProjection.jl"]
```

```@autodocs
Modules = [GridapTopOpt]
Pages = ["Optimisers/OrthogonalisationMaps.jl"]
```

## Null space method
The null space method follows the gradient flow ``\dot{x} = -\alpha_J\xi_J(x) - \alpha_C\xi_C(x)`` where ``\xi_J`` is a
null space step that decreases the objective without increasing the (active) constraints, and ``\xi_C`` is a
Gauss-Newton step that removes constraint violation. Equality and inequality constraints are supported.
`NullSpace` is used with level-set methods in the same way as the other optimisers (the constraints are specified
using the keyword `constraint_types`), while `EuclideanNullSpace` and `nullspace_solve` solve finite
dimensional problems in ``\mathbb{R}^n``.

The steps ``\xi_J`` and ``\xi_C`` are computed from the Gram matrix of the (regularised) constraint gradients using
only sparse matrix-vector products and dot products. No dense matrix with one column per degree of freedom is
formed, so the method can be used in parallel.

```julia
# Level-set method with an inequality constraint
optimiser = NullSpace(pcfs,ls_evo,vel_ext,φh;constraint_types=[:inequality],constraint_names=[:Vol])
for (it,uh,φh) in optimiser
  ...
end

# Finite dimensional problem: min x₁² + (x₂+3)² s.t. -x₁² + x₂ ≤ 0 and -x₁ - x₂ - 2 ≤ 0
res = nullspace_solve(x -> x[1]^2 + (x[2]+3)^2, [1.0,1.0];
  H = x -> [-x[1]^2 + x[2], -x[1] - x[2] - 2])

# Bound constraints are also supported (and scale to a large number of variables)
res = nullspace_solve(x -> 0.5*sum(abs2,x .- [2.0,-1.0,0.3]), [0.5,0.5,0.5]; lb = 0.0, ub = 1.0)
```

An example of density-based topology optimisation with `EuclideanNullSpace` and bounds on the design variables
is provided in `scripts/Examples/Density/ElectromagneticScatteringNullSpace.jl`.

```@autodocs
Modules = [GridapTopOpt]
Pages = ["Optimisers/NullSpace.jl"]
```

## Optimiser history
```@docs
GridapTopOpt.OptimiserHistory
GridapTopOpt.OptimiserHistorySlice
```

## Custom optimiser
```@docs
GridapTopOpt.Optimiser
GridapTopOpt.iterate(::GridapTopOpt.Optimiser)
GridapTopOpt.iterate(::GridapTopOpt.Optimiser,state)
GridapTopOpt.get_history(::GridapTopOpt.Optimiser)
GridapTopOpt.converged(::GridapTopOpt.Optimiser)
```