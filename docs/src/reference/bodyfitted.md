# Body-fitted methods

!!! warning "Experimental"
    Body-fitted level-set topology optimisation in `GridapTopOpt.jl` is **experimental**.
    The API, expected collection keys, and internal interfaces may change in future releases.
    In addition:
    - **No automatic differentiation:** analytic shape derivatives must be provided for the objective and all constraints.
    - **Vector velocity:** [`BodyFittedInteriorPenaltyEvolver`](@ref) advects the level-set function using a vector velocity field ``\boldsymbol{\beta}_h \in V_\beta`` normalised in the Hilbertian norm induced by [`BodyFittedVelocityExtension`](@ref).
    - **Serial remeshing only:** `GridapMmg.remesh_levelset` is currently bound only for serial `DiscreteModel`s.

## Overview and installation

Rather than keeping a fixed background mesh (as in [Embedded](@ref)), the body-fitted workflow remeshes the ambient `DiscreteModel` at each optimisation step via a collection inheriting from [`AbstractBodyFittedCollection`](@ref). Both the physics spaces and the level-set, velocity, and regularisation spaces are rebuilt on the updated body-fitted mesh, while [`BodyFittedVelocityExtension`](@ref) rebuilds its inner-product matrix lazily only on accepted steps and [`MmgCollection`](@ref) supports snapshot/rollback during line search.

```julia
pkg> add https://github.com/gridap/GridapMmg.jl
```

```julia
using Gridap, GridapTopOpt, GridapMmg
```

## Sign convention

In [`BodyFittedPDEConstrainedFunctionals`](@ref), `analytic_dJ(w, uh, φh)` and `analytic_dC[i](w, uh, φh)` must return a `DomainContribution` representing the **negated** Hadamard shape derivative ``-F'(\Omega)(\boldsymbol{w})`` for ``\boldsymbol{w} \in V_\beta``, matching the convention used by [`VelocityExtension`](@ref) and [`PDEConstrainedFunctionals`](@ref). For example, for thermal compliance ``J(\Omega) = \int_{\Omega_{\mathrm{in}}} \kappa \nabla u \cdot \nabla u \,\mathrm{d}\Omega`` and volume constraint ``\mathrm{Vol}(\Omega) = |\Omega_{\mathrm{in}}|/|D| - v_f`` with outward unit normal ``\boldsymbol{n}_\Gamma = \mathrm{get\_normal\_vector}(\Gamma)^+``:

```julia
J(u, φ) = ∫(κ * (∇(u) ⋅ ∇(u)))msh_data.dΩ_in
dJ(w, u, φ) = ∫(κ * (∇(u).plus ⋅ ∇(u).plus) * (mean(w) ⋅ msh_data.n_Γ))msh_data.dΓ
Vol(u, φ) = ∫(1 / vol_D)msh_data.dΩ_in - ∫(vf / vol_D)msh_data.dM
dVol(w, u, φ) = ∫((-1 / vol_D) * (mean(w) ⋅ msh_data.n_Γ))msh_data.dΓ
```

## Collections

```@autodocs
Modules = [GridapTopOpt]
Pages = ["BodyFitted/BodyFittedCollections.jl"]
```

## State map and PDE-constrained functionals

```@autodocs
Modules = [GridapTopOpt]
Pages = ["BodyFitted/BodyFittedPDEConstrainedFunctionals.jl"]
```

## Velocity extension

```@autodocs
Modules = [GridapTopOpt]
Pages = ["BodyFitted/BodyFittedVelocityExtension.jl"]
```

## Level-set evolution and reinitialisation

```@autodocs
Modules = [GridapTopOpt]
Pages = ["BodyFitted/BodyFittedEvolution.jl"]
```

## Examples

Complete serial driver scripts are provided in `scripts/Examples/BodyFitted/`:
- `scripts/Examples/BodyFitted/elastic_compliance_HPM.jl` — 2D cantilever minimum elastic compliance.
- `scripts/Examples/BodyFitted/thermal_compliance_HPM.jl` — 2D heat conduction (minimum thermal compliance).
