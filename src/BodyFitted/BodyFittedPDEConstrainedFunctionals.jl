##########################
### BodyFittedStateMap ###
##########################

"""
    mutable struct BodyFittedStateMap{C<:AbstractBodyFittedCollection}

Lightweight wrapper around a forward solver `solve_state(collection) -> uh` on a
body-fitted mesh collection, storing the most recently computed state `uh`
(or a tuple of states, e.g. `(uh, ph)` when an analytic shape derivative also
needs an adjoint solution).
"""
mutable struct BodyFittedStateMap{C<:AbstractBodyFittedCollection}
  const solve_state :: Function
  const collection  :: C
  uh

  function BodyFittedStateMap(solve_state::Function,collection::C) where {C<:AbstractBodyFittedCollection}
    return new{C}(solve_state,collection)
  end
end

function forward_solve!(m::BodyFittedStateMap,φh=nothing)
  m.uh = m.solve_state(m.collection)
  return m.uh
end

(m::BodyFittedStateMap)(φh=nothing) = forward_solve!(m,φh)

function get_state(m::BodyFittedStateMap)
  @assert isdefined(m,:uh) "You must evaluate the state map before calling get_state."
  return m.uh
end

###########################################
### BodyFittedPDEConstrainedFunctionals ###
###########################################

"""
    struct BodyFittedPDEConstrainedFunctionals{N} <: AbstractPDEConstrainedFunctionals{N}

Objective, constraints, and analytic shape derivatives on a changing
body-fitted mesh collection (without automatic differentiation).

Unlike [`EmbeddedPDEConstrainedFunctionals`](@ref), this type:
- does **not** call `update_collection!` (remeshing is orchestrated by
  [`BodyFittedLevelSetEvolution`](@ref)),
- allocates derivative vectors freshly on the current derivative space
  `getproperty(state_map.collection, deriv_space_key)` (default `:V_β`), and
- invokes `state_map(φh)` directly rather than `rrule` on a cached
  `FEStateMap`, avoiding redundant matrix assembly and adjoint factorisation on
  every remeshed iteration.

# Arguments
- `objective`: `J(uh, φh)` returning a `DomainContribution`.
- `constraints`: Vector or tuple of `Cᵢ(uh, φh)` functions returning a
  `DomainContribution` (may be omitted for unconstrained problems).
- `state_map::BodyFittedStateMap`: Wrapper holding the solver `solve_state` and
  most recently computed state `uh` on the body-fitted mesh collection.
- `analytic_dJ`: Function `dJ(w, uh, φh)` returning a `DomainContribution` for
  the **negated** shape derivative ``-J'(\\Omega)(\\boldsymbol{w})`` (matching
  the convention of [`VelocityExtension`](@ref) and
  [`PDEConstrainedFunctionals`](@ref)).
- `analytic_dC`: Vector or tuple of functions `dCᵢ(w, uh, φh)` for
  ``-C_i'(\\Omega)(\\boldsymbol{w})``.
- `deriv_space_key::Symbol = :V_β`: Key in `state_map.collection` for the
  derivative / velocity test space.
"""
struct BodyFittedPDEConstrainedFunctionals{N,C<:AbstractBodyFittedCollection} <: AbstractPDEConstrainedFunctionals{N}
  J               :: Function
  C               :: Vector{Function}
  analytic_dJ     :: Function
  analytic_dC     :: Vector{Function}
  state_map       :: BodyFittedStateMap{C}
  deriv_space_key :: Symbol

  function BodyFittedPDEConstrainedFunctionals(
    objective::Function,
    constraints::Union{AbstractVector,Tuple},
    state_map::BodyFittedStateMap{C};
    analytic_dJ::Function,
    analytic_dC::Union{AbstractVector,Tuple}=Function[],
    deriv_space_key::Symbol=:V_β
  ) where {C<:AbstractBodyFittedCollection}
    C_vec = Function[constraints...]
    dC_vec = Function[analytic_dC...]
    @check length(C_vec) == length(dC_vec) """
      Expected one analytic derivative per constraint: got $(length(C_vec)) constraints
      and $(length(dC_vec)) entries in analytic_dC.
    """
    N = length(C_vec)
    return new{N,C}(objective,C_vec,analytic_dJ,dC_vec,state_map,deriv_space_key)
  end
end

function BodyFittedPDEConstrainedFunctionals(
  objective::Function,
  state_map::BodyFittedStateMap;
  analytic_dJ::Function,
  deriv_space_key::Symbol=:V_β
)
  return BodyFittedPDEConstrainedFunctionals(
    objective,Function[],state_map;
    analytic_dJ,analytic_dC=Function[],deriv_space_key
  )
end

get_state_map(pcf::BodyFittedPDEConstrainedFunctionals) = pcf.state_map
get_state(pcf::BodyFittedPDEConstrainedFunctionals) = get_state(get_state_map(pcf))
get_deriv_space(pcf::BodyFittedPDEConstrainedFunctionals) = getproperty(pcf.state_map.collection,pcf.deriv_space_key)

function _assemble_bodyfitted_deriv(dF::Function,uh,φh,V_deriv,assem)
  dF_vec = get_free_dof_values(zero(V_deriv))
  assemble_vector!(q -> dF(q,uh,φh),dF_vec,assem,V_deriv)
  check_consistent!(dF_vec)
  return dF_vec
end

function evaluate_functionals!(pcf::BodyFittedPDEConstrainedFunctionals,φh;kwargs...)
  uh = pcf.state_map(φh)
  j = sum(pcf.J(uh,φh))
  c = isempty(pcf.C) ? typeof(j)[] : map(Ci -> sum(Ci(uh,φh)),pcf.C)
  return j,c
end

function evaluate_functionals!(pcf::BodyFittedPDEConstrainedFunctionals,φ::AbstractVector;kwargs...)
  φh = FEFunction(pcf.state_map.collection.V_φ,φ)
  return evaluate_functionals!(pcf,φh;kwargs...)
end

function evaluate_derivatives!(pcf::BodyFittedPDEConstrainedFunctionals,φh;kwargs...)
  _,_,dJ,dC = evaluate!(pcf,φh;kwargs...)
  return dJ,dC
end

function evaluate_derivatives!(pcf::BodyFittedPDEConstrainedFunctionals,φ::AbstractVector;kwargs...)
  φh = FEFunction(pcf.state_map.collection.V_φ,φ)
  return evaluate_derivatives!(pcf,φh;kwargs...)
end

function Fields.evaluate!(pcf::BodyFittedPDEConstrainedFunctionals,φh;kwargs...)
  uh = pcf.state_map(φh)
  V_deriv = get_deriv_space(pcf)
  assem = SparseMatrixAssembler(V_deriv,V_deriv)

  j = sum(pcf.J(uh,φh))
  c = isempty(pcf.C) ? typeof(j)[] : map(Ci -> sum(Ci(uh,φh)),pcf.C)
  dJ = _assemble_bodyfitted_deriv(pcf.analytic_dJ,uh,φh,V_deriv,assem)
  dC = isempty(pcf.analytic_dC) ? typeof(dJ)[] :
    map(dCi -> _assemble_bodyfitted_deriv(dCi,uh,φh,V_deriv,assem),pcf.analytic_dC)

  return j,c,dJ,dC
end

function Fields.evaluate!(pcf::BodyFittedPDEConstrainedFunctionals,φ::AbstractVector;kwargs...)
  φh = FEFunction(pcf.state_map.collection.V_φ,φ)
  return evaluate!(pcf,φh;kwargs...)
end
