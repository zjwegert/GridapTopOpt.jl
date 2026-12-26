abstract type AbstractLevelSetEvolution end

function evolve!(::AbstractLevelSetEvolution,φ,args...)
  @abstractmethod
end
function reinit!(::AbstractLevelSetEvolution,φ,args...)
  @abstractmethod
end
function get_evolver(::AbstractLevelSetEvolution)
  @abstractmethod
end
function get_reinitialiser(::AbstractLevelSetEvolution)
  @abstractmethod
end
function get_min_dof_spacing(::AbstractLevelSetEvolution)
  @abstractmethod
end
function get_ls_space(::AbstractLevelSetEvolution)
  @abstractmethod
end

"""
    get_vel_space(s::AbstractLevelSetEvolution)

Return the finite element space used for the velocity field. Defaults to
[`get_ls_space`](@ref).
"""
get_vel_space(s::AbstractLevelSetEvolution) = get_ls_space(s)

"""
    evolve_and_reinit!(s::AbstractLevelSetEvolution,φh,vel,γ,do_reinit,evo_cache,reinit_cache)

Advect `φh` with velocity DOF vector `vel` and step factor `γ`, optionally
reinitialise when `do_reinit` is `true`, and return `(φh_new, evo_cache, reinit_cache)`.
Dynamic-mesh evolvers (e.g. body-fitted MMG) may remesh and return a new `φh_new`
on the updated level-set space.
"""
function evolve_and_reinit!(
  s::AbstractLevelSetEvolution,φh,vel,γ,do_reinit::Bool,evo_cache,reinit_cache
)
  φ = get_free_dof_values(φh)
  _,evo_cache = evolve!(s,φ,vel,γ,evo_cache)
  if do_reinit
    _,reinit_cache = reinit!(s,φh,reinit_cache)
  end
  return φh,evo_cache,reinit_cache
end

"""
    can_defer_reinit(s::AbstractLevelSetEvolution)

Return `true` if reinitialisation can be deferred until after line-search step
acceptance (fixed-mesh evolvers), or `false` if reinitialisation must happen on
every trial step inside [`evolve_and_reinit!`](@ref) (e.g. body-fitted
remeshing).
"""
can_defer_reinit(::AbstractLevelSetEvolution) = true

"""
    save_ls_state!(buf,s::AbstractLevelSetEvolution,φh)

Snapshot the level-set state (and underlying mesh collection, if dynamic) prior
to a line-search trial step.
"""
function save_ls_state!(buf,::AbstractLevelSetEvolution,φh)
  copy!(buf,get_free_dof_values(φh))
  return buf
end

"""
    restore_ls_state!(s::AbstractLevelSetEvolution,φh,saved)

Restore a snapshot created by [`save_ls_state!`](@ref) and return the restored
level-set `FEFunction`.
"""
function restore_ls_state!(::AbstractLevelSetEvolution,φh,saved)
  copy!(get_free_dof_values(φh),saved)
  return φh
end

#### LevelSetEvolution
"""
    struct LevelSetEvolution{A,B} <: AbstractLevelSetEvolution

A wrapper to hold a level-set evolver and reinitialiser.
"""
struct LevelSetEvolution{A,B} <: AbstractLevelSetEvolution
  evolver       :: A
  reinitialiser :: B
end

"""
    evolve!(s::LevelSetEvolution,φ,args...)

Evolve the level set function φ using the evolver in LevelSetEvolution.
"""
function evolve!(s::LevelSetEvolution,φ,args...)
  evolve!(get_evolver(s),φ,args...)
end

"""
    reinit!(::LevelSetEvolution,φ,args...)

Reinitialise the level set function φ using the reinitialiser in LevelSetEvolution.
"""
function reinit!(s::LevelSetEvolution,φ,args...)
  reinit!(get_reinitialiser(s),φ,args...)
end

"""
    get_evolver(s::LevelSetEvolution)

Return the level-set function evolver.
"""
function get_evolver(s::LevelSetEvolution)
  s.evolver
end

"""
    reinitialiser(s::LevelSetEvolution)

Return the level-set function reinitialiser.
"""
function get_reinitialiser(s::LevelSetEvolution)
  s.reinitialiser
end

"""
    get_min_dof_spacing(s::LevelSetEvolution)

Return the minimum spacing of DOFs for the level-set function.
"""
function get_min_dof_spacing(s::LevelSetEvolution)
  get_min_dof_spacing(get_evolver(s))
end

"""
    get_ls_space(s::LevelSetEvolution)

Return the finite element space used for the level-set function.
"""
function get_ls_space(s::LevelSetEvolution)
  get_ls_space(get_evolver(s))
end

get_vel_space(s::LevelSetEvolution) = get_vel_space(get_evolver(s))

include("Utilities/Helpers.jl")
include("Stencil/Stencil.jl")
include("Evolver/Evolver.jl")
include("Reinitialiser/Reinitialiser.jl")
include("MultiLevelSetEvolution.jl")

# Backwards compat/errors
function UnfittedFEEvolution(args...)
  error(
    """
    As of v0.4.0, UnfittedFEEvolution has been deprecated in favour of LevelSetEvolution.
    Please replace UnfittedFEEvolution with LevelSetEvolution in your script.

    This method and error will be removed in a future release.
    """
  )
end

function HamiltonJacobiEvolution(args...)
  error(
    """
    As of v0.4.0, HamiltonJacobiEvolution has been deprecated in favour of splitting
    the evolver and reinitialiser into FiniteDifferenceEvolver and FiniteDifferenceReinitialiser
    respectively.

    In your script, please replace

      ls_evo = HamiltonJacobiEvolution(FirstOrderStencil(D,T),model,V_φ,tol,max_steps)

    with

      evo = FiniteDifferenceEvolver(FirstOrderStencil(D,T),model,V_φ;max_steps)
      reinit = FiniteDifferenceReinitialiser(FirstOrderStencil(D,T),model,V_φ;γ_reinit)
      ls_evo = LevelSetEvolution(evo,reinit)

    This method and error will be removed in a future release.
    """
  )
end

function CutFEMEvolve(args...)
  error(
    """
    As of v0.4.0, CutFEMEvolve has been renamed to CutFEMEvolver to conform with
    the refactor.
    """
  )
end

function StabilisedReinit(args...)
  error(
    """
    As of v0.4.0, StabilisedReinit has been renamed to StabilisedReinitialiser to
    conform with the refactor.
    """
  )
end