mutable struct HilbertianMeritCache{T}
  R      :: Matrix{T} # Upper-triangular Gram factor (N × N); G = RᵀR on active columns
  R_act  :: Matrix{T} # Packed active submatrix of R in its leading n_act × n_act block
  p      :: Vector{T} # Objective projection coefficients b_p = ⟨e_p, g_Ω⟩_H
  ζ      :: Vector{T} # Frozen least-squares multipliers ζ solving R_act * ζ = -p_act
  w_tmp  :: Vector{T} # Scratch buffer for triangular solves in update_merit_cache! / evaluate_merit
  active :: BitVector # Mask of linearly independent constraint sensitivities (normsq[i] > 0)
  n_act  :: Int       # Number of active constraints N̄ = count(active)
  a_J    :: T         # Frozen Lagrangian weight √(1 - ∑α²) / max(‖P_{C⊥} g_Ω‖_H, s_J) (0 if ‖P_{C⊥} g_Ω‖_H = 0)
  a_C    :: T         # Frozen quadratic penalty weight (= λ_eff)
  d_n    :: T         # Exact merit directional derivative M̂'_Ω(Ω)(v_Ω n) = -‖v_Ω‖_H² ≤ 0
  s_J    :: T         # Frozen initial nonzero ‖P_{C⊥} g_Ω‖_H (normalisation floor so v_Ω → 0)
  v_ref  :: T         # Frozen initial nonzero ‖v_Ω‖_∞ (cancels evolver 1/‖v‖_∞ scaling via γ_eff)
end

function HilbertianMeritCache(::Type{T},nC::Int) where T
  HilbertianMeritCache{T}(
    zeros(T,nC,nC), zeros(T,nC,nC),
    zeros(T,nC), zeros(T,nC), zeros(T,nC),
    falses(nC), 0, zero(T), zero(T), zero(T), zero(T), zero(T)
  )
end

# Projection map
struct HilbertianProjectionMap{A,T}
  orthog  :: OrthogonalisationMap
  vel_ext :: AbstractVelocityExtension
  merit   :: HilbertianMeritCache{T}
  caches
  params
  function HilbertianProjectionMap(
    nC :: Int,
    orthog::OrthogonalisationMap,
    vel_ext::AbstractVelocityExtension;
    λ=0.5, α_max=1.0, τ_ref=0.0, debug=false
  )
    @assert 0 <= α_max <= 1 "We require 0 <= α_max <= 1"
    @assert λ >= 0 "We require λ >= 0"
    @assert τ_ref >= 0 "We require τ_ref >= 0"
    θ  = allocate_in_domain(vel_ext.K)
    dC = [allocate_in_domain(vel_ext.K) for _ = 1:nC]
    θ_aux = allocate_in_domain(vel_ext.K)
    uhd = zero(vel_ext.U_reg)
    orth_caches = return_cache(orthog,dC,vel_ext.K)
    T = real(eltype(θ))
    merit = HilbertianMeritCache(T,nC)
    caches = (θ,θ_aux,dC,orth_caches,uhd)
    params = (;λ,α_max,τ_ref,debug)
    return new{typeof(vel_ext.K),T}(orthog,vel_ext,merit,caches,params)
  end
end

function update_descent_direction!(m::HilbertianProjectionMap,dV,C,dC,K,V_φ)
  θ, θ_aux, dC_aux, orthog_cache, uhd = m.caches
  U_reg = m.vel_ext.U_reg
  _interpolate_onto_rhs!(θ,U_reg,uhd,dV,V_φ) # Required because θ is a vector from allocate_in_domain(vel_ext.K)
  for i ∈ eachindex(dC)
    _interpolate_onto_rhs!(dC_aux[i],U_reg,uhd,dC[i],V_φ)
  end
  return _update_descent_direction!(m,θ,C,dC_aux,K,θ_aux,orthog_cache)
end

function _update_descent_direction!(m::HilbertianProjectionMap,θ,C,dC,K,θ_aux,orthog_cache)
  # Orthogonalisation of dC
  dC_orthog, normsq, nullity = evaluate!(orthog_cache,m.orthog,dC,K)

  # Project θ and freeze the initial nonzero normalisation scale s_J
  θ_norm = project_θ!(θ,dC_orthog,normsq,K,θ_aux,m.merit.p)
  if θ_norm > zero(θ_norm) && iszero(m.merit.s_J)
    m.merit.s_J = θ_norm
  end
  denom_J = max(θ_norm,m.merit.s_J)

  # Convert dimensionless λ to a pseudo-time rate cap λ_cap = λ / τ_tot when τ_ref > 0
  λ, α_max, τ_ref = m.params.λ, m.params.α_max, m.params.τ_ref
  v_est = m.merit.v_ref
  if iszero(v_est)
    if θ_norm > zero(θ_norm)
      v_est = maximum(abs,θ)
    else
      for (i,n) in enumerate(normsq)
        if n > zero(n)
          v_est = maximum(abs,dC_orthog[i])/sqrt(n)
          break
        end
      end
    end
  end
  λ_cap = (τ_ref > zero(τ_ref) && v_est > zero(v_est)) ? (λ*v_est/τ_ref) : λ

  # Calculate αᵢ
  α, ∑α², λ_eff, debug_flag = compute_α(C,dC_orthog,dC,normsq,K,θ_aux,λ_cap,α_max,m.merit.R)

  # Update frozen merit-function parameters for the upcoming line search
  update_merit_cache!(m.merit,normsq,θ_norm,denom_J,∑α²,λ_eff)

  # Print debug info (if requested)
  debug_print(m.orthog,θ,dC,dC_orthog,K,θ_aux,nullity,debug_flag,m.params.debug)

  # Calculate direction
  if θ_norm > zero(θ_norm)
    θ .*= sqrt(max(one(∑α²)-∑α²,zero(∑α²)))*(θ_norm/denom_J)
  end
  for (i,n) in enumerate(normsq)
    if n > zero(n)
      θ .+= (α[i]/sqrt(n)) .* dC_orthog[i]
    end
  end
  if iszero(m.merit.v_ref)
    v_inf = maximum(abs,θ)
    if v_inf > zero(v_inf)
      m.merit.v_ref = v_inf
    end
  end
  return θ
end

# Form projection operator for Cperp: P_C⟂(θ) = θ - ∑[(̄vᵢ ⋅ m)/|̄vᵢ|² ̄vᵢ]
#  where ̄vᵢ spans C and ̄vᵢ ⋅ ̄vⱼ = δᵢⱼ. Returns the pre-normalisation H-norm
#  of P_C⟂(θ), normalises θ in place, and records pᵢ = (̄vᵢ ⋅ m)/|̄vᵢ|.
function project_θ!(θ,dC_orthog,normsq,K,θ_aux,p)
  T = eltype(p)
  mul!(θ_aux,K,θ)
  g_norm = sqrt(max(real(dot(θ,θ_aux)),zero(T)))
  for (i,n) in enumerate(normsq)
    if n > zero(n)
      αi = dot(dC_orthog[i],θ_aux)
      p[i] = αi/sqrt(n)
      θ .-= (αi/n) .* dC_orthog[i] # [(̄vᵢ ⋅ m)/|̄vᵢ|² ̄vᵢ]
    else
      p[i] = zero(T)
    end
  end
  # Check if projected dV is zero vector
  mul!(θ_aux,K,θ)
  θ_norm = sqrt(max(real(dot(θ,θ_aux)),zero(T)))
  if θ_norm > T(100)*eps(T)*g_norm
    θ ./= θ_norm
    return θ_norm
  else
    θ .= zero(eltype(θ))
    return zero(T)
  end
end

# Compute α coefficents using αᵢ|̄vᵢ| = λCᵢ - ∑ⱼ₌₁ⁱ⁻¹[ αⱼ(̄vⱼ⋅vᵢ)/|̄vⱼ| ]
#  and populate the upper-triangular factor R of the constraint Gram matrix.
function compute_α(C,dC_orthog,dC,normsq,K,P,λ,α_max,R)
  T = eltype(R)
  fill!(R,zero(T))
  α = zeros(T,length(C))
  for i = 1:length(C)
    if normsq[i] > zero(normsq[i])
      αi = T(C[i])
      mul!(P,K,dC[i])
      for j = 1:i-1
        if normsq[j] > zero(normsq[j])
          # Compute -∑ⱼ₌₁ⁱ⁻¹[ αⱼ(̄vⱼ⋅vᵢ)/|̄vⱼ| ]
          R_ji = dot(dC_orthog[j],P)/sqrt(normsq[j])
          R[j,i] = R_ji
          αi -= α[j]*R_ji
        end
      end
      R_ii = sqrt(normsq[i]) # |̄vᵢ|
      R[i,i] = R_ii
      α[i] = αi/R_ii
    end
  end

  # Scale α according to α_max
  norm_α = norm(α)
  λ_eff = T(λ)
  ∑α² = (λ_eff*norm_α)^2
  debug_flag = 0
  if !iszero(norm_α) && !iszero(λ_eff)
    α_max_sqrt = sqrt(T(α_max))
    if λ_eff*norm_α > α_max_sqrt
      λ_eff = α_max_sqrt/norm_α
      ∑α² = T(α_max)
      debug_flag = 1
    end
  end
  α .*= λ_eff
  return α, ∑α², λ_eff, debug_flag
end

function update_merit_cache!(
  merit::HilbertianMeritCache{T},normsq,θ_norm,denom_J,∑α²,λ_eff
) where T
  N = length(normsq)
  n_act = 0
  for i = 1:N
    is_act = normsq[i] > zero(normsq[i])
    merit.active[i] = is_act
    n_act += is_act
  end
  merit.n_act = n_act

  fill!(merit.ζ,zero(T))
  if n_act > 0
    r_idx = 0
    for i = 1:N
      merit.active[i] || continue
      r_idx += 1
      merit.w_tmp[r_idx] = -merit.p[i]
      c_idx = 0
      for j = 1:N
        merit.active[j] || continue
        c_idx += 1
        merit.R_act[r_idx,c_idx] = merit.R[i,j]
      end
    end
    R_tri = UpperTriangular(@view merit.R_act[1:n_act,1:n_act])
    w = @view merit.w_tmp[1:n_act]
    ldiv!(R_tri,w)
    k = 0
    for i = 1:N
      if merit.active[i]
        k += 1
        merit.ζ[i] = w[k]
      end
    end
  end

  β_J_sq = max(one(T)-T(∑α²),zero(T))
  if θ_norm > zero(θ_norm)
    merit.a_J = sqrt(β_J_sq)/T(denom_J)
    scale_J = T(θ_norm)/T(denom_J)
    merit.d_n = -(β_J_sq*scale_J^2 + T(∑α²))
  else
    merit.a_J = zero(T)
    merit.d_n = -T(∑α²)
  end
  merit.a_C = T(λ_eff)
  return merit
end

function evaluate_merit(merit::HilbertianMeritCache{T},J,C) where T
  lag = T(J)
  for i in eachindex(C)
    lag += merit.ζ[i]*T(C[i])
  end
  val = merit.a_J*lag
  n_act = merit.n_act
  if n_act > 0 && !iszero(merit.a_C)
    k = 0
    for i in eachindex(C)
      if merit.active[i]
        k += 1
        merit.w_tmp[k] = T(C[i])
      end
    end
    R_tri = UpperTriangular(@view merit.R_act[1:n_act,1:n_act])
    w = @view merit.w_tmp[1:n_act]
    ldiv!(transpose(R_tri),w)
    w_normsq = norm(w)^2
    val += T(0.5)*(merit.a_C*w_normsq)
  end
  return val
end

# Enable optimisations when not using auto diff. Without autodiff, we can compute
#   sensitivities with a small cost and avoid recomputing the whole forward problem
#   after the line search. When using AD we solve an adjoint problem for each constraint
#   which is costly if done at each iteration of the line search.
struct WithAutoDiff end
struct NoAutoDiff end

_get_evolver_max_steps(e) =
  (hasproperty(e,:params) && hasproperty(e.params,:max_steps)) ? e.params.max_steps : 1
_get_max_steps(::AbstractLevelSetEvolution) = 1
_get_max_steps(s::LevelSetEvolution) = _get_evolver_max_steps(get_evolver(s))
_get_max_steps(s::MultiLevelSetEvolution) = maximum(_get_evolver_max_steps,get_evolver(s))
_rms_norm(x) = isempty(x) ? zero(real(eltype(x))) : norm(x)/sqrt(length(x))

"""
    struct HilbertianProjection <: Optimiser

A Hilbertian projection method based on Wegert et al., 2023
([link](https://doi.org/10.1007/s00158-023-03663-0)), with merit function adapted
from Feppon et al., 2020 ([link](https://doi.org/10.1051/cocv/2020015)).
See [`HilbertianProjectionLegacy`](@ref) for the original implementation.

# Parameters

- `problem::AbstractPDEConstrainedFunctionals{N}`: The objective and constraint setup.
- `ls_evolver::AbstractLevelSetEvolution`: Solver for the evolution and reinitisation equations.
- `vel_ext::AbstractVelocityExtension`: The velocity-extension method for extending
  shape sensitivities onto the computational domain.
- `projector::HilbertianProjectionMap`: Sensitivity information projector
- `history::OptimiserHistory{Float64}`: Historical information for optimisation problem.
- `converged::Function`: A function to check optimiser convergence.
- `params::NamedTuple`: Optimisation parameters.
"""
struct HilbertianProjection{A} <: Optimiser
  problem           :: AbstractPDEConstrainedFunctionals
  ls_evolver        :: AbstractLevelSetEvolution
  vel_ext           :: AbstractVelocityExtension
  projector         :: HilbertianProjectionMap
  history           :: OptimiserHistory
  converged         :: Function
  params            :: NamedTuple
  φ0 # TODO: Remove me please

  @doc """
      HilbertianProjection(
        problem    :: AbstractPDEConstrainedFunctionals{N},
        ls_evolver :: AbstractLevelSetEvolution,
        vel_ext    :: AbstractVelocityExtension,
        φ0;
        orthog = HPModifiedGramSchmidt(),
        λ=0.5, α_max=1.0, γ=0.1, reinit_mod = 1,
        ls_max_iters = 3, ls_δ_dec = 0.5,
        ls_c1 = 1e-4, ls_enable_it = 1,
        maxiter = 1000, verbose=false, constraint_names = map(i -> Symbol("C_\$i"),1:N),
        converged::Function = default_hp_converged, debug = false
    ) where N

  Create an instance of `HilbertianProjection` with several adjustable defaults
  including the orthogonalisation method. By default the later is [`HPModifiedGramSchmidt`](@ref).

  # Required

  - `problem::AbstractPDEConstrainedFunctionals{N}`: The objective and constraint setup.
  - `ls_evolver::AbstractLevelSetEvolution`: Solver for the evolution and reinitisation equations.
  - `vel_ext::AbstractVelocityExtension`: The velocity-extension method for extending
    shape sensitivities onto the computational domain.
  - `φ0`: An initial level-set function defined as a FEFunction or GridapDistributed equivilent.

  # Algorithm defaults

  - `γ = 0.1`: Outer-iteration CFL coefficient for solving the Hamilton-Jacobi evolution equation
    (scaled down as ``\\gamma \\min(1, \\|v_\\Omega\\|_\\infty / v_{\\mathrm{ref}})`` and reset to
    `γ` at each outer iteration).
  - `maxiter = 1000`: Maximum number of algorithm iterations.
  - `verbose=false`: Verbosity flag.
  - `constraint_names = map(i -> Symbol("C_\$i"),1:N)`: Constraint names for history output.
  - `converged::Function = default_hp_converged`: Convergence criterion (by default checks whether
    the averaged ``L^2`` norm ``\\sqrt{\\mathrm{mean}((\\gamma \\theta)^2)} \\le \\gamma\\,\\mathrm{tol}``
    with `tol = 1e-3`).
  - `debug = false`: Debug flag.
  - `α_max ∈ [0,1] = 1.0`: Upper bound on ``\\sum_p \\alpha_p^2``.
  - `λ = 0.5`: Dimensionless per-step constraint-decay fraction (``\\lambda \\ge 0``), capping the
    restoration rate at ``\\lambda / \\tau_{\\mathrm{tot}}``.

  # Line search defaults

  - `ls_max_iters = 3`: Maximum number of line search trials.
  - `ls_δ_dec ∈ (0,1) = 0.5`: Trial step-size decrease multiplier (``\\delta_{\\mathrm{dec}}^{k-1}``
    at trial ``k``).
  - `ls_c1 ∈ [0,1) = 1e-4`: Armijo sufficient-decrease coefficient for the local merit function
    (`ls_c1 = 0` enforces simple decrease).
  - `ls_enable_it = 1`: Enable line search after this many iterations (`0` enables it from the first step).

  Decrease `γ` for a more conservative boundary evolution.

  !!! note
      The line search evaluates a merit function whose steepest-descent direction
      is ``v_\\Omega``. See [Merit function for the line search](@ref) for details.
  """
    function HilbertianProjection(
    problem    :: AbstractPDEConstrainedFunctionals{N},
    ls_evolver :: AbstractLevelSetEvolution,
    vel_ext    :: AbstractVelocityExtension,
    φ0;
    orthog = HPModifiedGramSchmidt(),
    λ=0.5, α_max=1.0, γ=0.1, reinit_mod = 1,
    ls_max_iters = 3, ls_δ_dec = 0.5, ls_c1 = 1e-4, ls_enable_it = 1,
    maxiter = 1000, verbose=false, constraint_names = map(i -> Symbol("C_$i"),1:N),
    converged::Function = default_hp_converged, debug = false,
    γ_reinit=NaN
  ) where N

    @assert isnan(γ_reinit) "γ_reinit has been removed from all optimisers. Please set this
      in the corresponding reinitialiser (i.e., FiniteDifferenceReinitialiser)"
    @assert 0 <= α_max <= 1 "We require 0 <= α_max <= 1"
    @assert λ >= 0 "We require λ >= 0"
    @assert 0 < ls_δ_dec < 1 "We require 0 < ls_δ_dec < 1"
    @assert 0 <= ls_c1 < 1 "We require 0 <= ls_c1 < 1"
    @assert ls_max_iters >= 1 "We require ls_max_iters >= 1"
    @assert ls_enable_it >= 0 "We require ls_enable_it >= 0"

    constraint_names = map(Symbol,constraint_names)
    al_keys = [:J,constraint_names...,:γ,:ΔM,:norm_dx]
    al_bundles = Dict(:C => constraint_names)
    T = eltype(get_vector_type(get_ls_space(ls_evolver)))
    history = OptimiserHistory(T,al_keys,al_bundles,maxiter,verbose)
    τ_ref = _get_max_steps(ls_evolver)*γ*minimum(get_min_dof_spacing(ls_evolver))
    projector = HilbertianProjectionMap(N,orthog,vel_ext;λ,α_max,τ_ref,debug)

    # Optimisation when not using AD
    A = ((typeof(problem.analytic_dJ) <: Function) &&
      all(@. typeof(problem.analytic_dC) <: Function)) ? NoAutoDiff : WithAutoDiff;

    params = (;debug,γ,reinit_mod,ls_max_iters,ls_δ_dec,ls_c1,ls_enable_it)
    new{A}(problem,ls_evolver,vel_ext,projector,history,converged,params,φ0)
  end
end

get_history(m::HilbertianProjection) = m.history

function converged(m::HilbertianProjection)
  return m.converged(m)
end

function default_hp_converged(
  m::HilbertianProjection;
  tol = 1e-3,
)
  if get_last_iteration(m.history) < 0
    return false
  end
  θ = m.projector.caches[1]
  γ = m.params.γ
  norm_dx = γ*_rms_norm(θ)
  return isfinite(norm_dx) && (norm_dx <= γ*tol)
end

# 0th iteration
function Base.iterate(m::HilbertianProjection)
  history, params = m.history, m.params
  φh = m.φ0
  V_φ = get_ls_space(m.ls_evolver)
  uhd = zero(V_φ)

  ## Reinitialise as SDF
  _, reinit_cache = reinit!(m.ls_evolver,φh)

  ## Compute FE problem and shape derivatives
  J, C, dJ, dC = Gridap.evaluate!(m.problem,φh)
  uh  = get_state(m.problem)
  vel = copy(get_free_dof_values(φh))
  φ_tmp = copy(vel)

  ## Hilbertian extension-regularisation
  project!(m.vel_ext,dJ,V_φ,uhd)
  project!(m.vel_ext,dC,V_φ,uhd)
  θ = update_descent_direction!(m.projector,dJ,C,dC,m.vel_ext.K,V_φ)

  # Update history and build state
  norm_dx = params.γ*_rms_norm(θ)
  push!(history,(J,C...,params.γ,zero(m.projector.merit.d_n),norm_dx))
  state = (;it=1,J,C,θ,dJ,dC,uh,φh,uhd,vel,φ_tmp,params.γ,
    reinit_cache,evo_cache=nothing)
  vars  = params.debug ? (0,uh,φh,state) : (0,uh,φh)
  return vars, state
end

# ith iteration
function Base.iterate(m::HilbertianProjection,state)
  it,J,C,θ,dJ,dC,uh,φh,uhd,vel,φ_tmp,γ,reinit_cache,evo_cache = state
  history,params = m.history,m.params

  ## Periodicially call GC
  iszero(it % 50) && GC.gc();

  ## Check stopping criteria
  if finished(m)
    return nothing
  end

  ## Line search
  U_reg = m.vel_ext.U_reg
  V_φ = get_ls_space(m.ls_evolver)
  interpolate!(FEFunction(U_reg,θ),vel,V_φ)
  J, C, dJ, dC, γ_acc, ΔM, reinit_cache, evo_cache = _linesearch!(m,state,γ)

  ## Hilbertian extension-regularisation
  project!(m.vel_ext,dJ,V_φ,uhd)
  project!(m.vel_ext,dC,V_φ,uhd)
  θ = update_descent_direction!(m.projector,dJ,C,dC,m.vel_ext.K,V_φ)

  ## Update history and build state (reset state.γ to outer γ for the next iteration)
  norm_dx = params.γ*_rms_norm(θ)
  push!(history,(J,C...,γ_acc,ΔM,norm_dx))
  uh = get_state(m.problem)
  state = (;it=it+1, J, C, θ, dJ, dC, uh, φh, uhd, vel, φ_tmp,
    γ, reinit_cache, evo_cache)
  vars  = params.debug ? (it,uh,φh,state) : (it,uh,φh)
  return vars, state
end

function _linesearch!(m::HilbertianProjection{WithAutoDiff},state,γ)
  it,J,C,θ,dJ,dC,uh,φh,uhd,vel,φ_tmp,_,reinit_cache,evo_cache = state

  params = m.params; history = m.history; merit = m.projector.merit
  ls_enable_it, reinit_mod = params.ls_enable_it, params.reinit_mod
  ls_max_iters, δ_dec = params.ls_max_iters, params.ls_δ_dec
  c1 = params.ls_c1

  φ = get_free_dof_values(φh)
  v_inf = maximum(abs,vel)
  γ_eff = (merit.v_ref > zero(merit.v_ref)) ? γ*min(one(γ),v_inf/merit.v_ref) : γ
  γ_acc = γ
  M_curr = evaluate_merit(merit,J,C)
  ΔM = zero(M_curr)
  skip_ls = (it <= ls_enable_it)
  if skip_ls
    _,evo_cache = evolve!(m.ls_evolver,φ,vel,γ_eff,evo_cache)
  else
    h_min = minimum(get_min_dof_spacing(m.ls_evolver))
    τ_scale = !iszero(v_inf) ? (h_min/v_inf) : zero(h_min)

    ls_it = 0; done = false
    copy!(φ_tmp,φ)
    while !done && (ls_it < ls_max_iters)
      ls_it += 1
      γ_scale = δ_dec^(ls_it - 1)
      γ_ls = γ_scale*γ
      γ_trial = γ_scale*γ_eff
      # Advect only (defer reinitialisation until after acceptance)
      _,evo_cache = evolve!(m.ls_evolver,φ,vel,γ_trial,evo_cache)

      # Calculate new objective and constraints
      J_interm, C_interm = evaluate_functionals!(m.problem,φh)
      M_trial = evaluate_merit(merit,J_interm,C_interm)
      τ_eff = γ_trial*τ_scale

      # Accept/reject using the local Armijo condition
      armijo_ok = isfinite(M_trial) && (M_trial <= M_curr + c1*τ_eff*merit.d_n)
      if armijo_ok || (ls_it == ls_max_iters)
        if !armijo_ok && !isfinite(M_trial)
          copy!(φ,φ_tmp)
          γ_acc = zero(γ)
          print_msg(history,"  Reject non-finite iteration (ls_it=$(ls_it)) with γ = $(γ_ls)\n";color=:red)
          break
        end
        γ_acc = γ_ls
        done = true
        ΔM = M_trial - M_curr
        print_msg(history,"  Accepted iteration (ls_it=$(ls_it)) with γ = $(γ_acc), ΔM = $(ΔM)\n";color=:yellow)
      else
        copy!(φ,φ_tmp)
        print_msg(history,"  Reject iteration (ls_it=$(ls_it)) with γ = $(γ_ls), ΔM = $(M_trial - M_curr)\n";color=:red)
      end
    end
  end

  # Reinitialise once after acceptance
  if iszero(it % reinit_mod)
    _,reinit_cache = reinit!(m.ls_evolver,φ,reinit_cache)
  end

  ## Calculate objective, constraints, and shape derivatives after line search
  J, C, dJ, dC = Gridap.evaluate!(m.problem,φh)
  if skip_ls
    ΔM = evaluate_merit(merit,J,C) - M_curr
  end

  return J, C, dJ, dC, γ_acc, ΔM, reinit_cache, evo_cache
end

function _linesearch!(m::HilbertianProjection{NoAutoDiff},state,γ)
  it,J,C,θ,dJ,dC,uh,φh,uhd,vel,φ_tmp,_,reinit_cache,evo_cache = state

  params = m.params; history = m.history; merit = m.projector.merit
  ls_enable_it, reinit_mod = params.ls_enable_it, params.reinit_mod
  ls_max_iters, δ_dec = params.ls_max_iters, params.ls_δ_dec
  c1 = params.ls_c1

  φ = get_free_dof_values(φh)
  v_inf = maximum(abs,vel)
  γ_eff = (merit.v_ref > zero(merit.v_ref)) ? γ*min(one(γ),v_inf/merit.v_ref) : γ
  γ_acc = γ
  M_curr = evaluate_merit(merit,J,C)
  ΔM = zero(M_curr)
  need_eval = true
  skip_ls = (it <= ls_enable_it)
  if skip_ls
    _,evo_cache = evolve!(m.ls_evolver,φ,vel,γ_eff,evo_cache)
  else
    h_min = minimum(get_min_dof_spacing(m.ls_evolver))
    τ_scale = !iszero(v_inf) ? (h_min/v_inf) : zero(h_min)

    ls_it = 0; done = false
    copy!(φ_tmp,φ)
    while !done && (ls_it < ls_max_iters)
      ls_it += 1
      γ_scale = δ_dec^(ls_it - 1)
      γ_ls = γ_scale*γ
      γ_trial = γ_scale*γ_eff
      # Advect only (defer reinitialisation until after acceptance)
      _,evo_cache = evolve!(m.ls_evolver,φ,vel,γ_trial,evo_cache)

      # Calculate new objective, constraints, and derivatives
      J_interm, C_interm, dJ_interm, dC_interm = Gridap.evaluate!(m.problem,φh)
      M_trial = evaluate_merit(merit,J_interm,C_interm)
      τ_eff = γ_trial*τ_scale

      # Accept/reject using the local Armijo condition
      armijo_ok = isfinite(M_trial) && (M_trial <= M_curr + c1*τ_eff*merit.d_n)
      if armijo_ok || (ls_it == ls_max_iters)
        if !armijo_ok && !isfinite(M_trial)
          copy!(φ,φ_tmp)
          γ_acc = zero(γ)
          print_msg(history,"  Reject non-finite iteration (ls_it=$(ls_it)) with γ = $(γ_ls)\n";color=:red)
          break
        end
        γ_acc = γ_ls
        done = true
        need_eval = false
        ΔM = M_trial - M_curr
        print_msg(history,"  Accepted iteration (ls_it=$(ls_it)) with γ = $(γ_acc), ΔM = $(ΔM)\n";color=:yellow)
        J, C, dJ, dC = J_interm, C_interm, dJ_interm, dC_interm
      else
        copy!(φ,φ_tmp)
        print_msg(history,"  Reject iteration (ls_it=$(ls_it)) with γ = $(γ_ls), ΔM = $(M_trial - M_curr)\n";color=:red)
      end
    end
  end

  # Reinitialise once after acceptance
  if iszero(it % reinit_mod)
    _,reinit_cache = reinit!(m.ls_evolver,φ,reinit_cache)
    need_eval = true
  end

  if need_eval
    J, C, dJ, dC = Gridap.evaluate!(m.problem,φh)
  end
  if skip_ls
    ΔM = evaluate_merit(merit,J,C) - M_curr
  end

  return J, C, dJ, dC, γ_acc, ΔM, reinit_cache, evo_cache
end

function debug_print(orthog,dV,dC,dC_orthog,K,P,nullity,debug_code,debug)
  if debug
    orth_norm = 0.0
    for i = 1:length(dC)
      mul!(P,K,dC_orthog[i])
      for j = i+1:length(dC)
        orth_norm = max(orth_norm,abs(dot(dC_orthog[j],P)))
      end
    end
    mul!(P,K,dV)
    proj_norm = isempty(dC_orthog) ? zero(eltype(P)) : maximum(dCi -> dot(dCi,P),dC_orthog)
    if i_am_main(local_views(P))
      println("  ↱----------------------------------------------------------↰")
      print("                   ")
      printstyled("Hilbertian Projection Method\n\n",color=:yellow,underline=true);
      println("      -->         Orthog. method: $(typeof(orthog))");
      @printf("      --> Orthogonality inf-norm: %e\n",orth_norm)
      @printf("      -->    Projection inf-norm: %e\n",proj_norm)
      println("      -->          Basis nullity: ",nullity)
      if iszero(debug_code)
        println("      --> Constraints satisfied: ∑α² ≈ 0.")
      elseif isone(debug_code)
        println("      -->            ∑α² > α_max: scaling λ")
      elseif isequal(debug_code,2)
        println("      -->            ∑α² < α_max: scaling λ")
      end
      print("  ↳----------------------------------------------------------↲\n")
    end
  end
end
