function _build_hp_caches(nC::Int,orthog::OrthogonalisationMap,vel_ext::AbstractVelocityExtension)
  K = get_matrix(vel_ext)
  U_reg = get_reg_space(vel_ext)
  θ = allocate_in_domain(K)
  dC = [allocate_in_domain(K) for _ = 1:nC]
  θ_aux = allocate_in_domain(K)
  uhd = zero(U_reg)
  orth_caches = return_cache(orthog,dC,K)
  return (θ,θ_aux,dC,orth_caches,uhd,U_reg)
end

# Projection map
struct HilbertianProjectionMap{A}
  orthog  :: OrthogonalisationMap
  vel_ext :: AbstractVelocityExtension
  caches
  params
  function HilbertianProjectionMap(
    nC :: Int,
    orthog::OrthogonalisationMap,
    vel_ext::AbstractVelocityExtension;
    λ=0.5, α_min=0.1, α_max=1.0, debug=false
  )
    K = get_matrix(vel_ext)
    caches = Ref{Any}(_build_hp_caches(nC,orthog,vel_ext))
    params = (;λ,α_min,α_max,debug)
    return new{typeof(K)}(orthog,vel_ext,caches,params)
  end
end

function update_descent_direction!(m::HilbertianProjectionMap,dV,C,dC,K,V_vel)
  θ, θ_aux, dC_aux, orthog_cache, uhd, U_reg_cached = m.caches[]
  U_reg = get_reg_space(m.vel_ext)
  if U_reg !== U_reg_cached || length(θ) != size(K,2)
    caches = _build_hp_caches(length(dC),m.orthog,m.vel_ext)
    m.caches[] = caches
    θ, θ_aux, dC_aux, orthog_cache, uhd, _ = caches
  end
  _interpolate_onto_rhs!(θ,U_reg,uhd,dV,V_vel) # Required because θ is a vector from allocate_in_domain(K)
  for i ∈ eachindex(dC)
    _interpolate_onto_rhs!(dC_aux[i],U_reg,uhd,dC[i],V_vel)
  end
  return _update_descent_direction!(m,θ,C,dC_aux,K,θ_aux,orthog_cache)
end

function _update_descent_direction!(m::HilbertianProjectionMap,θ,C,dC,K,θ_aux,orthog_cache)
  # Orthogonalisation of dC
  dC_orthog, normsq, nullity = evaluate!(orthog_cache,m.orthog,dC,K)

  # Project θ and normalize
  project_θ!(θ,dC_orthog,normsq,K,θ_aux)

  # Calculate αᵢ
  λ, α_min, α_max = m.params.λ, m.params.α_min, m.params.α_max
  α, ∑α², debug_flag = compute_α(C,dC_orthog,dC,normsq,K,θ_aux,λ,α_min,α_max)

  # Print debug info (if requested)
  debug_print(m.orthog,θ,dC,dC_orthog,K,θ_aux,nullity,debug_flag,m.params.debug)

  # Calculate direction
  θ .*= sqrt(1-∑α²)
  for (i,n) in enumerate(normsq)
    if !iszero(n)
      θ .+= (α[i]/sqrt(n)) .* dC_orthog[i]
    end
  end
  return θ
end

# Form projection operator for Cperp: P_C⟂(θ) = θ - ∑[(̄vᵢ ⋅ m)/|̄vᵢ|² ̄vᵢ]
#  where ̄vᵢ spans C and ̄vᵢ ⋅ ̄vⱼ = δᵢⱼ. Returns P_C⟂(θ)/norm(P_C⟂(θ))
function project_θ!(θ,dC_orthog,normsq,K,θ_aux)
  mul!(θ_aux,K,θ)
  for (i,n) in enumerate(normsq)
    if !iszero(n)
      αi = dot(dC_orthog[i],θ_aux)
      θ .-= (αi/n) .* dC_orthog[i] # [(̄vᵢ ⋅ m)/|̄vᵢ|² ̄vᵢ]
    end
  end
  # Check if projected dV is zero vector
  mul!(θ_aux,K,θ)
  θ_norm = sqrt(dot(θ,θ_aux))
  if !iszero(θ_norm)
    θ ./= θ_norm
  end
end

# Compute α coefficents using αᵢ|̄vᵢ| = λCᵢ - ∑ⱼ₌₁ⁱ⁻¹[ αⱼ(̄vⱼ⋅vᵢ)/|̄vⱼ| ]
function compute_α(C,dC_orthog,dC,normsq,K,P,λ,α_min,α_max)
  α = copy(C)
  for i = 1:length(C)
    if iszero(normsq[i])
      α[i] = zero(eltype(α))
    else
      mul!(P,K,dC[i])
      for j = 1:i-1
        if !iszero(normsq[j])
          # Compute -∑ⱼ₌₁ⁱ⁻¹[ αⱼ(̄vⱼ⋅vᵢ)/|̄vⱼ| ]
          α[i] -= α[j]*dot(dC_orthog[j],P)/sqrt(normsq[j])
        end
      end
      α[i] /= sqrt(normsq[i]) # |̄vᵢ|
    end
  end

  # Scale α according to α_min/α_max
  ∑α² = λ^2*dot(α,α)
  debug_flag = 0
  if ∑α² > α_max
    λ *= sqrt(α_max/∑α²)
    ∑α² = α_max
    debug_flag = 1
  elseif ∑α² < α_min
    λ *= sqrt(α_min/∑α²)
    ∑α² = α_min
    debug_flag = 2
  end
  α .*= λ
  return α, ∑α², debug_flag
end

# Enable optimisations when not using auto diff. Without autodiff, we can compute
#   sensitivities with a small cost and avoid recomputing the whole forward problem
#   after the line search. When using AD we solve an adjoint problem for each constraint
#   which is costly if done at each iteration of the line search.
struct WithAutoDiff end
struct NoAutoDiff end

"""
    struct HilbertianProjection <: Optimiser

A Hilbertian projection method as described by Wegert et al., 2023
([link](https://doi.org/10.1007/s00158-023-03663-0)).
See [`HilbertianProjectionMerit`](@ref) for the merit-function variant.

# Parameters

- `problem::AbstractPDEConstrainedFunctionals{N}`: The objective and constraint setup.
- `ls_evolver::AbstractLevelSetEvolution`: Solver for the evolution and reinitisation equations.
- `vel_ext::AbstractVelocityExtension`: The velocity-extension method for extending
  shape sensitivities onto the computational domain.
- `projector::HilbertianProjectionMap`: Sensitivity information projector
- `history::OptimiserHistory{Float64}`: Historical information for optimisation problem.
- `converged::Function`: A function to check optimiser convergence.
- `has_oscillations::Function`: A function to check for oscillations.
- `params::NamedTuple`: Optimisation parameters.
"""
struct HilbertianProjection{A} <: Optimiser
  problem           :: AbstractPDEConstrainedFunctionals
  ls_evolver        :: AbstractLevelSetEvolution
  vel_ext           :: AbstractVelocityExtension
  projector         :: HilbertianProjectionMap
  history           :: OptimiserHistory
  converged         :: Function
  has_oscillations  :: Function
  params            :: NamedTuple
  φ0 # TODO: Remove me please

  @doc """
      HilbertianProjection(
        problem    :: AbstractPDEConstrainedFunctionals{N},
        ls_evolver :: AbstractLevelSetEvolution,
        vel_ext    :: AbstractVelocityExtension,
        φ0;
        orthog = HPModifiedGramSchmidt(),
        λ=0.5, α_min=0.1, α_max=1.0, γ=0.1, reinit_mod = 1,
        ls_enabled = true, ls_max_iters = 10, ls_δ_inc = 1.1, ls_δ_dec = 0.7,
        ls_ξ = 1, ls_ξ_reduce_coef = 0.0025, ls_ξ_reduce_abs_tol = 0.01,
        ls_γ_min = 0.001, ls_γ_max = 0.1, ls_enable_it = 1,
        maxiter = 1000, verbose=false, constraint_names = map(i -> Symbol("C_\$i"),1:N),
        converged::Function = default_hp_converged, debug = false,
        has_oscillations::Function = (ls_enabled ? (args...)->false : default_has_oscillations),
        os_γ_mult = 0.5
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

  - `γ = 0.1`: Initial coeffient on the time step size for solving the Hamilton-Jacobi evolution equation.
  - `maxiter = 1000`: Maximum number of algorithm iterations.
  - `verbose=false`: Verbosity flag.
  - `constraint_names = map(i -> Symbol("C_\$i"),1:N)`: Constraint names for history output.
  - `converged::Function = default_hp_converged`: Convergence criteria.
  - `has_oscillations::Function = (ls_enabled ? (args...)->false : default_has_oscillations)`:
    By default this is disabled when a line search is enabled.
  - `os_γ_mult = 0.5`: Decrease multiplier for `γ` when `has_oscillations` returns true
  - `debug = false`: Debug flag.
  - `α_min ∈ [0,1] = 0.1`: Controls lower bound on the projected objective descent coefficent.
    `α_min = 1` ignores the objective function and instead solves a constraint satisfaction problem.
  - `α_max ∈ [0,1] = 1.0`: Controls the upper bound on the projected objective descent coeffient.
    Typically this shouldn't change unless wanting to approach the optimum 'slower'.
  - `λ = 0.5`: The rate of contraint decrease.

  Note that in practice we usually only adjust `α_min` to control the balance between improving the
  objective or constraints.

  # Line search defaults

  - `ls_enabled = true`: Set whether a line search is used.
  - `ls_max_iters = 10`: Maximum number of line search iterations.
  - `ls_δ_inc = 1.1`: Increase multiplier for `γ` on acceptance.
  - `ls_δ_dec = 0.7`: Decrease multiplier for `γ` on rejection.
  - `ls_ξ = 1.0`: Line search tolerance for objective reduction.
  - `ls_ξ_reduce_coef = 0.0025`: Coeffient on `ls_ξ` if constraints within tolerance (see below).
  - `ls_ξ_reduce_abs_tol = 0.01`: Tolerance on constraints to reduce `ls_ξ` via `ls_ξ_reduce_coef`.
  - `ls_γ_min = 0.001`: Minimum coeffient on the time step size for solving the HJ evolution equation.
  - `ls_γ_max = 0.1`: Maximum coeffient on the time step size for solving the HJ evolution equation.
  - `ls_enable_it = 1`: Enable line search after this many iterations.

  A more concervative evolution of the boundary can be achieved by decreasing `ls_γ_max`.

  !!! note
      The line search has been adjusted so that it is only enforced once the constraints
      are within a set tolerance. This generally leads to better optimisation histories, especially
      for problems where constraints are far from saturation and the objective must decrease to
      improve the constraints.

      This can be set to always be enfored by taking `ls_ξ = 0.0025` and `ls_ξ_reduce_coef = 0.1`.
  """
  function HilbertianProjection(
    problem    :: AbstractPDEConstrainedFunctionals{N},
    ls_evolver :: AbstractLevelSetEvolution,
    vel_ext    :: AbstractVelocityExtension,
    φ0;
    orthog = HPModifiedGramSchmidt(),
    λ=0.5, α_min=0.1, α_max=1.0, γ=0.1, reinit_mod = 1,
    ls_enabled = true, ls_max_iters = 10, ls_δ_inc = 1.1, ls_δ_dec = 0.7,
    ls_ξ = 1, ls_ξ_reduce_coef = 0.0025, ls_ξ_reduce_abs_tol = 0.01,
    ls_γ_min = 0.001, ls_γ_max = 0.1, ls_enable_it = 1,
    maxiter = 1000, verbose=false, constraint_names = map(i -> Symbol("C_$i"),1:N),
    converged::Function = default_hp_converged, debug = false,
    has_oscillations::Function = (ls_enabled ? (args...)->false : default_has_oscillations),
    os_γ_mult = 0.5,
    γ_reinit=NaN
  ) where N

    @assert isnan(γ_reinit) "γ_reinit has been removed from all optimisers. Please set this
      in the corresponding reinitialiser (i.e., FiniteDifferenceReinitialiser)"
    @assert α_min <= α_max "We require α_min <= α_max"

    constraint_names = map(Symbol,constraint_names)
    al_keys = [:J,constraint_names...,:γ]
    al_bundles = Dict(:C => constraint_names)
    T = eltype(get_vector_type(get_ls_space(ls_evolver)))
    history = OptimiserHistory(T,al_keys,al_bundles,maxiter,verbose)
    projector = HilbertianProjectionMap(N,orthog,vel_ext;λ,α_min,α_max,debug)

    # Optimisation when not using AD
    A = ((typeof(problem.analytic_dJ) <: Function) &&
      all(@. typeof(problem.analytic_dC) <: Function)) ? NoAutoDiff : WithAutoDiff;

    params = (;debug,γ,reinit_mod,ls_enabled,ls_max_iters,ls_δ_inc,ls_δ_dec,ls_ξ,
               ls_ξ_reduce_coef,ls_ξ_reduce_abs_tol,ls_γ_min,ls_γ_max,os_γ_mult,ls_enable_it)
    new{A}(problem,ls_evolver,vel_ext,projector,history,converged,has_oscillations,params,φ0)
  end
end

get_history(m::HilbertianProjection) = m.history

function converged(m::HilbertianProjection)
  return m.converged(m)
end

function default_hp_converged(
  m::HilbertianProjection;
  J_tol = 0.2*maximum(get_min_dof_spacing(m.ls_evolver)),
  C_tol = 0.001
)
  h  = m.history
  it = get_last_iteration(h)
  if it < 10
    return false
  end

  Ji, Ci = h[:J,it], h[:C,it]
  J_prev = h[:J,it-5:it]
  A = all(J -> abs(Ji - J)/abs(Ji) < J_tol, J_prev)
  B = all(C -> abs(C) < C_tol, Ci)
  return (it > 10) && A && B
end

function default_has_oscillations(m::HilbertianProjection,os_it;
    itlength=50,itstart=2itlength)
  h  = m.history
  it = get_last_iteration(h)
  if it < itstart || it < os_it + itlength + 1
    return false
  end

  J = h[:J]
  J_osc = ~isnan(_zerocrossing_period(J[it-itlength+1:it+1]));
  C = h[:C,it-itlength+1:it+1]
  C_osc = all(x->~isnan(_zerocrossing_period(x)),C);

  return J_osc && C_osc
end

# 0th iteration
function Base.iterate(m::HilbertianProjection)
  history, params = m.history, m.params
  φh = m.φ0
  V_vel = get_vel_space(m.ls_evolver)
  uhd = zero(V_vel)

  ## Reinitialise as SDF
  _, reinit_cache = reinit!(m.ls_evolver,φh)

  ## Compute FE problem and shape derivatives
  J, C, dJ, dC = Gridap.evaluate!(m.problem,φh)
  uh  = get_state(m.problem)
  vel = copy(get_free_dof_values(uhd))
  φ_tmp = copy(get_free_dof_values(φh))

  ## Hilbertian extension-regularisation
  project!(m.vel_ext,dJ,V_vel,uhd)
  project!(m.vel_ext,dC,V_vel,uhd)
  θ = update_descent_direction!(m.projector,dJ,C,dC,get_matrix(m.vel_ext),V_vel)

  # Update history and build state
  push!(history,(J,C...,params.γ))
  state = (;it=1,J,C,θ,dJ,dC,uh,φh,uhd,vel,φ_tmp,params.γ,os_it=-1,
    reinit_cache,evo_cache=nothing)
  vars  = params.debug ? (0,uh,φh,state) : (0,uh,φh)
  return vars, state
end

# ith iteration
function Base.iterate(m::HilbertianProjection,state)
  it,J,C,θ,dJ,dC,uh,φh,uhd,vel,φ_tmp,γ,os_it,reinit_cache,evo_cache = state
  history,params = m.history,m.params

  ## Periodicially call GC
  iszero(it % 50) && GC.gc();

  ## Check stopping criteria
  if finished(m)
    return nothing
  end

  ## Oscillation detection
  if (γ > 0.001) && m.has_oscillations(m,os_it)
    os_it = it + 1
    γ    *= params.os_γ_mult
    print_msg(m.history,"   Oscillations detected, reducing γ to $(γ)\n",color=:yellow)
  end

  ## Line search
  U_reg = get_reg_space(m.vel_ext)
  V_vel = get_vel_space(m.ls_evolver)
  interpolate!(FEFunction(U_reg,θ),vel,V_vel)
  φh, J, C, dJ, dC, γ, reinit_cache, evo_cache = _linesearch!(m,state,γ)

  ## Refresh spaces/buffers if the underlying mesh changed
  V_vel_new = get_vel_space(m.ls_evolver)
  if V_vel_new !== V_vel
    uhd = zero(V_vel_new)
    vel = copy(get_free_dof_values(uhd))
    φ_tmp = copy(get_free_dof_values(φh))
    V_vel = V_vel_new
  end

  ## Hilbertian extension-regularisation
  project!(m.vel_ext,dJ,V_vel,uhd)
  project!(m.vel_ext,dC,V_vel,uhd)
  θ = update_descent_direction!(m.projector,dJ,C,dC,get_matrix(m.vel_ext),V_vel)

  ## Update history and build state
  push!(history,(J,C...,γ))
  uh = get_state(m.problem)
  state = (;it=it+1, J, C, θ, dJ, dC, uh, φh, uhd, vel, φ_tmp,
    γ, os_it, reinit_cache, evo_cache)
  vars  = params.debug ? (it,uh,φh,state) : (it,uh,φh)
  return vars, state
end

function _linesearch!(m::HilbertianProjection{WithAutoDiff},state,γ)
  it,J,C,θ,dJ,dC,uh,φh,uhd,vel,φ_tmp,_,os_it,reinit_cache,evo_cache = state

  params = m.params; history = m.history
  ls_enabled, ls_enable_it = params.ls_enabled, params.ls_enable_it; reinit_mod = params.reinit_mod
  ls_max_iters,δ_inc,δ_dec = params.ls_max_iters,params.ls_δ_inc,params.ls_δ_dec
  ξ, ξ_reduce, ξ_reduce_tol = params.ls_ξ, params.ls_ξ_reduce_coef, params.ls_ξ_reduce_abs_tol
  γ_min, γ_max = params.ls_γ_min,params.ls_γ_max

  ls_it = 0; done = false
  ls_saved = save_ls_state!(φ_tmp,m.ls_evolver,φh)
  while !done && (ls_it <= ls_max_iters)
    # Advect & Reinitialise
    φh_trial,evo_cache,reinit_cache = evolve_and_reinit!(
      m.ls_evolver,φh,vel,γ,iszero(it % reinit_mod),evo_cache,reinit_cache)

    if ~ls_enabled || (it <= ls_enable_it)
      φh = φh_trial
      break
    end
    ls_it += 1;

    # Calcuate new objective and constraints
    J_interm, C_interm = evaluate_functionals!(m.problem,φh_trial)

    # Reduce line search parameter if constraints close to saturation
    _ξ = all(Ci -> abs(Ci) < ξ_reduce_tol, C_interm) ? ξ*ξ_reduce : ξ

    # Accept/reject
    if (J_interm < J + _ξ*abs(J)) || (γ <= γ_min)
      γ = min(δ_inc*γ, γ_max)
      done = true
      φh = φh_trial
      print_msg(history,"  Accepted iteration with γ = $(γ) \n";color=:yellow)
    elseif ls_it > ls_max_iters
      γ = max(δ_dec*γ, γ_min)
      done = true
      φh = φh_trial
      print_msg(history,"  Reached max line search iterations, accepting with γ = $(γ) \n";color=:yellow)
    else
      γ = max(δ_dec*γ, γ_min)
      φh = restore_ls_state!(m.ls_evolver,φh_trial,ls_saved)
      print_msg(history,"  Reject iteration with γ = $(γ) \n";color=:red)
    end
  end

  ## Calculate objective, constraints, and shape derivatives after line search
  J, C, dJ, dC = Gridap.evaluate!(m.problem,φh)

  return φh, J, C, dJ, dC, γ, reinit_cache, evo_cache
end

function _linesearch!(m::HilbertianProjection{NoAutoDiff},state,γ)
  it,J,C,θ,dJ,dC,uh,φh,uhd,vel,φ_tmp,_,os_it,reinit_cache,evo_cache = state

  params = m.params; history = m.history
  ls_enabled, ls_enable_it = params.ls_enabled, params.ls_enable_it; reinit_mod = params.reinit_mod
  ls_max_iters,δ_inc,δ_dec = params.ls_max_iters,params.ls_δ_inc,params.ls_δ_dec
  ξ, ξ_reduce, ξ_reduce_tol = params.ls_ξ, params.ls_ξ_reduce_coef, params.ls_ξ_reduce_abs_tol
  γ_min, γ_max = params.ls_γ_min,params.ls_γ_max

  ls_it = 0; done = false
  ls_saved = save_ls_state!(φ_tmp,m.ls_evolver,φh)
  while !done && (ls_it <= ls_max_iters)
    # Advect & Reinitialise
    φh_trial,evo_cache,reinit_cache = evolve_and_reinit!(
      m.ls_evolver,φh,vel,γ,iszero(it % reinit_mod),evo_cache,reinit_cache)

    # Check enabled
    if ~ls_enabled || (it <= ls_enable_it)
      J, C, dJ, dC = Gridap.evaluate!(m.problem,φh_trial)
      return φh_trial, J, C, dJ, dC, γ, reinit_cache, evo_cache
    end
    ls_it += 1;

    # Calcuate new objective and constraints
    J_interm, C_interm, dJ_interm, dC_interm = Gridap.evaluate!(m.problem,φh_trial)

    # Reduce line search parameter if constraints close to saturation
    _ξ = all(Ci -> abs(Ci) < ξ_reduce_tol, C_interm) ? ξ*ξ_reduce : ξ

    # Accept/reject
    if (J_interm < J + _ξ*abs(J)) || (γ <= γ_min)
      γ = min(δ_inc*γ, γ_max)
      done = true
      print_msg(history,"  Accepted iteration with γ = $(γ) \n";color=:yellow)
      φh = φh_trial
      J, C, dJ, dC = J_interm, C_interm, dJ_interm, dC_interm
    elseif ls_it > ls_max_iters
      γ = max(δ_dec*γ, γ_min)
      done = true
      print_msg(history,"  Reached max line search iterations, accepting with γ = $(γ) \n";color=:yellow)
      φh = φh_trial
      J, C, dJ, dC = J_interm, C_interm, dJ_interm, dC_interm
    else
      γ = max(δ_dec*γ, γ_min)
      φh = restore_ls_state!(m.ls_evolver,φh_trial,ls_saved)
      print_msg(history,"  Reject iteration with γ = $(γ) \n";color=:red)
    end
  end

  return φh, J, C, dJ, dC, γ, reinit_cache, evo_cache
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
