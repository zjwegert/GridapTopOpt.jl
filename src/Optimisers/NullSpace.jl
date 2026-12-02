#######################################################################################
# Null space method
#
# Based on the null space gradient flow of Feppon, Allaire and Dapogny (2020),
# https://doi.org/10.1051/cocv/2020015. This is an independent implementation written
# from the published algorithm and the documentation of the `nullspace_optimizer`
# python package.
#
# All operations on the (possibly distributed) design vectors are dot products,
# sparse matrix-vector products and axpy-type updates. The only dense objects are the
# (m × m) Gram matrix of the constraint gradients and the dual QP variables, where
# m is the number of constraints. These are replicated on every rank.
#######################################################################################

############################ Helpers ############################

# `norm(::PVector,Inf)` in PartitionedArrays is not correct for p=Inf, so we use our own.
_ns_norm_inf(x::AbstractVector) = isempty(x) ? zero(eltype(x)) : maximum(abs,x)
function _ns_norm_inf(x::PVector)
  contribs = map(own_values(x)) do v
    isempty(v) ? zero(eltype(v)) : maximum(abs,v)
  end
  return reduce(max,contribs;init=zero(eltype(x)))
end

# Minimum norm solution of G x = b for symmetric positive semi-definite G.
# G is rescaled to unit diagonal so that the rank detection is insensitive to the
# relative scaling of the constraints. Rows/columns with zero diagonal are ignored.
function _ns_psd_solve(G::AbstractMatrix{T},b::AbstractVector{T}) where T
  n = length(b)
  n == 0 && return zeros(T,0)
  d = T[G[i,i] > zero(T) ? inv(sqrt(G[i,i])) : zero(T) for i in 1:n]
  Ĝ = Symmetric(d .* G .* d')
  F = eigen(Ĝ)
  cutoff = eps(T)^T(0.65)*max(maximum(F.values),zero(T))
  b̂ = d .* b
  y = zeros(T,n)
  for k in 1:n
    λ = F.values[k]
    if λ > cutoff
      vk = view(F.vectors,:,k)
      y .+= (dot(vk,b̂)/λ) .* vk
    end
  end
  return d .* y
end

# Solve the unconstrained problem on the passive set.
function _ns_solve_passive!(s,Ĝ,q̂,passive)
  fill!(s,zero(eltype(s)))
  P = findall(passive)
  isempty(P) && return s
  s[P] .= .-_ns_psd_solve(Ĝ[P,P],q̂[P])
  return s
end

"""
    _ns_dual_qp(G,q,ineq) -> μ

Solve the dual quadratic program

    min_μ ½ μᵀGμ + qᵀμ   s.t. μᵢ ≥ 0 for all i with ineq[i] = true,

where `G` is symmetric positive semi-definite. With `G = DC K⁻¹ DCᵀ` and `q = DC K⁻¹ dJ`
this is equivalent to minimising `‖∇J + DCᵀμ‖²_K`, and the null space step is then
`ξ_J = ∇J + DCᵀμ`. We use an active-set method of Lawson-Hanson type starting from
`μ = 0`. Equality constraints are always in the passive (free) set. The problem
is rescaled so that `G` has unit diagonal and constraints with zero gradient are dropped.
"""
function _ns_dual_qp(G::AbstractMatrix{T},q::AbstractVector{T},ineq::AbstractVector{Bool}) where T
  n = length(q)
  μ = zeros(T,n)
  valid = Bool[G[i,i] > zero(T) for i in 1:n]
  any(valid) || return μ
  d = T[valid[i] ? inv(sqrt(G[i,i])) : zero(T) for i in 1:n]
  Ĝ = d .* G .* d'
  q̂ = d .* q

  tol = T(1e-10)*maximum(abs,q̂)
  passive = Bool[valid[i] && !ineq[i] for i in 1:n]
  blocked = falses(n)
  y = zeros(T,n)
  s = zeros(T,n)
  _ns_solve_passive!(y,Ĝ,q̂,passive)

  for _ in 1:(10n+20)
    # Most violated dual feasibility (gradient of the objective) among the inactive set
    w = Ĝ*y .+ q̂
    t, wt = 0, -tol
    for i in 1:n
      if valid[i] && ineq[i] && !passive[i] && !blocked[i] && w[i] < wt
        t, wt = i, w[i]
      end
    end
    t == 0 && break
    passive[t] = true

    for _ in 1:(n+1)
      _ns_solve_passive!(s,Ĝ,q̂,passive)
      bad = findall(i -> passive[i] && ineq[i] && s[i] <= zero(T),1:n)
      if isempty(bad)
        y .= s
        fill!(blocked,false)
        break
      end
      # Move to the boundary of the feasible region and drop the blocking constraint
      α, k = T(Inf), 0
      for i in bad
        denom = y[i] - s[i]
        αi = denom > zero(T) ? y[i]/denom : zero(T)
        if αi < α
          α, k = αi, i
        end
      end
      y .+= α .* (s .- y)
      ytol = T(1e-14)*max(one(T),maximum(y))
      for i in bad
        if i == k || y[i] <= ytol
          y[i] = zero(T)
          passive[i] = false
        end
      end
      # The entering index cannot enter (degenerate case): don't select it again
      (k == t && α <= zero(T)) && (blocked[t] = true)
    end
  end
  return d .* y
end

############################ Workspace ############################

# Holds the vectors required to compute the null space (ξJ) and range space (ξC) steps.
#  - ∇J, ∇C: gradients w.r.t. the inner product K (i.e. K⁻¹dJ, K⁻¹dC).
#  - K∇J, K∇C: K applied to the above (aliases of ∇J, ∇C if K is the identity).
#  - G, q: Gram matrix ⟨∇Cᵢ,∇Cⱼ⟩_K and vector ⟨∇Cᵢ,∇J⟩_K.
struct NullSpaceWorkspace{K,V,T}
  K    :: K
  ∇J   :: V
  ∇C   :: Vector{V}
  K∇J  :: V
  K∇C  :: Vector{V}
  ξJ   :: V
  ξC   :: V
  v    :: V
  G    :: Matrix{T}
  q    :: Vector{T}
end

function NullSpaceWorkspace(K,alloc::Function,m::Int,::Type{T}) where T
  ∇J = alloc()
  V = typeof(∇J)
  ∇C = V[alloc() for _ in 1:m]
  K∇J, K∇C = isnothing(K) ? (∇J,∇C) : (alloc(),V[alloc() for _ in 1:m])
  return NullSpaceWorkspace(K,∇J,∇C,K∇J,K∇C,alloc(),alloc(),alloc(),zeros(T,m,m),zeros(T,m))
end

function _ns_gram!(ws::NullSpaceWorkspace,keep=nothing)
  m = length(ws.∇C)
  if !isnothing(ws.K)
    @assert isnothing(keep) "Masks are only supported for the Euclidean inner product"
    mul!(ws.K∇J,ws.K,ws.∇J)
    for i in 1:m
      mul!(ws.K∇C[i],ws.K,ws.∇C[i])
    end
  end
  for i in 1:m
    ws.q[i] = _ns_mdot(ws.∇C[i],ws.K∇J,keep)
    for j in i:m
      ws.G[i,j] = ws.G[j,i] = _ns_mdot(ws.∇C[i],ws.K∇C[j],keep)
    end
  end
  return ws
end

# Dot product and axpy restricted to the coordinates with `keep[i] = true`
_ns_mdot(a,b,::Nothing) = dot(a,b)
function _ns_mdot(a,b,keep::AbstractVector{Bool})
  s = zero(promote_type(eltype(a),eltype(b)))
  @inbounds for i in eachindex(a,b,keep)
    keep[i] && (s += a[i]*b[i])
  end
  return s
end

function _ns_maxpy!(y,a,x,keep::AbstractVector{Bool})
  @inbounds for i in eachindex(y,x,keep)
    keep[i] && (y[i] += a*x[i])
  end
  return y
end

############################ Bound constraints ############################

# Box constraints `lb ≤ x ≤ ub` for the Euclidean method. As in the python package, each finite
# bound is an inequality constraint (`lbᵢ - xᵢ ≤ 0` and `xᵢ - ubᵢ ≤ 0`) with gradient `∓eᵢ`.
# Since these gradients are orthonormal they are never formed. Instead, a bound that is
# binding in the null space step zeroes the corresponding coordinate of `ξJ`, and a bound that is
# violated or saturated fixes the corresponding coordinate of `ξC`. Only the general constraints
# enter the dense Gram matrix, so the cost does not scale with the number of bounds.
# The remaining fields are masks that are overwritten at each iteration.
struct NullSpaceBounds{T}
  lb      :: Vector{T}
  ub      :: Vector{T}
  felt_lb :: BitVector # bound is within `active_K*dt` of the boundary
  felt_ub :: BitVector
  bind_lb :: BitVector # bound is binding in the dual problem (positive multiplier)
  bind_ub :: BitVector
  fix_lb  :: BitVector # bound is included in the range space step
  fix_ub  :: BitVector
  keep    :: BitVector # coordinates that are free in the step being computed
end

function NullSpaceBounds(lb::Vector{T},ub::Vector{T}) where T
  n = length(lb)
  @assert length(ub) == n "Lower and upper bounds must have the same length"
  @assert all(lb .<= ub) "Lower bounds must not exceed upper bounds"
  masks = ntuple(_ -> falses(n),7)
  return NullSpaceBounds{T}(lb,ub,masks...)
end

_ns_count_bound_binding(b::NullSpaceBounds) = count(b.bind_lb) + count(b.bind_ub)

# Null space step `ξJ` with bound constraints. Writes `ξJ` to `ws.ξJ` and returns the
# multipliers `μ` of the general constraints.
#
# Eliminating the multipliers of the bounds, which are orthonormal, the dual problem is
#   min_μ g(μ) = ½‖Φ(w(μ))‖²,  w(μ) = ∇J + ∑μᵢ∇Cᵢ,  μᵢ ≥ 0 for inequality constraints,
# where Φ sets to zero the entries of `w` that point out of the feasible region at a felt bound
# (the entries with a positive bound multiplier). `g` is convex and C¹ and `ξJ = Φ(w(μ))`.
# For a fixed set `S` of binding bounds, `g` is the quadratic dual objective of the general
# constraints on the coordinates outside `S`. We solve this QP to get a direction, update `S` from
# the new `w`, and use a backtracking line search on `g` to guarantee descent.
function _ns_bounded_ξJ!(ws::NullSpaceWorkspace{<:Any,<:Any,T},b::NullSpaceBounds,x,idxA,ineq,eps_b;
    maxit=100,maxls=40) where T
  m = length(ws.∇C)
  @. b.felt_lb = x <= b.lb + eps_b
  @. b.felt_ub = x >= b.ub - eps_b

  w, w_trial = ws.ξJ, ws.v # `ws.v` is only used as a buffer here
  μ, μ_trial = zeros(T,m), zeros(T,m)
  _ns_bound_w!(w,ws,μ,idxA)
  g = _ns_bound_obj(w,b)

  for _ in 1:maxit
    @. b.bind_lb = b.felt_lb & (w > 0)
    @. b.bind_ub = b.felt_ub & (w < 0)
    @. b.keep = !(b.bind_lb | b.bind_ub)
    _ns_gram!(ws,b.keep)

    μ_qp = zeros(T,m)
    isempty(idxA) || (μ_qp[idxA] .= _ns_dual_qp(ws.G[idxA,idxA],ws.q[idxA],ineq[idxA]))
    d = μ_qp .- μ
    slope = dot(d,ws.q .+ ws.G*μ) # directional derivative of g (≤ 0)
    (-slope <= 1e-14*(1 + g) || _ns_norm_inf(d) <= 1e-13*(1 + _ns_norm_inf(μ))) && break

    t = one(T)
    for _ in 1:maxls
      @. μ_trial = μ + t*d
      _ns_bound_w!(w_trial,ws,μ_trial,idxA)
      g_trial = _ns_bound_obj(w_trial,b)
      if g_trial <= g + 1e-4*t*slope
        copy!(μ,μ_trial); copy!(w,w_trial); g = g_trial
        break
      end
      t /= 2
    end
  end

  @. b.bind_lb = b.felt_lb & (w > 0)
  @. b.bind_ub = b.felt_ub & (w < 0)
  @. w = ifelse(b.bind_lb | b.bind_ub,zero(T),w)
  return μ
end

function _ns_bound_w!(w,ws,μ,idxA)
  copy!(w,ws.∇J)
  for i in idxA
    iszero(μ[i]) || (w .+= μ[i] .* ws.∇C[i])
  end
  return w
end

# ½‖Φ(w)‖² where Φ zeros the entries that point out of the feasible region at a felt bound
function _ns_bound_obj(w,b::NullSpaceBounds)
  s = zero(eltype(w))
  @inbounds for i in eachindex(w)
    wi = w[i]
    (b.felt_lb[i] && wi > 0) && continue
    (b.felt_ub[i] && wi < 0) && continue
    s += wi*wi
  end
  return s/2
end

# Range space step `ξC` with bound constraints. Bounds that are violated (or on the boundary)
# and, if `saturate`, binding bounds are fixed: the minimum norm solution of `DC ξC = α∘C` is
# `ξCᵢ = xᵢ - boundᵢ` on the fixed coordinates, and the Gauss-Newton step of the general
# constraints (with the contribution of the fixed coordinates removed from the right
# hand side) on the remaining ones.
function _ns_bounded_ξC!(ws::NullSpaceWorkspace{<:Any,<:Any,T},b::NullSpaceBounds,x,C,idxV,alphas,saturate) where T
  @. b.fix_lb = (x <= b.lb) | (saturate & b.bind_lb)
  @. b.fix_ub = (x >= b.ub) | (saturate & b.bind_ub)
  @. ws.ξC = ifelse(b.fix_lb,x - b.lb,ifelse(b.fix_ub,x - b.ub,zero(T)))
  @. b.keep = !(b.fix_lb | b.fix_ub)
  isempty(idxV) && return ws.ξC

  _ns_gram!(ws,b.keep)
  rhs = T[alphas[i]*C[i] - dot(ws.∇C[i],ws.ξC) for i in idxV]
  ν = _ns_psd_solve(ws.G[idxV,idxV],rhs)
  for (k,i) in enumerate(idxV)
    iszero(ν[k]) || _ns_maxpy!(ws.ξC,ν[k],ws.∇C[i],b.keep)
  end
  return ws.ξC
end

############################ Null space step ############################

_ns_initial_info(m,T) = (;step=0,normξJ_ref=zero(T),binding=falses(m),μ=zeros(T,m))

"""
    nullspace_directions!(ws,C,ineq,dual_norms,params,step,prev;bounds=nothing,x=nothing)

Compute the null space step `ξJ`, the range space step `ξC` and the combined direction
`v = αJ ξJ + αC ξC` given gradients stored in the workspace `ws`. The next iterate
is then `x - dt*v`. Here `C` are the current values of the constraints,
`ineq` flags the inequality constraints `Cᵢ ≤ 0` (the rest are equality constraints `Cᵢ = 0`),
and `dual_norms[i]` is the dual norm (ℓ¹) of the derivative of `Cᵢ`.

- `ξJ = ∇J + ∑ μᵢ ∇Cᵢ` where `μ` solves a dual QP over equality constraints and
  inequality constraints with `Cᵢ ≥ -ε`, `ε = active_K*dt*‖dCᵢ‖₁`.
- `ξC = ∑ νᵢ ∇Cᵢ` is a Gauss-Newton step for the equality constraints, violated inequality
  constraints and (if `qp_saturate`) the binding inequality constraints (those with `μᵢ > 0`).

If `bounds::NullSpaceBounds` is provided (Euclidean method only) then the box constraints
at `x` are also included, see [`NullSpaceBounds`](@ref).
"""
function nullspace_directions!(ws::NullSpaceWorkspace{<:Any,<:Any,T},C,ineq,dual_norms,p,step,prev;
    bounds=nothing,x=nothing) where T
  m = length(C)

  # ξJ from dual QP over the equality and active inequality constraints
  idxA = findall(i -> !ineq[i] || C[i] >= -p.active_K*p.dt*dual_norms[i],1:m)
  if isnothing(bounds)
    _ns_gram!(ws)
    μ = zeros(T,m)
    isempty(idxA) || (μ[idxA] .= _ns_dual_qp(ws.G[idxA,idxA],ws.q[idxA],ineq[idxA]))
    copy!(ws.ξJ,ws.∇J)
    for i in idxA
      iszero(μ[i]) || (ws.ξJ .+= μ[i] .* ws.∇C[i])
    end
  else
    μ = _ns_bounded_ξJ!(ws,bounds,x,idxA,ineq,p.active_K*p.dt)
  end

  # ξC (Gauss-Newton) for the equality constraints, violated inequality constraints and,
  # if `qp_saturate`, inequality constraints that the QP finds to be binding. The latter
  # allows constraints that are felt from a distance to be driven onto the boundary
  # where the objective pushes against them.
  fill!(ws.ξC,zero(T))
  binding = Bool[ineq[i] && μ[i] > zero(T) for i in 1:m]
  idxV = findall(i -> !ineq[i] || C[i] > 0 || (p.qp_saturate && binding[i]),1:m)
  if isnothing(bounds)
    if !isempty(idxV)
      ν = _ns_psd_solve(ws.G[idxV,idxV],T[p.alphas[i]*C[i] for i in idxV])
      for (k,i) in enumerate(idxV)
        iszero(ν[k]) || (ws.ξC .+= ν[k] .* ws.∇C[i])
      end
    end
  else
    _ns_bounded_ξC!(ws,bounds,x,C,idxV,p.alphas,p.qp_saturate)
  end

  # Scaling: ‖αJ ξJ‖∞ ≤ alphaJ and ‖αC ξC‖∞ ≤ alphaC. ξJ is normalised on the first
  # `itnormalisation` steps (and optionally when the binding set changes), after
  # which the normalisation constant is retained so that the step shrinks as ξJ → 0.
  # If ξJ is at roundoff level relative to the terms that cancel to form it (e.g., at
  # a stationary point or by symmetry) we treat it as zero rather than normalising noise.
  normξJ, normξC = _ns_norm_inf(ws.ξJ), _ns_norm_inf(ws.ξC)
  scaleξJ = _ns_norm_inf(ws.∇J)
  for i in idxA
    iszero(μ[i]) || (scaleξJ += abs(μ[i])*_ns_norm_inf(ws.∇C[i]))
  end
  ξJ_is_zero = normξJ <= sqrt(eps(T))*scaleξJ
  renormalise = !ξJ_is_zero && ((step < p.itnormalisation) || iszero(prev.normξJ_ref))
  if !ξJ_is_zero && !renormalise && p.normalize_tol >= 0 && binding != prev.binding
    renormalise = maximum(abs,μ .- prev.μ;init=zero(T)) > p.normalize_tol
  end
  normξJ_ref = renormalise ? normξJ : prev.normξJ_ref
  αJ = ξJ_is_zero ? zero(T) : T(p.alphaJ)/max(normξJ,normξJ_ref)
  αC = normξC > zero(T) ? min(one(T),T(p.alphaC)/normξC) : zero(T)

  ws.v .= αJ .* ws.ξJ
  ws.v .+= αC .* ws.ξC
  normv = _ns_norm_inf(ws.v)

  nbounds = isnothing(bounds) ? 0 : _ns_count_bound_binding(bounds)
  return (;step,μ,binding,normξJ,normξC,normv,αJ,αC,normξJ_ref,nbounds)
end

# Step acceptance. Non-strict: accept if the objective decreases or the constraint
# violation does not increase. Strict: accept only if the constraint violation does
# not increase (up to the tolerances).
function _ns_violation(C,ineq)
  g2, hmax = 0.0, -Inf
  for i in eachindex(C)
    if ineq[i]
      hmax = max(hmax,C[i])
    else
      g2 += C[i]^2
    end
  end
  return sqrt(g2), hmax
end

function _ns_accept_step(J,C,J_new,C_new,p)
  G, H = _ns_violation(C,p.ineq)
  G_new, H_new = _ns_violation(C_new,p.ineq)
  constraints_ok = (H_new <= max(p.Htol,H)) && (G_new <= max(p.Gtol,G))
  return p.strict_trial ? constraints_ok : (J_new <= J || constraints_ok)
end

function _ns_history(T,constraint_names,maxiter,verbose)
  μ_names = map(n -> Symbol("μ_",n),constraint_names)
  keys = [:J,constraint_names...,:normξJ,:normv,:dt,μ_names...]
  bundles = Dict(:C => constraint_names, :μ => μ_names)
  return OptimiserHistory(T,keys,bundles,maxiter,verbose)
end

_ns_history_values(J,C,info,dt) = (J,C...,info.normξJ,info.normv,dt,info.μ...)

function _ns_debug_msg(history,info,C,ineq)
  nb = info.nbounds > 0 ? ", binding bounds = $(info.nbounds)" : ""
  print_msg(history,@sprintf("  NullSpace: |ξJ|∞ = %.3e, |ξC|∞ = %.3e, αJ = %.3e, αC = %.3e, binding = %s%s\n",
    info.normξJ,info.normξC,info.αJ,info.αC,string(findall(info.binding)),nb);color=:cyan)
end

function _ns_constraint_mask(types,N)
  @assert length(types) == N "Expected $N constraint types, got $(length(types))"
  return Bool[
    t === :inequality ? true : t === :equality ? false :
      throw(ArgumentError("Constraint types must be :equality or :inequality, got :$t"))
    for t in types
  ]
end

function _ns_check_params(;dt,alphaJ,alphaC,itnormalisation,maxtrials,active_K,alphas)
  @assert dt > 0 "dt must be positive"
  @assert alphaJ >= 0 && alphaC >= 0 "alphaJ and alphaC must be non-negative"
  @assert itnormalisation >= 1 "itnormalisation must be at least 1"
  @assert maxtrials >= 1 "maxtrials must be at least 1"
  @assert active_K >= 0 "active_K must be non-negative"
  @assert all(>=(0),alphas) "alphas must be non-negative"
end

############################ Level-set method ############################

# Boundary displacement produced by one call to `evolve!` with γ = 1 and a velocity of
# unit L∞ norm (for a signed distance function). This converts the null space time step
# `dt` to the CFL coefficient `γ` of the evolver, so that the boundary moves a distance of
# approximately `dt*‖v‖∞` per iteration. Evolvers without a specialisation are assumed
# to move the boundary by one grid spacing.
_ns_displacement_per_γ(s::LevelSetEvolution) = _ns_displacement_per_γ(get_evolver(s))
_ns_displacement_per_γ(s::MultiLevelSetEvolution) = minimum(map(_ns_displacement_per_γ,get_evolver(s)))
_ns_displacement_per_γ(s::FiniteDifferenceEvolver) = minimum(s.params.Δ)*s.params.max_steps
_ns_displacement_per_γ(s::CutFEMEvolver) = s.params.hmin*s.params.max_steps
_ns_displacement_per_γ(s) = get_min_dof_spacing(s)

"""
    struct NullSpace <: Optimiser

A null space method as described by Feppon, Allaire and Dapogny, 2020
([link](https://doi.org/10.1051/cocv/2020015)). This follows the algorithm and conventions of the
[`nullspace_optimizer`](https://gitlab.com/florian.feppon/null-space-optimizer) python
package, adapted for level-set methods in GridapTopOpt.

The method solves ``\\min J(\\varphi)`` subject to equality constraints
``C_i(\\varphi) = 0`` and inequality constraints ``C_j(\\varphi) \\leq 0`` by
following the null space gradient flow
``\\dot{\\varphi} = -\\alpha_J\\xi_J(\\varphi) - \\alpha_C\\xi_C(\\varphi)``. Here:

- ``\\xi_J = \\nabla J + \\sum_i\\mu_i\\nabla C_i`` is the *null space step*. It is the best
  feasible descent direction that does not increase the equality constraints and the active
  inequality constraints. The multipliers ``\\mu`` are found by solving a dual quadratic
  program (whose size is the number of equality and active inequality constraints) with
  ``\\mu_i \\geq 0`` for inequality constraints.
- ``\\xi_C = \\sum_i\\nu_i\\nabla C_i`` is a Gauss-Newton *range space step* that
  removes constraint violation. It satisfies ``\\mathrm{D}C\\,\\xi_C = C`` for equality
  constraints and violated inequality constraints.

Gradients ``\\nabla J`` and ``\\nabla C_i`` are obtained from the derivatives by the
Hilbertian extension-regularisation in `vel_ext` (as in the other optimisers), and all
inner products are taken with respect to the discretised inner product `vel_ext.K`.
The steps ``\\xi_J`` and ``\\xi_C`` are computed from the Gram matrix
``\\langle\\nabla C_i,\\nabla C_j\\rangle_K`` of the constraint gradients using only sparse
matrix-vector products and dot products. No dense matrix with one column per degree of
freedom is formed, so the method is applicable to distributed problems.

# Parameters

- `problem::AbstractPDEConstrainedFunctionals`: The objective and constraint setup.
- `ls_evolver::AbstractLevelSetEvolution`: Solver for the evolution and reinitisation equations.
- `vel_ext::AbstractVelocityExtension`: The velocity-extension method for extending
  shape sensitivities onto the computational domain.
- `workspace::NullSpaceWorkspace`: Vectors used to compute the null space and range space steps.
- `history::OptimiserHistory{Float64}`: Historical information for optimisation problem.
- `converged::Function`: A function to check optimiser convergence.
- `params::NamedTuple`: Optimisation parameters.

# History

The history records `J`, the constraints, `normξJ` (``\\|\\xi_J\\|_\\infty``, which tends to zero at a
local minimiser), `normv` (``\\|\\alpha_J\\xi_J+\\alpha_C\\xi_C\\|_\\infty``), `dt` (the time step used
to reach the iterate), and the multipliers `μ_<constraint name>`.
"""
struct NullSpace{A} <: Optimiser
  problem           :: AbstractPDEConstrainedFunctionals
  ls_evolver        :: AbstractLevelSetEvolution
  vel_ext           :: AbstractVelocityExtension
  workspace         :: NullSpaceWorkspace
  uhd_reg
  history           :: OptimiserHistory
  converged         :: Function
  params            :: NamedTuple
  φ0 # TODO: Remove me please

  @doc """
      NullSpace(
        problem    :: AbstractPDEConstrainedFunctionals{N},
        ls_evolver :: AbstractLevelSetEvolution,
        vel_ext    :: AbstractVelocityExtension,
        φ0;
        constraint_types = fill(:equality,N),
        alphaJ = 1.0, alphaC = 1.0, alphas = ones(N), dt = 0.1,
        itnormalisation = 1, normalize_tol = -1.0, active_K = 1.0, qp_saturate = true,
        maxtrials = 3, strict_trial = false, Htol = 1e-3, Gtol = 1e-7, reinit_mod = 1,
        maxiter = 1000, verbose = false, constraint_names = map(i -> Symbol("C_\$i"),1:N),
        converged::Function = default_ns_converged, debug = false
      ) where N

  Create an instance of `NullSpace` with several adjustable defaults.

  # Required

  - `problem::AbstractPDEConstrainedFunctionals{N}`: The objective and constraint setup.
  - `ls_evolver::AbstractLevelSetEvolution`: Solver for the evolution and reinitisation equations.
  - `vel_ext::AbstractVelocityExtension`: The velocity-extension method for extending
    shape sensitivities onto the computational domain.
  - `φ0`: An initial level-set function defined as a FEFunction or GridapDistributed equivalent.

  # Constraints

  - `constraint_types = fill(:equality,N)`: Either `:equality` (``C_i = 0``) or `:inequality`
    (``C_i \\leq 0``) for each constraint. By default all constraints are equality constraints
    consistent with the other optimisers.
  - `constraint_names = map(i -> Symbol("C_\$i"),1:N)`: Constraint names for history output.

  # Algorithm parameters

  - `alphaJ = 1.0`: The scaling `αJ` is chosen such that ``\\|\\alpha_J\\xi_J\\|_\\infty \\leq`` `alphaJ`.
    Equality is enforced for the first `itnormalisation` iterations, after which
    the normalisation constant is fixed and the step decreases as ``\\xi_J\\to0``.
  - `alphaC = 1.0`: The scaling `αC = min(1,alphaC/‖ξC‖∞)` so that ``\\|\\alpha_C\\xi_C\\|_\\infty \\leq`` `alphaC`.
  - `alphas = ones(N)`: Weights on the contribution of each constraint to the Gauss-Newton step ``\\xi_C``.
  - `dt = 0.1`: Time step of the null space flow. As in the python implementation, the boundary moves a distance of
    approximately `dt*‖v‖∞` per iteration, where ``v = \\alpha_J\\xi_J+\\alpha_C\\xi_C``. Internally, the
    level-set function is advected with the unit-normalised direction ``v/\\|v\\|_\\infty`` using the CFL
    coefficient `γ = min(dt*‖v‖∞/s,1)` in `evolve!`, where `s` is the distance moved by the boundary
    in one call to `evolve!` with `γ = 1` (i.e., `s = h*max_steps` for [`FiniteDifferenceEvolver`](@ref) and
    [`CutFEMEvolver`](@ref)). Since the length of the step is proportional to ``\\|v\\|_\\infty``, this
    differs from the `γ` of the other optimisers, which is a CFL coefficient only.
  - `itnormalisation = 1`: Number of iterations in which `ξJ` is normalised.
  - `normalize_tol = -1.0`: If non-negative, `ξJ` is also normalised when the set of binding inequality
    constraints changes and the multipliers change by more than `normalize_tol`.
  - `active_K = 1.0`: Inequality constraint `i` is included in the dual QP when
    `Cᵢ ≥ -active_K*dt*‖dCᵢ‖₁`. This avoids oscillations around active constraints.
  - `qp_saturate = true`: If true, inequality constraints that are binding in the dual QP
    (`μᵢ > 0`) are driven onto their boundary by the Gauss-Newton step `ξC`. Without this, a constraint that is
    felt from a distance would prevent the iterates from reaching the boundary.
  - `reinit_mod = 1`: How often we solve the reinitialisation equation.
  - `maxiter = 1000`: Maximum number of algorithm iterations.
  - `verbose = false`: Verbosity flag.
  - `converged::Function = default_ns_converged`: Convergence criteria.
  - `debug = false`: Debug flag.

  # Trial steps

  After each step we check the new iterate. The step is rejected and retried with the time step halved
  (at most `maxtrials` attempts in total, the last of which is always accepted) if both
  the objective increases and the constraint violation increases. With `strict_trial = true`
  steps are rejected whenever the constraint violation increases, even if the objective decreases.
  Here, the violation does not increase if `max(Cᵢ) ≤ max(Htol,max(Cᵢ_old))`
  over inequality constraints and `‖C‖₂ ≤ max(Gtol,‖C_old‖₂)` over equality constraints.

  # Convergence

  By default, [`default_ns_converged`](@ref) is used. After 10 iterations this returns true if either (i) the relative
  change in the objective over the last 5 iterations is below `J_tol` and the constraints are satisfied to `C_tol`
  (as in [`HilbertianProjection`](@ref)), or (ii) the objective and constraints have stopped changing
  (to `stall_tol`) over the last 5 iterations. The latter occurs when the steps, which decay with the
  null space step and the constraint violation, fall below what the level-set evolution and reinitialisation
  can resolve.

  !!! note
      The python implementation additionally offers alternative QP solvers, norms
      for the normalisation, and other options. Here, the dual QP is solved by an
      internal active-set method and the ``L^\\infty`` norm is used throughout.
  """
  function NullSpace(
    problem    :: AbstractPDEConstrainedFunctionals{N},
    ls_evolver :: AbstractLevelSetEvolution,
    vel_ext    :: AbstractVelocityExtension,
    φ0;
    constraint_types = fill(:equality,N),
    alphaJ = 1.0, alphaC = 1.0, alphas = ones(N), dt = 0.1,
    itnormalisation = 1, normalize_tol = -1.0, active_K = 1.0, qp_saturate = true,
    maxtrials = 3, strict_trial = false, Htol = 1e-3, Gtol = 1e-7, reinit_mod = 1,
    maxiter = 1000, verbose = false, constraint_names = map(i -> Symbol("C_$i"),1:N),
    converged::Function = default_ns_converged, debug = false
  ) where N

    _ns_check_params(;dt,alphaJ,alphaC,itnormalisation,maxtrials,active_K,alphas)
    @assert length(alphas) == N "Expected $N entries in alphas"
    ineq = _ns_constraint_mask(constraint_types,N)

    constraint_names = map(Symbol,constraint_names)
    T = eltype(get_vector_type(get_ls_space(ls_evolver)))
    history = _ns_history(T,constraint_names,maxiter,verbose)

    K = vel_ext.K
    workspace = NullSpaceWorkspace(K,() -> allocate_in_domain(K),N,T)
    uhd_reg = zero(vel_ext.U_reg)

    # Optimisation when not using AD (see HilbertianProjection)
    A = ((typeof(problem.analytic_dJ) <: Function) &&
      all(@. typeof(problem.analytic_dC) <: Function)) ? NoAutoDiff : WithAutoDiff;

    params = (;ineq,alphaJ,alphaC,alphas=T.(alphas),dt,itnormalisation,normalize_tol,active_K,qp_saturate,
      maxtrials,strict_trial,Htol,Gtol,reinit_mod,debug,ls_scale=_ns_displacement_per_γ(ls_evolver))
    new{A}(problem,ls_evolver,vel_ext,workspace,uhd_reg,history,converged,params,φ0)
  end
end

get_history(m::NullSpace) = m.history

function converged(m::NullSpace)
  return m.converged(m)
end

"""
    default_ns_converged(m::NullSpace;J_tol,C_tol,stall_tol) -> Bool

Default convergence criterion for [`NullSpace`](@ref). After 10 iterations this
returns true if either

- the relative change in `J` over the last 5 iterations is below
  `J_tol = 0.2*maximum(get_min_dof_spacing(m.ls_evolver))` and the constraints are
  satisfied to `C_tol = 0.001` (`|Cᵢ| < C_tol` for equality constraints and
  `Cᵢ < C_tol` for inequality constraints), or
- `J` and the constraints have stopped changing (to `stall_tol = 1e-6`) over the
  last 5 iterations.
"""
function default_ns_converged(
  m::NullSpace;
  J_tol = 0.2*maximum(get_min_dof_spacing(m.ls_evolver)),
  C_tol = 0.0001,
  stall_tol = 1e-6
)
  h  = m.history
  it = get_last_iteration(h)
  if it < 10
    return false
  end

  Ji, Ci = h[:J,it], h[:C,it]
  J_prev, C_prev = h[:J,it-5:it], h[:C,it-5:it]
  A = all(J -> abs(Ji - J)/abs(Ji) < J_tol, J_prev)
  B = all(zip(Ci,m.params.ineq)) do (c,is_ineq)
    is_ineq ? c < C_tol : abs(c) < C_tol
  end

  # The iterates no longer change. The null space steps decay with ‖ξJ‖ and the
  # constraint violation, so these can fall below what the level-set evolution and
  # reinitialisation are able to resolve.
  stalled = all(J -> abs(Ji - J) <= stall_tol*abs(Ji), J_prev) &&
    all(zip(Ci,C_prev)) do (c,cs)
      all(x -> abs(c - x) <= stall_tol, cs)
    end
  return stalled || ((it > 10) && A && B)
end

# Regularise the derivatives, form the gradients on the domain of K and compute the direction
function _update_direction!(m::NullSpace,C,dJ,dC,uhd,step,prev)
  ws, params = m.workspace, m.params
  V_φ, U_reg = get_ls_space(m.ls_evolver), m.vel_ext.U_reg

  # Dual norms are computed on the unregularised derivatives
  dual_norms = map(dCi -> norm(dCi,1),dC)

  ## Hilbertian extension-regularisation
  project!(m.vel_ext,dJ,V_φ,uhd)
  isempty(dC) || project!(m.vel_ext,dC,V_φ,uhd)
  _interpolate_onto_rhs!(ws.∇J,U_reg,m.uhd_reg,dJ,V_φ)
  for i in eachindex(dC)
    _interpolate_onto_rhs!(ws.∇C[i],U_reg,m.uhd_reg,dC[i],V_φ)
  end

  info = nullspace_directions!(ws,C,params.ineq,dual_norms,params,step,prev)
  params.debug && _ns_debug_msg(m.history,info,C,params.ineq)
  return info
end

# 0th iteration
function Base.iterate(m::NullSpace)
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

  ## Hilbertian extension-regularisation and null space direction
  info = _update_direction!(m,C,dJ,dC,uhd,0,_ns_initial_info(length(C),eltype(vel)))

  # Update history and build state
  push!(history,_ns_history_values(J,C,info,params.dt))
  state = (;it=1,J,C,uh,φh,uhd,vel,φ_tmp,info,reinit_cache,evo_cache=nothing)
  vars  = params.debug ? (0,uh,φh,state) : (0,uh,φh)
  return vars, state
end

# ith iteration
function Base.iterate(m::NullSpace,state)
  it,J,C,uh,φh,uhd,vel,φ_tmp,info,reinit_cache,evo_cache = state
  history,params = m.history,m.params

  ## Periodicially call GC
  iszero(it % 50) && GC.gc();

  ## Check stopping criteria
  if finished(m)
    return nothing
  end

  ## Advect, reinitialise and check the step
  J, C, dJ, dC, dt, reinit_cache, evo_cache = _ns_step!(m,state)

  ## Hilbertian extension-regularisation and null space direction
  info = _update_direction!(m,C,dJ,dC,uhd,it,info)

  ## Update history and build state
  push!(history,_ns_history_values(J,C,info,dt))
  uh = get_state(m.problem)
  state = (;it=it+1,J,C,uh,φh,uhd,vel,φ_tmp,info,reinit_cache,evo_cache)
  vars  = params.debug ? (it,uh,φh,state) : (it,uh,φh)
  return vars, state
end

# When not using AD, the derivatives are computed along with the functionals in each trial
_ns_evaluate_trial(m::NullSpace{WithAutoDiff},φh) = (evaluate_functionals!(m.problem,φh)...,nothing,nothing)
_ns_evaluate_trial(m::NullSpace{NoAutoDiff},φh) = Gridap.evaluate!(m.problem,φh)
_ns_evaluate_final(m::NullSpace{WithAutoDiff},φh,trial) = Gridap.evaluate!(m.problem,φh)
_ns_evaluate_final(m::NullSpace{NoAutoDiff},φh,trial) = trial

function _ns_step!(m::NullSpace,state)
  it,J,C,_,φh,_,vel,φ_tmp,info,reinit_cache,evo_cache = state
  params, ws = m.params, m.workspace
  V_φ, U_reg = get_ls_space(m.ls_evolver), m.vel_ext.U_reg

  φ = get_free_dof_values(φh)

  # Nothing to do if the direction vanishes (stationary and feasible)
  if iszero(info.normv)
    J, C, dJ, dC = Gridap.evaluate!(m.problem,φh)
    return J, C, dJ, dC, params.dt, reinit_cache, evo_cache
  end

  # Advect using the unit-normalised direction
  copy!(φ_tmp,φ)
  interpolate!(FEFunction(U_reg,ws.v),vel,V_φ)
  vel .*= inv(info.normv)

  dt = params.dt
  local trial
  for ntrial in 1:params.maxtrials
    γ = min(dt*info.normv/params.ls_scale,one(dt))
    _,evo_cache = evolve!(m.ls_evolver,φ,vel,γ,evo_cache)
    if iszero(it % params.reinit_mod)
      _,reinit_cache = reinit!(m.ls_evolver,φ,reinit_cache)
    end

    trial = _ns_evaluate_trial(m,φh)
    if (ntrial == params.maxtrials) || _ns_accept_step(J,C,trial[1],trial[2],params)
      print_msg(m.history,"  Accepted iteration with dt = $(dt) \n";color=:yellow)
      break
    end
    print_msg(m.history,"  Reject iteration with dt = $(dt) \n";color=:red)
    copy!(φ,φ_tmp)
    dt /= 2
  end

  J, C, dJ, dC = _ns_evaluate_final(m,φh,trial)
  return J, C, dJ, dC, dt, reinit_cache, evo_cache
end

############################ Euclidean (R^n) method ############################

_ns_vec(y::Number) = [y]
_ns_vec(y::AbstractVector) = y

_ns_jac(A::AbstractVector,nrows,n) = reshape(A,nrows,n)
_ns_jac(A::AbstractMatrix,nrows,n) = A

"""
    struct EuclideanNullSpace <: Optimiser

The null space method of Feppon, Allaire and Dapogny, 2020
([link](https://doi.org/10.1051/cocv/2020015)) for finite dimensional problems
in ``\\mathbb{R}^n``:

``\\min_{x\\in\\mathbb{R}^n} J(x)\\quad\\text{s.t.}\\quad G_i(x) = 0,\\; H_j(x)\\leq 0``

See [`NullSpace`](@ref) for a description of the algorithm and [`nullspace_solve`](@ref)
for a simple interface that runs the iteration to completion. The inner product is the
Euclidean inner product. The null space step and range space step are computed
using the Gram matrix of the constraint gradients.

The optimiser is an iterator. Iterating yields `(it,x)` (with `(it,x,state)` if `debug=true`)
where `x` is updated in place. The iteration history is available via
[`get_history`](@ref) and contains `J`, the constraints, `normξJ`, `normv`, `dt`, and the multipliers
`μ_<constraint name>`. The first `length(G(x0))` constraints are the equality constraints, followed
by the inequality constraints. Bound constraints `lb ≤ x ≤ ub` can also be provided, see below.
"""
struct EuclideanNullSpace <: Optimiser
  J         :: Function
  G         :: Function
  H         :: Function
  dJ        :: Function
  dG        :: Function
  dH        :: Function
  x0        :: Vector
  nG        :: Int
  nH        :: Int
  bounds    :: Union{Nothing,NullSpaceBounds}
  workspace :: NullSpaceWorkspace
  history   :: OptimiserHistory
  converged :: Function
  params    :: NamedTuple

  @doc """
      EuclideanNullSpace(
        J::Function, x0::AbstractVector;
        G = nothing, H = nothing, dJ = nothing, dG = nothing, dH = nothing, lb = nothing, ub = nothing,
        alphaJ = 1.0, alphaC = 1.0, alphas = nothing, dt = 0.1,
        itnormalisation = 1, normalize_tol = -1.0, active_K = 1.0, qp_saturate = true,
        maxtrials = 3, strict_trial = false, Htol = 1e-3, Gtol = 1e-7, tol = 1e-5,
        maxiter = 4000, verbose = false, constraint_names = nothing,
        converged::Function = default_nse_converged, debug = false
      )

  Create an instance of `EuclideanNullSpace` starting at `x0`.

  # Problem definition

  - `J(x)`: The objective function (returns a scalar).
  - `G(x)`: (Optional) The equality constraints `G(x) = 0` (returns a vector or scalar).
  - `H(x)`: (Optional) The inequality constraints `H(x) ≤ 0` (returns a vector or scalar).
  - `dJ(x)`: (Optional) The gradient of `J` (returns a vector).
  - `dG(x)`, `dH(x)`: (Optional) The Jacobian matrices of `G` and `H` (`size = (p,n)` and `(q,n)`).
  - `lb`, `ub`: (Optional) Lower and upper bounds `lb ≤ x ≤ ub`. Each can be a number, a vector of
    length `n` (use `-Inf` or `Inf` for no bound), or `nothing`.

  Derivatives that are not provided are computed using ForwardDiff, which requires that the
  functions accept arguments of a general number type.

  # Bound constraints

  As in the python package, the bounds are treated as inequality constraints `lbᵢ - xᵢ ≤ 0` and
  `xᵢ - ubᵢ ≤ 0` that are felt within a distance `active_K*dt` of the bound, and the iterate is
  clamped to `[lb,ub]` after every step. The initial point `x0` is projected onto the bounds.
  The bounds do not appear in `G` or `H`, in the history, or in the multipliers.

  The gradients of the bounds are the (orthonormal) unit vectors, so they are not formed.
  Instead, a bound that is binding in the null space step sets the corresponding entry of `ξJ` to zero
  and a bound that is violated, or binding and saturated by `qp_saturate`, is fixed in the range space
  step `ξC`. The dense Gram matrix only involves `G` and `H`, so the cost of the method does not grow
  with the number of bounds and problems with a large number of variables with bounds (e.g.,
  density-based topology optimisation) can be solved. Which bounds are binding is determined by an
  active-set iteration that accounts for the coupling with the multipliers of `G` and `H`.

  # Algorithm parameters

  See [`NullSpace`](@ref) for `alphaJ`, `alphaC`, `alphas`, `dt`, `itnormalisation`,
  `normalize_tol`, `active_K`, `qp_saturate`, `maxtrials`, `strict_trial`, `Htol`, and `Gtol`. Here, a step is
  `x ← x - dt*(αJ ξJ + αC ξC)`, and the constraint violation is measured using all `G` and `H`.

  - `tol = 1e-5`: The default convergence criterion is `‖αJ ξJ + αC ξC‖∞ < tol`.
    This is similar to the python implementation, which uses `‖xₙ₊₁ - xₙ‖₂ < tol*dt`.
  - `maxiter = 4000`: Maximum number of iterations.
  - `constraint_names`: Names for the constraints in the history (equality constraints first).
    Defaults to `G_1,G_2,…,H_1,H_2,…`
  - `converged::Function = default_nse_converged`: Convergence criteria.
  - `verbose = false`: Verbosity flag.
  - `debug = false`: Debug flag.
  """
  function EuclideanNullSpace(
    J::Function, x0::AbstractVector;
    G = nothing, H = nothing, dJ = nothing, dG = nothing, dH = nothing, lb = nothing, ub = nothing,
    alphaJ = 1.0, alphaC = 1.0, alphas = nothing, dt = 0.1,
    itnormalisation = 1, normalize_tol = -1.0, active_K = 1.0, qp_saturate = true,
    maxtrials = 3, strict_trial = false, Htol = 1e-3, Gtol = 1e-7, tol = 1e-5,
    maxiter = 4000, verbose = false, constraint_names = nothing,
    converged::Function = default_nse_converged, debug = false
  )
    T = float(eltype(x0))
    x0 = Vector{T}(x0)
    n = length(x0)

    # Bounds
    bounds = _nse_bounds(lb,ub,n,T)
    isnothing(bounds) || (x0 .= clamp.(x0,bounds.lb,bounds.ub))

    # Fill in derivatives and trivial constraints
    _J = x -> convert(T,J(x))
    _dJ = isnothing(dJ) ? (x -> ForwardDiff.gradient(J,x)) : dJ
    _G, _dG, nG = _nse_constraint(G,dG,x0,n,T)
    _H, _dH, nH = _nse_constraint(H,dH,x0,n,T)

    m = nG + nH
    alphas = isnothing(alphas) ? ones(T,m) : alphas
    @assert length(alphas) == m "Expected $m entries in alphas"
    _ns_check_params(;dt,alphaJ,alphaC,itnormalisation,maxtrials,active_K,alphas)
    ineq = vcat(fill(false,nG),fill(true,nH))

    if isnothing(constraint_names)
      constraint_names = Symbol[Symbol("G_$i") for i in 1:nG]
      append!(constraint_names,Symbol[Symbol("H_$i") for i in 1:nH])
    end
    constraint_names = map(Symbol,constraint_names)
    @assert length(constraint_names) == m "Expected $m constraint names"

    history = _ns_history(T,constraint_names,maxiter,verbose)
    workspace = NullSpaceWorkspace(nothing,() -> zeros(T,n),m,T)
    params = (;ineq,alphaJ,alphaC,alphas=T.(alphas),dt,itnormalisation,normalize_tol,active_K,qp_saturate,
      maxtrials,strict_trial,Htol,Gtol,tol,debug)
    new(_J,_G,_H,_dJ,_dG,_dH,x0,nG,nH,bounds,workspace,history,converged,params)
  end
end

_nse_bound(::Nothing,n,::Type{T},default) where T = fill(T(default),n)
_nse_bound(b::Number,n,::Type{T},_) where T = fill(T(b),n)
function _nse_bound(b::AbstractVector,n,::Type{T},_) where T
  @assert length(b) == n "Bounds must have the same length as x0 ($n), got $(length(b))"
  return Vector{T}(b)
end

function _nse_bounds(lb,ub,n,T)
  (isnothing(lb) && isnothing(ub)) && return nothing
  return NullSpaceBounds(_nse_bound(lb,n,T,-Inf),_nse_bound(ub,n,T,Inf))
end

function _nse_constraint(F,dF,x0,n,T)
  isnothing(F) && return (x -> T[]), (x -> zeros(T,0,n)), 0
  _F = x -> T.(_ns_vec(F(x)))
  p = length(_F(x0))
  _dF = isnothing(dF) ? (x -> ForwardDiff.jacobian(x -> _ns_vec(F(x)),x)) :
    (x -> _ns_jac(dF(x),p,n))
  return _F, _dF, p
end

get_history(m::EuclideanNullSpace) = m.history

function converged(m::EuclideanNullSpace)
  return m.converged(m)
end

"""
    default_nse_converged(m::EuclideanNullSpace;tol=m.params.tol) -> Bool

Default convergence criterion for [`EuclideanNullSpace`](@ref). Returns true if
the step `‖αJ ξJ + αC ξC‖∞` at the current iterate is below `tol`.
"""
function default_nse_converged(m::EuclideanNullSpace;tol=m.params.tol)
  h  = m.history
  it = get_last_iteration(h)
  return (it >= 0) && (h[:normv,it] < tol)
end

# Evaluate the functionals only
function _nse_functionals(m::EuclideanNullSpace,x)
  return m.J(x), vcat(m.G(x),m.H(x))
end

# Evaluate derivatives at `x` and compute the direction given the functionals `J` and `C`
function _nse_update_direction!(m::EuclideanNullSpace,x,J,C,step,prev)
  ws, params = m.workspace, m.params
  copyto!(ws.∇J,m.dJ(x))
  DG, DH = m.dG(x), m.dH(x)
  for i in 1:m.nG
    ws.∇C[i] .= @view DG[i,:]
  end
  for j in 1:m.nH
    ws.∇C[m.nG+j] .= @view DH[j,:]
  end
  dual_norms = map(g -> norm(g,1),ws.∇C)
  info = nullspace_directions!(ws,C,params.ineq,dual_norms,params,step,prev;bounds=m.bounds,x)
  params.debug && _ns_debug_msg(m.history,info,C,params.ineq)
  return info
end

# 0th iteration
function Base.iterate(m::EuclideanNullSpace)
  history, params = m.history, m.params
  x = copy(m.x0)
  T = eltype(x)
  J, C = _nse_functionals(m,x)
  info = _nse_update_direction!(m,x,J,C,0,_ns_initial_info(m.nG+m.nH,T))

  push!(history,_ns_history_values(J,C,info,params.dt))
  state = (;it=1,x,J,C,x_tmp=copy(x),info)
  vars  = params.debug ? (0,x,state) : (0,x)
  return vars, state
end

# ith iteration
function Base.iterate(m::EuclideanNullSpace,state)
  it,x,J,C,x_tmp,info = state
  history, params, ws = m.history, m.params, m.workspace

  ## Check stopping criteria
  if finished(m)
    return nothing
  end

  ## Step with trials
  copy!(x_tmp,x)
  dt = params.dt
  local J_new, C_new
  for ntrial in 1:params.maxtrials
    @. x = x_tmp - dt*ws.v
    isnothing(m.bounds) || (@. x = clamp(x,m.bounds.lb,m.bounds.ub))
    J_new, C_new = _nse_functionals(m,x)
    if (ntrial == params.maxtrials) || _ns_accept_step(J,C,J_new,C_new,params)
      break
    end
    print_msg(history,"  Reject iteration with dt = $(dt) \n";color=:red)
    dt /= 2
  end
  J, C = J_new, C_new

  ## New null space direction
  info = _nse_update_direction!(m,x,J,C,it,info)

  ## Update history and build state
  push!(history,_ns_history_values(J,C,info,dt))
  state = (;it=it+1,x,J,C,x_tmp,info)
  vars  = params.debug ? (it,x,state) : (it,x)
  return vars, state
end

"""
    nullspace_solve(J::Function, x0::AbstractVector; kwargs...) -> NamedTuple

Solve the finite dimensional constrained optimisation problem

``\\min_{x\\in\\mathbb{R}^n} J(x)\\quad\\text{s.t.}\\quad G_i(x) = 0,\\; H_j(x)\\leq 0``

starting from `x0` using the null space method (see [`EuclideanNullSpace`](@ref)).
The keyword arguments are those of [`EuclideanNullSpace`](@ref), which include
the equality constraints `G`, the inequality constraints `H`, and their derivatives
`dJ`, `dG`, `dH`. For example,
```julia
# min x₁² + (x₂+3)² s.t. -x₁² + x₂ ≤ 0 and -x₁ - x₂ - 2 ≤ 0
res = nullspace_solve(x -> x[1]^2 + (x[2]+3)^2, [1.0,1.0];
  H = x -> [-x[1]^2 + x[2], -x[1] - x[2] - 2])
```

The result is a `NamedTuple` with entries

- `x`: The final iterate.
- `J`, `G`, `H`: The objective and constraints at `x`.
- `μ`: The multipliers estimated at `x` (equality constraints first).
- `converged`: Whether the convergence criterion was met before `maxiter` was reached.
- `niter`: The number of iterations performed.
- `history`: The `OptimiserHistory`.
"""
function nullspace_solve(J::Function,x0::AbstractVector;kwargs...)
  opt = EuclideanNullSpace(J,x0;kwargs...)
  x = nothing
  for vars in opt
    x = vars[2]
  end
  h = get_history(opt)
  it = get_last_iteration(h)
  x = copy(x)
  Jx, Cx = _nse_functionals(opt,x)
  μ = collect(h[:μ,it])
  return (;x,J=Jx,G=Cx[1:opt.nG],H=Cx[opt.nG+1:end],μ,converged=converged(opt),niter=it,history=h)
end
