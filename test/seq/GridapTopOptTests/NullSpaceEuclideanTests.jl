module NullSpaceEuclideanTests
using Test
using LinearAlgebra, Random
using PartitionedArrays

using GridapTopOpt
using GridapTopOpt: _ns_dual_qp, _ns_psd_solve, _ns_norm_inf

"""
  Tests for the null space method for finite dimensional problems in R^n
  and for the building blocks that are shared with the level-set method.
"""

# Brute force solution of min ½μᵀGμ + qᵀμ s.t. μᵢ ≥ 0 (inequality) by enumerating
# the sets of free variables
function brute_force_qp(G,q,ineq)
  n = length(q)
  best = Inf
  for mask in 0:(2^n-1)
    P = [i for i in 1:n if (mask >> (i-1)) & 1 == 1]
    all(i -> ineq[i] || i in P, 1:n) || continue
    μ = zeros(n)
    isempty(P) || (μ[P] .= -pinv(G[P,P])*q[P])
    all(i -> !ineq[i] || μ[i] >= -1e-10, 1:n) || continue
    best = min(best,0.5*dot(μ,G*μ) + dot(q,μ))
  end
  return best
end

function test_qp()
  Random.seed!(1234)
  for _ in 1:200
    n, nd = rand(1:5), rand(1:6)
    A = randn(n,nd)
    n > 1 && rand() < 0.2 && (A[end,:] .= A[1,:]) # Degenerate (duplicate) constraint
    G, q = A*A', A*randn(nd)
    ineq = rand(Bool,n)
    μ = _ns_dual_qp(G,q,ineq)
    f = 0.5*dot(μ,G*μ) + dot(q,μ)
    fbest = brute_force_qp(G,q,ineq)
    @test all(i -> !ineq[i] || μ[i] >= -1e-12, 1:n)
    @test isapprox(f,fbest;atol=1e-8,rtol=1e-8)
  end

  # Zero gradient constraint is ignored
  μ = _ns_dual_qp([0.0 0.0; 0.0 2.0],[0.0,-1.0],[true,true])
  @test μ ≈ [0.0,0.5]
  # No constraints
  @test isempty(_ns_dual_qp(zeros(0,0),zeros(0),Bool[]))
  true
end

function test_psd_solve()
  # Full rank with very different scalings
  A = [1e3 0 0; 0 1.0 1.0; 0 0 1e-3]
  G = A*A'
  b = G*[1.0,2.0,3.0]
  @test _ns_psd_solve(G,b) ≈ [1.0,2.0,3.0]
  # Rank deficient: minimum norm solution that satisfies the system
  g = [1.0,2.0,3.0]
  G = [g g]'*[g g]
  b = G*[1.0,0.0]
  x = _ns_psd_solve(G,b)
  @test G*x ≈ b
  @test x ≈ [0.5,0.5]
  # Zero matrix
  @test _ns_psd_solve(zeros(2,2),[0.0,0.0]) == zeros(2)
  true
end

function test_norm_inf()
  @test _ns_norm_inf([1.0,-3.0,2.0]) == 3.0
  @test _ns_norm_inf(Float64[]) == 0.0
  with_debug() do distribute
    ranks = distribute(LinearIndices((3,)))
    parts = uniform_partition(ranks,7)
    v = pzeros(parts)
    vals = [1.0,-2.0,3.0,-9.5,4.0,0.5,2.0]
    map(own_values(v),parts) do ov, ids
      ov .= vals[own_to_global(ids)]
    end
    @test _ns_norm_inf(v) == 9.5
  end
  true
end

function test_problems()
  # Unconstrained
  res = nullspace_solve(x -> (x[1]-1)^2 + (x[2]+2)^2,[3.0,3.0])
  @test res.converged
  @test isapprox(res.x,[1.0,-2.0];atol=1e-3)
  @test isempty(res.G) && isempty(res.H) && isempty(res.μ)

  # Equality constraint
  res = nullspace_solve(x -> x[1] + x[2],[2.0,0.5];G=x->x[1]^2+x[2]^2-1)
  @test res.converged
  @test isapprox(res.x,[-1,-1]/sqrt(2);atol=1e-3)
  @test abs(res.G[1]) < 1e-3

  # Equality and inequality constraint, starting at a symmetric point (ξJ ≡ 0 by symmetry)
  res = nullspace_solve(x -> sum(abs2,x),zeros(3);G=x->sum(x)-3,H=x->x[1]-0.5)
  @test res.converged
  @test isapprox(res.x,[0.5,1.25,1.25];atol=1e-3)
  @test res.μ[2] > 0 # inequality is binding

  # Inequality constraints (example from the python documentation)
  J = x -> x[1]^2 + (x[2]+3)^2
  H = x -> [-x[1]^2 + x[2], -x[1] - x[2] - 2]
  for x0 in ([1.0,1.0],[-2.0,-0.5],[2.0,4.0],[0.0,-3.0],[-1.0,-4.0])
    res = nullspace_solve(J,x0;H)
    @test res.converged
    @test isapprox(res.x,[0.5,-2.5];atol=1e-3)
    @test all(res.H .<= 1e-3)
    @test res.μ[1] == 0 && res.μ[2] > 0
  end

  # Interior optimum, inactive inequality constraint
  res = nullspace_solve(x -> (x[1]-0.2)^2 + (x[2]-0.1)^2,[0.8,-0.5];H=x->x[1]^2+x[2]^2-1)
  @test res.converged
  @test isapprox(res.x,[0.2,0.1];atol=1e-3)
  @test iszero(res.μ)

  # Infeasible start for the inequality constraint
  res = nullspace_solve(x -> x[1] + x[2],[3.0,3.0];H=x->x[1]^2+x[2]^2-1)
  @test res.converged
  @test isapprox(res.x,[-1,-1]/sqrt(2);atol=1e-3)

  # Bounds written as inequality constraints
  res = nullspace_solve(x -> (x[1]-2)^2,[0.0];H=x->[x[1]-1,-1-x[1]])
  @test res.converged
  @test isapprox(res.x,[1.0];atol=1e-3)

  # Linearly dependent constraints
  res = nullspace_solve(x -> sum(abs2,x),zeros(3);G=x->[sum(x)-3,2*sum(x)-6])
  @test res.converged
  @test isapprox(res.x,ones(3);atol=1e-3)
  res = nullspace_solve(x -> (x[1]-2)^2,[0.0];H=x->[x[1]-1,x[1]-1])
  @test res.converged
  @test isapprox(res.x,[1.0];atol=1e-3)
  true
end

function test_derivatives()
  J = x -> x[1]^2 + (x[2]+3)^2
  H = x -> [-x[1]^2 + x[2], -x[1] - x[2] - 2]
  res_ad = nullspace_solve(J,[1.0,1.0];H)
  # Analytic derivatives
  res_an = nullspace_solve(J,[1.0,1.0];H,
    dJ=x->[2x[1],2(x[2]+3)],dH=x->[-2x[1] 1.0; -1.0 -1.0])
  @test res_ad.x ≈ res_an.x
  @test res_ad.niter == res_an.niter

  # Scalar constraints and gradient (vector) of a single constraint
  res_s = nullspace_solve(x -> x[1] + x[2],[2.0,0.5];G=x->x[1]^2+x[2]^2-1)
  res_v = nullspace_solve(x -> x[1] + x[2],[2.0,0.5];G=x->[x[1]^2+x[2]^2-1],
    dG=x->[2x[1],2x[2]],dJ=x->[1.0,1.0])
  @test res_s.x ≈ res_v.x
  @test length(res_s.G) == 1
  true
end

function test_interface()
  J = x -> x[1]^2 + (x[2]+3)^2
  H = x -> [-x[1]^2 + x[2], -x[1] - x[2] - 2]
  G = x -> x[1] - 0.25

  opt = EuclideanNullSpace(J,[1.0,1.0];G,H,constraint_names=[:g,:h1,:h2],maxiter=10)
  @test opt isa GridapTopOpt.Optimiser
  h = get_history(opt)
  @test Set(keys(h)) == Set([:J,:g,:h1,:h2,:normξJ,:normv,:dt,:μ_g,:μ_h1,:μ_h2])

  # Iterator protocol: (it,x) is returned and the history has an entry for each iteration
  its = Int[]
  for (it,x) in opt
    push!(its,it)
    @test length(x) == 2
  end
  @test its == collect(0:10)
  @test GridapTopOpt.get_last_iteration(h) == 10
  @test !GridapTopOpt.converged(opt)
  @test length(h[:C,3]) == 3
  @test length(h[:μ,3]) == 3

  # Debug flag also returns the state
  opt = EuclideanNullSpace(J,[1.0,1.0];H,maxiter=2,debug=true)
  vars, state = iterate(opt)
  @test length(vars) == 3
  vars, state = iterate(opt,state)
  @test vars[1] == 1

  # Default names
  opt = EuclideanNullSpace(J,[1.0,1.0];G,H)
  @test :G_1 ∈ keys(get_history(opt)) && :H_1 ∈ keys(get_history(opt)) && :H_2 ∈ keys(get_history(opt))

  # Writing the history
  res = nullspace_solve(J,[1.0,1.0];H,maxiter=5)
  io = IOBuffer()
  write(io,res.history)
  @test startswith(String(take!(io)),"J, H_1, H_2")
  write_history(tempname(),res.history)

  # Initial point that is already optimal and feasible
  res = nullspace_solve(x -> sum(abs2,x),zeros(2))
  @test res.converged && res.niter == 0
  @test res.x == zeros(2)

  # Reaching maxiter
  res = nullspace_solve(J,[1.0,1.0];H,maxiter=3)
  @test !res.converged && res.niter == 3

  # Parameters
  @test_throws AssertionError EuclideanNullSpace(J,[1.0,1.0];dt=0.0)
  @test_throws AssertionError EuclideanNullSpace(J,[1.0,1.0];maxtrials=0)
  @test_throws AssertionError EuclideanNullSpace(J,[1.0,1.0];H,alphas=[1.0])
  @test_throws AssertionError EuclideanNullSpace(J,[1.0,1.0];H,constraint_names=[:a])
  true
end

# The Gauss-Newton step should remove the violation of linear equality constraints
# at the rate prescribed by the ODE and the null space step should not change it
function test_step_properties()
  A = [1.0 2.0 0.0; 0.0 1.0 -1.0]
  b = [0.5,-2.0]
  G = x -> A*x - b
  opt = EuclideanNullSpace(x -> 0.5*sum(abs2,x .- 1),[3.0,-1.0,5.0];G,dG=x->A,maxiter=1,
    alphaJ=0.0,alphaC=Inf)  # ξC only
  h = get_history(opt)
  for _ in opt end
  @test abs(h[:G_1,0]) > 0.1 && abs(h[:G_2,0]) > 0.1
  # G decays by (1 - dt) on each step when only the range space step is used
  @test isapprox(h[:G_1,1],(1-opt.params.dt)*h[:G_1,0];rtol=1e-8)
  @test isapprox(h[:G_2,1],(1-opt.params.dt)*h[:G_2,0];rtol=1e-8)

  # ξJ preserves the equality constraints at first order
  opt = EuclideanNullSpace(x -> 0.5*sum(abs2,x .- 1),[1.0,0.0,1.0];G,dG=x->A,maxiter=1,alphaC=0.0)
  h = get_history(opt)
  for _ in opt end
  @test isapprox(h[:G_1,1],h[:G_1,0];atol=1e-12)
  @test isapprox(h[:G_2,1],h[:G_2,0];atol=1e-12)
  true
end

function test_options()
  J = x -> x[1]^2 + (x[2]+3)^2
  H = x -> [-x[1]^2 + x[2], -x[1] - x[2] - 2]
  xref = [0.5,-2.5]

  for kwargs in (
      (;normalize_tol=1e-7), (;normalize_tol=0.0), (;strict_trial=true), (;active_K=0.0),
      (;active_K=5.0), (;alphas=[1.0,5.0]), (;itnormalisation=5), (;dt=0.5),
      (;alphaJ=0.5,alphaC=0.5,maxiter=3000)
    )
    res = nullspace_solve(J,[1.0,1.0];H,kwargs...)
    @test res.converged
    @test isapprox(res.x,xref;atol=1e-3)
  end

  # Without saturation of the binding constraints, a constraint that is felt from a distance
  # prevents the iterates from reaching the boundary
  res = nullspace_solve(J,[1.0,1.0];H,qp_saturate=false)
  @test norm(res.x - xref) > 0.05
  @test res.H[2] < -0.1 && res.μ[2] > 0
  true
end

function bounds_test_setup(n,m,T=Float64)
  ws = GridapTopOpt.NullSpaceWorkspace(nothing,() -> zeros(T,n),m,T)
  ws.∇J .= randn(n)
  foreach(g -> g .= randn(n),ws.∇C)
  return ws
end

# The implicit treatment of the bounds must agree with the dual QP that contains explicit rows
# ∓eᵢ for the bounds that are felt, and the minimum norm solution of the range space system.
function test_bounded_directions()
  Random.seed!(7)
  T = Float64
  nfail = 0
  for trial in 1:300
    n, m = rand(2:7), rand(0:3)
    ws = bounds_test_setup(n,m)
    lb, ub = zeros(n), ones(n)
    bounds = GridapTopOpt.NullSpaceBounds(lb,ub)
    # Place some coordinates on or near the bounds, and some outside
    x = rand(n)
    for i in 1:n
      r = rand()
      r < 0.25 && (x[i] = 0.0)
      0.25 <= r < 0.5 && (x[i] = 1.0)
      0.5 <= r < 0.6 && (x[i] = 0.04*rand())
      0.6 <= r < 0.7 && (x[i] = 1.0 - 0.04*rand())
      0.7 <= r < 0.75 && (x[i] = -0.1)
      0.75 <= r < 0.8 && (x[i] = 1.1)
    end
    ineq = rand(Bool,m)
    C = randn(m)
    dual_norms = [norm(g,1) for g in ws.∇C]
    qp_saturate = rand(Bool)
    p = (;dt=0.1,active_K=1.0,alphas=rand(m).+0.5,qp_saturate,itnormalisation=1,normalize_tol=-1.0,alphaJ=1.0,alphaC=1.0)
    info = GridapTopOpt.nullspace_directions!(ws,C,ineq,dual_norms,p,0,GridapTopOpt._ns_initial_info(m,T);bounds,x)

    # Reference ξJ: explicit rows for the felt bounds
    eps_b = p.active_K*p.dt
    idxA = [i for i in 1:m if !ineq[i] || C[i] >= -p.active_K*p.dt*dual_norms[i]]
    rows = [ws.∇C[i] for i in idxA]
    rineq = Bool[ineq[i] for i in idxA]
    for i in 1:n
      e = zeros(n); e[i] = 1.0
      x[i] <= lb[i] + eps_b && (push!(rows,-e); push!(rineq,true))
      x[i] >= ub[i] - eps_b && (push!(rows,e); push!(rineq,true))
    end
    ξJ_ref = copy(ws.∇J)
    if !isempty(rows)
      R = reduce(hcat,rows)'
      μ = _ns_dual_qp(R*R',R*ws.∇J,rineq)
      ξJ_ref .+= R'*μ
    end
    ok1 = isapprox(ws.ξJ,ξJ_ref;atol=1e-7,rtol=1e-7)

    # Reference ξC: general rows and the bounds that are fixed
    binding = info.binding
    idxV = [i for i in 1:m if !ineq[i] || C[i] > 0 || (qp_saturate && binding[i])]
    rows = [ws.∇C[i] for i in idxV]
    rhs = Float64[p.alphas[i]*C[i] for i in idxV]
    for i in 1:n
      e = zeros(n); e[i] = 1.0
      if bounds.fix_lb[i]
        push!(rows,-e); push!(rhs,lb[i] - x[i])
      elseif bounds.fix_ub[i]
        push!(rows,e); push!(rhs,x[i] - ub[i])
      end
    end
    # The comparison is only meaningful if the system is consistent (at most n generic rows). Otherwise
    # the bounds are satisfied exactly and the general rows in the least squares sense.
    ξC_ref = isempty(rows) ? zeros(n) : pinv(reduce(hcat,rows)')*rhs
    ok2 = length(rows) > n || isapprox(ws.ξC,ξC_ref;atol=1e-7,rtol=1e-7)

    # Coordinates with binding bounds do not move outwards under ξJ
    ok3 = all(i -> !(bounds.bind_lb[i] || bounds.bind_ub[i]) || ws.ξJ[i] == 0,1:n)
    if !(ok1 && ok2 && ok3)
      nfail += 1
      println("FAIL trial=$trial n=$n m=$m ξJ:$ok1 ξC:$ok2 clip:$ok3")
    end
  end
  @test nfail == 0
  true
end

# Reference solution of min ½‖x - c‖² s.t. ∑x = s, 0 ≤ x ≤ 1: x = clamp(c - λ,0,1)
function reference_projection(c,s)
  f(λ) = sum(clamp.(c .- λ,0.0,1.0)) - s
  lo, hi = minimum(c) - 1.0, maximum(c)
  for _ in 1:200
    mid = (lo + hi)/2
    f(mid) > 0 ? (lo = mid) : (hi = mid)
  end
  return clamp.(c .- (lo + hi)/2,0.0,1.0)
end

function test_bounds()
  # Bounds only (projection onto the box)
  res = nullspace_solve(x -> 0.5*sum(abs2,x .- [2.0,-1.0,0.3]),[0.5,0.5,0.5];lb=0.0,ub=1.0)
  @test res.converged
  @test isapprox(res.x,[1.0,0.0,0.3];atol=1e-4)
  @test isempty(res.G) && isempty(res.H) && isempty(res.μ)

  # Bounds are never violated, and the initial point is projected
  opt = EuclideanNullSpace(x -> 0.5*sum(abs2,x .- [2.0,-1.0,0.3]),[5.0,-3.0,0.5];lb=0.0,ub=1.0,maxiter=30)
  @test opt.x0 == [1.0,0.0,0.5]
  for (it,x) in opt
    @test all(0.0 .<= x .<= 1.0)
  end

  # Bound constraints and history do not contain the bounds
  h = get_history(opt)
  @test Set(keys(h)) == Set([:J,:normξJ,:normv,:dt])

  # One-sided bounds, vector bounds with infinities
  res = nullspace_solve(x -> 0.5*sum(abs2,x .- [2.0,-1.0,0.3]),[0.5,0.5,0.5];lb=0.0)
  @test isapprox(res.x,[2.0,0.0,0.3];atol=1e-4)
  res = nullspace_solve(x -> 0.5*sum(abs2,x .- [2.0,-1.0,0.3]),[0.5,0.5,0.5];ub=[1.0,Inf,0.1])
  @test isapprox(res.x,[1.0,-1.0,0.1];atol=1e-4)
  @test_throws AssertionError EuclideanNullSpace(x -> sum(x),[0.5,0.5];lb=[0.0])
  @test_throws AssertionError EuclideanNullSpace(x -> sum(x),[0.5,0.5];lb=1.0,ub=0.0)

  # Linear objective: the solution is at a vertex and requires the multiplier of the equality
  # constraint to be consistent with the binding bounds
  res = nullspace_solve(x -> sum([1.0,2.0,3.0,4.0] .* x),[0.5,0.5,0.5,0.5];G=x->sum(x)-2,lb=0.0,ub=1.0)
  @test res.converged
  @test isapprox(res.x,[1.0,1.0,0.0,0.0];atol=1e-3)
  @test abs(res.G[1]) < 1e-3

  # Same problem with the bounds as explicit inequality constraints
  Hb = x -> vcat(x .- 1.0,-x)
  res_h = nullspace_solve(x -> sum([1.0,2.0,3.0,4.0] .* x),[0.5,0.5,0.5,0.5];G=x->sum(x)-2,H=Hb)
  @test isapprox(res_h.x,res.x;atol=2e-3)

  # Bounds combined with an inequality constraint
  res = nullspace_solve(x -> sum(abs2,x .- 2.0),[0.5,0.5];H=x->x[1]+x[2]-1.5,lb=0.0,ub=1.0)
  @test res.converged
  @test isapprox(res.x,[0.75,0.75];atol=2e-3)
  @test res.H[1] <= 1e-3

  # Many variables with bounds and a general constraint
  Random.seed!(11)
  n = 3000
  c = 1.5*randn(n) .+ 0.5
  s = 0.4*n
  x_ref = reference_projection(c,s)
  res = nullspace_solve(x -> 0.5*sum(abs2,x .- c),fill(0.4,n);G=x->sum(x)-s,lb=0.0,ub=1.0,maxiter=2000)
  @test res.converged
  @test all(0.0 .<= res.x .<= 1.0)
  @test isapprox(res.x,x_ref;atol=2e-3)
  @test abs(res.G[1]) < 1e-3
  true
end

@testset "bounded directions" begin @test test_bounded_directions() end
@testset "bounds" begin @test test_bounds() end
@testset "dual QP" begin @test test_qp() end
@testset "pseudo-inverse" begin @test test_psd_solve() end
@testset "norms" begin @test test_norm_inf() end
@testset "problems in R^n" begin @test test_problems() end
@testset "options" begin @test test_options() end
@testset "derivatives" begin @test test_derivatives() end
@testset "interface" begin @test test_interface() end
@testset "step properties" begin @test test_step_properties() end

end # module
