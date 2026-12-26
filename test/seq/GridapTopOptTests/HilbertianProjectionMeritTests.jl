module HilbertianProjectionMeritTests

using Test
using LinearAlgebra
using Random
using Gridap
using Gridap.FESpaces
using Gridap.MultiField
using GridapDistributed
using PartitionedArrays
using GridapTopOpt
using GridapTopOpt:
  HilbertianProjectionMeritMap, HilbertianMeritCache, HPModifiedGramSchmidt,
  update_descent_direction!, update_merit_cache!, evaluate_merit,
  project_θ!, compute_α!, _rms_norm,
  AbstractPDEConstrainedFunctionals, AbstractLevelSetEvolution,
  WithAutoDiff, NoAutoDiff,
  evaluate_functionals!, get_state, get_ls_space, get_min_dof_spacing,
  evolve!, reinit!

# ---------------------------------------------------------------------------
# Lightweight mock problem & evolver for deterministic line-search tests
# ---------------------------------------------------------------------------
struct MockPCF{N,F,AJ,AC} <: AbstractPDEConstrainedFunctionals{N}
  eval_fn     :: F
  analytic_dJ :: AJ
  analytic_dC :: AC
  eval_calls  :: Base.RefValue{Int}
  func_calls  :: Base.RefValue{Int}
end

function MockPCF(N::Int, eval_fn; with_ad::Bool=true)
  aJ = with_ad ? nothing : identity
  aC = with_ad ? fill(nothing, N) : fill(identity, N)
  return MockPCF{N,typeof(eval_fn),typeof(aJ),typeof(aC)}(eval_fn, aJ, aC, Ref(0), Ref(0))
end

function Gridap.evaluate!(p::MockPCF, φh)
  p.eval_calls[] += 1
  return p.eval_fn(get_free_dof_values(φh))
end

function GridapTopOpt.evaluate_functionals!(p::MockPCF, φh)
  p.func_calls[] += 1
  J, C, _, _ = p.eval_fn(get_free_dof_values(φh))
  return J, C
end

GridapTopOpt.get_state(::MockPCF) = nothing

struct MockEvolver{S} <: AbstractLevelSetEvolution
  space        :: S
  h_min        :: Float64
  reinit_shift :: Float64
  evolve_calls :: Base.RefValue{Int}
  reinit_calls :: Base.RefValue{Int}
  last_γ       :: Base.RefValue{Float64}
end

MockEvolver(space; h_min=1.0, reinit_shift=0.0) =
  MockEvolver(space, float(h_min), float(reinit_shift), Ref(0), Ref(0), Ref(NaN))

GridapTopOpt.get_ls_space(e::MockEvolver) = e.space
GridapTopOpt.get_min_dof_spacing(e::MockEvolver) = e.h_min

function GridapTopOpt.evolve!(e::MockEvolver, φ, vel, γ, cache=nothing)
  e.evolve_calls[] += 1
  e.last_γ[] = γ
  v_inf = maximum(abs, vel)
  if !iszero(v_inf)
    τ = γ * e.h_min / v_inf
    φ .-= τ .* vel
  end
  return φ, cache
end

function GridapTopOpt.reinit!(e::MockEvolver, φ, cache=nothing)
  e.reinit_calls[] += 1
  if !iszero(e.reinit_shift)
    v = φ isa AbstractVector ? φ : get_free_dof_values(φ)
    v .+= e.reinit_shift
  end
  return φ, cache
end

function make_fe_space(; n=6, with_dirichlet=false)
  model = CartesianDiscreteModel((0,1,0,1), (n,n))
  Ω = Triangulation(model)
  dΩ = Measure(Ω, 2)
  reffe = ReferenceFE(lagrangian, Float64, 1)
  V_φ = TestFESpace(model, reffe)
  V_reg = with_dirichlet ? TestFESpace(model, reffe; dirichlet_tags=["boundary"]) : V_φ
  U_reg = with_dirichlet ? TrialFESpace(V_reg, 0.0) : TrialFESpace(V_reg)
  a_hilb(p, q) = ∫(0.2^2 * ∇(p) ⋅ ∇(q) + p * q)dΩ
  vel_ext = VelocityExtension(a_hilb, U_reg, V_reg)
  return model, V_φ, U_reg, vel_ext
end

# Helper to verify zero allocations in a function barrier
function _bench_merit_update(merit, normsq, θ_norm, denom_J, sα2, λ_eff)
  update_merit_cache!(merit, normsq, θ_norm, denom_J, sα2, λ_eff)
  return @allocated update_merit_cache!(merit, normsq, θ_norm, denom_J, sα2, λ_eff)
end

function _bench_merit_eval(merit, J, C)
  evaluate_merit(merit, J, C)
  return @allocated evaluate_merit(merit, J, C)
end

# ---------------------------------------------------------------------------
# 1. Exact steepest-descent identity & Gram/Lagrange-multiplier consistency
# ---------------------------------------------------------------------------
@testset "Exact steepest-descent property (U_reg == V_φ and U_reg != V_φ)" begin
  for with_dirichlet in (false, true)
    rng = MersenneTwister(42 + Int(with_dirichlet))
    _, V_φ, U_reg, vel_ext = make_fe_space(; n=6, with_dirichlet)
    K = vel_ext.K
    n_reg = num_free_dofs(U_reg)
    n_φ = num_free_dofs(V_φ)
    N = 3

    # Build extended sensitivities directly in U_reg (zero on Dirichlet boundary)
    gJ_reg = randn(rng, n_reg)
    μ_reg = [randn(rng, n_reg) for _ in 1:N]
    # Interpolate into V_φ as update_descent_direction! expects
    dJ = copy(get_free_dof_values(interpolate(FEFunction(U_reg, gJ_reg), V_φ)))
    dC = [copy(get_free_dof_values(interpolate(FEFunction(U_reg, μ), V_φ))) for μ in μ_reg]
    @assert length(dJ) == n_φ

    J0 = 2.75
    C0 = [0.35, -0.2, 0.15]

    for (λ, α_max) in ((0.5, 1.0), (50.0, 1.0), (5.0, 0.4))
      m = HilbertianProjectionMeritMap(N, HPModifiedGramSchmidt(), vel_ext; λ, α_max)
      θ = copy(update_descent_direction!(m, dJ, C0, dC, K, V_φ))
      merit = m.merit

      @test merit.n_act == N
      @test all(merit.active)

      # Gram matrix factorisation: R_act' * R_act == G
      G = [dot(μ_reg[i], K * μ_reg[j]) for i in 1:N, j in 1:N]
      R = UpperTriangular(merit.R_act)
      @test isapprox(Matrix(R)' * Matrix(R), G; rtol=1e-11, atol=1e-12)

      # Least-squares Lagrange multipliers: gJ + ∑ λ_n[i] μ_i ⊥_H μ_j
      proj_gJ = gJ_reg + sum(merit.ζ[i] * μ_reg[i] for i in 1:N)
      for j in 1:N
        @test abs(dot(μ_reg[j], K * proj_gJ)) < 1e-11 * sqrt(G[j,j] * dot(gJ_reg, K * gJ_reg))
      end

      # Velocity norm and directional derivative d_n = -||θ||_H^2 = -1
      θ_norm_H = sqrt(dot(θ, K * θ))
      @test isapprox(θ_norm_H, 1.0; rtol=1e-12)
      @test isapprox(merit.d_n, -θ_norm_H^2; rtol=1e-12)

      # Quadratic functionals matching F'(Ω)(w n) = -⟨g_F, w⟩_H at δ = 0
      H_J = Symmetric(randn(rng, n_reg, n_reg))
      H_C = [Symmetric(randn(rng, n_reg, n_reg)) for _ in 1:N]
      J_fn(δ) = J0 - dot(gJ_reg, K * δ) + 0.5 * dot(δ, H_J * δ)
      C_fn(δ) = [C0[i] - dot(μ_reg[i], K * δ) + 0.5 * dot(δ, H_C[i] * δ) for i in 1:N]

      ε = 1e-6
      # Arbitrary directions w: M'(Ω)(w n) == -⟨θ, w⟩_H
      for _ in 1:3
        w = randn(rng, n_reg)
        fd = (evaluate_merit(merit, J_fn(ε * w), C_fn(ε * w)) -
              evaluate_merit(merit, J_fn(-ε * w), C_fn(-ε * w))) / (2ε)
        @test isapprox(fd, -dot(θ, K * w); rtol=1e-7, atol=1e-8)
      end

      # Exact descent slope along θ: d/dτ M(Ω(τ))|_{τ=0} == d_n
      fd_θ = (evaluate_merit(merit, J_fn(ε * θ), C_fn(ε * θ)) -
              evaluate_merit(merit, J_fn(-ε * θ), C_fn(-ε * θ))) / (2ε)
      @test isapprox(fd_θ, merit.d_n; rtol=1e-7)
    end
  end
end

# ---------------------------------------------------------------------------
# 2. Exact constraint- and objective-scaling invariance
# ---------------------------------------------------------------------------
@testset "Exact scale invariance" begin
  rng = MersenneTwister(123)
  _, V_φ, U_reg, vel_ext = make_fe_space(; n=5)
  K = vel_ext.K
  n = num_free_dofs(U_reg)
  N = 3

  dJ = randn(rng, n)
  dC = [randn(rng, n) for _ in 1:N]
  J0, C0 = 3.1, [0.2, -0.4, 0.1]
  Jt, Ct = 4.5, [0.05, -0.1, 0.25]

  m1 = HilbertianProjectionMeritMap(N, HPModifiedGramSchmidt(), vel_ext; λ=0.8, α_max=1.0)
  θ1 = copy(update_descent_direction!(m1, dJ, C0, dC, K, V_φ))
  M1_0 = evaluate_merit(m1.merit, J0, C0)
  M1_t = evaluate_merit(m1.merit, Jt, Ct)

  # Rescale constraints across 12 orders of magnitude and flip a sign
  # (Keep each constraint normsq well above HPModifiedGramSchmidt's 1e-14 cutoff)
  sC = [1e-4, -1e3, 1e6]
  sJ = 1e5
  dC_s = [sC[i] .* dC[i] for i in 1:N]
  m2 = HilbertianProjectionMeritMap(N, HPModifiedGramSchmidt(), vel_ext; λ=0.8, α_max=1.0)
  θ2 = copy(update_descent_direction!(m2, sJ .* dJ, sC .* C0, dC_s, K, V_φ))
  M2_0 = evaluate_merit(m2.merit, sJ * J0, sC .* C0)
  M2_t = evaluate_merit(m2.merit, sJ * Jt, sC .* Ct)

  @test isapprox(θ2, θ1; rtol=1e-11, atol=1e-12)
  @test isapprox(m2.merit.ζ, (sJ ./ sC) .* m1.merit.ζ; rtol=1e-10)
  @test isapprox(m2.merit.a_J, m1.merit.a_J / sJ; rtol=1e-11)
  @test isapprox(m2.merit.a_C, m1.merit.a_C; rtol=1e-11)
  @test isapprox(m2.merit.d_n, m1.merit.d_n; rtol=1e-12)
  @test isapprox(m2.merit.s_J, sJ * m1.merit.s_J; rtol=1e-11)
  @test isapprox(M2_0, M1_0; rtol=1e-10, atol=1e-10)
  @test isapprox(M2_t, M1_t; rtol=1e-10, atol=1e-10)

  # Scale invariance persists on subsequent calls after s_J is frozen
  θ1_b = copy(update_descent_direction!(m1, 0.25 .* dJ, 0.25 .* C0, dC, K, V_φ))
  θ2_b = copy(update_descent_direction!(m2, (0.25 * sJ) .* dJ, (0.25 .* sC) .* C0, dC_s, K, V_φ))
  @test isapprox(θ2_b, θ1_b; rtol=1e-11, atol=1e-12)
  @test isapprox(m2.merit.d_n, m1.merit.d_n; rtol=1e-12)
end

# ---------------------------------------------------------------------------
# 3. Degenerate, rank-deficient, KKT, extreme-scale, and allocation checks
# ---------------------------------------------------------------------------
@testset "Degenerate and extreme-regime robustness" begin
  rng = MersenneTwister(7)
  _, V_φ, U_reg, vel_ext = make_fe_space(; n=5)
  K = vel_ext.K
  n = num_free_dofs(U_reg)

  # 3a. Linearly dependent and identically zero constraint sensitivities (nullity = 2)
  u1 = randn(rng, n)
  u2 = randn(rng, n)
  dJ = randn(rng, n)
  dC = [u1, -2.5 .* u1, zeros(n), u2]
  C0 = [0.2, -0.5, 0.0, -0.1]
  m = HilbertianProjectionMeritMap(4, HPModifiedGramSchmidt(), vel_ext; λ=1.0, α_max=1.0)
  θ = copy(update_descent_direction!(m, dJ, C0, dC, K, V_φ))
  @test m.merit.active == BitVector([true, false, false, true])
  @test m.merit.n_act == 2
  @test m.merit.ζ[2] == 0.0 && m.merit.ζ[3] == 0.0
  @test all(isfinite, θ) && isfinite(evaluate_merit(m.merit, 1.0, C0))
  # Verify directional derivative matches -||θ||_H^2
  J_fn(δ) = 1.0 - dot(dJ, K * δ)
  C_fn(δ) = [C0[i] - dot(dC[i], K * δ) for i in 1:4]
  ε = 1e-6
  fd = (evaluate_merit(m.merit, J_fn(ε * θ), C_fn(ε * θ)) -
        evaluate_merit(m.merit, J_fn(-ε * θ), C_fn(-ε * θ))) / (2ε)
  @test isapprox(fd, m.merit.d_n; rtol=1e-7)
  @test isapprox(m.merit.d_n, -1.0; rtol=1e-12)

  # 3b. All constraint sensitivities identically zero
  m_z = HilbertianProjectionMeritMap(2, HPModifiedGramSchmidt(), vel_ext; λ=0.5)
  θ_z = copy(update_descent_direction!(m_z, dJ, [1.0, -1.0], [zeros(n), zeros(n)], K, V_φ))
  @test m_z.merit.n_act == 0
  @test all(iszero, m_z.merit.ζ)
  @test isapprox(m_z.merit.d_n, -1.0; rtol=1e-12)
  @test isapprox(evaluate_merit(m_z.merit, 5.0, [99.0, -42.0]), m_z.merit.a_J * 5.0; rtol=1e-12)
  @test all(isfinite, θ_z)

  # 3c. Unconstrained (N = 0), including debug=true (no empty maximum() error)
  m0 = HilbertianProjectionMeritMap(0, HPModifiedGramSchmidt(), vel_ext; λ=0.5, debug=false)
  θ0 = copy(update_descent_direction!(m0, dJ, Float64[], Vector{Float64}[], K, V_φ))
  @test m0.merit.n_act == 0
  @test isapprox(m0.merit.d_n, -1.0; rtol=1e-12)
  @test isapprox(sqrt(dot(θ0, K * θ0)), 1.0; rtol=1e-12)
  @test isapprox(evaluate_merit(m0.merit, 2.5, Float64[]), m0.merit.a_J * 2.5; rtol=1e-12)
  m0_dbg = HilbertianProjectionMeritMap(0, HPModifiedGramSchmidt(), vel_ext; λ=0.5, debug=true)
  redirect_stdout(devnull) do
    @test all(isfinite, update_descent_direction!(m0_dbg, dJ, Float64[], Vector{Float64}[], K, V_φ))
  end

  # 3d. Exactly zero constraint violation C = 0 (no 0/0 NaN)
  mz = HilbertianProjectionMeritMap(2, HPModifiedGramSchmidt(), vel_ext; λ=0.5, α_max=1.0)
  θz = copy(update_descent_direction!(mz, dJ, [0.0, 0.0], [u1, u2], K, V_φ))
  @test all(isfinite, θz)
  @test isapprox(sqrt(dot(θz, K * θz)), 1.0; rtol=1e-12)
  @test isapprox(mz.merit.a_C, 0.5; rtol=1e-12)
  @test isapprox(mz.merit.d_n, -1.0; rtol=1e-12)
  @test isfinite(evaluate_merit(mz.merit, 1.5, [0.0, 0.0]))

  # 3e. Exact KKT stationary point: g_Ω ∈ span{μ_1, μ_2} and C = 0
  dJ_kkt = 1.7 .* u1 .- 0.9 .* u2
  mk = HilbertianProjectionMeritMap(2, HPModifiedGramSchmidt(), vel_ext; λ=0.5)
  θk = copy(update_descent_direction!(mk, dJ_kkt, [0.0, 0.0], [u1, u2], K, V_φ))
  @test all(iszero, θk)
  @test mk.merit.a_J == 0.0
  @test mk.merit.d_n == 0.0
  @test isapprox(mk.merit.ζ, [-1.7, 0.9]; rtol=1e-11)
  @test evaluate_merit(mk.merit, 10.0, [0.0, 0.0]) == 0.0

  # 3f. Collinear objective g_Ω ∈ span{μ_1, μ_2} with C != 0 (θ_norm == 0, pure restoration)
  Ck = [0.1, -0.05]
  θk2 = copy(update_descent_direction!(mk, dJ_kkt, Ck, [u1, u2], K, V_φ))
  @test mk.merit.a_J == 0.0
  @test isapprox(mk.merit.d_n, -dot(θk2, K * θk2); rtol=1e-12)
  @test mk.merit.d_n < 0.0

  # 3g. Zero objective sensitivity dJ = 0 (with C != 0 and C = 0)
  θ_zj = copy(update_descent_direction!(mk, zeros(n), Ck, [u1, u2], K, V_φ))
  @test mk.merit.a_J == 0.0
  @test isapprox(mk.merit.d_n, -dot(θ_zj, K * θ_zj); rtol=1e-12)
  θ_zj0 = copy(update_descent_direction!(mk, zeros(n), [0.0, 0.0], [u1, u2], K, V_φ))
  @test all(iszero, θ_zj0) && mk.merit.d_n == 0.0

  # 3h. Pure constraint-restoration mode (saturated ∑α² = α_max = 1.0)
  mp = HilbertianProjectionMeritMap(2, HPModifiedGramSchmidt(), vel_ext; λ=1e6, α_max=1.0)
  θp = copy(update_descent_direction!(mp, dJ, Ck, [u1, u2], K, V_φ))
  @test mp.merit.a_J == 0.0
  @test isapprox(mp.merit.d_n, -1.0; rtol=1e-12)
  @test evaluate_merit(mp.merit, 1e9, Ck) == evaluate_merit(mp.merit, -1e9, Ck)
  @test all(isfinite, θp)

  # 3i. λ = 0 and α_max = 0 (no NaN, pure projected objective descent)
  for (λ, α_max) in ((0.0, 1.0), (1.0, 0.0))
    ml = HilbertianProjectionMeritMap(2, HPModifiedGramSchmidt(), vel_ext; λ, α_max)
    θl = copy(update_descent_direction!(ml, dJ, Ck, [u1, u2], K, V_φ))
    @test all(isfinite, θl)
    @test ml.merit.a_C == 0.0
    @test isapprox(ml.merit.d_n, -1.0; rtol=1e-12)
    @test isapprox(dot(u1, K * θl), 0.0; atol=1e-12)
    @test isapprox(dot(u2, K * θl), 0.0; atol=1e-12)
  end

  # 3j. Near-feasibility: λ_eff stays bounded by λ (no lower floor on ∑α²)
  C_tiny = [1e-12, -1e-12]
  m_free = HilbertianProjectionMeritMap(2, HPModifiedGramSchmidt(), vel_ext; λ=0.5)
  update_descent_direction!(m_free, dJ, C_tiny, [u1, u2], K, V_φ)
  @test m_free.merit.a_C <= 0.5

  # 3k. Nearly linearly dependent constraints (ill-conditioned R)
  u_near = u1 .+ 1e-5 .* u2
  m_ill = HilbertianProjectionMeritMap(2, HPModifiedGramSchmidt(), vel_ext; λ=0.5)
  θ_ill = copy(update_descent_direction!(m_ill, dJ, [0.1, 0.1], [u1, u_near], K, V_φ))
  @test all(isfinite, θ_ill) && all(isfinite, m_ill.merit.ζ)
  C_ill_fn(δ) = [0.1 - dot(u1, K * δ), 0.1 - dot(u_near, K * δ)]
  fd_ill = (evaluate_merit(m_ill.merit, J_fn(ε * θ_ill), C_ill_fn(ε * θ_ill)) -
            evaluate_merit(m_ill.merit, J_fn(-ε * θ_ill), C_ill_fn(-ε * θ_ill))) / (2ε)
  @test isapprox(fd_ill, m_ill.merit.d_n; rtol=1e-5)

  # 3l. Overflow/underflow safety in compute_α (|C| = 1e200 and 1e-200)
  u_unit = u1 ./ sqrt(dot(u1, K * u1))
  m_big = HilbertianProjectionMeritMap(1, HPModifiedGramSchmidt(), vel_ext; λ=0.5, α_max=1.0)
  θ_big = copy(update_descent_direction!(m_big, dJ, [1e200], [u_unit], K, V_φ))
  @test all(isfinite, θ_big) && isapprox(sqrt(dot(θ_big, K * θ_big)), 1.0; rtol=1e-12)
  @test isapprox(m_big.merit.a_C, 1e-200; rtol=1e-12)
  m_sml = HilbertianProjectionMeritMap(1, HPModifiedGramSchmidt(), vel_ext; λ=0.5, α_max=1.0)
  θ_sml = copy(update_descent_direction!(m_sml, dJ, [1e-200], [u_unit], K, V_φ))
  @test all(isfinite, θ_sml) && isapprox(sqrt(dot(θ_sml, K * θ_sml)), 1.0; rtol=1e-12)

  # 3m. Non-finite trial inputs propagate cleanly (rejectable)
  @test isnan(evaluate_merit(m.merit, NaN, C0))
  @test isnan(evaluate_merit(m.merit, 1.0, [NaN, 0.0, 0.0, 0.0]))
  @test isinf(evaluate_merit(m.merit, Inf, C0))
  @test isinf(evaluate_merit(m.merit, -Inf, C0))

  # 3n. Tuple C input & idempotence of evaluate_merit
  M_vec = evaluate_merit(m.merit, 1.23, C0)
  M_tup = evaluate_merit(m.merit, 1.23, Tuple(C0))
  @test M_vec === M_tup
  @test evaluate_merit(m.merit, 1.23, C0) === M_vec

  # 3o. Float32 kernel arithmetic
  K32 = Matrix{Float32}(I, 4, 4) .+ Float32(0.1)
  merit32 = HilbertianMeritCache(Float32, 2)
  θ32 = Float32[1, -2, 3, 0.5]
  c1_32 = Float32[1, 0, -1, 0]
  c2_32 = Float32[0, 1, 0, 1]
  oc = Gridap.Arrays.return_cache(HPModifiedGramSchmidt(), [c1_32, c2_32], K32)
  dCo32, nsq32, _ = Gridap.Arrays.evaluate!(oc, HPModifiedGramSchmidt(), [c1_32, c2_32], K32)
  aux32 = zeros(Float32, 4)
  θn32 = project_θ!(θ32, dCo32, nsq32, K32, aux32, merit32.p)
  α32, sα2_32, λe32, _ = compute_α!(Float32[0.2, -0.1], dCo32, [c1_32, c2_32], nsq32, K32, aux32, 0.5f0, 1.0f0, merit32.R)
  update_merit_cache!(merit32, nsq32, θn32, θn32, sα2_32, λe32)
  @test evaluate_merit(merit32, 1.0f0, Float32[0.2, -0.1]) isa Float32
  @test isapprox(merit32.d_n, -1.0f0; rtol=1f-5)
  update_merit_cache!(merit32, nsq32, θn32, 2.0f0 * θn32, sα2_32, λe32)
  @test merit32.d_n isa Float32
  @test isapprox(merit32.d_n, -((1.0f0 - sα2_32) * 0.25f0 + sα2_32); rtol=1f-5)

  # 3p. Zero heap allocations in update_merit_cache! and evaluate_merit
  nsq = [1.0, 0.0, 0.0, 2.0]
  @test _bench_merit_update(m.merit, nsq, 1.5, 2.0, 0.25, 0.5) == 0
  @test _bench_merit_eval(m.merit, 1.23, C0) == 0

  # 3q. Frozen s_J shrinks ||θ||_H cleanly, preserves exact d_n and FD derivative, and bounds a_J
  @test_throws AssertionError HilbertianProjectionMeritMap(1, HPModifiedGramSchmidt(), vel_ext; τ_ref=-0.1)
  mf = HilbertianProjectionMeritMap(2, HPModifiedGramSchmidt(), vel_ext; λ=0.5, α_max=1.0)
  # First call with zero projected gradient leaves s_J = 0; next nonzero call freezes s_J
  update_descent_direction!(mf, dJ_kkt, [0.0, 0.0], [u1, u2], K, V_φ)
  @test mf.merit.s_J == 0.0 && mf.merit.v_ref == 0.0
  θ_init = copy(update_descent_direction!(mf, dJ, [0.0, 0.0], [u1, u2], K, V_φ))
  sJ_frozen = mf.merit.s_J
  vref_frozen = mf.merit.v_ref
  aJ_init = mf.merit.a_J
  @test sJ_frozen > 0.0 && vref_frozen == maximum(abs, θ_init)
  @test isapprox(sqrt(dot(θ_init, K * θ_init)), 1.0; rtol=1e-12)
  for fac in (0.2, 1e-3)
    θ_sub = copy(update_descent_direction!(mf, fac .* dJ, [0.0, 0.0], [u1, u2], K, V_φ))
    @test mf.merit.s_J == sJ_frozen && mf.merit.v_ref == vref_frozen
    @test isapprox(mf.merit.a_J, aJ_init; rtol=1e-12)
    @test isapprox(sqrt(dot(θ_sub, K * θ_sub)), fac; rtol=1e-11)
    @test isapprox(mf.merit.d_n, -fac^2; rtol=1e-11)
  end
  # With both shrinking dJ and nonzero C, exact FD directional derivative matches -⟨θ, w⟩_H
  Cs = [0.02, -0.01]
  θ_mix = copy(update_descent_direction!(mf, 0.3 .* dJ, Cs, [u1, u2], K, V_φ))
  @test isapprox(mf.merit.d_n, -dot(θ_mix, K * θ_mix); rtol=1e-12)
  Jm(δ) = 1.0 - 0.3 * dot(dJ, K * δ)
  Cm(δ) = [Cs[1] - dot(u1, K * δ), Cs[2] - dot(u2, K * δ)]
  w_mix = randn(rng, n)
  fd_w = (evaluate_merit(mf.merit, Jm(ε * w_mix), Cm(ε * w_mix)) -
          evaluate_merit(mf.merit, Jm(-ε * w_mix), Cm(-ε * w_mix))) / (2ε)
  @test isapprox(fd_w, -dot(θ_mix, K * w_mix); rtol=1e-7, atol=1e-8)
  # Growing dJ keeps ||θ||_H capped at 1 and leaves s_J unchanged
  θ_grow = copy(update_descent_direction!(mf, 5.0 .* dJ, [0.0, 0.0], [u1, u2], K, V_φ))
  @test mf.merit.s_J == sJ_frozen
  @test isapprox(sqrt(dot(θ_grow, K * θ_grow)), 1.0; rtol=1e-12)
  # Positive τ_ref sets λ_cap = λ * v_ref / τ_ref when unsaturated
  mt = HilbertianProjectionMeritMap(1, HPModifiedGramSchmidt(), vel_ext; λ=0.5, τ_ref=0.01)
  update_descent_direction!(mt, dJ, [0.0], [u_unit], K, V_φ)
  update_descent_direction!(mt, dJ, [1e-6], [u_unit], K, V_φ)
  @test isapprox(mt.merit.a_C, 0.5 * mt.merit.v_ref / 0.01; rtol=1e-12)
end

# ---------------------------------------------------------------------------
# 4. Line-search control flow (WithAutoDiff and NoAutoDiff)
# ---------------------------------------------------------------------------
@testset "Line-search behaviour (WithAutoDiff & NoAutoDiff)" begin
  rng = MersenneTwister(99)
  _, V_φ, U_reg, vel_ext = make_fe_space(; n=4)
  K = vel_ext.K
  n = num_free_dofs(U_reg)
  # Ensure zero Dirichlet BCs so U_reg == V_φ and K^{-1} maps dF -> g_F
  gJ = randn(rng, n)
  gC = randn(rng, n)
  gJ ./= sqrt(dot(gJ, K * gJ))
  gC ./= sqrt(dot(gC, K * gC))

  # 4a. Constructor assertions & deprecation checks
  pcf_dummy = MockPCF(1, φ -> (0.0, [0.0], zeros(n), [zeros(n)]))
  evo_dummy = MockEvolver(V_φ)
  φ0_dummy = zero(V_φ)
  @test_throws AssertionError HilbertianProjectionMerit(pcf_dummy, evo_dummy, vel_ext, φ0_dummy; α_max=-0.1)
  @test_throws AssertionError HilbertianProjectionMerit(pcf_dummy, evo_dummy, vel_ext, φ0_dummy; α_max=1.2)
  @test_throws AssertionError HilbertianProjectionMerit(pcf_dummy, evo_dummy, vel_ext, φ0_dummy; λ=-0.5)
  @test_throws AssertionError HilbertianProjectionMerit(pcf_dummy, evo_dummy, vel_ext, φ0_dummy; ls_δ_dec=0.0)
  @test_throws AssertionError HilbertianProjectionMerit(pcf_dummy, evo_dummy, vel_ext, φ0_dummy; ls_δ_dec=1.0)
  @test_throws AssertionError HilbertianProjectionMerit(pcf_dummy, evo_dummy, vel_ext, φ0_dummy; ls_δ_dec=-0.5)
  @test_throws AssertionError HilbertianProjectionMerit(pcf_dummy, evo_dummy, vel_ext, φ0_dummy; ls_c1=-1e-4)
  @test_throws AssertionError HilbertianProjectionMerit(pcf_dummy, evo_dummy, vel_ext, φ0_dummy; ls_c1=1.0)
  @test_throws AssertionError HilbertianProjectionMerit(pcf_dummy, evo_dummy, vel_ext, φ0_dummy; ls_max_iters=0)
  # Removed kwargs and oscillation-detection field are no longer present
  @test !hasfield(HilbertianProjectionMerit, :has_oscillations)
  for kw in (:α_min => 0.1, :ls_enabled => false, :ls_δ_inc => 1.1, :ls_γ_max => 0.05, :ls_ξ => 0.5,
             :ls_ξ_reduce_coef => 0.1, :ls_ξ_reduce_abs_tol => 0.01,
             :has_oscillations => (args...) -> false, :os_γ_mult => 0.5)
    @test_throws MethodError HilbertianProjectionMerit(pcf_dummy, evo_dummy, vel_ext, φ0_dummy; NamedTuple{(kw.first,)}((kw.second,))...)
  end
  @test_throws MethodError HilbertianProjectionMeritMap(1, HPModifiedGramSchmidt(), vel_ext; α_min=0.1)

  # Default ls_δ_dec is 0.5 and removed params are absent
  opt_def = HilbertianProjectionMerit(pcf_dummy, evo_dummy, vel_ext, φ0_dummy)
  @test !haskey(opt_def.params, :ls_enabled)
  @test !haskey(opt_def.projector.params, :α_min)
  @test opt_def.params.ls_δ_dec == 0.5

  # 4b. Objective increases while constraint improves: merit accepts on first try & keeps γ unchanged
  # Pick gJ = -gC + 0.05 * perp so restoring C > 0 increases J while decreasing merit!
  perp = randn(rng, n)
  perp .-= dot(gC, K * perp) .* gC
  perp ./= sqrt(dot(perp, K * perp))
  gJ_trade = -gC .+ 0.05 .* perp
  dJ_trade = K * gJ_trade
  dC_trade = K * gC
  trade_fn(φ) = (dot(dJ_trade, φ), [0.8 + dot(dC_trade, φ)], copy(dJ_trade), [copy(dC_trade)])
  for with_ad in (true, false)
    pcf = MockPCF(1, trade_fn; with_ad)
    evo = MockEvolver(V_φ; h_min=0.05)
    opt = HilbertianProjectionMerit(pcf, evo, vel_ext, zero(V_φ);
      λ=0.5, α_max=0.5, γ=0.05, ls_enable_it=0, ls_c1=1e-4)
    @test opt isa (with_ad ? HilbertianProjectionMerit{WithAutoDiff} : HilbertianProjectionMerit{NoAutoDiff})
    _, st = iterate(opt)
    J_before, C_before = st.J, copy(st.C)
    merit_snap = deepcopy(opt.projector.merit)
    @test merit_snap.a_J > 0 && merit_snap.a_C > 0
    M_before = evaluate_merit(merit_snap, J_before, C_before)
    _, st = iterate(opt, st)
    @test st.J > J_before                 # objective went up
    @test abs(st.C[1]) < abs(C_before[1]) # constraint improved
    @test evaluate_merit(merit_snap, st.J, st.C) < M_before
    @test isapprox(get_history(opt)[:ΔM, 1], evaluate_merit(merit_snap, st.J, st.C) - M_before; rtol=1e-12)
    @test evo.evolve_calls[] == 1         # accepted on first try
    @test isapprox(get_history(opt)[:γ, 1], 0.05; rtol=1e-12)
    @test isapprox(st.γ, 0.05; rtol=1e-12) # stays fixed at outer γ
    @test evo.reinit_calls[] == 2         # once at it=0, once after acceptance
  end

  # 4c. Backtracking on strongly curved quadratic: halves trial step, resets st.γ to outer γ,
  #     defers reinit! (only 1 call per outer iter), and WithAutoDiff == NoAutoDiff
  stiff = 2e4
  dJ_q = K * gJ
  dC_q = K * gC
  function quad_fn(φ)
    J = dot(dJ_q, φ) + 0.5 * stiff * dot(φ, K * φ)
    C = [0.2 + dot(dC_q, φ)]
    ∇J = dJ_q .+ stiff .* (K * φ)
    return J, C, ∇J, [copy(dC_q)]
  end
  results = Dict{Tuple{Bool,Int},Any}()
  for with_ad in (true, false)
    for reinit_mod in (1, 10)
      pcf = MockPCF(1, quad_fn; with_ad)
      evo = MockEvolver(V_φ; h_min=0.1, reinit_shift=(reinit_mod == 1 ? 1e-5 : 0.0))
      opt = HilbertianProjectionMerit(pcf, evo, vel_ext, zero(V_φ);
        λ=0.5, α_max=0.5, γ=0.1, ls_δ_dec=0.5,
        ls_max_iters=15, ls_enable_it=0, reinit_mod)
      _, st = iterate(opt)
      reinit_0 = evo.reinit_calls[]
      _, st = iterate(opt, st)
      γ_acc = get_history(opt)[:γ, 1]
      @test evo.evolve_calls[] > 1
      @test isapprox(γ_acc, 0.1 * 0.5^(evo.evolve_calls[] - 1); rtol=1e-12)
      @test γ_acc < 0.1
      @test st.γ == 0.1 # reset to outer γ for next iteration
      # Deferred reinit: 1 call if reinit_mod == 1, 0 calls if reinit_mod == 10
      @test evo.reinit_calls[] - reinit_0 == (reinit_mod == 1 ? 1 : 0)
      # NoAutoDiff avoids redundant post-loop evaluate! when reinit! did not run
      if !with_ad
        expected_evals = 1 + evo.evolve_calls[] + (reinit_mod == 1 ? 1 : 0)
        @test pcf.eval_calls[] == expected_evals
      end
      results[(with_ad, reinit_mod)] = (γ_acc, st.J, st.C[1], copy(get_free_dof_values(st.φh)))
    end
  end
  for reinit_mod in (1, 10)
    @test isapprox(results[(true, reinit_mod)][1], results[(false, reinit_mod)][1]; rtol=1e-12)
    @test isapprox(results[(true, reinit_mod)][2], results[(false, reinit_mod)][2]; rtol=1e-12)
    @test isapprox(results[(true, reinit_mod)][3], results[(false, reinit_mod)][3]; rtol=1e-12)
    @test isapprox(results[(true, reinit_mod)][4], results[(false, reinit_mod)][4]; rtol=1e-12)
  end

  # 4d. No zero-step stall when all ls_max_iters trials fail Armijo,
  #     records halved accepted γ and resets st.γ to outer γ
  bad_fn(φ) = (norm(φ) > 0 ? 100.0 : 0.0, [0.1], copy(dJ_q), [copy(dC_q)])
  for with_ad in (true, false)
    pcf = MockPCF(1, bad_fn; with_ad)
    evo = MockEvolver(V_φ; h_min=0.1)
    opt = HilbertianProjectionMerit(pcf, evo, vel_ext, zero(V_φ);
      λ=0.5, γ=0.1, ls_δ_dec=0.5,
      ls_max_iters=3, ls_enable_it=0)
    _, st = iterate(opt)
    _, st = iterate(opt, st)
    @test evo.evolve_calls[] == 3
    @test any(!iszero, get_free_dof_values(st.φh)) # accepted step, did not stall at φ = 0
    @test isapprox(get_history(opt)[:γ, 1], 0.1 * 0.5^2; rtol=1e-12)
    @test st.γ == 0.1
  end

  # 4e. ls_γ_min is removed; when v_inf / v_ref = 0.01, still runs all ls_max_iters halvings
  @test_throws MethodError HilbertianProjectionMerit(MockPCF(1, bad_fn; with_ad=true),
    MockEvolver(V_φ; h_min=0.1), vel_ext, zero(V_φ); ls_γ_min=0.001)
  pcf_sc = MockPCF(1, bad_fn; with_ad=true)
  evo_sc = MockEvolver(V_φ; h_min=0.1)
  opt_sc = HilbertianProjectionMerit(pcf_sc, evo_sc, vel_ext, zero(V_φ);
    λ=0.5, α_max=0.5, γ=0.1, ls_δ_dec=0.5, ls_max_iters=5, ls_enable_it=0)
  _, st = iterate(opt_sc)
  opt_sc.projector.merit.v_ref = 100.0 * maximum(abs, st.θ)
  _, st = iterate(opt_sc, st)
  @test evo_sc.evolve_calls[] == 5
  @test isapprox(get_history(opt_sc)[:γ, 1], 0.5^4 * 0.1; rtol=1e-12) # unscaled logged γ
  @test isapprox(evo_sc.last_γ[], 0.5^4 * 0.001; rtol=1e-12)          # γ_eff-scaled value passed to evolve!
  @test st.γ == 0.1

  # With skip_ls, history still logs unscaled γ while evolve! receives γ_eff
  pcf_sk = MockPCF(1, trade_fn; with_ad=false)
  evo_sk = MockEvolver(V_φ; h_min=0.05)
  opt_sk = HilbertianProjectionMerit(pcf_sk, evo_sk, vel_ext, zero(V_φ);
    γ=0.1, ls_enable_it=1)
  _, st = iterate(opt_sk)
  opt_sk.projector.merit.v_ref = 100.0 * maximum(abs, st.θ)
  _, st = iterate(opt_sk, st)
  @test isapprox(get_history(opt_sk)[:γ, 1], 0.1; rtol=1e-12)
  @test isapprox(evo_sk.last_γ[], 0.001; rtol=1e-12)
  @test st.γ == 0.1

  # 4f. Non-finite trial steps (NaN / +Inf / -Inf): backtracks when smaller step is finite,
  #     reverts to φ_tmp if every trial is non-finite
  for bad_val in (NaN, Inf, -Inf)
    thresh_fn(φ) = norm(φ) > 0.05 ? (bad_val, [0.1], copy(dJ_q), [copy(dC_q)]) :
                                    (dot(dJ_q, φ), [0.1 + dot(dC_q, φ)], copy(dJ_q), [copy(dC_q)])
    pcf_nf = MockPCF(1, thresh_fn; with_ad=false)
    evo_nf = MockEvolver(V_φ; h_min=1.0)
    opt_nf = HilbertianProjectionMerit(pcf_nf, evo_nf, vel_ext, zero(V_φ);
      λ=0.5, γ=0.1, ls_δ_dec=0.5, ls_max_iters=10, ls_enable_it=0)
    _, st = iterate(opt_nf)
    _, st = iterate(opt_nf, st)
    @test isfinite(st.J) && all(isfinite, st.C)
    @test evo_nf.evolve_calls[] > 1
    @test any(!iszero, get_free_dof_values(st.φh))
  end

  always_nan(φ) = norm(φ) > 0 ? (NaN, [0.1], copy(dJ_q), [copy(dC_q)]) :
                                (1.0, [0.1], copy(dJ_q), [copy(dC_q)])
  for with_ad in (true, false)
    pcf_an = MockPCF(1, always_nan; with_ad)
    evo_an = MockEvolver(V_φ; h_min=1.0)
    opt_an = HilbertianProjectionMerit(pcf_an, evo_an, vel_ext, zero(V_φ);
      λ=0.5, γ=0.1, ls_δ_dec=0.5, ls_max_iters=3, ls_enable_it=0)
    _, st = iterate(opt_an)
    _, st = iterate(opt_an, st)
    @test all(iszero, get_free_dof_values(st.φh)) # reverted cleanly instead of accepting NaN
    @test isfinite(st.J) && all(isfinite, st.C)
    @test get_history(opt_an)[:γ, 1] == 0.0
    @test get_history(opt_an)[:ΔM, 1] == 0.0
    @test st.γ == 0.1
  end

  # 4g. Zero velocity accepts cleanly on ls_it == 1 without NaN
  pcf_zv = MockPCF(1, φ -> (1.0, [0.0], zeros(n), [copy(dC_q)]); with_ad=true)
  evo_zv = MockEvolver(V_φ; h_min=0.1)
  opt_zv = HilbertianProjectionMerit(pcf_zv, evo_zv, vel_ext, zero(V_φ);
    λ=0.5, γ=0.05, ls_enable_it=0, converged=_ -> false)
  _, st = iterate(opt_zv)
  _, st = iterate(opt_zv, st)
  @test evo_zv.evolve_calls[] == 1
  @test isfinite(st.J) && isfinite(st.γ)

  # 4h. ls_enable_it defaults to 0; it <= ls_enable_it evolves once and skips line search, then enables at it > ls_enable_it
  pcf_def_ls = MockPCF(1, bad_fn; with_ad=false)
  evo_def_ls = MockEvolver(V_φ; h_min=0.05)
  opt_def_ls = HilbertianProjectionMerit(pcf_def_ls, evo_def_ls, vel_ext, zero(V_φ);
    γ=0.1, ls_max_iters=3)
  @test opt_def_ls.params.ls_enable_it == 0
  _, st = iterate(opt_def_ls)
  _, st = iterate(opt_def_ls, st)
  @test evo_def_ls.evolve_calls[] == 3 # line search active on it = 1 by default

  pcf_dis = MockPCF(1, bad_fn; with_ad=false)
  evo_dis = MockEvolver(V_φ; h_min=0.05)
  opt_dis = HilbertianProjectionMerit(pcf_dis, evo_dis, vel_ext, zero(V_φ);
    ls_enable_it=2, ls_max_iters=3, γ=0.1, converged=_ -> false)
  _, st = iterate(opt_dis)
  _, st = iterate(opt_dis, st) # it = 1 <= 2: skip line search
  @test evo_dis.evolve_calls[] == 1
  @test get_history(opt_dis)[:γ, 1] == 0.1
  _, st = iterate(opt_dis, st) # it = 2 <= 2: skip line search
  @test evo_dis.evolve_calls[] == 2
  @test get_history(opt_dis)[:γ, 2] == 0.1
  _, st = iterate(opt_dis, st) # it = 3 > 2: line search starts
  @test evo_dis.evolve_calls[] == 5
  @test get_history(opt_dis)[:γ, 3] == 0.025

  # 4i. Unconstrained optimiser (N = 0) works end-to-end with merit line search
  pcf_u = MockPCF(0, φ -> (dot(dJ_q, φ), Float64[], copy(dJ_q), Vector{Float64}[]); with_ad=true)
  evo_u = MockEvolver(V_φ; h_min=0.1)
  opt_u = HilbertianProjectionMerit(pcf_u, evo_u, vel_ext, zero(V_φ); γ=0.05, ls_enable_it=0)
  _, st = iterate(opt_u)
  J0_u = st.J
  _, st = iterate(opt_u, st)
  @test st.J < J0_u
  @test evo_u.evolve_calls[] == 1

  # 4j. Multi-field (BlockMultiFieldStyle and consecutive) velocity infinity norm
  for style in (ConsecutiveMultiFieldStyle(), BlockMultiFieldStyle())
    V_mf = MultiFieldFESpace([V_φ, V_φ]; style)
    vel_mf = copy(get_free_dof_values(zero(V_mf)))
    vel_mf .= -2.5
    @test maximum(abs, vel_mf) == 2.5
  end

  # 4k. Averaged L2 step-norm default_hp_converged & convergence on a smooth constrained problem
  pcf_c = MockPCF(1, trade_fn; with_ad=true)
  evo_c = MockEvolver(V_φ; h_min=0.01)
  opt_c = HilbertianProjectionMerit(pcf_c, evo_c, vel_ext, zero(V_φ); γ=0.1, maxiter=30, constraint_names=[:Vol])
  @test_throws MethodError GridapTopOpt.default_hp_converged(opt_c; J_tol=1e-3)
  @test_throws MethodError GridapTopOpt.default_hp_converged(opt_c; M_tol=1e-3)
  @test_throws MethodError GridapTopOpt.default_hp_converged(opt_c; C_tol=1e-3)
  @test !GridapTopOpt.default_hp_converged(opt_c) # niter == -1 before iterate(opt_c)
  iterate(opt_c)
  @test !GridapTopOpt.default_hp_converged(opt_c) # nonzero direction at it == 0
  θ_c = opt_c.projector.caches[1]
  fill!(θ_c, 0.0)
  @test GridapTopOpt.default_hp_converged(opt_c)
  fill!(θ_c, 0.999e-3)
  @test GridapTopOpt.default_hp_converged(opt_c)  # just below default tol = 1e-3
  fill!(θ_c, 1.001e-3)
  @test !GridapTopOpt.default_hp_converged(opt_c) # just above default tol = 1e-3
  fill!(θ_c, 2e-3)
  @test !GridapTopOpt.default_hp_converged(opt_c)
  @test GridapTopOpt.default_hp_converged(opt_c; tol=2.001e-3)
  # Non-uniform vector verifies sqrt(mean(x^2)) rather than raw 2-norm
  fill!(θ_c, 0.0); θ_c[1] = 1e-4
  rms_val = 1e-4 / sqrt(length(θ_c))
  @test GridapTopOpt.default_hp_converged(opt_c; tol=1.001 * rms_val)
  @test !GridapTopOpt.default_hp_converged(opt_c; tol=0.999 * rms_val)
  # Non-finite θ fails convergence cleanly
  θ_c[1] = NaN
  @test !GridapTopOpt.default_hp_converged(opt_c)
  θ_c[1] = Inf
  @test !GridapTopOpt.default_hp_converged(opt_c)
  @test _rms_norm(Float64[]) == 0.0

  # Smooth constrained quadratic: both θ and γ_eff shrink to zero under default settings
  φ_star = fill(1.0, n)
  φ0_smooth = FEFunction(V_φ, copy(φ_star .- 0.05 .* gC .- 0.5 .* perp))
  function smooth_fn(φ)
    r = φ .- φ_star
    Kr = K * r
    return 0.5 * dot(r, Kr), [dot(dC_q, r)], Kr, [copy(dC_q)]
  end
  pcf_s = MockPCF(1, smooth_fn; with_ad=false)
  evo_s = MockEvolver(V_φ; h_min=0.5)
  opt_s = HilbertianProjectionMerit(pcf_s, evo_s, vel_ext, φ0_smooth;
    γ=0.5, ls_enable_it=0, maxiter=150,
    converged=m -> GridapTopOpt.default_hp_converged(m; tol=1e-5))
  for _ in opt_s end
  hs = get_history(opt_s)
  @test GridapTopOpt.converged(opt_s)
  @test hs.niter < 150
  @test abs(hs[:C_1, hs.niter]) < 1e-5
  @test isapprox(hs[:γ, hs.niter], opt_s.params.γ; rtol=1e-12) # logged γ resets to outer γ
  @test evo_s.last_γ[] < 0.01 * opt_s.params.γ               # scaled step passed to evolve! shrinks

  # 4l. HilbertianProjection smoke test (WithAutoDiff & NoAutoDiff)
  leg_fn(φ) = (10.0 + dot(dJ_trade, φ), [0.8 + dot(dC_trade, φ)], copy(dJ_trade), [copy(dC_trade)])
  for with_ad in (true, false)
    pcf_leg = MockPCF(1, leg_fn; with_ad)
    evo_leg = MockEvolver(V_φ; h_min=0.05)
    opt_leg = HilbertianProjection(pcf_leg, evo_leg, vel_ext, zero(V_φ);
      γ=0.05, ls_δ_inc=1.1, ls_γ_max=0.1, ls_ξ=1.0,
      ls_ξ_reduce_coef=0.0025, ls_ξ_reduce_abs_tol=0.01,
      ls_enable_it=0, os_γ_mult=0.5, maxiter=20)
    @test opt_leg isa (with_ad ? HilbertianProjection{WithAutoDiff} : HilbertianProjection{NoAutoDiff})
    @test opt_leg.projector.params.α_min == 0.1
    @test !GridapTopOpt.default_hp_converged(opt_leg; J_tol=1e-2, C_tol=1e-2)
    _, st_leg = iterate(opt_leg)
    _, st_leg = iterate(opt_leg, st_leg)
    @test keys(get_history(opt_leg)) == [:J, :C_1, :γ]
    @test isapprox(st_leg.γ, 0.05 * 1.1; rtol=1e-12)
  end
end

# ---------------------------------------------------------------------------
# 5. Distributed consistency (PartitionedArrays.DebugArray)
# ---------------------------------------------------------------------------
@testset "Distributed merit cache consistency (DebugArray)" begin
  fJ(x) = sin(π * x[1]) * cos(2π * x[2]) + 0.5
  fC1(x) = cos(π * x[1]) + x[2]
  fC2(x) = x[1]^2 - 0.5 * x[2] + 0.2
  C0 = [0.25, -0.15]
  Ct = [0.1, 0.05]

  function build_and_eval(model)
    Ω = Triangulation(model)
    dΩ = Measure(Ω, 2)
    reffe = ReferenceFE(lagrangian, Float64, 1)
    V_φ = TestFESpace(model, reffe)
    V_reg = TestFESpace(model, reffe; dirichlet_tags=["boundary"])
    U_reg = TrialFESpace(V_reg, 0.0)
    vel_ext = VelocityExtension((p, q) -> ∫(0.15^2 * ∇(p) ⋅ ∇(q) + p * q)dΩ, U_reg, V_reg)
    dJ = copy(assemble_vector(v -> ∫(interpolate(fJ, V_φ) * v)dΩ, V_φ))
    dC = [copy(assemble_vector(v -> ∫(interpolate(fC1, V_φ) * v)dΩ, V_φ)),
          copy(assemble_vector(v -> ∫(interpolate(fC2, V_φ) * v)dΩ, V_φ))]
    uhd = zero(V_φ)
    project!(vel_ext, dJ, V_φ, uhd)
    project!(vel_ext, dC, V_φ, uhd)
    m = HilbertianProjectionMeritMap(2, HPModifiedGramSchmidt(), vel_ext; λ=1.0)
    θ = update_descent_direction!(m, dJ, C0, dC, vel_ext.K, V_φ)
    vel = copy(get_free_dof_values(zero(V_φ)))
    interpolate!(FEFunction(U_reg, θ), vel, V_φ)
    return m.merit.ζ, m.merit.a_J, m.merit.a_C, m.merit.d_n,
           evaluate_merit(m.merit, 2.0, C0), evaluate_merit(m.merit, 2.5, Ct),
           maximum(abs, vel), _rms_norm(θ), _rms_norm(vel)
  end

  model_s = CartesianDiscreteModel((0,1,0,1), (6,6))
  λ_s, aJ_s, aC_s, dn_s, M0_s, Mt_s, vinf_s, rmsθ_s, rmsv_s = build_and_eval(model_s)

  with_debug() do distribute
    ranks = distribute(LinearIndices((4,)))
    model_d = CartesianDiscreteModel(ranks, (2,2), (0,1,0,1), (6,6))
    λ_d, aJ_d, aC_d, dn_d, M0_d, Mt_d, vinf_d, rmsθ_d, rmsv_d = build_and_eval(model_d)
    @test isapprox(λ_d, λ_s; rtol=1e-11)
    @test isapprox(aJ_d, aJ_s; rtol=1e-11)
    @test isapprox(aC_d, aC_s; rtol=1e-11)
    @test isapprox(dn_d, dn_s; rtol=1e-12)
    @test isapprox(M0_d, M0_s; rtol=1e-11)
    @test isapprox(Mt_d, Mt_s; rtol=1e-11)
    @test isapprox(vinf_d, vinf_s; rtol=1e-11)
    @test isapprox(rmsθ_d, rmsθ_s; rtol=1e-11)
    @test isapprox(rmsv_d, rmsv_s; rtol=1e-11)

    V_φ_d = TestFESpace(model_d, ReferenceFE(lagrangian, Float64, 1))
    V_mf_d = MultiFieldFESpace([V_φ_d, V_φ_d]; style=BlockMultiFieldStyle())
    vel_mf_d = get_free_dof_values(zero(V_mf_d))
    vel_mf_d .= -2.5
    @test maximum(abs, vel_mf_d) == 2.5
    @test isapprox(_rms_norm(vel_mf_d), 2.5; rtol=1e-12)
  end
end

# ---------------------------------------------------------------------------
# 6. End-to-end PDE topology optimisation smoke test with active line search
# ---------------------------------------------------------------------------
@testset "End-to-end thermal compliance with merit line search" begin
  model = CartesianDiscreteModel((0,1,0,1), (10,10))
  el_Δ = get_el_Δ(model)
  update_labels!(1, model, x -> x[1] ≈ 0.0 && (x[2] <= 0.2 + eps() || x[2] >= 0.8 - eps()), "Gamma_D")
  update_labels!(2, model, x -> x[1] ≈ 1.0 && 0.4 - eps() <= x[2] <= 0.6 + eps(), "Gamma_N")
  Ω = Triangulation(model); Γ_N = BoundaryTriangulation(model; tags="Gamma_N")
  dΩ = Measure(Ω, 2); dΓ_N = Measure(Γ_N, 2); vol_D = sum(∫(1)dΩ)
  reffe = ReferenceFE(lagrangian, Float64, 1)
  V = TestFESpace(model, reffe; dirichlet_tags=["Gamma_D"])
  U = TrialFESpace(V, 0.0); V_φ = TestFESpace(model, reffe)
  V_reg = TestFESpace(model, reffe; dirichlet_tags=["Gamma_N"]); U_reg = TrialFESpace(V_reg, 0.0)
  interp = SmoothErsatzMaterialInterpolation(η = 2 * maximum(el_Δ))
  I_m, DH, ρ = interp.I, interp.DH, interp.ρ
  a(u, v, φ) = ∫((I_m ∘ φ) * ∇(u) ⋅ ∇(v))dΩ
  l(v, φ) = ∫(v)dΓ_N
  J(u, φ) = ∫((I_m ∘ φ) * ∇(u) ⋅ ∇(u))dΩ
  dJ(q, u, φ) = ∫(∇(u) ⋅ ∇(u) * q * (DH ∘ φ) * (norm ∘ ∇(φ)))dΩ
  Vol(u, φ) = ∫(((ρ ∘ φ) - 0.4) / vol_D)dΩ
  dVol(q, u, φ) = ∫(-1 / vol_D * q * (DH ∘ φ) * (norm ∘ ∇(φ)))dΩ
  evo = FiniteDifferenceEvolver(FirstOrderStencil(2, Float64), model, V_φ; max_steps=1)
  reinit = FiniteDifferenceReinitialiser(FirstOrderStencil(2, Float64), model, V_φ; tol=0.02, γ_reinit=0.5)
  ls_evo = LevelSetEvolution(evo, reinit)
  state_map = AffineFEStateMap(a, l, U, V, V_φ)
  α = 0.4 * maximum(el_Δ)
  vel_ext = VelocityExtension((p, q) -> ∫(α^2 * ∇(p) ⋅ ∇(q) + p * q)dΩ, U_reg, V_reg)

  for (pcfs, T_opt) in (
    (PDEConstrainedFunctionals(J, [Vol], state_map; analytic_dJ=dJ, analytic_dC=[dVol]), NoAutoDiff),
    (PDEConstrainedFunctionals(J, [Vol], state_map), WithAutoDiff),
  )
    φh = interpolate(initial_lsf(4, 0.2), V_φ)
    opt = HilbertianProjectionMerit(pcfs, ls_evo, vel_ext, φh;
      γ=0.1, ls_enable_it=0, maxiter=5)
    @test opt isa HilbertianProjectionMerit{T_opt}
    for _ in opt end
    h = get_history(opt)
    @test keys(h) == [:J, :C_1, :γ, :ΔM, :norm_dx]
    @test !(:M in keys(h))
    @test h[:ΔM, 0] == 0.0
    @test all(isfinite, h[:ΔM])
    @test all(isfinite, h[:norm_dx])
    @test all(>=(0.0), h[:norm_dx])
    @test isapprox(h[:norm_dx, h.niter], opt.params.γ * _rms_norm(opt.projector.caches[1]); rtol=1e-12)
    @test all(isfinite, h[:J])
    @test all(isfinite, h[:C_1])
    @test all(g -> 0.0 <= g <= opt.params.γ, h[:γ])
  end

  # Verify :ΔM (and not :M) is recorded in history, verbose output, and write_history
  pcf_hist = PDEConstrainedFunctionals(J, [Vol], state_map; analytic_dJ=dJ, analytic_dC=[dVol])
  φh_hist = interpolate(initial_lsf(4, 0.2), V_φ)
  opt_hist = HilbertianProjectionMerit(pcf_hist, ls_evo, vel_ext, φh_hist;
    γ=0.1, ls_enable_it=0, maxiter=2, verbose=true, constraint_names=[:Vol])
  mktempdir() do tmpdir
    log_path = joinpath(tmpdir, "out.log")
    hist_path = joinpath(tmpdir, "history.txt")
    open(log_path, "w") do io
      redirect_stdout(io) do
        for _ in opt_hist end
      end
    end
    h = get_history(opt_hist)
    @test h[:ΔM, 0] == 0.0
    @test all(isfinite, h[:ΔM])
    write_history(hist_path, h)
    log_txt = read(log_path, String)
    @test occursin("ΔM=", log_txt)
    @test occursin("ΔM = ", log_txt)
    @test occursin("norm_dx=", log_txt)
    @test !occursin(" M=", log_txt)
    @test !occursin(" M = ", log_txt)
    lines = readlines(hist_path)
    @test lines[1] == "J, Vol, γ, ΔM, norm_dx"
    @test length(lines) == 4
  end

  # Default λ = 0.5 reduces volume constraint on a resolved mesh
  model_r = CartesianDiscreteModel((0,1,0,1), (40,40))
  el_Δr = get_el_Δ(model_r)
  update_labels!(1, model_r, x -> x[1] ≈ 0.0 && (x[2] <= 0.2 + eps() || x[2] >= 0.8 - eps()), "Gamma_D")
  update_labels!(2, model_r, x -> x[1] ≈ 1.0 && 0.4 - eps() <= x[2] <= 0.6 + eps(), "Gamma_N")
  Ωr = Triangulation(model_r); Γ_Nr = BoundaryTriangulation(model_r; tags="Gamma_N")
  dΩr = Measure(Ωr, 2); dΓ_Nr = Measure(Γ_Nr, 2); vol_Dr = sum(∫(1)dΩr)
  Vr = TestFESpace(model_r, reffe; dirichlet_tags=["Gamma_D"]); Ur = TrialFESpace(Vr, 0.0)
  V_φr = TestFESpace(model_r, reffe)
  V_regr = TestFESpace(model_r, reffe; dirichlet_tags=["Gamma_N"]); U_regr = TrialFESpace(V_regr, 0.0)
  ir = SmoothErsatzMaterialInterpolation(η = 2 * maximum(el_Δr))
  ar(u, v, φ) = ∫((ir.I ∘ φ) * ∇(u) ⋅ ∇(v))dΩr
  lr(v, φ) = ∫(v)dΓ_Nr
  Jr(u, φ) = ∫((ir.I ∘ φ) * ∇(u) ⋅ ∇(u))dΩr
  dJr(q, u, φ) = ∫(∇(u) ⋅ ∇(u) * q * (ir.DH ∘ φ) * (norm ∘ ∇(φ)))dΩr
  Volr(u, φ) = ∫(((ir.ρ ∘ φ) - 0.4) / vol_Dr)dΩr
  dVolr(q, u, φ) = ∫(-1 / vol_Dr * q * (ir.DH ∘ φ) * (norm ∘ ∇(φ)))dΩr
  evor = FiniteDifferenceEvolver(FirstOrderStencil(2, Float64), model_r, V_φr; max_steps=4)
  reinitr = FiniteDifferenceReinitialiser(FirstOrderStencil(2, Float64), model_r, V_φr; tol=1/200, γ_reinit=0.5)
  ls_evor = LevelSetEvolution(evor, reinitr)
  pcfs_r = PDEConstrainedFunctionals(Jr, [Volr], AffineFEStateMap(ar, lr, Ur, Vr, V_φr);
    analytic_dJ=dJr, analytic_dC=[dVolr])
  αr = 1.6 * maximum(el_Δr)
  vel_extr = VelocityExtension((p, q) -> ∫(αr^2 * ∇(p) ⋅ ∇(q) + p * q)dΩr, U_regr, V_regr)
  opt_r = HilbertianProjectionMerit(pcfs_r, ls_evor, vel_extr, interpolate(initial_lsf(4, 0.2), V_φr);
    γ=0.1, maxiter=10, constraint_names=[:Vol])
  for _ in opt_r end
  hr = get_history(opt_r)
  @test abs(hr[:Vol, hr.niter]) < abs(hr[:Vol, 0]) - 0.02
end

end # module
