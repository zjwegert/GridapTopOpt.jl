module CutFEMEvolveTest
using Test

using GridapTopOpt
using Gridap, Gridap.Geometry, Gridap.Adaptivity
using GridapEmbedded

include("LegacyCutFEMEvolver.jl")

order = 1
n = 50
_model = CartesianDiscreteModel((0,1,0,1),(n,n))
cd = Gridap.Geometry.get_cartesian_descriptor(_model)
base_model = UnstructuredDiscreteModel(_model)
ref_model = refine(base_model, refinement_method = "barycentric")
model = ref_model.model
h = maximum(cd.sizes)

Ω = Triangulation(model)
dΩ = Measure(Ω,2*order)
reffe_scalar = ReferenceFE(lagrangian,Float64,order)
V_φ = TestFESpace(model,reffe_scalar)

φh = interpolate(x->-sqrt((x[1]-0.5)^2+(x[2]-0.5)^2)+0.25,V_φ)

Ωs = EmbeddedCollection(model,φh) do cutgeo,_,_
  Γ = EmbeddedBoundary(cutgeo)
  Γg = GhostSkeleton(cutgeo)
  (;
    :Γ  => Γ,
    :dΓ => Measure(Γ,2*order),
    :n_Γ  => get_normal_vector(Γ), # Note, need to recompute inside obj/constraints to compute derivs
    :Γg => Γg,
    :dΓg => Measure(Γg,2*order),
    :n_Γg => get_normal_vector(Γg)
  )
end

ls_evo = CutFEMEvolver(V_φ,dΩ,h;correct_ls = true,max_steps=10,γg = 0.1)
ls_evo_legacy = LegacyCutFEMEvolver(V_φ,Ωs,dΩ,h;correct_ls = true,max_steps=10,γg = 0.1)
ls_reinit = StabilisedReinitialiser(V_φ,dΩ,h)
evo = LevelSetEvolution(ls_evo,ls_reinit)
evo_legacy = LevelSetEvolution(ls_evo_legacy,ls_reinit)

φ0 = copy(get_free_dof_values(φh))
φh0 = FEFunction(V_φ,φ0)
φ_legacy = copy(get_free_dof_values(φh))
φh_legacy = FEFunction(V_φ,φ_legacy)

velh = interpolate(x->-1,V_φ)
_,cache = evolve!(evo,φh,velh,0.1);
evolve!(evo_legacy,φh_legacy,velh,0.1);

# Legacy
@test get_free_dof_values(φh_legacy) ≈ get_free_dof_values(φh)

# Expected
Δt = 0.1*h
φh_expected_lsf = interpolate(x->-sqrt((x[1]-0.5)^2+(x[2]-0.5)^2)+0.25+evo.evolver.params.max_steps*Δt,V_φ)

# Test advected LSF mataches expected LSF
L2error(u) = sqrt(sum(∫(u ⋅ u)dΩ))
@test L2error(φh_expected_lsf-φh) < 1e-3

# # Test advected LSF mataches original LSF when going backwards
velh = interpolate(x->1,V_φ)
evolve!(evo,φh,velh,0.1,cache)
@test L2error(φh0-φh) < 1e-4

# Check correct_ls_tol: with zero velocity only the correction changes φ
velh_zero = interpolate(x->0.0,V_φ)
k = argmin(abs.(φ0))
evolver = CutFEMEvolver(V_φ,dΩ,h;correct_ls_tol=1e-6,max_steps=1)
φh_tol = FEFunction(V_φ,copy(φ0))
get_free_dof_values(φh_tol)[k] = -1e-8
_,cache_tol = evolve!(evolver,φh_tol,velh_zero,0.1)
@test get_free_dof_values(φh_tol)[k] ≈ -1e-6
get_free_dof_values(φh_tol)[k] = -1e-8
evolve!(evolver,φh_tol,velh_zero,0.1,cache_tol)
@test get_free_dof_values(φh_tol)[k] ≈ -1e-6

# Check order > 1 step size (Δt = γ * hmin / order), tiny γ < Gridap.ODEs.ε, and γ == 0
model_c = CartesianDiscreteModel((0,1,0,1),(4,4))
hc = 0.25
Ωc = Triangulation(model_c)

# Tiny γ where tF < Gridap.ODEs.ε still runs all max_steps substeps (uncached and cached)
V_q1 = TestFESpace(model_c,ReferenceFE(lagrangian,Float64,1))
dΩ_q1 = Measure(Ωc,2)
evo_tiny = CutFEMEvolver(V_q1,dΩ_q1,hc;correct_ls=false,max_steps=2,γg=0.1)
φ_lin = interpolate(x->x[1]-0.5,V_q1)
v_neg = interpolate(x->-1.0,V_q1)
γ_tiny = 4e-14 # Δt = 1e-14, tF = 2e-14 < 100*eps()
@assert 2 * γ_tiny * hc < Gridap.ODEs.ε
φ_ref = copy(get_free_dof_values(φ_lin))
_,cache_tiny = evolve!(evo_tiny,φ_lin,v_neg,γ_tiny)
@test isapprox(get_free_dof_values(φ_lin) .- φ_ref,fill(2e-14,length(φ_ref));atol=2e-14)
φ_ref2 = copy(get_free_dof_values(φ_lin))
evolve!(evo_tiny,φ_lin,v_neg,γ_tiny,cache_tiny)
@test isapprox(get_free_dof_values(φ_lin) .- φ_ref2,fill(2e-14,length(φ_ref2));atol=2e-14)

# γ == 0 leaves φ unchanged (except correct_ls!) and returns a reusable cache
φ_z0 = copy(get_free_dof_values(φ_lin))
_,cache_z = evolve!(evo_tiny,φ_lin,v_neg,0.0)
@test get_free_dof_values(φ_lin) == φ_z0
evolve!(evo_tiny,φ_lin,v_neg,0.0,cache_z)
@test get_free_dof_values(φ_lin) == φ_z0
evolve!(evo_tiny,φ_lin,v_neg,0.1,cache_z)
@test isapprox(get_free_dof_values(φ_lin) .- φ_z0,fill(2*0.1*hc,length(φ_z0));rtol=1e-12)

evo_z_corr = CutFEMEvolver(V_q1,dΩ_q1,hc;correct_ls=true,correct_ls_tol=1e-6,max_steps=1)
φ_zc = interpolate(x->x[1]-0.5,V_q1)
kz = findfirst(iszero,get_free_dof_values(φ_zc))
get_free_dof_values(φ_zc)[kz] = -1e-8
_,cache_zc = evolve!(evo_z_corr,φ_zc,v_neg,0.0)
@test get_free_dof_values(φ_zc)[kz] ≈ -1e-6
get_free_dof_values(φ_zc)[kz] = -1e-8
evolve!(evo_z_corr,φ_zc,v_neg,0.0,cache_zc)
@test get_free_dof_values(φ_zc)[kz] ≈ -1e-6

# order = 2: Δt = γ * hmin / 2 matches FiniteDifferenceEvolver
V_q2 = TestFESpace(model_c,ReferenceFE(lagrangian,Float64,2))
dΩ_q2 = Measure(Ωc,4)
evo_cf_q2 = CutFEMEvolver(V_q2,dΩ_q2,hc;correct_ls=false,max_steps=3,γg=0.1)
evo_fd_q2 = FiniteDifferenceEvolver(FirstOrderStencil(2,Float64),model_c,V_q2;max_steps=3)
φ_cf_q2 = interpolate(x->x[1]-0.5,V_q2)
φ_fd_q2 = interpolate(x->x[1]-0.5,V_q2)
v_q2 = interpolate(x->-1.0,V_q2)
φ_q2_0 = copy(get_free_dof_values(φ_cf_q2))
_,cache_q2 = evolve!(evo_cf_q2,φ_cf_q2,v_q2,0.1)
@test isapprox(get_free_dof_values(φ_cf_q2) .- φ_q2_0,fill(3*0.1*(hc/2),length(φ_q2_0));rtol=1e-12)
# Compare interior DOF (4 nodes from inflow boundary x = 1, before 3-step FD stencil reaches it)
evolve!(evo_fd_q2,φ_fd_q2,v_q2,0.1)
k_int = argmin(abs.(φ_q2_0))
@test isapprox(get_free_dof_values(φ_cf_q2)[k_int],get_free_dof_values(φ_fd_q2)[k_int];rtol=1e-12)
evolve!(evo_cf_q2,φ_cf_q2,v_q2,0.1,cache_q2)
@test isapprox(get_free_dof_values(φ_cf_q2) .- φ_q2_0,fill(6*0.1*(hc/2),length(φ_q2_0));rtol=1e-12)

# MultiLevelSetEvolution: components share global max velocity norm (preserving v₁ : v₂ ratio)
V_mf = MultiFieldFESpace([V_q1,V_q1])
reinits_mf = [StabilisedReinitialiser(V_q1,dΩ_q1,hc) for _ in 1:2]
for reuse_cache in (false,true)
  evos_cf = [CutFEMEvolver(V_q1,dΩ_q1,hc;correct_ls=false,max_steps=2,γg=0.1) for _ in 1:2]
  ls_mf = MultiLevelSetEvolution(evos_cf,reinits_mf,V_mf;reuse_cache)
  φ_mf = interpolate([x->x[1]-0.5,x->x[1]-0.5],V_mf)
  v_mf = interpolate([x->-2.0,x->-0.5],V_mf)
  φ1_0 = copy(get_free_dof_values(φ_mf[1]))
  φ2_0 = copy(get_free_dof_values(φ_mf[2]))
  _,c_mf = evolve!(ls_mf,get_free_dof_values(φ_mf),get_free_dof_values(v_mf),0.1,nothing)
  @test isapprox(get_free_dof_values(φ_mf[1]) .- φ1_0,fill(2*0.1*hc,length(φ1_0));rtol=1e-12)
  @test isapprox(get_free_dof_values(φ_mf[2]) .- φ2_0,fill(0.25*2*0.1*hc,length(φ2_0));rtol=1e-12)
  # Cached call with same ratio
  evolve!(ls_mf,get_free_dof_values(φ_mf),get_free_dof_values(v_mf),0.1,c_mf)
  @test isapprox(get_free_dof_values(φ_mf[1]) .- φ1_0,fill(4*0.1*hc,length(φ1_0));rtol=1e-12)
  @test isapprox(get_free_dof_values(φ_mf[2]) .- φ2_0,fill(0.25*4*0.1*hc,length(φ2_0));rtol=1e-12)
  # One component zero velocity leaves that component unchanged
  v_one_zero = interpolate([x->-2.0,x->0.0],V_mf)
  φ1_prev = copy(get_free_dof_values(φ_mf[1]))
  φ2_prev = copy(get_free_dof_values(φ_mf[2]))
  evolve!(ls_mf,get_free_dof_values(φ_mf),get_free_dof_values(v_one_zero),0.1,c_mf)
  @test isapprox(get_free_dof_values(φ_mf[1]) .- φ1_prev,fill(2*0.1*hc,length(φ1_prev));rtol=1e-12)
  @test get_free_dof_values(φ_mf[2]) == φ2_prev
  # All zero velocities leave both unchanged
  v_all_zero = interpolate([x->0.0,x->0.0],V_mf)
  φ1_prev = copy(get_free_dof_values(φ_mf[1]))
  evolve!(ls_mf,get_free_dof_values(φ_mf),get_free_dof_values(v_all_zero),0.1,c_mf)
  @test get_free_dof_values(φ_mf[1]) == φ1_prev
  @test get_free_dof_values(φ_mf[2]) == φ2_prev
end

# writevtk(
#   Ω,"results/test_evolve",
#   cellfields=[
#   "φh0"=>φh0,"|∇φh0|"=>norm ∘ ∇(φh0),
#   "φh_advect"=>φh,"|∇φh_advect|"=>norm ∘ ∇(φh),
#   "φh_expected_lsf"=>φh_expected_lsf
#   ]
# )

end