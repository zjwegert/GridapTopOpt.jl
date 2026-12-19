module BodyFittedMmgTests

using Test
using Gridap, Gridap.Geometry
using GridapTopOpt
using GridapMmg

function build_mmg_problem(;constrained::Bool=true)
  mmg_kwargs = (;
    interface = "interface",
    inside = "in",
    outside = "out",
    hmin = 0.02,
    hmax = 0.08,
    hausd = 1e-3,
    verbose = -1
  )
  xmax = ymax = 1.0
  prop_Γ_D = 0.2
  prop_Γ_N = 0.2
  order = 1
  κ = 1.0
  vf = 0.4
  α = 0.08

  model0 = simplexify(CartesianDiscreteModel((0,xmax,0,ymax),(25,25)))
  f_Γ_D(x) = (x[1] ≈ 0.0 && (x[2] <= ymax*prop_Γ_D + eps() ||
      x[2] >= ymax - ymax*prop_Γ_D - eps()))
  f_Γ_N(x) = (x[1] ≈ xmax && ymax/2 - ymax*prop_Γ_N/2 - eps() <= x[2] <=
      ymax/2 + ymax*prop_Γ_N/2 + eps())
  update_labels!(1,model0,f_Γ_D,"Gamma_D")
  update_labels!(2,model0,f_Γ_N,"Gamma_N")

  reffe_scalar = ReferenceFE(lagrangian,Float64,order)
  reffe_vec = ReferenceFE(lagrangian,VectorValue{2,Float64},order)

  msh_data = MmgCollection(mmg_kwargs,model0,initial_lsf(4,0.2)) do model
    V_φ = TestFESpace(model,reffe_scalar)
    V_φ_constrained = TestFESpace(model,reffe_scalar;dirichlet_tags=mmg_kwargs.interface)
    V_x = TestFESpace(model,reffe_vec)
    V_β = TestFESpace(model,reffe_vec)
    V_reg = TestFESpace(model,reffe_vec;dirichlet_tags=["Gamma_D","Gamma_N"])
    U_reg = TrialFESpace(V_reg,VectorValue(0.0,0.0))
    M = Triangulation(model)
    Ω_in = Triangulation(model;tags=mmg_kwargs.inside)
    Ω_out = Triangulation(model;tags=mmg_kwargs.outside)
    Γ = Interface(Ω_in,Ω_out)
    Γ_N = BoundaryTriangulation(model;tags="Gamma_N")
    Γg = SkeletonTriangulation(model)
    (;
      :V_φ => V_φ, :V_φ_constrained => V_φ_constrained,
      :V_x => V_x, :V_β => V_β,
      :V_reg => V_reg, :U_reg => U_reg,
      :M => M, :dM => Measure(M,2order),
      :Ω_in => Ω_in, :dΩ_in => Measure(Ω_in,2order),
      :Ω_out => Ω_out, :dΩ_out => Measure(Ω_out,2order),
      :Γ => Γ, :dΓ => Measure(Γ,2order), :n_Γ => get_normal_vector(Γ).plus,
      :Γ_N => Γ_N, :dΓ_N => Measure(Γ_N,2order),
      :Γg => Γg, :dΓg => Measure(Γg,2order), :n_Γg => get_normal_vector(Γg)
    )
  end

  vol_D = sum(∫(1)msh_data.dM)
  state_map = BodyFittedStateMap(msh_data) do data
    V = TestFESpace(data.Ω_in,reffe_scalar;conformity=:H1,dirichlet_tags="Gamma_D")
    U = TrialFESpace(V,0.0)
    a(u,v) = ∫(κ*(∇(u) ⋅ ∇(v)))data.dΩ_in
    l(v) = ∫(v)data.dΓ_N
    solve(AffineFEOperator(a,l,U,V))
  end

  J(u,φ) = ∫(κ*(∇(u) ⋅ ∇(u)))msh_data.dΩ_in
  dJ(w,u,φ) = ∫(κ*(∇(u).plus ⋅ ∇(u).plus)*(mean(w) ⋅ msh_data.n_Γ))msh_data.dΓ
  Vol(u,φ) = ∫(1/vol_D)msh_data.dΩ_in - ∫(vf/vol_D)msh_data.dM
  dVol(w,u,φ) = ∫((-1/vol_D)*(mean(w) ⋅ msh_data.n_Γ))msh_data.dΓ

  pcfs = if constrained
    BodyFittedPDEConstrainedFunctionals(J,[Vol],state_map;analytic_dJ=dJ,analytic_dC=[dVol])
  else
    BodyFittedPDEConstrainedFunctionals(J,state_map;analytic_dJ=dJ)
  end

  a_hilb(p,q) = ∫(α^2*(∇(p) ⊙ ∇(q)) + p ⋅ q)msh_data.dM
  vel_ext = BodyFittedVelocityExtension(a_hilb,msh_data)
  reiniter = BodyFittedHeatReinitialiser(msh_data)
  evolver = BodyFittedInteriorPenaltyEvolver(msh_data,vel_ext;max_steps=1,γg=0.1)
  ls_evo = BodyFittedLevelSetEvolution(evolver,reiniter,msh_data)
  return msh_data, pcfs, ls_evo, vel_ext
end

@testset "GridapTopOptMmgExt & MmgCollection" begin
  @test !isnothing(Base.get_extension(GridapTopOpt,:GridapTopOptMmgExt))

  msh_data, _, ls_evo, _ = build_mmg_problem()
  m0 = msh_data.model
  snap0 = GridapTopOpt.snapshot(msh_data)
  φh = zero(msh_data.V_φ); reinit!(ls_evo,φh)
  # Callable update_collection! (adapt = true)
  msh_data(φh)
  @test msh_data.model !== m0
  GridapTopOpt.restore!(msh_data,snap0)
  @test msh_data.model === m0

  # test error
  add_recipe!(msh_data, m -> error("boom"))
  @test_throws ErrorException update_collection!(msh_data,φh)
  @test msh_data.model === m0
end

@testset "HilbertianProjection with MMG" begin
  msh_data, pcfs, ls_evo, vel_ext = build_mmg_problem(;constrained=true)
  opt = HilbertianProjection(pcfs,ls_evo,vel_ext,zero(msh_data.V_φ);
    γ=0.5,ls_γ_min=0.05,ls_γ_max=1.0,maxiter=3,constraint_names=[:Vol])
  @test opt isa HilbertianProjection{GridapTopOpt.NoAutoDiff}
  for (it,uh,φh) in opt
    @test length(get_free_dof_values(φh)) == num_free_dofs(msh_data.V_φ)
    @test get_triangulation(uh) === msh_data.Ω_in
  end
  h = get_history(opt)
  @test h[:J,3] < h[:J,0]
  @test h[:Vol,3] < h[:Vol,0]
end

@testset "AugmentedLagrangian with MMG" begin
  msh_data, pcfs, ls_evo, vel_ext = build_mmg_problem(;constrained=true)
  opt = AugmentedLagrangian(pcfs,ls_evo,vel_ext,zero(msh_data.V_φ);
    γ=0.5,maxiter=2,constraint_names=[:Vol])
  models = Any[]
  for (it,uh,φh) in opt
    push!(models,msh_data.model)
    @test length(get_free_dof_values(φh)) == num_free_dofs(msh_data.V_φ)
    @test get_triangulation(uh) === msh_data.Ω_in
  end
  @test models[1] !== models[2]
  @test get_history(opt)[:J,2] < get_history(opt)[:J,0]
end

@testset "Unconstrained MMG (N = 0)" begin
  msh_data, pcfs, ls_evo, vel_ext = build_mmg_problem(;constrained=false)
  opt = HilbertianProjection(pcfs,ls_evo,vel_ext,zero(msh_data.V_φ);
    γ=0.5,ls_γ_min=0.05,ls_γ_max=1.0,maxiter=2)
  for (it,uh,φh) in opt
    @test get_triangulation(uh) === msh_data.Ω_in
  end
  @test get_history(opt)[:J,2] < get_history(opt)[:J,0]
end

end # module
