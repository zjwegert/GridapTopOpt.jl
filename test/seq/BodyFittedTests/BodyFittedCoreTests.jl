module BodyFittedCoreTests

using Test
using Gridap, Gridap.Geometry
using Gridap.Geometry: get_vertex_coordinates, get_faces
using GridapTopOpt

mutable struct MockBodyFittedCollection <: AbstractBodyFittedCollection
  const recipes :: Vector{Function}
  objects       :: Dict{Symbol,Any}
  step          :: Int
  const sizes   :: Vector{Int}
  const xcs     :: Vector{Float64}
end

function make_split_model(n::Int,x_c::Float64)
  @assert iseven(n)
  stretch(p) = VectorValue(
    p[1] <= 0.5 ? 2*x_c*p[1] : x_c + 2*(1 - x_c)*(p[1] - 0.5),
    p[2]
  )
  model = simplexify(CartesianDiscreteModel((0,1,0,1),(n,n);map=stretch))
  f_Γ_D(x) = x[1] ≈ 0.0
  f_Γ_N(x) = (x[2] ≈ 1.0) && (0.05 - 1e-12 <= x[1] <= 0.35 + 1e-12)
  update_labels!(1,model,f_Γ_D,"Gamma_D")
  update_labels!(2,model,f_Γ_N,"Gamma_N")

  topo = get_grid_topology(model)
  coords = get_vertex_coordinates(topo)
  labels = get_face_labeling(model)
  e_base = maximum(maximum,labels.d_to_dface_to_entity)
  e_in, e_out, e_if = e_base + 1, e_base + 2, e_base + 3

  cell_to_verts = get_faces(topo,2,0)
  for c in eachindex(cell_to_verts)
    vs = cell_to_verts[c]
    xc = sum(coords[v][1] for v in vs) / length(vs)
    labels.d_to_dface_to_entity[3][c] = xc < x_c ? e_in : e_out
  end

  edge_to_verts = get_faces(topo,1,0)
  for e in eachindex(edge_to_verts)
    vs = edge_to_verts[e]
    if all(v -> abs(coords[v][1] - x_c) < 1e-12,vs)
      labels.d_to_dface_to_entity[2][e] = e_if
    end
  end

  for v in eachindex(coords)
    if abs(coords[v][1] - x_c) < 1e-12
      labels.d_to_dface_to_entity[1][v] = e_if
    end
  end

  add_tag!(labels,"in",[e_in])
  add_tag!(labels,"out",[e_out])
  add_tag!(labels,"interface",[e_if])
  return model
end

function build_mock_recipe()
  order = 1
  reffe_s = ReferenceFE(lagrangian,Float64,order)
  reffe_v = ReferenceFE(lagrangian,VectorValue{2,Float64},order)
  return function (model)
    V_φ = TestFESpace(model,reffe_s)
    V_φ_constrained = TestFESpace(model,reffe_s;dirichlet_tags="interface")
    V_x = TestFESpace(model,reffe_v)
    V_β = TestFESpace(model,reffe_v)
    V_reg = TestFESpace(model,reffe_v;dirichlet_tags=["Gamma_D","Gamma_N"])
    U_reg = TrialFESpace(V_reg,VectorValue(0.0,0.0))
    M = Triangulation(model)
    Ω_in = Triangulation(model;tags="in")
    Ω_out = Triangulation(model;tags="out")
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
end

function GridapTopOpt.update_collection!(c::MockBodyFittedCollection,φh;adapt::Bool=true)
  c.step += 1
  n = c.sizes[mod1(c.step,length(c.sizes))]
  x_c = c.xcs[mod1(c.step,length(c.xcs))]
  model = make_split_model(n,x_c)
  new_objects = Dict{Symbol,Any}(:model => model, :x_c => x_c)
  for r in c.recipes
    merge!(new_objects,pairs(r(model)))
  end
  setfield!(c,:objects,new_objects)
  return c
end

function make_mock_problem(;constrained::Bool=true,sizes=[8,12,10,14],xcs=[0.5,0.56,0.46,0.60])
  col = MockBodyFittedCollection(Function[build_mock_recipe()],Dict{Symbol,Any}(),0,sizes,xcs)
  update_collection!(col,nothing;adapt=false)
  reffe_s = ReferenceFE(lagrangian,Float64,1)
  κ = 1.0
  vf = 0.45
  α = 0.1
  vol_D = 1.0

  state_map = BodyFittedStateMap(col) do data
    V = TestFESpace(data.Ω_in,reffe_s;dirichlet_tags="Gamma_D")
    U = TrialFESpace(V,0.0)
    a(u,v) = ∫(κ*(∇(u) ⋅ ∇(v)))data.dΩ_in
    l(v) = ∫(v)data.dΓ_N
    solve(AffineFEOperator(a,l,U,V))
  end

  J(u,φ) = ∫(κ*(∇(u) ⋅ ∇(u)))col.dΩ_in
  dJ(w,u,φ) = ∫(κ*(∇(u).plus ⋅ ∇(u).plus)*(mean(w) ⋅ col.n_Γ))col.dΓ
  Vol(u,φ) = ∫(1/vol_D)col.dΩ_in - ∫(vf/vol_D)col.dM
  dVol(w,u,φ) = ∫((-1/vol_D)*(mean(w) ⋅ col.n_Γ))col.dΓ

  pcfs = if constrained
    BodyFittedPDEConstrainedFunctionals(J,[Vol],state_map;analytic_dJ=dJ,analytic_dC=[dVol])
  else
    BodyFittedPDEConstrainedFunctionals(J,state_map;analytic_dJ=dJ)
  end

  a_hilb(p,q) = ∫(α^2*(∇(p) ⊙ ∇(q)) + p ⋅ q)col.dM
  vel_ext = BodyFittedVelocityExtension(a_hilb,col)
  reiniter = BodyFittedHeatReinitialiser(col)
  evolver = BodyFittedInteriorPenaltyEvolver(col;max_steps=1,γg=0.1)
  ls_evo = BodyFittedLevelSetEvolution(evolver,reiniter)
  return col, state_map, pcfs, ls_evo, vel_ext
end

@testset "MmgCollection helpers & stub" begin
  c1 = MmgCollection(m -> (; :a => 1),(; hmax=0.1))
  c2 = MmgCollection(Function[m -> (; :a => 1)])
  @test length(c1.recipes) == 1
  @test length(c2.recipes) == 1
  @test c1.mmg_kwargs == (; hmax=0.1)
  add_recipe!(c1,m -> (; :b => 2))
  @test length(c1.recipes) == 2

  snap = GridapTopOpt.snapshot(c1)
  setfield!(c1,:objects,Dict{Symbol,Any}(:a => 42))
  @test c1.a == 42
  @test c1[:a] == 42
  @test :a in propertynames(c1)
  GridapTopOpt.restore!(c1,snap)
  @test !haskey(getfield(c1,:objects),:a)

  if isnothing(Base.get_extension(GridapTopOpt,:GridapTopOptMmgExt))
    model0 = simplexify(CartesianDiscreteModel((0,1,0,1),(4,4)))
    @test_throws ErrorException MmgCollection(m -> (;), (;), model0, x -> x[1] - 0.5)
    @test_throws ErrorException c1(model0, x -> x[1] - 0.5)
  end
end

@testset "BodyFittedHeatReinitialiser" begin
  col, _, _, ls_evo, _ = make_mock_problem(;sizes=[16,20],xcs=[0.5,0.4])
  φh = zero(col.V_φ)
  φ, cache = reinit!(ls_evo,φh)
  @test isnothing(cache)
  @test φ === get_free_dof_values(φh)
  exact_sdf(x) = x[1] - col.x_c
  err = sqrt(sum(∫((φh - exact_sdf)*(φh - exact_sdf))col.dM))
  @test err < 1e-2
  @test sum(∫(φh)col.dΩ_in) < 0
  @test sum(∫(φh)col.dΩ_out) > 0

  # Vector dispatch on updated mesh
  update_collection!(col,φh)
  φ_vec = zeros(num_free_dofs(col.V_φ))
  reinit!(ls_evo,φ_vec)
  φh2 = FEFunction(col.V_φ,φ_vec)
  exact_sdf2(x) = x[1] - col.x_c
  err2 = sqrt(sum(∫((φh2 - exact_sdf2)*(φh2 - exact_sdf2))col.dM))
  @test err2 < 1e-2
end

@testset "BodyFittedVelocityExtension (lazy rebuild)" begin
  col, _, _, _, vel_ext = make_mock_problem()
  @test isnothing(vel_ext.vel_ext)
  @test isnothing(vel_ext.model)

  K0 = Gridap.Algebra.get_matrix(vel_ext)
  ve0 = vel_ext.vel_ext
  @test !isnothing(ve0)
  @test vel_ext.model === col.model
  @test GridapTopOpt.get_reg_space(vel_ext) === col.U_reg
  @test Gridap.Algebra.get_matrix(vel_ext) === K0

  # Project single vector, vector of vectors, and empty vector without rebuilding
  uhd = zero(col.V_β)
  v1 = ones(num_free_dofs(col.V_β))
  project!(vel_ext,v1,col.V_β,uhd)
  @test vel_ext.vel_ext === ve0
  @test all(isfinite,v1)

  vs = [ones(num_free_dofs(col.V_β)), -ones(num_free_dofs(col.V_β))]
  project!(vel_ext,vs,col.V_β,uhd)
  @test vel_ext.vel_ext === ve0
  @test isempty(project!(vel_ext,Vector{Float64}[],col.V_β,uhd))

  # Remesh triggers rebuild lazily only on next access
  update_collection!(col,nothing)
  @test vel_ext.vel_ext === ve0
  K1 = Gridap.Algebra.get_matrix(vel_ext)
  @test vel_ext.vel_ext !== ve0
  @test size(K1,1) == num_free_dofs(col.U_reg)
end

@testset "BodyFittedInteriorPenaltyEvolver" begin
  col, _, _, ls_evo, _ = make_mock_problem()

  evo = BodyFittedInteriorPenaltyEvolver(col;max_steps=2,γg=0.1)
  evo_h = BodyFittedInteriorPenaltyEvolver(col;hmin=0.05,max_steps=1)
  @test GridapTopOpt.get_ls_space(evo) === col.V_φ
  @test GridapTopOpt.get_vel_space(evo) === col.V_β
  @test GridapTopOpt.get_ls_space(evo) !== GridapTopOpt.get_vel_space(evo)
  @test GridapTopOpt.get_min_dof_spacing(evo_h) ≈ 0.05
  @test GridapTopOpt.get_min_dof_spacing(evo) > 0

  # L∞-norm normalisation is scale-invariant
  β1 = interpolate(x -> VectorValue(x[1] + 0.2, -x[2]),col.V_β)
  β2 = interpolate(x -> 7.5 * VectorValue(x[1] + 0.2, -x[2]),col.V_β)
  φ1 = zero(col.V_φ); reinit!(ls_evo,φ1)
  φ2 = zero(col.V_φ); reinit!(ls_evo,φ2)
  evolve!(evo,φ1,β1,0.2)
  evolve!(evo,φ2,β2,0.2)
  @test get_free_dof_values(φ1) ≈ get_free_dof_values(φ2) rtol=1e-12

  # All four dispatch combinations (FEFunction / AbstractVector) agree
  φ_vv = zero(col.V_φ); reinit!(ls_evo,φ_vv)
  φ_fv = zero(col.V_φ); reinit!(ls_evo,φ_fv)
  φ_vf = zero(col.V_φ); reinit!(ls_evo,φ_vf)
  evolve!(evo,get_free_dof_values(φ_vv),get_free_dof_values(β1),0.2)
  evolve!(evo,φ_fv,get_free_dof_values(β1),0.2)
  evolve!(evo,get_free_dof_values(φ_vf),β1,0.2)
  @test get_free_dof_values(φ_vv) ≈ get_free_dof_values(φ1)
  @test get_free_dof_values(φ_fv) ≈ get_free_dof_values(φ1)
  @test get_free_dof_values(φ_vf) ≈ get_free_dof_values(φ1)

  # Zero velocity leaves φ finite and unchanged
  φ_z = zero(col.V_φ); reinit!(ls_evo,φ_z)
  φ_z0 = copy(get_free_dof_values(φ_z))
  evolve!(evo,φ_z,zero(col.V_β),0.2)
  @test get_free_dof_values(φ_z) ≈ φ_z0 atol=1e-12
end

@testset "BodyFittedStateMap & BodyFittedPDEConstrainedFunctionals" begin
  col, state_map, pcfs, ls_evo, _ = make_mock_problem(;constrained=true)
  @test_throws AssertionError get_state(state_map)
  @test_throws AssertionError get_state(pcfs)
  @test GridapTopOpt.get_state_map(pcfs) === state_map
  @test GridapTopOpt.get_deriv_space(pcfs) === col.V_β

  dummy(args...) = ∫(1)col.dM
  @test_throws AssertionError BodyFittedPDEConstrainedFunctionals(
    dummy,[dummy],state_map;analytic_dJ=dummy,analytic_dC=Function[]
  )

  φh = zero(col.V_φ); reinit!(ls_evo,φh)
  j1, c1 = evaluate_functionals!(pcfs,φh)
  @test j1 > 0
  @test length(c1) == 1
  @test c1[1] ≈ 0.05 atol=1e-10
  @test get_state(pcfs) === get_state(state_map)

  j2, c2, dJ, dC = Gridap.evaluate!(pcfs,φh)
  @test j2 ≈ j1
  @test c2 ≈ c1
  @test length(dJ) == num_free_dofs(col.V_β)
  @test length(dC) == 1
  @test length(dC[1]) == num_free_dofs(col.V_β)

  # Vector dispatch matches FEFunction dispatch
  jv, cv = evaluate_functionals!(pcfs,get_free_dof_values(φh))
  @test jv ≈ j1 && cv ≈ c1
  dJv, dCv = evaluate_derivatives!(pcfs,get_free_dof_values(φh))
  @test dJv ≈ dJ && dCv[1] ≈ dC[1]
  jve, cve, dJve, dCve = Gridap.evaluate!(pcfs,get_free_dof_values(φh))
  @test jve ≈ j1 && cve ≈ c1 && dJve ≈ dJ && dCve[1] ≈ dC[1]
end

@testset "BodyFittedLevelSetEvolution" begin
  col, _, _, ls_evo, _ = make_mock_problem()
  @test GridapTopOpt.get_ls_space(ls_evo) === col.V_φ
  @test GridapTopOpt.get_vel_space(ls_evo) === col.V_β
  @test GridapTopOpt.get_min_dof_spacing(ls_evo) > 0

  φh0 = zero(col.V_φ); reinit!(ls_evo,φh0)
  m0 = col.model
  saved = GridapTopOpt.save_ls_state!(nothing,ls_evo,φh0)
  φ0_copy = copy(get_free_dof_values(φh0))
  vel = zeros(num_free_dofs(col.V_β))

  φh1, _, _ = @test_logs (:warn, r"requires reinitialisation") GridapTopOpt.evolve_and_reinit!(
    ls_evo,φh0,vel,0.1,false,nothing,nothing
  )
  @test col.model !== m0
  @test length(get_free_dof_values(φh1)) == num_free_dofs(col.V_φ)
  @test length(get_free_dof_values(φh1)) != length(φ0_copy)

  φh_restored = GridapTopOpt.restore_ls_state!(ls_evo,φh1,saved)
  @test col.model === m0
  @test get_free_dof_values(φh_restored) == φ0_copy
end

@testset "Optimisers (HilbertianProjection & AugmentedLagrangian)" begin
  # HilbertianProjection constrained (N = 1) with mesh sizes growing and shrinking
  col, _, pcfs, ls_evo, vel_ext = make_mock_problem(;constrained=true)
  opt_hp = HilbertianProjection(pcfs,ls_evo,vel_ext,zero(col.V_φ);
    γ=0.1,ls_enabled=false,maxiter=3,constraint_names=[:Vol])
  @test opt_hp isa HilbertianProjection{GridapTopOpt.NoAutoDiff}
  dofs = Int[]
  for (it,uh,φh) in opt_hp
    push!(dofs,length(get_free_dof_values(φh)))
    @test length(get_free_dof_values(φh)) == num_free_dofs(col.V_φ)
    @test get_triangulation(uh) === col.Ω_in
  end
  @test dofs == [81,169,121,225]

  # HilbertianProjection reject-then-accept & lazy vel_ext stays cached during rejection
  col, _, pcfs, ls_evo, vel_ext = make_mock_problem(;constrained=true,sizes=[8,12,10,14],xcs=[0.5,0.40,0.55,0.60])
  opt_ra = HilbertianProjection(pcfs,ls_evo,vel_ext,zero(col.V_φ);
    γ=0.5,ls_γ_min=0.25,ls_γ_max=1.0,ls_δ_dec=0.5,ls_max_iters=5,ls_ξ=-1.0,ls_enable_it=0,
    maxiter=1,constraint_names=[:Vol])
  vars0, state0 = iterate(opt_ra)
  ve0 = vel_ext.vel_ext
  m0 = col.model
  vars1, state1 = iterate(opt_ra,state0)
  _, uh1, φh1 = vars1
  @test col.model !== m0
  @test vel_ext.vel_ext !== ve0
  @test col.step == 3
  @test uh1 === get_state(pcfs)
  @test get_triangulation(uh1) === col.Ω_in
  @test length(get_free_dof_values(φh1)) == num_free_dofs(col.V_φ)

  # HilbertianProjection hitting ls_max_iters accepts final trial and shrinks γ
  col, _, pcfs, ls_evo, vel_ext = make_mock_problem(;constrained=true)
  opt_max = HilbertianProjection(pcfs,ls_evo,vel_ext,zero(col.V_φ);
    γ=0.5,ls_γ_min=0.01,ls_δ_dec=0.5,ls_max_iters=1,ls_ξ=-1.0,ls_enable_it=0,
    maxiter=1,constraint_names=[:Vol])
  _, state0 = iterate(opt_max)
  m0 = col.model
  vars1, state1 = iterate(opt_max,state0)
  _, uh1, φh1 = vars1
  @test col.model !== m0
  @test col.step == 3
  @test state1.γ ≈ 0.125
  @test uh1 === get_state(pcfs)
  @test get_triangulation(uh1) === col.Ω_in
  @test length(get_free_dof_values(φh1)) == num_free_dofs(col.V_φ)

  # HilbertianProjection unconstrained (N = 0)
  col, _, pcfs, ls_evo, vel_ext = make_mock_problem(;constrained=false)
  opt_hp0 = HilbertianProjection(pcfs,ls_evo,vel_ext,zero(col.V_φ);
    γ=0.1,ls_enabled=false,maxiter=2)
  for (it,uh,φh) in opt_hp0
    @test get_triangulation(uh) === col.Ω_in
  end

  # HilbertianProjectionMerit constrained (N = 1) with mesh sizes growing and shrinking
  col, _, pcfs, ls_evo, vel_ext = make_mock_problem(;constrained=true)
  opt_hpm = HilbertianProjectionMerit(pcfs,ls_evo,vel_ext,zero(col.V_φ);
    γ=0.1,ls_enable_it=10,maxiter=3,constraint_names=[:Vol])
  @test opt_hpm isa HilbertianProjectionMerit{GridapTopOpt.NoAutoDiff}
  dofs_hpm = Int[]
  for (it,uh,φh) in opt_hpm
    push!(dofs_hpm,length(get_free_dof_values(φh)))
    @test length(get_free_dof_values(φh)) == num_free_dofs(col.V_φ)
    @test get_triangulation(uh) === col.Ω_in
  end
  @test dofs_hpm == [81,169,121,225]

  # HilbertianProjectionMerit backtracking & lazy vel_ext rebuild
  col, _, pcfs, ls_evo, vel_ext = make_mock_problem(;constrained=true,sizes=[8,12,10,14],xcs=[0.5,0.40,0.55,0.60])
  opt_hpm_ls = HilbertianProjectionMerit(pcfs,ls_evo,vel_ext,zero(col.V_φ);
    γ=0.5,ls_δ_dec=0.5,ls_max_iters=3,ls_enable_it=0,maxiter=1,constraint_names=[:Vol])
  _, state0 = iterate(opt_hpm_ls)
  ve0 = vel_ext.vel_ext
  m0 = col.model
  vars1, state1 = iterate(opt_hpm_ls,state0)
  _, uh1, φh1 = vars1
  @test col.model !== m0
  @test vel_ext.vel_ext !== ve0
  @test uh1 === get_state(pcfs)
  @test get_triangulation(uh1) === col.Ω_in
  @test length(get_free_dof_values(φh1)) == num_free_dofs(col.V_φ)

  # HilbertianProjectionMerit unconstrained (N = 0)
  col, _, pcfs, ls_evo, vel_ext = make_mock_problem(;constrained=false)
  opt_hpm0 = HilbertianProjectionMerit(pcfs,ls_evo,vel_ext,zero(col.V_φ);
    γ=0.1,ls_enable_it=10,maxiter=2)
  for (it,uh,φh) in opt_hpm0
    @test get_triangulation(uh) === col.Ω_in
  end

  # AugmentedLagrangian constrained (N = 1) and unconstrained (N = 0)
  col, _, pcfs, ls_evo, vel_ext = make_mock_problem(;constrained=true)
  opt_al = AugmentedLagrangian(pcfs,ls_evo,vel_ext,zero(col.V_φ);
    γ=0.1,maxiter=3,constraint_names=[:Vol])
  dofs_al = Int[]
  for (it,uh,φh) in opt_al
    push!(dofs_al,length(get_free_dof_values(φh)))
    @test get_triangulation(uh) === col.Ω_in
  end
  @test dofs_al == [81,169,121,225]

  col, _, pcfs, ls_evo, vel_ext = make_mock_problem(;constrained=false)
  opt_al0 = AugmentedLagrangian(pcfs,ls_evo,vel_ext,zero(col.V_φ);
    γ=0.1,maxiter=2)
  for (it,uh,φh) in opt_al0
    @test get_triangulation(uh) === col.Ω_in
  end
end

@testset "Method ambiguities" begin
  ambs = detect_ambiguities(GridapTopOpt)
  bf_ambs = filter(ambs) do (m1,m2)
    s = string(m1," ",m2)
    (occursin("BodyFitted",s) || occursin("MmgCollection",s) || occursin("evolve_and_reinit!",s)) &&
      !occursin("evaluate!(cache,",s)
  end
  @test isempty(bf_ambs)
end

end # module
