using Gridap, Gridap.Geometry
using GridapTopOpt
using GridapMmg

"""
  (Serial, experimental) Minimum elastic compliance on a 2D cantilever with
  body-fitted MMG remeshing and the Hilbertian projection method.

  Requires the optional `GridapMmg` package (`GridapTopOptMmgExt`).

  Optimisation problem:
      Min J(Ω) = ∫ C ⊙ ε(u) ⊙ ε(u) dΩ
        Ω
    s.t., Vol(Ω) = vf,
          ⎡u ∈ V = H¹(Ω; u(Γ_D) = 0)ᵈ,
          ⎣∫ C ⊙ ε(u) ⊙ ε(v) dΩ = ∫ v ⋅ g dΓ_N, ∀v ∈ V.

  This currently fails because of isolated volumes (TODO)
"""
function main(path="./results/bodyfitted_elastic_compliance_HPM/"; maxiter=250, iter_mod=1)
  ## Parameters
  order = 1
  xmax, ymax = 2.0, 1.0
  prop_Γ_N = 0.2
  dom = (0, xmax, 0, ymax)
  el_size = (120, 60)
  C = isotropic_elast_tensor(2, 1.0, 0.3)
  g = VectorValue(0.0, -1.0)
  vf = 0.4
  α = 0.04
  mmg_kwargs = (;
    interface = "interface",
    inside = "in",
    outside = "out",
    hmin = 0.005,
    hmax = 0.03,
    hausd = 1e-4,
    verbose = -1
  )
  mkpath(path)

  ## Initial background model & labels
  model0 = simplexify(CartesianDiscreteModel(dom, el_size))
  f_Γ_D(x) = (x[1] ≈ 0.0)
  f_Γ_N(x) = (x[1] ≈ xmax && ymax / 2 - ymax * prop_Γ_N / 2 - eps() <= x[2] <=
    ymax / 2 + ymax * prop_Γ_N / 2 + eps())
  update_labels!(1, model0, f_Γ_D, "Gamma_D")
  update_labels!(2, model0, f_Γ_N, "Gamma_N")

  ## Body-fitted mesh collection
  reffe_scalar = ReferenceFE(lagrangian, Float64, order)
  reffe_vec = ReferenceFE(lagrangian, VectorValue{2,Float64}, order)
  φ0 = initial_lsf(4, 0.2)

  msh_data = MmgCollection(mmg_kwargs, model0, φ0) do model
    V_φ = TestFESpace(model, reffe_scalar)
    V_φ_constrained = TestFESpace(model, reffe_scalar; dirichlet_tags=mmg_kwargs.interface)
    V_x = TestFESpace(model, reffe_vec)
    V_β = TestFESpace(model, reffe_vec)
    V_reg = TestFESpace(model, reffe_vec; dirichlet_tags=["Gamma_N"])
    U_reg = TrialFESpace(V_reg, VectorValue(0.0, 0.0))
    M = Triangulation(model)
    Ω_in = Triangulation(model; tags=mmg_kwargs.inside)
    Ω_out = Triangulation(model; tags=mmg_kwargs.outside)
    Γ = Interface(Ω_in, Ω_out)
    Γ_N = BoundaryTriangulation(model; tags="Gamma_N")
    Γg = SkeletonTriangulation(model)
    χ_in, _ = get_isolated_volumes_mask_bodyfitted(model, ["Gamma_D"], mmg_kwargs.inside, mmg_kwargs.outside)
    (;
      :V_φ => V_φ, :V_φ_constrained => V_φ_constrained,
      :V_x => V_x, :V_β => V_β,
      :V_reg => V_reg, :U_reg => U_reg,
      :M => M, :dM => Measure(M, 2order),
      :Ω_in => Ω_in, :dΩ_in => Measure(Ω_in, 2order),
      :Ω_out => Ω_out, :dΩ_out => Measure(Ω_out, 2order),
      :Γ => Γ, :dΓ => Measure(Γ, 2order), :n_Γ => get_normal_vector(Γ).plus,
      :Γ_N => Γ_N, :dΓ_N => Measure(Γ_N, 2order),
      :Γg => Γg, :dΓg => Measure(Γg, 2order), :n_Γg => get_normal_vector(Γg),
      :χ_in => χ_in
    )
  end

  vol_D = sum(∫(1)msh_data.dM)

  ## Forward problem
  state_map = BodyFittedStateMap(msh_data) do data
    V = TestFESpace(data.Ω_in, reffe_vec; conformity=:H1, dirichlet_tags=["Gamma_D"])
    U = TrialFESpace(V, VectorValue(0.0, 0.0))
    a(u, v) = ∫(C ⊙ ε(u) ⊙ ε(v) + msh_data.χ_in * (u ⋅ v))data.dΩ_in
    l(v) = ∫(v ⋅ g)data.dΓ_N
    solve(AffineFEOperator(a, l, U, V))
  end

  ## Objective, constraint, and negated Hadamard shape derivatives (-F'(Ω)(w))
  J(u, φ) = ∫(C ⊙ ε(u) ⊙ ε(u))msh_data.dΩ_in
  dJ(w, u, φ) = ∫((C ⊙ ε(u).plus ⊙ ε(u).plus) * (mean(w) ⋅ msh_data.n_Γ))msh_data.dΓ
  Vol(u, φ) = ∫(1 / vol_D)msh_data.dΩ_in - ∫(vf / vol_D)msh_data.dM
  dVol(w, u, φ) = ∫((-1 / vol_D) * (mean(w) ⋅ msh_data.n_Γ))msh_data.dΓ

  pcfs = BodyFittedPDEConstrainedFunctionals(
    J, [Vol], state_map;
    analytic_dJ=dJ, analytic_dC=[dVol]
  )

  ## Hilbertian velocity extension and level-set evolution
  a_hilb(p, q) = ∫(α^2 * (∇(p) ⊙ ∇(q)) + p ⋅ q)msh_data.dM
  vel_ext = BodyFittedVelocityExtension(a_hilb, msh_data)
  reiniter = BodyFittedHeatReinitialiser(msh_data)
  evolver = BodyFittedInteriorPenaltyEvolver(msh_data; hmin=mmg_kwargs.hmin, max_steps=10, γg=0.1)
  ls_evo = BodyFittedLevelSetEvolution(evolver, reiniter, msh_data)

  ## Optimiser
  φh0 = zero(msh_data.V_φ)
  optimiser = HilbertianProjection(
    pcfs, ls_evo, vel_ext, φh0;
    γ=0.5, maxiter, verbose=true, constraint_names=[:Vol]
  )

  for (it, uh, φh) in optimiser
    if iszero(it % iter_mod)
      writevtk(get_background_model(msh_data.M),joinpath(path, "model$it"))
      writevtk(msh_data.Ω_in, joinpath(path, "Omega_in$it"), cellfields=["uh" => uh])
      writevtk(msh_data.M, joinpath(path, "Omega$it"), cellfields=["φ" => φh, "|∇(φ)|" => (norm ∘ ∇(φh)), "χ_in" => msh_data.χ_in])
    end
    write_history(joinpath(path, "history.txt"), get_history(optimiser))
  end
  it = get_history(optimiser).niter; uh = get_state(pcfs)
  φh = zero(msh_data.V_φ); reinit!(ls_evo, φh)
  writevtk(msh_data.Ω_in, joinpath(path, "Omega_in$it"), cellfields=["uh" => uh])
  writevtk(msh_data.M, joinpath(path, "Omega$it"), cellfields=["φ" => φh, "|∇(φ)|" => (norm ∘ ∇(φh)), "χ_in" => msh_data.χ_in])
  return optimiser
end

main()