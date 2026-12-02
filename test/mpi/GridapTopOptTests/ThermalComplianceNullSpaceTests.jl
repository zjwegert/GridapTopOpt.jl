module ThermalComplianceNullSpaceTestsMPI
using Test

using Gridap, Gridap.MultiField, GridapDistributed, GridapSolvers,
  PartitionedArrays, GridapTopOpt, SparseMatricesCSR
using GridapTopOpt: WithAutoDiff, NoAutoDiff

"""
  (MPI) Minimum thermal compliance with the null space method in 2D.

  Optimisation problem:
      Min J(Ω) = ∫ κ*∇(u)⋅∇(u) dΩ
        Ω
    s.t., Vol(Ω) = vf (or ≤ vf),
          ⎡u∈V=H¹(Ω;u(Γ_D)=0),
          ⎣∫ κ*∇(u)⋅∇(v) dΩ = ∫ v dΓ_N, ∀v∈V.

  We run the problem in serial (`ranks=nothing`) and in parallel and compare histories.
"""
function main(model,ranks;ctype,vf,AD,niter)
  ## Parameters
  order = 1
  xmax = ymax = 1.0
  prop_Γ_N = 0.2
  prop_Γ_D = 0.2
  el_size = (10,10)
  γ = 0.1
  γ_reinit = 0.5
  max_steps = floor(Int,order*minimum(el_size)/10)
  tol = 1/(5*order^2)/minimum(el_size)
  κ = 1
  η_coeff = 2
  α_coeff = 4max_steps*γ

  ## FE Setup
  el_Δ = get_el_Δ(model)
  f_Γ_D(x) = (x[1] ≈ 0.0 && (x[2] <= ymax*prop_Γ_D + eps() ||
      x[2] >= ymax-ymax*prop_Γ_D - eps()))
  f_Γ_N(x) = (x[1] ≈ xmax && ymax/2-ymax*prop_Γ_N/2 - eps() <= x[2] <=
      ymax/2+ymax*prop_Γ_N/2 + eps())
  update_labels!(1,model,f_Γ_D,"Gamma_D")
  update_labels!(2,model,f_Γ_N,"Gamma_N")

  ## Triangulations and measures
  Ω = Triangulation(model)
  Γ_N = BoundaryTriangulation(model,tags="Gamma_N")
  dΩ = Measure(Ω,2*order)
  dΓ_N = Measure(Γ_N,2*order)
  vol_D = sum(∫(1)dΩ)

  ## Spaces
  reffe_scalar = ReferenceFE(lagrangian,Float64,order)
  V = TestFESpace(model,reffe_scalar;dirichlet_tags=["Gamma_D"])
  U = TrialFESpace(V,0.0)
  V_φ = TestFESpace(model,reffe_scalar)
  V_reg = TestFESpace(model,reffe_scalar;dirichlet_tags=["Gamma_N"])
  U_reg = TrialFESpace(V_reg,0)

  ## Create FE functions
  φh = interpolate(initial_lsf(4,0.2),V_φ)

  ## Interpolation and weak form
  interp = SmoothErsatzMaterialInterpolation(η = η_coeff*maximum(el_Δ))
  I,H,DH,ρ = interp.I,interp.H,interp.DH,interp.ρ

  a(u,v,φ) = ∫((I ∘ φ)*κ*∇(u)⋅∇(v))dΩ
  l(v,φ) = ∫(v)dΓ_N

  ## Optimisation functionals
  J(u,φ) = ∫((I ∘ φ)*κ*∇(u)⋅∇(u))dΩ
  dJ(q,u,φ) = ∫(κ*∇(u)⋅∇(u)*q*(DH ∘ φ)*(norm ∘ ∇(φ)))dΩ;
  Vol(u,φ) = ∫(((ρ ∘ φ) - vf)/vol_D)dΩ;
  dVol(q,u,φ) = ∫(-1/vol_D*q*(DH ∘ φ)*(norm ∘ ∇(φ)))dΩ

  ## Finite difference solver and level set function
  evo = FiniteDifferenceEvolver(FirstOrderStencil(2,Float64),model,V_φ;max_steps)
  reinit = FiniteDifferenceReinitialiser(FirstOrderStencil(2,Float64),model,V_φ;tol,γ_reinit)
  ls_evo = LevelSetEvolution(evo,reinit)

  ## Setup solver and FE operators
  state_map = AffineFEStateMap(a,l,U,V,V_φ)
  pcfs = if AD
    PDEConstrainedFunctionals(J,[Vol],state_map)
  else
    PDEConstrainedFunctionals(J,[Vol],state_map,analytic_dJ=dJ,analytic_dC=[dVol])
  end

  ## Hilbertian extension-regularisation problems
  α = α_coeff*maximum(el_Δ)
  a_hilb(p,q) =∫(α^2*∇(p)⋅∇(q) + p*q)dΩ;
  vel_ext = VelocityExtension(a_hilb,U_reg,V_reg)

  ## Optimiser
  verbose = isnothing(ranks) ? false : i_am_main(ranks)
  optimiser = NullSpace(pcfs,ls_evo,vel_ext,φh;
    verbose,constraint_names=[:Vol],constraint_types=[ctype],maxiter=niter,debug=true)

  AD ? (@test typeof(optimiser) <: NullSpace{WithAutoDiff}) : (@test typeof(optimiser) <: NullSpace{NoAutoDiff})

  for _ in optimiser end
  return get_history(optimiser)
end

function compare(distribute,mesh_partition;kwargs...)
  ranks = distribute(LinearIndices((prod(mesh_partition),)))
  dom = (0,1.0,0,1.0)
  el_size = (10,10)
  h_par = main(CartesianDiscreteModel(ranks,mesh_partition,dom,el_size),ranks;kwargs...)
  h_seq = main(CartesianDiscreteModel(dom,el_size),nothing;kwargs...)
  it = GridapTopOpt.get_last_iteration(h_seq)
  @test GridapTopOpt.get_last_iteration(h_par) == it
  # The parallel and serial histories must agree (different summation order only)
  for k in (:J,:Vol,:normξJ,:normv,:μ_Vol)
    @test isapprox(h_par[k],h_seq[k];rtol=1e-6,atol=1e-9)
  end
  true
end

# Test that these run successfully and match the serial results
with_mpi() do distribute
  @test compare(distribute,(2,2);ctype=:equality,vf=0.4,AD=false,niter=8)
  @test compare(distribute,(2,2);ctype=:equality,vf=0.4,AD=true,niter=3)
  # Inequality constraint that is inactive then becomes active (felt from a distance)
  @test compare(distribute,(2,2);ctype=:inequality,vf=0.7,AD=false,niter=8)
end

end # module
