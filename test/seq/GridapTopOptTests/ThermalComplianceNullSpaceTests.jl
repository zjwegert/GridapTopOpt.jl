module ThermalComplianceNullSpaceTests
using Test

using Gridap, GridapTopOpt
using GridapTopOpt: WithAutoDiff, NoAutoDiff
"""
  (Serial) Minimum thermal compliance with the null space method in 2D.

  Optimisation problem:
      Min J(Ω) = ∫ κ*∇(u)⋅∇(u) dΩ
        Ω
    s.t., Vol(Ω) = vf (or Vol(Ω) ≤ vf),
          ⎡u∈V=H¹(Ω;u(Γ_D)=0),
          ⎣∫ κ*∇(u)⋅∇(v) dΩ = ∫ v dΓ_N, ∀v∈V.
"""
function main(;order=1,AD_case,ctypes=[:equality],vf=0.4,el_size=(10,10),niter=2,extra_constraint=false,verbose=false,unconstrained=false,kwargs...)
  ## Parameters
  xmax = ymax = 1.0
  prop_Γ_N = 0.2
  prop_Γ_D = 0.2
  dom = (0,xmax,0,ymax)
  γ = 0.1
  γ_reinit = 0.5
  max_steps = floor(Int,order*minimum(el_size)/10)
  tol = 1/(5*order^2)/minimum(el_size)
  κ = 1
  η_coeff = 2
  α_coeff = 4max_steps*γ

  ## FE Setup
  model = CartesianDiscreteModel(dom,el_size);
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
  # Linearly dependent constraint (singular Gram matrix)
  Vol2(u,φ) = ∫(2*((ρ ∘ φ) - vf)/vol_D)dΩ;
  dVol2(q,u,φ) = ∫(-2/vol_D*q*(DH ∘ φ)*(norm ∘ ∇(φ)))dΩ

  ## Finite difference solver and level set function
  evo = FiniteDifferenceEvolver(FirstOrderStencil(2,Float64),model,V_φ;max_steps)
  reinit = FiniteDifferenceReinitialiser(FirstOrderStencil(2,Float64),model,V_φ;tol,γ_reinit)
  ls_evo = LevelSetEvolution(evo,reinit)

  ## Setup solver and FE operators
  state_map = AffineFEStateMap(a,l,U,V,V_φ)
  constraints = extra_constraint ? [Vol,Vol2] : [Vol]
  analytic_dC = extra_constraint ? [dVol,dVol2] : [dVol]
  pcfs = if unconstrained
    PDEConstrainedFunctionals(J,state_map,analytic_dJ=dJ)
  elseif AD_case == :no_ad
    PDEConstrainedFunctionals(J,constraints,state_map,analytic_dJ=dJ,analytic_dC=analytic_dC)
  elseif AD_case == :with_ad
    PDEConstrainedFunctionals(J,constraints,state_map)
  elseif AD_case == :partial_ad1
    PDEConstrainedFunctionals(J,constraints,state_map,analytic_dJ=dJ)
  elseif AD_case == :partial_ad2
    PDEConstrainedFunctionals(J,constraints,state_map,analytic_dC=analytic_dC)
  elseif AD_case == :custom_pcf
    objective = GridapTopOpt.StateParamMap(J,state_map)
    cs = map(Ci -> GridapTopOpt.StateParamMap(Ci,state_map),constraints)
    function φ_to_jc(φ)
      u = state_map(φ)
      j = objective(u,φ)
      c = map(constraint -> constraint(u,φ),cs)
      [j,c...]
    end
    CustomPDEConstrainedFunctionals(φ_to_jc,length(constraints);state_map)
  else
    @error "AD case not defined"
  end

  ## Hilbertian extension-regularisation problems
  α = α_coeff*maximum(el_Δ)
  a_hilb(p,q) =∫(α^2*∇(p)⋅∇(q) + p*q)dΩ;
  vel_ext = VelocityExtension(a_hilb,U_reg,V_reg)

  ## Optimiser
  N = unconstrained ? 0 : length(constraints)
  ctypes = unconstrained ? Symbol[] : ctypes
  optimiser = NullSpace(pcfs,ls_evo,vel_ext,φh;
    verbose,constraint_names=[:Vol,:Vol2][1:N],constraint_types=ctypes,maxiter=niter,debug=true,kwargs...)

  # Time step is converted to a CFL coefficient using the boundary displacement per evolve!
  @test optimiser.params.ls_scale ≈ minimum(el_Δ)*max_steps

  AD_case ∈ (:with_ad,:partial_ad1,:partial_ad2) && @test typeof(optimiser) <: NullSpace{WithAutoDiff}
  AD_case ∈ (:no_ad,) && @test typeof(optimiser) <: NullSpace{NoAutoDiff}

  for _ in optimiser end
  return get_history(optimiser), optimiser
end

# Test that these run successfully
for AD_case in (:with_ad,:partial_ad1,:partial_ad2,:no_ad,:custom_pcf)
  h, _ = main(;AD_case,verbose=true)
  @test GridapTopOpt.get_last_iteration(h) == 2
  @test all(isfinite,h[:J]) && all(isfinite,h[:Vol])
end

# Inequality constraints
h, _ = main(;AD_case=:no_ad,ctypes=[:inequality],vf=0.7)
@test all(isfinite,h[:J]) && all(isfinite,h[:Vol])

# No constraints
h, _ = main(;AD_case=:no_ad,unconstrained=true,niter=5)
@test all(isfinite,h[:J]) && isempty(h[:C,5])
@test h[:J,5] < h[:J,0]

# Linearly dependent constraints: the Gram matrix is singular
h, _ = main(;AD_case=:no_ad,ctypes=[:equality,:equality],extra_constraint=true,niter=5)
@test all(isfinite,h[:J]) && all(isfinite,h[:Vol]) && all(isfinite,h[:Vol2])
@test all(isapprox.(h[:Vol2],2 .* h[:Vol]))
h, _ = main(;AD_case=:no_ad,ctypes=[:inequality,:inequality],extra_constraint=true,vf=0.7,niter=5)
@test all(isfinite,h[:J]) && all(isfinite,h[:Vol]) && all(isfinite,h[:Vol2])

# Behaviour: the equality constraint is driven to zero and the history is available
h, opt = main(;AD_case=:no_ad,niter=40,el_size=(20,20))
@test abs(h[:Vol,40]) < 0.5*abs(h[:Vol,0])
@test haskey(h.values,:normξJ) && haskey(h.values,:normv) && haskey(h.values,:μ_Vol)
@test length(h[:C,40]) == 1

# Behaviour: an inactive inequality constraint is approached from the interior, then held
h, opt = main(;AD_case=:no_ad,ctypes=[:inequality],vf=0.8,niter=40,el_size=(20,20))
@test h[:Vol,0] < 0
@test h[:J,40] < h[:J,0]
@test h[:Vol,40] < 0.05

# Argument checks
@test_throws ArgumentError main(;AD_case=:no_ad,ctypes=[:other])
@test_throws AssertionError main(;AD_case=:no_ad,dt=-1.0)
@test_throws AssertionError main(;AD_case=:no_ad,maxtrials=0)

end # module
