using Gridap, Gridap.Adaptivity, Gridap.Geometry, Gridap.MultiField
using GridapEmbedded, GridapEmbedded.LevelSetCutters
using GridapTopOpt, GridapSolvers
using GridapSolvers, GridapSolvers.BlockSolvers

# Build refined model
function build_cells_to_refine(model)
  # Create refinement map
  tagged_to_marked_cells = get_face_tag_index(get_face_labeling(model),"RefineBox",2)
  return findall(convert(Vector{Bool},tagged_to_marked_cells))
end

function build_model(nx,ny;L=1.0,H=0.5,x0=0.5,l=0.4,w=0.05,a=0.3,b=0.05)
  geo_params = (;L,H,x0,l,w,a,b)
  base_model = UnstructuredDiscreteModel(CartesianDiscreteModel((0,L,0,H),(nx,ny)))
  f_Γ_Top(x) = x[2] == H
  f_Γ_Bottom(x) = x[2] == 0.0
  f_Γ_D(x) = x[1] == 0.0
  f_Γ_N(x) = x[1] == L
  f_box(x) = 0.0 <= x[2] <= 1.1a + eps() && (x0 - 1.1*l/2 - eps() <= x[1] <= x0 + 1.1*l/2 + eps())
  f_NonDesign(x) = ((x0 - w/2 - eps() <= x[1] <= x0 + w/2 + eps() && 0.0 <= x[2] <= a + eps()) ||
    (x0 - l/2 - eps() <= x[1] <= x0 + l/2 + eps() && 0.0 <= x[2] <= b + eps()))
  update_labels!(1,base_model,f_box,"RefineBox")
  ref_model = refine(base_model, refinement_method = "barycentric")
  ref_model = refine(ref_model; cells_to_refine=build_cells_to_refine(ref_model))
  ref_model = refine(ref_model; cells_to_refine=build_cells_to_refine(ref_model))
  model = get_model(ref_model)
  update_labels!(2,model,f_Γ_Top,"Gamma_Top")
  update_labels!(3,model,f_Γ_Bottom,"Gamma_Bottom")
  update_labels!(4,model,f_Γ_D,"Gamma_f_D")
  update_labels!(5,model,f_Γ_N,"Gamma_f_N")
  update_labels!(6,model,f_NonDesign,"Omega_NonDesign")
  update_labels!(7,model,x->f_NonDesign(x) && f_Γ_Bottom(x),"Gamma_s_D")
  return model, geo_params
end

## Run serial
model, geo_params = build_model(2*30,30,b=1/30,w=1/30)
ls=LUSolver()
hilb_ls=LUSolver()
# Output path
path = "./results/Unfitted_FSI_2d/"
files_path = path*"data/"
model_path = path*"model/"
mkpath(files_path); mkpath(model_path);

# Triangulation
writevtk(model,model_path*"model")
Ω_act = Triangulation(model)
hₕ = get_element_diameter_field(model)
hmin = minimum(get_element_diameters(model))

# Params
vf = 0.07
γ_evo =  0.2#15
max_steps = 1/hmin/10
iter_mod = 5
D = 2

# Cut the background model
reffe_scalar = ReferenceFE(lagrangian,Float64,1)
V_φ = TestFESpace(model,reffe_scalar)
V_reg = TestFESpace(model,reffe_scalar)
U_reg = TrialFESpace(V_reg)

_e = 1/3*hmin
L,H,x0,l,w,a,b = geo_params
f0((x,y),W,H) = max(2/W*abs(x-x0),1/(H/2+1)*abs(y-H/2+1))-1
f1((x,y),q,r) = - cos(q*π*x)*cos(q*π*y)/q - r/q
fin(x) = f0(x,l*(1+5_e),a*(1+5_e))
fsolid(x) = min(f0(x,l*(1+_e),b*(1+_e)),f0(x,w*(1+_e),a*(1+_e)))
fholes((x,y),q,r) = max(f1((x,y),q,r),f1((x-1/q,y),q,r))
lsf(x) = min(max(fin(x),fholes(x,18,0.6)))
φh = interpolate(lsf,V_φ)

V_φ_wall = TestFESpace(model,reffe_scalar)
φh_wall = interpolate(fsolid,V_φ_wall)
GridapTopOpt.correct_ls!(φh_wall)
geo_wall = DiscreteGeometryFromFEFunction(φh_wall,model,name="φ_wall")

# Check LS
GridapTopOpt.correct_ls!(φh)

# Setup integration meshes and measures
order = 1
degree = 2*(order+1)

dΩ_act = Measure(Ω_act,degree)
Γf_D = BoundaryTriangulation(model,tags="Gamma_f_D")
dΓf_D = Measure(Γf_D,degree)


function compute_geo(φh)
  geo = DiscreteGeometryFromFEFunction(φh,model,name="φ")
  Ωf = setdiff(!geo,geo_wall,name="Ωf")
  Ωs = union(geo,geo_wall,name="Ωs")
  geo = Ωf ∪ Ωs
  return cut(model,geo)
end

Ω = EmbeddedCollection(model,φh;compute_cut=false) do φh
  cutgeo = compute_geo(φh)
  Ωs = DifferentiableTriangulation(cutgeo,"Ωs")
  Ωf = DifferentiableTriangulation(cutgeo,"Ωf")
  Γ = DifferentiableEmbeddedBoundary(cutgeo,"Ωs","Ωf")
  Γg_s = GhostSkeleton(cutgeo,"Ωs")
  Γg_f = GhostSkeleton(cutgeo,"Ωf")
  Ω_act_s = Triangulation(cutgeo,ACTIVE,"Ωs")
  Ω_act_f = Triangulation(cutgeo,ACTIVE,"Ωf")
  Γi = Skeleton(Ω_act_f)
  # Isolated volumes
  φ_cell_values = get_cell_dof_values(φh)
  ψ_s,_ = get_isolated_volumes_mask_polytopal(model,φ_cell_values,["Gamma_s_D"])
  _,ψ_f = get_isolated_volumes_mask_polytopal(model,φ_cell_values,["Gamma_f_D"])
  (;
    :Ωs       => Ωs,
    :dΩs      => Measure(Ωs,degree),
    :Ωf       => Ωf,
    :dΩf      => Measure(Ωf,degree),
    :Γg_s     => Γg_s,
    :dΓg_s    => Measure(Γg_s,degree),
    :n_Γg_s   => get_normal_vector(Γg_s),
    :Γg_f     => Γg_f,
    :dΓg_f    => Measure(Γg_f,degree),
    :n_Γg_f   => get_normal_vector(Γg_f),
    :Γ        => Γ,
    :dΓ       => Measure(Γ,degree),
    :n_Γ      => get_normal_vector(Γ),
    :Ω_act_s  => Ω_act_s,
    :dΩ_act_s => Measure(Ω_act_s,degree),
    :Ω_act_f  => Ω_act_f,
    :dΩ_act_f => Measure(Ω_act_f,degree),
    :Γi       => Γi,
    :dΓi      => Measure(Γi,degree),
    :n_Γi     => get_normal_vector(Γi),
    :ψ_s      => ψ_s,
    :ψ_f      => ψ_f,
  )
end

# Setup spaces
uin(x) = VectorValue(16x[2]*(H-x[2]),0.0)
uin_dot_e1(x) = uin(x)⋅VectorValue(1.0,0.0)

reffe_σ = ReferenceFE(lagrangian,Gridap.TensorValues.SymTensorValue{D,Float64},order)
reffe_u = ReferenceFE(lagrangian,VectorValue{D,Float64},order)
reffe_p = ReferenceFE(lagrangian,Float64,order)
reffe_d = ReferenceFE(lagrangian,VectorValue{D,Float64},order)

function build_spaces(Ω_act_s,Ω_act_f)
  # Test spaces
  Σ = TestFESpace(Ω_act_f,reffe_σ,conformity=:H1)
  V = TestFESpace(Ω_act_f,reffe_u,conformity=:H1,dirichlet_tags=["Gamma_f_D","Gamma_Top","Gamma_Bottom","Gamma_s_D"])
  Q = TestFESpace(Ω_act_f,reffe_p,conformity=:H1)
  T = TestFESpace(Ω_act_s,reffe_d,conformity=:H1,dirichlet_tags=["Gamma_s_D","Gamma_Bottom"])

  # Trial spaces
  U = TrialFESpace(V,[uin,VectorValue(0.0,0.0),VectorValue(0.0,0.0),VectorValue(0.0,0.0)])
  P = TrialFESpace(Q)
  R = TrialFESpace(T)

  # Multifield spaces
  ΣUP = MultiFieldFESpace([Σ,U,P])
  ΣVQ = MultiFieldFESpace([Σ,V,Q])
  return (ΣUP,ΣVQ),(R,T)
end

### Weak form
## Fluid
# Properties
μ = 1

# Stabilization parameters
γσ = 1;
γu = 0.01;
γp = 0.1;
γb = 15;

h3 = (x->x^3) ∘ hₕ
γ_b(h) = γb*μ/h
γb_h = γ_b ∘ hₕ
s_σ(σ,τ) = γσ/(2μ)*mean(h3)*(jump(Ω.n_Γg_f ⋅ ∇(σ)) ⊙ jump(Ω.n_Γg_f ⋅ ∇(τ)))
s_u(u,v) = 2μ*γu*mean(hₕ)*(jump(Ω.n_Γi ⋅ ∇(u)) ⋅ jump(Ω.n_Γi ⋅ ∇(v)))
s_p(p,q) = γp/(2μ)*mean(h3)*(jump(Ω.n_Γi ⋅ ∇(p)) ⋅ jump(Ω.n_Γi ⋅ ∇(q)))

ah_Ω(σ,v) = σ ⊙ ε(v)
bh_Ω(p,v) = - p*(∇⋅v)
ah_Γ(σ,v,n_Γ) = -n_Γ ⋅ (σ ⋅ v)
bh_Γ(p,v,n_Γ) = n_Γ ⋅ (v*p)
Ah_Ω((σ,u,p),(τ,v,q)) = 1/(2μ)*(σ ⊙ τ) + ah_Ω(σ,v) - ah_Ω(τ,u) + bh_Ω(p,v) - bh_Ω(q,u) + Ω.ψ_f*p*q
Ah_Γ((σ,u,p),(τ,v,q),n_Γ) = γb_h*(u⋅v) + ah_Γ(σ,v,n_Γ) - ah_Γ(τ,u,n_Γ) + bh_Γ(p,v,n_Γ) - bh_Γ(q,u,n_Γ)

function a_fluid((σ,u,p),(τ,v,q),φ)
  n_Γ = -get_normal_vector(Ω.Γ)
  return ∫(Ah_Ω((σ,u,p),(τ,v,q)))Ω.dΩf +
    ∫(Ah_Γ((σ,u,p),(τ,v,q),n_Γ))Ω.dΓ +
    ∫(s_σ(σ,τ))Ω.dΓg_f + ∫(s_u(u,v) + s_p(p,q))Ω.dΓi
end

l_fluid((τ,v,q),φ) =  ∫(0q)Ω.dΩf

(ΣUP,ΣVQ),_ = build_spaces(Ω.Ω_act_s,Ω.Ω_act_f)
op = AffineFEOperator((x,y)->a_fluid(x,y,φh),y->l_fluid(y,φh),ΣUP,ΣVQ)

xh = solve(op)
writevtk(Ω.Ωf,files_path*"Omega_f_init",
  cellfields=["uh"=>xh[2],"ph"=>xh[3],"σh"=>xh[1]])

nothing

# ## Structure
# # Material parameters
# function lame_parameters(E,ν)
#   λ = (E*ν)/((1+ν)*(1-2*ν))
#   μ = E/(2*(1+ν))
#   (λ, μ)
# end
# λs, μs = lame_parameters(1.0,0.3)
# # Stabilization
# α_Gd = 1e-3
# k_d = 1.0
# γ_Gd(h) = α_Gd*(λs + μs)*h^3
# γ_Gd_h = mean(γ_Gd ∘ hₕ)
# # Terms
# σ(ε) = λs*tr(ε)*_I + 2*μs*ε
# a_s_Ω(d,s) = ε(s) ⊙ (σ ∘ ε(d)) # Elasticity
# j_s_k(d,s) = γ_Gd_h*(jump(Ω.n_Γg_f ⋅ ∇(s)) ⋅ jump(Ω.n_Γg_f ⋅ ∇(d)))
# v_s_ψ(d,s) = (k_d*Ω.ψ_s)*(d⋅s) # Isolated volume term

# function a_solid(((u,p),),d,s,φ)
#   return ∫(a_s_Ω(d,s))Ω.dΩs +
#     ∫(j_s_k(d,s))Ω.dΓg_f +
#     ∫(v_s_ψ(d,s))Ω.dΩs
# end
# function l_solid(((u,p),),s,φ)
#   n = -get_normal_vector(Ω.Γ)
#   return ∫(-(1-Ω.ψ_s)*(n ⋅ σf(u,p)) ⋅ s)Ω.dΓ
# end

# ## Optimisation functionals
# vol_D = sum(∫(1)dΩ_act)
# iso_vol_frac(φ) = ∫(Ω.ψ_s/hmin^2)Ω.dΩs
# J_comp(((u,p),d),φ) = ∫(ε(d) ⊙ (σ ∘ ε(d)))Ω.dΩs + iso_vol_frac(φ)
# Vol(((u,p),d),φ) = ∫(1/vol_D)Ω.dΩs - ∫(vf/vol_D)dΩ_act
# dVol(q,(u,p,d),φ) = ∫(-1/vol_D*q/(abs(Ω.n_Γ ⋅ ∇(φ))))Ω.dΓ

# ## Staggered operators
# state_collection = EmbeddedCollection_in_φh(model,φh) do _φh
#   update_collection!(Ω,_φh)
#   (UP,VQ),(R,T) = build_spaces(Ω.Ω_act_s,Ω.Ω_act_f)
#   solver = StaggeredFESolver([ls,ls]);
#   op = StaggeredAffineFEOperator([a_fluid,a_solid],[l_fluid,l_solid],[UP,R],[VQ,T])
#   state_map = StaggeredAffineFEStateMap(op,V_φ,_φh;solver,adjoint_solver=solver)
#   (;
#     :state_map => state_map,
#     :J => StaggeredStateParamMap(J_comp,state_map),
#     :C => map(Ci -> StaggeredStateParamMap(Ci,state_map),[Vol,])
#   )
# end

# pcf = EmbeddedPDEConstrainedFunctionals(state_collection;analytic_dC=[dVol])

# ## Evolution Method
# reinit_nls = NewtonSolver(ls;maxiter=20,rtol=1.e-14,verbose=true)

# evo = CutFEMEvolver(V_φ,dΩ_act,hₕ;max_steps,γg=0.5,ode_ls=ls)
# reinit1 = StabilisedReinitialiser(V_φ,dΩ_act,hₕ;stabilisation_method=ArtificialViscosity(1.0),nls=reinit_nls)
# reinit2 = StabilisedReinitialiser(V_φ,dΩ_act,hₕ;stabilisation_method=InteriorPenalty(V_φ;γg=1.0),nls=reinit_nls)
# ls_evo = LevelSetEvolution(evo,GridapTopOpt.MultiStageStabilisedReinitialiser([reinit1,reinit2]))

# ## Hilbertian extension-regularisation problems
# alpha = 4
# _α(hₕ) = (alpha*hₕ)^2
# a_hilb(p,q) =∫((_α ∘ hₕ)*∇(p)⋅∇(q) + p*q)dΩ_act;
# vel_ext = VelocityExtension(a_hilb,U_reg,V_reg;ls=hilb_ls)

# ## Optimiser
# optimiser = AugmentedLagrangian(pcf,ls_evo,vel_ext,φh;maxiter=300,
#   γ=γ_evo,verbose=true,constraint_names=[:Vol],Λ_update_tol = 0.01vf)
# for (it,(uh,ph,dh),φh) in optimiser
#   if iszero(it % iter_mod)
#     writevtk(Ω_act,files_path*"Omega_act_$it",
#       cellfields=["φ"=>φh,"|∇(φ)|"=>(norm ∘ ∇(φh)),"uh"=>uh,"ph"=>ph,"dh"=>dh,
#         "ψ_s"=>Ω.ψ_s,"ψ_f"=>Ω.ψ_f])
#     writevtk(Ω.Ωf,files_path*"Omega_f_$it",
#       cellfields=["uh"=>uh,"ph"=>ph,"dh"=>dh])
#     writevtk(Ω.Ωs,files_path*"Omega_s_$it",
#       cellfields=["uh"=>uh,"ph"=>ph,"dh"=>dh])
#   end
#   write_history(path*"/history.txt",optimiser.history)

#   isolated_vol = sum(iso_vol_frac(φh))
#   println(" --- Isolated volume: ",isolated_vol)
# end
# it = get_history(optimiser).niter; uh,ph,dh = get_state(pcf)
# writevtk(Ω_act,path*"Omega_act_$it",
#   cellfields=["φ"=>φh,"|∇(φ)|"=>(norm ∘ ∇(φh)),"uh"=>uh,"ph"=>ph,"dh"=>dh])
# writevtk(Ω.Ωf,path*"Omega_f_$it",
#   cellfields=["uh"=>uh,"ph"=>ph,"dh"=>dh])
# writevtk(Ω.Ωs,path*"Omega_s_$it",
#   cellfields=["uh"=>uh,"ph"=>ph,"dh"=>dh])
# nothing