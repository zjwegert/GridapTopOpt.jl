module ArtificialViscosityStabilisedReinitTest
using Test

using GridapTopOpt
using Gridap, Gridap.Geometry, Gridap.Adaptivity
using GridapEmbedded, GridapEmbedded.LevelSetCutters

order = 1
n = 101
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

φh = interpolate(x->-(x[1]-0.5)^2-(x[2]-0.5)^2+0.25^2,V_φ)
φh0 = interpolate(x->-sqrt((x[1]-0.5)^2+(x[2]-0.5)^2)+0.25,V_φ)

Ωs = EmbeddedCollection(model,φh) do cutgeo,_,_
  Γ = EmbeddedBoundary(cutgeo)
  (;
    :Γ => Γ,
    :dΓ => Measure(Γ,2*order)
  )
end

ls_evo = CutFEMEvolver(V_φ,dΩ,h)
ls_reinit = StabilisedReinitialiser(V_φ,dΩ,h;stabilisation_method=ArtificialViscosity(1.5h))
evo = LevelSetEvolution(ls_evo,ls_reinit)
φ = copy(get_free_dof_values(φh))
reinit!(evo,φh);

# Check reinit! with a vector of DOFs
reinit!(evo,φ);
@test φ ≈ get_free_dof_values(φh)

L2error(u) = sqrt(sum(∫(u ⋅ u)dΩ))
# Check |∇(φh)|
@test abs(L2error(norm ∘ ∇(φh))-1) < 1e-3

# Check φh error
@test L2error(φh-φh0) < 1e-3

# Check facet coords
geo = DiscreteGeometry(φh,model)
geo0 = DiscreteGeometry(φh0,model)
cutgeo = cut(model,geo)
cutgeo0 = cut(model,geo0)
Γ = EmbeddedBoundary(cutgeo)
Γ0 = EmbeddedBoundary(cutgeo0)
@test norm(Γ.subfacets.point_to_coords - Γ0.subfacets.point_to_coords,Inf) < 1e-3

# Check correct_ls_tol: the default tolerance leaves some DOFs closer to zero than 1e-3
ls_reinit_tol = StabilisedReinitialiser(V_φ,dΩ,h;stabilisation_method=ArtificialViscosity(1.5h),correct_ls_tol=1e-3)
φh_tol = interpolate(x->-(x[1]-0.5)^2-(x[2]-0.5)^2+0.25^2,V_φ)
_,cache_tol = reinit!(ls_reinit_tol,φh_tol)
@test minimum(abs,get_free_dof_values(φh)) < 1e-3
@test minimum(abs,get_free_dof_values(φh_tol)) >= 1e-3
φh_tol = interpolate(x->-(x[1]-0.5)^2-(x[2]-0.5)^2+0.25^2,V_φ)
reinit!(ls_reinit_tol,φh_tol,cache_tol)
@test minimum(abs,get_free_dof_values(φh_tol)) >= 1e-3

# writevtk(
#   Ω,"results/test_evolve",
#   cellfields=[
#   "φh0"=>φh0,"|∇φh0|"=>norm ∘ ∇(φh0),
#   "φh_reinit"=>φh_reinit,"|∇φh_reinit|"=>norm ∘ ∇(φh_reinit)
#   ]
# )

end