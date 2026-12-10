module HeatReintialiserTest

using Gridap, Gridap.Adaptivity, Gridap.Geometry, Gridap.Helpers
using GridapEmbedded, GridapEmbedded.LevelSetCutters
using GridapTopOpt, GridapSolvers
using Test
using PartitionedArrays
using GridapDistributed

function main(model)
  Ω = Triangulation(model)
  dΩ = Measure(Ω,2)

  order = 1
  reffe_scalar = ReferenceFE(lagrangian,Float64,order)
  V_φ = TestFESpace(model,reffe_scalar)

  ## Level-set function
  f((x,y)) = (x-0.5)^2+(y-0.5)^2-0.35^2
  f_sdf((x,y)) = sqrt((x-0.5)^2+(y-0.5)^2)-0.35
  φh = interpolate(f,V_φ)
  φh0 = interpolate(f_sdf,V_φ)

  reinit_method = HeatReinitialiser(V_φ,model)
  reinit!(reinit_method,φh);

  L2error(u) = sqrt(sum(∫(u ⋅ u)dΩ))
  # Check |∇(φh)|
  @test abs(L2error(norm ∘ ∇(φh))-1) < 1e-3

  # Check φh error
  @test L2error(φh-φh0) < 1e-3

  geo = DiscreteGeometry(φh,model)
  geo0 = DiscreteGeometry(φh0,model)
  cutgeo = cut(model,geo)
  cutgeo0 = cut(model,geo0)
  Γ = EmbeddedBoundary(cutgeo)
  Γ0 = EmbeddedBoundary(cutgeo0)
  map(local_views(Γ),local_views(Γ0)) do Γ,Γ0
    @test norm(Γ.parent.subfacets.point_to_coords - Γ0.parent.subfacets.point_to_coords,Inf) < 1e-3
    nothing
  end

  # Check correct_ls_tol: the default tolerance leaves some DOFs closer to zero than 1e-3
  reinit_method_tol = HeatReinitialiser(V_φ,model;correct_ls_tol=1e-3)
  φh_tol = interpolate(f,V_φ)
  reinit!(reinit_method_tol,φh_tol)
  @test minimum(abs,get_free_dof_values(φh)) < 1e-3
  @test minimum(abs,get_free_dof_values(φh_tol)) >= 1e-3
end

with_mpi() do distribute
  mesh_parts = (2,2)
  ranks = distribute(LinearIndices((prod(mesh_parts),)))
  _model = CartesianDiscreteModel(ranks,mesh_parts,(0,1,0,1),(101,101))
  base_model = UnstructuredDiscreteModel(_model)
  ref_model = refine(base_model, refinement_method = "barycentric")
  model = get_model(ref_model)

  main(_model) # QUAD
  main(model)  # TRI
end

end