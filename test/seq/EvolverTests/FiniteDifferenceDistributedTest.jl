module FiniteDifferenceDistributedTest
# The finite-difference evolver and reinitialiser give the same result on a serial model and
# on a distributed (DebugArray) model, for FE order 1 and 2. Order >= 2 permutes the dofs into
# a structured order, and the permuted vector's ghosts must match the FE dofs' ghosts.
using Test
using Gridap, GridapDistributed, PartitionedArrays, GridapTopOpt

function run_case(model;order)
  V = TestFESpace(model,ReferenceFE(lagrangian,Float64,order))
  φh = interpolate(x -> sqrt((x[1]-0.4)^2+(x[2]-0.6)^2)-0.25,V)
  velh = interpolate(x -> 1.0 + x[1]*x[2],V)
  evo = FiniteDifferenceEvolver(FirstOrderStencil(2,Float64),model,V;max_steps=10)
  reinit = FiniteDifferenceReinitialiser(FirstOrderStencil(2,Float64),model,V;tol=1e-3,max_steps=20)
  dΩ = Measure(Triangulation(model),2*order+2)
  φ = get_free_dof_values(φh)
  moments(φ) = (sum(∫(FEFunction(V,φ))dΩ), sum(∫(FEFunction(V,φ)*FEFunction(V,φ))dΩ))
  evolve!(evo,φ,get_free_dof_values(velh),0.5)
  e = moments(φ)
  reinit!(reinit,φ)
  r = moments(φ)
  return e, r
end

domain, cells = (0,1,0,1), (16,16)
for order in (1,2)
  serial = run_case(CartesianDiscreteModel(domain,cells);order)
  distributed = with_debug() do distribute
    ranks = distribute(LinearIndices((4,)))
    run_case(CartesianDiscreteModel(ranks,(2,2),domain,cells);order)
  end
  for (s,d) in zip(serial,distributed)
    @test all(isapprox.(s,d;rtol=1e-10))
  end
end

end # module
