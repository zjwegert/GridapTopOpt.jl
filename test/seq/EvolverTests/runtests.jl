module EvolverTests

using Test

@testset "CutFEM evolution" begin include("CutFEMEvolveTest.jl") end
@testset "Finite difference: serial vs distributed" begin include("FiniteDifferenceDistributedTest.jl") end

end # module