module GridapTopOptSequentialTests

using Test

@time @testset "StateMapTests" begin include("StateMapTests/runtests.jl") end
@time @testset "UtilityTests" begin include("UtilityTests/runtests.jl") end
@time @testset "EmbeddedTests" begin include("EmbeddedTests/runtests.jl") end
@time @testset "BodyFittedTests" begin include("BodyFittedTests/runtests.jl") end
@time @testset "ReinitialiserTests" begin include("ReinitialiserTests/runtests.jl") end
@time @testset "EvolverTests" begin include("EvolverTests/runtests.jl") end
@time @testset "GridapTopOptTests" begin include("GridapTopOptTests/runtests.jl") end
@time @testset "PolytopalCuttersTests" begin
  include("PolytopalCuttersTests/runtests.jl")
  include("PolytopalCuttersTests/runtests1.jl")
  include("PolytopalCuttersTests/runtests2_2d.jl")
  include("PolytopalCuttersTests/runtests2_3d_vol.jl")
  include("PolytopalCuttersTests/runtests2_3d_boundary_caseB.jl")
  include("PolytopalCuttersTests/runtests2_3d_boundary_caseC.jl")
  include("PolytopalCuttersTests/runtests2_3d_boundary_MF.jl")
  include("PolytopalCuttersTests/runtests3_2d.jl")
  include("PolytopalCuttersTests/runtests3_3d_vol.jl")
  include("PolytopalCuttersTests/runtests3_3d_boundary_1.jl")
  include("PolytopalCuttersTests/runtests3_3d_boundary_2.jl")
  include("PolytopalCuttersTests/runtests3_3d_boundary_3.jl")
end

end # module