module BodyFittedTests

using Test

@time @testset "BodyFittedCoreTests" begin include("BodyFittedCoreTests.jl") end
@time @testset "BodyFittedIsolatedVolumesTests" begin include("BodyFittedIsolatedVolumesTests.jl") end
if Base.find_package("GridapMmg") !== nothing
  @time @testset "BodyFittedMmgTests" begin include("BodyFittedMmgTests.jl") end
else
  @info "Skipping BodyFittedMmgTests (GridapMmg not installed in active environment)"
end

end # module
