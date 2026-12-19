module GridapTopOptMmgExt

using Gridap.Geometry: DiscreteModel
using GridapTopOpt
using GridapMmg

function GridapTopOpt._remesh_levelset(model_old::DiscreteModel,φh;kwargs...)
  return GridapMmg.remesh_levelset(model_old,φh;kwargs...)
end

end
