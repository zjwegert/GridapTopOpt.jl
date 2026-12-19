"""
    abstract type AbstractBodyFittedCollection end

Abstract supertype for collections of body-fitted mesh objects (models,
triangulations, measures, FE spaces, etc.) that are rebuilt when the underlying
`DiscreteModel` is remeshed.

Subtypes must store their current objects in an `objects::Dict{Symbol,Any}` field
(or overload `snapshot` and `restore!`) and implement `update_collection!`.
"""
abstract type AbstractBodyFittedCollection end

snapshot(c::AbstractBodyFittedCollection) = getfield(c,:objects)

function restore!(c::AbstractBodyFittedCollection,snap::Dict{Symbol,Any})
  setfield!(c,:objects,snap)
  return c
end

# Extended in `ext/GridapTopOptMmgExt.jl` when `GridapMmg` is loaded.
function _remesh_levelset(model_old,φh;kwargs...)
  error(
    "GridapMmg is required to remesh an MmgCollection. " *
    "Please load it with `using GridapMmg` (and ensure it is installed in your environment)."
  )
end

"""
    mutable struct MmgCollection <: AbstractBodyFittedCollection

A collection of FE objects defined on a body-fitted mesh updated via
`GridapMmg.remesh_levelset` (loaded automatically via the `GridapTopOptMmgExt`
package extension when `using GridapMmg` is active).

Each call to `update_collection!` replaces `objects` with a fresh
`Dict{Symbol,Any}` populated by executing `recipes` on the newly remeshed
`model`, leaving prior `snapshot`s untouched for cheap rollback during
line search.

!!! warning "Experimental"
    Body-fitted mesh support is experimental and its API may change in future
    releases.

# Fields
- `recipes::Vector{Function}`: Functions `r(model)` returning key-value pairs
  (e.g. a `NamedTuple` or `Dict`) of derived objects. `:model => model` is
  populated automatically before running recipes.
- `objects::Dict{Symbol,Any}`: Current collection of objects, accessible via
  `c.key` or `c[:key]`.
- `mmg_kwargs::NamedTuple`: Keyword arguments forwarded to `remesh_levelset`.
"""
mutable struct MmgCollection <: AbstractBodyFittedCollection
  const recipes    :: Vector{Function}
  objects          :: Dict{Symbol,Any}
  const mmg_kwargs :: NamedTuple
end

function MmgCollection(recipes::Function,mmg_kwargs::NamedTuple=(;))
  MmgCollection(Function[recipes],Dict{Symbol,Any}(),mmg_kwargs)
end

function MmgCollection(recipes::Vector{<:Function},mmg_kwargs::NamedTuple=(;))
  MmgCollection(Function[recipes...],Dict{Symbol,Any}(),mmg_kwargs)
end

function MmgCollection(
  recipes::Union{<:Function,Vector{<:Function}},
  mmg_kwargs::NamedTuple,
  model_old::Union{<:DiscreteModel,<:DistributedDiscreteModel},
  φ;
  adapt::Bool=false
)
  c = MmgCollection(recipes,mmg_kwargs)
  return update_collection!(c,model_old,φ;adapt)
end

(c::MmgCollection)(model_old,φh;adapt::Bool=true) = update_collection!(c,model_old,φh;adapt)
(c::MmgCollection)(φh;adapt::Bool=true) = update_collection!(c,c.model,φh;adapt)

update_collection!(c::MmgCollection,φh;adapt::Bool=true) = update_collection!(c,c.model,φh;adapt)

function update_collection!(c::MmgCollection,model_old,φh;adapt::Bool=true)
  model = _remesh_levelset(model_old,φh;adapt,getfield(c,:mmg_kwargs)...)
  new_objects = Dict{Symbol,Any}(:model => model)
  for r in getfield(c,:recipes)
    merge!(new_objects,pairs(r(model)))
  end
  setfield!(c,:objects,new_objects)
  return c
end

function add_recipe!(c::MmgCollection,r::Function)
  push!(getfield(c,:recipes),r)
  return c
end

function add_recipe!(c::MmgCollection,r::Function,model_old,φh;adapt::Bool=true)
  push!(getfield(c,:recipes),r)
  return update_collection!(c,model_old,φh;adapt)
end

function add_recipe!(c::MmgCollection,r::Function,φh;adapt::Bool=true)
  push!(getfield(c,:recipes),r)
  return update_collection!(c,φh;adapt)
end

Base.getindex(c::AbstractBodyFittedCollection,key) = getfield(c,:objects)[key]

function Base.getproperty(c::AbstractBodyFittedCollection,sym::Symbol)
  objects = getfield(c,:objects)
  if haskey(objects,sym)
    return objects[sym]
  else
    return getfield(c,sym)
  end
end

function Base.propertynames(c::AbstractBodyFittedCollection,private::Bool=false)
  (fieldnames(typeof(c))...,keys(getfield(c,:objects))...)
end
