"""
    struct BodyFittedVelocityExtension <: AbstractVelocityExtension

Dynamic wrapper around [`VelocityExtension`](@ref) for a body-fitted mesh
collection. The underlying stiffness matrix `K` and solver factorisation are
rebuilt **lazily** whenever `collection.model` changes and `project!`,
`get_matrix`, or `get_reg_space` is called — avoiding assembly and factorisation
on rejected line-search trial meshes.

Expected keys in `collection`: `:model`, `trial_key` (default `:U_reg`), and
`test_key` (default `:V_reg`).
"""
mutable struct BodyFittedVelocityExtension{C<:AbstractBodyFittedCollection,L<:LinearSolver,A} <: AbstractVelocityExtension
  const biform        :: Function
  const collection    :: C
  const ls            :: L
  const assem_builder :: A
  const trial_key     :: Symbol
  const test_key      :: Symbol
  model               :: Union{Nothing,DiscreteModel,DistributedDiscreteModel}
  vel_ext             :: Union{Nothing,VelocityExtension}

  function BodyFittedVelocityExtension(
    biform::Function,
    collection::C;
    ls::L=LUSolver(),
    assem_builder::A=SparseMatrixAssembler,
    trial_key::Symbol=:U_reg,
    test_key::Symbol=:V_reg
  ) where {C<:AbstractBodyFittedCollection,L<:LinearSolver,A}
    new{C,L,A}(biform,collection,ls,assem_builder,trial_key,test_key,nothing,nothing)
  end
end

function _get_velocity_extension(v::BodyFittedVelocityExtension)
  model = v.collection.model
  if isnothing(v.vel_ext) || v.model !== model
    U_reg = getproperty(v.collection,v.trial_key)
    V_reg = getproperty(v.collection,v.test_key)
    assem = v.assem_builder(U_reg,V_reg)
    v.vel_ext = VelocityExtension(v.biform,U_reg,V_reg;assem,ls=v.ls)
    v.model = model
  end
  return v.vel_ext
end

Gridap.Algebra.get_matrix(v::BodyFittedVelocityExtension) = get_matrix(_get_velocity_extension(v))
get_reg_space(v::BodyFittedVelocityExtension) = get_reg_space(_get_velocity_extension(v))

function project!(v::BodyFittedVelocityExtension,dF::AbstractVector,V_vel,uhd)
  return project!(_get_velocity_extension(v),dF,V_vel,uhd)
end

function project!(v::BodyFittedVelocityExtension,dF_vec::Vector{<:AbstractVector},V_vel,uhd)
  isempty(dF_vec) && return dF_vec
  vel_ext = _get_velocity_extension(v)
  return broadcast(dF -> project!(vel_ext,dF,V_vel,uhd),dF_vec)
end
