### PartitionedArrays extensions

import Base: size, broadcasted
using PartitionedArrays: BroadcastedPVector
using GridapDistributed: BlockPArray, BlockPBroadcasted
size(a::BroadcastedPVector)=(length(a.own_values)+length(a.ghost_values),)
size(a::BroadcastedPVector{A,Nothing,C}) where {A,C}= (length(a.own_values),)

Base.:*(a::AbstractThunk,b::PVector) = unthunk(a)*b
Base.:*(b::PVector,a::AbstractThunk) = b*unthunk(a)
Base.:/(b::PVector,a::AbstractThunk) = b/unthunk(a)
LinearAlgebra.rmul!(a::PVector,v::AbstractThunk) = rmul!(a,unthunk(v))
Base.broadcasted(f, a::AbstractThunk, b::Union{PVector,BroadcastedPVector}) = broadcasted(f,unthunk(a),b)
Base.broadcasted(f, a::Union{PVector,BroadcastedPVector}, b::AbstractThunk) = broadcasted(f,a,unthunk(b))

### GridapDistributed extensions
Base.:*(a::AbstractThunk,b::BlockPArray) = unthunk(a)*b
Base.:*(b::BlockPArray,a::AbstractThunk) = b*unthunk(a)
Base.:/(b::BlockPArray,a::AbstractThunk) = b/unthunk(a)
LinearAlgebra.rmul!(a::BlockPArray,v::AbstractThunk) = rmul!(a,unthunk(v))
Base.broadcasted(f, a::AbstractThunk, b::Union{BlockPArray,BlockPBroadcasted}) = broadcasted(f,unthunk(a),b)
Base.broadcasted(f, a::Union{BlockPArray,BlockPBroadcasted}, b::AbstractThunk) = broadcasted(f,a,unthunk(b))

### GridapTopOpt extensions
adjoint_solve!(a::AbstractFEStateMap,b::AbstractThunk) = adjoint_solve!(a,unthunk(b))

### MultiField extensions (these should go in Gridap)
# Serial
function combine_fields(::MultiFieldFESpace,u...)
  mortar([u...])
end

# Distributed
function combine_fields(V::DistributedMultiFieldFESpace{<:ConsecutiveMultiFieldStyle},u...)
  uhs = FEFunction.(V,u) # This could be done better, needed for ghosts
  us = get_free_dof_values.(uhs)
  _u = map(combine_fields,local_views(V),map(local_views,us)...)
  PVector(_u,partition(get_free_dof_ids(V)))
end

function GridapTopOpt.combine_fields(V::GridapTopOpt.DistributedMultiFieldFESpace{<:BlockMultiFieldStyle},u::PVector{T}...) where T
  gids = map(get_free_dof_ids,GridapTopOpt.blocks(V))
  GridapTopOpt.BlockPVector([u...],gids)
end

function GridapTopOpt.combine_fields(V::GridapTopOpt.DistributedMultiFieldFESpace{<:BlockMultiFieldStyle},u...)
  gids = map(get_free_dof_ids,GridapTopOpt.blocks(V))
  _u = map(psubarray_to_pvec,u)
  GridapTopOpt.BlockPVector([_u...],gids)
end

function psubarray_to_pvec(p::PVector{<:SubArray}) # Local collection
  v = map(collect,local_views(p))
  PVector(v,p.index_partition)
end

function psubarray_to_pvec(p::PVector) # Do nothing
  p
end

# combine_fields rrule
function ChainRulesCore.rrule(::typeof(combine_fields),V,u...)
  function pullback(y)
    # Unpack y into contributions from each seperate field in u
    ys = map(i->restrict(V,y,i),Base.OneTo(length(V)))
    return (NoTangent(),NoTangent(),ys...)
  end
  return combine_fields(V,u...), y->pullback(y)
end

# restrict rrule
function ChainRulesCore.rrule(::typeof(restrict),V,u,i)
  function pullback(y)
    u0 = zero_free_values(V);
    _u = map(i->restrict(V,u0,i),Base.OneTo(length(V)))
    ys = combine_fields(V,_u[1:i-1]...,y,_u[i+1:end]...)
    return (NoTangent(),NoTangent(),ys,NoTangent())
  end
  return restrict(V,u,i), y->pullback(y)
end

### Zygote extensions to enable compat with PartitionedArrays

# This method is compatible with PVector inputs. This could be Zygote.withjacobian,
# but the output isn't compatible with the default Zygote API (eltype(grad)<:Matrix),
# so we define a new function instead.
#
# Notes:
# - TODO: I'm not super happy about creating several PVectors in the below, but
#   it is the easiest way to get a nice structure in `grad` that conforms to
#   the serial version. Perhaps adjust in future.
#     Note that this is almost the same as `Zygote.withjacobian` except we return
#   Tuples of Tuples of PVectors instead of Tuples of Matrices. The latter
#   isn't compatible unless we use BlockPMatrix? - maybe this is better in future...
#
# - We specify `ignore_pullback` to allow us to avoid computing gradients for some terms.
#   This is useful for when we have an analytic derivative and don't want to compute the
#   adjoint because this requires a solution to an FE problem.
"""
    val_and_jacobian(f, args...;ignore_pullback=[])

Compute the value and jacobian of f at args. Equivalent to `Zygote.withjacobian` except this is compatible with PartitionedArrays.

Terms in the output of f can be ignored by specifying their indices in `ignore_pullback`. This is useful for when we have an analytic derivative.
"""
function val_and_jacobian(f, args...;ignore_pullback=[])
  y, back = Zygote.pullback(Zygote._jvec∘f, args...)
  out = map(args) do x
    T = promote_type(eltype(x), eltype(y))
    dx = [similar(x,T) for _ in eachindex(y)]
  end
  delta = Zygote._eyelike(y)
  for k in LinearIndices(y)
    if k ∈ ignore_pullback
      map(dx->fill!(dx[k],0.0),out)
      continue
    end
    grads = back(delta[:,k])
    for (dx, grad) in zip(out, grads)
      copyto!(dx[k], grad)
    end
  end
  (val=y, grad=out)
end

# Equivalent `Zygote.withgradient` call that is compatible with PartitionedArrays
"""
    val_and_gradient(f, args...)

Compute the value and gradient of f at args. Equivalent to `Zygote.withgradient` except this is compatible with PartitionedArrays.
"""
function val_and_gradient(f, args...)
  y, back = Zygote.pullback(f, args...)
  grad = back(Zygote.sensitivity(y))
  (val=y, grad)
end

"""
    Hvp(f,p,v)

Compute the Hessian-vector product of f at p in the direction of v using forward-over-reverse AD.
"""
function Hvp(f,p,v)
  ∇f = p->val_and_gradient(f,p).grad[1]
  ForwardDiff.derivative(α -> ∇f(p + α*v), 0)
end

# FowardDiff extensions
@inline ForwardDiff.extract_derivative(::Type{T}, y::PVector) where {T} = Base.Fix1(ForwardDiff.extract_derivative,T).(y)