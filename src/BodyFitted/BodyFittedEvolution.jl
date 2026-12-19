###################################
### BodyFittedHeatReinitialiser ###
###################################

"""
    struct BodyFittedHeatReinitialiser <: Reinitialiser

Heat-method reinitialiser on a body-fitted mesh collection. Computes an
approximate signed distance function to the conforming interface `Γ` stored in
`data` (with `φ = 0` enforced strongly on `V_φ_constrained`, `φ < 0` on the
`inside` side where `n_Γ` points outward, and `φ > 0` on the `outside` side).

Expected keys in `data`: `:model`, `:V_φ`, `:V_φ_constrained`, `:V_x`, `:dM`,
`:dΓ`, `:n_Γ`.
"""
struct BodyFittedHeatReinitialiser{C<:AbstractBodyFittedCollection,LX<:LinearSolver,LS<:LinearSolver} <: Reinitialiser
  data   :: C
  x_ls   :: LX
  sdf_ls :: LS
  function BodyFittedHeatReinitialiser(
    data::C;
    x_ls::LX=LUSolver(),
    sdf_ls::LS=LUSolver()
  ) where {C<:AbstractBodyFittedCollection,LX<:LinearSolver,LS<:LinearSolver}
    new{C,LX,LS}(data,x_ls,sdf_ls)
  end
end

function reinit!(m::BodyFittedHeatReinitialiser,φ::AbstractVector,cache=nothing)
  φh = FEFunction(m.data.V_φ,φ)
  return reinit!(m,φh,cache)
end

function reinit!(m::BodyFittedHeatReinitialiser,φh,cache=nothing)
  data = m.data
  V_φ = data.V_φ
  V_φ_constrained = data.V_φ_constrained
  V_x = data.V_x
  model = data.model
  dM = data.dM
  dΓ = data.dΓ
  n = data.n_Γ
  h = get_element_diameter_field(model)

  # Step 1 -- Solve (I - tΔ)X = {Γ_n on Γ, 0 otherwise} for small t on M
  t = h*h
  A1(u,v) = ∫(u ⋅ v + t*(∇(u) ⊙ ∇(v)))dM
  L1(v) = ∫(n ⋅ mean(v))dΓ
  x_op = AffineFEOperator(A1,L1,V_x,V_x)
  xh = solve(LinearFESolver(m.x_ls),x_op)

  # Step 2 -- Solve ΔΦ = ∇ ⋅ (X/|X|) on M with Φ = 0 on Γ
  norm_x(x) = let nx = norm(x); iszero(nx) ? zero(x) : x / nx end
  A2(u,v) = ∫(∇(u) ⋅ ∇(v))dM
  L2(v) = ∫((norm_x ∘ xh) ⋅ ∇(v))dM
  sdf_op = AffineFEOperator(A2,L2,V_φ_constrained,V_φ_constrained)
  sdfh = solve(LinearFESolver(m.sdf_ls),sdf_op)
  sdfh_free = interpolate(sdfh,V_φ)

  φ = get_free_dof_values(φh)
  copyto!(φ,get_free_dof_values(sdfh_free))
  check_consistent!(φ)

  return φ,nothing
end

#########################################
### BodyFittedInteriorPenaltyEvolver ###
#########################################

"""
    struct BodyFittedInteriorPenaltyEvolver <: Evolver

Crank-Nicolson continuous interior penalty (CIP) transport evolver for a
level-set function advected by a **vector** velocity field `βh`:

``\\frac{\\partial\\phi}{\\partial t} + \\boldsymbol{\\beta}\\cdot\\nabla\\phi = 0.``

`βh` is normalised directly by the Hilbertian norm induced by `vel_ext.biform`,
i.e.
``\\boldsymbol{\\beta} = \\boldsymbol{\\beta}_h / (\\epsilon + \\sqrt{b(\\boldsymbol{\\beta}_h, \\boldsymbol{\\beta}_h)})``.

Expected keys in `msh_data`: `:model`, `:V_φ`, `vel_space_key` (default `:V_β`),
`:dM`, `:dΓg`, `:n_Γg`.
"""
struct BodyFittedInteriorPenaltyEvolver{L<:LinearSolver,C<:AbstractBodyFittedCollection,V<:BodyFittedVelocityExtension,P<:NamedTuple} <: Evolver
  ode_ls   :: L
  msh_data :: C
  vel_ext  :: V
  params   :: P

  function BodyFittedInteriorPenaltyEvolver(
    msh_data::C,
    vel_ext::V;
    hmin=nothing,
    max_steps::Integer=10,
    γg::Real=0.1,
    ode_ls::L=LUSolver(),
    vel_space_key::Symbol=:V_β
  ) where {L<:LinearSolver,C<:AbstractBodyFittedCollection,V<:BodyFittedVelocityExtension}
    params = (;γg,max_steps,hmin,vel_space_key)
    new{L,C,V,typeof(params)}(ode_ls,msh_data,vel_ext,params)
  end
end

function _get_hmin(s::BodyFittedInteriorPenaltyEvolver)
  return isnothing(s.params.hmin) ? minimum(get_element_diameters(s.msh_data.model)) : s.params.hmin
end

function get_min_dof_spacing(s::BodyFittedInteriorPenaltyEvolver)
  return _get_hmin(s) / get_order(get_ls_space(s))
end

get_ls_space(s::BodyFittedInteriorPenaltyEvolver) = s.msh_data.V_φ
get_vel_space(s::BodyFittedInteriorPenaltyEvolver) = getproperty(s.msh_data,s.params.vel_space_key)

function evolve!(s::BodyFittedInteriorPenaltyEvolver,φh,βh,γ,cache=nothing)
  ls, params = s.ode_ls, s.params
  V_φ = get_ls_space(s)
  φ = get_free_dof_values(φh)
  hmin = _get_hmin(s)
  max_steps = params.max_steps

  # Weak form
  Δt = γ * hmin
  A, B = get_weak_form(βh,Δt,s)

  # Setup
  uhd = zero(V_φ)
  assem = SparseMatrixAssembler(V_φ,V_φ)
  op = AffineFEOperator(A,v -> B(v,φh),V_φ,V_φ,assem)
  K, b = get_matrix(op), get_vector(op)
  ns = numerical_setup(symbolic_setup(ls,K),K)

  # March
  for step in 1:max_steps
    solve!(φ,ns,b)
    check_consistent!(φ)
    if step < max_steps
      Gridap.FESpaces.assemble_vector!(v -> B(v,φh) - A(uhd,v),b,assem,V_φ)
    end
  end
  return φ,nothing
end

function get_weak_form(βh,Δt,s::BodyFittedInteriorPenaltyEvolver)
  dM = s.msh_data.dM
  dΓg = s.msh_data.dΓg
  n_Γg = s.msh_data.n_Γg
  h = get_element_diameter_field(s.msh_data.model)
  γg = s.params.γg

  γ_stab(h) = γg * h^2
  ϵ = 1e-20
  b = s.vel_ext.biform
  b_val = sum(b(βh,βh))
  v_norm = sqrt(max(zero(b_val),b_val))
  β = (v -> v / (ϵ + v_norm)) ∘ βh
  β_n_Γg = abs ∘ (β.plus ⋅ n_Γg.plus)

  aₛ(u,v,h::CellField) = ∫(mean(γ_stab ∘ h)*β_n_Γg*jump(∇(u) ⋅ n_Γg)*jump(∇(v) ⋅ n_Γg))dΓg
  aₛ(u,v,h::Real) = ∫(γ_stab(h)*β_n_Γg*jump(∇(u) ⋅ n_Γg)*jump(∇(v) ⋅ n_Γg))dΓg

  a(u,v) = ∫((β ⋅ ∇(u)) * v)dM + aₛ(u,v,h)
  m(∂ₜu,v) = ∫(∂ₜu * v)dM

  A(uₙ,v) = m(uₙ,v) + Δt/2 * a(uₙ,v)
  B(v,uₙ₋₁) = m(uₙ₋₁,v) - Δt/2 * a(uₙ₋₁,v)

  return A, B
end

function evolve!(s::BodyFittedInteriorPenaltyEvolver,φ::AbstractVector,β::AbstractVector,γ,cache=nothing)
  φh = FEFunction(get_ls_space(s),φ)
  βh = FEFunction(get_vel_space(s),β)
  return evolve!(s,φh,βh,γ,cache)
end

function evolve!(s::BodyFittedInteriorPenaltyEvolver,φh,β::AbstractVector,γ,cache=nothing)
  βh = FEFunction(get_vel_space(s),β)
  return evolve!(s,φh,βh,γ,cache)
end

function evolve!(s::BodyFittedInteriorPenaltyEvolver,φ::AbstractVector,βh,γ,cache=nothing)
  φh = FEFunction(get_ls_space(s),φ)
  return evolve!(s,φh,βh,γ,cache)
end

###################################
### BodyFittedLevelSetEvolution ###
###################################

"""
    struct BodyFittedLevelSetEvolution <: AbstractLevelSetEvolution

Wrapper pairing a body-fitted `evolver`, `reinitialiser`, and mesh `collection`.

During [`evolve_and_reinit!`](@ref), `φh` is first advected on the current mesh
using `evolver`, the `collection` is then remeshed via
`update_collection!(collection, φh; adapt=true)`, and finally a new `φh` is
allocated on the updated `V_φ` and reinitialised via `reinitialiser`.
"""
struct BodyFittedLevelSetEvolution{A<:Evolver,B<:Reinitialiser,C<:AbstractBodyFittedCollection} <: AbstractLevelSetEvolution
  evolver       :: A
  reinitialiser :: B
  collection    :: C
end

function BodyFittedLevelSetEvolution(
  evolver::BodyFittedInteriorPenaltyEvolver,
  reinitialiser::Reinitialiser
)
  return BodyFittedLevelSetEvolution(evolver,reinitialiser,evolver.msh_data)
end

evolve!(s::BodyFittedLevelSetEvolution,φ,args...) = evolve!(get_evolver(s),φ,args...)
reinit!(s::BodyFittedLevelSetEvolution,φ,args...) = reinit!(get_reinitialiser(s),φ,args...)
get_evolver(s::BodyFittedLevelSetEvolution) = s.evolver
get_reinitialiser(s::BodyFittedLevelSetEvolution) = s.reinitialiser
get_min_dof_spacing(s::BodyFittedLevelSetEvolution) = get_min_dof_spacing(get_evolver(s))
get_ls_space(s::BodyFittedLevelSetEvolution) = get_ls_space(get_evolver(s))
get_vel_space(s::BodyFittedLevelSetEvolution) = get_vel_space(get_evolver(s))

function evolve_and_reinit!(
  s::BodyFittedLevelSetEvolution,φh,vel,γ,do_reinit::Bool,evo_cache,reinit_cache
)
  βh = FEFunction(get_vel_space(s),vel)
  _,evo_cache = evolve!(get_evolver(s),φh,βh,γ,evo_cache)
  update_collection!(s.collection,φh;adapt=true)
  φh_new = zero(get_ls_space(s))
  if !do_reinit
    @warn "BodyFittedLevelSetEvolution requires reinitialisation after remeshing; running reinit! despite reinit_mod." maxlog=1
  end
  _,reinit_cache = reinit!(get_reinitialiser(s),φh_new,reinit_cache)
  return φh_new,evo_cache,reinit_cache
end

function save_ls_state!(_buf,s::BodyFittedLevelSetEvolution,φh)
  return (φ=copy(get_free_dof_values(φh)),snap=snapshot(s.collection))
end

function restore_ls_state!(s::BodyFittedLevelSetEvolution,_φh,saved)
  restore!(s.collection,saved.snap)
  return FEFunction(get_ls_space(s),copy(saved.φ))
end
