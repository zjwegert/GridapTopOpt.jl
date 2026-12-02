using Gridap, Gridap.Geometry, Gridap.Fields, GridapGmsh
using GridapTopOpt
using Test

# Density-based topology optimisation for electromagnetic scattering with the null space method
# Based on the tutorial: https://gridap.github.io/Tutorials/dev/pages/t019_TopOptEMFocus/
#
# This is the same problem as ElectromagneticScattering.jl, but the design variables are updated
# using the null space optimiser of Feppon et al. (https://doi.org/10.1051/cocv/2020015) via
# `EuclideanNullSpace` instead of NLopt's MMA. The design variables are the cell-wise densities
# p ∈ [0,1] in the design region and the bounds are handled by `EuclideanNullSpace` natively.
#
# We recommend that you at least read up to "Weak form" in the tutorial before running this script.
# The main difference between this script and the tutorial is that here we use GridapTopOpt's
# automatic differentiation capabilities to compute the gradient of the objective function.
#
# Note that this script also requires CairoMakie and GridapMakie.

# Setup
λ = 532      # Wavelength (nm)
L = 600      # Width of the numerical cell (excluding PML) (nm)
h1 = 600     # Height of the air region below the source (nm)
h2 = 200     # Height of the air region above the source (nm)
dpml = 300   # Thickness of the PML (nm)

n_metal = 0.054 + 3.429im # Silver refractive index at λ = 532 nm
n_air = 1    # Air refractive index
μ = 1        # Magnetic permeability
k = 2*π/λ    # Wavenumber (nm^-1)

# Discrete Model
msh_file = "./scripts/Examples/Density/Meshes/RecCirGeometry.msh"
model = GmshDiscreteModel(msh_file)

# FE spaces for the magnetic field
order = 1
reffe = ReferenceFE(lagrangian, Float64, order)
V = TestFESpace(model, reffe, dirichlet_tags = ["DirichletEdges", "DirichletNodes"],
    vector_type = Vector{ComplexF64})

# Numerical integration
degree = 2
Ω = Triangulation(model)
dΩ = Measure(Ω, degree)

Γ_s = BoundaryTriangulation(model; tags = ["Source"]) # Source line
dΓ_s = Measure(Γ_s, degree)

Ω_d = Triangulation(model, tags="Design")
dΩ_d = Measure(Ω_d, degree)

Ω_c = Triangulation(model, tags="Center")
dΩ_c = Measure(Ω_c, degree)

# FE spaces for the design parameters
p_reffe = ReferenceFE(lagrangian, Float64, 0)
Q = TestFESpace(Ω_d, p_reffe, vector_type = Vector{ComplexF64})

pf_reffe = ReferenceFE(lagrangian, Float64, 1)
Qf = TestFESpace(Ω_d, pf_reffe, vector_type = Vector{ComplexF64})

# PML formulation
R = 1e-10
LHp=(L/2, h1+h2)   # Start of PML for x,y > 0
LHn=(L/2, 0)       # Start of PML for x,y < 0

function s_PML(x)
    σ = -3 / 4 * log(R) / dpml / n_air
    xf = Tuple(x)
    u = @. ifelse(xf > 0 , xf - LHp, - xf - LHn)
    return @. ifelse(u > 0,  1 + (1im * σ / k) * (u / dpml)^2, $(1.0+0im))
end

function ds_PML(x)
    σ = -3 / 4 * log(R) / dpml / n_air
    xf = Tuple(x)
    u = @. ifelse(xf > 0 , xf - LHp, - xf - LHn)
    ds = @. ifelse(u > 0, (2im * σ / k) * (1 / dpml)^2 * u, $(0.0+0im))
    return ds.*sign.(xf)
end

function Λ(x)
    s_x,s_y = s_PML(x)
    return VectorValue(1/s_x, 1/s_y)
end

Fields.∇(::typeof(Λ)) = x -> TensorValue{2, 2, ComplexF64}(-(Λ(x)[1])^2 * ds_PML(x)[1], 0, 0, -(Λ(x)[2])^2 * ds_PML(x)[2])

# Filter and threshold
r = 5/sqrt(3)               # Filter radius
β = Ref(32.0)               # β∈[1,∞], threshold sharpness
η = 0.5                     # η∈[0,1], threshold center

a_f(r, u, v) = r^2 * (∇(v) ⋅ ∇(u))

p_to_pt = AffineFEStateMap((u,v,p)->∫(a_f(r, u, v))dΩ_d + ∫(v * u)dΩ_d, (v,p)->∫(v * p)dΩ_d, Qf, Qf, Q)

function Threshold(pfh)
    _β = β[]
    return ((tanh(_β * η) + tanh(_β * (pfh - η))) / (tanh(_β * η) + tanh(_β * (1.0 - η))))
end

# Weak form
ξd(p) = 1 / (n_air + (n_metal - n_air) * p)^2 - 1 / n_air^2 # in the design region

a_base(u, v) = (1 / n_air^2) * ((∇ .* (Λ * v)) ⊙ (Λ .* ∇(u))) - (k^2 * μ * (v * u))
a_design(u, v, pt) = (ξd ∘ pt) * (∇(v) ⊙ ∇(u))

a(u,v,pt) = ∫(a_base(u, v))dΩ + ∫(a_design(u, v, Threshold ∘ (real ∘ pt)))dΩ_d
l(v,pt) = ∫(v)dΓ_s
pt_to_u = AffineFEStateMap(a, l, V, V, Qf)

# Objective
x0 = VectorValue(0,300)  # Position of the field to be optimized
δ = 1
G(x) = (1/(2*π)*exp(-norm(x - x0)^2 / 2 / δ^2))
j(u,pt) = ∫(G * (∇(u)' ⋅ ∇(u)))dΩ_c
J = StateParamMap(j, pt_to_u)

# Design variable to objective map
function p_to_j(p)
  pt = p_to_pt(real(p).+0im)
  u = pt_to_u(real(pt).+0im)
  return real(J(u,pt))
end

# Plane wave incident example
mkpath("results")
ph = zero(Q)
pt = p_to_pt(ph)
u = pt_to_u(pt)
uh = FEFunction(V,u)
writevtk(Ω, "results/uh", cellfields = ["real(uh)" => real ∘ uh, "imag(uh)" => imag ∘ uh])
p_to_j(get_free_dof_values(ph)) # j

# Verify AD
using Random
np = num_free_dofs(Q)
_p0 = rand(MersenneTwister(1), np) .+ 0im
_δp = rand(MersenneTwister(2), np)*1e-8 .+ 0im
dj_δp = p_to_j(_p0+_δp)-p_to_j(_p0)
dj_ad = real(GridapTopOpt.val_and_gradient(p_to_j, _p0)[2][1])
dj_δp_ad = real(dj_ad'*_δp) # directional derivative
@test dj_δp ≈ dj_δp_ad rtol = 1e-6

# Optimization with the null space method
#
# The objective j is to be maximised so we minimise -j. The null space method requires J(p) and
# its gradient at the same points. Evaluating the gradient also evaluates j, so we cache the last
# evaluation. This means that a trial point that is accepted does not require a second forward
# solve when the next null space direction is computed.
#
# There are no general constraints, only the bounds 0 ≤ p ≤ 1 on every design variable. These are
# provided as `lb` and `ub`. They are handled implicitly: the cost of the optimiser does not grow
# with the number of bounds and the iterates are clamped to [0,1] at every step.
#
# In each iteration the density changes by at most `dt` in the first iteration, and by less than this
# as the null space step ξJ decreases towards a local optimum.
output_path = "results/output_path_nullspace"
mkpath(output_path)

dt = 0.05        # Time step of the null space flow
max_iter = 100   # Maximum number of iterations for each value of β

objective_cache = (p = Ref(Float64[]), j = Ref(0.0), dj = Ref(Float64[]))

function eval_j_dj(p)
  if p != objective_cache.p[]
    j, dj = GridapTopOpt.val_and_gradient(p_to_j, p)
    objective_cache.p[] = copy(p)
    objective_cache.j[] = j
    objective_cache.dj[] = real(first(dj))
  end
  return objective_cache.j[], objective_cache.dj[]
end

J_ns(p) = -first(eval_j_dj(p))
dJ_ns(p) = -last(eval_j_dj(p))

p_opt = fill(0.4, np)   # Initial guess
β_list = [8.0, 16.0, 32.0]

for β_i in β_list
    β[] = β_i
    objective_cache.p[] = Float64[] # j depends on β

    optimiser = EuclideanNullSpace(J_ns, p_opt; dJ = dJ_ns, lb = 0.0, ub = 1.0,
        dt = dt, maxiter = max_iter, verbose = true)
    for (it, p) in optimiser
        write_history(output_path*"/history_beta_$(β_i).txt", get_history(optimiser))
        p_opt .= p
    end
    @show β_i, -get_history(optimiser)[:J][end] # j at the end of this stage
end
g_opt = -J_ns(p_opt)
@show g_opt

# Results and plot
using CairoMakie, GridapMakie

pt = p_to_pt(p_opt .+ 0im)
u = pt_to_u(pt)
uh = FEFunction(V,u)
pfh = FEFunction(Qf, pt)
pth = Threshold ∘ pfh

fig, ax, plt = plot(Ω, real ∘ pth, colormap = :binary)
Colorbar(fig[1,2], plt)
ax.aspect = AxisAspect(1)
ax.title = "Design Shape"
rplot = 110 # Region for plot
limits!(ax, -rplot, rplot, (h1)/2-rplot, (h1)/2+rplot)
CairoMakie.save(output_path*"/shape.png", fig)

maxe = 30 # Maximum electric field magnitude compared to the incident plane wave
e1=abs2(n_air^2)
e2=abs2(n_metal^2)

fig, ax, plt = plot(Ω, 2*(sqrt∘(abs((conj(∇(uh)) ⋅ ∇(uh))/(CellField(e1,Ω) + (e2 - e1) * pth)))), colormap = :hot, colorrange=(0, maxe))
Colorbar(fig[1,2], plt)
ax.title = "|E|"
ax.aspect = AxisAspect(1)
limits!(ax, -rplot, rplot, (h1)/2-rplot, (h1)/2+rplot)
CairoMakie.save(output_path*"/Field.png", fig)
