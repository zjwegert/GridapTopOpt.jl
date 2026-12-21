# Optimisers

In GridapTopOpt we implement optimisation algorithms as [iterators](https://docs.julialang.org/en/v1/manual/interfaces/) that inherit from an abstract type `Optimiser`. A concrete `Optimiser` implementation, say `OptEg`, then implements `iterate(m::OptEg) ↦ (var,state)` and `iterate(m::OptEg,state) ↦ (var,state)`, where `var` and `state` are the available items in the outer loop and internal state of the iterator, respectively. As a result we can iterate over the object `m=OptEg(...)` using `for var in m`. The benefit of this implementation is that the internals of the optimisation method can be hidden in the source code while the explicit `for` loop is still visible to the user. The body of the loop can then be used for auxiliary operations such as writing the optimiser history and other files.

The below describes the implemented optimisers along with the `OptimiserHistory` type. Custom optimisers can be implemented by creating types that inherit from `Optimiser` and extending the interfaces in [Custom optimiser](@ref).

## Lagrangian & Augmented Lagrangian method
```@autodocs
Modules = [GridapTopOpt]
Pages = ["Optimisers/AugmentedLagrangian.jl"]
```

## Hilbertian projection method
```@autodocs
Modules = [GridapTopOpt]
Pages = ["Optimisers/HilbertianProjection.jl"]
```

```@autodocs
Modules = [GridapTopOpt]
Pages = ["Optimisers/OrthogonalisationMaps.jl"]
```

### HilbertianProjection: Merit function for the line search

Pre <=v0.5.2, the Hilbertian projection method was implemented as described in Wegert, Roberts, and Challis ([2023](https://doi.org/10.1007/s00158-023-03663-0)). This version of the method implemented a simple line search on the objective function to check the step size. In the new version of [`HilbertianProjection`](@ref), we implement a merit function that takes inspiration from Feppon, Allaire, and Dapogny ([2020](https://doi.org/10.1051/cocv/2020015)). This merit function combines the objective and constraints so that the Hilbertian projection velocity ``v_\Omega`` is its *exact steepest-descent direction* in ``H`` at the current domain ``\Omega``, regardless of feasibility.

The original version of the Hilbertian projection method is still available as [`HilbertianProjectionLegacy`](@ref).

#### 1. Setup and orthogonal decomposition

Following Wegert et al. ([2023](https://doi.org/10.1007/s00158-023-03663-0)), consider the equality-constrained shape optimisation problem over a domain ``\Omega \in \mathcal{U}_{\mathrm{ad}}`` contained in a bounding domain ``D \subset \mathbb{R}^d``:

```math
\min_{\Omega \in \mathcal{U}_{\mathrm{ad}}} J(\Omega)
\quad \text{s.t.} \quad
C_i(\Omega) = 0, \; i = 1, \dots, N,
\quad
a(\boldsymbol{u}, \boldsymbol{v}) = l(\boldsymbol{v}), \; \forall \boldsymbol{v} \in V,
```

where the boundary ``\partial\Omega`` is evolved as the zero level set of ``\phi`` via a transport equation or the Hamilton–Jacobi equation, corresponding to boundary perturbations ``\boldsymbol{\theta} = \tau v_\Omega \boldsymbol{n}`` with outward unit normal ``\boldsymbol{n}`` and pseudo-time ``\tau > 0``.

Let ``H`` be the Hilbert space on ``D`` equipped with inner product ``\langle \cdot, \cdot \rangle_H`` and norm ``\|\cdot\|_H = \sqrt{\langle \cdot, \cdot \rangle_H}``. At the current domain ``\Omega``, Hilbertian extension–regularisation computes the extended objective and constraint shape sensitivities ``g_\Omega \in H`` and ``\mu_{\Omega i} \in H`` satisfying

```math
\langle g_\Omega, v \rangle_H = -J'(\Omega)(v\boldsymbol{n}),
\qquad
\langle \mu_{\Omega i}, v \rangle_H = -C_i'(\Omega)(v\boldsymbol{n}),
\qquad \forall v \in H, \; i = 1, \dots, N.
```

Orthogonalisation removes linearly dependent constraint sensitivities from ``\{\mu_{\Omega i}\}_{i=1}^N``, yielding a linearly independent subset ``\{\mu_{\Omega p}\}_{p=1}^{\bar{N}}`` (with ``\bar{N} \le N``) and a corresponding orthogonal basis ``\{\bar{\mu}_{\Omega p}\}_{p=1}^{\bar{N}}`` spanning ``C \subset H``. Writing the normalised basis functions as ``e_p = \bar{\mu}_{\Omega p} / \|\bar{\mu}_{\Omega p}\|_H`` and collecting the retained constraint values in ``\boldsymbol{c}(\Omega) = (C_1(\Omega), \dots, C_{\bar{N}}(\Omega))^\top``:

- **Projected objective sensitivity:** the orthogonal projection onto ``C^\perp`` is

  ```math
  P_{C^\perp} g_\Omega
  = g_\Omega - \sum_{p=1}^{\bar{N}} \frac{\langle \bar{\mu}_{\Omega p}, g_\Omega \rangle_H}{\|\bar{\mu}_{\Omega p}\|_H^2}\,\bar{\mu}_{\Omega p}
  = g_\Omega - \sum_{p=1}^{\bar{N}} b_p e_p,
  \qquad
  b_p := \frac{\langle \bar{\mu}_{\Omega p}, g_\Omega \rangle_H}{\|\bar{\mu}_{\Omega p}\|_H}.
  ```

- **Upper-triangular Gram factor:** define ``\boldsymbol{R} \in \mathbb{R}^{\bar{N} \times \bar{N}}`` by

  ```math
  R_{lp} = \frac{\langle \bar{\mu}_{\Omega l}, \mu_{\Omega p} \rangle_H}{\|\bar{\mu}_{\Omega l}\|_H} \;\; (l < p),
  \qquad
  R_{pp} = \|\bar{\mu}_{\Omega p}\|_H,
  \qquad
  R_{lp} = 0 \;\; (l > p).
  ```

  The Gram factor ``\boldsymbol{R}`` is invertible because it is upper triangular and has non-zero diagonal.  It follows that ``\mu_{\Omega p} = \sum_{l=1}^{p} R_{lp} e_l``. The Gram matrix can then be defined as ``\boldsymbol{G} \in \mathbb{R}^{\bar{N} \times \bar{N}}`` with entries ``G_{lp} = \langle \mu_{\Omega l}, \mu_{\Omega p} \rangle_H``. In terms of ``\boldsymbol{R}``, the Gram matrix can be written as ``\boldsymbol{G} = \boldsymbol{R}^\top \boldsymbol{R}``. 
  
  The Hilbertian projection method is constructed so that ``\langle \mu_{\Omega i}, v \rangle_H=\lambda_{\mathrm{eff}} C_p(\Omega)``. This yields the system:
  ```math
  \lambda_{\mathrm{eff}} C_p(\Omega)
  = \sum_{l=1}^{p-1} \alpha_l \frac{\langle \bar{\mu}_{\Omega l}, \mu_{\Omega p} \rangle_H}{\|\bar{\mu}_{\Omega l}\|_H}
  + \alpha_p \|\bar{\mu}_{\Omega p}\|_H,
  \qquad p = 1, \dots, \bar{N},
  ```

  In terms of the Gram factor, this can be written as ``\boldsymbol{R}^\top \boldsymbol{\alpha} = \lambda_{\mathrm{eff}} \boldsymbol{c}(\Omega)``, where ``\lambda_{\mathrm{eff}} \ge 0`` is initialised at the pseudo-time rate cap ``\lambda_{\mathrm{cap}} = \lambda / \tau_{\mathrm{tot}}`` (with dimensionless `λ`, and ``\tau_{\mathrm{tot}} = n_{\mathrm{steps}} \gamma \Delta x / v_{\mathrm{ref}}``) and rescaled down only if needed to keep ``\sum_{p=1}^{\bar{N}} \alpha_p^2 \le \alpha_{\max}``.

- **Hilbertian projection velocity:** freezing ``s_J`` at the first nonzero ``\|P_{C^\perp} g_\Omega\|_H``, the Hilbertian projection velocity is

  ```math
  v_\Omega
  = \sqrt{1 - \sum_{p=1}^{\bar{N}} \alpha_p^2}\,\frac{P_{C^\perp} g_\Omega}{\max\bigl(\|P_{C^\perp} g_\Omega\|_H,\, s_J\bigr)}
  + \sum_{p=1}^{\bar{N}} \alpha_p \frac{\bar{\mu}_{\Omega p}}{\|\bar{\mu}_{\Omega p}\|_H},
  ```

  with the first term set to zero whenever ``\|P_{C^\perp} g_\Omega\|_H = 0``.

  Note that, here, we have deviated slightly from the original formulation of Wegert et al. ([2023](https://doi.org/10.1007/s00158-023-03663-0)) because of ``\max\bigl(\|P_{C^\perp} g_\Omega\|_H,\, s_J\bigr)`` and because of the new definition of ``\lambda_{\mathrm{eff}}``. 

#### 2. Construction of the local merit function

Taking inspiration from Feppon, Allaire, and Dapogny ([2020](https://doi.org/10.1051/cocv/2020015)), we define the merit function for any candidate domain ``\bar{\Omega}`` as
```math
M_\Omega(\bar{\Omega})
:= a_J \left( J(\bar{\Omega}) + \boldsymbol{\zeta}^\top \boldsymbol{c}(\bar{\Omega}) \right)
+ \frac{a_C}{2} \boldsymbol{c}(\bar{\Omega})^\top \boldsymbol{G}^{-1} \boldsymbol{c}(\bar{\Omega}),
```
where ``\boldsymbol{R}`` is as previously, ``a_J`` and ``a_C`` are real numbers, and ``\boldsymbol{\zeta}\in\mathbb{R}^{\bar{N}}``. These expressions, ``\boldsymbol{\zeta}``, ``\boldsymbol{R}``, ``a_J``, and ``a_C`` are frozen at the current domain ``\Omega``. Note that, using the definition of ``\boldsymbol{G}``, the above can be rewritten as
```math
M_\Omega(\bar{\Omega})=a_J \left( J(\bar{\Omega}) + \boldsymbol{\zeta}^\top \boldsymbol{c}(\bar{\Omega}) \right)
+ \frac{a_C}{2} \|\boldsymbol{R}^{-\top} \boldsymbol{c}(\bar{\Omega})\|_2^2
```
The latter is easier to compute with our framework since ``\boldsymbol{R}^{-\top} \boldsymbol{c}(\bar{\Omega})`` can be readily computed with a single forward solve without explicitly forming or inverting ``\boldsymbol{G}``.

Our goal now is to determine ``a_J``, ``a_C``, and ``\boldsymbol{\zeta}\in\mathbb{R}^{\bar{N}}`` such that ``M'_\Omega(\Omega)(v\boldsymbol{n})=-\langle v_\Omega, v \rangle_H``. Differentiating ``M_\Omega`` at ``\bar{\Omega} = \Omega`` in an arbitrary normal direction ``v\boldsymbol{n}`` (``v \in H``) with ``\boldsymbol{\zeta}``, ``\boldsymbol{R}``, ``a_J``, and ``a_C`` held fixed yields

```math
\begin{aligned}
M'_\Omega(\Omega)(v\boldsymbol{n})
&= a_J \left( J'(\Omega)(v\boldsymbol{n}) + \sum_{p=1}^{\bar{N}} \zeta_p C_p'(\Omega)(v\boldsymbol{n}) \right)
  + a_C \sum_{p=1}^{\bar{N}} \bigl(\boldsymbol{G}^{-1}\boldsymbol{c}(\Omega)\bigr)_p C_p'(\Omega)(v\boldsymbol{n}) \\
&= -a_J \left\langle g_\Omega + \sum_{p=1}^{\bar{N}} \zeta_p \mu_{\Omega p},\, v \right\rangle_H
  - a_C \left\langle \sum_{p=1}^{\bar{N}} \bigl(\boldsymbol{G}^{-1}\boldsymbol{c}(\Omega)\bigr)_p \mu_{\Omega p},\, v \right\rangle_H \\
&= \left\langle -a_J \left(g_\Omega + \sum_{p=1}^{\bar{N}} \zeta_p \mu_{\Omega p}\right) - a_C \sum_{p=1}^{\bar{N}} \bigl(\boldsymbol{G}^{-1}\boldsymbol{c}(\Omega)\bigr)_p \mu_{\Omega p},\, v\right\rangle
\end{aligned}
```

For the quadratic constraint term, subsituting ``\mu_{\Omega p} = \sum_{l=1}^{p} R_{lp} e_l`` and ``\boldsymbol{\alpha} = \lambda_{\mathrm{eff}} \boldsymbol{R}^{-\top} \boldsymbol{c}(\Omega)`` gives
```math
\lambda_{\mathrm{eff}} \sum_{p=1}^{\bar{N}} \bigl(\boldsymbol{G}^{-1}\boldsymbol{c}(\Omega)\bigr)_p \mu_{\Omega p} = \lambda_{\mathrm{eff}} \sum_{l=1}^{\bar{N}} \bigl(\boldsymbol{R}^{-\top}\boldsymbol{c}(\Omega)\bigr)_l e_l = \sum_{p=1}^{\bar{N}} \alpha_p \frac{\bar{\mu}_{\Omega p}}{\|\bar{\mu}_{\Omega p}\|_H},
```
where we make use of the fact that the Gram factor is an upper-triangular matrix. Taking ``a_C=\lambda_{\mathrm{eff}}`` gives the desired expression.

For the first term, defining ``\zeta`` such that ``\boldsymbol{R\zeta}=-\boldsymbol{b}`` and again using that ``R`` is upper triangular yields
```math
g_\Omega + \sum_{p=1}^{\bar{N}} \zeta_p \mu_{\Omega p} = g_\Omega + \sum_{l=1}^{\bar{N}} (\boldsymbol{R}\boldsymbol{\zeta})_l e_l = g_\Omega - \sum_{l=1}^{\bar{N}} b_l e_l = P_{C^\perp} g_\Omega.
```

Finally, defining the weight ``a_J`` to be
```math
a_J =
\begin{cases}
\dfrac{\sqrt{1 - \sum_{p=1}^{\bar{N}} \alpha_p^2}}{\max\bigl(\|P_{C^\perp} g_\Omega\|_H,\, s_J\bigr)}, & \text{if } \|P_{C^\perp} g_\Omega\|_H > 0, \\[10pt]
0, & \text{if } \|P_{C^\perp} g_\Omega\|_H = 0
\end{cases},
```
yields the desired equality, i.e.,
```math
\begin{aligned}
M'_\Omega(\Omega)(v\boldsymbol{n})
&= \left\langle -a_J \left(g_\Omega + \sum_{p=1}^{\bar{N}} \zeta_p \mu_{\Omega p}\right) - a_C \sum_{p=1}^{\bar{N}} \bigl(\boldsymbol{G}^{-1}\boldsymbol{c}(\Omega)\bigr)_p \mu_{\Omega p},\, v\right\rangle\\
&=\left\langle -\sqrt{1 - \sum_{p=1}^{\bar{N}} \alpha_p^2}\dfrac{P_{C^\perp} g_\Omega}{\max\bigl(\|P_{C^\perp} g_\Omega\|_H,\, s_J\bigr)} - \sum_{p=1}^{\bar{N}} \alpha_p \frac{\bar{\mu}_{\Omega p}}{\|\bar{\mu}_{\Omega p}\|_H},\, v\right\rangle\\
&=-\langle v_\Omega, v \rangle_H
\end{aligned}
```

Remark: The above is a slightly ad-hoc derivation since we determine ``\boldsymbol{\zeta}`` from a candidate merit function, however it is possible to link this to ideas in optimisation theory, and we refer again to the work of Fappon et al. ([2020](https://doi.org/10.1051/cocv/2020015)) and other recent contributions in the literature.


#### 3. Some properties of the merit function

Key properties of this construction include:

1. **Few parameters:** As in the original Hilbertian projection method, there are a small number of parameters associated with the method. In our experience, the main that can be user-adjusted is the parameter ``\lambda`` that controls the effective rate of constraint restoration.
2. **Scale invariance:** It is straightforward to show that the method is scaling invarient for the objective and constraints. I.e., rescaling any constraint as ``\tilde{C}_p = s_p C_p`` (``s_p \ne 0``) transforms ``\tilde{\zeta}_p = \zeta_p / s_p`` and ``\tilde{\boldsymbol{G}} = \boldsymbol{S}\boldsymbol{G}\boldsymbol{S}`` (with ``\boldsymbol{S} = \mathrm{diag}(s_1, \dots, s_{\bar{N}})``), leaving both ``\boldsymbol{\zeta}^\top \boldsymbol{c}`` and ``\boldsymbol{c}^\top \boldsymbol{G}^{-1} \boldsymbol{c}`` invariant. Likewise, rescaling the objective by ``\tilde{J} = \kappa J`` (``\kappa > 0``) scales ``s_J`` and ``\boldsymbol{\zeta}`` by ``\kappa`` and ``a_J`` by ``1/\kappa``, leaving ``M_\Omega`` unchanged. 
3. **Linearly dependent constraints:** redundant constraint sensitivities dropped during orthogonalisation (``\bar{N} < N``) are excluded automatically from ``\boldsymbol{\zeta}`` and ``\boldsymbol{R}``. If ``\bar{N} = 0`` (no constraints or all constraint sensitivities vanish), ``M_\Omega`` reduces to ``a_J J(\bar{\Omega})``.
4. **Minimal overhead:** ``\boldsymbol{b}`` and ``\boldsymbol{R}`` are captured during velocity assembly with no extra finite-element matrix–vector products, and evaluating ``M_\Omega(\bar{\Omega})`` requires only ``\mathcal{O}(\bar{N}^2)`` triangular solves plus forward evaluations of ``J`` and ``C_i``.

Note that, because ``\boldsymbol{\zeta}``, ``\boldsymbol{R}``, ``a_J``, and ``a_C`` are frozen at ``\Omega``, ``M_\Omega`` is a *local* merit function used solely for step-size control within a single outer iteration rather than a global function across iterations.

#### 4. Integration into the backtracking line search

At outer iteration ``q`` with current domain ``\Omega^{q-1}`` (matching Algorithm 1 of Wegert et al., [2023](https://doi.org/10.1007/s00158-023-03663-0)), each trial ``k = 1, \dots, k_{\max}`` (`ls_max_iters`) advances the Hamilton–Jacobi equation using the candidate CFL coefficient ``\gamma^{q-1,k}`` to produce a trial domain ``\bar{\Omega}^k``, corresponding to the single-step CFL pseudo-time ``\tau^{q-1,k} = \gamma^{q-1,k} \Delta x / \|v_\Omega\|_\infty`` (where ``\Delta x`` is the minimum level-set DoF spacing). The trial is accepted under the Armijo sufficient-decrease condition

```math
M_{\Omega^{q-1}}(\bar{\Omega}^k)
\le M_{\Omega^{q-1}}(\Omega^{q-1}) + c_1 \tau^{q-1,k} \lVert v_{\Omega^{q-1}} \rVert^2_H,
```

where ``c_1 \in [0, 1)`` is `ls_c1` (default ``10^{-4}``; setting `ls_c1 = 0` enforces simple merit decrease). A few practical details are as follows:

- **Vanishing velocity (`s_J`, `λ`):** freezing ``s_J`` scales the objective term smoothly to zero as ``\|P_{C^\perp} g_\Omega\|_H \to 0`` (and keeps ``a_J`` bounded). With no lower floor on ``\sum_p \alpha_p^2`` and ``\lambda_{\mathrm{cap}} = \lambda / \tau_{\mathrm{tot}}``, the restoration term likewise vanishes as ``\boldsymbol{c}(\Omega) \to \boldsymbol{0}``, where `λ` (default `0.5`) is the approximate per-step constraint-decay fraction when unsaturated.
- **CFL scaling and backtracking:** because the level-set evolvers normalise ``v_\Omega`` by ``\|v_\Omega\|_\infty``, each outer iteration starts from ``\gamma_{\mathrm{eff}} = \gamma \min\bigl(1,\, \|v_\Omega\|_\infty / v_{\mathrm{ref}}\bigr)`` (with ``v_{\mathrm{ref}}`` frozen at the first nonzero ``\|v_\Omega\|_\infty``) so the physical interface step shrinks with ``v_\Omega``. Trial ``k`` tests ``\gamma^{q-1,k} = \delta_{\mathrm{dec}}^{k-1} \gamma_{\mathrm{eff}}`` (default `ls_δ_dec = 0.5`), restores ``\phi`` on rejection, and resets to ``\gamma`` on the next outer iteration. Trials are accepted as a fallback once ``k = k_{\max}`` (`ls_max_iters`).
- **History and output:** [`GridapTopOpt.OptimiserHistory`](@ref) stores the accepted unscaled trial ``\delta_{\mathrm{dec}}^{k-1} \gamma`` under `:γ` (while `evolve!` receives ``\gamma^{q-1,k} = \delta_{\mathrm{dec}}^{k-1} \gamma_{\mathrm{eff}}``), the per-step merit change ``\Delta M = M_{\Omega^{q-1}}(\bar{\Omega}^k) - M_{\Omega^{q-1}}(\Omega^{q-1})`` under `:ΔM` (``0`` at ``q = 0``), and ``\sqrt{\mathrm{mean}((\gamma v_\Omega)^2)}`` under `:norm_dx`; raw re-anchored merit values are omitted since the weights change every iteration.
- **Convergence criterion:** `default_hp_converged` stops once the averaged ``L^2`` norm of ``\delta x = \gamma v_\Omega`` satisfies ``\sqrt{\mathrm{mean}(\delta x^2)} \le \gamma\,\mathrm{tol}`` (default `tol = 1e-3`) or at the maximum number of iterations .

### Legacy Hilbertian projection method
```@autodocs
Modules = [GridapTopOpt]
Pages = ["Optimisers/HilbertianProjectionLegacy.jl"]
```

## Optimiser history
```@docs
GridapTopOpt.OptimiserHistory
GridapTopOpt.OptimiserHistorySlice
```

## Custom optimiser
```@docs
GridapTopOpt.Optimiser
GridapTopOpt.iterate(::GridapTopOpt.Optimiser)
GridapTopOpt.iterate(::GridapTopOpt.Optimiser,state)
GridapTopOpt.get_history(::GridapTopOpt.Optimiser)
GridapTopOpt.converged(::GridapTopOpt.Optimiser)
```