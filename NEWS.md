# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Added `correct_ls_tol` option to `CutFEMEvolver`, `StabilisedReinitialiser`, and `HeatReinitialiser`. It sets the tolerance of `correct_ls!` (default `1e-10`). Since PR[#112](https://github.com/zjwegert/GridapTopOpt.jl/pull/112).

### Changed
- `CutFEMEvolver` now sets its substep size to `Δt = γ * get_min_dof_spacing(s)` instead of `γ * hmin` to conform with `FiniteDifferenceEvolver`.
- Several adjustments to the `HilbertianProjection` optimiser, among these the addition of a merit function to guarantee decent. Added `HilbertianProjectionLegacy` so that the old version of the optimiser is still available.
- `MultiLevelSetEvolution` now scales timestep so that inside each evolver, every level set advances with the same pseudo-time. This ensures that the new merit function `HilbertianProjection` is well behaved for multi-phase problems.

### Fixed
- Fixed loop in `CutFEMEvolver` to avoid issues when step size is very small.

## [0.5.2] - 2026-12-9

### Changed
- Rework cutters for constructing quadratures on the intersections of level-set functions. Since PR[#107](https://github.com/zjwegert/GridapTopOpt.jl/pull/107).

### Fixed
- Fixed `_build_duals` for `PVector` types. Since PR[#109](https://github.com/zjwegert/GridapTopOpt.jl/pull/109).
- `StateParamMap` failed on Julia 1.10 because `StateParamMapCache` used `()` for an empty `NamedTuple`. Since PR[#110](https://github.com/zjwegert/GridapTopOpt.jl/pull/110).
- `reinit!` with a vector of DOFs failed for `StabilisedReinitialiser` because `get_ls_space` was not defined for it. Since PR[#110](https://github.com/zjwegert/GridapTopOpt.jl/pull/110).
- Wrong default of `converged` in the docstring of `AugmentedLagrangian`. Since PR[#110](https://github.com/zjwegert/GridapTopOpt.jl/pull/110).

## [0.5.1] - 2026-9-15

### Added
- Support for complex-valued DOFs. Since PR[#105](https://github.com/zjwegert/GridapTopOpt.jl/pull/105).
- New `PolytopalLevelSetCutter` that extends `GridapEmbedded.Cutter`. Implements `DifferentiableTriangulation` and `DifferentiableEmbeddedBoundary` for automatic shape differentiation on unfitted triangulations and boundaries involving multiple level-set functions. Since PR[#106](https://github.com/zjwegert/GridapTopOpt.jl/pull/106).

### Changed
- Updated tests to Julia v0.12 and Gmsh SDK install. Since PR[#104](https://github.com/zjwegert/GridapTopOpt.jl/pull/104).

## [0.5.0] - 2026-5-7

### Added
- Added option for AD type in `StateMaps`.
- Added `compute_cut` option to `EmbeddedCollection`. This indicates whether to compute cut.
  geometries. If false, the recipes will be called with only `φh`.
- Added `MultiLevelSetEvolution`.
- Added `restrict`, short hand for `restrict_to_field`.
- Added `rrule` for `restrict`.
- Added `ReverseNonlinearFEStateMap` to allow for reverse propagation of dual numbers through a state map.
- Added AD for computing Hessian-vector products of generic PDE-constrained functions in serial and distributed.

### Changed
- Reimplemented `CutFEMEvolver` to enable caching.
- `CutFEMEvolver` and `StabilisedReinitialiser` no longer require EmbeddedCollection as an argument. This
  was required to ensure multi-phase methods are compatible with existing methods.
- Unified serial methods for `combine_fields`.
- The line search can now be enabled after a set iteration in `HilbertianProjection`
- Removed `Gridap.ReferenceFEs.get_order(f::LinearCombinationFieldVector)` - now available in Gridap

### Fixed
- Fixed `correct_ls!` function signature.
- Fixed `combine_fields` in distributed when using `BlockMultiFieldStyle` with different `PVector` types.
- Bug fix in `max_iter` for `HilbertianProjection`
- Bug in `get_element_diameters` introduced in Gridap v0.20.4 for changes to behaviour for empty triangulations.
- Minor typos in docs.
- Possible bugs due to aliasing of caches.

## [0.4.3] - 2026-5-1

### Fixed
- `get_min_dof_spacing` in `FiniteDifferenceEvolver` returned a `Tuple` instead of a scalar.

## [0.4.2] - 2026-5-1

### Changed
- Adjusted README.md to discuss AD and link to docs.
- Now export `StateParamMap` and `val_and_gradient`.

### Fixed
- Typo in augmented Lagrangian convergence check

## [0.4.1] - 2025-8-19

### Added
- Added options to optimise the state map update for `AffineFEStateMap` and `NonlinearFEStateMap`.
- Added transient tests.

### Fixed
- Bug fix in `StateParamMaps` to correctly use analytic gradient.

## [0.4.0] - 2025-7-15

### Added
- Added `Evolver` and `Reinitialiser` as part of full `LevelSetEvolution` refactor.
- Added `HeatReinitialiser` based on Feng and Crane (2024) [doi: 10.1145/3658220]. As of PR[#81](https://github.com/zjwegert/GridapTopOpt.jl/pull/81), similarly below.
- Added `IdentityReinitialiser`, does nothing.
- Added `get_element_diameters` methods of QUAD and HEX.

### Changed
- Refactored caching in StateMaps to remove constructor dependence on primal variable.
- Refactored `LevelSetEvolution` to split evolution and reinitialisation method.
- Deprecated `γ_reinit` from optimiser options.
- Deprecated `StateParamIntegrandWithMeasure` with an error.
- Warning when passing `U_reg` to state maps has been replaced with an error to fully deprecate methods.
- Disabled out-of-date methods in Benchmarks.
- Overhauled Breaking Changes section of Docs

## [0.3.0] - 2025-7-4

### Added
- Backwards AD via Zygote is now supported in serial and parallel. As of PR[#81](https://github.com/zjwegert/GridapTopOpt.jl/pull/80).

### Changed
- StateMaps now always differentiate into a consistent space. As of PR[#81](https://github.com/zjwegert/GridapTopOpt.jl/pull/80).
- Removed `U_reg` space from StateMaps. As of PR[#81](https://github.com/zjwegert/GridapTopOpt.jl/pull/80).
- Refactored allocation of vectors in distributed. As of PR[#81](https://github.com/zjwegert/GridapTopOpt.jl/pull/80).

### Fixed
- Resolved Issue[#46](https://github.com/zjwegert/GridapTopOpt.jl/issues/46)

## [0.2.2] - 2025-6-19

### Fixed
- Minor fixes and doc updates. As of PR[#77](https://github.com/zjwegert/GridapTopOpt.jl/pull/77).

## [0.2.1] - 2025-6-19

### Fixed
- Minor fixes and doc updates.

## [0.2.0] - 2025-6-18

### Added
- Added compatibility with GridapEmbedded for unfitted level-set topology optimisation. As of PR[#75](https://github.com/zjwegert/GridapTopOpt.jl/pull/75) and similarly below.
- Added isolated volume detection via polytopal cutting.
- Added embedded collections for updating embedded triangulations.
- Added unfitted evolution and reinitialisation methods.
- Added StaggeredFEStateMap for computing adjoints for problems involving [staggered FE problems](https://github.com/gridap/GridapSolvers.jl/blob/main/src/BlockSolvers/StaggeredFEOperators.jl).
- Added tests with finite differences for all StateMaps

### Changed
- Split ChainRules.jl into StateMaps/...
- Removed `IntegrandWithMeasure` and requirement to pass measures as arguments
