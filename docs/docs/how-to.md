---
title: How-To Guides
---

# How-To Guides

Use these pages when you already know the task and need the concrete API
pattern.

## Build And Update Interpolants

- [Pre-computed Values](from-values.md) builds an approximation from an existing
  Chebyshev grid, fits one to results at scattered points, or solves an equation
  for an unknown function.
- [Error-Driven Construction](error-driven-construction.md) increases node
  counts until a target error is reached.
- [Adaptive Refinement](adaptive-refinement.md) covers automatic knots, Sobol
  indices and reordering of tensor trains.
- [Serialization & Construction](serialization.md) saves, loads, and rebuilds
  approximation objects.
- [Parallel Build & Progress](parallel-build.md) covers threads, progress
  reports, and functions that take many points or return several numbers.

## Model Difficult Functions

- [Piecewise Chebyshev (Splines)](spline.md) places knots at known kinks or
  singularities.
- [Special Points](special-points.md) routes known trouble points into
  piecewise construction.
- [Sliding Technique](slider.md) uses grouped low-dimensional slices for
  high-dimensional models with limited cross-group interaction.
- [Tensor Train](tensor-train.md) uses TT-Cross for high-dimensional models with
  broader variable coupling.
- [Continuous-State Dynamic Programming](continuous-state-dynamic-programming.md)
  shows the finite-horizon Bellman-collocation pattern.

## Compute Derived Quantities

- [Computing Greeks](greeks.md) evaluates derivatives for sensitivity analysis.
- [Calculus](calculus.md) covers integration, roots, minima and maxima.
- [Chebyshev Algebra](algebra.md) adds and subtracts models on the same grid
  and scales them by a number.
- [Extrusion & Slicing](extrude-slice.md) fixes or adds coordinates to reshape a
  model.
- [Evaluation Methods](advanced-usage.md) covers evaluating many points,
  ladders or several derivatives.
