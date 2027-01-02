---
title: Serialization & Construction
---

# Serialization & Construction

ChebyshevSharp provides multiple ways to create and persist interpolants beyond the standard `Build()` workflow.

## Save and Load

A built interpolant can be saved to disk and restored later without the original
function:

```csharp
// Save to JSON
cheb.Save("interpolant.json");

// Load from file (no function reference needed)
var restored = ChebyshevApproximation.Load("interpolant.json");
double value = restored.Eval(new[] { 0.5, 0.3 });
```

JSON is the default format. It saves the domain, node counts, function values
or TT cores, and build metadata. Nodes, weights and differentiation matrices are
recalculated on load, so they are not in the file. Results are identical on the same
platform and can differ by rounding on another.
Loaded interpolants can evaluate, differentiate, integrate, find roots, optimize,
compose algebraically, and save again.

A saved model is not a way to keep a pricing function secret: anyone with the file can evaluate it.

Loaded interpolants cannot call `Build()` since they do not retain the original
function reference.

Each JSON file has a `JsonVersion`. A file from a newer format, damaged JSON and a file of
another model class all raise `InvalidDataException`. Long-term compatibility between releases is not
guaranteed before version 1.0, so keep the code that builds your models.

Loading also refuses a file whose differentiation matrices would need more than
2 GB, about 16,000 nodes on one axis. This applies to JSON and `.pcb`.

ChebyshevSharp also supports a portable `.pcb` binary format for dense
approximations and compatible splines:

```csharp
cheb.Save("model.pcb", format: "binary");
var portable = ChebyshevApproximation.Load("model.pcb");
```

Use the matching class's `Load()` method. `ChebyshevApproximation.Load()` and
`ChebyshevSpline.Load()` auto-detect JSON versus `.pcb` by checking the binary
magic header; loading a spline `.pcb` through `ChebyshevApproximation.Load()`
throws a class-tag error.

| Format | Use when | Main limits |
|---|---|---|
| JSON | You want full .NET state for the same ChebyshevSharp class. | Not a cross-language schema; no source function is saved. |
| `.pcb` binary | You need a compact, documented layout for dense approximations or flat-node splines. | No slider or TT support; drops metadata such as build telemetry, descriptors, and `MaxDerivativeOrder`, which you can pass to `Load()`. |
| `FromValues()` | You have values from another process or language. | Values must be sampled on ChebyshevSharp Type I nodes in row-major order. |

See [Portable Binary Format (.pcb)](binary-format.md) for format details,
restrictions, fixture provenance, and security notes.

`ChebyshevSpline` also supports `Save` and `Load` with the same JSON format. The file holds the knots and the values of each piece. `Nodes()` and `FromValues()` are available for `ChebyshevSpline` as well. See [Piecewise Chebyshev Interpolation](spline.md) for details.

`ChebyshevSlider` supports JSON `Save` and `Load`. The file holds the partition,
pivot point, pivot value and the values of each slide. `Nodes()` and
`FromValues()` are not available for `ChebyshevSlider` -- use the constructor
and `Build()` workflow instead. See [Sliding Technique](slider.md) for details.

`ChebyshevTT` supports JSON `Save` and `Load`. The serialized file includes all
coefficient cores, TT ranks, domain, node counts, dimension order, and build
metadata. `Nodes()` and `FromValues()` are available for TT workflows;
`FromValues()` compresses the supplied dense tensor via TT-SVD.
See
[Tensor Train Interpolation](tensor-train.md) for details.

### Replacing an existing model

Save to an ordinary file. The model is serialized once in memory before the
destination is opened. If serialization fails, the old file stays intact.
Allow enough memory for the serialized model.

The write is not atomic. A crash or a full disk can leave a partial file, and
readers can see an incomplete model. To protect an existing file, save under a
new name in the same directory and replace the old file after the save succeeds.

<a id="nodes"></a>

## FromValues

`Nodes()` lists the grid points, and `FromValues()` builds a model from your values at those
points. See [Pre-computed Values](from-values.md) for the recipe and the order of the values.
