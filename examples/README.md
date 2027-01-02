# Examples

Runnable examples are included as small console projects. Run them from the
repository root after installing the .NET 10 SDK:

```bash
dotnet run --project examples/QuickStart/QuickStart.csproj
dotnet run --project examples/SliderPartitionValidation/SliderPartitionValidation.csproj
dotnet run --project examples/TensorTrainHighDim/TensorTrainHighDim.csproj
```

The [examples page](https://0xc000005.github.io/ChebyshevSharp/docs/examples.html) describes all
seven, including the bond, American option and dynamic programming examples.

## QuickStart

`QuickStart` replaces a slow pricer, a knock-out call checked every day, with a
`ChebyshevApproximation`. It compares price, Delta and Gamma with the direct
method, measures the largest error and times both. Start here.

## SliderPartitionValidation

`SliderPartitionValidation` builds two 8D `ChebyshevSlider` models for the same
pairwise function. One partition groups the interacting variable pairs; the other
uses singleton groups that intentionally miss those interactions. The output
compares dense-grid size, build calls, held-out errors, error diagnostics, and a
first derivative.

## TensorTrainHighDim

`TensorTrainHighDim` builds a 7D `ChebyshevTT` with TT-Cross, reports the dense
grid size that the TT representation avoids, and checks one held-out point
against the original model. Use it when evaluating whether TT-Cross is a better
starting point than dense tensor construction for a high-dimensional smooth
model.
