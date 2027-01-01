using System.Numerics.Tensors;

namespace ChebyshevSharp.Internal;

/// <summary>
/// Shared helpers for Chebyshev extrusion and slicing operations.
/// </summary>
internal static class ExtrudeSlice
{
    /// <summary>
    /// Validate and normalize extrusion parameters. Returns sorted ascending by dimIndex.
    /// </summary>
    internal static (int dimIndex, double[] bounds, int nNodes)[] NormalizeExtrusionParams(
        (int dimIndex, double[] bounds, int nNodes)[] extrudeParams, int ndim)
    {
        ArgumentNullException.ThrowIfNull(extrudeParams);

        int newNdim = ndim + extrudeParams.Length;
        var seen = new HashSet<int>();

        foreach (var (dimIdx, bounds, n) in extrudeParams)
        {
            if (dimIdx < 0 || dimIdx >= newNdim)
                throw new ArgumentException($"dim_index {dimIdx} out of range [0, {newNdim - 1}]");
            if (!seen.Add(dimIdx))
                throw new ArgumentException($"Duplicate dim_index {dimIdx}");
            if (bounds is null || bounds.Length != 2)
                throw new ArgumentException(
                    $"bounds for dim_index {dimIdx} must contain exactly two bounds [lo, hi]",
                    nameof(extrudeParams));
            if (!double.IsFinite(bounds[0]) || !double.IsFinite(bounds[1]))
                throw new ArgumentException($"Domain bounds must be finite, got [{bounds[0]}, {bounds[1]}]");
            if (bounds[0] >= bounds[1])
                throw new ArgumentException($"Domain bounds must satisfy lo < hi, got [{bounds[0]}, {bounds[1]}]");
            if (n < 2)
                throw new ArgumentException($"n_nodes must be int >= 2, got {n}");
        }

        return extrudeParams.OrderBy(p => p.dimIndex).ToArray();
    }

    /// <summary>
    /// Validate and normalize slicing parameters. Returns sorted descending by dimIndex.
    /// </summary>
    internal static (int dimIndex, double value)[] NormalizeSlicingParams(
        (int dimIndex, double value)[] sliceParams, double[][] domain)
    {
        ArgumentNullException.ThrowIfNull(sliceParams);

        int ndim = domain.Length;
        if (sliceParams.Length >= ndim)
            throw new ArgumentException($"Cannot slice all {ndim} dimensions (would produce 0D result)");

        var seen = new HashSet<int>();
        foreach (var (dimIdx, value) in sliceParams)
        {
            if (dimIdx < 0 || dimIdx >= ndim)
                throw new ArgumentException($"dim_index {dimIdx} out of range [0, {ndim - 1}]");
            if (!seen.Add(dimIdx))
                throw new ArgumentException($"Duplicate dim_index {dimIdx}");
            if (!double.IsFinite(value))
                throw new ArgumentException($"Slice value {value} for dim {dimIdx} must be finite");
            double lo = domain[dimIdx][0], hi = domain[dimIdx][1];
            if (value < lo || value > hi)
                throw new ArgumentException(
                    $"Slice value {value} for dim {dimIdx} is outside domain [{lo}, {hi}]");
        }

        return sliceParams.OrderByDescending(p => p.dimIndex).ToArray();
    }

    /// <summary>
    /// Insert a new axis in a flat tensor and replicate values.
    /// </summary>
    internal static double[] ExtrudeTensor(double[] data, int[] shape, int axis, int nNew)
    {
        var result = new double[TensorShape.Length([.. shape, nNew], nameof(ExtrudeTensor))];
        int lead = TensorShape.Length(shape[..axis], nameof(ExtrudeTensor));
        int trail = data.Length / lead;
        for (int i = 0; i < lead; i++)
            for (int k = 0; k < nNew; k++)
                Array.Copy(data, i * trail, result, (i * nNew + k) * trail, trail);
        return result;
    }

    /// <summary>Rounding error of a value, relative to its size.</summary>
    internal const double RoundingLevel = 1e-15;

    /// <summary>
    /// Weights that turn the rounding errors of the terms into a generous bound for the weighted sum.
    /// Every term counts as much as the largest, because small ones can carry hidden cancellation.
    /// </summary>
    internal static double[] ErrorWeights(double[] weights) =>
        Enumerable.Repeat(weights.Max(Math.Abs), weights.Length).ToArray();

    /// <summary>
    /// Rounding errors of values interpolated along an axis. Every term gets the largest error on its
    /// line, because small ones can carry hidden cancellation. This bound is tighter than
    /// <see cref="ErrorWeights"/>, which also covers errors in the weights themselves.
    /// </summary>
    internal static double[] SliceErrors(double[] errors, int[] shape, int axis, double[] weights)
    {
        int n = shape[axis];
        int trail = TensorShape.Length(shape[(axis + 1)..], nameof(SliceErrors));
        var result = new double[errors.Length / n];
        for (int i = 0; i < errors.Length / trail; i++)
        {
            var line = result.AsSpan(i / n * trail, trail);
            TensorPrimitives.Max(line, errors.AsSpan(i * trail, trail), line);
        }
        TensorPrimitives.Multiply(result, weights.Sum(Math.Abs), result);
        return result;
    }

    internal static double[] RoundingErrors(double[] values)
    {
        var errors = new double[values.Length];
        TensorPrimitives.Abs<double>(values, errors);
        TensorPrimitives.Multiply<double>(errors, RoundingLevel, errors);
        return errors;
    }

    /// <summary>
    /// Contract tensor along axis at the given value via barycentric interpolation.
    /// </summary>
    /// <returns>The values and their rounding errors, from those of <paramref name="data"/>.</returns>
    internal static (double[] Values, double[] Errors) SliceTensor(
        double[] data, double[] errors, int[] shape, int axis, double[] nodes, double[] weights, double value)
    {
        var (exactIndex, basis) = BarycentricKernel.InterpolationBasis(value, nodes, weights);
        if (basis is null)
            return (BarycentricKernel.TakeAlongAxis(data, shape, axis, exactIndex),
                BarycentricKernel.TakeAlongAxis(errors, shape, axis, exactIndex));
        return (BarycentricKernel.TensordotVector(data, shape, axis, basis),
            SliceErrors(errors, shape, axis, basis));
    }

    /// <summary>
    /// Set the values to exact zeros if none is larger than its rounding error, as in a sum that cancels.
    /// </summary>
    internal static void ClearRounding(double[] values, double[] errors)
    {
        for (int i = 0; i < values.Length; i++)
            if (!(Math.Abs(values[i]) <= errors[i]))
                return;
        Array.Clear(values);
    }
}
