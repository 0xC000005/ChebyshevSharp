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
        (int dimIndex, double value)[] sliceParams, int ndim)
    {
        ArgumentNullException.ThrowIfNull(sliceParams);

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

    /// <summary>
    /// Contract tensor along axis at the given value via barycentric interpolation.
    /// </summary>
    internal static double[] SliceTensor(double[] data, int[] shape, int axis,
        double[] nodes, double[] weights, double value)
    {
        var (exactIndex, basis) = BarycentricKernel.InterpolationBasis(value, nodes, weights);
        return exactIndex >= 0
            ? BarycentricKernel.TakeAlongAxis(data, shape, axis, exactIndex)
            : BarycentricKernel.TensordotVector(data, shape, axis, basis!);
    }
}
