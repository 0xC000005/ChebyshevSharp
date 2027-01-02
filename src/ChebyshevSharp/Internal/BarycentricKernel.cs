using System.Buffers;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;

namespace ChebyshevSharp.Internal;

/// <summary>
/// Free functions for barycentric interpolation: weight computation,
/// differentiation matrices, and evaluation kernels.
/// </summary>
internal static class BarycentricKernel
{
    // The stored roots include rounding from the affine map. At large offsets
    // the ideal sine weights no longer interpolate those nodes accurately.
    internal static double[] RootWeights(double[] nodes)
    {
        int n = nodes.Length;
        if (n == 1) return [1.0];
        double span = nodes[^1] - nodes[0];
        var weights = new double[n];
        for (int i = 0; i < n; i++)
        {
            // Log of the reciprocal product of scaled distances. Only weight
            // ratios matter, so scaling the node span to four is harmless.
            double sum = 0, correction = 0;
            for (int j = 0; j < n; j++)
            {
                if (i == j) continue;
                double distance = Math.Abs(nodes[i] - nodes[j]);
                if (distance == 0)
                    throw new ArgumentException("Grid nodes coincide at double precision.", nameof(nodes));
                double term = Math.Log(4 * (distance / span)) - correction;
                double next = sum + term;
                correction = (next - sum) - term;
                sum = next;
            }
            weights[i] = -sum;
        }
        double max = weights.Max();
        for (int i = 0; i < n; i++)
            weights[i] = ((i & 1) == 0 ? 1 : -1) * Math.Exp(weights[i] - max);
        return weights;
    }

    /// <summary>
    /// Compute spectral differentiation matrix for barycentric interpolation.
    /// Based on Berrut and Trefethen (2004), Section 9.3.
    /// </summary>
    internal static double[,] ComputeDifferentiationMatrix(double[] nodes, double[] weights)
    {
        int n = nodes.Length;
        double[,] c = new double[n, n];

        // c[i,j] = w[j] / ((x[i] - x[j]) * w[i]) for i != j
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                if (i != j)
                {
                    c[i, j] = weights[j] / ((nodes[i] - nodes[j]) * weights[i]);
                }
            }
        }

        // Diagonal: c[i,i] = -sum of row
        for (int i = 0; i < n; i++)
        {
            double sum = 0.0;
            for (int j = 0; j < n; j++)
            {
                if (j != i) sum += c[i, j];
            }
            c[i, i] = -sum;
        }

        return c;
    }

    // Multiply numerator and denominator by the smallest distance to a node.
    // Form the ratio first so even a subnormal gap never needs a reciprocal.
    private static double NearestDistance(double x, double[] nodes, out int exactIndex)
    {
        double distance = double.PositiveInfinity;
        for (int i = 0; i < nodes.Length; i++)
        {
            double gap = Math.Abs(x - nodes[i]);
            if (gap == 0)
            {
                exactIndex = i;
                return 0;
            }
            if (gap < distance) distance = gap;
        }
        exactIndex = -1;
        return distance;
    }

    internal static double BarycentricInterpolate(double x, double[] nodes, double[] values, double[] weights)
    {
        double distance = NearestDistance(x, nodes, out int exactIndex);
        if (exactIndex >= 0) return values[exactIndex];

        double numerator = 0, denominator = 0;
        for (int i = 0; i < nodes.Length; i++)
        {
            double term = weights[i] * (distance / (x - nodes[i]));
            numerator += term * values[i];
            denominator += term;
        }
        return numerator / denominator;
    }

    internal static (int ExactIndex, double[]? Basis) InterpolationBasis(
        double x, double[] nodes, double[]? weights = null)
    {
        double distance = NearestDistance(x, nodes, out int exactIndex);
        if (exactIndex >= 0) return (exactIndex, null);

        weights ??= RootWeights(nodes);
        double[] basis = new double[nodes.Length];
        double sum = 0;
        for (int i = 0; i < nodes.Length; i++)
        {
            basis[i] = weights[i] * (distance / (x - nodes[i]));
            sum += basis[i];
        }
        for (int i = 0; i < basis.Length; i++) basis[i] /= sum;
        return (-1, basis);
    }

    /// <summary>
    /// Weights that give the interpolant, or its derivative of the given order, at x.
    /// </summary>
    internal static double[] EvaluationWeights(double x, double[] nodes, double[] weights, double[,] diffMatrix, int order)
    {
        var (exactIndex, basis) = InterpolationBasis(x, nodes, weights);
        if (basis is null)
        {
            basis = new double[nodes.Length];
            basis[exactIndex] = 1;
        }
        return DerivativeWeights(basis, diffMatrix, order);
    }

    /// <summary>
    /// Differentiate a row-major [lead, n, trail] tensor along its middle axis.
    /// </summary>
    internal static double[] Differentiate(double[] values, int trail, double[,] diffMatrix, int order)
    {
        for (int o = 0; o < order; o++)
            values = MultiplyAxis(values, trail, diffMatrix);
        return values;
    }

    /// <summary>
    /// Multiply a row-major [lead, n, trail] tensor by an [m, n] matrix along its middle axis.
    /// </summary>
    internal static double[] MultiplyAxis(double[] values, int trail, double[,] matrix)
    {
        int m = matrix.GetLength(0), n = matrix.GetLength(1);
        var result = new double[TensorShape.RequireArrayLength((long)(values.Length / n) * m, nameof(MultiplyAxis))];
        for (int start = 0, to = 0; start < values.Length; start += n * trail)
            for (int i = 0; i < m; i++, to += trail)
            {
                var row = MemoryMarshal.CreateReadOnlySpan(ref matrix[i, 0], n);
                if (trail == 1)
                {
                    result[to] = TensorPrimitives.Dot(row, values.AsSpan(start, n));
                    continue;
                }
                var target = result.AsSpan(to, trail);
                for (int k = 0; k < n; k++)
                    TensorPrimitives.MultiplyAdd(values.AsSpan(start + k * trail, trail), row[k], target, target);
            }
        return result;
    }

    /// <summary>
    /// Multiply interpolation weights by the differentiation matrix once per derivative order.
    /// This costs O(n²), while differentiating the whole grid costs O(n) per grid value.
    /// </summary>
    internal static double[] DerivativeWeights(double[] basis, double[,] diffMatrix, int order)
    {
        for (int o = 0; o < order; o++)
        {
            var next = new double[basis.Length];
            for (int i = 0; i < basis.Length; i++)
                if (basis[i] != 0)
                    TensorPrimitives.MultiplyAdd(
                        MemoryMarshal.CreateReadOnlySpan(ref diffMatrix[i, 0], basis.Length), basis[i], next, next);
            basis = next;
        }
        return basis;
    }

    /// <summary>
    /// Contract every axis of a row-major tensor with its weight vector, first axis first.
    /// </summary>
    internal static double Contract(double[] tensor, double[][] weights)
    {
        // Short enough for the block of partial sums to stay in the L1 cache.
        const int block = 2048;
        int last = weights.Length - 1;
        // Pooled because large temporaries trigger full collections that stall every caller.
        double[]? even = last > 0 ? ArrayPool<double>.Shared.Rent(tensor.Length / weights[0].Length) : null;
        double[]? odd = last > 1 ? ArrayPool<double>.Shared.Rent(tensor.Length / weights[0].Length / weights[1].Length) : null;
        try
        {
            ReadOnlySpan<double> current = tensor;
            for (int d = 0; d < last; d++)
            {
                double[] w = weights[d];
                int columns = current.Length / w.Length;
                var result = (d % 2 == 0 ? even : odd).AsSpan(0, columns);
                result.Clear();
                for (int start = 0; start < columns; start += block)
                {
                    int length = Math.Min(block, columns - start);
                    var target = result.Slice(start, length);
                    for (int k = 0; k < w.Length; k++)
                        if (w[k] != 0)
                            TensorPrimitives.MultiplyAdd(current.Slice(k * columns + start, length), w[k], target, target);
                }
                current = result;
            }
            return TensorPrimitives.Dot(current, weights[last]);
        }
        finally
        {
            if (even != null) ArrayPool<double>.Shared.Return(even);
            if (odd != null) ArrayPool<double>.Shared.Return(odd);
        }
    }

    /// <summary>
    /// Generate Chebyshev Type I nodes on [lo, hi] with n points.
    /// Uses cos((2i-1)*pi/(2n)) for i=1..n, mapped to [lo, hi], sorted ascending.
    /// </summary>
    internal static double[] MakeNodesForDim(double lo, double hi, int n)
    {
        // NumPy chebpts1(n) uses Type-I roots cos(pi*(2k+1)/(2n)).
        // Generate the roots and sort ascending to match PyChebyshev parity.
        double[] nodesStd = new double[n];
        for (int k = 0; k < n; k++)
        {
            nodesStd[k] = Math.Cos(Math.PI * (2 * k + 1) / (2 * n));
        }
        Array.Sort(nodesStd);

        // Map from [-1,1] to [lo, hi]
        double mid = 0.5 * (lo + hi);
        double half = 0.5 * (hi - lo);
        double[] nodes = new double[n];
        for (int i = 0; i < n; i++)
            nodes[i] = mid + half * nodesStd[i];

        return nodes;
    }

    /// <summary>Element counts before and after an axis, with their product checked.</summary>
    private static (int Lead, int Trail) SplitAxis(int[] shape, int axis, string operation)
    {
        TensorShape.Length([.. shape[..axis], .. shape[(axis + 1)..]], operation);
        return (TensorShape.Length(shape[..axis], operation), TensorShape.Length(shape[(axis + 1)..], operation));
    }

    /// <summary>
    /// Extract a 1-D slice from a flat N-D tensor along a given dimension at a given index.
    /// For indexing: takes all elements where dimension d has a specific index value.
    /// </summary>
    internal static double[] TakeAlongAxis(double[] data, int[] shape, int axis, int index)
    {
        var (lead, trail) = SplitAxis(shape, axis, nameof(TakeAlongAxis));
        var result = new double[lead * trail];
        for (int i = 0; i < lead; i++)
            Array.Copy(data, (i * shape[axis] + index) * trail, result, i * trail, trail);
        return result;
    }

    /// <summary>
    /// Contract a flat N-D tensor along the given axis with a weight vector via dot product.
    /// Equivalent to np.tensordot(tensor, weights, axes=([axis], [0])).
    /// </summary>
    internal static double[] TensordotVector(double[] data, int[] shape, int axis, double[] weights)
    {
        var (lead, trail) = SplitAxis(shape, axis, nameof(TensordotVector));
        var result = new double[lead * trail];
        for (int i = 0; i < lead; i++)
            for (int k = 0; k < shape[axis]; k++)
                for (int j = 0; j < trail; j++)
                    result[i * trail + j] += data[(i * shape[axis] + k) * trail + j] * weights[k];
        return result;
    }

    /// <summary>
    /// Compute Chebyshev expansion coefficients from values at Type I nodes via DCT-II.
    /// Uses O(n log n) FFT for n > 32, O(n^2) direct for small n.
    /// </summary>
    internal static double[] ChebyshevCoefficients1D(double[] values)
    {
        int n = values.Length;
        // Reverse to decreasing-node order for DCT-II convention
        double[] reversed = new double[n];
        for (int i = 0; i < n; i++)
            reversed[i] = values[n - 1 - i];

        double[] coeffs;
        if (n > 32)
            coeffs = DctIIviaFFT(reversed);
        else
            coeffs = DctIINaive(reversed);

        return coeffs;
    }

    /// <summary>
    /// O(n^2) direct DCT-II computation.
    /// </summary>
    private static double[] DctIINaive(double[] reversed)
    {
        int n = reversed.Length;
        double[] coeffs = new double[n];
        for (int k = 0; k < n; k++)
        {
            double sum = 0.0;
            for (int j = 0; j < n; j++)
                sum += reversed[j] * Math.Cos(Math.PI * k * (2 * j + 1) / (2.0 * n));
            coeffs[k] = sum * 2.0 / n;
        }
        coeffs[0] /= 2.0;
        return coeffs;
    }

    /// <summary>
    /// O(n log n) DCT-II via FFT using the standard half-sample-shift trick.
    /// DCT-II[k] = 2 * Re(W^k * FFT(reordered)[k]) where W = exp(-2*pi*i/(4n)).
    /// </summary>
    private static double[] DctIIviaFFT(double[] reversed)
    {
        int n = reversed.Length;

        // Reorder: even indices get first half, odd indices get reversed second half
        // y[j] = x[2j] for j = 0..n/2-1, y[n-1-j] = x[2j+1] for j = 0..n/2-1
        var reordered = new System.Numerics.Complex[n];
        for (int j = 0; j < (n + 1) / 2; j++)
            reordered[j] = new System.Numerics.Complex(reversed[2 * j], 0);
        for (int j = 0; j < n / 2; j++)
            reordered[n - 1 - j] = new System.Numerics.Complex(reversed[2 * j + 1], 0);

        // In-place FFT
        MathNet.Numerics.IntegralTransforms.Fourier.Forward(
            reordered,
            MathNet.Numerics.IntegralTransforms.FourierOptions.NoScaling);

        // Extract DCT-II coefficients: coeffs[k] = 2/n * Re(exp(-i*pi*k/(2n)) * FFT[k])
        double[] coeffs = new double[n];
        for (int k = 0; k < n; k++)
        {
            double angle = -Math.PI * k / (2.0 * n);
            var twiddle = new System.Numerics.Complex(Math.Cos(angle), Math.Sin(angle));
            var val = twiddle * reordered[k];
            coeffs[k] = val.Real * 2.0 / n;
        }
        coeffs[0] /= 2.0;
        return coeffs;
    }
}
