using System.Numerics.Tensors;
using MathNet.Numerics.Distributions;
using MathNet.Numerics.LinearAlgebra.Double;

namespace ChebyshevSharp.Internal;

/// <summary>
/// Sobol indices from Chebyshev coefficients, for independent inputs.
/// Each axis moves to polynomials that are orthonormal under the distribution of its input.
/// The first one is constant, so means are first coefficients and energies are sums of squares.
/// </summary>
internal static class Sensitivity
{
    // DCT and TT contractions can leave tiny nonzero energy for exactly constant
    // functions. Use a scale-relative floor so valid low-amplitude signals are not
    // erased by a fixed absolute cutoff.
    private const double RelativeNoiseFloor = 1e-14;

    // A Cdf has about 16 digits, so a domain far in the upper tail is a difference of two
    // numbers near 1. Below this share the variance keeps fewer than about six digits.
    private const double SmallestResolvedShare = 1e-9;

    private sealed record Piece(int[] Index, double Weight, int[] Shape, double[] Coefficients);

    /// <summary>Check one distribution per dimension. Null means uniform on the domain.</summary>
    internal static void ValidateDistributions(
        IReadOnlyList<InputDistribution?> distributions, double[][] domain)
    {
        ArgumentNullException.ThrowIfNull(distributions);
        if (distributions.Count != domain.Length)
            throw new ArgumentException(
                $"distributions has {distributions.Count} entries, expected {domain.Length}.", nameof(distributions));
        for (int d = 0; d < domain.Length; d++)
        {
            if (distributions[d] is not { } law) continue;
            double lo = domain[d][0], hi = domain[d][1];
            double below = law.Cdf(lo), probability = law.Cdf(hi) - below;
            if (!(probability > SmallestResolvedShare * below))
                throw new ArgumentException(
                    $"distributions[{d}] has no probability in [{lo}, {hi}], or too little for the digits of its Cdf. " +
                    "In the second case, pass the distribution of the input given that it lies in the domain.",
                    nameof(distributions));
        }
    }

    private static double Probability(InputDistribution? law, double lo, double hi) =>
        law is null ? hi - lo : law.Cdf(hi) - law.Cdf(lo);

    /// <summary>
    /// The matrix that takes n Chebyshev coefficients on [lo, hi] to polynomials that are
    /// orthonormal under the distribution within [lo, hi].
    /// </summary>
    private static double[,] OrthonormalTransform(InputDistribution? law, double lo, double hi, int n)
    {
        double[] t, weights;
        if (law is null)
        {
            // With 2n nodes, products of two modes are integrated exactly.
            t = BarycentricKernel.MakeNodesForDim(-1, 1, 2 * n);
            weights = Array.ConvertAll(Calculus.ComputeFejer1Weights(2 * n), w => w / 2);
        }
        else
        {
            // Trapezoid rule in a standard normal z, mapped through the quantile function.
            // It needs no density, and narrow distributions and long tails keep their accuracy.
            int count = checked(20 * n + 200);
            (t, weights) = (new double[count], new double[count]);
            double below = law.Cdf(lo), probability = law.Cdf(hi) - below;
            for (int i = 0; i < count; i++)
            {
                double z = -8 + 16.0 * i / (count - 1);
                weights[i] = Math.Exp(-z * z / 2);
                // The quantile of a probability that rounds to 1 can be infinite.
                double p = Math.Min(below + probability * Normal.CDF(0, 1, z), Math.BitDecrement(1.0));
                double x = Math.Clamp(law.Quantile(p), lo, hi);
                t[i] = ((x - lo) - (hi - x)) / (hi - lo);
            }
            TensorPrimitives.Divide(weights, TensorPrimitives.Sum<double>(weights), weights);
        }

        TensorShape.Length([t.Length, n], nameof(OrthonormalTransform));
        var basis = new DenseMatrix(t.Length, n);
        for (int i = 0; i < t.Length; i++)
        {
            double previous = 0, current = Math.Sqrt(weights[i]);
            for (int k = 0; k < n; k++)
            {
                basis.At(i, k, current);
                (previous, current) = (current, (k == 0 ? 1 : 2) * t[i] * current - previous);
            }
        }

        var r = MatrixFactorization.ReducedQr(basis).R;
        var transform = new double[n, n];
        for (int i = 0; i < n; i++)
        {
            // Pieces with different degrees share a basis only if its signs are fixed.
            double sign = double.CopySign(1.0, r.At(i, i));
            for (int k = i; k < n; k++) transform[i, k] = sign * r.At(i, k);
        }
        return transform;
    }

    /// <summary>
    /// Apply <see cref="BarycentricKernel.ChebyshevCoefficients1D"/> along every axis,
    /// matching PyChebyshev's <c>_compute_chebyshev_coefficients</c> convention
    /// (DCT-II per axis with c_0 halving, applied dim-by-dim).
    /// </summary>
    /// <param name="tensorValues">Row-major tensor of values at Type-I Chebyshev nodes.</param>
    /// <param name="shape">Per-dim node counts.</param>
    /// <returns>Row-major tensor of Chebyshev coefficients, same shape.</returns>
    internal static double[] ChebyshevCoefficientsND(double[] tensorValues, int[] shape)
    {
        int nDim = shape.Length;
        var coeffs = (double[])tensorValues.Clone();

        // Apply 1D DCT-II axis-by-axis.
        // For each axis d, compute the leading "outer" size (product of dims to the
        // left of d) and the trailing "inner" size (product of dims to the right).
        // Iterate over (outer, inner) coordinates, extract a 1D slice along d,
        // apply BarycentricKernel.ChebyshevCoefficients1D, write back.
        for (int d = 0; d < nDim; d++)
        {
            int n = shape[d];
            int outer = TensorShape.Length(shape.Take(d), nameof(ChebyshevCoefficientsND));
            int inner = TensorShape.Length(shape.Skip(d + 1), nameof(ChebyshevCoefficientsND));

            var slice = new double[n];
            for (int o = 0; o < outer; o++)
            {
                for (int j = 0; j < inner; j++)
                {
                    // Extract slice: coeffs[o, :, j] in (outer, n, inner) layout.
                    for (int i = 0; i < n; i++)
                        slice[i] = coeffs[(o * n + i) * inner + j];

                    var c = BarycentricKernel.ChebyshevCoefficients1D(slice);
                    // c[0] is already halved by ChebyshevCoefficients1D (matches PyChebyshev convention).

                    for (int i = 0; i < n; i++)
                        coeffs[(o * n + i) * inner + j] = c[i];
                }
            }
        }

        return coeffs;
    }

    /// <summary>
    /// Sobol indices of a grid of pieces. A dense model is one piece.
    /// </summary>
    /// <param name="values">Per piece, its values at the Chebyshev nodes.</param>
    /// <param name="shapes">Per piece, its node counts.</param>
    /// <param name="intervals">Per dimension, the intervals of the grid.</param>
    /// <param name="distributions">Per dimension, a validated distribution or null for uniform.</param>
    internal static SobolResult ComputeSobolFromPieces(
        double[][] values,
        int[][] shapes,
        (double lo, double hi)[][] intervals,
        IReadOnlyList<InputDistribution?> distributions)
    {
        int nDim = intervals.Length;
        int[] grid = Array.ConvertAll(intervals, axis => axis.Length);
        var probabilities = new double[nDim][];
        for (int d = 0; d < nDim; d++)
        {
            double inDomain = Probability(distributions[d], intervals[d][0].lo, intervals[d][^1].hi);
            probabilities[d] = Array.ConvertAll(
                intervals[d], interval => Probability(distributions[d], interval.lo, interval.hi) / inDomain);
        }

        var transforms = new Dictionary<(int Dim, int Interval, int Nodes), double[,]>();
        var pieces = new List<Piece>();
        for (int flat = 0; flat < values.Length; flat++)
        {
            int[] index = UnravelIndex(flat, grid), shape = shapes[flat];
            double weight = 1.0;
            for (int d = 0; d < nDim; d++) weight *= probabilities[d][index[d]];
            // No input lands here, so the values must not touch the result, however large.
            if (weight <= 0) continue;

            double[] coeffs = ChebyshevCoefficientsND(values[flat], shape);
            if (!TensorPrimitives.IsFiniteAll<double>(coeffs))
                throw new ArgumentException(
                    "coefficients contain NaN or Inf; SobolIndices() requires finite spectral coefficients");
            for (int d = 0; d < nDim; d++)
            {
                // The uniform transform is the same for every interval.
                var key = (d, distributions[d] is null ? 0 : index[d], shape[d]);
                if (!transforms.TryGetValue(key, out var transform))
                {
                    var (lo, hi) = intervals[d][index[d]];
                    transforms[key] = transform = OrthonormalTransform(distributions[d], lo, hi, shape[d]);
                }
                coeffs = BarycentricKernel.Differentiate(coeffs, Trail(shape, d), transform, 1);
            }
            pieces.Add(new Piece(index, weight, shape, coeffs));
        }

        double mass = pieces.Sum(piece => piece.Weight);
        double mean = pieces.Sum(piece => piece.Weight * piece.Coefficients[0]) / mass;
        // Centering only the constant mode keeps the energy within and between the pieces.
        foreach (var piece in pieces) piece.Coefficients[0] -= mean;
        double energy = pieces.Sum(piece => piece.Weight * TensorPrimitives.SumOfSquares<double>(piece.Coefficients));
        double variance = energy / mass;

        var firstOrder = new double[nDim];
        var totalOrder = new double[nDim];
        if (IsNumericallyConstant(mean, variance))
            return new SobolResult(firstOrder, totalOrder, 0.0);
        if (nDim == 1)
            return new SobolResult([1.0], [1.0], variance);
        for (int d = 0; d < nDim; d++)
        {
            // Rounding can break first <= total <= 1 by one unit in the last place.
            totalOrder[d] = Math.Min(1.0, RemovedByAveraging(pieces, d) / energy);
            firstOrder[d] = Math.Min(totalOrder[d], MainEffect(pieces, d) / energy);
        }
        return new SobolResult(firstOrder, totalOrder, variance);
    }

    // Energy left after averaging over every other axis.
    private static double MainEffect(List<Piece> pieces, int dim)
    {
        double result = 0.0;
        foreach (var interval in pieces.GroupBy(piece => piece.Index[dim]))
        {
            var average = new double[interval.Max(piece => piece.Shape[dim])];
            foreach (var piece in interval)
            {
                int trail = Trail(piece.Shape, dim);
                for (int mode = 0; mode < piece.Shape[dim]; mode++)
                    average[mode] += piece.Weight * piece.Coefficients[mode * trail];
            }
            result += TensorPrimitives.SumOfSquares<double>(average) / interval.Sum(piece => piece.Weight);
        }
        return result;
    }

    // Energy that averaging over one axis removes: its nonconstant modes and the differences
    // between its intervals. Subtracting two large energies instead would lose weak inputs.
    private static double RemovedByAveraging(List<Piece> pieces, int dim)
    {
        double result = 0.0;
        foreach (var piece in pieces)
        {
            int trail = Trail(piece.Shape, dim), block = piece.Shape[dim] * trail;
            for (int start = 0; start < piece.Coefficients.Length; start += block)
                result += piece.Weight * TensorPrimitives.SumOfSquares<double>(
                    piece.Coefficients.AsSpan(start + trail, block - trail));
        }

        foreach (var row in pieces.GroupBy(piece => string.Join(',', WithoutAxis(piece.Index, dim))))
        {
            if (row.Count() == 1) continue;
            // Adaptive pieces can have different degrees on a shared interval.
            int[] shape = WithoutAxis(row.First().Shape, dim);
            foreach (var piece in row)
                shape = [.. shape.Zip(WithoutAxis(piece.Shape, dim), Math.Max)];
            var slices = row.Select(piece => (piece.Weight, Values: Pad(
                BarycentricKernel.TakeAlongAxis(piece.Coefficients, piece.Shape, dim, 0),
                WithoutAxis(piece.Shape, dim), shape))).ToArray();

            var average = new double[slices[0].Values.Length];
            foreach (var (weight, slice) in slices)
                TensorPrimitives.MultiplyAdd(slice, weight, average, average);
            TensorPrimitives.Divide(average, slices.Sum(slice => slice.Weight), average);
            foreach (var (weight, slice) in slices)
            {
                double distance = TensorPrimitives.Distance<double>(slice, average);
                result += weight * distance * distance;
            }
        }
        return result;
    }

    private static int Trail(int[] shape, int dim) =>
        TensorShape.Length(shape[(dim + 1)..], nameof(Sensitivity));

    private static int[] WithoutAxis(int[] values, int dim) => [.. values[..dim], .. values[(dim + 1)..]];

    private static double[] Pad(double[] values, int[] shape, int[] target)
    {
        if (shape.SequenceEqual(target)) return values;
        var padded = new double[TensorShape.Length(target, nameof(Pad))];
        for (int i = 0; i < values.Length; i++)
            padded[RavelIndex(UnravelIndex(i, shape), target)] = values[i];
        return padded;
    }

    // The standard deviation, because the square of a large mean overflows.
    private static bool IsNumericallyConstant(double mean, double variance) =>
        Math.Sqrt(variance) <= Math.Abs(mean) * RelativeNoiseFloor;

    /// <summary>Convert flat row-major index → multi-index (one int per dimension).</summary>
    internal static int[] UnravelIndex(long flat, int[] shape)
    {
        int n = shape.Length;
        var idx = new int[n];
        long rem = flat;
        for (int d = n - 1; d >= 0; d--)
        {
            idx[d] = (int)(rem % shape[d]);
            rem /= shape[d];
        }
        return idx;
    }

    private static long RavelIndex(int[] idx, int[] shape)
    {
        long flat = 0;
        for (int d = 0; d < shape.Length; d++)
            flat = checked(flat * shape[d] + idx[d]);
        return flat;
    }

    /// <summary>
    /// Compute first-order and total-order Sobol sensitivity indices directly from
    /// TT coefficient cores. O(d · n · r³), with no dense materialization.
    /// Orthogonal cores keep a large constant from cancelling the variance.
    /// </summary>
    /// <param name="cores">
    /// TT coefficient cores in storage order. Each core has shape
    /// (r_left, n_k, r_right). cores[0] has r_left=1; cores[d-1] has r_right=1.
    /// </param>
    /// <param name="domain">Bounds of the input of each core.</param>
    /// <param name="distributions">Validated distribution of the input of each core, or null for uniform.</param>
    /// <returns>
    /// <see cref="SobolResult"/> with arrays keyed by storage-frame indices (0..d-1).
    /// The caller is responsible for translating storage-frame → user-frame if
    /// a non-identity dim-order is in effect.
    /// </returns>
    internal static SobolResult ComputeSobolFromTtCores(
        TensorTrainKernel.TtCore[] cores,
        double[][] domain,
        InputDistribution?[] distributions)
    {
        int d = cores.Length;
        var right = new TensorTrainKernel.TtCore[d];
        for (int k = 0; k < d; k++)
        {
            var (core, lo, hi) = (cores[k], domain[k][0], domain[k][1]);
            var transform = OrthonormalTransform(distributions[k], lo, hi, core.NNodes);
            right[k] = new TensorTrainKernel.TtCore(core.RLeft, core.NNodes, core.RRight,
                BarycentricKernel.Differentiate(core.Data, core.RRight, transform, 1));
        }
        // Orthonormal cores on the right keep the energy in the remaining core. Summing
        // squares there never cancels a large constant, unlike products of Gram matrices.
        for (int k = d - 1; k > 0; k--)
            (right[k - 1], right[k]) = TensorTrainKernel.OrthRightCore(right[k - 1], right[k]);

        // Chains of degree-zero slices to the right of each axis.
        var rightConstant = new double[d + 1][];
        rightConstant[d] = [1.0];
        for (int k = d - 1; k >= 0; k--)
        {
            rightConstant[k] = new double[right[k].RLeft];
            for (int i = 0; i < right[k].RLeft; i++)
                for (int a = 0; a < right[k].RRight; a++)
                    rightConstant[k][i] += right[k][i, 0, a] * rightConstant[k + 1][a];
        }

        var firstOrder = new double[d];
        var totalOrder = new double[d];
        double variance = 0.0;
        double[] leftConstant = [1.0];
        var center = right[0];
        for (int k = 0; k < d; k++)
        {
            // Coefficients whose degrees are all zero before axis k.
            var core = right[k];
            var nextConstant = new double[core.RRight];
            for (int p = 0; p < core.NNodes; p++)
            {
                double coefficient = 0.0;
                for (int a = 0; a < core.RRight; a++)
                {
                    double value = 0.0;
                    for (int i = 0; i < core.RLeft; i++) value += leftConstant[i] * core[i, p, a];
                    if (p == 0) nextConstant[a] = value;
                    else variance += value * value;
                    coefficient += value * rightConstant[k + 1][a];
                }
                if (p > 0) firstOrder[k] += coefficient * coefficient;
            }
            leftConstant = nextConstant;

            for (int i = 0; i < center.RLeft; i++)
                for (int p = 1; p < center.NNodes; p++)
                    for (int a = 0; a < center.RRight; a++)
                        totalOrder[k] += center[i, p, a] * center[i, p, a];
            if (k + 1 < d) (_, center) = TensorTrainKernel.OrthLeftCore(center, right[k + 1]);
        }

        double constant = leftConstant[0];
        if (IsNumericallyConstant(constant, variance))
            return new SobolResult(new double[d], new double[d], 0.0);
        for (int k = 0; k < d; k++)
        {
            firstOrder[k] /= variance;
            totalOrder[k] /= variance;
        }

        return new SobolResult(firstOrder, totalOrder, variance);
    }
}
