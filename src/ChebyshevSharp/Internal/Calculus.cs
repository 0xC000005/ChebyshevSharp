using MathNet.Numerics.LinearAlgebra;
using MathNet.Numerics.LinearAlgebra.Double;

namespace ChebyshevSharp.Internal;

/// <summary>
/// Shared helpers for Chebyshev calculus operations (integration, roots, optimization).
/// </summary>
internal static class Calculus
{
    /// <summary>
    /// Compute Fejér-1 quadrature weights for n Type I Chebyshev nodes.
    /// Returns weights in ascending node order on [-1, 1].
    /// Uses DCT-III via Waldvogel (2006).
    /// </summary>
    internal static double[] ComputeFejer1Weights(int n)
    {
        // Integration moments: I_k = int_{-1}^{1} T_k(x) dx
        double[] moments = new double[n];
        for (int k = 0; k < n; k += 2)
            moments[k] = 2.0 / (1.0 - (double)k * k);

        // DCT-III: y[j] = x[0] + 2*sum_{k>=1} x[k]*cos(pi*k*(2j+1)/(2n))
        double[] weightsDesc = new double[n];
        for (int j = 0; j < n; j++)
        {
            double sum = moments[0];
            for (int k = 1; k < n; k++)
                sum += 2.0 * moments[k] * Math.Cos(Math.PI * k * (2 * j + 1) / (2.0 * n));
            weightsDesc[j] = sum / n;
        }

        // Reverse to ascending order
        double[] weights = new double[n];
        for (int i = 0; i < n; i++)
            weights[i] = weightsDesc[n - 1 - i];

        return weights;
    }

    /// <summary>
    /// Compute quadrature weights for a sub-interval [tLo, tHi] within [-1, 1].
    /// </summary>
    internal static double[] ComputeSubIntervalWeights(int n, double tLo, double tHi)
    {
        // Compute T_k(tLo) and T_k(tHi) via recurrence
        double[] tLoArr = new double[n + 1];
        double[] tHiArr = new double[n + 1];
        tLoArr[0] = 1.0; tLoArr[1] = tLo;
        tHiArr[0] = 1.0; tHiArr[1] = tHi;
        for (int k = 2; k <= n; k++)
        {
            tLoArr[k] = 2.0 * tLo * tLoArr[k - 1] - tLoArr[k - 2];
            tHiArr[k] = 2.0 * tHi * tHiArr[k - 1] - tHiArr[k - 2];
        }

        // Sub-interval moments
        double[] moments = new double[n];
        moments[0] = tHi - tLo;
        if (n > 1)
            moments[1] = (tHi * tHi - tLo * tLo) / 2.0;
        for (int k = 2; k < n; k++)
        {
            moments[k] = 0.5 * (
                (tHiArr[k + 1] - tLoArr[k + 1]) / (k + 1)
                - (tHiArr[k - 1] - tLoArr[k - 1]) / (k - 1)
            );
        }

        // DCT-III -> weights (descending), then reverse
        double[] weightsDesc = new double[n];
        for (int j = 0; j < n; j++)
        {
            double sum = moments[0];
            for (int k = 1; k < n; k++)
                sum += 2.0 * moments[k] * Math.Cos(Math.PI * k * (2 * j + 1) / (2.0 * n));
            weightsDesc[j] = sum / n;
        }

        double[] weights = new double[n];
        for (int i = 0; i < n; i++)
            weights[i] = weightsDesc[n - 1 - i];

        return weights;
    }

    /// <summary>
    /// Weights that integrate values on <paramref name="n"/> nodes of <paramref name="domain"/>
    /// over <paramref name="range"/>, or over the whole domain when it is null.
    /// </summary>
    internal static double[] IntegrationWeights(int n, double[] domain, (double Lo, double Hi)? range)
    {
        double a = domain[0], b = domain[1];
        double[] weights = range is var (lo, hi)
            ? ComputeSubIntervalWeights(n, 2.0 * (lo - a) / (b - a) - 1.0, 2.0 * (hi - a) / (b - a) - 1.0)
            : ComputeFejer1Weights(n);
        double scale = (b - a) / 2.0;
        for (int i = 0; i < n; i++)
            weights[i] *= scale;
        return weights;
    }

    /// <summary>
    /// What to integrate over: every dimension with its range.
    /// </summary>
    internal static SortedDictionary<int, (double Lo, double Hi)?> AllRanges(
        (double lo, double hi)[] bounds, double[][] domain)
    {
        ArgumentNullException.ThrowIfNull(bounds);
        if (bounds.Length != domain.Length)
            throw new ArgumentException(
                $"bounds length {bounds.Length} != dims length {domain.Length}");
        var ranges = new SortedDictionary<int, (double Lo, double Hi)?>();
        for (int d = 0; d < bounds.Length; d++)
            ranges[d] = ClipRange(d, bounds[d], domain[d]);
        return ranges;
    }

    /// <summary>Every dimension with null, which means its whole domain.</summary>
    internal static SortedDictionary<int, (double Lo, double Hi)?> AllRanges(int count)
    {
        var ranges = new SortedDictionary<int, (double Lo, double Hi)?>();
        for (int d = 0; d < count; d++)
            ranges[d] = null;
        return ranges;
    }

    /// <summary>The dimensions to integrate out, each with its range.</summary>
    internal static SortedDictionary<int, (double Lo, double Hi)?> SomeRanges(
        (int dim, double lo, double hi)[] dims, double[][] domain)
    {
        ArgumentNullException.ThrowIfNull(dims);
        var ranges = new SortedDictionary<int, (double Lo, double Hi)?>();
        foreach (var (d, lo, hi) in dims)
        {
            CheckDim(d, domain.Length);
            if (!ranges.TryAdd(d, ClipRange(d, (lo, hi), domain[d])))
                throw new ArgumentException($"dim {d} is given more than once");
        }
        return KeepsADimension(ranges, domain.Length);
    }

    /// <summary>The dimensions to integrate out, each with null for its whole domain.</summary>
    internal static SortedDictionary<int, (double Lo, double Hi)?> SomeRanges(int[] dims, int count)
    {
        ArgumentNullException.ThrowIfNull(dims);
        var ranges = new SortedDictionary<int, (double Lo, double Hi)?>();
        foreach (int d in dims)
        {
            CheckDim(d, count);
            if (!ranges.TryAdd(d, null))
                throw new ArgumentException($"dim {d} is given more than once");
        }
        return KeepsADimension(ranges, count);
    }

    private static void CheckDim(int d, int count)
    {
        if (d < 0 || d >= count)
            throw new ArgumentException($"dim {d} out-of-range [0, {count - 1}]");
    }

    private static SortedDictionary<int, (double Lo, double Hi)?> KeepsADimension(
        SortedDictionary<int, (double Lo, double Hi)?> ranges, int count) =>
        ranges.Count < count
            ? ranges
            : throw new ArgumentException(
                "IntegrateOut must keep at least one dimension. Use Integrate to integrate over all of them.");

    private static (double Lo, double Hi) ClipRange(int d, (double Lo, double Hi) range, double[] domain)
    {
        var (lo, hi) = range;
        if (!double.IsFinite(lo) || !double.IsFinite(hi))
            throw new ArgumentException($"bounds ({lo}, {hi}) for dim {d} must be finite");
        if (lo > hi)
            throw new ArgumentException($"bounds lo={lo} > hi={hi} for dim {d}");
        if (lo < domain[0] - 1e-14 || hi > domain[1] + 1e-14 || lo > domain[1] || hi < domain[0])
            throw new ArgumentException(
                $"bounds ({lo}, {hi}) outside domain [{domain[0]}, {domain[1]}] for dim {d}");
        return (Math.Max(lo, domain[0]), Math.Min(hi, domain[1]));
    }

    /// <summary>
    /// Find all real roots of a 1-D Chebyshev interpolant within its domain.
    /// Uses companion matrix eigenvalue method.
    /// </summary>
    /// <param name="model">The one-dimensional interpolant.</param>
    internal static double[] Roots1D(ChebyshevApproximation model) =>
        RealRoots(TrimmedCoefficients(model.TensorValuesStorage!), model.DomainStorage[0]);

    /// <summary>
    /// Chebyshev coefficients of the values minus a constant, without the trailing ones that are
    /// only rounding noise.
    /// </summary>
    private static double[] TrimmedCoefficients(double[] values, double constant = 0)
    {
        double[] coeffs = BarycentricKernel.ChebyshevCoefficients1D(Array.ConvertAll(values, v => v - constant));
        double noise = Math.Max(1e-13 * coeffs.Max(Math.Abs), ExtrudeSlice.RoundingLevel * values.Max(Math.Abs));
        int n = coeffs.Length;
        while (n > 1 && Math.Abs(coeffs[n - 1]) <= noise)
            n--;
        return coeffs[..n];
    }

    /// <summary>Coefficients of the derivative with respect to the variable on [-1, 1].</summary>
    private static double[] Differentiate(double[] coeffs)
    {
        var derivative = new double[coeffs.Length + 1];
        for (int k = coeffs.Length - 1; k > 0; k--)
            derivative[k - 1] = derivative[k + 1] + 2 * k * coeffs[k];
        derivative[0] /= 2;
        return derivative[..(coeffs.Length - 1)];
    }

    private static double[] RealRoots(double[] coeffs, double[] domain)
    {
        double[] rawRoots = ChebyshevRoots(coeffs);

        // A root just outside counts only if the polynomial is zero at the endpoint, up to rounding.
        double tol = 1e-10;
        double noise = 1e-13 * coeffs.Sum(Math.Abs);
        var realRoots = new List<double>();
        foreach (double root in rawRoots)
        {
            double t = Math.Clamp(root, -1.0, 1.0);
            // T_k(1) = 1 and T_k(-1) = (-1)^k.
            if (t == root || Math.Abs(root) <= 1.0 + tol
                && Math.Abs(coeffs.Select((c, k) => t < 0 && k % 2 == 1 ? -c : c).Sum()) <= noise)
                realRoots.Add(t);
        }

        if (realRoots.Count == 0)
            return Array.Empty<double>();

        // Map from [-1, 1] to [a, b]
        double a = domain[0], b = domain[1];
        double[] physical = new double[realRoots.Count];
        for (int i = 0; i < realRoots.Count; i++)
            physical[i] = Math.Clamp(0.5 * (a + b) + 0.5 * (b - a) * realRoots[i], a, b);

        Array.Sort(physical);

        // Deduplicate
        if (physical.Length > 1)
        {
            var deduped = new List<double> { physical[0] };
            for (int i = 1; i < physical.Length; i++)
            {
                if (Math.Abs(physical[i] - physical[i - 1]) > 1e-10 * (b - a))
                    deduped.Add(physical[i]);
            }
            physical = deduped.ToArray();
        }

        return physical;
    }

    /// <summary>
    /// Find min or max of a 1-D Chebyshev interpolant.
    /// </summary>
    internal static (double value, double location) Optimize1D(
        ChebyshevApproximation model, string mode)
    {
        double[] domain = model.DomainStorage[0];
        double[] values = model.TensorValuesStorage!;

        // Critical points: roots of the derivative. It does not depend on a constant, and without
        // one the small coefficients are more accurate.
        double[] critical = RealRoots(Differentiate(TrimmedCoefficients(values, values[0])), domain);

        // Candidates: critical points + domain endpoints
        double a = domain[0], b = domain[1];
        var candidateList = new List<double> { a };
        candidateList.AddRange(critical);
        candidateList.Add(b);
        double[] candidates = candidateList.ToArray();

        int M = candidates.Length;
        double[] vals = new double[M];
        for (int m = 0; m < M; m++)
            vals[m] = BarycentricKernel.BarycentricInterpolate(
                candidates[m], model.NodeArraysStorage[0], values, model.WeightsStorage![0]);

        int idx;
        if (mode == "min")
        {
            idx = 0;
            for (int i = 1; i < M; i++)
                if (vals[i] < vals[idx]) idx = i;
        }
        else
        {
            idx = 0;
            for (int i = 1; i < M; i++)
                if (vals[i] > vals[idx]) idx = i;
        }

        return (vals[idx], candidates[idx]);
    }

    /// <summary>
    /// Validate arguments for roots/minimize/maximize.
    /// </summary>
    internal static (int dim, (int dimIndex, double value)[] sliceParams) ValidateCalculusArgs(
        int ndim, int? dim, Dictionary<int, double>? fixedDims, double[][] domain)
    {
        if (ndim == 1)
        {
            int d = dim ?? 0;
            if (d != 0)
                throw new ArgumentException($"dim must be 0 for 1-D interpolant, got {d}");
            if (fixedDims != null && fixedDims.Count > 0)
                throw new ArgumentException("fixed must be empty for 1-D interpolant");
            return (d, Array.Empty<(int, double)>());
        }

        if (dim == null)
            throw new ArgumentException("dim is required for multi-D interpolant");
        if (dim.Value < 0 || dim.Value >= ndim)
            throw new ArgumentException($"dim {dim.Value} out of range [0, {ndim - 1}]");

        fixedDims ??= new Dictionary<int, double>();
        var expected = new HashSet<int>(Enumerable.Range(0, ndim));
        expected.Remove(dim.Value);
        var provided = new HashSet<int>(fixedDims.Keys);
        if (!provided.SetEquals(expected))
        {
            var missing = new HashSet<int>(expected);
            missing.ExceptWith(provided);
            throw new ArgumentException($"fixed must specify all dims except {dim.Value}; missing {{{string.Join(", ", missing)}}}");
        }

        var sliceParams = new List<(int, double)>();
        foreach (var kvp in fixedDims)
        {
            if (!double.IsFinite(kvp.Value))
                throw new ArgumentException(
                    $"Fixed value {kvp.Value} for dim {kvp.Key} must be finite");

            double lo = domain[kvp.Key][0];
            double hi = domain[kvp.Key][1];
            if (kvp.Value < lo || kvp.Value > hi)
                throw new ArgumentException(
                    $"Fixed value {kvp.Value} for dim {kvp.Key} outside domain [{lo}, {hi}]");
            sliceParams.Add((kvp.Key, kvp.Value));
        }

        return (dim.Value, sliceParams.ToArray());
    }

    /// <summary>
    /// Find roots of a Chebyshev polynomial given its coefficients.
    /// Uses the colleague matrix eigenvalue method with MathNet.Numerics.
    /// Newton steps then recover the digits that the eigenvalues lose at high degree.
    /// </summary>
    private static double[] ChebyshevRoots(double[] coeffs)
    {
        int n = coeffs.Length;
        if (n <= 1)
            return Array.Empty<double>();

        if (n == 2)
        {
            // c0 + c1*T1(x) = 0 => c0 + c1*x = 0 => x = -c0/c1
            return new[] { -coeffs[0] / coeffs[1] };
        }

        // Build companion (colleague) matrix for Chebyshev polynomials.
        // Standard form: sub-diagonal [1, 0.5, ...], super-diagonal [0.5, ...],
        // last column correction -c[i]/(2*c[n]).
        int m = n - 1;
        double[,] data = new double[m, m];

        // Sub-diagonal
        data[1, 0] = 1.0;
        for (int i = 2; i < m; i++)
            data[i, i - 1] = 0.5;

        // Super-diagonal
        for (int i = 0; i < m - 1; i++)
            data[i, i + 1] = 0.5;

        // Last column correction
        double cn = coeffs[n - 1];
        for (int i = 0; i < m; i++)
            data[i, m - 1] -= coeffs[i] / (2.0 * cn);

        // Compute eigenvalues using MathNet.Numerics
        var matrix = DenseMatrix.OfArray(data);
        var evd = matrix.Evd();
        var complexEigenvalues = evd.EigenValues;

        // Keep only real eigenvalues (small imaginary part)
        const double imagTol = 1e-10;
        var realEigs = new List<double>();
        for (int i = 0; i < complexEigenvalues.Count; i++)
        {
            if (Math.Abs(complexEigenvalues[i].Imaginary) < imagTol)
                realEigs.Add(PolishRoot(complexEigenvalues[i].Real, coeffs));
        }

        return realEigs.ToArray();
    }

    private static double PolishRoot(double root, ReadOnlySpan<double> coeffs)
    {
        var (value, slope) = ValueAndSlope(root, coeffs);
        for (int i = 0; i < 3 && slope != 0; i++)
        {
            double next = root - value / slope;
            var (nextValue, nextSlope) = ValueAndSlope(next, coeffs);
            if (!(Math.Abs(nextValue) < Math.Abs(value)))
                break;
            (root, value, slope) = (next, nextValue, nextSlope);
        }
        return root;
    }

    // Uses T'_k = k U_{k-1}.
    private static (double Value, double Slope) ValueAndSlope(double x, ReadOnlySpan<double> coeffs)
    {
        double value = coeffs[0], slope = 0;
        double tPrevious = 1, t = x, uPrevious = 0, u = 1;
        for (int k = 1; k < coeffs.Length; k++)
        {
            value += coeffs[k] * t;
            slope += k * coeffs[k] * u;
            (tPrevious, t) = (t, 2 * x * t - tPrevious);
            (uPrevious, u) = (u, 2 * x * u - uPrevious);
        }
        return (value, slope);
    }

    /// <summary>
    /// Contract a single TT core along its node axis with quadrature weights.
    /// Mirror of Python <c>_calculus.py:372</c> <c>_integrate_tt_along_dim</c>.
    /// </summary>
    /// <param name="core">A TT core of shape (rLeft, n, rRight).</param>
    /// <param name="weights">Quadrature weights of length <c>core.NNodes</c>, scaled to the dim's domain.</param>
    /// <returns>An (rLeft, rRight) matrix M[r, s] = sum_j core[r, j, s] * weights[j].</returns>
    internal static double[,] IntegrateTtAlongDim(
        TensorTrainKernel.TtCore core, double[] weights)
    {
        if (weights.Length != core.NNodes)
            throw new ArgumentException(
                $"weights.Length ({weights.Length}) does not match core.NNodes ({core.NNodes})");
        var result = new double[core.RLeft, core.RRight];
        for (int r = 0; r < core.RLeft; r++)
            for (int s = 0; s < core.RRight; s++)
            {
                double acc = 0.0;
                for (int j = 0; j < core.NNodes; j++) acc += core[r, j, s] * weights[j];
                result[r, s] = acc;
            }
        return result;
    }
}
