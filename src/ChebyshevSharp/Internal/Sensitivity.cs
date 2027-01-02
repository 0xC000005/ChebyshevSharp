namespace ChebyshevSharp.Internal;

/// <summary>
/// Sobol sensitivity indices computed from Chebyshev spectral coefficients.
/// Mirrors PyChebyshev <c>_sensitivity.py</c> (v0.20.0).
/// </summary>
internal static class Sensitivity
{
    // DCT and TT contractions can leave tiny nonzero energy for exactly constant
    // functions. Use a scale-relative floor so valid low-amplitude signals are not
    // erased by a fixed absolute cutoff.
    private const double RelativeVarianceNoiseFloor = 1e-28;

    /// <summary>Chebyshev T_n inner product norm² under probability density 1/(π√(1-x²)) on [-1,1].</summary>
    private static double ChebyshevNormSquared(int n) => n == 0 ? 1.0 : 0.5;

    /// <summary>Multi-D inner product norm² = ∏ per-dim norms.</summary>
    private static double MultiIndexNormSquared(int[] alpha)
    {
        double r = 1.0;
        for (int i = 0; i < alpha.Length; i++) r *= ChebyshevNormSquared(alpha[i]);
        return r;
    }

    private static bool IsNumericalZeroVariance(double variance, double totalWeightedSquared)
    {
        if (variance <= 0.0) return true;
        double scale = Math.Abs(totalWeightedSquared);
        return variance <= scale * RelativeVarianceNoiseFloor;
    }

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

    private static int[] RemoveDimension(int[] values, int dim)
    {
        var result = new int[values.Length - 1];
        for (int src = 0, dst = 0; src < values.Length; src++)
            if (src != dim) result[dst++] = values[src];
        return result;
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
    /// Compute Sobol indices for piecewise Chebyshev coefficients on a tensor-product
    /// interval partition. This includes both local polynomial variance within each
    /// piece and variance from different piece means.
    /// </summary>
    internal static SobolResult ComputeSobolFromPiecewiseCoeffs(
        double[][] pieceCoeffs,
        int[][] pieceCoeffShapes,
        int[] pieceShape,
        double[][] intervalLengths)
    {
        int nDim = pieceShape.Length;
        int totalPieces = TensorShape.Length(pieceShape, nameof(ComputeSobolFromPiecewiseCoeffs));

        if (pieceCoeffs.Length != totalPieces)
            throw new ArgumentException(
                $"pieceCoeffs.Length={pieceCoeffs.Length} does not match prod(pieceShape)={totalPieces}.");
        if (pieceCoeffShapes.Length != totalPieces)
            throw new ArgumentException(
                $"pieceCoeffShapes.Length={pieceCoeffShapes.Length} does not match prod(pieceShape)={totalPieces}.");
        if (intervalLengths.Length != nDim)
            throw new ArgumentException(
                $"intervalLengths.Length={intervalLengths.Length} != pieceShape.Length={nDim}.");

        var probabilities = new double[nDim][];
        for (int d = 0; d < nDim; d++)
        {
            if (intervalLengths[d].Length != pieceShape[d])
                throw new ArgumentException(
                    $"intervalLengths[{d}].Length={intervalLengths[d].Length} != pieceShape[{d}]={pieceShape[d]}.");
            double total = 0;
            for (int i = 0; i < intervalLengths[d].Length; i++)
            {
                double length = intervalLengths[d][i];
                if (!double.IsFinite(length) || length <= 0.0)
                    throw new ArgumentException("interval lengths must be finite and positive.");
                total += length;
            }
            probabilities[d] = Array.ConvertAll(intervalLengths[d], length => length / total);
        }

        var pieceIndices = new int[totalPieces][];
        double weightedMeanSum = 0.0;
        double totalWeightedSquared = 0.0;
        double withinPieceEnergy = 0.0;
        var pieceWeights = new double[totalPieces];
        for (int flatPiece = 0; flatPiece < totalPieces; flatPiece++)
        {
            int[] pieceIndex = UnravelIndex(flatPiece, pieceShape);
            pieceIndices[flatPiece] = pieceIndex;

            double pieceWeight = 1.0;
            for (int d = 0; d < nDim; d++)
                pieceWeight *= probabilities[d][pieceIndex[d]];

            int[] coeffShape = pieceCoeffShapes[flatPiece];
            double[] coeffs = pieceCoeffs[flatPiece];
            int expectedCoeffLength = TensorShape.Length(coeffShape, nameof(ComputeSobolFromPiecewiseCoeffs));
            if (coeffs.Length != expectedCoeffLength)
                throw new ArgumentException(
                    $"pieceCoeffs[{flatPiece}].Length={coeffs.Length} does not match prod(pieceCoeffShapes[{flatPiece}])={expectedCoeffLength}.");

            pieceWeights[flatPiece] = pieceWeight;
            weightedMeanSum += pieceWeight * coeffs[0];
            for (long flatCoeff = 0; flatCoeff < coeffs.Length; flatCoeff++)
            {
                double coeff = coeffs[flatCoeff];
                if (!double.IsFinite(coeff))
                    throw new ArgumentException(
                        "coefficients contain NaN or Inf; SobolIndices() requires finite spectral coefficients");

                if (coeff == 0.0) continue;
                int[] alpha = UnravelIndex(flatCoeff, coeffShape);
                double energy = pieceWeight * coeff * coeff * MultiIndexNormSquared(alpha);
                totalWeightedSquared += energy;
                if (flatCoeff != 0) withinPieceEnergy += energy;
            }
        }

        // Variance = energy within each piece (non-constant coefficients) plus the spread
        // of the piece means around the global mean. Both terms are sums of non-negative
        // numbers; the algebraically equal form totalWeightedSquared - measure * mean^2
        // cancels catastrophically for functions with a large constant offset.
        double globalMean = weightedMeanSum;
        double betweenPieceEnergy = 0.0;
        for (int flatPiece = 0; flatPiece < totalPieces; flatPiece++)
        {
            double deviation = pieceCoeffs[flatPiece][0] - globalMean;
            betweenPieceEnergy += pieceWeights[flatPiece] * deviation * deviation;
        }
        double variance = withinPieceEnergy + betweenPieceEnergy;
        if (IsNumericalZeroVariance(variance, totalWeightedSquared))
            return new SobolResult(new double[nDim], new double[nDim], 0.0);

        var firstOrder = new double[nDim];
        var totalOrder = new double[nDim];

        for (int d = 0; d < nDim; d++)
        {
            firstOrder[d] = FirstProjectionEnergy(
                d,
                globalMean,
                pieceCoeffs,
                pieceCoeffShapes,
                pieceShape,
                pieceIndices,
                probabilities);

            double totalEnergy = nDim == 1
                ? variance
                : RemovedByAveraging(
                    d, pieceCoeffs, pieceCoeffShapes, pieceShape, pieceIndices, pieceWeights, probabilities);
            // Rounding can break first <= total <= variance by one unit in the last place.
            totalEnergy = Math.Min(variance, totalEnergy);
            firstOrder[d] = Math.Min(totalEnergy, firstOrder[d]);
            totalOrder[d] = totalEnergy;
        }

        for (int d = 0; d < nDim; d++)
        {
            firstOrder[d] /= variance;
            totalOrder[d] /= variance;
        }

        return new SobolResult(firstOrder, totalOrder, variance);
    }

    private static double FirstProjectionEnergy(
        int dim,
        double globalMean,
        double[][] pieceCoeffs,
        int[][] pieceCoeffShapes,
        int[] pieceShape,
        int[][] pieceIndices,
        double[][] probabilities)
    {
        var projectedCoeffs = new double[pieceShape[dim]][];
        for (int interval = 0; interval < projectedCoeffs.Length; interval++)
            projectedCoeffs[interval] = Array.Empty<double>();

        for (int flatPiece = 0; flatPiece < pieceCoeffs.Length; flatPiece++)
        {
            int[] pieceIndex = pieceIndices[flatPiece];
            int interval = pieceIndex[dim];
            int[] coeffShape = pieceCoeffShapes[flatPiece];
            double[] coeffs = pieceCoeffs[flatPiece];

            if (projectedCoeffs[interval].Length < coeffShape[dim])
                Array.Resize(ref projectedCoeffs[interval], coeffShape[dim]);

            double weight = 1.0;
            for (int d = 0; d < pieceShape.Length; d++)
            {
                if (d == dim) continue;
                weight *= probabilities[d][pieceIndex[d]];
            }

            var alpha = new int[coeffShape.Length];
            for (int mode = 0; mode < coeffShape[dim]; mode++)
            {
                alpha[dim] = mode;
                projectedCoeffs[interval][mode] += weight * coeffs[RavelIndex(alpha, coeffShape)];
            }
        }

        double univariateEnergy = 0.0;
        for (int interval = 0; interval < projectedCoeffs.Length; interval++)
        {
            double probability = probabilities[dim][interval];
            var coeffs = projectedCoeffs[interval];
            if (coeffs.Length == 0)
                continue;

            double meanDelta = coeffs[0] - globalMean;
            univariateEnergy += probability * meanDelta * meanDelta;
            for (int mode = 1; mode < coeffs.Length; mode++)
                univariateEnergy += probability * coeffs[mode] * coeffs[mode] * ChebyshevNormSquared(mode);
        }

        return univariateEnergy;
    }

    // Energy that averaging over one axis removes: its nonconstant modes and the differences
    // between its intervals. Subtracting two large energies instead would lose weak inputs.
    private static double RemovedByAveraging(
        int dim,
        double[][] pieceCoeffs,
        int[][] pieceCoeffShapes,
        int[] pieceShape,
        int[][] pieceIndices,
        double[] pieceWeights,
        double[][] probabilities)
    {
        int nDim = pieceShape.Length;
        int[] complementPieceShape = RemoveDimension(pieceShape, dim);
        int complementPieceCount = TensorShape.Length(complementPieceShape, nameof(RemovedByAveraging));
        var complementCoeffShapes = new int[complementPieceCount][];
        for (int i = 0; i < complementPieceCount; i++)
            complementCoeffShapes[i] = new int[nDim - 1];

        for (int flatPiece = 0; flatPiece < pieceCoeffs.Length; flatPiece++)
        {
            int compFlat = RavelComplementPiece(pieceIndices[flatPiece], dim, complementPieceShape);
            int[] coeffShape = pieceCoeffShapes[flatPiece];
            for (int src = 0, dst = 0; src < nDim; src++)
            {
                if (src == dim) continue;
                complementCoeffShapes[compFlat][dst] = Math.Max(
                    complementCoeffShapes[compFlat][dst],
                    coeffShape[src]);
                dst++;
            }
        }

        var projected = new Dictionary<long, double>[complementPieceCount];
        for (int i = 0; i < projected.Length; i++)
            projected[i] = new Dictionary<long, double>();

        double removed = 0.0;
        for (int flatPiece = 0; flatPiece < pieceCoeffs.Length; flatPiece++)
        {
            int[] pieceIndex = pieceIndices[flatPiece];
            int compFlat = RavelComplementPiece(pieceIndex, dim, complementPieceShape);
            int[] coeffShape = pieceCoeffShapes[flatPiece];
            double[] coeffs = pieceCoeffs[flatPiece];
            int[] compCoeffShape = complementCoeffShapes[compFlat];
            double weight = probabilities[dim][pieceIndex[dim]];
            double removedModes = 0.0;

            for (long flatCoeff = 0; flatCoeff < coeffs.Length; flatCoeff++)
            {
                double coeff = coeffs[flatCoeff];
                if (coeff == 0.0) continue;

                int[] alpha = UnravelIndex(flatCoeff, coeffShape);
                if (alpha[dim] != 0)
                {
                    removedModes += coeff * coeff * MultiIndexNormSquared(alpha);
                    continue;
                }

                int[] compAlpha = RemoveDimension(alpha, dim);
                long compKey = RavelIndex(compAlpha, compCoeffShape);
                projected[compFlat].TryGetValue(compKey, out double current);
                projected[compFlat][compKey] = current + weight * coeff;
            }

            removed += pieceWeights[flatPiece] * removedModes;
        }

        for (int flatPiece = 0; flatPiece < pieceCoeffs.Length; flatPiece++)
        {
            int compFlat = RavelComplementPiece(pieceIndices[flatPiece], dim, complementPieceShape);
            int[] coeffShape = pieceCoeffShapes[flatPiece];
            double betweenIntervals = 0.0;
            foreach (var (compKey, mean) in projected[compFlat])
            {
                int[] compAlpha = UnravelIndex(compKey, complementCoeffShapes[compFlat]);
                var alpha = new int[nDim];
                bool inPiece = true;
                for (int src = 0, dst = 0; src < nDim; src++)
                {
                    if (src == dim) continue;
                    alpha[src] = compAlpha[dst++];
                    inPiece &= alpha[src] < coeffShape[src];
                }

                double coeff = inPiece ? pieceCoeffs[flatPiece][RavelIndex(alpha, coeffShape)] : 0.0;
                double change = coeff - mean;
                betweenIntervals += change * change * MultiIndexNormSquared(alpha);
            }

            removed += pieceWeights[flatPiece] * betweenIntervals;
        }

        return removed;
    }

    private static int RavelComplementPiece(int[] pieceIndex, int removedDim, int[] complementPieceShape)
    {
        if (complementPieceShape.Length == 0) return 0;

        var compIndex = new int[complementPieceShape.Length];
        for (int src = 0, dst = 0; src < pieceIndex.Length; src++)
            if (src != removedDim) compIndex[dst++] = pieceIndex[src];

        return checked((int)RavelIndex(compIndex, complementPieceShape));
    }

    /// <summary>
    /// Compute first-order and total-order Sobol sensitivity indices directly from
    /// TT coefficient cores. O(d · n · r³), with no dense materialization.
    /// Same quantities as PyChebyshev <c>_sensitivity.py:_compute_sobol_from_tt_cores</c>, computed
    /// from orthogonal cores so a large constant does not cancel the variance.
    /// </summary>
    /// <param name="cores">
    /// TT coefficient cores in storage order. Each core has shape
    /// (r_left, n_k, r_right). cores[0] has r_left=1; cores[d-1] has r_right=1.
    /// </param>
    /// <returns>
    /// <see cref="SobolResult"/> with arrays keyed by storage-frame indices (0..d-1).
    /// The caller is responsible for translating storage-frame → user-frame if
    /// a non-identity dim-order is in effect.
    /// </returns>
    internal static SobolResult ComputeSobolFromTtCores(TensorTrainKernel.TtCore[] cores)
    {
        int d = cores.Length;
        // Fold the square root of each Chebyshev norm into the cores, so energies are
        // plain sums of squares.
        var right = new TensorTrainKernel.TtCore[d];
        for (int k = 0; k < d; k++)
        {
            var core = cores[k];
            right[k] = new TensorTrainKernel.TtCore(core.RLeft, core.NNodes, core.RRight);
            for (int i = 0; i < core.RLeft; i++)
                for (int p = 0; p < core.NNodes; p++)
                    for (int a = 0; a < core.RRight; a++)
                        right[k][i, p, a] = core[i, p, a] * Math.Sqrt(ChebyshevNormSquared(p));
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
        if (IsNumericalZeroVariance(variance, constant * constant + variance))
            return new SobolResult(new double[d], new double[d], 0.0);
        for (int k = 0; k < d; k++)
        {
            firstOrder[k] /= variance;
            totalOrder[k] /= variance;
        }

        return new SobolResult(firstOrder, totalOrder, variance);
    }

    /// <summary>
    /// Compute first- and total-order Sobol sensitivity indices from a Chebyshev
    /// coefficient tensor. Throws on NaN/Inf in input. Returns zero-filled
    /// <see cref="SobolResult"/> for constant functions (Variance == 0).
    /// </summary>
    internal static SobolResult ComputeSobolFromCoeffs(double[] coeffs, int[] shape)
    {
        for (int i = 0; i < coeffs.Length; i++)
            if (!double.IsFinite(coeffs[i]))
                throw new ArgumentException(
                    "coefficients contain NaN or Inf; SobolIndices() requires finite spectral coefficients");

        int nDim = shape.Length;
        var firstOrder = new double[nDim];
        var totalOrder = new double[nDim];
        double variance = 0;
        double totalWeightedSquared = 0;

        for (long flat = 0; flat < coeffs.Length; flat++)
        {
            var alpha = UnravelIndex(flat, shape);
            int nonzeroCount = 0;
            int firstNonzeroDim = -1;
            for (int d = 0; d < nDim; d++)
                if (alpha[d] > 0) { nonzeroCount++; if (firstNonzeroDim == -1) firstNonzeroDim = d; }

            double c = coeffs[flat];
            if (c == 0) continue;
            double energy = c * c * MultiIndexNormSquared(alpha);
            totalWeightedSquared += energy;
            if (nonzeroCount == 0) continue;  // skip α = 0 (mean term).
            variance += energy;
            for (int d = 0; d < nDim; d++)
                if (alpha[d] > 0) totalOrder[d] += energy;
            if (nonzeroCount == 1) firstOrder[firstNonzeroDim] += energy;
        }

        if (IsNumericalZeroVariance(variance, totalWeightedSquared))
            return new SobolResult(new double[nDim], new double[nDim], 0.0);
        for (int d = 0; d < nDim; d++)
        {
            firstOrder[d] /= variance;
            totalOrder[d] /= variance;
        }
        return new SobolResult(firstOrder, totalOrder, variance);
    }
}
