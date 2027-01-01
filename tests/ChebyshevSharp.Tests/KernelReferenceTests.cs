using ChebyshevSharp.Internal;

namespace ChebyshevSharp.Tests;

public class KernelReferenceTests
{
    [Fact]
    public void MixedPartialsUseBothPhysicalStepSizes()
    {
        // For f = x²y + 3xy² the mixed partials are 2x + 6y, 2 and 6.
        var fit = new ChebyshevTT(p => p[0] * p[1] * (p[0] + 3 * p[1]), 2,
            [[-2, 2], [-1, 1]], [4, 4]);
        fit.Build(false, method: "svd");
        var derivatives = fit.EvalMulti([0.25, -0.25], [[1, 1], [2, 1], [1, 2]]);
        Assert.Equal(-1, derivatives[0], tolerance: 1e-6);
        // The nested third differences amplify roundoff by 1 / (hx² hy) or 1 / (hx hy²).
        Assert.Equal(2, derivatives[1], tolerance: 1e-3);
        Assert.Equal(6, derivatives[2], tolerance: 1e-3);
    }

    [Fact]
    public void RowSwapsRecoverIndependentDirections()
    {
        // Pivoted QR alone gives volume 240. Two exchanges reach 308,
        // the largest absolute determinant among the 20 three-row subsets.
        double[,] a = { { 6, -6, 4 }, { -3, 6, -5 }, { 6, -1, 3 },
                         { 5, 3, -3 }, { -2, -5, 5 }, { 6, -6, -1 } };
        var rows = TensorTrainKernel.Maxvol(a);
        int i = rows[0], j = rows[1], k = rows[2];
        double Minor(int x, int y) => a[j, x] * a[k, y] - a[j, y] * a[k, x];
        double det = a[i, 0] * Minor(1, 2) - a[i, 1] * Minor(0, 2) + a[i, 2] * Minor(0, 1);
        Assert.Equal(308, Math.Abs(det));
    }

    [Fact]
    public void ShapeArithmeticDistinguishesExactLimitsFromOverflow()
    {
        // Prime factorization of 2^63 - 1. No allocation of the implied grid.
        int[] dims = [7, 7, 73, 127, 337, 92737, 649657];
        Assert.True(TensorShape.TryCheckedProduct(dims, out var product));
        Assert.Equal(long.MaxValue, product);
        Assert.False(TensorShape.TryCheckedProduct(dims.Append(2), out _));
        Assert.Equal(long.MaxValue, TensorShape.ProductAtMost(dims.Append(2), long.MaxValue));
        Assert.Equal(1, TensorShape.ProductAtMost([2], 0));
        Assert.Equal(int.MaxValue, TensorShape.RequireArrayLength(int.MaxValue, "grid"));
        Assert.Equal(0, TensorShape.CheckedByteSize(0, 8, "grid"));
    }

    [Fact]
    public void InvalidSizesAreRejectedBeforeAllocation()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => TensorShape.ProductAtMost([2], -1));
        Assert.Throws<ArgumentException>(() => TensorShape.ProductAtMost([2, 0], 10));
        Assert.Throws<ArgumentOutOfRangeException>(() => TensorShape.CheckedByteSize(-1, 8, "grid"));
        Assert.Throws<ArgumentOutOfRangeException>(() => TensorShape.CheckedByteSize(2, 0, "grid"));
        Assert.Throws<ArgumentOutOfRangeException>(() => TensorShape.RequireArrayLength(-1, "grid"));
    }

    [Fact]
    public void SliceAtFirstNodePicksFirstPlane()
    {
        double[] data = [1, 2, 3, 10, 20, 30];
        var (plane, _) = ExtrudeSlice.SliceTensor(data, new double[6], [2, 3], 0, [-1, 1], [-1, 1], -1);
        Assert.Equal(new double[] { 1, 2, 3 }, plane);
    }

    [Fact]
    public void RejectDegenerateExtrusionsAndInvalidSlices()
    {
        Assert.Throws<ArgumentException>(() => ExtrudeSlice.NormalizeExtrusionParams([(2, [0, 1], 3)], 1));
        Assert.Throws<ArgumentException>(() => ExtrudeSlice.NormalizeExtrusionParams([(1, [1, 1], 3)], 1));
        Assert.Throws<ArgumentException>(() => ExtrudeSlice.NormalizeSlicingParams([(2, 0)], 2));
        Assert.Throws<ArgumentException>(() => ExtrudeSlice.NormalizeSlicingParams([(0, 0), (0, 1)], 3));
    }

    [Fact]
    public void CalculusRejectsAmbiguousOrNonfiniteCoordinates()
    {
        double[][] domain = [[0, 1], [0, 1]];
        Assert.Throws<ArgumentException>(() => Calculus.NormalizeBounds([0, 1], [(0, 1)], domain));
        Assert.Throws<ArgumentException>(() => Calculus.ValidateCalculusArgs(2, 2, null, domain));
        Assert.Throws<ArgumentException>(() => Calculus.ValidateCalculusArgs(2, 0, new() { [1] = double.NaN }, domain));
        Assert.Throws<ArgumentException>(() => Calculus.ValidateCalculusArgs(1, 0, new() { [0] = 0 }, [[0, 1]]));
    }

    [Fact]
    public void OrthogonalizationPreservesValuesAndRelativeResidual()
    {
        // Outer product [1, 2] x [3, 0]. Against [1, 2] x [3, 4] the common
        // first factor cancels in the Frobenius ratio, giving 4/5.
        TensorTrainKernel.TtCore[] cores = [new(1, 2, 1, [1, 2]), new(1, 2, 1, [3, 0])];
        double[] target = [3, 4, 6, 8];
        double Residual() => Math.Sqrt(TensorTrainKernel.ReconstructDense(cores, [2, 2])
            .Zip(target, (x, y) => (x - y) * (x - y)).Sum() / target.Sum(y => y * y));
        Assert.Equal(0.8, Residual(), 12);
        TensorTrainKernel.OrthLeftSweep(cores, 1);
        Assert.Equal(0.8, Residual(), 12);
        TensorTrainKernel.OrthRightSweep(cores, 0);
        Assert.Equal(0.8, Residual(), 12);
    }

    [Theory]
    [InlineData(0.001)]
    [InlineData(1000)]
    public void SvdTruncationIsRelativeToTheLeadingSingularValue(double scale)
    {
        // On the two-point grid the constant and xy modes are orthogonal,
        // with singular values 2 * scale and 0.0002 * scale.
        var (cores, _, _) = TensorTrainKernel.TtSvd(
            p => scale * (1 + 1e-4 * p[0] * p[1]), [[-1, 1], [-1, 1]], 2, 1e-3, false);
        Assert.Equal(1, cores[0].RRight);
        foreach (double v in TensorTrainKernel.ReconstructDense(cores, [2, 2]))
            Assert.Equal(1, v / scale, 12);
    }

    [Fact]
    public void IndependentVerificationAcceptsAnExactRankOneFit()
    {
        var fit = new ChebyshevTT(p => (1 + p[0]) * (2 + p[1]), 2,
            [[-1, 1], [-1, 1]], [9, 9], maxRank: 1);
        fit.Build(false, seed: 0);
        var report = Assert.IsType<CrossDiagnostics>(fit.CrossDiagnostics);
        Assert.Equal("tolerance", report.StopReason);
        Assert.True(report.VerificationError < 1e-12);
        Assert.Equal(2.25, fit.Eval([0.5, -0.5]), 12);
    }

    [Fact]
    public void PivotInitializationRejectsCollinearRows()
    {
        // The two largest rows are parallel. The small row supplies the missing direction.
        double[,] a = { { 0, 10 }, { 0, 9 }, { 1, 0 } };
        var rows = TensorTrainKernel.Maxvol(a, maxIters: 0);
        Assert.Contains(2, rows);
    }

    [Fact]
    public void FixedSeedReproducesTheSampledGrid()
    {
        static HashSet<(double, double)> Sample()
        {
            var points = new HashSet<(double, double)>();
            var fit = new ChebyshevTT(p =>
            {
                points.Add((p[0], p[1]));
                return (1 + p[0]) * (2 + p[1]);
            }, 2, [[-1, 1], [-1, 1]], [17, 19], maxRank: 1);
            fit.Build(false, seed: 42);
            return points;
        }
        var first = Sample();
        Assert.InRange(first.Count, 64, 17 * 19 - 1);
        Assert.True(first.SetEquals(Sample()));
    }

    [Fact]
    public void GroupingIndependentPairsReducesTheMiddleRank()
    {
        // Grouping (x,z) and (y,w) makes the middle unfolding an outer product.
        static double F(double[] p) => (1 + p[0] * p[2]) * (1 + p[1] * p[3]);
        var fit = ChebyshevTT.WithAutoOrder(F, 4, [[-1, 1], [-1, 1], [-1, 1], [-1, 1]],
            [4, 4, 4, 4], maxRank: 4, seed: 42);
        Assert.Equal(1, fit.TtRanks[2]);
        double[] point = [0.2, 0.3, 0.4, 0.5];
        Assert.Equal(F(point), fit.Eval(point), 10);
    }

    [Fact]
    public void CappedValidationInterlacesRootsOnTranslatedIntervals()
    {
        var samples = new List<double>();
        var fit = new ChebyshevApproximation((p, _) =>
        {
            samples.Add(p[0]);
            return p[0];
        }, 1, [[2, 6]], errorThreshold: 1e-6, maxN: 3);
        fit.Build(false);
        // Roots are 4 - sqrt(3), 4, 4 + sqrt(3). Probe every gap once,
        // before the two irregular points.
        double[] edges = [2, 4 - Math.Sqrt(3), 4, 4 + Math.Sqrt(3), 6];
        for (int i = 1; i < edges.Length; i++)
            Assert.Single(samples.SkipLast(2), x => x > edges[i - 1] + 1e-12 && x < edges[i] - 1e-12);
    }
}
