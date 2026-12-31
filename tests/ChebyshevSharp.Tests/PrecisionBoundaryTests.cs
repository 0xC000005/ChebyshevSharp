namespace ChebyshevSharp.Tests;

public class PrecisionBoundaryTests
{
    [Theory]
    [InlineData(1e-100)]
    [InlineData(1e-18)]
    [InlineData(1e-16)]
    [InlineData(1.0)]
    [InlineData(1e160)]
    public void TensorAlgebraPreservesScaledInteraction(double scale)
    {
        var t = new ChebyshevTT(p => 1 + p[0] * p[1], 2, [[-1, 1], [-1, 1]], [6, 6], maxRank: 4);
        t.Build(false, method: "svd");
        t.ScalarMulInPlace(scale);
        double Normalized(ChebyshevTT train) => train.Eval([0.5, -0.5]) / scale;

        Assert.Equal(0.75, Normalized(t), tolerance: 1e-12);
        var rounded = t.Clone();
        rounded.RoundInPlace(1e-12);
        Assert.Equal(0.75, Normalized(rounded), tolerance: 1e-12);
        Assert.Equal(0.75, Normalized(t.Reorder([1, 0])), tolerance: 1e-12);
        Assert.Equal(1.5, Normalized(t + t), tolerance: 1e-12);
    }

    [Fact]
    public void AdaptiveTimestampProbesStayInsideDomain()
    {
        const double lo = 1.7e9;
        double hi = lo + 64 * (Math.BitIncrement(lo) - lo);
        double Cubic(double[] p, object? _)
        {
            Assert.True(lo < p[0] && p[0] < hi);
            return Math.Pow(2 * ((p[0] - lo) / (hi - lo)) - 1, 3);
        }
        var a = new ChebyshevApproximation(Cubic, 1, [[lo, hi]], errorThreshold: 0.1, maxN: 6);
        a.Build(false);
        Assert.Equal(6, a.NNodes[0]);
        Assert.Equal(-0.125, a.Eval([lo + (hi - lo) / 4]), tolerance: 1e-12);
    }

    [Fact]
    public void UnrepresentableLookaheadRejectedBeforeEndpointCall()
    {
        const double lo = 1.7e9;
        double hi = lo + 16 * (Math.BitIncrement(lo) - lo);
        double Constant(double[] p, object? _)
        {
            Assert.True(lo < p[0] && p[0] < hi);
            return 1;
        }
        var a = new ChebyshevApproximation(Constant, 1, [[lo, hi]], errorThreshold: 0.1, maxN: 6);
        var error = Assert.Throws<ArgumentException>(() => a.Build(false));
        Assert.Contains("interior", error.Message);
    }

    [Fact]
    public void SplineJsonRetainsPieceValidationError()
    {
        var s = new ChebyshevSpline((p, _) => 1 / (1 + 400 * p[0] * p[0]), 1, [[-1, 1]],
            new int?[] { null }, [[]], errorThreshold: 1e-8, maxN: 16);
        s.Build(false);
        double observed = Math.Abs(1 - s.Eval([0.0], [0]));
        Assert.True(observed > 0.7);
        var path = Path.GetTempFileName();
        try
        {
            for (int i = 0; i < 2; i++)
            {
                s.Save(path);
                s = ChebyshevSpline.Load(path);
                Assert.Equal(observed, s.ErrorEstimate(), tolerance: 1e-12);
            }
        }
        finally { File.Delete(path); }
    }

    [Theory]
    [InlineData(1e-14)]
    [InlineData(1e-12)]
    public void NarrowIntervalResolvesDistinctCoordinates(double w)
    {
        var a = new ChebyshevApproximation((p, _) => p[0] / w, 1, [[0, w]], [8]);
        a.Build(false);
        foreach (double u in new[] { 0.0, 0.5, 1.0 })
        {
            double[] x = [u * w];
            Assert.Equal(u, a.Eval(x), tolerance: 1e-12);
            Assert.Equal(u, a.VectorizedEval(x, [0]), tolerance: 1e-12);
            Assert.Equal(u, a.VectorizedEvalBatch([x], [0])[0], tolerance: 1e-12);
            Assert.Equal(u, a.VectorizedEvalMulti(x, [[0]])[0], tolerance: 1e-12);
        }
        var slice = a.Extrude((1, [-1, 1], 3)).Slice((0, w / 2));
        Assert.Equal(0.5, slice.Eval([0]), tolerance: 1e-12);
        var t = new ChebyshevTT(p => p[0] / w + p[1], 2, [[0, w], [-1, 1]], [8, 3]);
        t.Build(false, method: "svd");
        Assert.Equal(0.5, t.Slice(0, w / 2).Eval([0]), tolerance: 1e-12);
    }

    [Fact]
    public void NarrowSplineDistinguishesKnotsAndPartialIntervals()
    {
        const double w = 1e-14;
        var s = new ChebyshevSpline((p, _) => p[0] / w, 1, [[0, w]], [8], [[w / 2]]);
        s.Build(false);
        Assert.Equal(1, w * s.Eval([w / 4], [1]), tolerance: 1e-12);
        Assert.Equal(0.25, (double)s.Integrate(bounds: [(w / 4, 3 * w / 4)]) / w, tolerance: 1e-12);
    }

    [Fact]
    public void ExtrudeRequiresBuiltTrain()
    {
        var t = new ChebyshevTT(p => p.Sum(), 2, [[-1, 1], [-1, 1]], [4, 4]);
        Assert.Throws<InvalidOperationException>(() => t.Extrude(1, (0, 1), 3));
    }

    [Theory]
    [InlineData(-1.0)]
    [InlineData(1.0)]
    public void EndpointDerivativeUsesInteriorStencil(double x)
    {
        var t = new ChebyshevTT(p => p[0] * p[0] + p[1], 2, [[-1, 1], [-1, 1]], [4, 4]);
        t.Build(false, method: "svd");
        // The centered difference of x² equals twice the center. The documented
        // stencil shifts an endpoint inwards by 1.5 steps of width 2e-4.
        double center = x * (1 - 1.5 * 2e-4);
        Assert.Equal(2 * center, t.EvalMulti([x, 0], [[1, 0]])[0], tolerance: 1e-9);
    }

    // Place the last type-I root at zero so adjacent floats are subnormal.
    private static double[] IntervalWithZeroRoot()
    {
        double r = Math.Cos(Math.PI / 8);
        return [-1 - r, 1 - r];
    }

    [Theory]
    [InlineData(1.0, 4)]
    [InlineData(1e300, 8)]
    public void NearNodeLinearReference(double scale, int n)
    {
        double[] domain = n == 4 ? IntervalWithZeroRoot() : [-1, 1];
        var a = new ChebyshevApproximation((p, _) => scale * (1 + p[0] / 4), 1, [domain], [n]);
        a.Build(false);
        double root = a.NodeArrays[0][n == 4 ? 3 : 4];
        if (n == 4) Assert.Equal(0, root);

        foreach (double x in new[] { root, Math.BitDecrement(root), Math.BitIncrement(root) })
        {
            double expected = 1 + x / 4;
            Assert.Equal(expected, a.Eval([x]) / scale, tolerance: 2e-15);
            Assert.Equal(expected, a.VectorizedEval([x], [0]) / scale, tolerance: 2e-15);
            Assert.Equal(expected, a.VectorizedEvalBatch([[x]], [0])[0] / scale, tolerance: 2e-15);
            Assert.Equal(expected, a.VectorizedEvalMulti([x], [[0]])[0] / scale, tolerance: 2e-15);
        }
    }

    [Fact]
    public void DenseSliceNextToZeroNode()
    {
        var a = new ChebyshevApproximation((p, _) => 1 + p[0] + p[1], 2,
            [IntervalWithZeroRoot(), [-1, 1]], [4, 4]);
        a.Build(false);
        Assert.Equal(1.25, a.Slice((0, 1e-310)).Eval([0.25]), tolerance: 1e-12);
    }

    [Fact]
    public void TensorSliceNextToZeroNode()
    {
        var a = new ChebyshevTT(p => 1 + p[0] + p[1], 2,
            [IntervalWithZeroRoot(), [-1, 1]], [4, 4]);
        a.Build(false, method: "svd");
        Assert.Equal(1.25, a.Slice(0, 1e-310).Eval([0.25]), tolerance: 1e-12);
    }
}
