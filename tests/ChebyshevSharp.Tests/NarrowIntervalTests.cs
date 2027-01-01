namespace ChebyshevSharp.Tests;

public class NarrowIntervalTests
{
    [Theory]
    [InlineData(1e-14)]
    [InlineData(1e-12)]
    public void NarrowIntervalResolvesDistinctCoordinates(double w)
    {
        var a = new ChebyshevApproximation(p => p[0] / w, [[0, w]], [8]);
        a.Build();
        foreach (double u in new[] { 0.0, 0.5, 1.0 })
        {
            double[] x = [u * w];
            Assert.Equal(u, a.Eval(x), tolerance: 1e-12);
            Assert.Equal(u, a.EvalBatch([x], [0])[0], tolerance: 1e-12);
            Assert.Equal(u, a.EvalMulti(x, [[0]])[0], tolerance: 1e-12);
        }
        var slice = a.Extrude((1, [-1, 1], 3)).Slice((0, w / 2));
        Assert.Equal(0.5, slice.Eval([0]), tolerance: 1e-12);
        var t = new ChebyshevTT(p => p[0] / w + p[1], [[0, w], [-1, 1]], [8, 3]);
        t.Build(method: "svd");
        Assert.Equal(0.5, t.Slice((0, w / 2)).Eval([0]), tolerance: 1e-12);
    }

    [Fact]
    public void NarrowSplineDistinguishesKnotsAndPartialIntervals()
    {
        const double w = 1e-14;
        var s = new ChebyshevSpline(p => p[0] / w, [[0, w]], [8], [[w / 2]]);
        s.Build();
        Assert.Equal(1, w * s.Eval([w / 4], [1]), tolerance: 1e-12);
        Assert.Equal(0.25, s.Integrate([(w / 4, 3 * w / 4)]) / w, tolerance: 1e-12);
    }

    [Theory]
    [InlineData(-1.0)]
    [InlineData(1.0)]
    public void EndpointDerivativeIsExact(double x)
    {
        var t = new ChebyshevTT(p => p[0] * p[0] + p[1], [[-1, 1], [-1, 1]], [4, 4]);
        t.Build(method: "svd");
        Assert.Equal(2 * x, t.EvalMulti([x, 0], [[1, 0]])[0], tolerance: 1e-9);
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
        var a = new ChebyshevApproximation(p => scale * (1 + p[0] / 4), [domain], [n]);
        a.Build();
        double root = a.NodeArrays[0][n == 4 ? 3 : 4];
        if (n == 4) Assert.Equal(0, root);

        foreach (double x in new[] { root, Math.BitDecrement(root), Math.BitIncrement(root) })
        {
            double expected = 1 + x / 4;
            Assert.Equal(expected, a.Eval([x]) / scale, tolerance: 2e-15);
            Assert.Equal(expected, a.EvalBatch([[x]], [0])[0] / scale, tolerance: 2e-15);
            Assert.Equal(expected, a.EvalMulti([x], [[0]])[0] / scale, tolerance: 2e-15);
        }
    }

    [Theory]
    [InlineData(1e6)]
    [InlineData(1e-6)]
    public void AffineRescalingPreservesQuadraticAndSlope(double width)
    {
        var a = new ChebyshevApproximation(x => Math.Pow(x[0] / width, 2),
            [[0, width]], [64]);
        a.Build();
        double[] point = [0.3 * width];
        Assert.Equal(0.09, a.Eval(point), 12);
        Assert.Equal(0.6, width * a.Eval(point, [1]), 9);
    }
}
