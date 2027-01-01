namespace ChebyshevSharp.Tests;

/// <summary>Tensor-train derivatives against closed forms the grid represents exactly.</summary>
public class TtDerivativeTests
{
    private static ChebyshevTT Fit(Func<double[], double> f, double[][] domain, int[] nodes)
    {
        var tt = new ChebyshevTT(f, domain.Length, domain, nodes, maxRank: 6, tolerance: 1e-12);
        tt.Build(verbose: false, method: "svd");
        return tt;
    }

    private static void Close(double expected, double actual, double relative = 1e-9) =>
        Assert.InRange(Math.Abs(actual - expected), 0, relative * Math.Max(1, Math.Abs(expected)));

    // f = x^3 y^2 z^2 + x y on domains of different widths.
    private static double Poly(double[] p) => p[0] * p[0] * p[0] * p[1] * p[1] * p[2] * p[2] + p[0] * p[1];
    private static readonly double[][] PolyDomain = [[-1, 1], [0, 2], [-3, 1]];

    [Theory]
    [InlineData(0.3, 0.7, -1.2)]
    [InlineData(-1, 0, -3)] // endpoints
    [InlineData(1, 2, 1)]
    public void MixedDerivativesOfPolynomialAreExact(double x, double y, double z)
    {
        double[] point = [x, y, z];
        int[][] orders = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [2, 0, 0], [1, 1, 0], [2, 1, 0], [1, 1, 1], [2, 2, 2]];
        double[] expected =
        [
            x * x * x * y * y * z * z + x * y, 3 * x * x * y * y * z * z + y, 2 * x * x * x * y * z * z + x,
            2 * x * x * x * y * y * z, 6 * x * y * y * z * z, 6 * x * x * y * z * z + 1, 12 * x * y * z * z,
            12 * x * x * y * z, 24 * x,
        ];
        var tt = Fit(Poly, PolyDomain, [6, 5, 4]);

        foreach (var fit in new[] { tt, tt.Reorder([2, 0, 1]) })
        {
            double[] actual = fit.EvalMulti(point, orders);
            for (int i = 0; i < orders.Length; i++) Close(expected[i], actual[i]);
        }
    }

    [Fact]
    public void HighDegreeEndpointDerivativesAreExact()
    {
        // T24'(1) = 24^2 and T24''(1) = 24^2 (24^2 - 1) / 3.
        var tt = Fit(p => Math.Cos(24 * Math.Acos(Math.Clamp(p[0], -1, 1))) * p[1], [[-1, 1], [-1, 1]], [25, 2]);
        double[] d = tt.EvalMulti([1, 1], [[1, 0], [2, 0], [2, 1]]);
        Close(576, d[0]);
        Close(110400, d[1]);
        Close(110400, d[2]);
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1e6)]
    public void DerivativesFollowTheDomainScale(double width)
    {
        // f = (x/w)^2 (y/w)^2, so the (2,2) derivative is 4 / w^4.
        var tt = Fit(p => Math.Pow(p[0] / width, 2) * Math.Pow(p[1] / width, 2), [[0, width], [0, width]], [4, 4]);
        double d = tt.EvalMulti([0.4 * width, 0.9 * width], [[2, 2]])[0];
        Close(4, d * Math.Pow(width, 4));
    }

    [Fact]
    public void NarrowDomainDerivativeStaysFinite()
    {
        // (2 / w)^2 overflows, but f'' = 0.03 / w^2 = 3e306 does not.
        const double w = 1e-154;
        var tt = Fit(p => 0.015 * (p[0] / w) * (p[0] / w) + p[1], [[0, w], [-1, 1]], [4, 3]);
        double d = tt.EvalMulti([0.4 * w, 0.5], [[2, 0]])[0];
        Assert.Equal(1, d / 3e306, 1e-9);
    }

    [Fact]
    public void OneNodeDimensionHasZeroDerivative()
    {
        var tt = Fit(p => p[1], [[-1, 1], [-1, 1]], [1, 3]);
        Assert.Equal(0, tt.EvalMulti([0.2, 0.5], [[1, 0]])[0]);
    }
}
