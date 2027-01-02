using ChebyshevSharp.Internal;
namespace ChebyshevSharp.Tests;

/// <summary>Tensor-train derivatives against closed forms the grid represents exactly.</summary>
public class TtDerivativeTests
{
    private static ChebyshevTT Fit(Func<double[], double> f, double[][] domain, int[] nodes)
    {
        var tt = new ChebyshevTT(f, domain, nodes, maxRank: 6, tolerance: 1e-12);
        tt.Build(method: "svd");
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
        int[][] orders = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [2, 0, 0], [1, 1, 0], [2, 1, 0], [1, 1, 1], [2, 2, 2],
            [1, 0, 1], [0, 1, 1], [0, 0, 0], [1, 0, 0]];
        double[] expected =
        [
            x * x * x * y * y * z * z + x * y, 3 * x * x * y * y * z * z + y, 2 * x * x * x * y * z * z + x,
            2 * x * x * x * y * y * z, 6 * x * y * y * z * z, 6 * x * x * y * z * z + 1, 12 * x * y * z * z,
            12 * x * x * y * z, 24 * x,
            6 * x * x * y * y * z, 4 * x * x * x * y * z, x * x * x * y * y * z * z + x * y, 3 * x * x * y * y * z * z + y,
        ];
        var tt = Fit(Poly, PolyDomain, [6, 5, 4]);

        foreach (var fit in new[] { tt, tt.Reorder([2, 0, 1]) })
        {
            double[] actual = fit.EvalMulti(point, orders);
            double[] inBatch = fit.EvalBatch([[0.5, 0.5, 0.5], point], orders)[1];
            for (int i = 0; i < orders.Length; i++)
            {
                Close(expected[i], actual[i]);
                Close(expected[i], inBatch[i]);
            }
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

    private static ChebyshevTT Model(int rank)
    {
        var t = new ChebyshevTT(p => p.Sum(), [[-1, 1], [-1, 1]], [5, 5],
            maxRank: rank, maxDerivativeOrder: 1);
        t.Build(method: "svd");
        return t.Reorder([1, 0]);
    }

    [Fact]
    public void DerivedTrainsKeepTheDerivativeLimit()
    {
        var a = Model(2);
        var b = Model(5);
        foreach (var t in new[] { a * 2, a + b, a - b, a.Extrude((1, [0, 1], 3)), a.Slice((0, 0.2)) })
            Assert.Equal(1, t.MaxDerivativeOrder);
    }

    [Theory]
    [InlineData(3)]
    [InlineData(4)]
    public void TrainsDifferentiateUpToTheGivenOrder(int order)
    {
        var t = new ChebyshevTT(p => Math.Pow(p[0], 5) * p[1], [[0, 2], [1, 3]], [7, 3], maxDerivativeOrder: order);
        t.Build();
        double expected = (order == 3 ? 60 * 1.5 * 1.5 : 120 * 1.5) * 2.5;
        Assert.Equal(expected, t.Reorder([1, 0]).Eval([1.5, 2.5], [order, 0]), tolerance: 1e-8);
        Assert.Equal(expected, t.Eval([1.5, 2.5], t.GetDerivativeId([order, 0])), tolerance: 1e-8);
        Assert.Throws<ArgumentOutOfRangeException>(() => t.Eval([1.5, 2.5], [order + 1, 0]));
    }

    [Fact]
    public void MixedPartialsUseBothPhysicalStepSizes()
    {
        // For f = x²y + 3xy² the mixed partials are 2x + 6y, 2 and 6.
        var fit = new ChebyshevTT(p => p[0] * p[1] * (p[0] + 3 * p[1]),
            [[-2, 2], [-1, 1]], [4, 4]);
        fit.Build(method: "svd");
        var derivatives = fit.EvalMulti([0.25, -0.25], [[1, 1], [2, 1], [1, 2]]);
        Assert.Equal(-1, derivatives[0], tolerance: 1e-6);
        // The nested third differences amplify roundoff by 1 / (hx² hy) or 1 / (hx hy²).
        Assert.Equal(2, derivatives[1], tolerance: 1e-3);
        Assert.Equal(6, derivatives[2], tolerance: 1e-3);
    }
}
