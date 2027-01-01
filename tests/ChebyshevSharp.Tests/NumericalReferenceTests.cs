namespace ChebyshevSharp.Tests;

public class NumericalReferenceTests
{
    [Theory]
    [InlineData("dense")]
    [InlineData("spline")]
    [InlineData("slider")]
    [InlineData("tt")]
    public void BoundsFollowTheDimensionPermutation(string kind)
    {
        // Integral of x over [0,1] x [0,1/2] = (1/2)(1/2), for every value of the third coordinate.
        double[][] domain = [[0, 1], [0, 1], [0, 1]];
        int[] nodes = [5, 5, 5];
        static double F(double[] x) => x[0];
        Func<(int, double, double)[], double> integrate;
        switch (kind)
        {
            case "dense":
                var dense = new ChebyshevApproximation(F, domain, nodes);
                dense.Build();
                integrate = dims => dense.IntegrateOut(dims).Eval([0.3]);
                break;
            case "spline":
                var spline = new ChebyshevSpline(F, domain, nodes, [[0.3], [0.4], []]);
                spline.Build();
                integrate = dims => spline.IntegrateOut(dims).Eval([0.3]);
                break;
            case "slider":
                var slider = new ChebyshevSlider(F, domain, nodes, [[0], [1], [2]], [0.5, 0.5, 0.5]);
                slider.Build();
                integrate = dims => slider.IntegrateOut(dims).Eval([0.3]);
                break;
            default:
                var tt = new ChebyshevTT(x => x[0], domain, nodes);
                tt.Build(method: "svd");
                integrate = dims => tt.IntegrateOut(dims).Eval([0.3]);
                break;
        }

        Assert.Equal(0.25, integrate([(0, 0, 1), (1, 0, 0.5)]), 12);
        Assert.Equal(0.25, integrate([(1, 0, 0.5), (0, 0, 1)]), 12);
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(1e8)]
    public void SymmetricProductHasOnlyInteractionEnergy(double offset)
    {
        var s = new ChebyshevSpline(x => offset + x[0] * x[1],
            [[-1, 1], [-1, 1]], [5, 5], [[0], [0]]);
        s.Build();
        var result = s.SobolIndices();
        // E[X|interval] = ±1/2, Var[X|interval] = 1/8, so E[X²] = 3/8.
        Assert.Equal(9.0 / 64, result.Variance, tolerance: 1e-7);
        Assert.All(result.FirstOrder, v => Assert.Equal(0, v, 10));
        Assert.All(result.TotalOrder, v => Assert.Equal(1, v, 10));
    }

    [Fact]
    public void CrossBuildSurvivesUnfoldingLargerThanInt64()
    {
        // 8^21 columns on the first bond, but every unfolding has rank one.
        const int dim = 22;
        var tt = new ChebyshevTT(x => 1 + x[0],
            Enumerable.Range(0, dim).Select(_ => new[] { -1.0, 1.0 }).ToArray(),
            Enumerable.Repeat(8, dim).ToArray(), maxRank: 1);
        tt.Build(seed: 42);
        Assert.Equal(1.25, tt.Eval(Enumerable.Repeat(0.25, dim).ToArray()), 10);
    }

    [Theory]
    [InlineData(2)]
    [InlineData(4)]
    public void DefaultTtAxesRequireOneBoundPerDimension(int count)
    {
        var tt = new ChebyshevTT(x => x[0] + x[1], [[0, 1], [0, 1], [0, 1]], [4, 4, 4]);
        tt.Build(method: "svd");
        var bounds = Enumerable.Repeat((0.0, 1.0), count).ToArray();
        var ex = Assert.Throws<ArgumentException>(() => tt.Integrate(bounds));
        Assert.Contains($"bounds length {count} != dims length 3", ex.Message);
    }

    [Fact]
    public void PartialIntegralKeepsTheMiddleCoordinate()
    {
        var tt = new ChebyshevTT(x => x[0] + x[1], [[0, 1], [0, 1], [0, 1]], [4, 4, 4]);
        tt.Build(method: "svd");
        var result = Assert.IsType<ChebyshevTT>(tt.IntegrateOut((2, 0, 0.5), (0, 0, 1)));
        Assert.Equal((0.5 + 0.3) / 2, result.Eval([0.3]), 12);
    }

    [Fact]
    public void UnequalPieceLengthsWeightTheGateProbability()
    {
        // X * I(Y > 1/2) has E[f|X] = X/4 and E[f|Y] = 0.
        var s = new ChebyshevSpline(x => x[1] > 0.5 ? x[0] : 0,
            [[-1, 1], [-1, 1]], [5, 6], [[], [0.5]]);
        s.Build();
        var result = s.SobolIndices();
        Assert.Equal(0.25, result.FirstOrder[0], 12);
        Assert.Equal(0, result.FirstOrder[1], 12);
        Assert.Equal(1, result.TotalOrder[0], 12);
        Assert.Equal(0.75, result.TotalOrder[1], 12);
    }

    [Theory]
    [InlineData("dense")]
    [InlineData("spline")]
    [InlineData("tt")]
    public void ProbabilityVarianceOnRectangularDomain(string kind)
    {
        // X=3+2cos(U), Y=1+3cos(V) for independent uniform angles on [0,pi].
        // Var(X+2Y) = 4/2 + 36/2.
        static double F(double[] x) => x[0] + 2 * x[1];
        double[][] domain = [[1, 5], [-2, 4]];
        int[] nodes = [6, 6];
        SobolResult result;
        if (kind == "dense")
        {
            var dense = new ChebyshevApproximation(F, domain, nodes);
            dense.Build();
            result = dense.SobolIndices();
        }
        else if (kind == "spline")
        {
            var spline = new ChebyshevSpline(F, domain, nodes, [[], []]);
            spline.Build();
            result = spline.SobolIndices();
        }
        else
        {
            var tt = new ChebyshevTT(x => F(x), domain, nodes);
            tt.Build(method: "svd");
            result = tt.SobolIndices();
        }
        Assert.Equal(20, result.Variance, 10);
        Assert.Equal(0.1, result.FirstOrder[0], 10);
        Assert.Equal(0.9, result.FirstOrder[1], 10);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(96)]
    public void CrossPreservesFourIndependentPolynomialModes(int seed)
    {
        // Any four distinct columns give an invertible Vandermonde system.
        static double Polynomial(double[] x)
        {
            double z = x[0] * x[1];
            return 1 + z + z * z + z * z * z;
        }
        var tt = new ChebyshevTT(Polynomial, [[-1, 1], [-1, 1]], [6, 6], maxRank: 4);
        tt.Build(seed: seed);
        foreach (double[] point in new double[][] { [0.3, -0.4], [-1, 1], [1, 1] })
            Assert.Equal(Polynomial(point), tt.Eval(point), 11);
    }
}
