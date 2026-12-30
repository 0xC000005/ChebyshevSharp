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
        // Integral of x over [0,1] x [0,1/2] = (1/2)(1/2).
        double[][] domain = [[0, 1], [0, 1]];
        int[] nodes = [5, 5];
        static double F(double[] x, object? _) => x[0];
        Func<int[], (double, double)[], object> integrate;
        switch (kind)
        {
            case "dense":
                var dense = new ChebyshevApproximation(F, 2, domain, nodes);
                dense.Build(verbose: false);
                integrate = dense.Integrate;
                break;
            case "spline":
                var spline = new ChebyshevSpline(F, 2, domain, nodes, [[0.3], [0.4]]);
                spline.Build(verbose: false);
                integrate = spline.Integrate;
                break;
            case "slider":
                var slider = new ChebyshevSlider(F, 2, domain, nodes, [[0], [1]], [0.5, 0.5]);
                slider.Build(verbose: false);
                integrate = slider.Integrate;
                break;
            default:
                var tt = new ChebyshevTT(x => x[0], 2, domain, nodes);
                tt.Build(verbose: false, method: "svd");
                integrate = tt.Integrate;
                break;
        }

        Assert.Equal(0.25, (double)integrate([0, 1], [(0, 1), (0, 0.5)]), 12);
        Assert.Equal(0.25, (double)integrate([1, 0], [(0, 0.5), (0, 1)]), 12);
    }

    [Fact]
    public void DuplicateAxesKeepFirstOccurrenceAndLeaveInputsUntouched()
    {
        var a = new ChebyshevApproximation((p, _) => p[0] + p[1],
            2, [[0, 1], [2, 4]], [4, 4]);
        a.Build(verbose: false);
        int[] axes = [1, 0, 1];
        (double, double)[] bounds = [(2, 3), (0, 0.5)];
        Assert.Equal(1.375, (double)a.Integrate(axes, bounds), 12);
        Assert.Equal(new[] { 1, 0, 1 }, axes);
        Assert.Equal(new[] { (2d, 3d), (0d, 0.5) }, bounds);
        Assert.Throws<ArgumentException>(() => a.Integrate(axes, [(2, 3)]));
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(1e8)]
    public void SymmetricProductHasOnlyInteractionEnergy(double offset)
    {
        var s = new ChebyshevSpline((x, _) => offset + x[0] * x[1],
            2, [[-1, 1], [-1, 1]], [5, 5], [[0], [0]]);
        s.Build(verbose: false);
        var result = s.SobolIndices();
        // E[X|interval] = ±1/2, Var[X|interval] = 1/8, so E[X²] = 3/8.
        Assert.Equal(4 * Math.PI * Math.PI * 9 / 64, result.Variance, 5);
        Assert.All(result.FirstOrder, v => Assert.Equal(0, v, 10));
        Assert.All(result.TotalOrder, v => Assert.Equal(1, v, 10));
    }

    [Fact]
    public void CrossBuildSurvivesUnfoldingLargerThanInt64()
    {
        // 8^21 columns on the first bond, but every unfolding has rank one.
        const int dim = 22;
        var tt = new ChebyshevTT(x => 1 + x[0], dim,
            Enumerable.Range(0, dim).Select(_ => new[] { -1.0, 1.0 }).ToArray(),
            Enumerable.Repeat(8, dim).ToArray(), maxRank: 1);
        tt.Build(verbose: false, seed: 42);
        Assert.Equal(1.25, tt.Eval(Enumerable.Repeat(0.25, dim).ToArray()), 10);
    }

    [Theory]
    [InlineData(2)]
    [InlineData(4)]
    public void DefaultTtAxesRequireOneBoundPerDimension(int count)
    {
        var tt = new ChebyshevTT(x => x[0] + x[1], 3, [[0, 1], [0, 1], [0, 1]], [4, 4, 4]);
        tt.Build(verbose: false, method: "svd");
        var bounds = Enumerable.Repeat((0.0, 1.0), count).ToArray();
        var ex = Assert.Throws<ArgumentException>(() => tt.Integrate(bounds: bounds));
        Assert.Contains($"bounds length {count} != dims length 3", ex.Message);
    }

    [Fact]
    public void PartialIntegralKeepsTheMiddleCoordinate()
    {
        var tt = new ChebyshevTT(x => x[0] + x[1], 3, [[0, 1], [0, 1], [0, 1]], [4, 4, 4]);
        tt.Build(verbose: false, method: "svd");
        var result = Assert.IsType<ChebyshevTT>(tt.Integrate([2, 0], [(0, 0.5), (0, 1)]));
        Assert.Equal((0.5 + 0.3) / 2, result.Eval([0.3]), 12);
    }

    [Fact]
    public void UnequalPieceLengthsWeightTheGateProbability()
    {
        // X * I(Y > 1/2) has E[f|X] = X/4 and E[f|Y] = 0.
        var s = new ChebyshevSpline((x, _) => x[1] > 0.5 ? x[0] : 0,
            2, [[-1, 1], [-1, 1]], [5, 6], [[], [0.5]]);
        s.Build(verbose: false);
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
        static double F(double[] x, object? _) => x[0] + 2 * x[1];
        double[][] domain = [[1, 5], [-2, 4]];
        int[] nodes = [6, 6];
        SobolResult result;
        if (kind == "dense")
        {
            var dense = new ChebyshevApproximation(F, 2, domain, nodes);
            dense.Build(verbose: false);
            result = dense.SobolIndices();
        }
        else if (kind == "spline")
        {
            var spline = new ChebyshevSpline(F, 2, domain, nodes, [[], []]);
            spline.Build(verbose: false);
            result = spline.SobolIndices();
        }
        else
        {
            var tt = new ChebyshevTT(x => F(x, null), 2, domain, nodes);
            tt.Build(method: "svd", verbose: false);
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
        var tt = new ChebyshevTT(Polynomial, 2, [[-1, 1], [-1, 1]], [6, 6], maxRank: 4);
        tt.Build(verbose: false, seed: seed);
        foreach (double[] point in new double[][] { [0.3, -0.4], [-1, 1], [1, 1] })
            Assert.Equal(Polynomial(point), tt.Eval(point), 11);
    }
}
