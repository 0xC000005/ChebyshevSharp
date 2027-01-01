namespace ChebyshevSharp.Tests;

/// <summary>Wrong answers found while checking version 0.16.0.</summary>
public class ReleaseAuditTests
{
    private static double T3(double u) => 4 * u * u * u - 3 * u;

    [Theory]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(5)]
    public void AutomaticNodesSeeAProductThatVanishesOnEveryAxis(int dims)
    {
        double[][] domain = Enumerable.Range(0, dims).Select(_ => new[] { -1.0, 1.0 }).ToArray();
        for (int i = 0; i < dims; i++)
            for (int j = i + 1; j < dims; j++)
                for (int k = 0; k < dims; k++)
                {
                    if (k == i || k == j)
                        continue;
                    int a = i, b = j, c = k;
                    var model = new ChebyshevApproximation(
                        x => T3(x[a]) * T3(x[b]) * (x[a] - x[c]), domain, errorThreshold: 1e-8, maxN: 6);
                    model.Build();
                    var point = new double[dims];
                    (point[a], point[b], point[c]) = (0.5, 0.5, -0.5);
                    Assert.Equal(1, model.Eval(point), 1e-8);
                }
    }

    [Fact]
    public void RootJustOutsideTheDomainIsNotReported()
    {
        var model = new ChebyshevApproximation(x => 1 + 1e11 * x[0], [[0, 1]], [4]);
        model.Build();
        Assert.Empty(model.Roots());
        var jump = new ChebyshevSpline(x => x[0] < 0 ? 1 - 1e11 * x[0] : 2, [[-1, 1]], [4], [[0.0]]);
        jump.Build();
        Assert.Empty(jump.Roots());
    }

    [Theory]
    [InlineData(0.2, 1)]
    [InlineData(-1, 0.2)]
    public void RootOnTheEdgeIsReportedInsideTheDomain(double lo, double hi)
    {
        var model = new ChebyshevApproximation(x => x[0] - 0.2, [[lo, hi]], [4]);
        model.Build();
        double root = Assert.Single(model.Roots());
        Assert.Equal(0.2, root, 1e-15);
        Assert.Equal(0, model.Eval([root]), 1e-15);
    }

    [Theory]
    [InlineData(2e-15, 3e-15)]
    [InlineData(-3e-15, -2e-15)]
    public void IntegralOutsideANarrowDomainIsRejected(double lo, double hi)
    {
        var model = new ChebyshevApproximation(_ => 1, [[0, 1e-15]], [4]);
        model.Build();
        Assert.Throws<ArgumentException>(() => model.Integrate([(lo, hi)]));
    }

    [Fact]
    public void ReorderToTheSameOrderKeepsTheLargerRankLimit()
    {
        double[][] domain = [[-1, 1], [-1, 1]];
        var one = new ChebyshevTT(_ => 1, domain, [3, 3], maxRank: 1);
        one.Build(method: "svd");
        var product = new ChebyshevTT(x => x[0] * x[1], domain, [3, 3], maxRank: 1);
        product.Build(method: "svd");
        Assert.Equal(2, (one.Reorder([0, 1], maxRank: 2) + product).Eval([1, 1]), 1e-12);
    }
}
