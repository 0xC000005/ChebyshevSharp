namespace ChebyshevSharp.Tests;

/// <summary>Cases where a model reported success and gave a wrong answer. The answers are worked out by hand.</summary>
public class WrongAnswerTests
{
    private static double[][] Cube(int dim) => Enumerable.Range(0, dim).Select(_ => new[] { -1.0, 1.0 }).ToArray();

    [Fact]
    public void CrossBuildAgreesWithTheValuesItSampledOrWarns()
    {
        // Rank one: a product of Lagrange polynomials, 1 at the last grid point and 0 at the other 65.
        int[] n = [11, 2, 3];
        double[][] grid = ChebyshevTT.Nodes(Cube(3), n).NodesPerDim;
        double[] corner = grid.Select(axis => axis[^1]).ToArray();
        double Cardinal(double[] p) => grid.Select((axis, d) =>
            axis[..^1].Aggregate(1.0, (y, node) => y * (p[d] - node) / (axis[^1] - node))).Aggregate((a, b) => a * b);

        int recovered = 0;
        for (int seed = 0; seed < 300; seed++)
        {
            bool sawCorner = false;
            var tt = new ChebyshevTT(p =>
            {
                sawCorner |= p.SequenceEqual(corner);
                return Cardinal(p);
            }, Cube(3), n);
            tt.Build(seed);
            bool right = Math.Abs(tt.Eval(corner) - 1) < 1e-10;
            if (right) recovered++;
            Assert.True(right || !sawCorner || tt.BuildWarning != null, $"seed {seed}");
        }
        Assert.InRange(recovered, 290, 300);
    }

    [Fact]
    public void CrossBuildAtItsRankLimitReportsTheSampledValueItMissed()
    {
        // 1 at one corner and at the opposite one: rank two, so rank one cannot fit both.
        static double F(double[] x) => x.Min() > 0.9 || x.Max() < -0.9 ? 1 : 0;
        for (int seed = 0; seed < 50; seed++)
        {
            int seen = 0;
            var tt = new ChebyshevTT(p => { double y = F(p); seen += (int)y; return y; }, Cube(2), [9, 9], maxRank: 1);
            tt.Build(seed);
            Assert.True(seen < 2 || tt.BuildWarning != null, $"seed {seed}");
        }
    }

    [Fact]
    public void AutomaticNodeCountsDoNotDependOnTheOrderOfTheInputs()
    {
        static double T3(double x) => 4 * x * x * x - 3 * x;
        int[][] orders = (from a in Enumerable.Range(0, 4)
                          from b in Enumerable.Range(0, 4)
                          from c in Enumerable.Range(0, 4)
                          from d in Enumerable.Range(0, 4)
                          where new[] { a, b, c, d }.Distinct().Count() == 4
                          select new[] { a, b, c, d }).ToArray();
        Assert.Equal(24, orders.Length);
        foreach (int[] o in orders)
        {
            var model = new ChebyshevApproximation(
                p => T3(p[o[0]]) * T3(p[o[1]]) * (p[o[0]] - p[o[1]] - p[o[2]] + p[o[3]]),
                Cube(4), errorThreshold: 1e-8, maxN: 8);
            model.Build();
            // T3(1/2) = -1, so the value is (-1)(-1)(1/2 - 1/2 + 1/2 + 1/2) = 1.
            var point = new double[4];
            (point[o[0]], point[o[1]], point[o[2]], point[o[3]]) = (0.5, 0.5, -0.5, 0.5);
            Assert.Equal(1, model.Eval(point), 1e-7);
        }
    }

    [Fact]
    public void AutomaticCheckPointsStayInsideANarrowDomain()
    {
        const double low = 1, high = 1 + 8 * 2.220446049250313e-16;
        var model = new ChebyshevApproximation(p =>
        {
            Assert.All(p, x => Assert.True(low < x && x < high));
            return 1;
        }, Enumerable.Range(0, 4).Select(_ => new[] { low, high }).ToArray(), errorThreshold: 1e-8, maxN: 3);
        model.Build();
        Assert.Null(model.BuildWarning);

        // One number lies between the ends of the last axis. √5 - 2 of the way rounds to the lower end.
        const double end = 1 + 2 * 2.220446049250313e-16;
        var narrowest = new ChebyshevApproximation(p =>
        {
            Assert.True(low < p[2] && p[2] < end);
            return 1;
        }, [[-1, 1], [-1, 1], [low, end]], [null, null, 1], errorThreshold: 1e-8);
        narrowest.Build();
    }

    [Fact]
    public void AConstantNeedsNoExtraNodesBesideAOneNodeAxis()
    {
        var model = new ChebyshevApproximation(_ => 10, [[0, 1], [0, 1]], [1, null], errorThreshold: 1e-8, maxN: 12);
        model.Build();
        Assert.Equal([1, 3], model.NNodes);
        Assert.Null(model.BuildWarning);
        Assert.InRange(model.ErrorEstimate(), 0, 1e-13);
    }

    [Theory]
    [InlineData(1e-3)]
    [InlineData(1e-11)]
    public void RootsOnBothSidesOfAKnotAreKept(double w)
    {
        var narrow = new ChebyshevSpline(p => Math.Min(Math.Abs(p[0] / w) - 0.5, 0.5), Cube(1), [4], [[-w, 0, w]]);
        narrow.Build();
        var wide = new ChebyshevSpline(p => Math.Abs(p[0]) - w / 2, Cube(1), [4], [[0]]);
        wide.Build();
        foreach (var spline in new[] { narrow, wide })
        {
            double[] roots = spline.Roots();
            Assert.Equal(2, roots.Length);
            Assert.Equal(-0.5, roots[0] / w, 1e-4);
            Assert.Equal(0.5, roots[1] / w, 1e-4);
        }
    }

    [Fact]
    public void ACrossingJustBesideAKnotIsOneRoot()
    {
        // sin(pi x) is zero at 1, 2, ..., 20, and every one is a knot.
        double[] knots = Enumerable.Range(1, 20).Select(k => (double)k).ToArray();
        var spline = new ChebyshevSpline(p => Math.Sin(Math.PI * p[0]), [[0.5, 20.5]], [11], [knots]);
        spline.Build();
        double[] roots = spline.Roots();
        Assert.Equal(20, roots.Length);
        for (int i = 0; i < roots.Length; i++)
            Assert.Equal(knots[i], roots[i], 1e-8);
    }

    [Fact]
    public void AFlatCrossingAtAKnotIsNotLost()
    {
        // The pieces of x^3 differ from 0 at the knot by rounding only, and neither reports a root.
        var spline = new ChebyshevSpline(p => p[0] * p[0] * p[0], Cube(1), [15], [[0]]);
        spline.Build();
        Assert.Equal(0, Assert.Single(spline.Roots()), 1e-9);
    }

    [Fact]
    public void ARootAtAKnotIsReportedOnce()
    {
        // With few nodes the two pieces miss zero at the knot by different small amounts.
        for (int n = 9; n <= 20; n++)
            foreach (int sign in new[] { -1, 1 })
            {
                var spline = new ChebyshevSpline(p => sign * (Math.Exp(p[0]) - 1), Cube(1), [n], [[0]]);
                spline.Build();
                Assert.Equal(0, Assert.Single(spline.Roots()), 1e-9);
            }
    }

    [Fact]
    public void ReorderWarnsWhenTheRankLimitDropsALargePart()
    {
        var tt = new ChebyshevTT(p => (1 + 0.7 * p[0] * p[1]) * (1 + 0.5 * p[2] * p[3]), Cube(4), [4, 4, 4, 4], maxRank: 2);
        tt.Build();
        double[] ones = [1, 1, 1, 1];
        Assert.Equal(2.55, tt.Eval(ones), 1e-10);

        // Splitting both pairs needs rank 2 * 2 in the middle.
        var capped = tt.Reorder([0, 2, 1, 3]);
        Assert.True(Math.Abs(capped.Eval(ones) - 2.55) > 0.1);
        Assert.Contains("maxRank=2", capped.BuildWarning);

        foreach (var exact in new[] { tt.Reorder([0, 2, 1, 3], maxRank: 4), tt.Reorder([1, 0, 2, 3]) })
        {
            Assert.Equal(2.55, exact.Eval(ones), 1e-10);
            Assert.Null(exact.BuildWarning);
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(5)]
    public void AutoOrderCountsEveryCall(int trials)
    {
        int calls = 0;
        var tt = ChebyshevTT.WithAutoOrder(p =>
        {
            calls++;
            return Math.Exp(p[0] * p[2]) + Math.Sin(p[1] * p[3]);
        }, Cube(4), [6, 6, 6, 6], nTrials: trials);
        Assert.Equal(calls, tt.TotalBuildEvals);
    }

    [Fact]
    public void SplinesWithADifferentShortPieceCannotBeAdded()
    {
        // The ends differ by 1e-15, which is half of the first piece.
        var zero = new ChebyshevSpline(_ => 0, [[0, 1]], [3], [[2e-15]]);
        var ramp = new ChebyshevSpline(p => p[0], [[1e-15, 1]], [3], [[2e-15]]);
        zero.Build();
        ramp.Build();
        Assert.Throws<ArgumentException>(() => zero + ramp);
        Assert.Throws<ArgumentException>(() => ramp + zero);
        Assert.Throws<ArgumentException>(() => zero - ramp);

        // A rounding difference that is small for every piece is still fine.
        var left = new ChebyshevSpline(p => p[0], [[0, 0.3]], [3], [[0.1]]);
        var right = new ChebyshevSpline(p => p[0], [[0, 0.1 + 0.2]], [3], [[0.1]]);
        left.Build();
        right.Build();
        Assert.Equal(0.4, (left + right).Eval([0.2]), 1e-14);
    }

    [Fact]
    public void ANarrowIntegralKeepsItsDigits()
    {
        double[][] wide = [[0, 1e12]];
        var dense = new ChebyshevApproximation(_ => 1, wide, [6]);
        var spline = new ChebyshevSpline(_ => 1, wide, [6], [[5e11]]);
        var tt = new ChebyshevTT(_ => 1, [wide[0], wide[0]], [6, 6]);
        var slider = new ChebyshevSlider(_ => 1, [wide[0], wide[0]], [6, 6], [[0], [1]], [0, 0]);
        dense.Build();
        spline.Build();
        slider.Build();
        tt.Build();
        Assert.Equal(1, dense.Integrate([(0, 1)]), 1e-13);
        Assert.Equal(1, spline.Integrate([(0, 1)]), 1e-13);
        Assert.Equal(1, slider.Integrate([(0, 1), (0, 1)]), 1e-13);
        Assert.Equal(1, tt.Integrate([(0, 1), (0, 1)]), 1e-13);

        // The integral of x³ from a to a + h is h (a³ + 3a²h/2 + ah² + h³/4).
        const double a = 0.5, h = 1.0 / (1 << 30);
        var cubic = new ChebyshevApproximation(p => p[0] * p[0] * p[0], Cube(1), [6]);
        cubic.Build();
        double exact = a * a * a + 1.5 * a * a * h + a * h * h + h * h * h / 4;
        Assert.Equal(exact, cubic.Integrate([(a, a + h)]) / h, 1e-14);
    }

    [Fact]
    public void AFailedDeferredBuildLeavesTheModelUnbuilt()
    {
        // The three nodes cannot be distinct: there is no number between the ends.
        var model = new ChebyshevApproximation(p => p[0], [[1, Math.BitIncrement(1.0)]], [3], deferBuild: true);
        Assert.Throws<ArgumentException>(() => model.SetOriginalFunctionValues([1, 2, 3]));
        Assert.False(model.Built);
        Assert.NotNull(model.Function);
        Assert.Equal("function", model.GetConstructorType());
        Assert.Throws<InvalidOperationException>(() => model.Eval([1]));
    }

    [Fact]
    public void ASliderWithOneGroupKeepsSmallValuesBesideALargePivot()
    {
        var slider = new ChebyshevSlider(p => 1 + 1e16 * p[0] * p[0], Cube(1), [3], [[0]], [1]);
        slider.Build();
        Assert.Equal(1, slider.Eval([0]), 1e-15);
    }
}
