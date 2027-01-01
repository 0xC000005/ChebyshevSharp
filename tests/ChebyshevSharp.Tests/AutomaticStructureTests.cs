namespace ChebyshevSharp.Tests;

public class AutomaticStructureTests
{
    private static double[][] Box(int n) => Enumerable.Range(0, n).Select(_ => new double[] { -1, 1 }).ToArray();

    private static int[] Nines(int n) => Enumerable.Repeat(9, n).ToArray();

    private static double LargestError(ChebyshevTT tt, Func<double[], double> f)
    {
        var random = new Random(3);
        return Enumerable.Range(0, 200)
            .Select(_ => Enumerable.Range(0, tt.NumDimensions).Select(_ => 2 * random.NextDouble() - 1).ToArray())
            .Max(p => Math.Abs(tt.Eval(p) - f(p)));
    }

    [Fact]
    public void OrderingPrefersAccuracyToSize()
    {
        static double F(double[] x) => Math.Exp(x[0] * x[1] + x[0] * x[2] * x[3]);
        var tt = ChebyshevTT.WithAutoOrder(F, 4, Box(4), Nines(4));
        Assert.Null(tt.BuildWarning);
        Assert.True(LargestError(tt, F) < 1e-4);
    }

    [Theory]
    [InlineData(0, 3, 1, 5, 2, 4)]
    [InlineData(3, 2, 0, 5, 4, 1)]
    [InlineData(4, 5, 1, 2, 0, 3)]
    public void OrderingFindsAnOrderThatFitsTheRankCap(params int[] chain)
    {
        int calls = 0;
        double F(double[] x)
        {
            calls++;
            return Math.Exp(0.5 * chain.Zip(chain.Skip(1), (a, b) => x[a] * x[b]).Sum());
        }
        var given = new ChebyshevTT(F, 6, Box(6), Nines(6));
        given.Build(false);
        Assert.NotNull(given.BuildWarning);

        calls = 0;
        var tt = ChebyshevTT.WithAutoOrder(F, 6, Box(6), Nines(6));
        Assert.True(calls < 20_000, $"{calls} calls");
        Assert.Null(tt.BuildWarning);
        Assert.True(LargestError(tt, F) < 1e-4);
    }

    [Fact]
    public void OrderingKeepsTheBetterFitWhenNoOrderWorks()
    {
        static double F(double[] x) => 1 / (1.01 + Math.Sin(9 * x.Sum()));
        var given = new ChebyshevTT(F, 4, Box(4), Nines(4), maxRank: 2);
        given.Build(false);
        var tt = ChebyshevTT.WithAutoOrder(F, 4, Box(4), Nines(4), maxRank: 2);
        Assert.NotNull(tt.BuildWarning);
        Assert.True(tt.CrossDiagnostics!.SelectionError <= given.CrossDiagnostics!.SelectionError);
    }

    public static TheoryData<Func<double[], double>, double[][], double[][]> Kinks => new()
    {
        { x => Math.Abs(x[0] - 0.3) + Math.Sin(x[0]), [[-1, 1]], [[0.3]] },
        { x => Math.Max(x[0] - 103.3, 0) * (1 + x[1]), [[50, 150], [0.1, 0.4]], [[103.3], []] },
        { x => Math.Abs(x[0] - 0.1) + Math.Abs(x[0] - 0.13), [[-1, 1]], [[0.1, 0.13]] },
        { x => (x[0] > 0.37 ? 1 : 0) + x[0], [[0, 1]], [[0.37]] },
        // Invisible on the line through the midpoint.
        { x => Math.Abs(x[0] - 0.3) * x[1], [[-1, 1], [-1, 1]], [[0.3], []] },
        // A weak kink on a curved background.
        { x => 0.1 * Math.Abs(x[0] - 0.3) + Math.Exp(x[0]), [[-1, 1]], [[0.3]] },
    };

    [Theory]
    [MemberData(nameof(Kinks))]
    public void KnotsLandOnTheKinks(Func<double[], double> f, double[][] domain, double[][] knots)
    {
        int n = domain.Length;
        var spline = ChebyshevSpline.AutoKnots((x, _) => f(x), n, domain, Enumerable.Repeat(12, n).ToArray());
        for (int d = 0; d < n; d++)
        {
            Assert.Equal(knots[d].Length, spline.Knots[d].Length);
            for (int k = 0; k < knots[d].Length; k++)
                Assert.Equal(knots[d][k], spline.Knots[d][k], Math.Abs(knots[d][k]) * 1e-11);
        }
        var random = new Random(0);
        for (int i = 0; i < 200; i++)
        {
            double[] point = domain.Select(b => b[0] + (b[1] - b[0]) * random.NextDouble()).ToArray();
            Assert.Equal(f(point), spline.Eval(point, new int[n]), 1e-9);
        }
    }

    [Fact]
    public void NeighbouringKinksStayApart()
    {
        double[] centres = [-0.1, 0.05, 0.2];
        var spline = ChebyshevSpline.AutoKnots(
            (x, _) => centres.Sum(c => Math.Log(Math.Cosh(40 * (x[0] - c)))), 1, [[-1, 1]], [10]);
        Assert.Equal(3, spline.Knots[0].Length);
        for (int i = 0; i < 3; i++) Assert.Equal(centres[i], spline.Knots[0][i], 1e-3);
    }

    [Fact]
    public void LinesEdgesAndMovingKinksGetNoKnots()
    {
        var random = new Random(0);
        foreach (double lo in Enumerable.Repeat(new[] { 0.0, 100, -3 }, 20).SelectMany(x => x))
        {
            double a = 2 * random.NextDouble() - 1, b = 2 * random.NextDouble() - 1;
            var line = ChebyshevSpline.AutoKnots((x, _) => a * (x[0] - lo) + b, 1, [[lo, lo + 1]], [4]);
            Assert.Empty(line.Knots[0]);
        }
        var steep = ChebyshevSpline.AutoKnots((x, _) => Math.Exp(20 * x[0]), 1, [[0, 1]], [10]);
        Assert.Empty(steep.Knots[0]);

        int calls = 0;
        var moving = ChebyshevSpline.AutoKnots((x, _) =>
        {
            calls++;
            return Math.Max(x[0] + x[1], 0);
        }, 2, [[-1, 1], [-1, 1]], [10, 10]);
        Assert.Empty(moving.Knots[0]);
        Assert.Empty(moving.Knots[1]);
        Assert.True(calls < 6_000, $"{calls} calls");
    }
}
