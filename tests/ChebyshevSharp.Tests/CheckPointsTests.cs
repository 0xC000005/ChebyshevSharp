using ChebyshevSharp.Internal;

namespace ChebyshevSharp.Tests;

/// <summary>Points that a build must fit. Expected values come from formulas.</summary>
public class CheckPointsTests
{
    /// <summary>Chebyshev node <paramref name="i"/> of 17 on [lo, hi], in descending order.</summary>
    private static double Node(int i, double lo = -1, double hi = 1) =>
        (lo + hi) / 2 + (hi - lo) / 2 * Math.Cos((2 * i + 1) * Math.PI / 34);

    /// <summary>A smooth function plus a peak of height 5 that covers very few grid nodes.</summary>
    private static Func<double[], double> PeakAt(double[] centre, double width = 200) => x =>
        Math.Exp(-0.3 * x.Sum()) + 5 * Math.Exp(-width * x.Zip(centre, (a, b) => (a - b) * (a - b)).Sum());

    private static double[][] Cube(int dimensions) =>
        Enumerable.Range(0, dimensions).Select(_ => new[] { -1.0, 1.0 }).ToArray();

    private static int[] Nodes17(int dimensions) => Enumerable.Repeat(17, dimensions).ToArray();

    private static Func<double[,], double[]> Batch(Func<double[], double> f, List<double[][]> calls) => points =>
    {
        var rows = Enumerable.Range(0, points.GetLength(0)).Select(i => SampledFunction.Row(points, i)).ToArray();
        calls.Add(rows);
        // A function may overwrite its input.
        Array.Clear(points);
        return rows.Select(f).ToArray();
    };

    // A different node in each dimension, so a wrong order would look elsewhere.
    private static readonly double[] Centre = [Node(4), Node(7), Node(11), Node(2), Node(14)];

    [Fact]
    public void TensorTrainFitsANamedPeakThatRandomSamplesMiss()
    {
        var f = PeakAt(Centre);
        var model = new ChebyshevTT(f, Cube(5), Nodes17(5), tolerance: 1e-5);
        model.Build();
        Assert.Null(model.BuildWarning);
        Assert.InRange(Math.Abs(model.Eval(Centre) - f(Centre)), 4.9, 5.1);

        // The second point has the same nearest node, so it adds no comparison point.
        double[] close = [.. Centre[..4], Centre[4] + 1e-9];
        model.Build(checkPoints: [Centre, close]);
        Assert.Null(model.BuildWarning);
        Assert.Equal(f(Centre), model.Eval(Centre), 1e-4);
        Assert.Equal(33, model.CrossDiagnostics!.SelectionCount);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ReorderedTensorTrainTakesPointsInTheCallersOrder(bool batch)
    {
        double[][] domain = [[0, 1], [2, 5], [-1, 0], [5, 7]];
        int[] nodes = [4, 7, 11, 2];
        double[] centre = nodes.Select((n, d) => Node(n, domain[d][0], domain[d][1])).ToArray();
        // The pairs (0, 2) and (1, 3) interact, so the search moves them together.
        double F(double[] x) => Math.Exp(x[0] * x[2]) + Math.Exp(x[1] * x[3] / 10)
            + 5 * Math.Exp(-800 * x.Select((v, d) => Math.Pow((v - centre[d]) / (domain[d][1] - domain[d][0]), 2)).Sum());

        var calls = new List<double[][]>();
        ChebyshevTT Fit(double[][]? points) => batch
            ? ChebyshevTT.WithAutoOrder(Batch(F, calls), domain, Nodes17(4), tolerance: 1e-5, checkPoints: points)
            : ChebyshevTT.WithAutoOrder(F, domain, Nodes17(4), tolerance: 1e-5, checkPoints: points);

        var missed = Fit(null);
        Assert.Null(missed.BuildWarning);
        Assert.InRange(Math.Abs(missed.Eval(centre) - F(centre)), 4.5, 5.5);

        calls.Clear();
        var model = Fit([centre]);
        Assert.NotEqual([0, 1, 2, 3], model.DimOrder);
        Assert.Null(model.BuildWarning);
        Assert.Equal(F(centre), model.Eval(centre), 1e-4);
        if (batch) Assert.Equal(centre, Assert.Single(calls[0]));

        // A later build of the reordered model still takes the caller's order.
        model.Build(checkPoints: [centre]);
        Assert.Equal(F(centre), model.Eval(centre), 1e-4);
    }

    [Theory]
    [InlineData("cross")]
    [InlineData("svd")]
    public void WarnsWhenTheModelIsWrongBetweenNodes(string method)
    {
        double middle = (Node(4) + Node(5)) / 2;
        double[] centre = [middle, middle, middle];
        var f = PeakAt(centre);
        var calls = new List<double[][]>();
        double[][] points = [[0.1, 0.2, 0.3], [.. centre]];
        var model = new ChebyshevTT(Batch(f, calls), Cube(3), Nodes17(3), tolerance: 1e-5);
        model.Build(method: method, checkPoints: points);

        Assert.InRange(Math.Abs(model.Eval(centre) - f(centre)), 1, 6);
        Assert.StartsWith("The model meets tolerance 1.00e-005 on average over its nodes but is off by ", model.BuildWarning);
        Assert.Contains($"at check point {SampledFunction.Describe(centre)}. ", model.BuildWarning);
        Assert.EndsWith("Use more nodes or a smaller tolerance.", model.BuildWarning);

        // One call for both points, which stay as they were.
        Assert.Equal([[0.1, 0.2, 0.3], centre], calls[0]);
        Assert.Equal([[0.1, 0.2, 0.3], centre], points);
        Assert.Equal(calls.Sum(call => call.Length), model.TotalBuildEvals);

        // The next build starts clean.
        model.Build(method: method, checkPoints: []);
        Assert.Null(model.BuildWarning);
        Assert.DoesNotContain(calls, call => call.Length == 0);
    }

    [Theory]
    [InlineData(1e-200)]
    [InlineData(1)]
    [InlineData(1e160)]
    public void RoundingErrorAtAZeroGivesNoWarning(double scale)
    {
        // The function is zero at the point and has size 1 elsewhere, times the scale.
        var model = new ChebyshevTT(x => scale * (x[0] * x[1] + x[2]), Cube(3), [5, 5, 5]);
        model.Build(checkPoints: [[0.3, 0.5, -0.15]]);
        Assert.Null(model.BuildWarning);
    }

    [Fact]
    public void RootMeanSquareIsTheOneOfTheGridValues()
    {
        // The mean of T1² over the nodes is 1/2, and in (x + 2y)² the cross term averages to zero.
        var values = new TensorTrainKernel.TtCore[] { new(1, 3, 2), new(2, 4, 1) };
        for (int i = 0; i < 3; i++)
            (values[0][0, i, 0], values[0][0, i, 1]) = (Math.Cos((i + 0.5) * Math.PI / 3), 1);
        for (int j = 0; j < 4; j++)
            (values[1][0, j, 0], values[1][1, j, 0]) = (1, 2 * Math.Cos((j + 0.5) * Math.PI / 4));
        Assert.Equal(Math.Sqrt(2.5), TensorTrainKernel.RootMeanSquare(values), 12);
    }

    [Fact]
    public void BadPointsKeepTheOldTensorTrain()
    {
        // The function fails only beyond the last node, 0.933.
        var model = new ChebyshevTT(x => x[0] > 0.98 ? double.NaN : x[0] + x[1] * x[2],
            [[0, 1], [2, 5], [-4, -1]], [3, 3, 3]);
        model.Build();
        var outside = Assert.Throws<ArgumentOutOfRangeException>(() => model.Build(checkPoints: [[0.5, 3, -2], [0.5, 1, -2]]));
        Assert.Contains("checkPoints[1]", outside.Message);
        Assert.Throws<ArgumentException>(() => model.Build(checkPoints: [[0.5, 3]]));
        Assert.Throws<ArgumentException>(() => model.Build(checkPoints: [[0.99, 3, -2]]));
        Assert.Equal(0.5 - 6, model.Eval([0.5, 3, -2]), 11);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AutomaticGridGrowsUntilItFitsTheNamedPoint(bool batch)
    {
        static double F(double[] x) => Math.Exp(-0.3 * x[0]) + 5 * Math.Exp(-5000 * (x[0] - 0.44) * (x[0] - 0.44));
        double peak = Math.Exp(-0.3 * 0.44) + 5;
        var calls = new List<double[][]>();
        ChebyshevApproximation Model(int maxN) => batch
            ? new(Batch(F, calls), Cube(1), errorThreshold: 1e-5, maxN: maxN)
            : new(F, Cube(1), errorThreshold: 1e-5, maxN: maxN);

        var missed = Model(64);
        missed.Build();
        Assert.Null(missed.BuildWarning);
        Assert.InRange(Math.Abs(missed.Eval([0.44]) - peak), 4.9, 5.1);

        calls.Clear();
        var model = Model(1024);
        model.Build([[0.1], [0.44]]);
        Assert.Null(model.BuildWarning);
        Assert.Equal(peak, model.Eval([0.44]), 1e-5);
        if (batch)
        {
            // The named points are one call for the whole build.
            Assert.Equal([[0.1], [0.44]], calls[0]);
            Assert.DoesNotContain(calls.Skip(1), call => call.Any(x => x[0] == 0.44));
            Assert.Equal(calls.Sum(call => call.Length), model.NEvaluations);
        }

        // Too narrow for 64 nodes.
        missed.Build([[0.44]]);
        Assert.Contains("maxN=64", missed.BuildWarning);
        Assert.Equal([64], missed.NNodes);
    }

    [Fact]
    public void NamedPointGrowsTheSmallestAutomaticAxis()
    {
        static double F(double[] x) =>
            x[1] * x[2] + 5 * Math.Exp(-100 * (Math.Pow(x[0] - 0.44, 2) + Math.Pow(x[2] + 0.31, 2)));
        double[] point = [0.44, 0.2, -0.31];
        var model = new ChebyshevApproximation(F, Cube(3), [null, 3, null], errorThreshold: 1e-3);
        model.Build();
        Assert.Null(model.BuildWarning);
        Assert.InRange(Math.Abs(model.Eval(point) - F(point)), 4.5, 5.5);

        model.Build([point]);
        Assert.Null(model.BuildWarning);
        Assert.Equal(F(point), model.Eval(point), 1e-3);
        Assert.Equal(3, model.NNodes[1]);
        Assert.Equal(model.NNodes[0], model.NNodes[2]);
    }

    [Fact]
    public void FixedGridRejectsNamedPoints()
    {
        var model = new ChebyshevApproximation(x => x[0], Cube(1), [4]);
        Assert.Contains("automatic", Assert.Throws<ArgumentException>(() => model.Build([[0.5]])).Message);
        model.Build([]);
        Assert.Equal(0.5, model.Eval([0.5]), 12);

        var automatic = new ChebyshevApproximation(x => x[0], Cube(1), errorThreshold: 1e-6);
        Assert.Throws<ArgumentOutOfRangeException>(() => automatic.Build([[1.5]]));
        Assert.Throws<ArgumentException>(() => automatic.Build([[0.5, 0.5]]));
        Assert.False(automatic.Built);
    }
}
