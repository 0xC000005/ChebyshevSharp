namespace ChebyshevSharp.Tests;

/// <summary>Functions that take many points per call. Expected values come from formulas.</summary>
public class BatchFunctionTests
{
    // Every axis has another range and another role, so swapped columns give wrong values.
    private static readonly double[][] Domain = [[0, 1], [2, 5], [-4, -1]];
    private static readonly double[] Point = [0.3, 4.1, -2.2];

    private static double Cubic(double x, double y, double z) => x * x * y + 3 * y * z - z * z * z;
    private static readonly double CubicValue = 0.09 * 4.1 - 3 * 4.1 * 2.2 + 2.2 * 2.2 * 2.2;

    /// <summary>
    /// Keeps the points of every call. It overwrites its input and returns the same array when
    /// it can, as a function that avoids allocations may do.
    /// </summary>
    private sealed class Recorder(Func<double[], double> formula)
    {
        private double[] _buffer = [];
        public List<double[][]> Calls { get; } = [];
        public int[] Sizes => Calls.Select(call => call.Length).ToArray();

        public double[] Evaluate(double[,] points)
        {
            int count = points.GetLength(0), dims = points.GetLength(1);
            var rows = Enumerable.Range(0, count)
                .Select(i => Enumerable.Range(0, dims).Select(d => points[i, d]).ToArray()).ToArray();
            Calls.Add(rows);
            Array.Clear(points);
            if (_buffer.Length != count) _buffer = new double[count];
            for (int i = 0; i < count; i++) _buffer[i] = formula(rows[i]);
            return _buffer;
        }
    }

    /// <summary>Keeps every report.</summary>
    private sealed class Reports : IProgress<int>
    {
        public List<int> Values { get; } = [];
        public void Report(int value) => Values.Add(value);
    }

    [Fact]
    public void DenseGridIsOneCall()
    {
        var f = new Recorder(p => Cubic(p[0], p[1], p[2]));
        var progress = new Reports();
        var model = new ChebyshevApproximation(f.Evaluate, Domain, [3, 4, 5], progress: progress);
        model.Build();
        Assert.Equal([60], f.Sizes);
        Assert.Equal([60], progress.Values);
        Assert.Equal(60, model.NEvaluations);
        Assert.Null(model.Function);
        Assert.Equal(CubicValue, model.Eval(Point), 11);
        Assert.Equal(0.09 - 3 * 2.2, model.Eval(Point, [0, 1, 0]), 11);
    }

    [Fact]
    public void AutomaticCountsSendOneCallPerGrid()
    {
        var f = new Recorder(p => Math.Exp(p[0]) * Math.Sin(p[1]) + p[2]);
        var progress = new Reports();
        var model = new ChebyshevApproximation(f.Evaluate, Domain, errorThreshold: 1e-8, progress: progress);
        model.Build();
        Assert.Null(model.BuildWarning);
        Assert.Equal(model.NEvaluations, f.Sizes.Sum());
        Assert.Equal(model.NEvaluations, progress.Values[^1]);
        Assert.InRange(f.Calls.Count, 2, 30);
        Assert.Equal(Math.Exp(0.3) * Math.Sin(4.1) - 2.2, model.Eval(Point), 7);
    }

    [Fact]
    public void SplineMakesOneCallPerPiece()
    {
        static double Kinked(double[] p) => Math.Abs(p[1] - 3) * p[0] + p[2];
        const double expected = 1.1 * 0.3 - 2.2;
        double[][] knots = [[], [3], []];

        var f = new Recorder(Kinked);
        var progress = new Reports();
        var nested = new ChebyshevSpline(f.Evaluate, Domain, new int[][] { [3], [3, 4], [3] }, knots, progress: progress);
        Assert.Equal(63 * 3, nested.GetEvaluationPoints().Length);
        Assert.Empty(f.Calls);
        nested.Build();
        Assert.Equal([27, 36], f.Sizes);
        Assert.Equal([27, 63], progress.Values);
        Assert.Equal(expected, nested.Eval(Point), 11);

        ChebyshevSpline[] others =
        [
            new(new Recorder(Kinked).Evaluate, Domain, new[] { 3, 4, 5 }, knots),
            new(new Recorder(Kinked).Evaluate, Domain, knots: knots, errorThreshold: 1e-8),
            ChebyshevSpline.WithSpecialPoints(new Recorder(Kinked).Evaluate, Domain, knots, nNodes: [3, 4, 5]),
        ];
        foreach (var spline in others)
        {
            spline.Build();
            Assert.Equal(expected, spline.Eval(Point), 11);
        }
    }

    [Fact]
    public void AutoKnotsFindsTheKink()
    {
        var f = new Recorder(p => Math.Abs(p[0] - 0.37) + p[1] * p[1]);
        var model = ChebyshevSpline.AutoKnots(f.Evaluate, [[0, 1], [2, 5]], [4, 4]);
        Assert.Equal(0.37, Assert.Single(model.Knots[0]), 6);
        Assert.Empty(model.Knots[1]);
        Assert.Equal(0.53 + 9, model.Eval([0.9, 3]), 6);

        // Five scan lines per input, then short calls around the kink, then the two pieces.
        Assert.Equal(10, f.Sizes.Count(size => size == 200));
        Assert.Equal([16, 16], f.Sizes[^2..]);
        Assert.All(f.Sizes[..^2], size => Assert.True(size is 200 or 9));
    }

    [Fact]
    public void SliderMakesOneCallPerSlide()
    {
        var f = new Recorder(p => p[0] * p[2] * p[2] + 7 * p[1]);
        var progress = new Reports();
        var model = new ChebyshevSlider(
            f.Evaluate, Domain, [3, 4, 5], [[2, 0], [1]], [0.5, 3, -2], progress: progress);
        model.Build();
        Assert.Equal([1, 15, 4], f.Sizes);
        Assert.Equal([15, 19], progress.Values);
        Assert.Equal(0.3 * 2.2 * 2.2 + 7 * 4.1, model.Eval(Point), 11);
    }

    [Theory]
    [InlineData("cross")]
    [InlineData("svd")]
    public void TensorTrainNeverSendsAPointTwice(string method)
    {
        var f = new Recorder(p => Cubic(p[0], p[1], p[2]));
        var model = new ChebyshevTT(f.Evaluate, Domain, [5, 6, 7]);
        model.Build(method: method);
        Assert.Equal(CubicValue, model.Eval(Point), 9);

        var sent = f.Calls.SelectMany(call => call).Select(p => (p[0], p[1], p[2])).ToList();
        Assert.Equal(sent.Count, sent.Distinct().Count());
        Assert.Equal(sent.Count, model.TotalBuildEvals);
        Assert.DoesNotContain(0, f.Sizes);
        if (method == "svd") Assert.Equal([210], f.Sizes);
        else Assert.True(f.Calls.Count < sent.Count / 5);
    }

    [Fact]
    public void AutoOrderSendsColumnsInTheCallersOrder()
    {
        double[][] domain = [[0, 1], [2, 5], [-1, 0], [5, 7]];
        var f = new Recorder(p => Math.Exp(p[0] * p[2]) + Math.Exp(p[1] * p[3] / 10));
        var model = ChebyshevTT.WithAutoOrder(f.Evaluate, domain, [9, 9, 9, 9]);
        Assert.NotEqual([0, 1, 2, 3], model.DimOrder);
        Assert.All(f.Calls.SelectMany(call => call), p =>
        {
            for (int d = 0; d < 4; d++) Assert.InRange(p[d], domain[d][0], domain[d][1]);
        });
        double expected = Math.Exp(-0.18) + Math.Exp(4.1 * 5.5 / 10);
        Assert.Equal(expected, model.Eval([0.3, 4.1, -0.6, 5.5]), 4);

        // A later build still gives the function its own order.
        model.Build(method: "svd");
        Assert.Equal(expected, model.Eval([0.3, 4.1, -0.6, 5.5]), 4);
    }

    [Fact]
    public void ResultMustHoldOneValuePerRow()
    {
        foreach (double[]? wrong in new[] { null, [], new double[59], new double[180] })
        {
            var model = new ChebyshevApproximation((double[,] _) => wrong!, Domain, [3, 4, 5]);
            var error = Assert.Throws<ArgumentException>(model.Build);
            Assert.Contains($"60 expected, {wrong?.Length.ToString() ?? "null"} returned", error.Message);
            Assert.False(model.Built);
        }
    }

    [Fact]
    public void NonFiniteValueNamesItsPoint()
    {
        // The second and third inputs of the first slide stay at the pivot.
        var model = new ChebyshevSlider(
            x => Enumerable.Range(0, x.GetLength(0)).Select(i => x[i, 0] > 0.6 ? double.NaN : 1).ToArray(),
            Domain, [2, 3, 3], [[0], [1], [2]], [0.5, 3, -2]);
        var error = Assert.Throws<ArgumentException>(model.Build);
        Assert.Matches(@"non-finite value \(NaN\) at \[0\.85\d+, 3, -2\]", error.Message);
    }

    [Fact]
    public void ExistingFunctionsStillTakeOnePoint()
    {
        static double Method(double[] p) => p[0];
        ChebyshevTT[] models =
        [
            new(x => x[0], Domain, [3, 3, 3]),
            new(_ => 0.3, Domain, [3, 3, 3]),
            new(x => { double y = x[0]; return y; }, Domain, [3, 3, 3]),
            new(Method, Domain, [3, 3, 3]),
            new(x => Enumerable.Range(0, x.GetLength(0)).Select(i => x[i, 0]).ToArray(), Domain, [3, 3, 3]),
        ];
        foreach (var model in models)
        {
            model.Build();
            Assert.Equal(0.3, model.Eval(Point), 11);
        }
    }
}
