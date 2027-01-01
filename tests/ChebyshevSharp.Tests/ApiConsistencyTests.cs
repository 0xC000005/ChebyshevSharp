namespace ChebyshevSharp.Tests;

public sealed class ApiConsistencyTests : IDisposable
{
    private readonly string _path = Path.GetTempFileName();
    public void Dispose() => File.Delete(_path);

    private static double F(double[] x, object? _) => Math.Exp(x[0]) + x[1] * x[1];
    private static readonly double[][] Square = [[-1, 1], [0, 2]];

    private sealed class Reports(Action<int> report) : IProgress<int>
    {
        public void Report(int value) => report(value);
    }

    [Theory]
    [InlineData(null)]
    [InlineData(3)]
    public void CallersSeeTheirOwnException(int? nWorkers)
    {
        var function = new ChebyshevApproximation(
            (_, _) => throw new KeyNotFoundException("mine"), 2, Square, [4, 5], nWorkers: nWorkers);
        Assert.Equal("mine", Assert.Throws<KeyNotFoundException>(() => function.Build(false)).Message);

        var progress = new ChebyshevApproximation(F, 2, Square, [4, 5], nWorkers: nWorkers,
            progress: new Reports(_ => throw new OperationCanceledException("stop")));
        Assert.Equal("stop", Assert.Throws<OperationCanceledException>(() => progress.Build(false)).Message);
    }

    public static TheoryData<string, string> BadFiles
    {
        get
        {
            var data = new TheoryData<string, string>();
            foreach (string kind in new[] { "dense", "spline", "slider", "tt" })
                foreach (string content in new[] { "", "{", "not json", "null", "{}", "[]", "{\"NNodes\":null}", "dense", "spline", "slider", "tt" })
                    if (content != kind) data.Add(kind, content);
            return data;
        }
    }

    [Theory]
    [MemberData(nameof(BadFiles))]
    public void EveryBadFileRaisesInvalidDataException(string kind, string content)
    {
        switch (content)
        {
            case "dense":
                var dense = new ChebyshevApproximation(F, 2, Square, [4, 5]);
                dense.Build(false);
                dense.Save(_path);
                break;
            case "spline":
                var spline = new ChebyshevSpline(F, 2, Square, [4, 5], [[], []]);
                spline.Build(false);
                spline.Save(_path);
                break;
            case "slider":
                var slider = new ChebyshevSlider(F, 2, Square, [4, 5], [[0], [1]], [0, 1]);
                slider.Build(false);
                slider.Save(_path);
                break;
            case "tt":
                var tt = new ChebyshevTT(x => F(x, null), 2, Square, [4, 5]);
                tt.Build(false);
                tt.Save(_path);
                break;
            default:
                File.WriteAllText(_path, content);
                break;
        }

        Assert.Throws<InvalidDataException>(() => kind switch
        {
            "dense" => (object)ChebyshevApproximation.Load(_path),
            "spline" => ChebyshevSpline.Load(_path),
            "slider" => ChebyshevSlider.Load(_path),
            _ => ChebyshevTT.Load(_path),
        });
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void UnbuiltSplineListsItsEvaluationPoints(bool nested)
    {
        ChebyshevSpline Create() => nested
            ? new(F, 2, Square, nNodesNested: [[4, 3], [5]], knots: [[0.3], []])
            : new(F, 2, Square, [4, 5], [[0.3], []]);
        var built = Create();
        built.Build(false);
        var deferred = Create();

        Assert.Equal(nested ? 35 : 40, deferred.GetNumEvaluationPoints());
        double[] points = deferred.GetEvaluationPoints();
        Assert.Equal(built.GetEvaluationPoints(), points);

        deferred.SetOriginalFunctionValues(points.Chunk(2).Select(x => F(x, null)).ToArray());
        Assert.Equal(built.Eval([0.1, 0.7], [1, 0]), deferred.Eval([0.1, 0.7], [1, 0]));
        Assert.Equal(built.Eval([0.9, 1.4], [0, 0]), deferred.Eval([0.9, 1.4], [0, 0]));
    }

    [Fact]
    public void UnbuiltAutomaticSplineHasNoPointCount()
    {
        var spline = new ChebyshevSpline(F, 2, Square, [null, 5], [[0.3], []], errorThreshold: 1e-6);
        Assert.Throws<InvalidOperationException>(() => spline.GetNumEvaluationPoints());
        Assert.Throws<InvalidOperationException>(() => spline.GetEvaluationPoints());
    }

    [Fact]
    public void BuildDoesNotReplaceSuppliedValues()
    {
        var dense = new ChebyshevApproximation(F, 2, Square, [2, 2]);
        dense.SetOriginalFunctionValues([7, 7, 7, 7]);
        Assert.Throws<InvalidOperationException>(() => dense.Build(false));
        Assert.Equal(7, dense.Eval([0.1, 0.7]), 1e-14);

        var spline = new ChebyshevSpline(F, 2, Square, [2, 2], [[], []]);
        spline.SetOriginalFunctionValues([7, 7, 7, 7]);
        Assert.Throws<InvalidOperationException>(() => spline.Build(false));
        Assert.Equal(7, spline.Eval([0.1, 0.7], [0, 0]), 1e-14);
    }

    [Theory]
    [InlineData("dense", null)]
    [InlineData("auto dense", null)]
    [InlineData("auto dense", 3)]
    [InlineData("spline", null)]
    [InlineData("auto spline", null)]
    [InlineData("auto spline", 3)]
    [InlineData("auto knots", null)]
    [InlineData("auto knots", 3)]
    [InlineData("slider", null)]
    public void ProgressCountsEveryEvaluationOnce(string kind, int? nWorkers)
    {
        int calls = 0;
        double G(double[] x, object? _)
        {
            Interlocked.Increment(ref calls);
            return Math.Exp(x[0] * x[1]) + Math.Abs(x[0] - 0.3);
        }
        double[][] smooth = [[0.3, 1], [0, 2]];
        double[][] knots = [[0.3], []];
        var reports = new List<int>();
        var progress = new Reports(reports.Add);

        int total;
        switch (kind)
        {
            case "dense":
            case "auto dense":
                var dense = kind == "dense"
                    ? new ChebyshevApproximation(G, 2, smooth, [4, 5], progress: progress)
                    : new(G, 2, smooth, errorThreshold: 1e-6, nWorkers: nWorkers, progress: progress);
                dense.Build(false);
                total = dense.NEvaluations;
                break;
            case "auto knots":
                var found = ChebyshevSpline.AutoKnots(G, 2, Square, [4, 5], nWorkers: nWorkers, progress: progress);
                Assert.Equal(0.3, Assert.Single(found.Knots[0]), 1e-6);
                total = calls;
                break;
            case "slider":
                var slider = new ChebyshevSlider(G, 2, Square, [4, 5], [[0], [1]], [0, 1], progress: progress);
                slider.Build(false);
                total = calls - 1;  // The pivot is not part of a slide.
                break;
            default:
                var spline = kind == "spline"
                    ? new ChebyshevSpline(G, 2, Square, [4, 5], knots, progress: progress)
                    : new(G, 2, Square, knots: knots, errorThreshold: 1e-6, nWorkers: nWorkers, progress: progress);
                spline.Build(false);
                total = spline.TotalBuildEvals;
                break;
        }
        Assert.Equal(kind == "slider" ? calls - 1 : calls, total);
        Assert.Equal(Enumerable.Range(1, total), reports);
    }

    [Fact]
    public void AutoOrderProgressKeepsCountingSweeps()
    {
        var reports = new List<int>();
        ChebyshevTT.WithAutoOrder(x => Math.Exp(x[0] * x[2]) + Math.Sin(x[1] * x[3]), 4,
            [[-1, 1], [-1, 1], [-1, 1], [-1, 1]], [6, 6, 6, 6], progress: new Reports(reports.Add));
        Assert.True(reports.Count > 1);
        Assert.Equal(Enumerable.Range(1, reports.Count), reports);
    }

    [Fact]
    public void EvalWithoutOrdersReturnsTheValue()
    {
        double[] x = [0.1, 0.7];
        var spline = new ChebyshevSpline(F, 2, Square, [9, 5], [[0.3], []]);
        Assert.Throws<InvalidOperationException>(() => spline.Eval(x));
        spline.Build(false);
        Assert.Equal(spline.Eval(x, [0, 0]), spline.Eval(x));
        Assert.Throws<ArgumentOutOfRangeException>(() => spline.Eval([0.1, 3]));

        var slider = new ChebyshevSlider(F, 2, Square, [9, 5], [[0], [1]], [0, 1]);
        Assert.Throws<InvalidOperationException>(() => slider.Eval(x));
        slider.Build(false);
        Assert.Equal(slider.Eval(x, [0, 0]), slider.Eval(x));
        Assert.Throws<ArgumentOutOfRangeException>(() => slider.Eval([0.1, 3]));
    }

    [Fact]
    public void FactoriesUseTheConstructorParameterNames()
    {
        var spline = ChebyshevSpline.AutoKnots(F, 2, Square, nNodes: [4, 5], maxDerivativeOrder: 3);
        Assert.Equal([4, 5], spline.NNodes);
        Assert.Equal(3, spline.MaxDerivativeOrder);
        Assert.Equal([4, 5], ChebyshevTT.WithAutoOrder(x => F(x, null), 2, Square, nNodes: [4, 5]).NNodes);
    }

    [Fact]
    public void DerivativeLimitCanBeRestoredWhenLoading()
    {
        double[] x = [0.1, 0.7];
        var dense = new ChebyshevApproximation(F, 2, Square, [9, 5], maxDerivativeOrder: 3);
        dense.Build(false);
        dense.Save(_path, "binary");
        Assert.Equal(2, ChebyshevApproximation.Load(_path).MaxDerivativeOrder);
        var loaded = ChebyshevApproximation.Load(_path, maxDerivativeOrder: 3);
        Assert.Equal(dense.Eval(x, [3, 0]), loaded.Eval(x, [3, 0]));
        Assert.Equal(2 * dense.Eval(x), (dense + loaded).Eval(x), 1e-13);

        var spline = new ChebyshevSpline(F, 2, Square, [9, 5], [[0.3], []], maxDerivativeOrder: 3);
        spline.Build(false);
        spline.Save(_path, "binary");
        Assert.Equal(2, ChebyshevSpline.Load(_path).MaxDerivativeOrder);
        Assert.Equal(spline.Eval(x, [3, 0]), ChebyshevSpline.Load(_path, maxDerivativeOrder: 3).Eval(x, [3, 0]));

        dense.Save(_path);
        Assert.Equal(3, ChebyshevApproximation.Load(_path).MaxDerivativeOrder);
        Assert.Equal(4, ChebyshevApproximation.Load(_path, maxDerivativeOrder: 4).MaxDerivativeOrder);
        Assert.Throws<ArgumentOutOfRangeException>(() => ChebyshevApproximation.Load(_path, maxDerivativeOrder: -1));
        spline.Save(_path);
        Assert.Equal(3, ChebyshevSpline.Load(_path).MaxDerivativeOrder);
        Assert.Equal(4, ChebyshevSpline.Load(_path, maxDerivativeOrder: 4).MaxDerivativeOrder);
        Assert.Throws<ArgumentOutOfRangeException>(() => ChebyshevSpline.Load(_path, maxDerivativeOrder: -1));
    }
}
