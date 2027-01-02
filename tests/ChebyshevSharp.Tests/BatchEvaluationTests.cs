namespace ChebyshevSharp.Tests;

public class BatchEvaluationTests
{
    private static readonly double[][] Box = [[-1, 1], [0, 2], [-2, 1]];
    private static readonly double[][] Points = [[0.2, 0.7, -0.4], [-1, 2, 1], [0.9, 0.1, -1.7]];

    private static double F(double[] x) => Math.Exp(0.3 * x[0]) * Math.Sin(x[1] + x[2]);

    [Fact]
    public void SliderBatchEqualsSinglePointCalls()
    {
        var model = new ChebyshevSlider(F, Box, [5, 6, 7], [[0, 2], [1]], [0.1, 1, -0.5]);
        model.Build();

        foreach (int[] order in new int[][] { [0, 0, 0], [1, 0, 0], [0, 2, 0], [1, 0, 1], [1, 1, 0] })
            Assert.Equal(Points.Select(x => model.Eval(x, order)), model.EvalBatch(Points, order));
        Assert.Empty(model.EvalBatch([]));
    }

    [Fact]
    public void BatchWithoutAnOrderGivesValues()
    {
        var dense = new ChebyshevApproximation(F, Box, [5, 6, 7]);
        dense.Build();
        Assert.Equal(Points.Select(x => dense.Eval(x)), dense.EvalBatch(Points));

        var spline = new ChebyshevSpline(F, Box, [5, 6, 7], [[0.3], [], []]);
        spline.Build();
        Assert.Equal(Points.Select(x => spline.Eval(x)), spline.EvalBatch(Points));

        var slider = new ChebyshevSlider(F, Box, [5, 6, 7], [[0, 2], [1]], [0.1, 1, -0.5]);
        slider.Build();
        Assert.Equal(Points.Select(x => slider.Eval(x)), slider.EvalBatch(Points));
    }

    [Fact]
    public void SliderBatchChecksItsArguments()
    {
        var model = new ChebyshevSlider(F, Box, [5, 6, 7], [[0, 2], [1]], [0.1, 1, -0.5]);
        Assert.Throws<InvalidOperationException>(() => model.EvalBatch(Points));
        model.Build();
        Assert.Throws<ArgumentOutOfRangeException>(() => model.EvalBatch([[0, 0, 5]]));
        Assert.Throws<ArgumentOutOfRangeException>(() => model.EvalBatch([], [3, 0, 0]));
        Assert.Throws<ArgumentException>(() => model.EvalBatch([[0, 0]]));
    }

    // x^2 y + z^3. Every class represents it exactly.
    private static double Cubic(double[] p) => p[0] * p[0] * p[1] + p[2] * p[2] * p[2];

    private static (Func<double[][], int[][], double[][]> Batch, Func<double[], int[][], double[]> Multi) Model(
        string kind, bool build = true)
    {
        switch (kind)
        {
            case "dense":
                var dense = new ChebyshevApproximation(Cubic, Box, [4, 3, 5]);
                if (build) dense.Build();
                return (dense.EvalBatch, dense.EvalMulti);
            case "spline":
                var spline = new ChebyshevSpline(Cubic, Box, [4, 3, 5], [[0.3], [], [-1, 0]]);
                if (build) spline.Build();
                return (spline.EvalBatch, spline.EvalMulti);
            case "slider":
                var slider = new ChebyshevSlider(Cubic, Box, [4, 3, 5], [[2], [0, 1]], [0.1, 1, -0.5]);
                if (build) slider.Build();
                return (slider.EvalBatch, slider.EvalMulti);
            default:
                var tt = new ChebyshevTT(Cubic, Box, [4, 3, 5]);
                if (build) tt.Build();
                if (kind == "reordered") tt = tt.Reorder([2, 0, 1]);
                return (tt.EvalBatch, tt.EvalMulti);
        }
    }

    [Theory]
    [InlineData("dense")]
    [InlineData("spline")]
    [InlineData("slider")]
    [InlineData("tt")]
    [InlineData("reordered")]
    public void BatchTakesSeveralOrders(string kind)
    {
        var (batch, multi) = Model(kind);
        int[][] orders = [[0, 0, 1], [1, 1, 0], [0, 0, 0], [2, 0, 0], [1, 0, 1], [0, 0, 1]];

        double[][] table = batch(Points, orders);

        Assert.Equal(Points.Length, table.Length);
        for (int i = 0; i < Points.Length; i++)
        {
            double x = Points[i][0], y = Points[i][1], z = Points[i][2];
            double[] expected = [3 * z * z, 2 * x, x * x * y + z * z * z, 2 * y, 0, 3 * z * z];
            Assert.Equal(expected, table[i], (a, b) => Math.Abs(a - b) < 1e-11);
            Assert.Equal(expected, multi(Points[i], orders), (a, b) => Math.Abs(a - b) < 1e-11);
        }
    }

    [Theory]
    [InlineData("dense")]
    [InlineData("spline")]
    [InlineData("slider")]
    [InlineData("tt")]
    public void BatchOfSeveralOrdersChecksItsArguments(string kind)
    {
        int[][] value = [[0, 0, 0]];
        Assert.Throws<InvalidOperationException>(() => Model(kind, build: false).Batch(Points, value));

        var batch = Model(kind).Batch;
        Assert.Empty(batch([], value));
        Assert.Equal([[], [], []], batch(Points, []));
        Assert.Throws<ArgumentException>(() => batch([[0, 0]], value));
        Assert.Throws<ArgumentOutOfRangeException>(() => batch([[0, 0, 5]], []));
        Assert.Throws<ArgumentException>(() => batch(Points, [[0, 0]]));
        Assert.Throws<ArgumentOutOfRangeException>(() => batch([], [[0, 0, 0], [3, 0, 0]]));
    }

    [Fact]
    public void SplineBatchRefusesEachDerivativeAcrossItsKnot()
    {
        var batch = Model("spline").Batch;
        double[][] onKnot = [[0.3, 1, 0.5]];
        Assert.Equal(0.09, batch(onKnot, [[0, 1, 0]])[0][0], tolerance: 1e-12);
        Assert.Throws<ArgumentException>(() => batch(onKnot, [[0, 1, 0], [1, 0, 0]]));
    }
}
