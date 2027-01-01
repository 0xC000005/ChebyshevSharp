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
}
