namespace ChebyshevSharp.Tests;

/// <summary>Ladders. The expected values are polynomials and their derivatives worked out by hand.</summary>
public class EvalGridTests
{
    private static readonly double[][] Box = [[0, 2], [-1, 1], [1, 3]];
    private static readonly int[] Nodes = [4, 5, 3];
    private static readonly double[][] Axes = [[2, 0.3], [-0.7, 0, 1, 0.2, -1, 0.9], [2.5]];  // Unsorted. y = 0 is a node.

    // A slider with the groups (x, y) and z holds this exactly.
    private static double F(double[] p) => p[0] * p[0] * p[1] * p[1] * p[1] + p[2] * p[2];

    private static Func<double[][], int[]?, double[]> Model(string kind)
    {
        switch (kind)
        {
            case "dense":
                var dense = new ChebyshevApproximation(F, Box, Nodes);
                dense.Build();
                return dense.EvalGrid;
            case "spline":
                var spline = new ChebyshevSpline(F, Box, Nodes, [[1], [], []]);
                spline.Build();
                return spline.EvalGrid;
            case "slider":
                var slider = new ChebyshevSlider(F, Box, Nodes, [[0, 1], [2]], [1, 0, 2]);
                slider.Build();
                return slider.EvalGrid;
            default:
                var train = new ChebyshevTT(F, Box, Nodes, maxRank: 4);
                train.Build();
                return (kind == "reordered train" ? train.Reorder([2, 0, 1]) : train).EvalGrid;
        }
    }

    [Theory]
    [InlineData("dense")]
    [InlineData("spline")]
    [InlineData("slider")]
    [InlineData("train")]
    [InlineData("reordered train")]
    public void EveryCombinationForValuesAndDerivatives(string kind)
    {
        var evalGrid = Model(kind);
        Check(null, (x, y, z) => x * x * y * y * y + z * z);
        Check([1, 0, 0], (x, y, z) => 2 * x * y * y * y);
        Check([1, 2, 0], (x, y, z) => 12 * x * y);
        Check([0, 0, 1], (x, y, z) => 2 * z);
        Assert.Empty(evalGrid([[1.5], [], [2]], null));

        void Check(int[]? order, Func<double, double, double, double> expected)
        {
            double[] got = evalGrid(Axes, order);
            Assert.Equal(12, got.Length);
            int i = 0;
            foreach (double x in Axes[0])
                foreach (double y in Axes[1])
                    foreach (double z in Axes[2])
                        Assert.Equal(expected(x, y, z), got[i++], tolerance: 1e-10);
        }
    }

    [Theory]
    [InlineData("dense")]
    [InlineData("spline")]
    [InlineData("slider")]
    [InlineData("train")]
    public void WrongAxesAreErrors(string kind)
    {
        var evalGrid = Model(kind);
        Assert.Throws<ArgumentNullException>(() => evalGrid(null!, null));
        Assert.Throws<ArgumentException>(() => evalGrid(Axes[..2], null));
        Assert.Throws<ArgumentException>(() => evalGrid([[1.5], null!, [2]], null));
        Assert.Contains("axes[1]", Assert.Throws<ArgumentOutOfRangeException>(() => evalGrid([[0.5], [1.5], [2]], null)).Message);
        Assert.Throws<ArgumentOutOfRangeException>(() => evalGrid([[0.5], [double.NaN], [2]], null));
        Assert.Throws<ArgumentOutOfRangeException>(() => evalGrid(Axes, [3, 0, 0]));
        double[] many = new double[50_000];
        Assert.Throws<OverflowException>(() => evalGrid([many, many, [2]], null));
    }

    [Fact]
    public void AnUnbuiltModelIsAnError() =>
        Assert.Throws<InvalidOperationException>(() => new ChebyshevApproximation(F, Box, Nodes).EvalGrid(Axes));

    [Fact]
    public void TheResultIsNotTheStoredValues()
    {
        var model = new ChebyshevApproximation(p => p[0], [[0, 1]], [3]);
        model.Build();
        Array.Fill(model.EvalGrid(model.NodeArrays), 9);
        Assert.Equal(0.25, model.Eval([0.25]), 14);
    }
}
