namespace ChebyshevSharp.Tests;

public class IntegrateOutTests
{
    private static readonly double[][] Domain = [[0, 2], [-1, 1]];

    private static double F(double[] x) => x[0] * (3 + x[1]);

    [Theory]
    [InlineData("dense")]
    [InlineData("spline")]
    [InlineData("slider")]
    [InlineData("train")]
    public void OneDimensionStays(string kind)
    {
        (Func<int[], double> Whole, Func<(int, double, double)[], double> Ranges) calls;
        switch (kind)
        {
            case "dense":
                var dense = new ChebyshevApproximation(F, Domain, [4, 3]);
                dense.Build();
                calls = (dims => dense.IntegrateOut(dims).Eval([0.5]), dims => dense.IntegrateOut(dims).Eval([0.5]));
                break;
            case "spline":
                var spline = new ChebyshevSpline(F, Domain, [4, 3], [[1], []]);
                spline.Build();
                calls = (dims => spline.IntegrateOut(dims).Eval([0.5]), dims => spline.IntegrateOut(dims).Eval([0.5]));
                break;
            case "slider":
                var slider = new ChebyshevSlider(F, Domain, [4, 3], [[0, 1]], [1, 0]);
                slider.Build();
                calls = (dims => slider.IntegrateOut(dims).Eval([0.5]), dims => slider.IntegrateOut(dims).Eval([0.5]));
                break;
            default:
                var train = new ChebyshevTT(F, Domain, [4, 3]);
                train.Build(seed: 42);
                calls = (dims => train.IntegrateOut(dims).Eval([0.5]), dims => train.IntegrateOut(dims).Eval([0.5]));
                break;
        }

        Assert.Contains("Use Integrate ",
            Assert.Throws<ArgumentException>(() => calls.Whole([1, 0])).Message);
        Assert.Contains("Use Integrate ",
            Assert.Throws<ArgumentException>(() => calls.Ranges([(0, 0, 1), (1, 0, 1)])).Message);
        Assert.Contains("more than once",
            Assert.Throws<ArgumentException>(() => calls.Ranges([(0, 0, 1), (0, 1, 2)])).Message);
        Assert.Contains("more than once",
            Assert.Throws<ArgumentException>(() => calls.Whole([0, 0])).Message);
        Assert.Equal(7, calls.Whole([0]), 12);
    }
}
