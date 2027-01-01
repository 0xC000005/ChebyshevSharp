namespace ChebyshevSharp.Tests;

public class ErrorEstimateTests
{
    private static double[][] Cube(int d) =>
        Enumerable.Range(0, d).Select(_ => new[] { -1.0, 1.0 }).ToArray();

    [Fact]
    public void TT_estimate_follows_the_scale_of_the_function()
    {
        static double Estimate(double scale)
        {
            var tt = new ChebyshevTT(x => scale * Math.Sin(x[0] + x[1] * x[2]), Cube(3), [8, 8, 8]);
            tt.Build(method: "svd");
            return tt.ErrorEstimate() / scale;
        }

        double unit = Estimate(1);
        Assert.InRange(unit, 1e-8, 1e-3); // The true error is about 1e-6.
        Assert.Equal(1, Estimate(1e6) / unit, 1e-3);
        Assert.Equal(1, Estimate(1e-6) / unit, 1e-3);
    }

    [Fact]
    public void Estimate_sees_the_error_of_an_even_function()
    {
        static double Runge(double x) => 1 / (1 + 25 * x * x);
        var dense = new ChebyshevApproximation(x => Runge(x[0]), Cube(1), [20]);
        dense.Build();
        var tt = new ChebyshevTT(x => Runge(x[0]), Cube(1), [20]);
        tt.Build(method: "svd");

        // The true error is 0.038.
        Assert.InRange(dense.ErrorEstimate(), 1e-3, 1);
        Assert.InRange(tt.ErrorEstimate(), 1e-3, 1);
    }

    [Theory]
    [InlineData(1, 5.0)]
    [InlineData(2, 0.0)]
    [InlineData(6, 0.0)]
    public void Estimate_ignores_the_constant_term(int n, double expected)
    {
        var dense = new ChebyshevApproximation(_ => 5.0, Cube(1), [n]);
        dense.Build();
        Assert.Equal(expected, dense.ErrorEstimate(), 1e-14);
    }

    [Fact]
    public void Spline_reports_pieces_that_missed_the_threshold()
    {
        ChebyshevSpline Build(double threshold)
        {
            var spline = new ChebyshevSpline(
                x => Math.Abs(x[0] - 0.3), Cube(1), knots: [[0.0]], errorThreshold: threshold, maxN: 16);
            spline.Build();
            return spline;
        }

        Assert.NotNull(Build(1e-10).BuildWarning);
        Assert.Null(Build(0.5).BuildWarning);
    }
}
