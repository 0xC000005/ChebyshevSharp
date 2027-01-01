namespace ChebyshevSharp.Tests;

public class TimestampGridTests
{
    private const double Epoch = 1.7e9;

    [Theory]
    [InlineData("build")]
    [InlineData("values")]
    [InlineData("binary")]
    [InlineData("json")]
    [InlineData("slice")]
    public void TimestampGridReproducesExponential(string route)
    {
        double[][] domain = [[Epoch, Epoch + 1]];
        var a = new ChebyshevApproximation(p => Math.Exp(-1.5 * (p[0] - Epoch)), domain, [16]);
        a.Build();
        if (route == "values")
            a = ChebyshevApproximation.FromValues(a.TensorValues!, domain, [16]);
        if (route == "slice")
            a = a.Extrude((1, [-1, 1], 3)).Slice((1, 0.25));
        if (route is "json" or "binary")
            a = RoundTrip(a, route);

        foreach (double offset in new[] { 0.0, 0.125, 0.5, 0.87, 1.0 })
        {
            double x = Epoch + offset;
            double expected = Math.Exp(-1.5 * (x - Epoch));
            Assert.Equal(expected, a.Eval([x]), tolerance: 1e-13);
            Assert.Equal(2.25 * expected, a.Eval([x], [2]), tolerance: 2e-10);
        }
    }

    [Theory]
    [InlineData(0, 1e-6)]
    [InlineData(-1e8, 1e8)]
    public void ScaledWeightsKeepHighOrderGridsFinite(double lo, double hi)
    {
        var a = new ChebyshevApproximation(p => Math.Exp((p[0] - lo) / (hi - lo)),
            [[lo, hi]], [150]);
        a.Build();
        Assert.All(a.Weights![0], w => Assert.True(double.IsFinite(w) && w != 0));
        Assert.Equal(Math.Exp(0.25), a.Eval([lo + (hi - lo) / 4]), tolerance: 1e-12);
    }

    private static ChebyshevApproximation RoundTrip(ChebyshevApproximation a, string format)
    {
        string path = Path.GetTempFileName();
        try
        {
            a.Save(path, format);
            return ChebyshevApproximation.Load(path);
        }
        finally { File.Delete(path); }
    }
}
