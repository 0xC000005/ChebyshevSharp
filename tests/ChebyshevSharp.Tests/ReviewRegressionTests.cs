namespace ChebyshevSharp.Tests;

public class ReviewRegressionTests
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
        var a = new ChebyshevApproximation((p, _) => Math.Exp(-1.5 * (p[0] - Epoch)), 1, domain, [16]);
        a.Build(false);
        if (route == "values")
            a = ChebyshevApproximation.FromValues(a.TensorValues!, 1, domain, [16]);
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

    [Fact]
    public void ExtrudedTimestampAxisHasWeightsForStoredNodes()
    {
        var a = new ChebyshevApproximation((p, _) => p[0], 1, [[0, 1]], [3]);
        a.Build(false);
        var b = a.Extrude((1, [Epoch, Epoch + 1], 16));
        // Barycentric weights annihilate polynomials through degree n - 2.
        var weights = b.Weights![1];
        double moment = weights.Zip(b.NodeArrays[1], (w, x) => w * (x - Epoch)).Sum();
        Assert.True(Math.Abs(moment) <= 1e-13 * weights.Sum(Math.Abs));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CappedFitRetainsObservedResidual(bool clone)
    {
        var a = new ChebyshevApproximation((p, _) => 1 / (1 + 400 * p[0] * p[0]),
            1, [[-1, 1]], errorThreshold: 1e-8, maxN: 16);
        a.Build(false);
        double observed = Math.Abs(1 - a.Eval([0]));
        Assert.True(observed > 0.7);
        var copy = clone ? a.Clone() : RoundTrip(a, "json");
        Assert.Equal(observed, copy.ErrorEstimate(), tolerance: 1e-12);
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

    [Theory]
    [InlineData(1e-18)]
    [InlineData(1e-14)]
    [InlineData(1.0)]
    public void TtSvdPreservesScaledPolynomial(double scale)
    {
        var t = new ChebyshevTT(p => scale * (1 + p[0] * p[1]), 2, [[-1, 1], [-1, 1]], [6, 6]);
        t.Build(false, method: "svd");
        Assert.Equal(0.75, t.Eval([0.5, -0.5]) / scale, tolerance: 1e-12);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void BinarySaveRespectsExistingPermissions(bool readOnly)
    {
        if (OperatingSystem.IsWindows()) return;
        var path = Path.GetTempFileName();
        try
        {
            File.WriteAllText(path, "old");
            const UnixFileMode read = UnixFileMode.UserRead | UnixFileMode.GroupRead | UnixFileMode.OtherRead;
            var mode = readOnly ? read : read | UnixFileMode.UserWrite | UnixFileMode.GroupWrite;
            File.SetUnixFileMode(path, mode);
            var a = new ChebyshevApproximation((p, _) => p[0], 1, [[0, 1]], [3]);
            a.Build(false);
            if (readOnly)
            {
                Assert.Throws<UnauthorizedAccessException>(() => a.Save(path, "binary"));
                Assert.Equal("old", File.ReadAllText(path));
            }
            else a.Save(path, "binary");
            Assert.Equal(mode, File.GetUnixFileMode(path));
        }
        finally { File.Delete(path); }
    }
}
