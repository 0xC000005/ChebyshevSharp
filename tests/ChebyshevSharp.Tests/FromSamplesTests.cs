namespace ChebyshevSharp.Tests;

/// <summary>Fits to scattered samples. Expected values are derived by hand.</summary>
public class FromSamplesTests
{
    private static readonly double[][] Domain = [[0, 2], [-1, 3]];

    private static double Cubic(double[] p) => 1 + 2 * p[0] - p[1] + 3 * p[0] * p[1] * p[1];

    private static double[][] Scattered(int count, int seed, params double[][] domain)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, count)
            .Select(_ => domain.Select(d => d[0] + (d[1] - d[0]) * rng.NextDouble()).ToArray())
            .ToArray();
    }

    /// <summary>Points within 2% of the diagonal of the domain.</summary>
    private static double[][] Correlated(int count, int seed) =>
        Scattered(count, seed, [0.02, 0.98], [-0.02, 0.02])
            .Select(p => new[] { 2 * p[0], -1 + 4 * (p[0] + p[1]) })
            .ToArray();

    private static double[] Noise(int count, double size)
    {
        var rng = new Random(1);
        return Enumerable.Range(0, count)
            .Select(_ => size * MathNet.Numerics.Distributions.Normal.Sample(rng, 0, 1))
            .ToArray();
    }

    private static double Rms(ChebyshevApproximation model, double[][] points, Func<double[], double> exact) =>
        Math.Sqrt(points.Average(p => Math.Pow(model.Eval(p) - exact(p), 2)));

    [Fact]
    public void RecoversAPolynomialWithItsDerivativesAndIntegral()
    {
        var points = Scattered(60, 0, Domain);
        var model = ChebyshevApproximation.FromSamples(points, points.Select(Cubic).ToArray(), Domain, 3);

        Assert.Equal([4, 4], model.NNodes);
        Assert.Null(model.BuildWarning);
        Assert.Null(model.Function);
        Assert.Equal("from_samples", model.GetConstructorType());
        foreach (double[] p in Scattered(20, 1, Domain))
        {
            Assert.Equal(Cubic(p), model.Eval(p), 1e-11);
            Assert.Equal(2 + 3 * p[1] * p[1], model.Eval(p, [1, 0]), 1e-10);
            Assert.Equal(6 * p[1], model.Eval(p, [1, 1]), 1e-10);
        }
        // Terms: 1 -> 8, 2x -> 16, -y -> -8, 3xy^2 -> 3 * 2 * 28/3 = 56.
        Assert.Equal(72, model.Integrate(), 1e-10);
    }

    [Fact]
    public void EachDimensionKeepsItsOwnColumn()
    {
        double[][] domain = [[0, 1], [10, 20], [-5, 5]];
        var points = Scattered(80, 0, domain);
        double[] values = points.Select(p => p[0] + 2 * p[1] * p[2]).ToArray();
        var model = ChebyshevApproximation.FromSamples(points, values, domain, 2);
        Assert.Equal(72.25, model.Eval([0.25, 12, 3]), 1e-10);
    }

    [Fact]
    public void OneDimensionWorksAtAnyScale()
    {
        foreach (double scale in new[] { 1e-200, 1, 1e200 })
        {
            var model = ChebyshevApproximation.FromSamples(
                [[0], [1], [2], [4]], [0, scale, 4 * scale, 16 * scale], [[0, 4]], 2);
            Assert.Equal(9, model.Eval([3]) / scale, 1e-12);
        }
    }

    [Fact]
    public void DegreeZeroIsTheMean()
    {
        var model = ChebyshevApproximation.FromSamples([[0, 0], [1, 2], [2, 3]], [1, 2, 6], Domain, 0);
        Assert.Equal(3, model.Eval([0.3, 0.4]), 1e-14);
    }

    [Theory]
    [InlineData(100)]
    [InlineData(10_000)]
    public void MoreSamplesAverageOutNoise(int count)
    {
        var points = Scattered(count, 0, Domain);
        double[] values = points.Zip(Noise(count, 0.1), (p, e) => Cubic(p) + e).ToArray();
        var model = ChebyshevApproximation.FromSamples(points, values, Domain, 3);
        // 10 terms and noise 0.1.
        double expected = 0.1 * Math.Sqrt(10.0 / count);
        Assert.InRange(Rms(model, points, Cubic), expected / 2, 2 * expected);
    }

    [Fact]
    public void CorrelatedSamplesWarnAndOnlyFitNearTheSamples()
    {
        static double F(double[] p) => Math.Exp(p[0] - p[1] / 2);
        var points = Correlated(500, 0);
        double[] values = points.Zip(Noise(500, 0.01), (p, e) => F(p) + e).ToArray();
        var model = ChebyshevApproximation.FromSamples(points, values, Domain, 5);

        Assert.Contains("parts of the domain empty", model.BuildWarning);
        Assert.Equal(model.BuildWarning, model.Clone().BuildWarning);
        string path = Path.GetTempFileName();
        try
        {
            model.Save(path);
            Assert.Equal(model.BuildWarning, ChebyshevApproximation.Load(path).BuildWarning);
            model.Save(path, "binary"); // has no room for the warning
            Assert.Null(ChebyshevApproximation.Load(path).BuildWarning);
        }
        finally { File.Delete(path); }
        Assert.True(Rms(model, Correlated(500, 2), F) < 0.01);
        Assert.True(Math.Abs(model.Eval([2, -1]) - Math.Exp(2.5)) > 10);
        double exact = (Math.Exp(2) - 1) * 2 * (Math.Exp(0.5) - Math.Exp(-1.5));
        Assert.True(Math.Abs(model.Integrate() - exact) > exact);
    }

    [Theory]
    [InlineData(false, 9)] // one fewer than the 10 terms of degree 3
    [InlineData(true, 4)] // a cubic on a line has four terms
    public void SamplesThatDoNotDetermineTheFitThrow(bool onALine, int rank)
    {
        var points = onALine
            ? Enumerable.Range(0, 50).Select(i => new[] { i / 24.5, -1 + 4 * (i / 49.0) }).ToArray()
            : Scattered(9, 0, Domain);
        var error = Assert.Throws<ArgumentException>(
            () => ChebyshevApproximation.FromSamples(points, points.Select(Cubic).ToArray(), Domain, 3));
        Assert.Contains($"determine only {rank} of the 10 terms", error.Message);
    }

    [Fact]
    public void BadInputThrows()
    {
        double[][] points = [[0, 0], [1, 1], [2, 2]];
        double[] values = [1, 2, 3];
        ArgumentException Fails(double[][] p, double[] v, int degree = 0) =>
            Assert.ThrowsAny<ArgumentException>(() => ChebyshevApproximation.FromSamples(p, v, Domain, degree));

        Assert.Contains("within domain[0]", Fails([[0, 0], [2.1, 1], [2, 2]], values).Message);
        Assert.Contains("must be finite", Fails([[0, 0], [1, double.NaN], [2, 2]], values).Message);
        Assert.Contains("must equal numDimensions", Fails([[0], [1], [2]], values).Message);
        Assert.Contains("2 values for 3 points", Fails(points, [1, 2]).Message);
        Assert.Contains("NaN or Inf", Fails(points, [1, 2, double.NaN]).Message);
        Assert.Contains("degree", Fails(points, values, -1).Message);
        Fails([], []);
    }
}
