using System.Globalization;

namespace ChebyshevSharp.Tests;

public class NonFiniteFunctionTests
{
    private static readonly double[][] Domain = [[0, 1], [10, 20], [100, 200]];

    [Theory]
    [InlineData(null)]
    [InlineData(2)]
    public void TheErrorNamesThePointInTheCallersOrder(int? nWorkers)
    {
        static double F(double[] x) => x[1] > 15 ? double.NaN : x.Sum();
        Action[] builds =
        [
            () => new ChebyshevApproximation(F, Domain, [3, 3, 3], nWorkers: nWorkers).Build(),
            () => new ChebyshevApproximation(F, Domain, nNodes: null, errorThreshold: 1e-6, nWorkers: nWorkers).Build(),
            () => new ChebyshevSpline(F, Domain, [3, 3, 3], [[0.5], [], []], nWorkers: nWorkers).Build(),
            () => ChebyshevSpline.AutoKnots(F, Domain, [3, 3, 3], nWorkers: nWorkers),
            () => new ChebyshevSlider(F, Domain, [3, 3, 3], [[2], [1, 0]], [0.5, 12, 150], nWorkers: nWorkers).Build(),
            () => new ChebyshevSlider(F, Domain, [3, 3, 3], [[2], [1, 0]], [0.5, 18, 150], nWorkers: nWorkers).Build(),
            () => new ChebyshevTT(F, Domain, [3, 3, 3]).Build(),
            () => new ChebyshevTT(F, Domain, [3, 3, 3]).Build(method: "svd"),
            () => ChebyshevTT.WithAutoOrder(F, Domain, [3, 3, 3]),
        ];

        foreach (var build in builds)
        {
            var error = Assert.Throws<ArgumentException>(build);
            Assert.Equal("function", error.ParamName);
            Assert.Contains("non-finite value (NaN)", error.Message);
            string inside = error.Message[(error.Message.IndexOf('[') + 1)..error.Message.IndexOf(']')];
            double[] point = Array.ConvertAll(inside.Split(", "), x => double.Parse(x, CultureInfo.InvariantCulture));
            Assert.Equal(3, point.Length);
            Assert.InRange(point[0], 0, 1);
            Assert.InRange(point[1], 15, 20);
            Assert.InRange(point[2], 100, 200);
        }
    }

    [Fact]
    public void ABuildStopsAtTheFirstBadValue()
    {
        int calls = 0;
        double F(double[] x) => ++calls == 2 ? double.PositiveInfinity : 1;
        var model = new ChebyshevApproximation(F, [[0, 1]], [50]);
        Assert.Throws<ArgumentException>(() => model.Build());
        Assert.Equal(2, calls);
        Assert.False(model.Built);
    }
}
