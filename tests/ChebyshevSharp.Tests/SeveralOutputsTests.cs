namespace ChebyshevSharp.Tests;

/// <summary>
/// The expected values are polynomials that the grid holds exactly, with derivatives worked out by hand.
/// </summary>
public class SeveralOutputsTests
{
    private static readonly double[][] Domain = [[0, 2], [-1, 1]];
    private static readonly int[] Nodes = [4, 5];
    // y = 0 is a node.
    private static readonly double[][] Points = [[0.3, -0.7], [1, 0], [2, 1], [0, 0.25]];

    private static double[] Three(double[] p) => [p[0] * p[0] * p[1], 3 * p[0] - p[1] * p[1] * p[1], 7];

    private static void AssertNear(double[] expected, IEnumerable<double> actual) =>
        Assert.All(expected.Zip(actual.ToArray()), pair => Assert.Equal(pair.First, pair.Second, 1e-12));

    [Theory]
    [InlineData(null)]
    [InlineData(3)]
    public void OneModelPerOutput(int? nWorkers)
    {
        int calls = 0;
        var reports = new List<int>();
        var models = ChebyshevApproximation.BuildOutputs(
            p => { Interlocked.Increment(ref calls); return Three(p); },
            Domain, Nodes, nWorkers: nWorkers, progress: new Reports(reports.Add));

        Assert.Equal(3, models.Length);
        Assert.Equal(20, calls);
        Assert.Equal(Enumerable.Range(1, 20), reports);
        foreach (double[] point in Points)
        {
            var (x, y) = (point[0], point[1]);
            AssertNear(Three(point), models.Select(m => m.Eval(point)));
            AssertNear([2 * x * y, 3, 0], models.Select(m => m.Eval(point, [1, 0])));
            AssertNear([0, -6 * y, 0], models.Select(m => m.Eval(point, [0, 2])));
        }
        // Integrals over the whole domain, and where 3x = 0.9^3.
        AssertNear([0, 12, 28], models.Select(m => m.Integrate()));
        AssertNear([0.243], models[1].Roots(0, new() { [1] = 0.9 }));
    }

    [Fact]
    public void AgreesWithPyChebyshevBetweenTheNodes()
    {
        var models = ChebyshevApproximation.BuildOutputs(p => [1, Math.Exp(p[0] * p[1])], Domain, Nodes);
        Assert.Equal(0.8111089239708211, models[1].Eval([0.3, -0.7]), 1e-12);
        Assert.Equal(0.6419155367648899, models[1].Eval([0.3, -0.7], [1, 1]), 1e-12);
    }

    [Fact]
    public void ModelsShareTheGridButNotTheirValues()
    {
        var models = ChebyshevApproximation.BuildOutputs(Three, Domain, Nodes);
        Assert.Same(models[0].DiffMatricesStorage, models[2].DiffMatricesStorage);
        Assert.NotSame(models[0].TensorValuesStorage, models[2].TensorValuesStorage);
        Assert.All(models, m => Assert.Equal("from_values", m.GetConstructorType()));
    }

    [Fact]
    public void AFunctionMayReuseItsArray()
    {
        var buffer = new double[2];
        var models = ChebyshevApproximation.BuildOutputs(
            p => { buffer[0] = p[0]; buffer[1] = 2 * p[0]; return buffer; }, [[-1, 1]], [3]);
        AssertNear([0.5, 1], models.Select(m => m.Eval([0.5])));
    }

    [Fact]
    public void MaxDerivativeOrderReachesEveryModel()
    {
        var models = ChebyshevApproximation.BuildOutputs(Three, Domain, Nodes, maxDerivativeOrder: 3);
        AssertNear([0, -6, 0], models.Select(m => m.Eval([0.3, 0.4], [0, 3])));
    }

    [Theory]
    [InlineData(null)]
    [InlineData(3)]
    public void BadResultsNameThePoint(int? nWorkers)
    {
        // With three nodes on [-1, 1], only the last one is above 0.5.
        string Message(double[]? bad) => Assert.Throws<ArgumentException>(() =>
            ChebyshevApproximation.BuildOutputs(
                p => p[0] > 0.5 ? bad! : [1, 2], [[-1, 1]], [3], nWorkers: nWorkers)).Message;

        Assert.Contains("non-finite value (NaN) in result[1] at [0.866", Message([1, double.NaN]));
        foreach (double[]? bad in new double[]?[] { null, [], [1], [1, 2, 3] })
            Assert.Contains("the same number of values at every point", Message(bad));
    }

    [Fact]
    public void AnEmptyResultStopsAtTheFirstPoint()
    {
        int calls = 0;
        Assert.Throws<ArgumentException>(() =>
            ChebyshevApproximation.BuildOutputs(_ => { calls++; return []; }, Domain, Nodes));
        Assert.Equal(1, calls);
    }

    [Fact]
    public void BadArgumentsFailBeforeTheFirstCall()
    {
        double[] Never(double[] _) => throw new InvalidOperationException("called");
        Assert.Throws<ArgumentNullException>(() => ChebyshevApproximation.BuildOutputs(null!, Domain, Nodes));
        Assert.Throws<ArgumentException>(() => ChebyshevApproximation.BuildOutputs(Never, Domain, [4]));
        Assert.Throws<ArgumentException>(() => ChebyshevApproximation.BuildOutputs(Never, Domain, Nodes, nWorkers: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => ChebyshevApproximation.BuildOutputs(Never, Domain, Nodes, -1));
    }

    private sealed class Reports(Action<int> report) : IProgress<int>
    {
        public void Report(int value) => report(value);
    }
}
