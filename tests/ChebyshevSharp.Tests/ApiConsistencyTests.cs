namespace ChebyshevSharp.Tests;

public sealed class ApiConsistencyTests : IDisposable
{
    private readonly string _path = Path.GetTempFileName();
    public void Dispose() => File.Delete(_path);

    private static double F(double[] x, object? _) => Math.Exp(x[0]) + x[1] * x[1];
    private static readonly double[][] Square = [[-1, 1], [0, 2]];

    private sealed class Reports(Action<int> report) : IProgress<int>
    {
        public void Report(int value) => report(value);
    }

    [Theory]
    [InlineData(null)]
    [InlineData(3)]
    public void CallersSeeTheirOwnException(int? nWorkers)
    {
        var function = new ChebyshevApproximation(
            (_, _) => throw new KeyNotFoundException("mine"), 2, Square, [4, 5], nWorkers: nWorkers);
        Assert.Equal("mine", Assert.Throws<KeyNotFoundException>(() => function.Build(false)).Message);

        var progress = new ChebyshevApproximation(F, 2, Square, [4, 5], nWorkers: nWorkers,
            progress: new Reports(_ => throw new OperationCanceledException("stop")));
        Assert.Equal("stop", Assert.Throws<OperationCanceledException>(() => progress.Build(false)).Message);
    }
}
