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

    public static TheoryData<string, string> BadFiles
    {
        get
        {
            var data = new TheoryData<string, string>();
            foreach (string kind in new[] { "dense", "spline", "slider", "tt" })
                foreach (string content in new[] { "", "{", "not json", "null", "{}", "[]", "{\"NNodes\":null}", "dense", "spline", "slider", "tt" })
                    if (content != kind) data.Add(kind, content);
            return data;
        }
    }

    [Theory]
    [MemberData(nameof(BadFiles))]
    public void EveryBadFileRaisesInvalidDataException(string kind, string content)
    {
        switch (content)
        {
            case "dense":
                var dense = new ChebyshevApproximation(F, 2, Square, [4, 5]);
                dense.Build(false);
                dense.Save(_path);
                break;
            case "spline":
                var spline = new ChebyshevSpline(F, 2, Square, [4, 5], [[], []]);
                spline.Build(false);
                spline.Save(_path);
                break;
            case "slider":
                var slider = new ChebyshevSlider(F, 2, Square, [4, 5], [[0], [1]], [0, 1]);
                slider.Build(false);
                slider.Save(_path);
                break;
            case "tt":
                var tt = new ChebyshevTT(x => F(x, null), 2, Square, [4, 5]);
                tt.Build(false);
                tt.Save(_path);
                break;
            default:
                File.WriteAllText(_path, content);
                break;
        }

        Assert.Throws<InvalidDataException>(() => kind switch
        {
            "dense" => (object)ChebyshevApproximation.Load(_path),
            "spline" => ChebyshevSpline.Load(_path),
            "slider" => ChebyshevSlider.Load(_path),
            _ => ChebyshevTT.Load(_path),
        });
    }
}
