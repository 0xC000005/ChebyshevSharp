using System.Text.Json;
using ChebyshevSharp.Internal;

namespace ChebyshevSharp.Tests;

public sealed class SavedModelTests : IDisposable
{
    private readonly string _path = Path.GetTempFileName();
    public void Dispose() => File.Delete(_path);

    private static double F(double[] x, object? _) => Math.Exp(0.3 * x[0]) * Math.Sin(x[1]) + Math.Abs(x[0] - 0.2);

    public static TheoryData<string> Kinds => ["dense", "spline", "nested spline", "auto spline", "slider", "tt"];

    private static (Action<string> Save, Func<double[], int[], double> Eval) Build(string kind)
    {
        double[][] domain = [[-1, 1.3], [0, 2]];
        switch (kind)
        {
            case "dense":
                var dense = new ChebyshevApproximation(F, 2, domain, [9, 7]);
                dense.Build(false);
                return (path => dense.Save(path), dense.VectorizedEval);
            case "slider":
                var slider = new ChebyshevSlider(F, 2, domain, [9, 7], [[1], [0]], [0.1, 0.5]);
                slider.Build(false);
                return (slider.Save, slider.Eval);
            case "tt":
                var tt = new ChebyshevTT(x => F(x, null), 2, domain, [9, 7]);
                tt.Build(false, method: "svd");
                tt = tt.Reorder([1, 0]);
                return (tt.Save, (x, order) => tt.EvalMulti(x, [order])[0]);
            default:
                var spline = kind switch
                {
                    "nested spline" => new ChebyshevSpline(F, 2, domain, nNodesNested: [[9, 6], [7]], knots: [[0.2], []]),
                    "auto spline" => new ChebyshevSpline(F, 2, domain, [null, 7], [[0.2], []], errorThreshold: 1e-6),
                    _ => new ChebyshevSpline(F, 2, domain, [9, 7], [[0.2], [0.7, 1.1]]),
                };
                spline.Build(false);
                return (path => spline.Save(path), spline.Eval);
        }
    }

    private static Func<double[], int[], double> Load(string kind, string path)
    {
        switch (kind)
        {
            case "dense": return ChebyshevApproximation.Load(path).VectorizedEval;
            case "slider": return ChebyshevSlider.Load(path).Eval;
            case "tt":
                var tt = ChebyshevTT.Load(path);
                return (x, order) => tt.EvalMulti(x, [order])[0];
            default: return ChebyshevSpline.Load(path).Eval;
        }
    }

    [Theory]
    [MemberData(nameof(Kinds))]
    public void LoadedModelsGiveIdenticalResults(string kind)
    {
        var (save, eval) = Build(kind);
        save(_path);
        var loaded = Load(kind, _path);

        foreach (double[] x in new double[][] { [-0.7, 0.3], [0.9, 1.6], [0.5, 0.9] })
            foreach (int[] order in new int[][] { [0, 0], [1, 0], [0, 1], [2, 0], [1, 1] })
                Assert.Equal(eval(x, order), loaded(x, order));
    }

    [Fact]
    public void WarningsAndDiagnosticsAreKept()
    {
        double[][] domain = [[-1, 1.3], [0, 2]];
        var dense = new ChebyshevApproximation(F, 2, domain, errorThreshold: 1e-9, maxN: 8);
        dense.Build(false);
        dense.Save(_path);
        Assert.NotNull(dense.BuildWarning);
        Assert.Equal(dense.BuildWarning, ChebyshevApproximation.Load(_path).BuildWarning);

        var spline = new ChebyshevSpline(F, 2, domain, knots: [[0.5], []], errorThreshold: 1e-9, maxN: 8);
        spline.Build(false);
        spline.Save(_path);
        Assert.NotNull(spline.BuildWarning);
        Assert.Equal(spline.BuildWarning, ChebyshevSpline.Load(_path).BuildWarning);

        var tt = new ChebyshevTT(x => F(x, null), 2, domain, [9, 9], maxRank: 1);
        tt.Build(false);
        tt.Save(_path);
        var loaded = ChebyshevTT.Load(_path);
        Assert.NotNull(tt.BuildWarning);
        Assert.Equal(tt.BuildWarning, loaded.BuildWarning);
        Assert.Equal(tt.CrossDiagnostics, loaded.CrossDiagnostics);
    }

    [Theory]
    [MemberData(nameof(Kinds))]
    public void DerivedDataIsNotSaved(string kind)
    {
        Build(kind).Save(_path);
        string json = File.ReadAllText(_path);
        Assert.DoesNotContain("NodeArrays", json);
        Assert.DoesNotContain("Weights", json);
        Assert.DoesNotContain("DiffMatri", json);
    }

    [Fact]
    public void SlidesKeepTheFieldThatStopsOldReleases()
    {
        Build("slider").Save(_path);
        using var json = JsonDocument.Parse(File.ReadAllText(_path));
        foreach (var slide in json.RootElement.GetProperty("Slides").EnumerateArray())
            Assert.Equal(1, slide.GetProperty("NumDimensions").GetInt32());
    }

    [Theory]
    [MemberData(nameof(Kinds))]
    public void NewerFormatIsRefused(string kind)
    {
        Build(kind).Save(_path);
        File.WriteAllText(_path, File.ReadAllText(_path).Replace("\"JsonVersion\":2", "\"JsonVersion\":3"));
        var error = Assert.Throws<InvalidDataException>(() => Load(kind, _path));
        Assert.Contains("newer version", error.Message);
    }

    // A 400 KB file would otherwise ask for a 20 GB matrix.
    [Theory]
    [InlineData("dense")]
    [InlineData("spline")]
    [InlineData("slider")]
    [InlineData("dense .pcb")]
    [InlineData("spline .pcb")]
    public void HugeAxisIsRefusedBeforeItsMatrixIsBuilt(string kind)
    {
        const int n = 50_000;
        double[] values = new double[n];
        double[][] domain = [[-1, 1]];
        object? state = kind switch
        {
            "dense" => new ChebyshevApproximation.SerializationState
            { NumDimensions = 1, Domain = domain, NNodes = [n], TensorValues = values },
            "spline" => new ChebyshevSpline.SplineSerializationState
            { NumDimensions = 1, Domain = domain, NNodes = [n], Knots = [[]], PieceStates = [new() { NNodes = [n], TensorValues = values }] },
            "slider" => new ChebyshevSlider.SliderSerializationState
            { NumDimensions = 1, Domain = domain, NNodes = [n], Partition = [[0]], PivotPoint = [0], Slides = [new() { TensorValues = values }] },
            _ => null,
        };
        if (state != null)
            File.WriteAllText(_path, JsonSerializer.Serialize(state));
        else
            ModelFile.WriteBinary(_path, writer =>
            {
                bool dense = kind == "dense .pcb";
                PcbFormat.WriteHeader(writer, dense ? PcbFormat.ClassTagApproximation : PcbFormat.ClassTagSpline);
                if (dense) PcbFormat.WriteApproximationBody(writer, domain, [n], values);
                else PcbFormat.WriteSplineBody(writer, domain, [n], [[]], [values]);
            });

        var error = Assert.Throws<InvalidDataException>(() => Load(kind.Split(' ')[0], _path));
        Assert.Contains("limit is 2 GB", error.Message);
    }

    [Fact]
    public void MatrixLimitCountsEveryPiece()
    {
        ModelFile.CheckMatrixSize([[16_383]]);
        Assert.Throws<InvalidDataException>(() => ModelFile.CheckMatrixSize([[16_384]]));
        Assert.Throws<InvalidDataException>(() => ModelFile.CheckMatrixSize([[10_000], [10_000], [10_000]]));
    }
}
