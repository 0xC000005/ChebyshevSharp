namespace ChebyshevSharp.Tests;

public sealed class StateIntegrityTests : IDisposable
{
    private readonly DirectoryInfo _directory = Directory.CreateTempSubdirectory();
    public void Dispose() => _directory.Delete(true);

    [Theory]
    [InlineData("json")]
    [InlineData("binary")]
    public void SaveAcceptsParentFolderPath(string format)
    {
        _directory.CreateSubdirectory("app");
        _directory.CreateSubdirectory("models");
        var fit = new ChebyshevApproximation(p => p[0], [[0, 1]], [4]);
        fit.Build();
        fit.Save(Path.Combine(_directory.FullName, "app", "..", "models", "fit"), format);
        string saved = Path.Combine(_directory.FullName, "models", "fit");
        Assert.Equal(0.25, ChebyshevApproximation.Load(saved).Eval([0.25]), 12);
    }

    [Fact]
    public void BinarySaveSerializesOnce()
    {
        int writes = 0;
        string path = Path.Combine(_directory.FullName, "fit.pcb");
        Internal.ModelFile.WriteBinary(path, writer => writer.Write(++writes));
        Assert.Equal(1, writes);
        Assert.Equal(1, BitConverter.ToInt32(File.ReadAllBytes(path)));
    }

    [Theory]
    [InlineData("dense")]
    [InlineData("spline")]
    [InlineData("slider")]
    [InlineData("tt")]
    public void JsonSaveReplacesPreviousFit(string kind)
    {
        var path = Path.Combine(_directory.FullName, "fit.json");
        double[][] domain = [[-1, 1], [-1, 1]];
        static double Sum(double[] p) => p.Sum();

        void Check(Action save, Action<string> describe, Func<string?> reload)
        {
            // The second file is shorter, so leftover bytes would break the reload.
            describe("a longer original descriptor");
            save();
            describe("updated");
            save();
            Assert.Equal("updated", reload());
        }

        switch (kind)
        {
            case "dense":
                var dense = new ChebyshevApproximation(Sum, domain, [4, 4]);
                dense.Build();
                Check(() => dense.Save(path), text => dense.Descriptor = text, () => ChebyshevApproximation.Load(path).Descriptor);
                break;
            case "spline":
                var spline = new ChebyshevSpline(Sum, domain, [4, 4], [[0], []]);
                spline.Build();
                Check(() => spline.Save(path), text => spline.Descriptor = text, () => ChebyshevSpline.Load(path).Descriptor);
                break;
            case "slider":
                var slider = new ChebyshevSlider(Sum, domain, [4, 4], [[0], [1]], [0, 0]);
                slider.Build();
                Check(() => slider.Save(path), text => slider.Descriptor = text, () => ChebyshevSlider.Load(path).Descriptor);
                break;
            case "tt":
                var tt = new ChebyshevTT(p => p.Sum(), domain, [4, 4]);
                tt.Build(method: "svd");
                Check(() => tt.Save(path), text => tt.Descriptor = text, () => ChebyshevTT.Load(path).Descriptor);
                break;
        }
    }

    [Fact]
    public void CoincidentRootsCannotLeaveASaveableModel()
    {
        const double lo = 1.7e9;
        var fit = new ChebyshevApproximation(_ => 1, [[lo, Math.BitIncrement(lo)]], [4]);
        Assert.Throws<ArgumentException>(() => fit.Build());
        Assert.False(fit.Built);
        Assert.Throws<InvalidOperationException>(() => fit.Save(Path.Combine(_directory.FullName, "bad.pcb"), "binary"));
        Assert.Throws<InvalidOperationException>(() => fit.Eval([lo]));
    }

    [Fact]
    public void FailedSvdRebuildKeepsCrossFitAndDiagnostics()
    {
        bool fail = false;
        var tt = new ChebyshevTT(p => fail ? throw new ArithmeticException() : p.Sum(),
            [[-1, 1], [-1, 1]], [4, 4]);
        tt.Build(seed: 42);
        var report = tt.CrossDiagnostics;
        Assert.NotNull(report);
        fail = true;
        Assert.Throws<ArithmeticException>(() => tt.Build(method: "svd"));
        Assert.Equal("cross", tt.Method);
        Assert.Same(report, tt.CrossDiagnostics);
        Assert.Equal(0.75, tt.Eval([0.25, 0.5]), 10);
    }
}
