namespace ChebyshevSharp.Tests;

public sealed class StateIntegrityTests : IDisposable
{
    private readonly DirectoryInfo _directory = Directory.CreateTempSubdirectory();
    public void Dispose() => _directory.Delete(true);

    [Theory]
    [InlineData("json")]
    [InlineData("binary")]
    public void SaveRejectsNamedPipe(string format)
    {
        if (OperatingSystem.IsWindows()) return;
        string path = Path.Combine(_directory.FullName, "fit");
        var start = new System.Diagnostics.ProcessStartInfo("mkfifo") { ArgumentList = { path } };
        using var mkfifo = System.Diagnostics.Process.Start(start)!;
        mkfifo.WaitForExit();
        Assert.Equal(0, mkfifo.ExitCode);

        // Keep a reader attached so a regression fails instead of hanging.
        using var pipe = File.Open(path, FileMode.Open, FileAccess.ReadWrite, FileShare.ReadWrite | FileShare.Delete);
        var fit = new ChebyshevApproximation((p, _) => p[0], 1, [[0, 1]], [4]);
        fit.Build(false);
        Assert.ThrowsAny<IOException>(() => fit.Save(path, format));
        using var original = File.Open(path, FileMode.Open, FileAccess.ReadWrite, FileShare.ReadWrite | FileShare.Delete);
        Assert.False(original.CanSeek);
    }

    [Theory]
    [InlineData("missing/../fit")]
    [InlineData("plain/../fit")]
    [InlineData("fit/.")]
    [InlineData("fit/")]
    public void InvalidSavePathCannotReplaceExistingFile(string route)
    {
        if (OperatingSystem.IsWindows()) return;
        string target = Path.Combine(_directory.FullName, "fit");
        File.WriteAllText(target, "keep");
        File.WriteAllText(Path.Combine(_directory.FullName, "plain"), "file");
        var fit = new ChebyshevApproximation((p, _) => p[0], 1, [[0, 1]], [4]);
        fit.Build(false);
        Assert.ThrowsAny<IOException>(() => fit.Save(Path.Combine(_directory.FullName, route)));
        Assert.Equal("keep", File.ReadAllText(target));
    }

    [Theory]
    [InlineData("dense")]
    [InlineData("spline")]
    [InlineData("slider")]
    [InlineData("tt")]
    public void JsonSaveLeavesExistingReadersOnPreviousFit(string kind)
    {
        var path = Path.Combine(_directory.FullName, "fit.json");
        double[][] domain = [[-1, 1], [-1, 1]];
        static double Sum(double[] p, object? _) => p.Sum();

        void Check(Action save, Action<string> describe, Func<string?> reload)
        {
            describe("original");
            save();
            string original = File.ReadAllText(path);
            using var stream = File.Open(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            describe("updated");
            save();
            Assert.Equal("updated", reload());
            using var reader = new StreamReader(stream);
            Assert.Equal(original, reader.ReadToEnd());
        }

        switch (kind)
        {
            case "dense":
                var dense = new ChebyshevApproximation(Sum, 2, domain, [4, 4]);
                dense.Build(false);
                Check(() => dense.Save(path), dense.SetDescriptor, () => ChebyshevApproximation.Load(path).GetDescriptor());
                break;
            case "spline":
                var spline = new ChebyshevSpline(Sum, 2, domain, [4, 4], [[0], []]);
                spline.Build(false);
                Check(() => spline.Save(path), spline.SetDescriptor, () => ChebyshevSpline.Load(path).GetDescriptor());
                break;
            case "slider":
                var slider = new ChebyshevSlider(Sum, 2, domain, [4, 4], [[0], [1]], [0, 0]);
                slider.Build(false);
                Check(() => slider.Save(path), slider.SetDescriptor, () => ChebyshevSlider.Load(path).GetDescriptor());
                break;
            case "tt":
                var tt = new ChebyshevTT(p => p.Sum(), 2, domain, [4, 4]);
                tt.Build(false, method: "svd");
                Check(() => tt.Save(path), tt.SetDescriptor, () => ChebyshevTT.Load(path).GetDescriptor());
                break;
        }
    }

    [Fact]
    public void CoincidentRootsCannotLeaveASaveableModel()
    {
        const double lo = 1.7e9;
        var fit = new ChebyshevApproximation((_, _) => 1, 1, [[lo, Math.BitIncrement(lo)]], [4]);
        Assert.Throws<ArgumentException>(() => fit.Build(false));
        Assert.False(fit.IsConstructionFinished());
        Assert.Throws<InvalidOperationException>(() => fit.Save(Path.Combine(_directory.FullName, "bad.pcb"), "binary"));
        Assert.Throws<InvalidOperationException>(() => fit.Eval([lo]));
    }

    [Fact]
    public void FailedSvdRebuildKeepsCrossFitAndDiagnostics()
    {
        bool fail = false;
        var tt = new ChebyshevTT(p => fail ? throw new ArithmeticException() : p.Sum(),
            2, [[-1, 1], [-1, 1]], [4, 4]);
        tt.Build(false, seed: 42);
        var report = tt.CrossDiagnostics;
        Assert.NotNull(report);
        fail = true;
        Assert.Throws<ArithmeticException>(() => tt.Build(false, method: "svd"));
        Assert.Equal("cross", tt.Method);
        Assert.Same(report, tt.CrossDiagnostics);
        Assert.Equal(0.75, tt.Eval([0.25, 0.5]), 10);
    }
}
