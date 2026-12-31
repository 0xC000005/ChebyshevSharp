namespace ChebyshevSharp.Tests;

public sealed class StateIntegrityTests : IDisposable
{
    private readonly DirectoryInfo _directory = Directory.CreateTempSubdirectory();
    public void Dispose() => _directory.Delete(true);

    [Theory]
    [InlineData("json")]
    [InlineData("binary")]
    public void SaveRejectsAmbiguousPathsBeforeOpeningTheFile(string format)
    {
        string root = _directory.FullName;
        string target = Path.Combine(root, "fit");
        File.WriteAllText(target, "keep");
        File.WriteAllText(Path.Combine(root, "plain"), "file");
        var fit = new ChebyshevApproximation((p, _) => p[0], 1, [[0, 1]], [4]);
        fit.Build(false);

        foreach (string route in new[] { "missing/../fit", "plain/../fit", "fit/.", "fit/" })
        {
            Assert.ThrowsAny<IOException>(() => fit.Save(Path.Combine(root, route), format));
            Assert.Equal("keep", File.ReadAllText(target));
        }
    }

    [Theory]
    [InlineData("json")]
    [InlineData("binary")]
    public void SaveCannotRedirectThroughParentOfDirectoryLink(string format)
    {
        if (OperatingSystem.IsWindows()) return; // Creating a link can require elevation.
        var sub = _directory.CreateSubdirectory("real/sub");
        string alias = Path.Combine(_directory.FullName, "alias");
        Directory.CreateSymbolicLink(alias, sub.FullName);
        string decoy = Path.Combine(_directory.FullName, "fit");
        string target = Path.Combine(sub.Parent!.FullName, "fit");
        File.WriteAllText(decoy, "unrelated");
        File.WriteAllText(target, "original");
        var fit = new ChebyshevApproximation((p, _) => p[0], 1, [[0, 1]], [4]);
        fit.Build(false);

        Assert.ThrowsAny<IOException>(() => fit.Save(Path.Combine(alias, "..", "fit"), format));
        Assert.Equal("unrelated", File.ReadAllText(decoy));
        Assert.Equal("original", File.ReadAllText(target));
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
        static double Sum(double[] p, object? _) => p.Sum();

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
