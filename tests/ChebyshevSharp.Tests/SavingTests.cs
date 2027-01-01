namespace ChebyshevSharp.Tests;

public class SavingTests : IDisposable
{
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
            var a = new ChebyshevApproximation(p => p[0], [[0, 1]], [3]);
            a.Build();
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

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void BinarySaveFollowsRelativeLink(bool existing)
    {
        if (OperatingSystem.IsWindows()) return; // Creating links can require elevation.
        var dir = Directory.CreateTempSubdirectory();
        try
        {
            var target = Path.Combine(dir.CreateSubdirectory("models").FullName, "fit.pcb");
            if (existing) File.WriteAllText(target, "old");
            var link = Path.Combine(dir.FullName, "alias.pcb");
            File.CreateSymbolicLink(link, "models/fit.pcb");
            var a = new ChebyshevApproximation(p => p[0], [[0, 1]], [4]);
            a.Build();
            a.Save(link, "binary");
            Assert.Equal("models/fit.pcb", new FileInfo(link).LinkTarget);
            Assert.Equal(0.25, ChebyshevApproximation.Load(target).Eval([0.25]), 12);
        }
        finally { dir.Delete(true); }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void BinarySaveResolvesParentRelativeToPhysicalDirectory(bool decoyExists)
    {
        if (OperatingSystem.IsWindows()) return; // Creating links can require elevation.
        var dir = Directory.CreateTempSubdirectory();
        try
        {
            var links = dir.CreateSubdirectory("real/links");
            var target = Path.Combine(dir.CreateSubdirectory("real/models").FullName, "fit.pcb");
            File.WriteAllText(target, "old");
            var alias = Directory.CreateSymbolicLink(Path.Combine(dir.FullName, "alias"), "real/links");
            File.CreateSymbolicLink(Path.Combine(links.FullName, "fit.pcb"), "../models/fit.pcb");
            var decoy = Path.Combine(dir.FullName, "models", "fit.pcb");
            if (decoyExists)
            {
                dir.CreateSubdirectory("models");
                File.WriteAllText(decoy, "unrelated");
            }

            var a = new ChebyshevApproximation(p => p[0], [[0, 1]], [4]);
            a.Build();
            var path = Path.Combine(alias.FullName, "fit.pcb");
            a.Save(path, "binary");

            if (decoyExists) Assert.Equal("unrelated", File.ReadAllText(decoy));
            else Assert.False(File.Exists(decoy));
            Assert.Equal("real/links", new DirectoryInfo(alias.FullName).LinkTarget);
            Assert.Equal("../models/fit.pcb", new FileInfo(path).LinkTarget);
            Assert.Equal(0.25, ChebyshevApproximation.Load(target).Eval([0.25]), 12);
        }
        finally { dir.Delete(true); }
    }

    [Fact]
    public void BinarySaveFollowsChainedLinksToNewFileAndRejectsCycles()
    {
        if (OperatingSystem.IsWindows()) return;
        var dir = Directory.CreateTempSubdirectory();
        try
        {
            var links = dir.CreateSubdirectory("real/links");
            var models = dir.CreateSubdirectory("real/models");
            var alias = Directory.CreateSymbolicLink(Path.Combine(dir.FullName, "alias"), links.FullName);
            var path = Path.Combine(dir.FullName, "latest.pcb");
            File.CreateSymbolicLink(path, "alias/fit.pcb");
            File.CreateSymbolicLink(Path.Combine(alias.FullName, "fit.pcb"), "../models/fit.pcb");
            var target = Path.Combine(models.FullName, "fit.pcb");
            Internal.ModelFile.WriteBinary(path, w => w.Write((byte)42));
            Assert.Equal(new byte[] { 42 }, File.ReadAllBytes(target));

            File.Delete(target);
            File.CreateSymbolicLink(target, path);
            Assert.Throws<IOException>(() => Internal.ModelFile.WriteBinary(path, w => w.Write(0)));
            Assert.Equal(path, new FileInfo(target).LinkTarget);
        }
        finally { dir.Delete(true); }
    }

    [Fact]
    public void FailedBinarySerializationLeavesOriginalIntact()
    {
        var dir = Directory.CreateTempSubdirectory();
        string path = Path.Combine(dir.FullName, "fit.pcb");
        try
        {
            File.WriteAllText(path, "previous");
            Assert.Throws<IOException>(() => Internal.ModelFile.WriteBinary(path, writer =>
            {
                writer.Write(42);
                throw new IOException("Failed");
            }));
            Assert.Equal("previous", File.ReadAllText(path));
            Assert.Single(dir.GetFiles());
        }
        finally { dir.Delete(true); }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void FailedBinarySavePreservesPreviousFile(bool spline)
    {
        var dir = Directory.CreateTempSubdirectory();
        string path = Path.Combine(dir.FullName, "fit.pcb");
        try
        {
            Action save;
            double[] values;
            if (spline)
            {
                var s = new ChebyshevSpline(p => p[0], [[-1, 1]], [5], [[0]]);
                s.Build();
                save = () => s.Save(path, "binary");
                values = s.Pieces[^1]!.TensorValuesStorage!;
            }
            else
            {
                var a = new ChebyshevApproximation(p => p[0], [[-1, 1]], [5]);
                a.Build();
                save = () => a.Save(path, "binary");
                values = a.TensorValuesStorage!;
            }
            save();
            byte[] original = File.ReadAllBytes(path);
            values[^1] = double.PositiveInfinity;
            Assert.ThrowsAny<ArgumentException>(save);
            Assert.Equal(original, File.ReadAllBytes(path));
            Assert.Single(dir.GetFiles());
        }
        finally { dir.Delete(true); }
    }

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
    public void SplineJsonRetainsPieceValidationError()
    {
        var s = new ChebyshevSpline(p => 1 / (1 + 400 * p[0] * p[0]), [[-1, 1]],
            new int?[] { null }, [[]], errorThreshold: 1e-8, maxN: 16);
        s.Build();
        double observed = Math.Abs(1 - s.Eval([0.0], [0]));
        Assert.True(observed > 0.7);
        var path = Path.GetTempFileName();
        try
        {
            for (int i = 0; i < 2; i++)
            {
                s.Save(path);
                s = ChebyshevSpline.Load(path);
                Assert.Equal(observed, s.ErrorEstimate(), tolerance: 1e-12);
            }
        }
        finally { File.Delete(path); }
    }
}
