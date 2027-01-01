namespace ChebyshevSharp.Tests;

public class NumericalContractTests
{
    private static double T3(double x) => x * (4 * x * x - 3);

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void AdaptiveValidationStaysInsideOpenDomain(int dimensions)
    {
        double F(double[] p)
        {
            Assert.All(p, x => Assert.InRange(x, double.Epsilon, Math.BitDecrement(1.0)));
            return p.Sum();
        }
        var a = new ChebyshevApproximation(F,
            Enumerable.Range(0, dimensions).Select(_ => new[] { 0.0, 1.0 }).ToArray(),
            errorThreshold: 1e-6, maxN: dimensions == 1 ? 3 : 12);
        a.Build();
        Assert.Equal(0.25 * dimensions, a.Eval(Enumerable.Repeat(0.25, dimensions).ToArray()), 12);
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
    public void AdaptiveSplineCountsAllCalls()
    {
        int calls = 0;
        var spline = new ChebyshevSpline(p => { calls++; return p[0]; },
            [[-1, 1]], new int?[] { null }, [[0]], errorThreshold: 1e-6);
        spline.Build();
        Assert.Equal(calls, spline.TotalBuildEvals);
    }

    [Theory]
    [InlineData(4, 11)]
    [InlineData(11, 4)]
    public void ReducedFactorsReconstructRankDeficientMatrix(int m, int n)
    {
        var a = MathNet.Numerics.LinearAlgebra.Double.DenseMatrix.Create(m, n, (i, j) => i + j * 2);
        var (u, s, vt) = Internal.MatrixFactorization.ThinSvd(a);
        Assert.Equal(Math.Min(m, n), u.ColumnCount);
        Assert.Equal(Math.Min(m, n), vt.RowCount);
        var diagonal = MathNet.Numerics.LinearAlgebra.Double.DenseMatrix.OfDiagonalVector(s);
        Assert.True((a - u * diagonal * vt).FrobeniusNorm() < 1e-12);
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

    [Fact]
    public void CappedGridChecksOffNodeValues()
    {
        // T3 vanishes at all three roots but T3(1) = 1.
        var a = new ChebyshevApproximation(p => T3(p[0]), [[-1, 1]], errorThreshold: 1e-8, maxN: 3);
        a.Build();
        Assert.NotNull(a.BuildWarning);
        Assert.True(a.ErrorEstimate() >= 0.99);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void HiddenModesRefineWithoutRepeatingProbes(int dim)
    {
        var seen = new List<double>();
        double F(double[] p) { seen.Add(p[0]); return p.Aggregate(1.0, (v, x) => v * T3(x)); }
        var a = new ChebyshevApproximation(F,
            Enumerable.Range(0, dim).Select(_ => new[] { -1.0, 1.0 }).ToArray(), errorThreshold: 1e-8, maxN: 12);
        a.Build();
        Assert.Equal(1, a.Eval(Enumerable.Repeat(1.0, dim).ToArray()), 10);
        Assert.Equal(seen.Count, a.NEvaluations);
        if (dim == 1) Assert.Equal(seen.Count, seen.Distinct().Count());
    }

    [Fact]
    public void MixedGridRejectsInvalidCount() =>
        Assert.Throws<ArgumentException>(() => new ChebyshevApproximation(_ => 0,
            [[-1, 1], [-1, 1]], new int?[] { 0, null }, errorThreshold: 1e-4));

    [Theory]
    [InlineData(1e-16)]
    [InlineData(1e-200)]
    [InlineData(1e160)]
    public void CrossBuildDoesNotDependOnFunctionScale(double scale)
    {
        static double F(double[] x) => Math.Exp(0.4 * x[0] * x[1]) + Math.Sin(x[1] + 2 * x[2]) * x[0];
        var fit = new ChebyshevTT(x => scale * F(x), [[-1, 1], [-1, 1], [-1, 1]], [9, 9, 9],
            maxRank: 8, tolerance: 1e-8);
        fit.Build(1);
        double[] point = [0.3, -0.7, 0.6];
        Assert.Equal("tolerance", fit.CrossDiagnostics!.StopReason);
        Assert.Equal(F(point), fit.Eval(point) / scale, 1e-4);
    }

    [Theory]
    [InlineData(6, 3)]
    [InlineData(3, 6)]
    [InlineData(4, 4)]
    public void FactorizationsReconstructAtExtremeScales(int rows, int columns)
    {
        var unit = MathNet.Numerics.LinearAlgebra.Double.DenseMatrix.Create(
            rows, columns, (i, j) => Math.Cos(1 + 3 * i + 5 * j * j));
        foreach (double scale in new[] { 1e-170, 1e-20, 1.0, 1e170 })
        {
            var a = unit * scale;
            var (u, s, vt) = Internal.MatrixFactorization.ThinSvd(a);
            var (q, r) = Internal.MatrixFactorization.ReducedQr(a);
            var svdError = (u.Multiply(s[0] / scale) * (vt.MapIndexed((i, _, v) => v * (s[i] / s[0])))) - unit;
            Assert.True(svdError.Enumerate().Max(Math.Abs) < 1e-13);
            Assert.True((q * (r / scale) - unit).Enumerate().Max(Math.Abs) < 1e-13);
        }
    }

    [Fact]
    public void WeakRankTwoModeSurvivesTightTolerance()
    {
        var t = new ChebyshevTT(p => 1 + 8e-13 * p[0] * p[1],
            [[-1, 1], [-1, 1]], [6, 6], maxRank: 2, tolerance: 1e-14);
        t.Build(2);
        Assert.Equal(1.6e-12, t.Eval([1, 1]) - t.Eval([1, -1]), tolerance: 2e-14);
        Assert.Equal("tolerance", t.CrossDiagnostics!.StopReason);
    }

    private static ChebyshevTT Model(int rank)
    {
        var t = new ChebyshevTT(p => p.Sum(), [[-1, 1], [-1, 1]], [5, 5],
            maxRank: rank, maxDerivativeOrder: 1);
        t.Build(method: "svd");
        return t.Reorder([1, 0]);
    }

    [Fact]
    public void DerivedTrainsKeepTheDerivativeLimit()
    {
        var a = Model(2);
        var b = Model(5);
        foreach (var t in new[] { a * 2, a + b, a - b, a.Extrude((1, [0, 1], 3)), a.Slice((0, 0.2)) })
            Assert.Equal(1, t.MaxDerivativeOrder);
    }

    [Theory]
    [InlineData(3)]
    [InlineData(4)]
    public void TrainsDifferentiateUpToTheGivenOrder(int order)
    {
        var t = new ChebyshevTT(p => Math.Pow(p[0], 5) * p[1], [[0, 2], [1, 3]], [7, 3], maxDerivativeOrder: order);
        t.Build();
        double expected = (order == 3 ? 60 * 1.5 * 1.5 : 120 * 1.5) * 2.5;
        Assert.Equal(expected, t.Reorder([1, 0]).Eval([1.5, 2.5], [order, 0]), tolerance: 1e-8);
        Assert.Equal(expected, t.Eval([1.5, 2.5], t.GetDerivativeId([order, 0])), tolerance: 1e-8);
        Assert.Throws<ArgumentOutOfRangeException>(() => t.Eval([1.5, 2.5], [order + 1, 0]));
    }

    [Fact]
    public void BinaryOperationsKeepLargerRankBudget()
    {
        var a = Model(2);
        var b = Model(5);
        Assert.Equal(5, (a + b).MaxRank);
        Assert.Equal(5, (a - b).MaxRank);
        a.AddInPlace(b);
        Assert.Equal(5, a.MaxRank);
        var c = Model(2);
        c.SubInPlace(b);
        Assert.Equal(5, c.MaxRank);
    }

    [Theory]
    [InlineData(3, 3)]
    [InlineData(-1, 3)]
    [InlineData(0, 1)]
    public void ReorderedExtrusionValidatesAxisAndCount(int axis, int n) =>
        Assert.ThrowsAny<ArgumentException>(() => Model(2).Extrude((axis, [0, 1], n)));

    [Theory]
    [InlineData("dense")]
    [InlineData("spline")]
    [InlineData("slider")]
    [InlineData("tt")]
    public void DomainArithmeticAcceptsRoundingOnly(string kind)
    {
        void Add(double hi)
        {
            double[][] D(double end) => [[100, end], [0, 1]];
            static double F(double[] x) => x.Sum();
            int[] nodes = [4, 4];
            switch (kind)
            {
                case "dense":
                    ChebyshevApproximation A(double end) => new(F, D(end), nodes);
                    var a = A(200); var b = A(hi); a.Build(); b.Build(); _ = a + b;
                    break;
                case "spline":
                    ChebyshevSpline S(double end) => new(F, D(end), nodes, [[], []]);
                    var s = S(200); var t = S(hi); s.Build(); t.Build(); _ = s + t;
                    break;
                case "slider":
                    ChebyshevSlider L(double end) => new(F, D(end), nodes, [[0], [1]], [150, 0.5]);
                    var l = L(200); var m = L(hi); l.Build(); m.Build(); _ = l + m;
                    break;
                default:
                    ChebyshevTT T(double end) => new(x => x.Sum(), D(end), nodes);
                    var u = T(200); var v = T(hi); u.Build(0); v.Build(0);
                    _ = u + v;
                    _ = u.InnerProduct(v);
                    break;
            }
        }
        Add(Math.BitIncrement(200));
        var ex = Record.Exception(() => Add(200.001));
        Assert.NotNull(ex);
        Assert.Contains("domain", ex.Message, StringComparison.OrdinalIgnoreCase);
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

    [Fact]
    public void RectangularUnfoldingAvoidsSquareWorkspace()
    {
        // At the first split the tensor has four rows and 512 columns.
        static double Root(int i, int n) => -Math.Cos(Math.PI * (i + 0.5) / n);
        double[] values = Enumerable.Range(0, 2048).Select(i =>
            Root(i / 512, 4) + Root(i / 32 % 16, 16) * Root(i % 32, 32)).ToArray();
        var before = GC.GetAllocatedBytesForCurrentThread();
        var t = ChebyshevTT.FromValues(values, [[-1, 1], [-1, 1], [-1, 1]], [4, 16, 32], maxRank: 3);
        long bytes = GC.GetAllocatedBytesForCurrentThread() - before;
        Assert.Equal(0.22, t.Eval([0.3, -0.2, 0.4]), 11);
        Assert.True(bytes < 512 * 512 * sizeof(double), $"Allocated {bytes} bytes");
    }
}
