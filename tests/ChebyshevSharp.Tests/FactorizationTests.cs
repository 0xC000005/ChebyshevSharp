using ChebyshevSharp.Internal;

namespace ChebyshevSharp.Tests;

public class FactorizationTests
{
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

    [Fact]
    public void RowSwapsRecoverIndependentDirections()
    {
        // Pivoted QR alone gives volume 240. Two exchanges reach 308,
        // the largest absolute determinant among the 20 three-row subsets.
        double[,] a = { { 6, -6, 4 }, { -3, 6, -5 }, { 6, -1, 3 },
                         { 5, 3, -3 }, { -2, -5, 5 }, { 6, -6, -1 } };
        var rows = TensorTrainKernel.Maxvol(a);
        int i = rows[0], j = rows[1], k = rows[2];
        double Minor(int x, int y) => a[j, x] * a[k, y] - a[j, y] * a[k, x];
        double det = a[i, 0] * Minor(1, 2) - a[i, 1] * Minor(0, 2) + a[i, 2] * Minor(0, 1);
        Assert.Equal(308, Math.Abs(det));
    }

    [Fact]
    public void OrthogonalizationPreservesValuesAndRelativeResidual()
    {
        // Outer product [1, 2] x [3, 0]. Against [1, 2] x [3, 4] the common
        // first factor cancels in the Frobenius ratio, giving 4/5.
        TensorTrainKernel.TtCore[] cores = [new(1, 2, 1, [1, 2]), new(1, 2, 1, [3, 0])];
        double[] target = [3, 4, 6, 8];
        double Residual() => Math.Sqrt(TensorTrainKernel.ReconstructDense(cores, [2, 2])
            .Zip(target, (x, y) => (x - y) * (x - y)).Sum() / target.Sum(y => y * y));
        Assert.Equal(0.8, Residual(), 12);
        TensorTrainKernel.OrthLeftSweep(cores, 1);
        Assert.Equal(0.8, Residual(), 12);
        TensorTrainKernel.OrthRightSweep(cores, 0);
        Assert.Equal(0.8, Residual(), 12);
    }

    [Theory]
    [InlineData(0.001)]
    [InlineData(1000)]
    public void SvdTruncationIsRelativeToTheLeadingSingularValue(double scale)
    {
        // On the two-point grid the constant and xy modes are orthogonal,
        // with singular values 2 * scale and 0.0002 * scale.
        var (cores, _, _) = TensorTrainKernel.TtSvd(
            p => Enumerable.Range(0, 4).Select(i => scale * (1 + 1e-4 * p[i, 0] * p[i, 1])).ToArray(), [[-1, 1], [-1, 1]], 2, 1e-3);
        Assert.Equal(1, cores[0].RRight);
        foreach (double v in TensorTrainKernel.ReconstructDense(cores, [2, 2]))
            Assert.Equal(1, v / scale, 12);
    }

    [Fact]
    public void PivotInitializationRejectsCollinearRows()
    {
        // The two largest rows are parallel. The small row supplies the missing direction.
        double[,] a = { { 0, 10 }, { 0, 9 }, { 1, 0 } };
        var rows = TensorTrainKernel.Maxvol(a, maxIters: 0);
        Assert.Contains(2, rows);
    }
}
