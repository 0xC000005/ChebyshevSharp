using MathNet.Numerics.LinearAlgebra;
using MathNet.Numerics.LinearAlgebra.Double;
using MathNet.Numerics.LinearAlgebra.Factorization;

namespace ChebyshevSharp.Internal;

internal static class MatrixFactorization
{
    // Factor the tall orientation A = QR, then decompose only the square R.
    // Undo transposition for wide unfoldings without forming a long-side square.
    internal static (Matrix<double> U, Vector<double> S, Matrix<double> VT) ThinSvd(Matrix<double> matrix)
    {
        (matrix, double scale) = UnitScale(matrix);
        if (matrix.RowCount == matrix.ColumnCount)
        {
            var square = matrix.Svd(true);
            return (square.U, square.S * scale, square.VT);
        }

        bool wide = matrix.RowCount < matrix.ColumnCount;
        var qr = (wide ? matrix.Transpose() : matrix).QR(QRMethod.Thin);
        var svd = qr.R.Svd(true);
        var tallU = qr.Q * svd.U;
        return wide
            ? (svd.VT.Transpose(), svd.S * scale, tallU.Transpose())
            : (tallU, svd.S * scale, svd.VT);
    }

    internal static (Matrix<double> Q, Matrix<double> R) ReducedQr(DenseMatrix matrix)
    {
        if (matrix.RowCount >= matrix.ColumnCount)
        {
            var (unit, scale) = UnitScale(matrix);
            var qr = unit.QR(QRMethod.Thin);
            return (qr.Q, qr.R * scale);
        }

        // MathNet's dense QR rejects wide matrices. NumPy's reduced QR accepts
        // them and returns Q(m x m), R(m x n). Use the equivalent thin SVD
        // factorization Q = U, R = S * V^T for that shape.
        var svd = ThinSvd(matrix);
        int rankDim = svd.S.Count;
        var r = DenseMatrix.Create(rankDim, matrix.ColumnCount, 0.0);
        for (int i = 0; i < rankDim; i++)
            for (int j = 0; j < matrix.ColumnCount; j++)
                r.At(i, j, svd.S[i] * svd.VT[i, j]);

        return (svd.U, r);
    }

    // MathNet's factorizations use absolute cutoffs and unscaled squares.
    private static (Matrix<double> Unit, double Scale) UnitScale(Matrix<double> matrix)
    {
        double scale = matrix.Enumerate().Max(Math.Abs);
        if (scale == 0) scale = 1;
        return (matrix.Map(v => v / scale), scale);
    }
}
