namespace ChebyshevSharp.Internal;

/// <summary>
/// Internal kernel for Tensor Train extrusion / slicing / materialization
/// (Extrude, Slice, ToDense, FromValuesTtSvd).
/// </summary>
internal static class TensorTrainExtrude
{
    /// <summary>
    /// TT-SVD decomposition of a precomputed dense tensor. Mirror of Python's
    /// <c>_tt_svd_from_tensor</c> (tensor_train.py:636).
    /// Returns value cores (function values at Chebyshev nodes along axis 1).
    /// </summary>
    /// <param name="tensor">Flat row-major dense tensor of shape <paramref name="nNodes"/>.</param>
    /// <param name="nNodes">Per-dimension grid sizes.</param>
    /// <param name="maxRank">Cap on TT rank.</param>
    /// <param name="tol">Singular value truncation tolerance relative to sigma_max.</param>
    /// <returns>The cores, and whether <paramref name="maxRank"/> dropped singular values above the tolerance.</returns>
    internal static (TensorTrainKernel.TtCore[] Cores, bool Capped) FromValuesTtSvd(
        double[] tensor, int[] nNodes, int maxRank, double tol)
    {
        int d = nNodes.Length;
        var cores = new TensorTrainKernel.TtCore[d];
        double[] C = tensor;
        int rPrev = 1;
        bool capped = false;

        for (int k = 0; k < d - 1; k++)
        {
            int rows = TensorShape.Length([rPrev, nNodes[k]], nameof(FromValuesTtSvd));
            int cols = C.Length / rows;
            // Build MathNet matrix from C (flat row-major)
            var Cm = MathNet.Numerics.LinearAlgebra.Double.DenseMatrix.Create(rows, cols, 0.0);
            for (int i = 0; i < rows; i++)
                for (int j = 0; j < cols; j++)
                    Cm.At(i, j, C[i * cols + j]);

            var svd = MatrixFactorization.ThinSvd(Cm);
            var U = svd.U;     // (rows, min)
            var S = svd.S;     // (min)
            var Vt = svd.VT;   // (min, cols)

            int sLen = S.Count;
            int rank = Math.Min(maxRank, sLen);
            double sMax = sLen > 0 ? S[0] : 0.0;
            if (sMax > 0)
            {
                int eff = 0;
                for (int i = 0; i < sLen; i++) if (S[i] > tol * sMax) eff++;
                capped |= eff > maxRank;
                rank = Math.Max(1, Math.Min(rank, eff));
            }
            else
            {
                rank = Math.Max(1, rank);
            }

            // Pack new core_k from U[:, :rank] reshaped (rPrev, n_k, rank).
            var core = new TensorTrainKernel.TtCore(rPrev, nNodes[k], rank);
            for (int i = 0; i < rPrev; i++)
                for (int p = 0; p < nNodes[k]; p++)
                    for (int r = 0; r < rank; r++)
                        core[i, p, r] = U[i * nNodes[k] + p, r];
            cores[k] = core;

            // C = diag(S[:rank]) @ Vt[:rank, :]
            int newCLength = TensorShape.Length([rank, cols], nameof(FromValuesTtSvd));
            var newC = new double[newCLength];
            for (int r = 0; r < rank; r++)
                for (int j = 0; j < cols; j++)
                    newC[r * cols + j] = S[r] * Vt[r, j];
            C = newC;
            rPrev = rank;
        }

        // Last core: shape (rPrev, n_{d-1}, 1)
        var lastCore = new TensorTrainKernel.TtCore(rPrev, nNodes[d - 1], 1);
        for (int i = 0; i < rPrev; i++)
            for (int p = 0; p < nNodes[d - 1]; p++)
                lastCore[i, p, 0] = C[i * nNodes[d - 1] + p];
        cores[d - 1] = lastCore;
        return (cores, capped);
    }

    /// <summary>
    /// Materialize the TT chain into a flat row-major dense tensor of length Π nNodes.
    /// Converts coefficient cores to value cores first, then chains contractions.
    /// Mirror of Python's <c>ChebyshevTT.to_dense</c> (tensor_train.py:1637).
    /// </summary>
    internal static double[] ToDenseEinsumChain(TensorTrainKernel.TtCore[] coeffCores, int[] nNodes)
    {
        // Convert all coefficient cores to value cores.
        var valueCores = new TensorTrainKernel.TtCore[coeffCores.Length];
        for (int i = 0; i < coeffCores.Length; i++)
            valueCores[i] = TensorTrainKernel.CoeffCoreToValueCore(coeffCores[i]);
        return TensorTrainKernel.ReconstructDense(valueCores, nNodes);
    }

    /// <summary>
    /// Insert a constant rank-preserving core at position <paramref name="dim"/>
    /// into a TT. The new core encodes the constant function 1 in DCT-II
    /// coefficient space (only c_0 = 1.0 is set; the core is rank-preserving:
    /// new_core[i, 0, i] = 1.0 for all i).
    /// Mirror of Python's <c>_extrude_tt_core</c>.
    /// </summary>
    internal static TensorTrainKernel.TtCore[] ExtrudeCores(
        TensorTrainKernel.TtCore[] coeffCores, int dim, int nNew)
    {
        int d = coeffCores.Length;
        if (dim < 0 || dim > d)
            throw new ArgumentOutOfRangeException(nameof(dim),
                $"dim={dim} out of range [0, {d}]");
        if (nNew < 2)
            throw new ArgumentException($"newN must be >= 2, got {nNew}", nameof(nNew));

        // Determine rank at insertion boundary.
        int rAt;
        if (dim == 0) rAt = 1;
        else if (dim == d) rAt = 1;
        else rAt = coeffCores[dim - 1].RRight;

        var newCore = new TensorTrainKernel.TtCore(rAt, nNew, rAt);
        for (int i = 0; i < rAt; i++)
            newCore[i, 0, i] = 1.0;

        var result = new TensorTrainKernel.TtCore[d + 1];
        for (int k = 0; k < dim; k++) result[k] = coeffCores[k].Copy();
        result[dim] = newCore;
        for (int k = dim; k < d; k++) result[k + 1] = coeffCores[k].Copy();
        return result;
    }

    /// <summary>
    /// Fix dimension <paramref name="dim"/> at <paramref name="value"/> by barycentric interpolation.
    /// Mirror of Python's <c>_slice_tt_core</c>.
    /// </summary>
    internal static TensorTrainKernel.TtCore[] SliceCores(
        TensorTrainKernel.TtCore[] coeffCores, int dim, double value, double[] nodes)
    {
        var (exactIdx, basis) = BarycentricKernel.InterpolationBasis(value, nodes);
        if (basis is null)
        {
            basis = new double[nodes.Length];
            basis[exactIdx] = 1.0;
        }
        return ContractCore(coeffCores, dim, basis);
    }

    /// <summary>
    /// Sum the values along <paramref name="dim"/> with the given weights. The matrix that replaces
    /// the core is absorbed into the right neighbor, or into the left one for the last core.
    /// </summary>
    internal static TensorTrainKernel.TtCore[] ContractCore(
        TensorTrainKernel.TtCore[] coeffCores, int dim, double[] weights)
    {
        double[,] M = Calculus.IntegrateTtAlongDim(
            TensorTrainKernel.CoeffCoreToValueCore(coeffCores[dim]), weights);
        double[,] errors = Calculus.IntegrateTtAlongDim(
            FiberSizes(coeffCores[dim], ExtrudeSlice.RoundingLevel), ExtrudeSlice.ErrorWeights(weights));

        bool last = dim == coeffCores.Length - 1;
        int kept = last ? dim - 1 : dim + 1;
        var neighbor = coeffCores[kept];
        var sizes = FiberSizes(neighbor, 1.0);
        var absorbed = last ? AbsorbRight(neighbor, M) : AbsorbLeft(M, neighbor);
        ExtrudeSlice.ClearRounding(
            absorbed.Data, (last ? AbsorbRight(sizes, errors) : AbsorbLeft(errors, sizes)).Data);

        var result = new List<TensorTrainKernel.TtCore>();
        for (int k = 0; k < coeffCores.Length; k++)
            if (k != dim)
                result.Add(k == kept ? absorbed : coeffCores[k].Copy());
        return result.ToArray();
    }

    /// <summary>
    /// Replace every coefficient by <paramref name="level"/> times the sum of the absolute values in
    /// its fiber, which bounds the values of that Chebyshev series.
    /// </summary>
    private static TensorTrainKernel.TtCore FiberSizes(TensorTrainKernel.TtCore core, double level)
    {
        var result = new TensorTrainKernel.TtCore(core.RLeft, core.NNodes, core.RRight);
        for (int i = 0; i < core.RLeft; i++)
            for (int k = 0; k < core.RRight; k++)
            {
                double size = 0;
                for (int j = 0; j < core.NNodes; j++)
                    size += level * Math.Abs(core[i, j, k]);
                for (int j = 0; j < core.NNodes; j++)
                    result[i, j, k] = size;
            }
        return result;
    }

    /// <summary><c>result[l, j, s] = Σ_r M[l, r] * core[r, j, s]</c>.</summary>
    private static TensorTrainKernel.TtCore AbsorbLeft(double[,] M, TensorTrainKernel.TtCore core)
    {
        var result = new TensorTrainKernel.TtCore(M.GetLength(0), core.NNodes, core.RRight);
        for (int l = 0; l < result.RLeft; l++)
            for (int j = 0; j < result.NNodes; j++)
                for (int s = 0; s < result.RRight; s++)
                {
                    double sum = 0;
                    for (int r = 0; r < core.RLeft; r++)
                        sum += M[l, r] * core[r, j, s];
                    result[l, j, s] = sum;
                }
        return result;
    }

    /// <summary><c>result[l, j, s] = Σ_r core[l, j, r] * M[r, s]</c>.</summary>
    private static TensorTrainKernel.TtCore AbsorbRight(TensorTrainKernel.TtCore core, double[,] M)
    {
        var result = new TensorTrainKernel.TtCore(core.RLeft, core.NNodes, M.GetLength(1));
        for (int l = 0; l < result.RLeft; l++)
            for (int j = 0; j < result.NNodes; j++)
                for (int s = 0; s < result.RRight; s++)
                {
                    double sum = 0;
                    for (int r = 0; r < core.RRight; r++)
                        sum += core[l, j, r] * M[r, s];
                    result[l, j, s] = sum;
                }
        return result;
    }
}
