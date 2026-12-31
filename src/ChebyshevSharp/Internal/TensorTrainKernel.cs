using System.Diagnostics;
using MathNet.Numerics.LinearAlgebra;
using MathNet.Numerics.LinearAlgebra.Double;

namespace ChebyshevSharp.Internal;

/// <summary>
/// Internal kernel for Tensor Train decomposition algorithms.
/// Contains maxvol, TT-Cross, and TT-SVD implementations.
/// </summary>
internal static class TensorTrainKernel
{
    // ------------------------------------------------------------------
    // TtCore — lightweight value type for a single TT core
    // ------------------------------------------------------------------

    /// <summary>
    /// A single TT core of shape (rLeft, nNodes, rRight).
    /// Stored as flat row-major double[] for BLAS-friendly access.
    /// </summary>
    internal readonly struct TtCore
    {
        public readonly int RLeft;
        public readonly int NNodes;
        public readonly int RRight;
        public readonly double[] Data;

        public TtCore(int rLeft, int nNodes, int rRight)
        {
            RLeft = rLeft;
            NNodes = nNodes;
            RRight = rRight;
            int length = TensorShape.RequireArrayLength(
                TensorShape.CheckedProduct(new[] { rLeft, nNodes, rRight }, nameof(TtCore)),
                nameof(TtCore),
                new[] { rLeft, nNodes, rRight });
            Data = new double[length];
        }

        public TtCore(int rLeft, int nNodes, int rRight, double[] data)
        {
            RLeft = rLeft;
            NNodes = nNodes;
            RRight = rRight;
            Data = data;
        }

        /// <summary>Row-major indexer: data[i * nNodes * rRight + j * rRight + k].</summary>
        public double this[int i, int j, int k]
        {
            get => Data[i * NNodes * RRight + j * RRight + k];
            set => Data[i * NNodes * RRight + j * RRight + k] = value;
        }

        /// <summary>Total number of elements.</summary>
        public int Size => Data.Length;

        /// <summary>Create a deep copy.</summary>
        public TtCore Copy()
        {
            var copy = new double[Data.Length];
            Array.Copy(Data, copy, Data.Length);
            return new TtCore(RLeft, NNodes, RRight, copy);
        }
    }

    // ------------------------------------------------------------------
    // Maxvol — find rows with approximately maximal volume submatrix
    // ------------------------------------------------------------------

    /// <summary>
    /// Find r rows of a tall (m x r) matrix whose submatrix has approximately maximal |det|.
    /// Phase 1: column-pivoted QR on A^T for initialization.
    /// Phase 2: iterative row-swapping refinement.
    /// </summary>
    internal static int[] Maxvol(double[,] A, double tol = 1.05, int maxIters = 100)
    {
        int m = A.GetLength(0);
        int r = A.GetLength(1);

        if (m <= r)
        {
            var trivial = new int[m];
            for (int i = 0; i < m; i++) trivial[i] = i;
            return trivial;
        }

        // Phase 1: Column-pivoted QR on A^T to get initial r row indices.
        // A^T is (r, m). Column pivoting selects the most linearly independent columns of A^T = rows of A.
        int[] idx = ColumnPivotedQRIndices(A, r);

        // Phase 2: Iterative refinement.
        // B = A * inv(A[idx]) — coefficient matrix of shape (m, r).
        // Solve A[idx]^T * B^T = A^T  →  B^T = inv(A[idx]^T) * A^T  →  B = A * inv(A[idx])
        var aIdx = new double[r, r];
        for (int i = 0; i < r; i++)
            for (int j = 0; j < r; j++)
                aIdx[i, j] = A[idx[i], j];

        var matAIdx = DenseMatrix.OfArray(aIdx);
        var matA = DenseMatrix.OfArray(A);

        Matrix<double> matB;
        try
        {
            // B = A * inv(A[idx])  ↔  B * A[idx] = A  ↔  A[idx]^T * B^T = A^T
            matB = matAIdx.Transpose().Solve(matA.Transpose()).Transpose();
        }
        catch
        {
            return idx;
        }

        double[,] B = matB.ToArray();

        for (int iter = 0; iter < maxIters; iter++)
        {
            // Find argmax|B[i,j]|
            int bestI = 0, bestJ = 0;
            double bestVal = 0;
            for (int i = 0; i < m; i++)
                for (int j = 0; j < r; j++)
                {
                    double v = Math.Abs(B[i, j]);
                    if (v > bestVal) { bestVal = v; bestI = i; bestJ = j; }
                }

            if (bestVal <= tol)
                break;

            // Swap: replace idx[bestJ] with row bestI
            idx[bestJ] = bestI;

            // Rank-1 update of B
            double bij = B[bestI, bestJ];
            double[] colJ = new double[m];
            double[] rowI = new double[r];
            for (int i = 0; i < m; i++) colJ[i] = B[i, bestJ];
            for (int j = 0; j < r; j++) rowI[j] = B[bestI, j];

            for (int i = 0; i < m; i++)
                for (int j = 0; j < r; j++)
                    B[i, j] -= colJ[i] * rowI[j] / bij;

            for (int i = 0; i < m; i++)
                B[i, bestJ] = colJ[i] / bij;
        }

        return idx;
    }

    /// <summary>
    /// Column-pivoted QR on A^T to select the r most linearly independent rows of A.
    /// Uses MathNet's GramSchmid QR with manual pivot tracking.
    /// </summary>
    private static int[] ColumnPivotedQRIndices(double[,] A, int r)
    {
        int m = A.GetLength(0);
        int cols = A.GetLength(1); // = r

        // We need column-pivoted QR of A^T (shape r x m).
        // Column pivoting on A^T selects the m columns (= rows of A) with largest norms.
        // We implement Householder QR with column pivoting manually.
        double[,] At = new double[cols, m]; // A^T
        for (int i = 0; i < m; i++)
            for (int j = 0; j < cols; j++)
                At[j, i] = A[i, j];

        int rows = cols; // rows of A^T = r
        int ncols = m;   // cols of A^T = m
        int minDim = Math.Min(rows, ncols);

        // Work on a copy
        double[,] R = (double[,])At.Clone();
        int[] piv = new int[ncols];
        for (int i = 0; i < ncols; i++) piv[i] = i;

        // Column norms squared
        double[] colNormSq = new double[ncols];
        for (int j = 0; j < ncols; j++)
        {
            double s = 0;
            for (int i = 0; i < rows; i++)
                s += R[i, j] * R[i, j];
            colNormSq[j] = s;
        }

        for (int k = 0; k < minDim; k++)
        {
            // Find pivot: column with max remaining norm
            int pivCol = k;
            double maxNorm = colNormSq[k];
            for (int j = k + 1; j < ncols; j++)
            {
                if (colNormSq[j] > maxNorm)
                {
                    maxNorm = colNormSq[j];
                    pivCol = j;
                }
            }

            // Swap columns k and pivCol
            if (pivCol != k)
            {
                (piv[k], piv[pivCol]) = (piv[pivCol], piv[k]);
                (colNormSq[k], colNormSq[pivCol]) = (colNormSq[pivCol], colNormSq[k]);
                for (int i = 0; i < rows; i++)
                    (R[i, k], R[i, pivCol]) = (R[i, pivCol], R[i, k]);
            }

            // Householder reflection for column k
            double norm = 0;
            for (int i = k; i < rows; i++)
                norm += R[i, k] * R[i, k];
            norm = Math.Sqrt(norm);

            if (norm < 1e-300) continue;

            double sign = R[k, k] >= 0 ? 1.0 : -1.0;
            double alpha = sign * norm;
            double[] v = new double[rows - k];
            v[0] = R[k, k] + alpha;
            for (int i = 1; i < v.Length; i++)
                v[i] = R[k + i, k];

            double vNorm = 0;
            for (int i = 0; i < v.Length; i++)
                vNorm += v[i] * v[i];

            if (vNorm < 1e-300) continue;
            double tau = 2.0 / vNorm;

            // Apply Householder to remaining columns
            for (int j = k; j < ncols; j++)
            {
                double dot = 0;
                for (int i = 0; i < v.Length; i++)
                    dot += v[i] * R[k + i, j];
                for (int i = 0; i < v.Length; i++)
                    R[k + i, j] -= tau * dot * v[i];
            }

            // Update column norms for remaining columns
            for (int j = k + 1; j < ncols; j++)
            {
                double s = 0;
                for (int i = k + 1; i < rows; i++)
                    s += R[i, j] * R[i, j];
                colNormSq[j] = s;
            }
        }

        // First r pivot indices = most linearly independent rows of A
        int[] result = new int[r];
        Array.Copy(piv, result, r);
        return result;
    }

    // ------------------------------------------------------------------
    // TT-Cross — alternating cross approximation with maxvol pivoting
    // ------------------------------------------------------------------

    /// <summary>
    /// Build TT value cores via alternating TT-Cross with maxvol pivoting.
    /// Returns value cores (not coefficient cores) and the number of unique function evaluations.
    /// </summary>
    internal static (TtCore[] Cores, int TotalEvals, CrossDiagnostics Diagnostics) TtCross(
        Func<double[], double> func,
        double[][] grids,
        int maxRank,
        double tol,
        int maxSweeps,
        bool verbose,
        int? seed,
        IProgress<int>? sweepProgress = null)
    {
        var rng = seed.HasValue ? new Random(seed.Value) : new Random();
        int d = grids.Length;
        int[] n = new int[d];
        for (int i = 0; i < d; i++)
        {
            n[i] = grids[i].Length;
            if (n[i] <= 0)
                throw new ArgumentException("Node counts must be positive.", nameof(grids));
        }

        var cache = new Dictionary<TupleKey, double>();

        double EvalFunc(int[] gridIndices)
        {
            var key = new TupleKey(gridIndices);

            if (!cache.TryGetValue(key, out double val))
            {
                double[] point = new double[d];
                for (int dim = 0; dim < d; dim++)
                    point[dim] = grids[dim][gridIndices[dim]];
                val = func(point);
                cache[key] = val;
            }
            return val;
        }

        double EvalTt(TtCore[] cores, int[] gridIndices)
        {
            // Chain of matrix multiplications: result = Π_d core[:, gridIndices[d], :]
            double[] v = new double[1]; v[0] = 1.0;
            for (int dim = 0; dim < d; dim++)
            {
                int rr = cores[dim].RRight;
                double[] vNew = new double[rr];
                int j = gridIndices[dim];
                for (int k = 0; k < rr; k++)
                {
                    double sum = 0;
                    for (int ii = 0; ii < v.Length; ii++)
                        sum += v[ii] * cores[dim][ii, j, k];
                    vNew[k] = sum;
                }
                v = vNew;
            }
            return v[0];
        }

        // Per-mode rank caps
        int[] rankCaps = new int[d + 1];
        rankCaps[0] = 1; rankCaps[d] = 1;
        for (int k = 1; k < d; k++)
        {
            long leftSize = ProductAtMost(n, 0, k, maxRank);
            long rightSize = ProductAtMost(n, k, d, maxRank);
            rankCaps[k] = (int)Math.Min(maxRank, Math.Min(leftSize, rightSize));
        }

        // Initialize ranks
        int[] r = new int[d + 1];
        r[0] = 1; r[d] = 1;
        for (int k = 1; k < d; k++)
            r[k] = Math.Min(rankCaps[k], Math.Min(n[k - 1], n[k]));

        // J_right[k]: right multi-indices for dimension k, shape (r[k+1], d-k-1)
        int[][,] J_right = new int[d][,];
        for (int k = 0; k < d - 1; k++)
        {
            int rk = r[k + 1];
            int nRight = d - k - 1;
            // rk <= n[k+1]. A partial Fisher-Yates shuffle makes the suffixes
            // distinct without allocating the full Cartesian product.
            J_right[k] = new int[rk, nRight];
            var indices = Enumerable.Range(0, n[k + 1]).ToArray();
            for (int row = 0; row < rk; row++)
            {
                int pick = rng.Next(row, indices.Length);
                J_right[k][row, 0] = indices[pick];
                indices[pick] = indices[row];
                for (int col = 1; col < nRight; col++)
                    J_right[k][row, col] = rng.Next(n[k + 1 + col]);
            }
        }
        J_right[d - 1] = new int[1, 0];

        // J_left[k]: left multi-indices for dimension k, shape (r[k], k)
        int[][,] J_left = new int[d][,];
        J_left[0] = new int[1, 0];

        // A fixed 1e-12 cutoff can erase a mode larger than the requested
        // residual. Keep the default for loose fits and respect tighter ones.
        double rankCutoff = Math.Min(1e-12, tol);

        // Compare every candidate on the same points. Reserve a disjoint
        // sample for the winner only. Check tiny grids exhaustively.
        var selection = new List<int[]>();
        var verification = new List<int[]>();
        long size = ProductAtMost(n, 0, d, 65);
        if (size <= 64)
        {
            for (int flat = 0; flat < size; flat++)
            {
                var point = new int[d];
                int remaining = flat;
                for (int k = d - 1; k >= 0; k--)
                    remaining = Math.DivRem(remaining, n[k], out point[k]);
                selection.Add(point);
            }
        }
        else
        {
            var seen = new HashSet<TupleKey>();
            while (seen.Count < 64)
            {
                var point = new int[d];
                for (int k = 0; k < d; k++) point[k] = rng.Next(n[k]);
                if (seen.Add(new TupleKey(point)))
                    (selection.Count < 32 ? selection : verification).Add(point);
            }
        }

        double CheckError(TtCore[] candidate, List<int[]> points, out int[] worst)
        {
            double refNorm = 0, errNorm = 0, largest = -1;
            worst = points[0];
            foreach (var point in points)
            {
                double exact = EvalFunc(point);
                double diff = Math.Abs(EvalTt(candidate, point) - exact);
                refNorm = double.Hypot(refNorm, exact);
                errNorm = double.Hypot(errNorm, diff);
                if (diff > largest)
                {
                    largest = diff;
                    worst = point;
                }
            }
            return refNorm > 0 ? errNorm / refNorm : errNorm;
        }

        double bestError = double.PositiveInfinity;
        TtCore[]? bestCores = null;
        int staleChecks = 0;
        string reason = "sweep_limit";

        bool Consider(TtCore[] candidate, double error)
        {
            // The 10% threshold controls patience only. Keep every improvement.
            staleChecks = error < bestError * 0.9 ? 0 : staleChecks + 1;
            if (bestCores == null || error < bestError)
            {
                bestError = error;
                bestCores = Array.ConvertAll(candidate, core => core.Copy());
            }
            if (bestError < tol)
                reason = "tolerance";
            else if (staleChecks >= 3 && bestError < 1e-3)
                reason = "stagnation";
            return reason != "sweep_limit";
        }

        // Sweep loop
        TtCore[] cores = new TtCore[d];

        for (int sweep = 0; sweep < maxSweeps; sweep++)
        {
            // ============================================================
            // Left-to-right half-sweep (k = 0, ..., d-2)
            // ============================================================
            for (int k = 0; k < d - 1; k++)
            {
                var left = J_left[k];
                var right = J_right[k];
                int rl = left.GetLength(0);
                int rr = right.GetLength(0);
                int nk = n[k];
                int cap = rankCaps[k + 1];
                int leftRows = TensorShape.RequireArrayLength(
                    TensorShape.CheckedProduct(new[] { rl, nk }, nameof(TtCross)),
                    nameof(TtCross),
                    new[] { rl, nk });

                // Build cross matrix C of shape (rl * nk, rr)
                double[,] C = new double[leftRows, rr];
                int[] idxBuf = new int[d];
                for (int a = 0; a < rl; a++)
                    for (int i = 0; i < nk; i++)
                        for (int b = 0; b < rr; b++)
                        {
                            // Compose index: left[a] + [i] + right[b]
                            for (int dd = 0; dd < k; dd++) idxBuf[dd] = left[a, dd];
                            idxBuf[k] = i;
                            for (int dd = 0; dd < d - k - 1; dd++) idxBuf[k + 1 + dd] = right[b, dd];
                            C[a * nk + i, b] = EvalFunc(idxBuf);
                        }

                // SVD-based adaptive rank
                var matC = DenseMatrix.OfArray(C);
                var svd = MatrixFactorization.ThinSvd(matC);
                var S = svd.S;
                int effective = 1;
                if (S[0] > 0)
                {
                    double threshold = rankCutoff * S[0];
                    effective = 0;
                    for (int i = 0; i < S.Count; i++)
                        if (S[i] > threshold) effective++;
                }
                int rank = Math.Max(1, Math.Min(cap, Math.Min(effective, svd.U.ColumnCount)));
                var U = new double[leftRows, rank];
                for (int ii = 0; ii < leftRows; ii++)
                    for (int jj = 0; jj < rank; jj++)
                        U[ii, jj] = svd.U[ii, jj];

                // Maxvol pivot selection
                int[] pivots;
                if (leftRows > rank)
                    pivots = Maxvol(U);
                else
                {
                    pivots = new int[leftRows];
                    for (int i = 0; i < pivots.Length; i++) pivots[i] = i;
                }
                if (pivots.Length > rank)
                {
                    var trimmed = new int[rank];
                    Array.Copy(pivots, trimmed, rank);
                    pivots = trimmed;
                }

                // Form TT core: C_hat = U * inv(U[pivots])
                var uPiv = new double[rank, rank];
                for (int ii = 0; ii < rank; ii++)
                    for (int jj = 0; jj < rank; jj++)
                        uPiv[ii, jj] = U[pivots[ii], jj];

                double[,] cHat;
                try
                {
                    var matU = DenseMatrix.OfArray(U);
                    var matUPiv = DenseMatrix.OfArray(uPiv);
                    cHat = (matU * matUPiv.Inverse()).ToArray();
                }
                catch
                {
                    cHat = U;
                }

                // Reshape to 3D core (rl, nk, rank)
                var core = new TtCore(rl, nk, rank);
                for (int a = 0; a < rl; a++)
                    for (int i = 0; i < nk; i++)
                        for (int rIdx = 0; rIdx < rank; rIdx++)
                            core[a, i, rIdx] = cHat[a * nk + i, rIdx];
                cores[k] = core;

                // Update left index set for k+1
                var newLeft = new int[rank, k + 1];
                for (int pIdx = 0; pIdx < rank; pIdx++)
                {
                    int prow = pivots[pIdx];
                    int a = Math.DivRem(prow, nk, out int ik);
                    a = Math.Min(a, rl - 1);
                    for (int dd = 0; dd < k; dd++)
                        newLeft[pIdx, dd] = J_left[k][a, dd];
                    newLeft[pIdx, k] = ik;
                }
                J_left[k + 1] = newLeft;
                r[k + 1] = rank;
            }

            // Last core (from L→R)
            {
                int k = d - 1;
                var left = J_left[k];
                int rl = left.GetLength(0);
                int nk = n[k];
                var lastCore = new TtCore(rl, nk, 1);
                int[] idxBuf = new int[d];
                for (int a = 0; a < rl; a++)
                    for (int i = 0; i < nk; i++)
                    {
                        for (int dd = 0; dd < k; dd++) idxBuf[dd] = left[a, dd];
                        idxBuf[k] = i;
                        lastCore[a, i, 0] = EvalFunc(idxBuf);
                    }
                cores[d - 1] = lastCore;
            }

            // Half-sweep convergence check
            double relErrorLR = CheckError(cores, selection, out _);

            if (verbose)
            {
                var ranksStr = "1";
                for (int i = 0; i < d; i++) ranksStr += $", {cores[i].RRight}";
                Console.WriteLine($"    Sweep {sweep + 1} L->R: rel error = {relErrorLR:E2}, " +
                                  $"unique evals = {cache.Count:N0}, ranks = [{ranksStr}]");
            }

            if (Consider(cores, relErrorLR))
            {
                sweepProgress?.Report(sweep + 1);
                break;
            }

            // ============================================================
            // Right-to-left half-sweep (k = d-1, ..., 1)
            // ============================================================
            for (int k = d - 1; k >= 1; k--)
            {
                var left = J_left[k];
                var right = J_right[k];
                int rl = left.GetLength(0);
                int rr = right.GetLength(0);
                int nk = n[k];
                int cap = rankCaps[k];
                int rightCols = TensorShape.RequireArrayLength(
                    TensorShape.CheckedProduct(new[] { nk, rr }, nameof(TtCross)),
                    nameof(TtCross),
                    new[] { nk, rr });

                // Build cross matrix C of shape (rl, nk * rr)
                double[,] C = new double[rl, rightCols];
                int[] idxBuf = new int[d];
                for (int a = 0; a < rl; a++)
                    for (int i = 0; i < nk; i++)
                        for (int b = 0; b < rr; b++)
                        {
                            for (int dd = 0; dd < k; dd++) idxBuf[dd] = left[a, dd];
                            idxBuf[k] = i;
                            for (int dd = 0; dd < d - k - 1; dd++) idxBuf[k + 1 + dd] = right[b, dd];
                            C[a, i * rr + b] = EvalFunc(idxBuf);
                        }

                // Transpose: Ct = C^T of shape (nk * rr, rl)
                double[,] Ct = new double[rightCols, rl];
                for (int ii = 0; ii < rl; ii++)
                    for (int jj = 0; jj < rightCols; jj++)
                        Ct[jj, ii] = C[ii, jj];

                var matCt = DenseMatrix.OfArray(Ct);
                var svd = MatrixFactorization.ThinSvd(matCt);
                var S = svd.S;
                int effective = 1;
                if (S[0] > 0)
                {
                    double threshold = rankCutoff * S[0];
                    effective = 0;
                    for (int i = 0; i < S.Count; i++)
                        if (S[i] > threshold) effective++;
                }
                int rank = Math.Max(1, Math.Min(cap, Math.Min(effective, svd.U.ColumnCount)));
                var U = new double[rightCols, rank];
                for (int ii = 0; ii < rightCols; ii++)
                    for (int jj = 0; jj < rank; jj++)
                        U[ii, jj] = svd.U[ii, jj];

                int[] pivots;
                if (rightCols > rank)
                    pivots = Maxvol(U);
                else
                {
                    pivots = new int[rightCols];
                    for (int i = 0; i < pivots.Length; i++) pivots[i] = i;
                }
                if (pivots.Length > rank)
                {
                    var trimmed = new int[rank];
                    Array.Copy(pivots, trimmed, rank);
                    pivots = trimmed;
                }

                // Cross interpolation on transposed: C_hat^T = U * inv(U[pivots]), then transpose
                var uPiv = new double[rank, rank];
                for (int ii = 0; ii < rank; ii++)
                    for (int jj = 0; jj < rank; jj++)
                        uPiv[ii, jj] = U[pivots[ii], jj];

                double[,] cHatT;
                try
                {
                    var matU = DenseMatrix.OfArray(U);
                    var matUPiv = DenseMatrix.OfArray(uPiv);
                    cHatT = (matU * matUPiv.Inverse()).ToArray();
                }
                catch
                {
                    cHatT = U;
                }

                // cores[k] = cHatT^T reshaped to (rank, nk, rr)
                var core = new TtCore(rank, nk, rr);
                for (int row = 0; row < nk * rr; row++)
                    for (int col = 0; col < rank; col++)
                    {
                        // cHatT[row, col] → transpose → cHat[col, row]
                        // reshape (rank, nk, rr): [col, row/rr, row%rr]
                        int nodeIdx = row / rr;
                        int rightIdx = row % rr;
                        core[col, nodeIdx, rightIdx] = cHatT[row, col];
                    }
                cores[k] = core;

                // Update right index set for k-1
                int nRightNew = d - k;
                var newRight = new int[rank, nRightNew];
                for (int pIdx = 0; pIdx < rank; pIdx++)
                {
                    int prow = pivots[pIdx];
                    int rrMax = Math.Max(rr, 1);
                    int ik = Math.DivRem(prow, rrMax, out int bIdx);
                    ik = Math.Min(ik, nk - 1);
                    bIdx = Math.Min(bIdx, rrMax - 1);

                    newRight[pIdx, 0] = ik;
                    for (int dd = 0; dd < right.GetLength(1); dd++)
                        newRight[pIdx, 1 + dd] = right[bIdx, dd];
                }
                J_right[k - 1] = newRight;
                r[k] = rank;
            }

            // First core (from R→L)
            {
                var right = J_right[0];
                int rr = right.GetLength(0);
                int nk = n[0];
                var firstCore = new TtCore(1, nk, rr);
                int[] idxBuf = new int[d];
                for (int i = 0; i < nk; i++)
                    for (int b = 0; b < rr; b++)
                    {
                        idxBuf[0] = i;
                        for (int dd = 0; dd < right.GetLength(1); dd++)
                            idxBuf[1 + dd] = right[b, dd];
                        firstCore[0, i, b] = EvalFunc(idxBuf);
                    }
                cores[0] = firstCore;
            }

            // Full convergence check after R→L
            double relError = CheckError(cores, selection, out var worst);

            if (verbose)
            {
                Console.WriteLine($"    Sweep {sweep + 1} R->L: rel error = {relError:E2}, " +
                                  $"unique evals = {cache.Count:N0}");
            }

            if (Consider(cores, relError))
            {
                sweepProgress?.Report(sweep + 1);
                break;
            }

            // A deficient cross can only shrink on subsequent SVDs. Give the
            // next sweep one extra column from the largest observed residual.
            if (sweep + 1 < maxSweeps)
            {
                for (int k = 0; k < d - 1; k++)
                {
                    var right = J_right[k];
                    int rows = right.GetLength(0), width = right.GetLength(1);
                    if (rows >= rankCaps[k + 1]) continue;
                    bool present = false;
                    for (int row = 0; row < rows && !present; row++)
                    {
                        int j = 0;
                        while (j < width && right[row, j] == worst[k + 1 + j]) j++;
                        present = j == width;
                    }
                    if (present) continue;
                    var expanded = new int[rows + 1, width];
                    Array.Copy(right, expanded, right.Length);
                    for (int j = 0; j < width; j++) expanded[rows, j] = worst[k + 1 + j];
                    J_right[k] = expanded;
                }
            }

            sweepProgress?.Report(sweep + 1);
        }

        double? verificationError = null;
        if (verification.Count > 0)
        {
            verificationError = CheckError(bestCores!, verification, out _);
            if (reason == "tolerance" && !(verificationError < tol))
                reason = "verification_failed";
        }
        var diagnostics = new CrossDiagnostics(reason, bestError, selection.Count,
            verificationError, verification.Count);
        if (verbose) Console.WriteLine($"    TT-Cross: {diagnostics}");
        return (bestCores!, cache.Count, diagnostics);
    }

    private static long ProductAtMost(int[] values, int startInclusive, int endExclusive, long cap)
    {
        long product = 1;
        for (int i = startInclusive; i < endExclusive; i++)
        {
            if (product >= cap || product > cap / values[i])
                return cap;
            product *= values[i];
        }
        return product;
    }

    private static long FullGridSizeAsLong(int[] nNodes, string caller)
    {
        long total = 1;
        for (int i = 0; i < nNodes.Length; i++)
        {
            if (nNodes[i] <= 0)
                throw new ArgumentException("Node counts must be positive.", nameof(nNodes));
            if (total > long.MaxValue / nNodes[i])
                throw new OverflowException(
                    $"{caller} requires materializing the full Chebyshev grid, but the grid is too large. " +
                    "Use TT-Cross for high-dimensional sparse builds.");
            total *= nNodes[i];
        }

        if (total > int.MaxValue)
            throw new OverflowException(
                $"{caller} requires materializing {total:N0} full Chebyshev grid points, exceeding int.MaxValue. " +
                "Use TT-Cross for high-dimensional sparse builds.");
        return total;
    }

    // ------------------------------------------------------------------
    // TT-SVD — full tensor evaluation then sequential SVD decomposition
    // ------------------------------------------------------------------

    /// <summary>
    /// Build TT value cores via SVD of the full tensor.
    /// Evaluates f at all grid points, then decomposes via sequential truncated SVD.
    /// Only feasible for moderate dimensions (d ≤ 6).
    /// </summary>
    internal static (TtCore[] Cores, int TotalEvals) TtSvd(
        Func<double[], double> func,
        double[][] grids,
        int maxRank,
        double tol,
        bool verbose)
    {
        int d = grids.Length;
        int[] n = new int[d];
        for (int i = 0; i < d; i++) n[i] = grids[i].Length;

        long fullSize = FullGridSizeAsLong(n, "TT-SVD");

        if (verbose)
            Console.WriteLine($"  Building full tensor ({fullSize:N0} evaluations)...");

        // Build full tensor as flat array (row-major, dimensions ordered 0..d-1)
        double[] T = new double[fullSize];
        int[] idx = new int[d];
        double[] point = new double[d];
        int totalEvals = 0;

        for (long flat = 0; flat < fullSize; flat++)
        {
            // Compute multi-index from flat index
            long rem = flat;
            for (int dim = d - 1; dim >= 0; dim--)
            {
                idx[dim] = (int)(rem % n[dim]);
                rem /= n[dim];
            }

            for (int dim = 0; dim < d; dim++)
                point[dim] = grids[dim][idx[dim]];

            T[flat] = func(point);
            totalEvals++;
        }

        // Sequential SVD decomposition
        var cores = new TtCore[d];
        double[] C = T; // will be reshaped progressively
        int rPrev = 1;
        int remainingSize = (int)fullSize;

        for (int k = 0; k < d - 1; k++)
        {
            int rows = TensorShape.RequireArrayLength(
                TensorShape.CheckedProduct(new[] { rPrev, n[k] }, nameof(TtSvd)),
                nameof(TtSvd),
                new[] { rPrev, n[k] });
            int cols = remainingSize / rows;
            // Clamp to avoid degenerate case
            if (cols < 1) cols = 1;

            // Reshape C to (rows, cols) — already in row-major order
            var matC = DenseMatrix.Build.Dense(rows, cols);
            for (int i = 0; i < rows; i++)
                for (int j = 0; j < cols; j++)
                    matC[i, j] = C[i * cols + j];

            var svd = MatrixFactorization.ThinSvd(matC);
            var S = svd.S;

            int rank = Math.Min(maxRank, S.Count);
            if (S[0] > 0)
            {
                double threshold = tol * S[0];
                int eff = 0;
                for (int i = 0; i < S.Count; i++)
                    if (S[i] > threshold) eff++;
                rank = Math.Max(1, Math.Min(rank, eff));
            }

            // Core = U[:, :rank] reshaped to (rPrev, n[k], rank)
            var core = new TtCore(rPrev, n[k], rank);
            for (int i = 0; i < rows; i++)
                for (int j = 0; j < rank; j++)
                    core.Data[i * rank + j] = svd.U[i, j];
            cores[k] = core;

            // C = diag(S[:rank]) @ Vt[:rank, :]
            int newRows = rank;
            int newCols = cols;
            int newLength = TensorShape.RequireArrayLength(
                TensorShape.CheckedProduct(new[] { newRows, newCols }, nameof(TtSvd)),
                nameof(TtSvd),
                new[] { newRows, newCols });
            C = new double[newLength];
            for (int i = 0; i < newRows; i++)
            {
                double si = S[i];
                for (int j = 0; j < newCols; j++)
                    C[i * newCols + j] = si * svd.VT[i, j];
            }

            remainingSize = newRows * newCols;
            rPrev = rank;
        }

        // Last core
        {
            int nk = n[d - 1];
            var lastCore = new TtCore(rPrev, nk, 1);
            for (int i = 0; i < rPrev; i++)
                for (int j = 0; j < nk; j++)
                    lastCore[i, j, 0] = C[i * nk + j];
            cores[d - 1] = lastCore;
        }

        if (verbose)
        {
            var ranksStr = "1";
            for (int i = 0; i < d; i++) ranksStr += $", {cores[i].RRight}";
            Console.WriteLine($"  TT-SVD ranks: [{ranksStr}]");
        }

        return (cores, totalEvals);
    }

    // ------------------------------------------------------------------
    // Value-to-coefficient core conversion
    // ------------------------------------------------------------------

    /// <summary>
    /// Convert value cores to Chebyshev coefficient cores via DCT-II along the node axis.
    /// For each core of shape (rLeft, nNodes, rRight):
    ///   1. Reverse along node axis
    ///   2. Apply DCT-II and normalize by nNodes
    ///   3. Halve the zeroth coefficient
    /// </summary>
    internal static TtCore[] ValueToCoeffCores(TtCore[] valueCores)
    {
        var coeffCores = new TtCore[valueCores.Length];
        for (int k = 0; k < valueCores.Length; k++)
        {
            var vc = valueCores[k];
            int rL = vc.RLeft, nk = vc.NNodes, rR = vc.RRight;
            var cc = new TtCore(rL, nk, rR);

            // For each (i, k) fiber along the node axis, apply ChebyshevCoefficients1D
            double[] fiber = new double[nk];
            for (int i = 0; i < rL; i++)
            {
                for (int j = 0; j < rR; j++)
                {
                    // Extract fiber along node axis
                    for (int ni = 0; ni < nk; ni++)
                        fiber[ni] = vc[i, ni, j];

                    // Apply ChebyshevCoefficients1D (handles reverse + DCT-II + normalize + halve c0)
                    double[] coeffs = BarycentricKernel.ChebyshevCoefficients1D(fiber);

                    // Store back
                    for (int ni = 0; ni < nk; ni++)
                        cc[i, ni, j] = coeffs[ni];
                }
            }

            coeffCores[k] = cc;
        }
        return coeffCores;
    }

    // ------------------------------------------------------------------
    // Coefficient ↔ Value core conversion (Phase 2 — for run_completion)
    // ------------------------------------------------------------------

    /// <summary>
    /// Inverse of <c>ValueToCoeffCores</c> for a single core: given a Chebyshev
    /// coefficient core, reconstruct values at the Chebyshev Type I nodes
    /// along axis 1 (in ascending node order).
    /// </summary>
    /// <remarks>
    /// Forward (<see cref="ValueToCoeffCores"/>):
    /// <c>coeff[k] = (2/n) * Σ_j reversed[j] * cos(π·k·(2j+1)/(2n))</c>;
    /// then <c>coeff[0] /= 2</c>.
    /// Inverse: <c>reversed[j] = coeff[0] + Σ_{k≥1} coeff[k] * cos(π·k·(2j+1)/(2n))</c>;
    /// then <c>value[i] = reversed[n-1-i]</c>.
    /// This mirrors the scipy idct(c*n, type=2) with the two scaling factors undone.
    /// </remarks>
    internal static TtCore CoeffCoreToValueCore(TtCore coeff)
    {
        int rL = coeff.RLeft, n = coeff.NNodes, rR = coeff.RRight;
        var value = new TtCore(rL, n, rR);

        for (int i = 0; i < rL; i++)
        {
            for (int kr = 0; kr < rR; kr++)
            {
                // c0 = 2 * coeff[0] so that when we halve at the end we get coeff[0].
                double c0 = 2.0 * coeff[i, 0, kr];
                for (int m = 0; m < n; m++)
                {
                    double s = c0;
                    double phase = (m + 0.5) * Math.PI / n;
                    for (int j = 1; j < n; j++)
                        s += 2.0 * coeff[i, j, kr] * Math.Cos(j * phase);
                    s /= 2.0;
                    // Reverse: reversed[m] → value[n-1-m]
                    value[i, n - 1 - m, kr] = s;
                }
            }
        }
        return value;
    }

    // ------------------------------------------------------------------
    // Orthogonalization primitives (Phase 2 — PyChebyshev v0.13)
    // ------------------------------------------------------------------

    /// <summary>
    /// Left-orthogonalize cores [0..position-1] in place by absorbing each
    /// core's R factor into the next core's left bond. After the call, each
    /// core C_k for k &lt; position satisfies Q^T Q = I when reshaped as
    /// (rLeft*nNodes, rRight). The represented tensor is unchanged.
    /// </summary>
    /// <param name="cores">The TT cores to orthogonalize in place.</param>
    /// <param name="position">Pivot index, 1 &lt;= position &lt; cores.Length.</param>
    internal static void OrthLeftSweep(TtCore[] cores, int position)
    {
        for (int k = 0; k < position; k++)
        {
            var (newCk, newCk1) = OrthLeftCore(cores[k], cores[k + 1]);
            cores[k] = newCk;
            cores[k + 1] = newCk1;
        }
    }

    /// <summary>
    /// Right-orthogonalize cores [position+1..d-1] in place by absorbing each
    /// core's L factor into the previous core's right bond. After the call,
    /// each core C_k for k &gt; position satisfies Q Q^T = I when reshaped as
    /// (rLeft, nNodes*rRight). The represented tensor is unchanged.
    /// </summary>
    /// <param name="cores">The TT cores to orthogonalize in place.</param>
    /// <param name="position">Pivot index, 0 &lt;= position &lt; cores.Length - 1.</param>
    internal static void OrthRightSweep(TtCore[] cores, int position)
    {
        for (int k = cores.Length - 1; k > position; k--)
        {
            var (newCkm1, newCk) = OrthRightCore(cores[k - 1], cores[k]);
            cores[k - 1] = newCkm1;
            cores[k] = newCk;
        }
    }

    /// <summary>
    /// QR-orthogonalize core_k from the left; absorb R into core_{k+1}.
    /// Mirror of Python's _orth_left_core (tensor_train.py:695).
    /// </summary>
    private static (TtCore NewCk, TtCore NewCk1) OrthLeftCore(TtCore coreK, TtCore coreK1)
    {
        int r0 = coreK.RLeft, n = coreK.NNodes, r1 = coreK.RRight;
        // Unfold (r0, n, r1) → (r0*n, r1) row-major
        int rows = TensorShape.RequireArrayLength(
            TensorShape.CheckedProduct(new[] { r0, n }, nameof(OrthLeftCore)),
            nameof(OrthLeftCore),
            new[] { r0, n });
        var matrix = new double[rows, r1];
        for (int i = 0; i < r0; i++)
            for (int j = 0; j < n; j++)
                for (int k = 0; k < r1; k++)
                    matrix[i * n + j, k] = coreK[i, j, k];

        var M = MathNet.Numerics.LinearAlgebra.Double.DenseMatrix.OfArray(matrix);
        var (Q, R) = MatrixFactorization.ReducedQr(M);
        int qCols = Q.ColumnCount;

        // Pack new core_k as TtCore(r0, n, qCols)
        var newCk = new TtCore(r0, n, qCols);
        for (int i = 0; i < r0; i++)
            for (int j = 0; j < n; j++)
                for (int k = 0; k < qCols; k++)
                    newCk[i, j, k] = Q[i * n + j, k];

        // Contract R into core_k1 left bond:
        // newCk1[i, p, k] = sum_j R[i, j] * coreK1[j, p, k]
        int rk1Right = coreK1.RRight, nk1 = coreK1.NNodes;
        var newCk1 = new TtCore(qCols, nk1, rk1Right);
        for (int i = 0; i < qCols; i++)
            for (int p = 0; p < nk1; p++)
                for (int k = 0; k < rk1Right; k++)
                {
                    double s = 0;
                    for (int j = 0; j < r1; j++)
                        s += R[i, j] * coreK1[j, p, k];
                    newCk1[i, p, k] = s;
                }
        return (newCk, newCk1);
    }

    /// <summary>
    /// LQ-orthogonalize core_k from the right; absorb L into core_{k-1}.
    /// Mirror of Python's _orth_right_core (tensor_train.py:717).
    /// Implemented via QR on the transposed unfolding.
    /// </summary>
    private static (TtCore NewCkm1, TtCore NewCk) OrthRightCore(TtCore coreKm1, TtCore coreK)
    {
        int rPrev = coreK.RLeft, n = coreK.NNodes, rNext = coreK.RRight;
        // Unfold core_k as (r_prev, n*r_next), then QR of its transpose gives
        // Qt of shape (n*r_next, k_rank), Rt of shape (k_rank, r_prev).
        int rows = TensorShape.RequireArrayLength(
            TensorShape.CheckedProduct(new[] { n, rNext }, nameof(OrthRightCore)),
            nameof(OrthRightCore),
            new[] { n, rNext });
        var Mt = new double[rows, rPrev];
        for (int i = 0; i < rPrev; i++)
            for (int j = 0; j < n; j++)
                for (int k = 0; k < rNext; k++)
                    Mt[j * rNext + k, i] = coreK[i, j, k];

        var Mtm = MathNet.Numerics.LinearAlgebra.Double.DenseMatrix.OfArray(Mt);
        var (Qt, Rt) = MatrixFactorization.ReducedQr(Mtm);
        int kRank = Qt.ColumnCount;

        // newCk = Qt.T.reshape(kRank, n, r_next)
        var newCk = new TtCore(kRank, n, rNext);
        for (int a = 0; a < kRank; a++)
            for (int j = 0; j < n; j++)
                for (int k = 0; k < rNext; k++)
                    newCk[a, j, k] = Qt[j * rNext + k, a];

        // L = Rt^T  shape (r_prev, kRank).
        // newCkm1[i, p, j] = sum_k coreKm1[i, p, k] * L[k, j]
        //                  = sum_k coreKm1[i, p, k] * Rt[j, k]
        int rPrevPrev = coreKm1.RLeft, nPrev = coreKm1.NNodes;
        var newCkm1 = new TtCore(rPrevPrev, nPrev, kRank);
        for (int i = 0; i < rPrevPrev; i++)
            for (int p = 0; p < nPrev; p++)
                for (int j = 0; j < kRank; j++)
                {
                    double s = 0;
                    for (int k = 0; k < rPrev; k++)
                        s += coreKm1[i, p, k] * Rt[j, k];
                    newCkm1[i, p, j] = s;
                }
        return (newCkm1, newCk);
    }

    // ------------------------------------------------------------------
    // ALS (Phase 2 — PyChebyshev v0.13.c)
    // ------------------------------------------------------------------

    /// <summary>Convert a flat row-major index to a multi-index over the given shape.</summary>
    internal static void FlatToMulti(int flat, int[] shape, int[] outIdx)
    {
        int d = shape.Length;
        for (int i = d - 1; i >= 0; i--)
        {
            outIdx[i] = flat % shape[i];
            flat /= shape[i];
        }
    }

    /// <summary>
    /// Compute relative Frobenius residual ||reconstruct(cores) - target||_F /
    /// ||target||_F, with target stored as flat row-major over the grid shape.
    /// </summary>
    internal static double GridResidual(TtCore[] cores, double[] target, int[] nNodes)
    {
        return RelativeDifference(ReconstructDense(cores, nNodes), target);
    }

    private static double RelativeDifference(double[] current, double[] reference)
    {
        double difference = 0, norm = 0;
        for (int i = 0; i < reference.Length; i++)
        {
            difference = double.Hypot(difference, current[i] - reference[i]);
            norm = double.Hypot(norm, reference[i]);
        }
        if (norm == 0) return difference == 0 ? 0 : double.PositiveInfinity;
        return difference / norm;
    }

    /// <summary>
    /// Reconstruct a flat row-major dense tensor of shape <paramref name="nNodes"/>
    /// from a TT core list, by sequentially contracting cores left-to-right.
    /// </summary>
    internal static double[] ReconstructDense(TtCore[] cores, int[] nNodes)
    {
        int d = cores.Length;
        double[] acc = new double[1];
        acc[0] = 1.0;
        int prodN = 1;

        for (int k = 0; k < d; k++)
        {
            var c = cores[k];
            int rL = c.RLeft, n = c.NNodes, rR = c.RRight;
            // newAcc[(prevProd * n + j), b] = sum_a acc[prevProd, a] * c[a, j, b]
            int newProd = TensorShape.RequireArrayLength(
                TensorShape.CheckedProduct(new[] { prodN, n }, nameof(ReconstructDense)),
                nameof(ReconstructDense),
                new[] { prodN, n });
            int newLength = TensorShape.RequireArrayLength(
                TensorShape.CheckedProduct(new[] { newProd, rR }, nameof(ReconstructDense)),
                nameof(ReconstructDense),
                new[] { newProd, rR });
            var newAcc = new double[newLength];
            for (int p = 0; p < prodN; p++)
                for (int j = 0; j < n; j++)
                    for (int b = 0; b < rR; b++)
                    {
                        double s = 0;
                        for (int a = 0; a < rL; a++)
                            s += acc[p * rL + a] * c[a, j, b];
                        newAcc[(p * n + j) * rR + b] = s;
                    }
            acc = newAcc;
            prodN = newProd;
        }
        // Final rank should be 1; output is flat length prodN.
        Debug.Assert(cores[d - 1].RRight == 1, "Last core must have RRight == 1");
        return acc;
    }

    /// <summary>
    /// Fixed-rank ALS sweeps: hold all but core k fixed, solve LS for core k,
    /// sweep left-to-right then right-to-left, repeat up to <paramref name="maxIter"/>
    /// outer iterations or until inner relative change &lt; <paramref name="tolerance"/>.
    /// Mirror of Python's <c>_als_fixed_rank_sweeps</c> (tensor_train.py:736).
    /// </summary>
    internal static void AlsFixedRankSweep(
        TtCore[] cores,
        Func<int[], double> evalsAt,
        int[] nNodes,
        double tolerance,
        int maxIter,
        bool verbose = false,
        double[]? precomputedB = null)
    {
        int d = cores.Length;
        int total = TensorShape.RequireArrayLength(
            TensorShape.CheckedProduct(nNodes, nameof(AlsFixedRankSweep)),
            nameof(AlsFixedRankSweep),
            nNodes);

        // Use precomputed b if provided; otherwise materialise target values.
        double[] b;
        int[] tmpIdx = new int[d];
        if (precomputedB != null)
        {
            b = precomputedB;
        }
        else
        {
            b = new double[total];
            for (int flat = 0; flat < total; flat++)
            {
                FlatToMulti(flat, nNodes, tmpIdx);
                b[flat] = evalsAt(tmpIdx);
            }
        }

        if (maxIter <= 0) return;
        // Keep large target values out of the QR sweeps. Every local solve
        // uses the same right-hand side, so scale it once without changing b.
        double scale = b.Max(Math.Abs);
        if (scale == 0) scale = 1;
        var bVec = DenseVector.Create(total, i => b[i] / scale);
        double[] prevDense = ReconstructDense(cores, nNodes);

        for (int outer = 0; outer < maxIter; outer++)
        {
            string[] dirs = { "ltr", "rtl" };
            foreach (string direction in dirs)
            {
                int start = (direction == "ltr") ? 0 : d - 1;
                int end = (direction == "ltr") ? d : -1;
                int step = (direction == "ltr") ? 1 : -1;

                for (int k = start; k != end; k += step)
                {
                    // Canonicalize: cores[0..k-1] left-orth, cores[k+1..d-1] right-orth.
                    if (k > 0) OrthLeftSweep(cores, k);
                    if (k < d - 1) OrthRightSweep(cores, k);

                    int rL = cores[k].RLeft, nK = cores[k].NNodes, rR = cores[k].RRight;
                    int unknowns = TensorShape.RequireArrayLength(
                        TensorShape.CheckedProduct(new[] { rL, nK, rR }, nameof(AlsFixedRankSweep)),
                        nameof(AlsFixedRankSweep),
                        new[] { rL, nK, rR });

                    // Build A: (total, unknowns).
                    // L_rows[flat, alpha] = product of cores [0..k-1] at idx
                    // R_rows[flat, beta]  = product of cores [k+1..d-1] at idx
                    int lRowsLength = TensorShape.RequireArrayLength(
                        TensorShape.CheckedProduct(new[] { total, rL }, nameof(AlsFixedRankSweep)),
                        nameof(AlsFixedRankSweep),
                        new[] { total, rL });
                    int rRowsLength = TensorShape.RequireArrayLength(
                        TensorShape.CheckedProduct(new[] { total, rR }, nameof(AlsFixedRankSweep)),
                        nameof(AlsFixedRankSweep),
                        new[] { total, rR });
                    double[] Lrows = new double[lRowsLength];
                    double[] Rrows = new double[rRowsLength];
                    int[] iks = new int[total];

                    for (int flat = 0; flat < total; flat++)
                    {
                        FlatToMulti(flat, nNodes, tmpIdx);
                        iks[flat] = tmpIdx[k];

                        // L_rows row — left environment contraction
                        double[] lvec = { 1.0 };
                        int lrk = 1;
                        for (int j = 0; j < k; j++)
                        {
                            var Cj = cores[j];
                            int idxJ = tmpIdx[j];
                            int rj1 = Cj.RRight;
                            double[] newLvec = new double[rj1];
                            for (int bIdx = 0; bIdx < rj1; bIdx++)
                            {
                                double s = 0;
                                for (int aIdx = 0; aIdx < lrk; aIdx++)
                                    s += lvec[aIdx] * Cj[aIdx, idxJ, bIdx];
                                newLvec[bIdx] = s;
                            }
                            lvec = newLvec;
                            lrk = rj1;
                        }
                        for (int aIdx = 0; aIdx < rL; aIdx++)
                            Lrows[flat * rL + aIdx] = lvec[aIdx];

                        // R_rows row — right environment contraction (right-to-left)
                        double[] rvec = { 1.0 };
                        int rrk = 1;
                        for (int j = d - 1; j > k; j--)
                        {
                            var Cj = cores[j];
                            int idxJ = tmpIdx[j];
                            int rjPrev = Cj.RLeft;
                            double[] newRvec = new double[rjPrev];
                            for (int aIdx = 0; aIdx < rjPrev; aIdx++)
                            {
                                double s = 0;
                                for (int bIdx = 0; bIdx < rrk; bIdx++)
                                    s += Cj[aIdx, idxJ, bIdx] * rvec[bIdx];
                                newRvec[aIdx] = s;
                            }
                            rvec = newRvec;
                            rrk = rjPrev;
                        }
                        for (int bIdx = 0; bIdx < rR; bIdx++)
                            Rrows[flat * rR + bIdx] = rvec[bIdx];
                    }

                    // Build A as a MathNet dense matrix.
                    var A = MathNet.Numerics.LinearAlgebra.Double.DenseMatrix.Create(total, unknowns, 0.0);
                    for (int flat = 0; flat < total; flat++)
                    {
                        int colBase = iks[flat] * rR;
                        for (int alpha = 0; alpha < rL; alpha++)
                        {
                            double La = Lrows[flat * rL + alpha];
                            int rowOffset = alpha * nK * rR + colBase;
                            for (int beta = 0; beta < rR; beta++)
                                A.At(flat, rowOffset + beta, La * Rrows[flat * rR + beta]);
                        }
                    }

                    // Solve LS: A @ vec(C_k) = b. MathNet QR().Solve handles tall systems.
                    var solved = A.QR().Solve(bVec);

                    // Pack back into core[k]
                    var newCore = new TtCore(rL, nK, rR);
                    for (int alpha = 0; alpha < rL; alpha++)
                        for (int j = 0; j < nK; j++)
                            for (int beta = 0; beta < rR; beta++)
                                newCore[alpha, j, beta] = solved[alpha * nK * rR + j * rR + beta];
                    cores[k] = newCore;
                }
            }

            // Check convergence by comparing reconstructed tensor change.
            double[] newDense = ReconstructDense(cores, nNodes);
            for (int i = 0; i < total; i++) newDense[i] *= scale;
            double relChange = RelativeDifference(newDense, prevDense);
            if (verbose) Console.WriteLine($"  ALS iter {outer + 1}: rel_change = {relChange:e3}");
            if (relChange < tolerance) break;
            prevDense = newDense;
        }

        // The reverse sweep leaves the amplitude in the first core.
        for (int i = 0; i < cores[0].Size; i++) cores[0].Data[i] *= scale;
    }

    /// <summary>
    /// Rank-adaptive ALS driver. Starts at rank 1 and grows the TT rank by +1 per
    /// outer iteration until the grid residual falls below tol or rank reaches
    /// maxRank. Mirror of Python's <c>_tt_als</c> (tensor_train.py:877).
    /// Returns (cores, nEvals, hitRankCap).
    /// <para>
    /// Note: warm-starting (reusing cores from the previous rank as an initial guess
    /// for the next rank) is not implemented, matching Python's behaviour.
    /// This is a known future optimization opportunity.
    /// </para>
    /// </summary>
    internal static (TtCore[] Cores, int NEvals, bool HitRankCap) AlsAdaptiveRank(
        Func<double[], double> function,
        double[][] grids,
        int maxRank,
        double tol,
        int? randomState,
        bool verbose = false)
    {
        int d = grids.Length;
        int[] nNodes = new int[d];
        for (int i = 0; i < d; i++) nNodes[i] = grids[i].Length;

        var rng = randomState.HasValue ? new Random(randomState.Value) : new Random();
        var cache = new Dictionary<TupleKey, double>();

        Func<int[], double> evalsAt = idx =>
        {
            var key = new TupleKey(idx);
            if (!cache.TryGetValue(key, out double v))
            {
                var pt = new double[d];
                for (int i = 0; i < d; i++) pt[i] = grids[i][idx[i]];
                v = function(pt);
                cache[key] = v;
            }
            return v;
        };

        // Materialize target tensor once.
        long total = FullGridSizeAsLong(nNodes, "TT-ALS");
        int totalInt = checked((int)total);
        double[] target = new double[totalInt];
        int[] tmp = new int[d];
        for (int flat = 0; flat < totalInt; flat++)
        {
            FlatToMulti(flat, nNodes, tmp);
            target[flat] = evalsAt(tmp);
        }

        TtCore[] MakeCores(int rank)
        {
            var cores = new TtCore[d];
            for (int k = 0; k < d; k++)
            {
                int rL = (k == 0) ? 1 : rank;
                int rR = (k == d - 1) ? 1 : rank;
                var c = new TtCore(rL, nNodes[k], rR);
                for (int i = 0; i < c.Size; i++) c.Data[i] = rng.NextDouble() * 2 - 1;
                cores[k] = c;
            }
            return cores;
        }

        int curRank = 1;
        var coresOut = MakeCores(curRank);
        bool hitCap = false;

        while (true)
        {
            AlsFixedRankSweep(coresOut, evalsAt, nNodes,
                tolerance: tol * 0.1, maxIter: 5, verbose: verbose, precomputedB: target);
            double err = GridResidual(coresOut, target, nNodes);
            if (verbose)
                Console.WriteLine($"[ALS] rank {curRank}: grid_residual = {err:e3} (target {tol:e1})");
            if (err < tol) break;
            if (curRank >= maxRank)
            {
                hitCap = true;
                break;
            }
            curRank += 1;
            coresOut = MakeCores(curRank);
        }
        return (coresOut, cache.Count, hitCap);
    }
}
