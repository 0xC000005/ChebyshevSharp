using System.Diagnostics;
using System.Text;
using System.Text.Json;
using ChebyshevSharp.Internal;

namespace ChebyshevSharp;

/// <summary>
/// Piecewise Chebyshev interpolation with user-specified knots.
/// Partitions the domain into sub-intervals at interior knots and builds
/// an independent <see cref="ChebyshevApproximation"/> on each piece.
/// Query points are routed to the appropriate piece for evaluation.
/// </summary>
/// <remarks>
/// This is the correct approach when the target function has known
/// singularities (kinks, discontinuities) at specific locations: place
/// knots at those locations so that each piece is smooth, restoring
/// spectral convergence.
/// </remarks>
public class ChebyshevSpline
{
    private double[][] _domain = Array.Empty<double[]>();
    private int[] _nNodes = Array.Empty<int>();
    private double[][] _knots = Array.Empty<double[]>();

    /// <summary>
    /// Function used by <see cref="Build"/>. Null for objects restored from saved
    /// numerical state or created by value-based/transformation APIs.
    /// </summary>
    public Func<double[], object?, double>? Function { get; internal set; }

    /// <summary>Number of input dimensions.</summary>
    public int NumDimensions { get; internal set; }

    /// <summary>Domain bounds for each dimension, as <c>[lo, hi]</c> pairs.</summary>
    public double[][] Domain
    {
        get => CloneHelpers.DeepCopy(_domain)!;
        internal set => _domain = value ?? Array.Empty<double[]>();
    }

    /// <summary>
    /// Requested node counts per dimension. Automatic counts are 0, and nested counts show the first
    /// interval only. <see cref="GetUsedNs"/> returns the counts of every piece.
    /// </summary>
    public int[] NNodes
    {
        get => CloneHelpers.DeepCopy(_nNodes)!;
        internal set => _nNodes = value ?? Array.Empty<int>();
    }

    /// <summary>Maximum supported derivative order.</summary>
    public int MaxDerivativeOrder { get; internal set; } = 2;

    /// <summary>Interior knots per dimension. Each sub-array is sorted ascending.</summary>
    public double[][] Knots
    {
        get => CloneHelpers.DeepCopy(_knots)!;
        internal set => _knots = value ?? Array.Empty<double[]>();
    }

    internal double[][] DomainStorage
    {
        get => _domain;
        set => _domain = value;
    }

    internal int[] NNodesStorage
    {
        get => _nNodes;
        set => _nNodes = value;
    }

    internal double[][] KnotsStorage
    {
        get => _knots;
        set => _knots = value;
    }

    /// <summary>Per-dimension intervals. intervals[d] = [(lo, k1), (k1, k2), ..., (kn, hi)].</summary>
    internal (double lo, double hi)[][] Intervals { get; set; } = Array.Empty<(double, double)[]>();

    /// <summary>Per-dimension piece counts.</summary>
    internal int[] Shape { get; set; } = Array.Empty<int>();

    /// <summary>Flat array of pieces in C-order (row-major).</summary>
    internal ChebyshevApproximation?[] Pieces { get; set; } = Array.Empty<ChebyshevApproximation>();

    /// <summary>Warning from the first piece whose automatic build reached maxN before its error threshold. Null if none did.</summary>
    public string? BuildWarning => Pieces.Select(p => p?.BuildWarning).FirstOrDefault(w => w != null);

    /// <summary>Whether Build() has been called.</summary>
    public bool Built { get; internal set; }

    /// <summary>Wall-clock time (seconds) for the most recent Build() call.</summary>
    public double BuildTime { get; internal set; }

    /// <summary>Target supremum-norm error for per-piece auto-N construction. Null in fixed-N mode.</summary>
    public double? ErrorThreshold { get; internal set; }

    /// <summary>Maximum nodes per dimension per piece for the auto-N doubling loop. Default 64.</summary>
    public int MaxN { get; internal set; } = 64;

    /// <summary>The user's original nNodes argument with null sentinels intact.</summary>
    internal int?[] OriginalNNodes { get; set; } = Array.Empty<int?>();

    /// <summary>Per-piece, per-dim node counts (when constructed with nested nNodesNested form). Null otherwise.</summary>
    internal int[][]? NestedNNodes { get; set; }

    private double? _cachedErrorEstimate;
    private string? _descriptor;
    private string _constructorType = "function";
    private object? _additionalData;
    private double[]? _evaluationPointsCache;
    private readonly Dictionary<Internal.TupleKey, int> _derivativeIdRegistry = new();
    private readonly List<int[]> _registeredDerivativeOrders = new();
    private int? _nWorkers;
    private IProgress<int>? _progress;

    /// <summary>
    /// Create a new ChebyshevSpline.
    /// </summary>
    /// <param name="function">Function to approximate: f(point, data) -&gt; double.</param>
    /// <param name="numDimensions">Number of input dimensions.</param>
    /// <param name="domain">Bounds for each dimension as double[ndim][2].</param>
    /// <param name="nNodes">Number of Chebyshev nodes per dimension per piece.</param>
    /// <param name="knots">Interior knots for each dimension. Empty array for no knots.</param>
    /// <param name="maxDerivativeOrder">Maximum derivative order to support (default 2).</param>
    /// <param name="additionalData">Optional user data object threaded through every f(point, data) call during Build.</param>
    /// <param name="nWorkers">Number of parallel workers for function evaluation. null = sequential; -1 = <see cref="Environment.ProcessorCount"/>; positive = exact count.</param>
    /// <param name="progress">Optional progress reporter; receives the number of evaluations made so far in this build, over all pieces.</param>
    /// <remarks>Thread safety: the user-supplied function must be thread-safe when <paramref name="nWorkers"/> is non-null.</remarks>
    public ChebyshevSpline(
        Func<double[], object?, double> function,
        int numDimensions,
        double[][] domain,
        int[] nNodes,
        double[][] knots,
        int maxDerivativeOrder = 2,
        object? additionalData = null,
        int? nWorkers = null,
        IProgress<int>? progress = null)
    {
        ArgumentNullException.ThrowIfNull(function);
        ValidateKnots(numDimensions, domain, knots);
        ValidateFlatNNodes(numDimensions, nNodes);
        ArgumentOutOfRangeException.ThrowIfNegative(maxDerivativeOrder);

        Function = function;
        NumDimensions = numDimensions;
        _domain = domain.Select(d => (double[])d.Clone()).ToArray();
        _nNodes = (int[])nNodes.Clone();
        MaxDerivativeOrder = maxDerivativeOrder;
        _additionalData = additionalData;
        _nWorkers = Internal.ParallelBuild.NormalizeNWorkers(nWorkers);
        _progress = progress;

        _knots = knots.Select(k => (double[])k.Clone()).ToArray();

        // Compute per-dimension intervals
        Intervals = ComputeIntervals(numDimensions, domain, knots);

        // Shape: per-dimension piece counts
        Shape = Intervals.Select(iv => iv.Length).ToArray();

        // Allocate flat piece storage
        int totalPieces = TensorShape.Length(Shape, "ChebyshevSpline constructor");
        Pieces = new ChebyshevApproximation?[totalPieces];

        Built = false;
        BuildTime = 0.0;
        _cachedErrorEstimate = null;
    }

    /// <summary>
    /// Create a piecewise Chebyshev spline with optional error-driven auto-N construction.
    /// </summary>
    /// <param name="function">Function to approximate.</param>
    /// <param name="numDimensions">Number of input dimensions.</param>
    /// <param name="domain">Bounds per dimension.</param>
    /// <param name="nNodes">Number of nodes per dimension; null entries signal auto-N. Pass null to make every dim auto-N (requires errorThreshold).</param>
    /// <param name="knots">Interior knots per dimension. Null defaults to empty arrays (single piece per dim).</param>
    /// <param name="errorThreshold">Finite positive target supremum-norm error per piece. Required if any nNodes entry is null.</param>
    /// <param name="maxN">Cap on nodes per dimension during the doubling loop (default 64, must be at least 3).</param>
    /// <param name="maxDerivativeOrder">Maximum derivative order to support (default 2).</param>
    /// <param name="additionalData">Optional user data object threaded through every f(point, data) call during Build.</param>
    /// <param name="nWorkers">Number of parallel workers for function evaluation. null = sequential; -1 = <see cref="Environment.ProcessorCount"/>; positive = exact count.</param>
    /// <param name="progress">Optional progress reporter; receives the number of evaluations made so far in this build, over all pieces.</param>
    /// <remarks>Thread safety: the user-supplied function must be thread-safe when <paramref name="nWorkers"/> is non-null.</remarks>
    public ChebyshevSpline(
        Func<double[], object?, double> function,
        int numDimensions,
        double[][] domain,
        int?[]? nNodes = null,
        double[][]? knots = null,
        double? errorThreshold = null,
        int maxN = 64,
        int maxDerivativeOrder = 2,
        object? additionalData = null,
        int? nWorkers = null,
        IProgress<int>? progress = null)
    {
        ArgumentNullException.ThrowIfNull(function);
        ValidateDomain(numDimensions, domain);
        ArgumentOutOfRangeException.ThrowIfNegative(maxDerivativeOrder);

        if (maxN < 3)
            throw new ArgumentException(
                $"maxN must be at least 3 (the initial N of the doubling loop), got maxN={maxN}.");
        AdaptiveBuild.ValidateErrorThreshold(errorThreshold);

        knots ??= Enumerable.Range(0, numDimensions).Select(_ => Array.Empty<double>()).ToArray();

        // Normalize nNodes
        int?[] resolvedOriginal;
        if (nNodes == null)
        {
            if (errorThreshold == null)
                throw new ArgumentException(
                    "Must provide either nNodes (explicit) or errorThreshold (auto-N). Got neither.");
            resolvedOriginal = new int?[numDimensions];
        }
        else
        {
            resolvedOriginal = (int?[])nNodes.Clone();
            ValidateOptionalNNodes(numDimensions, resolvedOriginal);
            if (resolvedOriginal.Any(n => n == null) && errorThreshold == null)
                throw new ArgumentException(
                    "Null entries in nNodes require errorThreshold to be set (auto-N mode).");
        }

        Function = function;
        NumDimensions = numDimensions;
        _domain = domain.Select(d => (double[])d.Clone()).ToArray();
        ErrorThreshold = errorThreshold;
        MaxN = maxN;
        MaxDerivativeOrder = maxDerivativeOrder;
        _additionalData = additionalData;
        _nWorkers = Internal.ParallelBuild.NormalizeNWorkers(nWorkers);
        _progress = progress;
        OriginalNNodes = (int?[])resolvedOriginal.Clone();

        // 0 marks an automatic count. Each piece holds the count that Build chose for it.
        _nNodes = resolvedOriginal.Select(n => n ?? 0).ToArray();

        ValidateKnots(numDimensions, domain, knots);
        _knots = knots.Select(k => (double[])k.Clone()).ToArray();

        Intervals = ComputeIntervals(numDimensions, domain, knots);
        Shape = Intervals.Select(iv => iv.Length).ToArray();

        int totalPieces = TensorShape.Length(Shape, nameof(ChebyshevSpline));
        Pieces = new ChebyshevApproximation?[totalPieces];

        Built = false;
        BuildTime = 0.0;
        _cachedErrorEstimate = null;
    }

    /// <summary>
    /// Create a piecewise Chebyshev spline with per-sub-interval node counts.
    /// </summary>
    /// <param name="function">Function to approximate.</param>
    /// <param name="numDimensions">Number of input dimensions.</param>
    /// <param name="domain">Bounds per dimension.</param>
    /// <param name="nNodesNested">Nested array: nNodesNested[d][i] is the node count for piece i along dim d. Length per dim must equal knots[d].Length + 1.</param>
    /// <param name="knots">Interior knots per dimension. Required (no default) when using nested form.</param>
    /// <param name="maxDerivativeOrder">Maximum derivative order to support (default 2).</param>
    /// <param name="additionalData">Optional user data object threaded through every f(point, data) call during Build.</param>
    /// <param name="nWorkers">Number of parallel workers for function evaluation. null = sequential; -1 = <see cref="Environment.ProcessorCount"/>; positive = exact count.</param>
    /// <param name="progress">Optional progress reporter; receives the number of evaluations made so far in this build, over all pieces.</param>
    /// <remarks>Thread safety: the user-supplied function must be thread-safe when <paramref name="nWorkers"/> is non-null.</remarks>
    public ChebyshevSpline(
        Func<double[], object?, double> function,
        int numDimensions,
        double[][] domain,
        int[][] nNodesNested,
        double[][] knots,
        int maxDerivativeOrder = 2,
        object? additionalData = null,
        int? nWorkers = null,
        IProgress<int>? progress = null)
    {
        ArgumentNullException.ThrowIfNull(function);
        ValidateKnots(numDimensions, domain, knots);
        ValidateNestedNNodes(numDimensions, nNodesNested, knots);
        ArgumentOutOfRangeException.ThrowIfNegative(maxDerivativeOrder);

        Function = function;
        NumDimensions = numDimensions;
        _domain = domain.Select(d => (double[])d.Clone()).ToArray();
        MaxDerivativeOrder = maxDerivativeOrder;
        _additionalData = additionalData;
        _nWorkers = Internal.ParallelBuild.NormalizeNWorkers(nWorkers);
        _progress = progress;
        MaxN = 64;
        ErrorThreshold = null;
        OriginalNNodes = Array.Empty<int?>();
        NestedNNodes = nNodesNested.Select(row => (int[])row.Clone()).ToArray();

        _knots = knots.Select(k => (double[])k.Clone()).ToArray();

        Intervals = ComputeIntervals(numDimensions, domain, knots);
        Shape = Intervals.Select(iv => iv.Length).ToArray();

        // Public NNodes surfaces piece 0's counts as a representative summary;
        // full per-piece data lives in NestedNNodes.
        _nNodes = nNodesNested.Select(row => row[0]).ToArray();

        int totalPieces = TensorShape.Length(Shape, nameof(ChebyshevSpline));
        Pieces = new ChebyshevApproximation?[totalPieces];

        Built = false;
        BuildTime = 0.0;
        _cachedErrorEstimate = null;
    }

    /// <summary>Return the error threshold passed to the constructor, or null in fixed-N mode.</summary>
    public double? GetErrorThreshold() => ErrorThreshold;

    // Internal parameterless constructor for factories
    internal ChebyshevSpline() { }

    // ------------------------------------------------------------------
    // Validation helpers
    // ------------------------------------------------------------------

    internal static void ValidateKnots(int numDimensions, double[][] domain, double[][] knots)
    {
        ValidateDomain(numDimensions, domain);
        ArgumentNullException.ThrowIfNull(knots);

        if (knots.Length != numDimensions)
            throw new ArgumentException(
                $"knots length {knots.Length} != numDimensions {numDimensions}");

        for (int d = 0; d < numDimensions; d++)
        {
            if (knots[d] == null)
                throw new ArgumentException($"knots[{d}] must not be null", nameof(knots));

            double lo = domain[d][0], hi = domain[d][1];
            for (int i = 0; i < knots[d].Length; i++)
            {
                double k = knots[d][i];
                if (!double.IsFinite(k))
                    throw new ArgumentException($"Knot {i} for dimension {d} must be finite");
                if (!(lo < k && k < hi))
                    throw new ArgumentException(
                        $"Knot {k} for dimension {d} is not strictly inside domain [{lo}, {hi}]");
            }

            // Check sorted
            for (int i = 1; i < knots[d].Length; i++)
            {
                if (knots[d][i] <= knots[d][i - 1])
                    throw new ArgumentException($"Knots for dimension {d} must be sorted");
            }

            // Check unique
            if (knots[d].Distinct().Count() != knots[d].Length)
                throw new ArgumentException($"Knots for dimension {d} contain duplicates");
        }
    }

    private static void ValidateDomain(int numDimensions, double[][] domain)
    {
        if (numDimensions <= 0)
            throw new ArgumentException(
                $"numDimensions must be positive, got {numDimensions}", nameof(numDimensions));

        ArgumentNullException.ThrowIfNull(domain);
        if (domain.Length != numDimensions)
            throw new ArgumentException(
                $"domain length {domain.Length} != numDimensions {numDimensions}", nameof(domain));

        for (int d = 0; d < numDimensions; d++)
        {
            if (domain[d] == null)
                throw new ArgumentException($"domain[{d}] must not be null", nameof(domain));
            if (domain[d].Length != 2)
                throw new ArgumentException(
                    $"domain[{d}] must have exactly 2 entries [lo, hi], got {domain[d].Length}",
                    nameof(domain));

            double lo = domain[d][0];
            double hi = domain[d][1];
            if (!double.IsFinite(lo) || !double.IsFinite(hi))
                throw new ArgumentException($"domain[{d}] bounds must be finite", nameof(domain));
            if (lo >= hi)
                throw new ArgumentException(
                    $"domain[{d}]: lo={lo} must be strictly less than hi={hi}",
                    nameof(domain));
        }
    }

    private static void ValidateFlatNNodes(int numDimensions, int[] nNodes)
    {
        ArgumentNullException.ThrowIfNull(nNodes);
        if (nNodes.Length != numDimensions)
            throw new ArgumentException(
                $"nNodes length {nNodes.Length} != numDimensions {numDimensions}", nameof(nNodes));

        for (int d = 0; d < numDimensions; d++)
            if (nNodes[d] <= 0)
                throw new ArgumentException($"nNodes[{d}] must be positive, got {nNodes[d]}", nameof(nNodes));
    }

    private static void ValidateOptionalNNodes(int numDimensions, int?[] nNodes)
    {
        if (nNodes.Length != numDimensions)
            throw new ArgumentException(
                $"nNodes length {nNodes.Length} != numDimensions {numDimensions}", nameof(nNodes));

        for (int d = 0; d < numDimensions; d++)
            if (nNodes[d] <= 0)
                throw new ArgumentException($"nNodes[{d}] must be positive when provided, got {nNodes[d]}",
                    nameof(nNodes));
    }

    private static void ValidateNestedNNodes(int numDimensions, int[][] nNodesNested, double[][] knots)
    {
        ArgumentNullException.ThrowIfNull(nNodesNested);
        if (nNodesNested.Length != numDimensions)
            throw new ArgumentException(
                $"nNodesNested must have {numDimensions} entries (one list per dim), got {nNodesNested.Length}",
                nameof(nNodesNested));

        for (int d = 0; d < numDimensions; d++)
        {
            if (nNodesNested[d] == null)
                throw new ArgumentException($"nNodesNested[{d}] must not be null", nameof(nNodesNested));

            int expected = knots[d].Length + 1;
            if (nNodesNested[d].Length != expected)
                throw new ArgumentException(
                    $"nNodesNested[{d}] must have {expected} entries (one per piece), got {nNodesNested[d].Length}",
                    nameof(nNodesNested));

            for (int i = 0; i < nNodesNested[d].Length; i++)
                if (nNodesNested[d][i] <= 0)
                    throw new ArgumentException(
                        $"nNodesNested[{d}][{i}] must be positive, got {nNodesNested[d][i]}",
                        nameof(nNodesNested));
        }
    }

    internal static (double lo, double hi)[][] ComputeIntervals(
        int numDimensions, double[][] domain, double[][] knots)
    {
        var intervals = new (double lo, double hi)[numDimensions][];
        for (int d = 0; d < numDimensions; d++)
        {
            double lo = domain[d][0], hi = domain[d][1];
            int nKnots = knots[d].Length;
            var dimIntervals = new (double, double)[nKnots + 1];
            if (nKnots == 0)
            {
                dimIntervals[0] = (lo, hi);
            }
            else
            {
                dimIntervals[0] = (lo, knots[d][0]);
                for (int i = 0; i < nKnots - 1; i++)
                    dimIntervals[i + 1] = (knots[d][i], knots[d][i + 1]);
                dimIntervals[nKnots] = (knots[d][nKnots - 1], hi);
            }
            intervals[d] = dimIntervals;
        }
        return intervals;
    }

    private static int[][]? CloneNestedNNodes(int[][]? nestedNNodes)
    {
        return nestedNNodes == null
            ? null
            : nestedNNodes.Select(row => (int[])row.Clone()).ToArray();
    }

    // ------------------------------------------------------------------
    // Build
    // ------------------------------------------------------------------

    /// <summary>
    /// Build all pieces by evaluating the function on each sub-domain.
    /// </summary>
    /// <param name="verbose">If true, print build progress.</param>
    /// <exception cref="InvalidOperationException">If this object has no callable <see cref="Function"/>.</exception>
    /// <exception cref="ArgumentException">If the function returns NaN or Infinity while building a piece.</exception>
    public void Build(bool verbose = true)
    {
        if (Function == null)
            throw new InvalidOperationException(
                "Cannot build: no function assigned. " +
                "This object holds loaded or supplied values.");

        var sw = Stopwatch.StartNew();

        int totalPieces = NumPieces;
        string totalEvalsText = _nNodes.Any(n => n <= 0)
            ? "adaptive"
            : $"{TotalBuildEvals:N0}";

        if (verbose)
            Console.WriteLine(
                $"Building {NumDimensions}D Chebyshev Spline " +
                $"({totalPieces} pieces, {totalEvalsText} total evaluations)...");

        var builtPieces = new ChebyshevApproximation?[totalPieces];
        int flatIdx = 0;
        var progress = RunningTotal.Of(_progress);
        foreach (var multiIdx in NdIndex(Shape))
        {
            // Compute sub-domain for this piece
            double[][] subDomain = new double[NumDimensions][];
            for (int d = 0; d < NumDimensions; d++)
            {
                var iv = Intervals[d][multiIdx[d]];
                subDomain[d] = new[] { iv.lo, iv.hi };
            }

            ChebyshevApproximation piece;
            if (NestedNNodes != null)
            {
                // Per-piece nested node counts: look up nNodes from the piece's multi-index
                int[] pieceN = new int[NumDimensions];
                for (int d = 0; d < NumDimensions; d++)
                    pieceN[d] = NestedNNodes[d][multiIdx[d]];
                piece = new ChebyshevApproximation(
                    Function!, NumDimensions, subDomain, pieceN,
                    maxDerivativeOrder: MaxDerivativeOrder,
                    additionalData: _additionalData,
                    nWorkers: _nWorkers, progress: progress);
            }
            else if (OriginalNNodes.Length > 0 && (OriginalNNodes.Any(n => n == null) || ErrorThreshold != null))
            {
                // Auto-N or threshold-driven: construct via the int?[] overload.
                // Clone so each piece's ctor cannot mutate this Spline's stored array.
                int?[] pieceNNodes = (int?[])OriginalNNodes.Clone();
                piece = new ChebyshevApproximation(
                    Function!, NumDimensions, subDomain,
                    nNodes: pieceNNodes,
                    errorThreshold: ErrorThreshold,
                    maxN: MaxN,
                    maxDerivativeOrder: MaxDerivativeOrder,
                    additionalData: _additionalData,
                    nWorkers: _nWorkers, progress: progress);
            }
            else
            {
                // Fixed-N: existing path
                piece = new ChebyshevApproximation(
                    Function!, NumDimensions, subDomain, _nNodes,
                    maxDerivativeOrder: MaxDerivativeOrder,
                    additionalData: _additionalData,
                    nWorkers: _nWorkers, progress: progress);
            }
            piece.Build(verbose: false);
            builtPieces[flatIdx] = piece;

            if (verbose)
                Console.WriteLine(
                    $"  Piece {flatIdx + 1}/{totalPieces}: " +
                    $"domain [{string.Join(", ", subDomain.Select(d => $"[{d[0]}, {d[1]}]"))}]");

            flatIdx++;
        }

        sw.Stop();
        Pieces = builtPieces;
        BuildTime = sw.Elapsed.TotalSeconds;
        Built = true;
        _cachedErrorEstimate = null;

        if (verbose)
            Console.WriteLine($"Build complete in {BuildTime:F3}s");
    }

    // ------------------------------------------------------------------
    // Piece routing
    // ------------------------------------------------------------------

    internal (int flatIdx, ChebyshevApproximation piece) FindPiece(double[] point)
    {
        int[] multiIdx = new int[NumDimensions];
        for (int d = 0; d < NumDimensions; d++)
        {
            if (_knots[d].Length == 0)
            {
                multiIdx[d] = 0;
            }
            else
            {
                // searchsorted with side='right': point at exact knot goes to right piece
                int idx = Array.BinarySearch(_knots[d], point[d]);
                if (idx >= 0)
                {
                    // Exact match — side='right' means we go one past
                    idx = idx + 1;
                }
                else
                {
                    // ~idx gives the insertion point (first element > point[d])
                    idx = ~idx;
                }
                // Clamp to valid range
                idx = Math.Min(idx, Shape[d] - 1);
                multiIdx[d] = idx;
            }
        }

        int flat = RavelMultiIndex(multiIdx, Shape);
        return (flat, Pieces[flat]!);
    }

    internal void CheckKnotBoundary(double[] point, int[] derivativeOrder)
    {
        for (int d = 0; d < NumDimensions; d++)
        {
            if (derivativeOrder[d] > 0 && _knots[d].Contains(point[d]))
                throw new ArgumentException(
                    $"Requested derivative is not defined at knot x[{d}]={point[d]}. " +
                    "The adjacent polynomial pieces may have different derivative values at this point.");
        }
    }

    // ------------------------------------------------------------------
    // Evaluation
    // ------------------------------------------------------------------

    /// <summary>Evaluate the spline at a point, without derivatives.</summary>
    /// <param name="point">Evaluation point inside the full declared domain.</param>
    /// <returns>Approximated function value.</returns>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    /// <exception cref="ArgumentException">If <paramref name="point"/> has the wrong length or contains a non-finite value.</exception>
    /// <exception cref="ArgumentOutOfRangeException">If a point coordinate is outside the declared domain.</exception>
    public double Eval(double[] point) => Eval(point, new int[NumDimensions]);

    /// <summary>
    /// Evaluate the spline approximation at a point.
    /// </summary>
    /// <param name="point">Evaluation point inside the full declared domain.</param>
    /// <param name="derivativeOrder">Derivative order for each dimension (0 = function value).</param>
    /// <returns>Approximated function value or derivative.</returns>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    /// <exception cref="ArgumentException">If the point or derivative-order shape is invalid, or if a derivative is requested at a knot along the axis that the knot splits.</exception>
    /// <exception cref="ArgumentOutOfRangeException">If a point coordinate is outside the declared domain or a derivative order exceeds <see cref="MaxDerivativeOrder"/>.</exception>
    public double Eval(double[] point, int[] derivativeOrder)
    {
        if (!Built)
            throw new InvalidOperationException("Call Build() before Eval().");
        EvaluationArguments.ValidatePointInDomain(point, NumDimensions, _domain);
        EvaluationArguments.ValidateDerivativeOrder(derivativeOrder, NumDimensions, maxDerivativeOrder: MaxDerivativeOrder);
        CheckKnotBoundary(point, derivativeOrder);
        var (_, piece) = FindPiece(point);
        return piece.VectorizedEval(point, derivativeOrder);
    }

    /// <summary>
    /// Evaluate multiple derivative orders at one point, sharing weights.
    /// </summary>
    /// <param name="point">Evaluation point inside the full declared domain.</param>
    /// <param name="derivativeOrders">Each inner array specifies derivative order per dimension.</param>
    /// <returns>One result per derivative order.</returns>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    /// <exception cref="ArgumentException">If the point or derivative-order shape is invalid, or if a derivative is requested at a knot along the axis that the knot splits.</exception>
    /// <exception cref="ArgumentOutOfRangeException">If a point coordinate is outside the declared domain or a derivative order exceeds <see cref="MaxDerivativeOrder"/>.</exception>
    public double[] EvalMulti(double[] point, int[][] derivativeOrders)
    {
        if (!Built)
            throw new InvalidOperationException("Call Build() before EvalMulti().");
        EvaluationArguments.ValidatePointInDomain(point, NumDimensions, _domain);
        EvaluationArguments.ValidateDerivativeOrders(derivativeOrders, NumDimensions, maxDerivativeOrder: MaxDerivativeOrder);
        foreach (var dord in derivativeOrders)
            CheckKnotBoundary(point, dord);
        var (_, piece) = FindPiece(point);
        return piece.VectorizedEvalMulti(point, derivativeOrders);
    }

    /// <summary>
    /// Evaluate at multiple points, grouping by piece for efficiency.
    /// </summary>
    /// <param name="points">Evaluation points inside the declared domain (N x numDimensions).</param>
    /// <param name="derivativeOrder">Derivative order for each dimension.</param>
    /// <returns>Approximated values at each point.</returns>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    /// <exception cref="ArgumentException">If any point or derivative-order shape is invalid, or if a derivative is requested at a knot along the axis that the knot splits.</exception>
    /// <exception cref="ArgumentOutOfRangeException">If a point coordinate is outside the declared domain or a derivative order exceeds <see cref="MaxDerivativeOrder"/>.</exception>
    public double[] EvalBatch(double[][] points, int[] derivativeOrder)
    {
        if (!Built)
            throw new InvalidOperationException("Call Build() before EvalBatch().");
        EvaluationArguments.ValidatePointsInDomain(points, NumDimensions, _domain);
        EvaluationArguments.ValidateDerivativeOrder(derivativeOrder, NumDimensions, maxDerivativeOrder: MaxDerivativeOrder);

        int N = points.Length;
        double[] results = new double[N];

        // Compute piece index for each point
        int[] flatIndices = new int[N];
        for (int i = 0; i < N; i++)
        {
            CheckKnotBoundary(points[i], derivativeOrder);
            var (flatIdx, _) = FindPiece(points[i]);
            flatIndices[i] = flatIdx;
        }

        // Group by piece and batch-eval
        var groups = new Dictionary<int, List<int>>();
        for (int i = 0; i < N; i++)
        {
            if (!groups.TryGetValue(flatIndices[i], out var list))
            {
                list = new List<int>();
                groups[flatIndices[i]] = list;
            }
            list.Add(i);
        }

        foreach (var kvp in groups)
        {
            var piece = Pieces[kvp.Key]!;
            var indices = kvp.Value;
            var subPoints = indices.Select(i => points[i]).ToArray();
            var subResults = piece.VectorizedEvalBatch(subPoints, derivativeOrder);
            for (int j = 0; j < indices.Count; j++)
                results[indices[j]] = subResults[j];
        }

        return results;
    }

    // ------------------------------------------------------------------
    // Error estimation
    // ------------------------------------------------------------------

    /// <summary>
    /// Estimate the supremum-norm interpolation error.
    /// Returns the maximum error estimate across all pieces.
    /// </summary>
    /// <returns>The maximum per-piece coefficient-decay error estimate.</returns>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    public double ErrorEstimate()
    {
        if (!Built)
            throw new InvalidOperationException("Call Build() before ErrorEstimate().");

        if (_cachedErrorEstimate.HasValue)
            return _cachedErrorEstimate.Value;

        double maxError = 0.0;
        foreach (var piece in Pieces)
            maxError = Math.Max(maxError, piece!.ErrorEstimate());

        _cachedErrorEstimate = maxError;
        return maxError;
    }

    // ------------------------------------------------------------------
    // Properties
    // ------------------------------------------------------------------

    /// <summary>Total number of pieces (Cartesian product of per-dimension intervals).</summary>
    public int NumPieces
    {
        get
        {
            return TensorShape.Length(Shape, nameof(NumPieces));
        }
    }

    /// <summary>Total number of function evaluations used during build.</summary>
    public int TotalBuildEvals
    {
        get
        {
            if (NestedNNodes != null)
            {
                long nestedTotal = 0;
                foreach (var multiIdx in NdIndex(Shape))
                {
                    var pieceNNodes = new int[NumDimensions];
                    for (int d = 0; d < NumDimensions; d++)
                        pieceNNodes[d] = NestedNNodes[d][multiIdx[d]];
                    nestedTotal = checked(nestedTotal +
                        TensorShape.CheckedProduct(pieceNNodes, nameof(TotalBuildEvals)));
                }
                return TensorShape.RequireArrayLength(nestedTotal, nameof(TotalBuildEvals));
            }

            if (_nNodes.Any(n => n <= 0))
            {
                if (Pieces == null || Pieces.All(p => p == null)) return 0;
                long sum = 0;
                foreach (var piece in Pieces)
                    if (piece != null) sum = checked(sum + piece.NEvaluations);
                return TensorShape.RequireArrayLength(sum, nameof(TotalBuildEvals));
            }

            long perPiece = TensorShape.CheckedProduct(_nNodes, nameof(TotalBuildEvals));
            long total = checked(NumPieces * perPiece);
            return TensorShape.RequireArrayLength(total, nameof(TotalBuildEvals));
        }
    }

    // ------------------------------------------------------------------
    // Static factory: WithSpecialPoints
    // ------------------------------------------------------------------

    /// <summary>
    /// Create a <see cref="ChebyshevSpline"/> with kinks declared via <paramref name="specialPoints"/>
    /// (a more user-friendly name than <c>knots</c> when the function has known non-smooth points).
    /// Functionally equivalent to passing the same values as knots to a regular constructor.
    /// </summary>
    /// <remarks>
    /// Declaring special points changes the representation from one dense
    /// tensor to a piecewise spline, so this factory returns an unbuilt
    /// <see cref="ChebyshevSpline"/> directly. Exactly one of
    /// <paramref name="nNodesNested"/>, <paramref name="nNodes"/>, or
    /// <paramref name="errorThreshold"/> must be supplied.
    /// </remarks>
    /// <param name="function">Function to approximate.</param>
    /// <param name="numDimensions">Number of input dimensions.</param>
    /// <param name="domain">Bounds per dimension.</param>
    /// <param name="specialPoints">Per-dim list of kink locations. Equivalent to knots;
    /// outer length must equal <paramref name="numDimensions"/>.</param>
    /// <param name="nNodesNested">Per-sub-interval node counts (per dim, per piece).
    /// Mutually exclusive with <paramref name="errorThreshold"/>.</param>
    /// <param name="nNodes">Flat per-dim node counts (shared across pieces).
    /// Mutually exclusive with <paramref name="nNodesNested"/> and <paramref name="errorThreshold"/>.</param>
    /// <param name="errorThreshold">Finite positive target error per piece.
    /// Mutually exclusive with <paramref name="nNodes"/>/<paramref name="nNodesNested"/>.</param>
    /// <param name="maxN">Cap on doubling-loop nodes per dimension (default 64).</param>
    /// <param name="maxDerivativeOrder">Maximum derivative order to support (default 2).</param>
    /// <returns>An unbuilt <see cref="ChebyshevSpline"/> ready for <c>Build()</c>.</returns>
    public static ChebyshevSpline WithSpecialPoints(
        Func<double[], object?, double> function,
        int numDimensions,
        double[][] domain,
        double[][] specialPoints,
        int[][]? nNodesNested = null,
        int[]? nNodes = null,
        double? errorThreshold = null,
        int maxN = 64,
        int maxDerivativeOrder = 2)
    {
        ArgumentNullException.ThrowIfNull(specialPoints);

        if (specialPoints.Length != numDimensions)
            throw new ArgumentException(
                $"specialPoints must have {numDimensions} entries, got {specialPoints.Length}");

        // Validate using existing knots validator (sorted, strictly inside, no dupes).
        ValidateKnots(numDimensions, domain, specialPoints);

        int suppliedFormCount =
            (nNodesNested != null ? 1 : 0) +
            (nNodes != null ? 1 : 0) +
            (errorThreshold != null ? 1 : 0);

        if (suppliedFormCount == 0)
            throw new ArgumentException(
                "WithSpecialPoints requires exactly one of: nNodesNested, nNodes, or errorThreshold.");
        if (suppliedFormCount > 1)
            throw new ArgumentException(
                "WithSpecialPoints accepts only one of nNodesNested, nNodes, or errorThreshold (not multiple).");

        if (nNodesNested != null)
            return new ChebyshevSpline(function, numDimensions, domain,
                nNodesNested, specialPoints, maxDerivativeOrder);

        if (nNodes != null)
        {
            // Delegate to the flat int[] ctor (no errorThreshold, no maxN on that overload).
            int[] flatNodes = nNodes;
            return new ChebyshevSpline(function, numDimensions, domain,
                flatNodes, specialPoints, maxDerivativeOrder);
        }

        // errorThreshold path: every dim auto-N.
        return new ChebyshevSpline(function, numDimensions, domain,
            nNodes: (int?[]?)null, knots: specialPoints,
            errorThreshold: errorThreshold, maxN: maxN, maxDerivativeOrder: maxDerivativeOrder);
    }

    // ------------------------------------------------------------------
    // Serialization
    // ------------------------------------------------------------------

    /// <summary>
    /// Save the built spline to a file.
    /// </summary>
    /// <param name="path">Destination file path.</param>
    /// <param name="format">"json" (default) or "binary". Binary writes the
    /// documented .pcb primitive layout and requires shared flat, non-nested
    /// nNodes across all pieces.</param>
    public void Save(string path, string format = "json")
    {
        if (!Built)
            throw new InvalidOperationException(
                "Cannot save an unbuilt spline. Call Build() first.");

        switch (format)
        {
            case "json":
                SaveJson(path);
                break;
            case "binary":
                EnsureBinarySerializable();
                SaveBinary(path);
                break;
            default:
                throw new ArgumentException(
                    $"Unknown format '{format}'. Expected 'json' or 'binary'.",
                    nameof(format));
        }
    }

    private void SaveJson(string path)
    {
        var state = new SplineSerializationState
        {
            JsonVersion = Internal.ModelFile.JsonVersion,
            NumDimensions = NumDimensions,
            Domain = _domain,
            NNodes = _nNodes,
            MaxDerivativeOrder = MaxDerivativeOrder,
            Knots = _knots,
            BuildTime = BuildTime,
            PieceStates = Pieces.Select(p => new PieceState
            {
                NNodes = p!.NNodesStorage,
                TensorValues = p.TensorValuesStorage!,
                BuildTime = p.BuildTime,
                NEvaluations = p.NEvaluations,
                AdaptiveErrorEstimate = ErrorThreshold.HasValue ? p.ErrorEstimate() : null,
                BuildWarning = p.BuildWarning,
            }).ToArray(),
            OriginalNNodes = OriginalNNodes.Length > 0 ? OriginalNNodes : null,
            ErrorThreshold = ErrorThreshold,
            MaxN = MaxN,
            NestedNNodes = NestedNNodes,
            Descriptor = _descriptor,
            RegisteredDerivativeOrders = _registeredDerivativeOrders.Count > 0
                ? _registeredDerivativeOrders.Select(o => (int[])o.Clone()).ToArray()
                : null,
        };

        Internal.ModelFile.WriteJson(path, state);
    }

    private void EnsureBinarySerializable()
    {
        bool hasSharedPositiveNodes = _nNodes.Length == NumDimensions && _nNodes.All(n => n > 0);
        bool allPiecesShareNodes = Pieces.All(p => p != null && p.NNodesStorage.SequenceEqual(_nNodes));
        if (NestedNNodes != null || !hasSharedPositiveNodes || !allPiecesShareNodes)
            throw new NotSupportedException(
                "binary format requires shared positive n_nodes across pieces; " +
                "use format='json' for adaptive or nested-n_nodes splines");
    }

    private void SaveBinary(string path)
    {
        Internal.ModelFile.WriteBinary(path, w =>
        {
            Internal.PcbFormat.WriteHeader(w, Internal.PcbFormat.ClassTagSpline);
            var pieceTensors = Pieces.Select(p => p!.TensorValuesStorage!).ToArray();
            Internal.PcbFormat.WriteSplineBody(w, _domain, _nNodes, _knots, pieceTensors);
        });
    }

    /// <summary>
    /// Read the major version byte of a .pcb binary file without deserializing the body.
    /// Useful for forward-compat tooling.
    /// </summary>
    /// <param name="path">Path to a .pcb file.</param>
    /// <returns>The major format version (currently 1).</returns>
    /// <exception cref="FileNotFoundException">Thrown if the path does not exist.</exception>
    /// <exception cref="InvalidDataException">Thrown if the file is not a .pcb file
    /// (no magic header) or is shorter than 12 bytes.</exception>
    public static int PeekFormatVersion(string path)
        => Internal.PcbFormat.PeekFormatVersion(path);

    /// <summary>
    /// Load a previously saved spline from a file. Auto-detects binary
    /// (.pcb magic) vs JSON format.
    /// </summary>
    /// <param name="path">Path to the saved file.</param>
    /// <param name="maxDerivativeOrder">Derivative limit of the loaded model. By default, the limit
    /// saved in a JSON file, or 2 for a .pcb file, which does not store it. It must not be below the
    /// orders of the derivative IDs saved in a JSON file.</param>
    /// <returns>The restored spline.</returns>
    /// <exception cref="InvalidDataException">If a .pcb file has a non-spline class tag
    /// or if the serialized state is malformed or has derivative IDs above
    /// <paramref name="maxDerivativeOrder"/>.</exception>
    public static ChebyshevSpline Load(string path, int? maxDerivativeOrder = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(maxDerivativeOrder ?? 0, nameof(maxDerivativeOrder));
        if (Internal.PcbFormat.IsBinary(path))
            return LoadBinary(path, maxDerivativeOrder ?? 2);
        return LoadJson(path, maxDerivativeOrder);
    }

    private static ChebyshevSpline LoadBinary(string path, int maxDerivativeOrder)
    {
        using var fs = File.OpenRead(path);
        using var r = new BinaryReader(fs);
        var header = Internal.PcbFormat.ReadHeader(r);
        if (header.ClassTag != Internal.PcbFormat.ClassTagSpline)
            throw new InvalidDataException(
                $"binary file class_tag={header.ClassTag} is not ChebyshevSpline " +
                $"(tag {Internal.PcbFormat.ClassTagSpline}); " +
                $"call ChebyshevApproximation.Load instead if class_tag={Internal.PcbFormat.ClassTagApproximation}");

        var (domain, nNodes, knots, pieceTensors) = Internal.PcbFormat.ReadSplineBody(r);
        Internal.ModelFile.CheckMatrixSize(Enumerable.Repeat(nNodes, pieceTensors.Length));
        var spline = FromValues(pieceTensors, domain.Length, domain, nNodes, knots, maxDerivativeOrder);
        spline._constructorType = "load";
        return spline;
    }

    private static ChebyshevSpline LoadJson(string path, int? maxDerivativeOrder) =>
        Internal.ModelFile.LoadJson<SplineSerializationState, ChebyshevSpline>(path, state =>
        {
            state.MaxDerivativeOrder = maxDerivativeOrder ?? state.MaxDerivativeOrder;
            if (state.Type != "ChebyshevSpline")
                throw new ArgumentException($"Expected type ChebyshevSpline, got {state.Type}");

            int numDimensions = state.NumDimensions;
            ValidateKnots(numDimensions, state.Domain, state.Knots);
            if (state.OriginalNNodes is { Length: > 0 } requested)
                ValidateOptionalNNodes(numDimensions, requested);
            if (state.NestedNNodes != null)
                ValidateNestedNNodes(numDimensions, state.NestedNNodes, state.Knots);
            // An automatic count is saved as 0, because each piece chooses its own.
            int smallest = state.ErrorThreshold.HasValue ? 0 : 1;
            if (state.NNodes?.Length != numDimensions || state.NNodes.Any(n => n < smallest))
                throw new ArgumentException("NNodes must hold a valid count for every dimension.");
            if (state.ErrorThreshold is < 0 || state.MaxN < 1)
                throw new ArgumentException("ErrorThreshold must not be negative, and MaxN must be at least 1.");

            var intervals = ComputeIntervals(numDimensions, state.Domain, state.Knots);
            int[] shape = intervals.Select(axis => axis.Length).ToArray();
            if (state.PieceStates?.Length != TensorShape.Length(shape, nameof(Load)) ||
                state.PieceStates.Any(piece => piece?.NNodes is null))
                throw new ArgumentException("PieceStates must hold one complete piece per interval.");
            Internal.ModelFile.CheckMatrixSize(state.PieceStates.Select(piece => piece.NNodes));

            var pieces = state.PieceStates.Select((saved, index) =>
            {
                double[][] domain = FlatToMultiIndex(index, shape)
                    .Select((k, d) => new[] { intervals[d][k].lo, intervals[d][k].hi }).ToArray();
                var piece = ChebyshevApproximation.FromValues(
                    saved.TensorValues, numDimensions, domain, saved.NNodes, state.MaxDerivativeOrder);
                piece.BuildTime = saved.BuildTime;
                piece.NEvaluations = saved.NEvaluations;
                if (saved.AdaptiveErrorEstimate is double observed)
                    piece.SetCachedErrorEstimate(observed);
                piece.BuildWarning = saved.BuildWarning;
                return (ChebyshevApproximation?)piece;
            }).ToArray();

            var spline = new ChebyshevSpline
            {
                NumDimensions = numDimensions,
                _domain = state.Domain,
                _nNodes = state.NNodes,
                MaxDerivativeOrder = state.MaxDerivativeOrder,
                _knots = state.Knots,
                Intervals = intervals,
                Shape = shape,
                Pieces = pieces,
                Built = true,
                BuildTime = state.BuildTime,
                OriginalNNodes = state.OriginalNNodes ?? [],
                ErrorThreshold = state.ErrorThreshold,
                MaxN = state.MaxN,
                NestedNNodes = state.NestedNNodes,
                _descriptor = state.Descriptor,
                _constructorType = "load",
            };
            Internal.ModelFile.RestoreDerivatives(
                state.RegisteredDerivativeOrders, numDimensions, state.MaxDerivativeOrder,
                spline._registeredDerivativeOrders, spline._derivativeIdRegistry);
            return spline;
        });

    private static int[] FlatToMultiIndex(int flatIndex, int[] shape)
    {
        var multi = new int[shape.Length];
        int rem = flatIndex;
        for (int dim = shape.Length - 1; dim >= 0; dim--)
        {
            multi[dim] = rem % shape[dim];
            rem /= shape[dim];
        }
        return multi;
    }

    // ------------------------------------------------------------------
    // Nodes and FromValues
    // ------------------------------------------------------------------

    /// <summary>
    /// Generate Chebyshev nodes for every piece without evaluating any function.
    /// </summary>
    /// <param name="numDimensions">Number of dimensions.</param>
    /// <param name="domain">Lower and upper bounds for each dimension.</param>
    /// <param name="nNodes">Number of Chebyshev nodes per dimension per piece.</param>
    /// <param name="knots">Knot positions for each dimension (may be empty).</param>
    /// <returns>A <see cref="SplineNodeInfo"/> with per-piece node info.</returns>
    /// <exception cref="ArgumentException">If dimensions, domains, knots, or node counts are invalid, or if any piece grid is too large to materialize.</exception>
    public static SplineNodeInfo Nodes(
        int numDimensions, double[][] domain, int[] nNodes, double[][] knots)
    {
        ValidateKnots(numDimensions, domain, knots);
        ValidateFlatNNodes(numDimensions, nNodes);

        var intervals = ComputeIntervals(numDimensions, domain, knots);
        int[] shape = intervals.Select(iv => iv.Length).ToArray();

        var piecesInfo = new List<SplinePieceNodeInfo>();
        foreach (var multiIdx in NdIndex(shape))
        {
            double[][] subDomain = new double[numDimensions][];
            for (int d = 0; d < numDimensions; d++)
            {
                var iv = intervals[d][multiIdx[d]];
                subDomain[d] = new[] { iv.lo, iv.hi };
            }

            var pieceNodes = ChebyshevApproximation.Nodes(numDimensions, subDomain, nNodes);
            piecesInfo.Add(new SplinePieceNodeInfo
            {
                PieceIndex = (int[])multiIdx.Clone(),
                SubDomain = subDomain,
                NodesPerDim = pieceNodes.NodesPerDim,
                FullGrid = pieceNodes.FullGrid,
                Shape = pieceNodes.Shape,
            });
        }

        int totalPieces = TensorShape.Length(shape, nameof(FromValues));

        return new SplineNodeInfo
        {
            Pieces = piecesInfo.ToArray(),
            NumPieces = totalPieces,
            PieceShape = (int[])shape.Clone(),
        };
    }

    /// <summary>
    /// Create a spline from pre-computed function values on each piece.
    /// </summary>
    /// <param name="pieceValues">Function values for each piece. Length must equal total pieces.</param>
    /// <param name="numDimensions">Number of dimensions.</param>
    /// <param name="domain">Lower and upper bounds for each dimension.</param>
    /// <param name="nNodes">Number of Chebyshev nodes per dimension per piece.</param>
    /// <param name="knots">Knot positions for each dimension.</param>
    /// <param name="maxDerivativeOrder">Maximum derivative order (default 2).</param>
    /// <returns>A fully built spline with no callable source function attached.</returns>
    /// <exception cref="ArgumentException">If the piece count or a piece tensor length does not match the spline grid, or if input values are invalid.</exception>
    public static ChebyshevSpline FromValues(
        double[][] pieceValues,
        int numDimensions,
        double[][] domain,
        int[] nNodes,
        double[][] knots,
        int maxDerivativeOrder = 2)
    {
        ArgumentNullException.ThrowIfNull(pieceValues);
        ValidateKnots(numDimensions, domain, knots);
        ValidateFlatNNodes(numDimensions, nNodes);
        ArgumentOutOfRangeException.ThrowIfNegative(maxDerivativeOrder);

        var intervals = ComputeIntervals(numDimensions, domain, knots);
        int[] shape = intervals.Select(iv => iv.Length).ToArray();

        int totalPieces = TensorShape.Length(shape, nameof(FromValues));

        if (pieceValues.Length != totalPieces)
            throw new ArgumentException(
                $"Expected {totalPieces} piece_values, got {pieceValues.Length}");

        // Validate per-piece shapes
        int expectedSize = TensorShape.Length(nNodes, nameof(FromValues));

        for (int i = 0; i < pieceValues.Length; i++)
        {
            if (pieceValues[i].Length != expectedSize)
                throw new ArgumentException(
                    $"piece_values[{i}] has length {pieceValues[i].Length}, expected {expectedSize}");
        }

        // Build each piece via ChebyshevApproximation.FromValues()
        var pieces = new ChebyshevApproximation?[totalPieces];
        int flatIdx = 0;
        foreach (var multiIdx in NdIndex(shape))
        {
            double[][] subDomain = new double[numDimensions][];
            for (int d = 0; d < numDimensions; d++)
            {
                var iv = intervals[d][multiIdx[d]];
                subDomain[d] = new[] { iv.lo, iv.hi };
            }

            pieces[flatIdx] = ChebyshevApproximation.FromValues(
                pieceValues[flatIdx], numDimensions, subDomain, nNodes,
                maxDerivativeOrder: maxDerivativeOrder);
            flatIdx++;
        }

        var spline = new ChebyshevSpline
        {
            Function = null,
            NumDimensions = numDimensions,
            _domain = domain.Select(d => (double[])d.Clone()).ToArray(),
            _nNodes = (int[])nNodes.Clone(),
            MaxDerivativeOrder = maxDerivativeOrder,
            _knots = knots.Select(k => (double[])k.Clone()).ToArray(),
            Intervals = intervals,
            Shape = shape,
            Pieces = pieces,
            Built = true,
            BuildTime = 0.0,
            _cachedErrorEstimate = null,
        };
        spline._constructorType = "from_values";
        return spline;
    }

    // ------------------------------------------------------------------
    // Internal factory for arithmetic operators
    // ------------------------------------------------------------------

    internal static ChebyshevSpline FromPieces(ChebyshevSpline source, ChebyshevApproximation?[] pieces)
    {
        return new ChebyshevSpline
        {
            Function = null,
            NumDimensions = source.NumDimensions,
            _domain = source._domain.Select(d => (double[])d.Clone()).ToArray(),
            _nNodes = (int[])source._nNodes.Clone(),
            MaxDerivativeOrder = source.MaxDerivativeOrder,
            _knots = source._knots.Select(k => (double[])k.Clone()).ToArray(),
            Intervals = source.Intervals.Select(iv => ((double, double)[])iv.Clone()).ToArray(),
            Shape = (int[])source.Shape.Clone(),
            Pieces = pieces,
            Built = true,
            BuildTime = 0.0,
            OriginalNNodes = (int?[])source.OriginalNNodes.Clone(),
            ErrorThreshold = source.ErrorThreshold,
            MaxN = source.MaxN,
            NestedNNodes = CloneNestedNNodes(source.NestedNNodes),
            _cachedErrorEstimate = null,
        };
    }

    // ------------------------------------------------------------------
    // Extrusion and slicing
    // ------------------------------------------------------------------

    /// <summary>
    /// Add new dimensions where the function is constant.
    /// </summary>
    /// <param name="extrudeParams">Tuples of (dimIndex, bounds, nNodes).</param>
    /// <returns>A new, higher-dimensional spline (already built).</returns>
    public ChebyshevSpline Extrude(params (int dimIndex, double[] bounds, int nNodes)[] extrudeParams)
    {
        if (!Built)
            throw new InvalidOperationException("Call Build() first");

        var sorted = ExtrudeSlice.NormalizeExtrusionParams(extrudeParams, NumDimensions);

        var knots = _knots.Select(k => (double[])k.Clone()).ToList();
        var intervals = Intervals.Select(iv => (((double, double)[])iv.Clone())).ToList();
        var shape = Shape.ToList();
        var domain = _domain.Select(d => (double[])d.Clone()).ToList();
        var nNodes = _nNodes.ToList();
        var nestedNNodes = NestedNNodes?.Select(row => row.ToList()).ToList();
        List<int?>? originalNNodes = OriginalNNodes.Length == NumDimensions
            ? OriginalNNodes.ToList()
            : null;

        foreach (var (dimIdx, bounds, n) in sorted)
        {
            knots.Insert(dimIdx, Array.Empty<double>());
            intervals.Insert(dimIdx, new[] { (bounds[0], bounds[1]) });
            shape.Insert(dimIdx, 1);
            domain.Insert(dimIdx, (double[])bounds.Clone());
            nNodes.Insert(dimIdx, n);
            nestedNNodes?.Insert(dimIdx, new List<int> { n });
            originalNNodes?.Insert(dimIdx, n);
        }

        // Extrude each piece
        var pieces = new ChebyshevApproximation?[Pieces.Length];
        for (int i = 0; i < Pieces.Length; i++)
        {
            var p = Pieces[i]!;
            foreach (var (dimIdx, bounds, n) in sorted)
                p = p.Extrude((dimIdx, bounds, n));
            pieces[i] = p;
        }

        return new ChebyshevSpline
        {
            Function = null,
            NumDimensions = NumDimensions + sorted.Length,
            _domain = domain.ToArray(),
            _nNodes = nNodes.ToArray(),
            MaxDerivativeOrder = MaxDerivativeOrder,
            _knots = knots.ToArray(),
            Intervals = intervals.ToArray(),
            Shape = shape.ToArray(),
            Pieces = pieces,
            Built = true,
            BuildTime = 0.0,
            OriginalNNodes = originalNNodes?.ToArray() ?? Array.Empty<int?>(),
            ErrorThreshold = ErrorThreshold,
            MaxN = MaxN,
            NestedNNodes = nestedNNodes?.Select(row => row.ToArray()).ToArray(),
            _cachedErrorEstimate = null,
        };
    }

    /// <summary>
    /// Fix one or more dimensions at given values, reducing dimensionality.
    /// </summary>
    /// <param name="sliceParams">Tuples of (dimIndex, value).</param>
    /// <returns>A new, lower-dimensional spline (already built).</returns>
    public ChebyshevSpline Slice(params (int dimIndex, double value)[] sliceParams)
    {
        if (!Built)
            throw new InvalidOperationException("Call Build() first");

        var sorted = ExtrudeSlice.NormalizeSlicingParams(sliceParams, NumDimensions);

        // Validate values within domain
        foreach (var (dimIdx, value) in sorted)
        {
            double lo = _domain[dimIdx][0];
            double hi = _domain[dimIdx][1];
            if (value < lo || value > hi)
                throw new ArgumentException(
                    $"Slice value {value} for dim {dimIdx} is outside domain [{lo}, {hi}]");
        }

        var knots = _knots.Select(k => (double[])k.Clone()).ToList();
        var intervals = Intervals.Select(iv => ((double, double)[])iv.Clone()).ToList();
        var shape = Shape.ToList();
        var domain = _domain.Select(d => (double[])d.Clone()).ToList();
        var nNodes = _nNodes.ToList();
        var nestedNNodes = NestedNNodes?.Select(row => row.ToList()).ToList();
        List<int?>? originalNNodes = OriginalNNodes.Length == NumDimensions
            ? OriginalNNodes.ToList()
            : null;

        // Work with pieces as a multi-dimensional index structure
        // Use the shape to track which pieces survive
        var currentPieces = (ChebyshevApproximation?[])Pieces.Clone();
        var currentShape = Shape.ToList();

        foreach (var (dimIdx, value) in sorted) // descending order
        {
            // Find which interval contains the value along this dim
            double[] knotsD = knots[dimIdx];
            int intervalIdx;
            if (knotsD.Length == 0)
            {
                intervalIdx = 0;
            }
            else
            {
                int searchResult = Array.BinarySearch(knotsD, value);
                if (searchResult >= 0)
                    intervalIdx = searchResult + 1;
                else
                    intervalIdx = ~searchResult;
                intervalIdx = Math.Min(intervalIdx, currentShape[dimIdx] - 1);
            }

            // Select only pieces at this interval index along dimIdx
            // and slice each surviving piece
            var newShape = currentShape.ToList();
            newShape.RemoveAt(dimIdx);

            int newTotal = TensorShape.Length(newShape, nameof(Slice));
            var newPieces = new ChebyshevApproximation?[newTotal];

            if (newShape.Count > 0)
            {
                int newFlat = 0;
                foreach (var newMultiIdx in NdIndex(newShape.ToArray()))
                {
                    // Build the multi-index in the old shape by inserting intervalIdx at dimIdx
                    var oldMultiIdx = new int[currentShape.Count];
                    int nd = 0;
                    for (int d = 0; d < currentShape.Count; d++)
                    {
                        if (d == dimIdx)
                            oldMultiIdx[d] = intervalIdx;
                        else
                            oldMultiIdx[d] = newMultiIdx[nd++];
                    }

                    int oldFlat = RavelMultiIndex(oldMultiIdx, currentShape.ToArray());
                    newPieces[newFlat] = currentPieces[oldFlat]!.Slice((dimIdx, value));
                    newFlat++;
                }
            }
            else
            {
                // All dims being sliced — single piece survives
                var oldMultiIdx = new int[currentShape.Count];
                oldMultiIdx[dimIdx] = intervalIdx;
                int oldFlat = RavelMultiIndex(oldMultiIdx, currentShape.ToArray());
                newPieces[0] = currentPieces[oldFlat]!.Slice((dimIdx, value));
            }

            currentPieces = newPieces;
            currentShape.RemoveAt(dimIdx);

            knots.RemoveAt(dimIdx);
            intervals.RemoveAt(dimIdx);
            shape.RemoveAt(dimIdx);
            domain.RemoveAt(dimIdx);
            nNodes.RemoveAt(dimIdx);
            nestedNNodes?.RemoveAt(dimIdx);
            originalNNodes?.RemoveAt(dimIdx);
        }

        return new ChebyshevSpline
        {
            Function = null,
            NumDimensions = NumDimensions - sorted.Length,
            _domain = domain.ToArray(),
            _nNodes = nNodes.ToArray(),
            MaxDerivativeOrder = MaxDerivativeOrder,
            _knots = knots.ToArray(),
            Intervals = intervals.ToArray(),
            Shape = shape.ToArray(),
            Pieces = currentPieces,
            Built = true,
            BuildTime = 0.0,
            OriginalNNodes = originalNNodes?.ToArray() ?? Array.Empty<int?>(),
            ErrorThreshold = ErrorThreshold,
            MaxN = MaxN,
            NestedNNodes = nestedNNodes?.Select(row => row.ToArray()).ToArray(),
            _cachedErrorEstimate = null,
        };
    }

    // ------------------------------------------------------------------
    // Calculus: integration, roots, optimization
    // ------------------------------------------------------------------

    /// <summary>
    /// Integrate the spline over one or more dimensions.
    /// </summary>
    /// <param name="dims">Dimensions to integrate out. Null = all.</param>
    /// <param name="bounds">Sub-intervals in the supplied dimension order. Null = full domain.</param>
    /// <returns>Scalar if all dims integrated, otherwise a lower-dimensional spline.</returns>
    public object Integrate(int[]? dims = null, (double lo, double hi)[]? bounds = null)
    {
        if (!Built)
            throw new InvalidOperationException("Call Build() first");

        (var sortedDims, bounds) = Internal.Calculus.IntegrationAxes(dims, bounds, NumDimensions);

        foreach (int d in sortedDims)
        {
            if (d < 0 || d >= NumDimensions)
                throw new ArgumentException($"dim {d} out of range [0, {NumDimensions - 1}]");
        }

        var perDimBounds = Calculus.NormalizeBounds(sortedDims, bounds, _domain);
        var dimToIdx = new Dictionary<int, int>();
        for (int i = 0; i < sortedDims.Length; i++)
            dimToIdx[sortedDims[i]] = i;

        // Full integration: sum piece integrals (with bounds)
        if (sortedDims.Length == NumDimensions)
        {
            double total = 0.0;
            foreach (var multiIdx in NdIndex(Shape))
            {
                int flat = RavelMultiIndex(multiIdx, Shape);
                var piece = Pieces[flat]!;

                var pieceBounds = new (double lo, double hi)?[NumDimensions];
                bool skip = false;

                for (int d = 0; d < NumDimensions; d++)
                {
                    var bd = perDimBounds[dimToIdx[d]];
                    if (bd == null)
                    {
                        pieceBounds[d] = null;
                    }
                    else
                    {
                        double pieceLo = Intervals[d][multiIdx[d]].lo;
                        double pieceHi = Intervals[d][multiIdx[d]].hi;
                        double overlapLo = Math.Max(bd.Value.lo, pieceLo);
                        double overlapHi = Math.Min(bd.Value.hi, pieceHi);
                        if (overlapLo >= overlapHi)
                        {
                            skip = true;
                            break;
                        }
                        if (overlapLo == pieceLo && overlapHi == pieceHi)
                            pieceBounds[d] = null;
                        else
                            pieceBounds[d] = (overlapLo, overlapHi);
                    }
                }

                if (skip)
                    continue;

                bool allNull = true;
                foreach (var pb in pieceBounds)
                    if (pb != null) { allNull = false; break; }

                if (allNull)
                {
                    total += (double)piece.Integrate();
                }
                else
                {
                    // A null entry means this piece is fully covered in that dim: use its own interval.
                    var pieceIntBounds = new (double lo, double hi)[NumDimensions];
                    for (int d = 0; d < NumDimensions; d++)
                        pieceIntBounds[d] = pieceBounds[d] ?? Intervals[d][multiIdx[d]];
                    total += (double)piece.Integrate(bounds: pieceIntBounds);
                }
            }
            return total;
        }

        // Partial integration: process dims in descending order
        var currentPieces = (ChebyshevApproximation?[])Pieces.Clone();
        var currentShape = Shape.ToList();
        var currentKnots = _knots.Select(k => (double[])k.Clone()).ToList();
        var currentIntervals = Intervals.Select(iv => ((double, double)[])iv.Clone()).ToList();
        var currentDomain = _domain.Select(d => (double[])d.Clone()).ToList();
        var currentNNodes = _nNodes.ToList();
        var currentNestedNNodes = NestedNNodes?.Select(row => row.ToList()).ToList();
        List<int?>? currentOriginalNNodes = OriginalNNodes.Length == NumDimensions
            ? OriginalNNodes.ToList()
            : null;

        foreach (int d in sortedDims.OrderByDescending(x => x))
        {
            var bd = perDimBounds[dimToIdx[d]];

            // For each position in the remaining shape, sum the integrated pieces along dim d.
            var oldShape = currentShape.ToArray();
            var newShape = currentShape.ToList();
            newShape.RemoveAt(d);
            var newPieces = new ChebyshevApproximation?[TensorShape.Length(newShape, nameof(Integrate))];

            int newFlat = 0;
            foreach (var index in NdIndex(newShape.ToArray()))
            {
                ChebyshevApproximation PieceAt(int along) => currentPieces[RavelMultiIndex(
                    index.Take(d).Append(along).Concat(index.Skip(d)).ToArray(), oldShape)]!;

                var integrated = new List<ChebyshevApproximation>();
                for (int along = 0; along < oldShape[d]; along++)
                {
                    var (left, right) = currentIntervals[d][along];
                    double lo = Math.Max(bd?.lo ?? left, left);
                    double hi = Math.Min(bd?.hi ?? right, right);
                    if (lo >= hi)
                        continue;
                    var pieceBounds = lo == left && hi == right ? null : new[] { (lo, hi) };
                    integrated.Add((ChebyshevApproximation)PieceAt(along).Integrate(new[] { d }, pieceBounds));
                }

                if (integrated.Count == 0)
                    integrated.Add((ChebyshevApproximation)PieceAt(0).Integrate(new[] { d }) * 0.0);

                newPieces[newFlat++] = SumPieces(integrated);
            }

            currentPieces = newPieces;
            currentShape.RemoveAt(d);
            currentKnots.RemoveAt(d);
            currentIntervals.RemoveAt(d);
            currentDomain.RemoveAt(d);
            currentNNodes.RemoveAt(d);
            currentNestedNNodes?.RemoveAt(d);
            currentOriginalNNodes?.RemoveAt(d);
        }

        return new ChebyshevSpline
        {
            Function = null,
            NumDimensions = NumDimensions - sortedDims.Length,
            _domain = currentDomain.ToArray(),
            _nNodes = currentNNodes.ToArray(),
            MaxDerivativeOrder = MaxDerivativeOrder,
            _knots = currentKnots.ToArray(),
            Intervals = currentIntervals.ToArray(),
            Shape = currentShape.ToArray(),
            Pieces = currentPieces,
            Built = true,
            BuildTime = 0.0,
            OriginalNNodes = currentOriginalNNodes?.ToArray() ?? Array.Empty<int?>(),
            ErrorThreshold = ErrorThreshold,
            MaxN = MaxN,
            NestedNNodes = currentNestedNNodes?.Select(row => row.ToArray()).ToArray(),
            _cachedErrorEstimate = null,
        };
    }

    /// <summary>Add pieces on one interval, first moving them to the largest grid among them.</summary>
    private static ChebyshevApproximation SumPieces(List<ChebyshevApproximation> pieces)
    {
        int[] counts = Enumerable.Range(0, pieces[0].NumDimensions)
            .Select(d => pieces.Max(p => p.NNodes[d])).ToArray();
        ChebyshevApproximation? sum = null;
        double[] errors = new double[TensorShape.Length(counts, nameof(Integrate))];
        foreach (var piece in pieces)
        {
            var moved = piece;
            if (!piece.NNodes.SequenceEqual(counts))
            {
                double[] values = piece.TensorValuesStorage!;
                for (int d = 0; d < counts.Length; d++)
                    if (piece.NNodes[d] != counts[d])
                        values = ResampleAxis(values, piece, d, counts[d]);
                moved = ChebyshevApproximation.FromValues(
                    values, counts.Length, piece.DomainStorage, counts, piece.MaxDerivativeOrder);
            }
            sum = sum is null ? moved : sum + moved;
            double[] added = ExtrudeSlice.RoundingErrors(moved.TensorValuesStorage!);
            for (int i = 0; i < errors.Length; i++)
                errors[i] += 10 * added[i];  // Each piece is already a rounded sum.
        }
        ExtrudeSlice.ClearRounding(sum!.TensorValuesStorage!, errors);
        return sum;
    }

    private static double[] ResampleAxis(double[] values, ChebyshevApproximation piece, int axis, int count)
    {
        int n = piece.NNodes[axis];
        int inner = TensorShape.Length(piece.NNodes[(axis + 1)..], nameof(Integrate));
        int outer = values.Length / (n * inner);
        var result = new double[TensorShape.Length([outer, count, inner], nameof(Integrate))];
        double[] nodes = BarycentricKernel.MakeNodesForDim(
            piece.DomainStorage[axis][0], piece.DomainStorage[axis][1], count);
        for (int row = 0; row < count; row++)
        {
            var (exact, basis) = BarycentricKernel.InterpolationBasis(
                nodes[row], piece.NodeArraysStorage[axis], piece.WeightsStorage![axis]);
            for (int o = 0; o < outer; o++)
                for (int k = 0; k < n; k++)
                {
                    double weight = basis is null ? (k == exact ? 1.0 : 0.0) : basis[k];
                    for (int i = 0; i < inner; i++)
                        result[(o * count + row) * inner + i] += weight * values[(o * n + k) * inner + i];
                }
        }
        return result;
    }

    /// <summary>
    /// Find the roots of the spline along a specified dimension.
    /// </summary>
    /// <param name="dim">Dimension along which to find roots.</param>
    /// <param name="fixedDims">For multi-D, dict of dim_index -&gt; value for all other dims.</param>
    /// <returns>Sorted array of root locations.</returns>
    public double[] Roots(int? dim = null, Dictionary<int, double>? fixedDims = null)
    {
        if (!Built)
            throw new InvalidOperationException("Call Build() first");

        var (targetDim, sliceParams) = Calculus.ValidateCalculusArgs(
            NumDimensions, dim, fixedDims, _domain);

        ChebyshevSpline sliced = sliceParams.Length > 0 ? Slice(sliceParams) : this;

        // Find roots in each piece
        var allRoots = new List<double>();
        foreach (var piece in sliced.Pieces)
        {
            double[] pieceRoots = Calculus.Roots1D(piece!);
            allRoots.AddRange(pieceRoots);
        }

        AddKnotJumpRoots(sliced, allRoots);

        if (allRoots.Count == 0)
            return Array.Empty<double>();

        allRoots.Sort();

        // Deduplicate near knot boundaries
        if (allRoots.Count > 1)
        {
            double domainScale = Math.Abs(_domain[targetDim][1] - _domain[targetDim][0]);
            var deduped = new List<double> { allRoots[0] };
            for (int i = 1; i < allRoots.Count; i++)
            {
                if (allRoots[i] - allRoots[i - 1] > 1e-10 * domainScale)
                    deduped.Add(allRoots[i]);
            }
            return deduped.ToArray();
        }

        return allRoots.ToArray();
    }

    private static void AddKnotJumpRoots(ChebyshevSpline sliced, List<double> roots)
    {
        if (sliced._knots.Length == 0 || sliced._knots[0].Length == 0)
            return;

        for (int i = 0; i < sliced._knots[0].Length; i++)
        {
            double knot = sliced._knots[0][i];
            var leftPiece = sliced.Pieces[i]!;
            var rightPiece = sliced.Pieces[i + 1]!;
            double leftLimit = leftPiece.Eval(new[] { knot });
            double rightLimit = rightPiece.Eval(new[] { knot });

            if (IsZeroCrossingAtJump(leftLimit, rightLimit))
                roots.Add(knot);
        }
    }

    private static bool IsZeroCrossingAtJump(double leftLimit, double rightLimit)
    {
        return leftLimit < 0.0 && rightLimit > 0.0
            || leftLimit > 0.0 && rightLimit < 0.0;
    }

    /// <summary>
    /// Find the minimum value of the spline along a dimension.
    /// </summary>
    /// <param name="dim">Dimension along which to minimize.</param>
    /// <param name="fixedDims">For multi-D, dict of dim_index -&gt; value for all other dims.</param>
    /// <returns>Tuple of (value, location).</returns>
    public (double value, double location) Minimize(int? dim = null, Dictionary<int, double>? fixedDims = null)
    {
        if (!Built)
            throw new InvalidOperationException("Call Build() first");

        var (targetDim, sliceParams) = Calculus.ValidateCalculusArgs(
            NumDimensions, dim, fixedDims, _domain);

        ChebyshevSpline sliced = sliceParams.Length > 0 ? Slice(sliceParams) : this;

        double bestVal = double.PositiveInfinity;
        double bestLoc = 0.0;
        foreach (var piece in sliced.Pieces)
        {
            var (val, loc) = Calculus.Optimize1D(piece!, "min");
            if (val < bestVal)
            {
                bestVal = val;
                bestLoc = loc;
            }
        }

        return (bestVal, bestLoc);
    }

    /// <summary>
    /// Find the maximum value of the spline along a dimension.
    /// </summary>
    /// <param name="dim">Dimension along which to maximize.</param>
    /// <param name="fixedDims">For multi-D, dict of dim_index -&gt; value for all other dims.</param>
    /// <returns>Tuple of (value, location).</returns>
    public (double value, double location) Maximize(int? dim = null, Dictionary<int, double>? fixedDims = null)
    {
        if (!Built)
            throw new InvalidOperationException("Call Build() first");

        var (targetDim, sliceParams) = Calculus.ValidateCalculusArgs(
            NumDimensions, dim, fixedDims, _domain);

        ChebyshevSpline sliced = sliceParams.Length > 0 ? Slice(sliceParams) : this;

        double bestVal = double.NegativeInfinity;
        double bestLoc = 0.0;
        foreach (var piece in sliced.Pieces)
        {
            var (val, loc) = Calculus.Optimize1D(piece!, "max");
            if (val > bestVal)
            {
                bestVal = val;
                bestLoc = loc;
            }
        }

        return (bestVal, bestLoc);
    }

    // ------------------------------------------------------------------
    // Arithmetic operators
    // ------------------------------------------------------------------

    internal void CheckSplineCompatible(ChebyshevSpline other)
    {
        ArgumentNullException.ThrowIfNull(other);

        // Check base compatibility for the first piece as proxy
        if (NumDimensions != other.NumDimensions)
            throw new ArgumentException($"Dimension mismatch: {NumDimensions} vs {other.NumDimensions}");
        if (!_nNodes.SequenceEqual(other._nNodes))
            throw new ArgumentException(
                $"Node count mismatch: [{string.Join(", ", _nNodes)}] vs [{string.Join(", ", other._nNodes)}]");
        for (int d = 0; d < NumDimensions; d++)
        {
            if (!Algebra.SameInterval(_domain[d], other._domain[d]))
                throw new ArgumentException($"Domain mismatch at dim {d}");
        }
        if (MaxDerivativeOrder != other.MaxDerivativeOrder)
            throw new ArgumentException(
                $"max_derivative_order mismatch: {MaxDerivativeOrder} vs {other.MaxDerivativeOrder}");

        if (!Built) throw new InvalidOperationException("Left operand is not built.");
        if (!other.Built) throw new InvalidOperationException("Right operand is not built.");

        // Check knot compatibility
        if (_knots.Length != other._knots.Length)
            throw new ArgumentException("Knot dimension count mismatch");
        for (int d = 0; d < _knots.Length; d++)
        {
            if (!_knots[d].SequenceEqual(other._knots[d]))
                throw new ArgumentException($"Knot mismatch at dimension {d}");
        }

        if (Pieces.Length != other.Pieces.Length)
            throw new ArgumentException(
                $"Piece count mismatch: {Pieces.Length} vs {other.Pieces.Length}");
        for (int i = 0; i < Pieces.Length; i++)
        {
            var leftNodes = Pieces[i]!.NNodesStorage;
            var rightNodes = other.Pieces[i]!.NNodesStorage;
            if (!leftNodes.SequenceEqual(rightNodes))
                throw new ArgumentException(
                    $"Piece {i} node count mismatch: " +
                    $"[{string.Join(", ", leftNodes)}] vs [{string.Join(", ", rightNodes)}]");
        }
    }

    /// <summary>Add two splines with the same grid and knots.</summary>
    public static ChebyshevSpline operator +(ChebyshevSpline a, ChebyshevSpline b)
    {
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);
        a.CheckSplineCompatible(b);
        var pieces = new ChebyshevApproximation?[a.Pieces.Length];
        for (int i = 0; i < pieces.Length; i++)
        {
            double[] newValues = new double[a.Pieces[i]!.TensorValuesStorage!.Length];
            for (int j = 0; j < newValues.Length; j++)
                newValues[j] = a.Pieces[i]!.TensorValuesStorage![j] + b.Pieces[i]!.TensorValuesStorage![j];
            pieces[i] = ChebyshevApproximation.FromGrid(a.Pieces[i]!, newValues);
        }
        return FromPieces(a, pieces);
    }

    /// <summary>Subtract two splines with the same grid and knots.</summary>
    public static ChebyshevSpline operator -(ChebyshevSpline a, ChebyshevSpline b)
    {
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);
        a.CheckSplineCompatible(b);
        var pieces = new ChebyshevApproximation?[a.Pieces.Length];
        for (int i = 0; i < pieces.Length; i++)
        {
            double[] newValues = new double[a.Pieces[i]!.TensorValuesStorage!.Length];
            for (int j = 0; j < newValues.Length; j++)
                newValues[j] = a.Pieces[i]!.TensorValuesStorage![j] - b.Pieces[i]!.TensorValuesStorage![j];
            pieces[i] = ChebyshevApproximation.FromGrid(a.Pieces[i]!, newValues);
        }
        return FromPieces(a, pieces);
    }

    /// <summary>Multiply spline by a scalar.</summary>
    public static ChebyshevSpline operator *(ChebyshevSpline a, double scalar)
    {
        ArgumentNullException.ThrowIfNull(a);
        if (!a.Built)
            throw new InvalidOperationException("Operand is not built. Call Build() first.");
        Algebra.ValidateFiniteScalar(scalar, nameof(scalar));

        var pieces = new ChebyshevApproximation?[a.Pieces.Length];
        for (int i = 0; i < pieces.Length; i++)
        {
            double[] newValues = new double[a.Pieces[i]!.TensorValuesStorage!.Length];
            for (int j = 0; j < newValues.Length; j++)
                newValues[j] = a.Pieces[i]!.TensorValuesStorage![j] * scalar;
            pieces[i] = ChebyshevApproximation.FromGrid(a.Pieces[i]!, newValues);
        }
        return FromPieces(a, pieces);
    }

    /// <summary>Multiply scalar by spline.</summary>
    public static ChebyshevSpline operator *(double scalar, ChebyshevSpline a)
    {
        return a * scalar;
    }

    /// <summary>Divide spline by a scalar.</summary>
    public static ChebyshevSpline operator /(ChebyshevSpline a, double scalar)
    {
        ArgumentNullException.ThrowIfNull(a);
        if (!a.Built)
            throw new InvalidOperationException("Operand is not built. Call Build() first.");
        Algebra.ValidateFiniteNonZeroDivisor(scalar, nameof(scalar));
        return a * (1.0 / scalar);
    }

    /// <summary>Negate spline.</summary>
    public static ChebyshevSpline operator -(ChebyshevSpline a)
    {
        return a * -1.0;
    }

    // ------------------------------------------------------------------
    // Printing
    // ------------------------------------------------------------------

    /// <summary>Compact string representation.</summary>
    public string ToReprString()
    {
        return $"ChebyshevSpline(" +
            $"dims={NumDimensions}, " +
            $"pieces={NumPieces}, " +
            $"shape=({string.Join(", ", Shape)}), " +
            $"built={Built})";
    }

    /// <inheritdoc/>
    public override string ToString()
    {
        string status = Built ? "built" : "not built";
        int totalEvals = TotalBuildEvals;
        int maxDisplay = 6;

        string nodesStr = "[" + string.Join(", ", Enumerable.Range(0, Math.Min(NumDimensions, maxDisplay)).Select(NodeCountText))
            + (NumDimensions > maxDisplay ? ", ...]" : "]");

        string knotsStr;
        if (NumDimensions > maxDisplay)
            knotsStr = "[" + string.Join(", ", _knots.Take(maxDisplay).Select(k => $"[{string.Join(", ", k)}]")) + ", ...]";
        else
            knotsStr = "[" + string.Join(", ", _knots.Select(k => $"[{string.Join(", ", k)}]")) + "]";

        string shapeStr = string.Join(" x ", Shape);

        string domainStr;
        if (NumDimensions > maxDisplay)
            domainStr = string.Join(" x ", _domain.Take(maxDisplay).Select(d => $"[{d[0]}, {d[1]}]")) + " x ...";
        else
            domainStr = string.Join(" x ", _domain.Select(d => $"[{d[0]}, {d[1]}]"));

        var sb = new StringBuilder();
        sb.AppendLine($"ChebyshevSpline ({NumDimensions}D, {status})");
        sb.AppendLine($"  Nodes:       {nodesStr} per piece");
        sb.AppendLine($"  Knots:       {knotsStr}");
        sb.AppendLine($"  Pieces:      {NumPieces} ({shapeStr})");

        if (Built)
            sb.AppendLine($"  Build:       {BuildTime:F3}s ({totalEvals:N0} function evals)");

        sb.AppendLine($"  Domain:      {domainStr}");

        if (Built)
            sb.Append($"  Error est:   {ErrorEstimate():E2}");
        else
            sb.Length -= Environment.NewLine.Length; // Remove trailing newline from last AppendLine

        return sb.ToString();
    }

    private string NodeCountText(int d)
    {
        int[] counts = Built ? Pieces.Select(p => p!.NNodesStorage[d]).ToArray() : NestedNNodes?[d] ?? [_nNodes[d]];
        int low = counts.Min(), high = counts.Max();
        return high == 0 ? "auto" : low == high ? $"{low}" : $"{low}-{high}";
    }

    // ------------------------------------------------------------------
    // Utility: N-dimensional index iteration (C-order)
    // ------------------------------------------------------------------

    /// <summary>
    /// Iterate over all multi-indices for the given shape in C-order.
    /// Equivalent to the Cartesian product of <c>range(shape[d])</c> for every dimension.
    /// </summary>
    internal static IEnumerable<int[]> NdIndex(int[] shape)
    {
        if (shape.Length == 0)
        {
            yield return Array.Empty<int>();
            yield break;
        }

        int total = TensorShape.Length(shape, nameof(NdIndex));

        for (int flat = 0; flat < total; flat++)
        {
            int[] idx = new int[shape.Length];
            int rem = flat;
            for (int d = shape.Length - 1; d >= 0; d--)
            {
                idx[d] = rem % shape[d];
                rem /= shape[d];
            }
            yield return idx;
        }
    }

    /// <summary>
    /// Convert a multi-index to flat index (C-order/row-major).
    /// Equivalent to np.ravel_multi_index(multi_idx, shape).
    /// </summary>
    internal static int RavelMultiIndex(int[] multiIdx, int[] shape)
    {
        _ = TensorShape.Length(shape, nameof(RavelMultiIndex));
        int flat = 0;
        int stride = 1;
        for (int d = shape.Length - 1; d >= 0; d--)
        {
            flat += multiIdx[d] * stride;
            stride *= shape[d];
        }
        return flat;
    }

    // ------------------------------------------------------------------
    // Serialization types
    // ------------------------------------------------------------------

    // ------------------------------------------------------------------
    // Metadata and workflow accessors
    // ------------------------------------------------------------------

    /// <summary>Set a free-form descriptor string for this spline.</summary>
    public void SetDescriptor(string descriptor) => _descriptor = descriptor;

    /// <summary>Get the descriptor previously set via <see cref="SetDescriptor"/>; null if unset.</summary>
    public string? GetDescriptor() => _descriptor;

    /// <summary>True if <see cref="Build"/>/<see cref="FromValues"/>/<see cref="Load"/> completed.</summary>
    public bool IsConstructionFinished() => Built;

    /// <summary>
    /// How this spline was made: "from_values" (<see cref="FromValues"/> or <see cref="SetOriginalFunctionValues"/>),
    /// "load", "clone", or "function" for everything else. Sums, slices and other derived splines
    /// also report "function".
    /// </summary>
    public string GetConstructorType() => _constructorType;

    /// <summary>Node counts of each piece: one array per piece, in the order of <see cref="GetEvaluationPoints"/>.</summary>
    /// <exception cref="InvalidOperationException">If node counts are automatic and <see cref="Build"/> has not chosen them yet.</exception>
    public int[][] GetUsedNs()
    {
        RequireNodeCounts();
        return Enumerable.Range(0, Pieces.Length).Select(i => PieceGrid(i).NNodes).ToArray();
    }

    private void RequireNodeCounts()
    {
        if (!Built && _nNodes.Any(n => n <= 0))
            throw new InvalidOperationException("Call Build() to resolve adaptive node counts first.");
    }

    /// <summary>Maximum derivative order this spline supports.</summary>
    public int GetMaxDerivativeOrder() => MaxDerivativeOrder;

    /// <summary>
    /// Returns the user-supplied <c>additionalData</c> object passed to the constructor,
    /// or null if none was provided. Same value is threaded through every <c>f(point, data)</c>
    /// call during <see cref="Build"/>.
    /// </summary>
    public object? GetAdditionalData() => _additionalData;

    /// <summary>
    /// Total number of evaluation points across all spline pieces.
    /// </summary>
    /// <returns>The sum of GetNumEvaluationPoints() from each piece.</returns>
    /// <exception cref="InvalidOperationException">If node counts are automatic and <see cref="Build"/> has not chosen them yet.</exception>
    public int GetNumEvaluationPoints()
    {
        RequireNodeCounts();
        long total = 0;
        for (int i = 0; i < Pieces.Length; i++)
            total = checked(total + PieceGrid(i).GetNumEvaluationPoints());
        return TensorShape.RequireArrayLength(total, nameof(GetNumEvaluationPoints));
    }

    /// <summary>
    /// Flat row-major array of all spline piece evaluation points, concatenated sequentially.
    /// Length is GetNumEvaluationPoints() * NumDimensions. Result is lazily built and cached internally.
    /// </summary>
    /// <returns>A snapshot of concatenated piece node coordinates, flattened in row-major order.</returns>
    /// <exception cref="InvalidOperationException">If node counts are automatic and <see cref="Build"/> has not chosen them yet.</exception>
    public double[] GetEvaluationPoints()
    {
        if (_evaluationPointsCache != null) return CloneHelpers.DeepCopy(_evaluationPointsCache)!;

        int total = GetNumEvaluationPoints();
        int coordinateCount = TensorShape.Length([total, NumDimensions], nameof(GetEvaluationPoints));
        var points = new double[coordinateCount];
        int offset = 0;

        for (int i = 0; i < Pieces.Length; i++)
        {
            var piecePts = PieceGrid(i).GetEvaluationPoints();
            Array.Copy(piecePts, 0, points, offset, piecePts.Length);
            offset += piecePts.Length;
        }

        _evaluationPointsCache = points;
        return CloneHelpers.DeepCopy(points)!;
    }

    /// <summary>
    /// Get the knots (special points) used for spline construction.
    /// </summary>
    /// <returns>Interior knots per dimension, or null if no interior knots were used.</returns>
    public double[][]? GetSpecialPoints()
    {
        if (_knots == null) return null;
        bool anyInterior = false;
        foreach (var k in _knots)
            if (k.Length > 0) { anyInterior = true; break; }
        return anyInterior ? _knots.Select(k => (double[])k.Clone()).ToArray() : null;
    }

    /// <summary>
    /// Compute variance-based sensitivity indices aggregated across spline pieces.
    /// Per-piece coefficients are computed under the Chebyshev measure on each piece's
    /// local domain. The piecewise aggregation includes local polynomial variance,
    /// between-piece mean variance, and interactions between interval membership and
    /// local Chebyshev modes. For a single-piece spline, this reduces to the
    /// <see cref="ChebyshevApproximation.SobolIndices"/> index values.
    /// </summary>
    /// <returns>A <see cref="SobolResult"/> with per-dim FirstOrder, TotalOrder, and Chebyshev-weighted global Variance.</returns>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    public SobolResult SobolIndices()
    {
        if (Pieces == null || Pieces.Length == 0 || Pieces.Any(p => p == null || p.TensorValuesStorage == null))
            throw new InvalidOperationException(
                "SobolIndices requires a built ChebyshevSpline. Call Build() first.");

        var pieceCoeffs = new double[Pieces.Length][];
        var pieceCoeffShapes = new int[Pieces.Length][];
        for (int flat = 0; flat < Pieces.Length; flat++)
        {
            var piece = Pieces[flat]!;
            pieceCoeffShapes[flat] = piece.NNodesStorage;
            pieceCoeffs[flat] = Internal.Sensitivity.ChebyshevCoefficientsND(
                piece.TensorValuesStorage!,
                piece.NNodesStorage);
        }

        var intervalLengths = new double[NumDimensions][];
        for (int d = 0; d < NumDimensions; d++)
        {
            intervalLengths[d] = new double[Shape[d]];
            for (int i = 0; i < Shape[d]; i++)
            {
                var (lo, hi) = Intervals[d][i];
                intervalLengths[d][i] = hi - lo;
            }
        }

        return Internal.Sensitivity.ComputeSobolFromPiecewiseCoeffs(
            pieceCoeffs,
            pieceCoeffShapes,
            Shape,
            intervalLengths);
    }

    /// <summary>
    /// Populate this spline's tensor values from a precomputed flat array.
    /// Use it on a new spline instead of <see cref="Build"/>, with one value per row of
    /// <see cref="GetEvaluationPoints"/>. <see cref="Function"/> becomes null, so a later
    /// <see cref="Build"/> cannot replace the values.
    /// </summary>
    /// <param name="values">Flat array concatenating all pieces' values in piece-flat-index order.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="values"/> is null.</exception>
    /// <exception cref="ArgumentException">Thrown when values length does not match the expected total across all pieces.</exception>
    /// <exception cref="InvalidOperationException">Thrown when the spline is already constructed.</exception>
    public void SetOriginalFunctionValues(double[] values)
    {
        ArgumentNullException.ThrowIfNull(values);
        if (Built || Pieces.Any(p => p?.TensorValues != null))
            throw new InvalidOperationException(
                "spline is already constructed; SetOriginalFunctionValues is for splines that are not built yet");

        int totalPieces = TensorShape.Length(Shape, nameof(SetOriginalFunctionValues));

        var pieceSizes = new int[totalPieces];
        long totalExpected = 0;
        for (int p = 0; p < totalPieces; p++)
        {
            var (_, pieceNNodes) = ComputePieceDomainAndN(p);
            int n = TensorShape.Length(pieceNNodes, nameof(SetOriginalFunctionValues));
            pieceSizes[p] = n;
            totalExpected = checked(totalExpected + n);
        }
        int requiredValues = TensorShape.RequireArrayLength(totalExpected, nameof(SetOriginalFunctionValues));

        if (values.Length != requiredValues)
            throw new ArgumentException(
                $"values has {values.Length} entries, expected {requiredValues} across all pieces");
        for (int i = 0; i < values.Length; i++)
        {
            if (!double.IsFinite(values[i]))
                throw new ArgumentException("values contains NaN or Inf", nameof(values));
        }

        var pieces = new ChebyshevApproximation?[totalPieces];
        int offset = 0;
        for (int p = 0; p < totalPieces; p++)
        {
            int sz = pieceSizes[p];
            var pieceValues = new double[sz];
            Array.Copy(values, offset, pieceValues, 0, sz);
            offset += sz;
            var (pieceDomain, pieceNNodes) = ComputePieceDomainAndN(p);
            pieces[p] = ChebyshevApproximation.FromValues(
                pieceValues,
                NumDimensions,
                pieceDomain,
                pieceNNodes,
                MaxDerivativeOrder);
        }

        Function = null;
        Pieces = pieces;
        Built = true;
        _evaluationPointsCache = null;
        _cachedErrorEstimate = null;
        _constructorType = "from_values";
    }

    /// <summary>The piece, or an unbuilt one on the same grid if this spline is not built yet.</summary>
    private ChebyshevApproximation PieceGrid(int flatPieceIdx)
    {
        if (Pieces[flatPieceIdx] is { } piece) return piece;
        var (domain, nNodes) = ComputePieceDomainAndN(flatPieceIdx);
        return new ChebyshevApproximation(Function!, NumDimensions, domain, nNodes, deferBuild: true);
    }

    private (double[][] pieceDomain, int[] pieceNNodes) ComputePieceDomainAndN(int flatPieceIdx)
    {
        // Decompose flat piece index into per-dim piece coords (C-order / row-major).
        var pieceCoords = new int[NumDimensions];
        int rem = flatPieceIdx;
        for (int d = NumDimensions - 1; d >= 0; d--)
        {
            pieceCoords[d] = rem % Shape[d];
            rem /= Shape[d];
        }

        var pieceDomain = new double[NumDimensions][];
        var pieceNNodes = new int[NumDimensions];
        for (int d = 0; d < NumDimensions; d++)
        {
            var iv = Intervals[d][pieceCoords[d]];
            pieceDomain[d] = new[] { iv.lo, iv.hi };
            pieceNNodes[d] = NestedNNodes != null ? NestedNNodes[d][pieceCoords[d]] : _nNodes[d];
        }
        return (pieceDomain, pieceNNodes);
    }

    /// <summary>
    /// Register or look up a derivative-orders tuple. Returns a stable
    /// session-local int id for the same orders. Used in conjunction with
    /// the <c>Eval(point, derivativeId)</c> overload.
    /// </summary>
    /// <param name="orders">Derivative order per dimension.</param>
    /// <returns>A stable int id for this orders tuple (0-based, assigned in registration order).</returns>
    public int GetDerivativeId(int[] orders)
    {
        EvaluationArguments.ValidateDerivativeOrder(orders, NumDimensions, nameof(orders), MaxDerivativeOrder);
        var key = new Internal.TupleKey(orders);
        if (_derivativeIdRegistry.TryGetValue(key, out int existing))
            return existing;
        int id = _registeredDerivativeOrders.Count;
        _registeredDerivativeOrders.Add((int[])orders.Clone());
        _derivativeIdRegistry[key] = id;
        return id;
    }

    /// <summary>
    /// Evaluate the derivative registered under <paramref name="derivativeId"/>. The id comes from
    /// <see cref="GetDerivativeId"/> and is not a derivative order.
    /// </summary>
    /// <param name="point">Evaluation point.</param>
    /// <param name="derivativeId">Id returned by <see cref="GetDerivativeId"/>.</param>
    /// <returns>Interpolated value at the given derivative order.</returns>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when <paramref name="derivativeId"/> has not been registered.</exception>
    public double Eval(double[] point, int derivativeId)
    {
        if (derivativeId < 0 || derivativeId >= _registeredDerivativeOrders.Count)
            throw new ArgumentOutOfRangeException(
                nameof(derivativeId),
                $"derivativeId {derivativeId} not registered. Call GetDerivativeId first.");
        return Eval(point, _registeredDerivativeOrders[derivativeId]);
    }

    internal Dictionary<Internal.TupleKey, int> DerivativeIdRegistry => _derivativeIdRegistry;
    internal List<int[]> RegisteredDerivativeOrders => _registeredDerivativeOrders;

    // ------------------------------------------------------------------
    // Clone
    // ------------------------------------------------------------------

    /// <summary>
    /// Returns a deep copy of this spline. The source <see cref="Function"/>
    /// callable is not duplicated; clones cannot be rebuilt without re-supplying
    /// the function. All precomputed pieces and state are deep-copied.
    /// </summary>
    /// <returns>A fully independent <see cref="ChebyshevSpline"/> with <see cref="Function"/> set to null.</returns>
    public ChebyshevSpline Clone()
    {
        var copy = new ChebyshevSpline();
        copy.NumDimensions = NumDimensions;
        copy.Domain = Internal.CloneHelpers.DeepCopy(_domain)!;
        copy.NNodes = Internal.CloneHelpers.DeepCopy(_nNodes)!;
        copy.Knots = Internal.CloneHelpers.DeepCopy(_knots)!;
        copy.Intervals = Internal.CloneHelpers.DeepCopyIntervals(Intervals)!;
        copy.Shape = Internal.CloneHelpers.DeepCopy(Shape)!;
        copy.MaxDerivativeOrder = MaxDerivativeOrder;
        copy.MaxN = MaxN;
        copy.ErrorThreshold = ErrorThreshold;
        copy.OriginalNNodes = Internal.CloneHelpers.DeepCopy(OriginalNNodes)!;
        copy.NestedNNodes = Internal.CloneHelpers.DeepCopy(NestedNNodes);
        copy.Built = Built;
        copy.BuildTime = BuildTime;
        copy._descriptor = _descriptor;
        copy._additionalData = _additionalData;
        copy._constructorType = "clone";
        copy._evaluationPointsCache = null;
        if (Pieces != null)
        {
            copy.Pieces = new ChebyshevApproximation?[Pieces.Length];
            for (int i = 0; i < Pieces.Length; i++)
                copy.Pieces[i] = Pieces[i]?.Clone();
        }
        foreach (var kv in _derivativeIdRegistry)
            copy._derivativeIdRegistry[kv.Key] = kv.Value;
        foreach (var orders in _registeredDerivativeOrders)
            copy._registeredDerivativeOrders.Add((int[])orders.Clone());
        return copy;
    }

    // ------------------------------------------------------------------
    // Auto-knot detection
    // ------------------------------------------------------------------

    /// <summary>
    /// Place knots at the function's kinks, then build the resulting <see cref="ChebyshevSpline"/>.
    /// Scans each dimension along several lines, because a kink may not show on all of them.
    /// A kink appears as a spike in the second difference. Each spike is narrowed down by
    /// scanning again around it, so the knot lands on the kink rather than on the nearest
    /// scan point.
    /// </summary>
    /// <param name="function">f(point, additionalData) → double; must return finite at every scan point.</param>
    /// <param name="numDimensions">Number of input dimensions.</param>
    /// <param name="domain">Bounds for each dimension as double[ndim][2].</param>
    /// <param name="nNodes">Per-piece node counts; same shape as the regular ctor.</param>
    /// <param name="maxDerivativeOrder">Max derivative order. Default 2.</param>
    /// <param name="additionalData">Optional user data threaded through f calls.</param>
    /// <param name="descriptor">Optional free-form descriptor.</param>
    /// <param name="thresholdFactor">Finite positive spike threshold factor; threshold = thresholdFactor × mean(|d²f|). Default 5.0.</param>
    /// <param name="maxKnotsPerDim">Cap on knots per dimension. Default 5. Zero means no auto-knots.</param>
    /// <param name="nScanPoints">Number of scan points per line. Default 200; must be at least 3. There is one line for a 1-D function and five per dimension otherwise.</param>
    /// <param name="nWorkers">See <see cref="ChebyshevSpline"/> ctor.</param>
    /// <param name="progress">Optional progress reporter; receives the number of evaluations made so far, over the scans and the build.</param>
    /// <param name="verbose">If true, print scan progress.</param>
    /// <returns>A built ChebyshevSpline with the discovered candidate knots.</returns>
    /// <remarks>
    /// Knots split a dimension at a fixed value. A kink whose position depends on the other
    /// inputs, such as <c>max(x + y, 0)</c>, shows up in a different place on each line and gets
    /// no knot. Use a change of variables for those.
    /// <para>
    /// When <paramref name="nWorkers"/> is non-null, <paramref name="function"/> may be
    /// invoked concurrently from multiple threads. Functions that capture mutable state
    /// must use locks or external synchronization, or pass <c>nWorkers: null</c>.
    /// </para>
    /// </remarks>
    public static ChebyshevSpline AutoKnots(
        Func<double[], object?, double> function,
        int numDimensions,
        double[][] domain,
        int[] nNodes,
        int maxDerivativeOrder = 2,
        object? additionalData = null,
        string? descriptor = null,
        double thresholdFactor = 5.0,
        int maxKnotsPerDim = 5,
        int nScanPoints = 200,
        int? nWorkers = null,
        IProgress<int>? progress = null,
        bool verbose = false)
    {
        ArgumentNullException.ThrowIfNull(function);
        ValidateDomain(numDimensions, domain);
        ValidateFlatNNodes(numDimensions, nNodes);

        if (!double.IsFinite(thresholdFactor) || thresholdFactor <= 0)
            throw new ArgumentException("thresholdFactor must be finite and > 0", nameof(thresholdFactor));
        if (maxKnotsPerDim < 0)
            throw new ArgumentException("maxKnotsPerDim must be >= 0", nameof(maxKnotsPerDim));
        if (nScanPoints < 3)
            throw new ArgumentException("nScanPoints must be at least 3 to compute a 2nd-derivative finite difference", nameof(nScanPoints));

        int? effectiveWorkers = Internal.ParallelBuild.NormalizeNWorkers(nWorkers);
        var total = RunningTotal.Of(progress);

        // Scan each dim for curvature spikes; build per-dim knot arrays.
        var allKnots = new double[numDimensions][];
        for (int d = 0; d < numDimensions; d++)
        {
            if (maxKnotsPerDim == 0)
            {
                allKnots[d] = Array.Empty<double>();
                continue;
            }
            allKnots[d] = ScanForKnotsAlongDim(
                function, d, numDimensions, domain, additionalData,
                thresholdFactor, maxKnotsPerDim, nScanPoints,
                effectiveWorkers, total);
        }

        // Construct the resulting spline.
        var sp = new ChebyshevSpline(function, numDimensions, domain, nNodes, allKnots,
            maxDerivativeOrder: maxDerivativeOrder,
            additionalData: additionalData,
            nWorkers: nWorkers,
            progress: total);
        sp.SetDescriptor(descriptor ?? string.Empty);
        sp.Build(verbose: verbose);
        return sp;
    }

    /// <summary>Scan one dimension for kinks. Returns their positions, sorted and capped.</summary>
    private static double[] ScanForKnotsAlongDim(
        Func<double[], object?, double> function,
        int dim,
        int numDimensions,
        double[][] domain,
        object? additionalData,
        double thresholdFactor,
        int maxKnotsPerDim,
        int nScanPoints,
        int? effectiveWorkers,
        RunningTotal? progress)
    {
        const double plastic = 1.32471795724474602596;
        double lo = domain[dim][0], hi = domain[dim][1];
        var found = new List<(double Height, double Position, int Line)>();
        int lines = numDimensions == 1 ? 1 : 5;
        for (int line = 0; line < lines; line++)
        {
            // The midpoint, then a fixed spread of points (R-sequence).
            var at = new double[numDimensions];
            for (int d = 0; d < numDimensions; d++)
                at[d] = domain[d][0] + (domain[d][1] - domain[d][0])
                    * ((0.5 + line * Math.Pow(plastic, -(d + 1))) % 1);

            double[] Bend(double[] xs)
            {
                var points = xs.Select(x =>
                {
                    var point = (double[])at.Clone();
                    point[dim] = x;
                    return point;
                }).ToArray();
                double[] ys = Internal.ParallelBuild.EvaluateInParallel(
                    function, points, additionalData, effectiveWorkers, progress);
                if (!ys.All(double.IsFinite))
                    throw new ArgumentException(
                        $"AutoKnots requires a finite-valued function over the entire domain (non-finite on dim {dim})");
                return SecondDifference(xs, ys);
            }

            double[] scan = Linspace(lo, hi, nScanPoints);
            double[] bend = Bend(scan);
            double limit = thresholdFactor * bend.Average();
            for (int i = 0; i < bend.Length; i++)
            {
                if (bend[i] <= limit || (i > 0 && bend[i] <= bend[i - 1])
                    || (i + 1 < bend.Length && bend[i] < bend[i + 1]))
                    continue;
                double x = LocateKink(Bend, scan[i], scan[i + 2]);
                // A smooth function that is steepest at the edge ends up there.
                if (Math.Min(x - lo, hi - x) > 1e-6 * (hi - lo))
                    found.Add((bend[i], x, line));
            }
        }

        var kept = new List<double>();
        double cell = (hi - lo) / (nScanPoints - 1);
        foreach (var (_, x, line) in found.OrderByDescending(f => f.Height))
        {
            bool isFixed = lines == 1
                || found.Any(f => f.Line != line && Math.Abs(f.Position - x) < cell);
            if (isFixed && kept.All(k => Math.Abs(k - x) > cell)) kept.Add(x);
        }
        return kept.Take(maxKnotsPerDim).Order().ToArray();
    }

    private static double[] Linspace(double lo, double hi, int count)
    {
        var xs = new double[count];
        for (int i = 0; i < count; i++) xs[i] = lo + i * ((hi - lo) / (count - 1));
        xs[^1] = hi;
        return xs;
    }

    /// <summary>Absolute second differences, with anything explained by rounding set to zero.</summary>
    private static double[] SecondDifference(double[] xs, double[] ys)
    {
        double largest = Math.Abs(ys[0]), step = 0;
        for (int i = 1; i < ys.Length; i++)
        {
            largest = Math.Max(largest, Math.Abs(ys[i]));
            step = Math.Max(step, Math.Abs(ys[i] - ys[i - 1]));
        }
        double slope = step / (xs[1] - xs[0]);
        double reach = Math.Max(Math.Abs(xs[0]), Math.Abs(xs[^1]));
        double noise = 16 * (Math.BitIncrement(1.0) - 1) * (largest + reach * slope);

        var bend = new double[ys.Length - 2];
        for (int i = 0; i < bend.Length; i++)
        {
            double value = Math.Abs(ys[i + 2] - ys[i + 1] - (ys[i + 1] - ys[i]));
            bend[i] = value > noise ? value : 0;
        }
        return bend;
    }

    /// <summary>Narrow [lo, hi] around the largest second difference, at most until rounding hides it.</summary>
    private static double LocateKink(Func<double[], double[]> bendAt, double lo, double hi)
    {
        for (int pass = 0; pass < 20; pass++)  // Each pass leaves a quarter of the interval.
        {
            double[] xs = Linspace(lo, hi, 9);
            if (xs.Zip(xs.Skip(1)).Any(pair => pair.First >= pair.Second)) break;
            double[] bend = bendAt(xs);
            double peak = bend.Max();
            if (peak == 0) break;
            int i = Array.IndexOf(bend, peak);
            (lo, hi) = (xs[i], xs[i + 2]);
        }
        return lo + (hi - lo) / 2;
    }

    // ------------------------------------------------------------------
    // Serialization state
    // ------------------------------------------------------------------

    internal class SplineSerializationState : Internal.SavedModel
    {
        public string Type { get; set; } = "ChebyshevSpline";
        public double[][] Knots { get; set; } = [];
        public PieceState[] PieceStates { get; set; } = [];
        public int?[]? OriginalNNodes { get; set; }
        public double? ErrorThreshold { get; set; }
        public int MaxN { get; set; } = 64;
        public int[][]? NestedNNodes { get; set; }
    }

    /// <summary>A saved piece. Its domain follows from the knots.</summary>
    internal class PieceState
    {
        public int[] NNodes { get; set; } = [];
        public double[] TensorValues { get; set; } = [];
        public double BuildTime { get; set; }
        public int NEvaluations { get; set; }
        public double? AdaptiveErrorEstimate { get; set; }
        public string? BuildWarning { get; set; }
    }
}

/// <summary>Node information for a single piece of a spline.</summary>
public class SplinePieceNodeInfo
{
    /// <summary>Multi-index of this piece.</summary>
    public int[] PieceIndex { get; set; } = Array.Empty<int>();
    /// <summary>Sub-domain bounds for this piece.</summary>
    public double[][] SubDomain { get; set; } = Array.Empty<double[]>();
    /// <summary>Per-dimension node arrays.</summary>
    public double[][] NodesPerDim { get; set; } = Array.Empty<double[]>();
    /// <summary>Full Cartesian product grid.</summary>
    public double[][] FullGrid { get; set; } = Array.Empty<double[]>();
    /// <summary>Tensor shape.</summary>
    public int[] Shape { get; set; } = Array.Empty<int>();
}

/// <summary>Node information for all pieces of a spline.</summary>
public class SplineNodeInfo
{
    /// <summary>Per-piece node info.</summary>
    public SplinePieceNodeInfo[] Pieces { get; set; } = Array.Empty<SplinePieceNodeInfo>();
    /// <summary>Total number of pieces.</summary>
    public int NumPieces { get; set; }
    /// <summary>Per-dimension piece counts.</summary>
    public int[] PieceShape { get; set; } = Array.Empty<int>();
}
