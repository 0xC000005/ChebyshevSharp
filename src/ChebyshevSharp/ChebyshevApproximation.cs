using System.Diagnostics;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using ChebyshevSharp.Internal;
using MathNet.Numerics.LinearAlgebra;
using MathNet.Numerics.LinearAlgebra.Double;

namespace ChebyshevSharp;

/// <summary>
/// Dense multi-dimensional Chebyshev interpolation on a full tensor-product grid.
/// Provides barycentric evaluation and spectral differentiation on the represented
/// polynomial interpolant.
/// </summary>
public class ChebyshevApproximation
{
    private double[][] _domain = Array.Empty<double[]>();
    private int[] _nNodes = Array.Empty<int>();
    private double[][] _nodeArrays = Array.Empty<double[]>();
    private double[]? _tensorValues;
    private double[][]? _weights;
    private double[][,]? _diffMatrices;

    /// <summary>
    /// Function of one point used by <see cref="Build()"/>. Null if the function takes many points
    /// per call, and for objects restored from saved numerical state or created by
    /// value-based/transformation APIs.
    /// </summary>
    public Func<double[], double>? Function => Source?.Pointwise;

    internal SampledFunction? Source { get; private set; }

    /// <summary>Number of input dimensions.</summary>
    public int NumDimensions { get; internal set; }

    /// <summary>Domain bounds for each dimension, as <c>[lo, hi]</c> pairs.</summary>
    public double[][] Domain
    {
        get => CloneHelpers.DeepCopy(_domain)!;
        internal set => _domain = value ?? Array.Empty<double[]>();
    }

    /// <summary>Number of Chebyshev nodes per dimension.</summary>
    public int[] NNodes
    {
        get => CloneHelpers.DeepCopy(_nNodes)!;
        internal set => _nNodes = value ?? Array.Empty<int>();
    }

    /// <summary>Maximum supported derivative order.</summary>
    public int MaxDerivativeOrder { get; internal set; } = 2;

    /// <summary>Chebyshev nodes per dimension, each sorted ascending.</summary>
    public double[][] NodeArrays
    {
        get => CloneHelpers.DeepCopy(_nodeArrays)!;
        internal set => _nodeArrays = value ?? Array.Empty<double[]>();
    }

    /// <summary>Flat tensor of function values at all node combinations (C-order).</summary>
    public double[]? TensorValues
    {
        get => CloneHelpers.DeepCopy(_tensorValues);
        internal set => _tensorValues = value;
    }

    /// <summary>Barycentric weights per dimension.</summary>
    public double[][]? Weights
    {
        get => CloneHelpers.DeepCopy(_weights);
        internal set => _weights = value;
    }

    /// <summary>Spectral differentiation matrices per dimension.</summary>
    public double[][,]? DiffMatrices
    {
        get => CloneHelpers.DeepCopy(_diffMatrices);
        internal set => _diffMatrices = value;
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

    internal double[][] NodeArraysStorage
    {
        get => _nodeArrays;
        set => _nodeArrays = value;
    }

    internal double[]? TensorValuesStorage
    {
        get => _tensorValues;
        set => _tensorValues = value;
    }

    internal double[][]? WeightsStorage
    {
        get => _weights;
        set => _weights = value;
    }

    internal double[][,]? DiffMatricesStorage
    {
        get => _diffMatrices;
        set => _diffMatrices = value;
    }

    /// <summary>Time taken by Build() in seconds.</summary>
    public double BuildTime { get; internal set; }

    /// <summary>Number of function evaluations during Build().</summary>
    public int NEvaluations { get; internal set; }

    /// <summary>Target supremum-norm error for auto-N construction. Null in fixed-N mode.</summary>
    public double? ErrorThreshold { get; internal set; }

    /// <summary>Free text about the model. It is saved, cloned and shown by <see cref="ToString"/>.</summary>
    public string? Descriptor { get; set; }

    /// <summary>Whether the model holds values: built, loaded, or made from values or other models.</summary>
    public bool Built => _tensorValues != null;

    /// <summary>Maximum nodes per dimension for the auto-N doubling loop. Default 64.</summary>
    public int MaxN { get; internal set; } = 64;

    /// <summary>
    /// Set by Build() if maxN was reached before errorThreshold was satisfied, and by
    /// <see cref="FromSamples"/> if the samples are too few or too uneven. Null otherwise.
    /// </summary>
    public string? BuildWarning { get; internal set; }

    /// <summary>The user's original nNodes argument with null sentinels intact, used to dispatch a re-run of the doubling loop on a second Build() call.</summary>
    internal int?[] OriginalNNodes { get; set; } = Array.Empty<int?>();

    private double? _cachedErrorEstimate;

    private string _constructorType = "function";
    private IProgress<int>? _progress;
    private double[]? _evaluationPointsCache;
    private readonly Dictionary<Internal.TupleKey, int> _derivativeIdRegistry = new();
    private readonly List<int[]> _registeredDerivativeOrders = new();
    private double[][]? _specialPoints;

    /// <summary>Internal hook for AdaptiveBuild to seed the error-estimate cache after each iteration.</summary>
    internal void SetCachedErrorEstimate(double value) => _cachedErrorEstimate = value;

    /// <summary>
    /// Create a new ChebyshevApproximation.
    /// </summary>
    /// <param name="function">Function to approximate: f(point) -> double.</param>
    /// <param name="domain">Bounds for each dimension as double[ndim][2].</param>
    /// <param name="nNodes">Number of Chebyshev nodes per dimension.</param>
    /// <param name="maxDerivativeOrder">Maximum derivative order to support (default 2).</param>
    /// <param name="deferBuild">If true, compute the nodes when they are first needed instead of in the constructor.</param>
    /// <param name="nWorkers">Number of parallel workers for Build(): null (sequential), -1 (all cores), or positive int.</param>
    /// <param name="progress">Optional progress reporter; receives the number of evaluations made so far in this build.</param>
    /// <remarks>
    /// When <paramref name="nWorkers"/> is non-null, <paramref name="function"/> may be
    /// invoked concurrently from multiple threads via <c>Parallel.For</c>. Functions that
    /// capture mutable state must use locks or external synchronization, or pass
    /// <c>nWorkers: null</c> (the default).
    /// </remarks>
    public ChebyshevApproximation(
        Func<double[], double> function,
        double[][] domain,
        int[] nNodes,
        int maxDerivativeOrder = 2,
        bool deferBuild = false,
        int? nWorkers = null,
        IProgress<int>? progress = null)
        : this(new SampledFunction(function, nWorkers), domain, nNodes, maxDerivativeOrder, deferBuild, progress)
    {
    }

    /// <summary>
    /// Create a grid without a function. Use it with <see cref="Basis"/>, and give the values to
    /// <see cref="SetOriginalFunctionValues"/>.
    /// </summary>
    /// <param name="domain">Bounds for each dimension as double[ndim][2].</param>
    /// <param name="nNodes">Number of Chebyshev nodes per dimension.</param>
    /// <param name="maxDerivativeOrder">Maximum derivative order to support (default 2).</param>
    public ChebyshevApproximation(double[][] domain, int[] nNodes, int maxDerivativeOrder = 2)
        : this((SampledFunction?)null, domain, nNodes, maxDerivativeOrder, deferBuild: false, progress: null)
    {
    }

    /// <summary>
    /// Create a new ChebyshevApproximation from a function that takes many points per call.
    /// The function gets a matrix with one point per row and returns one value per row.
    /// </summary>
    /// <inheritdoc cref="ChebyshevApproximation(Func{double[], double}, double[][], int[], int, bool, int?, IProgress{int})" path="/param[@name!='function' and @name!='nWorkers']"/>
    public ChebyshevApproximation(
        Func<double[,], double[]> function,
        double[][] domain,
        int[] nNodes,
        int maxDerivativeOrder = 2,
        bool deferBuild = false,
        IProgress<int>? progress = null)
        : this(new SampledFunction(function), domain, nNodes, maxDerivativeOrder, deferBuild, progress)
    {
    }

    internal ChebyshevApproximation(
        SampledFunction? source,
        double[][] domain,
        int[] nNodes,
        int maxDerivativeOrder,
        bool deferBuild,
        IProgress<int>? progress)
    {
        ValidateFixedGridArguments(nameof(ChebyshevApproximation), domain, nNodes);
        ArgumentOutOfRangeException.ThrowIfNegative(maxDerivativeOrder);

        Source = source;
        NumDimensions = domain.Length;
        _domain = domain.Select(d => (double[])d.Clone()).ToArray();
        _nNodes = (int[])nNodes.Clone();
        MaxDerivativeOrder = maxDerivativeOrder;
        _progress = progress;

        if (!deferBuild) EnsureGridNodes();
    }

    private void EnsureGridNodes()
    {
        if (_nodeArrays.Length != 0) return;
        var nodes = new double[NumDimensions][];
        for (int d = 0; d < NumDimensions; d++)
            nodes[d] = BarycentricKernel.MakeNodesForDim(_domain[d][0], _domain[d][1], _nNodes[d]);
        _nodeArrays = nodes;
    }

    private void ComputeGridMatrices()
    {
        EnsureGridNodes();
        // Assign at the end, because rounded nodes can coincide and raise an error.
        double[][] weights = Array.ConvertAll(_nodeArrays, BarycentricKernel.RootWeights);
        _diffMatrices = _nodeArrays.Zip(weights, BarycentricKernel.ComputeDifferentiationMatrix).ToArray();
        _weights = weights;
    }

    // Internal parameterless constructor for factories
    internal ChebyshevApproximation() { }

    /// <summary>
    /// Create a new ChebyshevApproximation with optional error-driven auto-N construction.
    /// </summary>
    /// <param name="function">Function to approximate: f(point) -&gt; double.</param>
    /// <param name="domain">Bounds for each dimension as double[ndim][2].</param>
    /// <param name="nNodes">Number of Chebyshev nodes per dimension; null entries signal auto-N for that dim. Pass null to make every dim auto-N (requires errorThreshold).</param>
    /// <param name="errorThreshold">Finite positive target supremum-norm error. Required if any nNodes entry is null.</param>
    /// <param name="maxN">Cap on nodes per dimension during the doubling loop (default 64, must be at least 3).</param>
    /// <param name="maxDerivativeOrder">Maximum derivative order to support (default 2).</param>
    /// <param name="nWorkers">Number of parallel workers for Build(): null (sequential), -1 (all cores), or positive int.</param>
    /// <param name="progress">Optional progress reporter; receives the number of evaluations made so far in this build.</param>
    /// <remarks>
    /// When <paramref name="nWorkers"/> is non-null, <paramref name="function"/> may be
    /// invoked concurrently from multiple threads via <c>Parallel.For</c>. Functions that
    /// capture mutable state must use locks or external synchronization, or pass
    /// <c>nWorkers: null</c> (the default).
    /// </remarks>
    public ChebyshevApproximation(
        Func<double[], double> function,
        double[][] domain,
        int?[]? nNodes = null,
        double? errorThreshold = null,
        int maxN = 64,
        int maxDerivativeOrder = 2,
        int? nWorkers = null,
        IProgress<int>? progress = null)
        : this(new SampledFunction(function, nWorkers), domain, nNodes, errorThreshold, maxN, maxDerivativeOrder, progress)
    {
    }

    /// <summary>
    /// Create a new ChebyshevApproximation with optional error-driven auto-N construction
    /// from a function that takes many points per call.
    /// The function gets a matrix with one point per row and returns one value per row.
    /// </summary>
    /// <inheritdoc cref="ChebyshevApproximation(Func{double[], double}, double[][], Nullable{int}[], double?, int, int, int?, IProgress{int})" path="/param[@name!='function' and @name!='nWorkers']"/>
    public ChebyshevApproximation(
        Func<double[,], double[]> function,
        double[][] domain,
        int?[]? nNodes = null,
        double? errorThreshold = null,
        int maxN = 64,
        int maxDerivativeOrder = 2,
        IProgress<int>? progress = null)
        : this(new SampledFunction(function), domain, nNodes, errorThreshold, maxN, maxDerivativeOrder, progress)
    {
    }

    internal ChebyshevApproximation(
        SampledFunction source,
        double[][] domain,
        int?[]? nNodes,
        double? errorThreshold,
        int maxN,
        int maxDerivativeOrder,
        IProgress<int>? progress)
    {
        if (maxN < 3)
            throw new ArgumentException(
                $"maxN must be at least 3 (the initial N of the doubling loop), got maxN={maxN}. " +
                "For a grid smaller than 3 per dimension, pass nNodes explicitly.");
        ArgumentOutOfRangeException.ThrowIfNegative(maxDerivativeOrder);
        AdaptiveBuild.ValidateErrorThreshold(errorThreshold);

        ValidateDomainArguments(nameof(ChebyshevApproximation), domain);

        // Normalize nNodes: null array means "all dims auto-N"
        int?[] resolved;
        if (nNodes == null)
        {
            if (errorThreshold == null)
                throw new ArgumentException(
                    "Must provide either nNodes (explicit) or errorThreshold (auto-N). Got neither.");
            resolved = new int?[domain.Length];
        }
        else
        {
            resolved = (int?[])nNodes.Clone();
            if (resolved.Length != domain.Length)
                throw new ArgumentException(
                    $"len(nNodes)={resolved.Length} must equal numDimensions={domain.Length}");
            if (resolved.Any(n => n <= 0))
                throw new ArgumentException("Explicit nNodes entries must be positive.", nameof(nNodes));
            if (resolved.Any(n => n == null) && errorThreshold == null)
                throw new ArgumentException(
                    "Null entries in nNodes require errorThreshold to be set (auto-N mode).");
        }

        Source = source;
        NumDimensions = domain.Length;
        _domain = domain.Select(d => (double[])d.Clone()).ToArray();
        ErrorThreshold = errorThreshold;
        MaxN = maxN;
        MaxDerivativeOrder = maxDerivativeOrder;
        OriginalNNodes = (int?[])resolved.Clone();
        _progress = progress;

        // If all entries are non-null, populate resolved node counts immediately.
        if (resolved.All(n => n != null))
        {
            _nNodes = resolved.Select(n => n!.Value).ToArray();
            ValidateNodeCounts(nameof(ChebyshevApproximation), _nNodes);
            _nodeArrays = new double[domain.Length][];
            for (int d = 0; d < domain.Length; d++)
                _nodeArrays[d] = BarycentricKernel.MakeNodesForDim(domain[d][0], domain[d][1], _nNodes[d]);
        }
        else
        {
            // Auto-N path: resolved node counts are empty until Build().
            _nNodes = Array.Empty<int>();
            _nodeArrays = Array.Empty<double[]>();
        }
    }

    /// <summary>
    /// Build the Chebyshev approximation. Dispatches to the doubling loop if any
    /// dimension was constructed with a null entry in nNodes (auto-N), otherwise
    /// builds on the resolved fixed grid.
    /// </summary>
    /// <exception cref="InvalidOperationException">If this object has no function.</exception>
    /// <exception cref="ArgumentException">If the function returns NaN or Infinity at a grid point.</exception>
    public void Build() => Build(checkPoints: null);

    /// <summary>
    /// Build with automatic node counts that must also fit points you name, such as a narrow
    /// peak that the built-in checks can miss. The grid grows until the error at each point is
    /// at most <see cref="ErrorThreshold"/>, or sets <see cref="BuildWarning"/> at <see cref="MaxN"/>.
    /// </summary>
    /// <param name="checkPoints">Points inside the domain, one coordinate per dimension.</param>
    /// <exception cref="InvalidOperationException">If this object has no function.</exception>
    /// <exception cref="ArgumentException">If points are named but every node count is fixed, if a point is not inside the domain, or if the function returns NaN or Infinity at a sampled point.</exception>
    public void Build(double[][]? checkPoints)
    {
        if (Source == null)
            throw new InvalidOperationException(
                "Cannot build: no function assigned. " +
                "This object was made without one, or holds loaded or supplied values.");

        bool automatic = OriginalNNodes.Any(n => n == null);
        if (checkPoints is { Length: > 0 })
        {
            EvaluationArguments.ValidatePointsInDomain(checkPoints, NumDimensions, _domain, nameof(checkPoints));
            if (!automatic)
                throw new ArgumentException(
                    "checkPoints needs automatic node counts (errorThreshold).", nameof(checkPoints));
        }

        var progress = RunningTotal.Of(_progress);
        if (automatic)
        {
            var candidate = CreateAdaptiveBuildCandidate();
            AdaptiveBuild.RunDoublingLoop(candidate, progress, checkPoints ?? []);
            CommitAdaptiveBuildState(candidate);
            return;
        }

        BuildFixedGrid(progress);
    }

    private ChebyshevApproximation CreateAdaptiveBuildCandidate()
    {
        return new ChebyshevApproximation(
            Source!,
            _domain,
            OriginalNNodes,
            ErrorThreshold,
            MaxN,
            MaxDerivativeOrder,
            progress: null);
    }

    private void CommitAdaptiveBuildState(ChebyshevApproximation candidate)
    {
        _nNodes = candidate._nNodes;
        _nodeArrays = candidate._nodeArrays;
        _tensorValues = candidate._tensorValues;
        _weights = candidate._weights;
        _diffMatrices = candidate._diffMatrices;
        NEvaluations = candidate.NEvaluations;
        BuildTime = candidate.BuildTime;
        BuildWarning = candidate.BuildWarning;
        _cachedErrorEstimate = candidate._cachedErrorEstimate;
        _evaluationPointsCache = null;
        _constructorType = "function";
    }

    /// <summary>
    /// Build on the already-resolved (all-int) grid. The original Build() body,
    /// extracted so the doubling loop can call it once per iteration.
    /// </summary>
    internal void BuildFixedGrid(RunningTotal? progress, double[]? sampled = null)
    {
        int total = TensorShape.Length(_nNodes, nameof(BuildFixedGrid));
        EnsureGridNodes();

        var sw = Stopwatch.StartNew();

        var tensorValues = sampled ?? Source!.Evaluate(SampledFunction.GridPoints(_nodeArrays), progress);

        StoreValues(tensorValues);
        NEvaluations = sampled == null ? total : 0;

        sw.Stop();
        BuildTime = sw.Elapsed.TotalSeconds;
    }

    // Rounded nodes can coincide, which throws. Nothing is assigned before that,
    // so a failed build leaves the model as it was.
    private void StoreValues(double[] tensorValues)
    {
        ComputeGridMatrices();
        _tensorValues = tensorValues;
        _cachedErrorEstimate = null;
    }

    /// <summary>Evaluate the interpolant at a point, without derivatives.</summary>
    /// <param name="point">Query point inside the declared domain, one coordinate per dimension.</param>
    /// <returns>Interpolated value at the query point.</returns>
    /// <exception cref="InvalidOperationException">If the interpolant has not been built or populated from values.</exception>
    /// <exception cref="ArgumentException">If <paramref name="point"/> has the wrong length or contains a non-finite value.</exception>
    /// <exception cref="ArgumentOutOfRangeException">If a point coordinate is outside the declared domain.</exception>
    public double Eval(double[] point) => Eval(point, new int[NumDimensions]);

    /// <summary>
    /// Evaluate the interpolant or a derivative by contracting one axis at a time
    /// with vectorized arithmetic.
    /// </summary>
    /// <param name="point">Query point inside the declared domain, one coordinate per dimension.</param>
    /// <param name="derivativeOrder">Derivative order per dimension.</param>
    /// <returns>Interpolated value or derivative.</returns>
    /// <exception cref="InvalidOperationException">If the interpolant has not been built or populated from values.</exception>
    /// <exception cref="ArgumentException">If <paramref name="point"/> or <paramref name="derivativeOrder"/> has the wrong length.</exception>
    /// <exception cref="ArgumentOutOfRangeException">If a point coordinate is outside the declared domain or a derivative order exceeds <see cref="MaxDerivativeOrder"/>.</exception>
    public double Eval(double[] point, int[] derivativeOrder)
    {
        if (_tensorValues == null)
            throw new InvalidOperationException(
                "Cannot evaluate an unbuilt interpolant. Call Build() or SetOriginalFunctionValues() first.");
        EvaluationArguments.ValidatePointInDomain(point, NumDimensions, _domain);
        EvaluationArguments.ValidateDerivativeOrder(derivativeOrder, NumDimensions, maxDerivativeOrder: MaxDerivativeOrder);

        if (NumDimensions == 1)
            return BarycentricKernel.BarycentricInterpolate(
                point[0], _nodeArrays[0],
                BarycentricKernel.Differentiate(_tensorValues, 1, _diffMatrices![0], derivativeOrder[0]), _weights![0]);
        return BarycentricKernel.Contract(_tensorValues, EvaluationWeights(point, derivativeOrder));
    }

    /// <summary>
    /// Evaluate at multiple points.
    /// </summary>
    /// <param name="points">Points inside the declared domain as double[N][numDimensions].</param>
    /// <param name="derivativeOrder">Derivative order per dimension. Omit it for values.</param>
    /// <returns>Results array of length N.</returns>
    /// <exception cref="InvalidOperationException">If the interpolant has not been built or populated from values.</exception>
    /// <exception cref="ArgumentException">If a point row or <paramref name="derivativeOrder"/> has the wrong length.</exception>
    /// <exception cref="ArgumentOutOfRangeException">If a point coordinate is outside the declared domain or a derivative order exceeds <see cref="MaxDerivativeOrder"/>.</exception>
    public double[] EvalBatch(double[][] points, int[]? derivativeOrder = null)
    {
        if (_tensorValues == null)
            throw new InvalidOperationException("Call Build() first");
        derivativeOrder ??= new int[NumDimensions];
        EvaluationArguments.ValidatePointsInDomain(points, NumDimensions, _domain);
        EvaluationArguments.ValidateDerivativeOrder(derivativeOrder, NumDimensions, maxDerivativeOrder: MaxDerivativeOrder);
        return EvalBatchCore(points, derivativeOrder);
    }

    /// <summary>Evaluate several derivatives at many points.</summary>
    /// <param name="points">Points inside the declared domain as double[N][numDimensions].</param>
    /// <param name="derivativeOrders">Each inner array specifies derivative order per dimension.</param>
    /// <returns>One row per point, with one result per derivative order.</returns>
    /// <exception cref="InvalidOperationException">If the interpolant has not been built or populated from values.</exception>
    /// <exception cref="ArgumentException">If a point row or a derivative-order row has the wrong length.</exception>
    /// <exception cref="ArgumentOutOfRangeException">If a point coordinate is outside the declared domain or a derivative order exceeds <see cref="MaxDerivativeOrder"/>.</exception>
    public double[][] EvalBatch(double[][] points, int[][] derivativeOrders)
    {
        if (_tensorValues == null)
            throw new InvalidOperationException("Call Build() first");
        EvaluationArguments.ValidatePointsInDomain(points, NumDimensions, _domain);
        EvaluationArguments.ValidateDerivativeOrders(derivativeOrders, NumDimensions, maxDerivativeOrder: MaxDerivativeOrder);
        double[][] columns = Array.ConvertAll(derivativeOrders, order => EvalBatchCore(points, order));
        return [.. points.Select((_, i) => Array.ConvertAll(columns, column => column[i]))];
    }

    private double[] EvalBatchCore(double[][] points, int[] derivativeOrder)
    {
        double[] results = new double[points.Length];
        // Differentiating the grid once costs n per grid value. Differentiating the
        // weights costs n² per point. Pick the cheaper one for each axis.
        double[] values = _tensorValues!;
        int[] remaining = (int[])derivativeOrder.Clone();
        for (int d = 0, trail = values.Length; d < NumDimensions; d++)
        {
            trail /= _nNodes[d];
            if (NumDimensions > 1 && (long)points.Length * _nNodes[d] < values.Length) continue;
            values = BarycentricKernel.Differentiate(values, trail, _diffMatrices![d], remaining[d]);
            remaining[d] = 0;
        }

        for (int i = 0; i < points.Length; i++)
            results[i] = NumDimensions == 1
                ? BarycentricKernel.BarycentricInterpolate(points[i][0], _nodeArrays[0], values, _weights![0])
                : BarycentricKernel.Contract(values, EvaluationWeights(points[i], remaining));

        return results;
    }

    /// <summary>
    /// Evaluate every combination of one list of coordinates per dimension, such as a spot and volatility ladder.
    /// With two or more inputs this is much faster than <see cref="EvalBatch(double[][], int[])"/> for many points.
    /// For one input or one point, use <see cref="EvalBatch(double[][], int[])"/>.
    /// </summary>
    /// <param name="axes">One list of coordinates per dimension, in any order. Use one number to hold an input fixed.</param>
    /// <param name="derivativeOrder">Derivative order per dimension. Omit it for values.</param>
    /// <returns>One result per combination, as a flat array. The last dimension changes fastest.</returns>
    /// <exception cref="InvalidOperationException">If the interpolant has not been built or populated from values.</exception>
    /// <exception cref="ArgumentException">If <paramref name="axes"/> or <paramref name="derivativeOrder"/> has the wrong length.</exception>
    /// <exception cref="ArgumentOutOfRangeException">If a coordinate is outside the declared domain or a derivative order exceeds <see cref="MaxDerivativeOrder"/>.</exception>
    public double[] EvalGrid(double[][] axes, int[]? derivativeOrder = null)
    {
        if (_tensorValues == null)
            throw new InvalidOperationException("Call Build() first");
        derivativeOrder ??= new int[NumDimensions];
        int count = EvaluationArguments.ValidateAxes(axes, _domain);
        EvaluationArguments.ValidateDerivativeOrder(derivativeOrder, NumDimensions, maxDerivativeOrder: MaxDerivativeOrder);
        if (count == 0) return [];

        // Start with the axes that shrink the array most, so that no step is larger than the grid or the result.
        double[] result = _tensorValues;
        int[] shape = (int[])_nNodes.Clone();
        foreach (int d in Enumerable.Range(0, NumDimensions).OrderBy(d => (double)axes[d].Length / _nNodes[d]))
        {
            var rows = new double[axes[d].Length, _nNodes[d]];
            for (int i = 0; i < axes[d].Length; i++)
                BarycentricKernel.EvaluationWeights(axes[d][i], _nodeArrays[d], _weights![d], _diffMatrices![d], derivativeOrder[d])
                    .CopyTo(MemoryMarshal.CreateSpan(ref rows[i, 0], _nNodes[d]));
            result = BarycentricKernel.MultiplyAxis(result, TensorShape.Length(shape[(d + 1)..], nameof(EvalGrid)), rows);
            shape[d] = axes[d].Length;
        }
        return result;
    }

    private double[][] EvaluationWeights(double[] point, int[] derivativeOrder)
    {
        var weights = new double[NumDimensions][];
        for (int d = 0; d < NumDimensions; d++)
            weights[d] = BarycentricKernel.EvaluationWeights(
                point[d], _nodeArrays[d], _weights![d], _diffMatrices![d], derivativeOrder[d]);
        return weights;
    }

    /// <summary>
    /// The matrix that turns values on the grid into values, or one derivative, at <paramref name="points"/>.
    /// Multiplied by the values at <see cref="GetEvaluationPoints"/>, it gives what <see cref="EvalBatch(double[][], int[])"/> returns.
    /// </summary>
    /// <remarks>
    /// The matrix does not depend on the values, so you can use it to solve for them, as in a Bellman,
    /// Euler or pricing equation. The model needs a grid but no function:
    /// <c>new ChebyshevApproximation(domain, nNodes)</c>. Give the solution to <see cref="SetOriginalFunctionValues"/>.
    /// The whole matrix is stored, so this is for small grids.
    /// </remarks>
    /// <param name="points">Points inside the declared domain as double[N][numDimensions].</param>
    /// <param name="derivativeOrder">Derivative order per dimension. Omit it for values.</param>
    /// <returns>One row per point and one column per grid point, in the order of <see cref="GetEvaluationPoints"/>.</returns>
    /// <exception cref="InvalidOperationException">If the node counts are automatic and <see cref="Build()"/> has not been called.</exception>
    /// <exception cref="ArgumentException">If a point row or <paramref name="derivativeOrder"/> has the wrong length.</exception>
    /// <exception cref="ArgumentOutOfRangeException">If a point coordinate is outside the declared domain or a derivative order exceeds <see cref="MaxDerivativeOrder"/>.</exception>
    /// <exception cref="OverflowException">If the matrix has more than <see cref="int.MaxValue"/> entries.</exception>
    public double[,] Basis(double[][] points, int[]? derivativeOrder = null)
    {
        int columns = GetNumEvaluationPoints();
        derivativeOrder ??= new int[NumDimensions];
        EvaluationArguments.ValidatePointsInDomain(points, NumDimensions, _domain);
        EvaluationArguments.ValidateDerivativeOrder(derivativeOrder, NumDimensions, maxDerivativeOrder: MaxDerivativeOrder);
        TensorShape.RequireArrayLength((long)points.Length * columns, nameof(Basis));
        if (_weights == null) ComputeGridMatrices();

        var matrix = new double[points.Length, columns];
        for (int i = 0; i < points.Length; i++)
        {
            var row = MemoryMarshal.CreateSpan(ref matrix[i, 0], columns);
            row[0] = 1;
            int filled = 1;
            foreach (double[] weights in EvaluationWeights(points[i], derivativeOrder))
            {
                // Replace each entry by its products with the weights. Going backwards, none is overwritten before it is read.
                for (int k = filled - 1; k >= 0; k--)
                    TensorPrimitives.Multiply(weights, row[k], row.Slice(k * weights.Length, weights.Length));
                filled *= weights.Length;
            }
        }
        return matrix;
    }

    /// <summary>
    /// Evaluate multiple derivative orders at the same point, sharing barycentric weights.
    /// </summary>
    /// <param name="point">Query point inside the declared domain.</param>
    /// <param name="derivativeOrders">Each inner array specifies derivative order per dimension.</param>
    /// <returns>One result per derivative order.</returns>
    /// <exception cref="InvalidOperationException">If the interpolant has not been built or populated from values.</exception>
    /// <exception cref="ArgumentException">If <paramref name="point"/> or any derivative-order row has the wrong length.</exception>
    /// <exception cref="ArgumentOutOfRangeException">If a point coordinate is outside the declared domain or a derivative order exceeds <see cref="MaxDerivativeOrder"/>.</exception>
    public double[] EvalMulti(double[] point, int[][] derivativeOrders)
    {
        if (_tensorValues == null)
            throw new InvalidOperationException("Call Build() first");
        EvaluationArguments.ValidatePointInDomain(point, NumDimensions, _domain);
        EvaluationArguments.ValidateDerivativeOrders(derivativeOrders, NumDimensions, maxDerivativeOrder: MaxDerivativeOrder);

        // The value weights are shared across all derivative orders.
        double[][] basis = EvaluationWeights(point, new int[NumDimensions]);
        double[] results = new double[derivativeOrders.Length];
        var weights = new double[NumDimensions][];
        for (int q = 0; q < derivativeOrders.Length; q++)
        {
            for (int d = 0; d < NumDimensions; d++)
                weights[d] = BarycentricKernel.DerivativeWeights(basis[d], _diffMatrices![d], derivativeOrders[q][d]);
            results[q] = BarycentricKernel.Contract(_tensorValues, weights);
        }

        return results;
    }

    // ------------------------------------------------------------------
    // Error estimation
    // ------------------------------------------------------------------

    /// <summary>
    /// Compute per-dimension max magnitudes of the last two Chebyshev coefficients.
    /// One of the two is zero for an even or odd function. The constant term is not counted.
    /// Returns one entry per dimension; ErrorEstimate() returns the sum.
    /// </summary>
    /// <returns>Per-dimension magnitudes of the coefficient tail, one entry per dim.</returns>
    public double[] ErrorEstimatePerDim() => ErrorEstimatePerDim(lastOnly: false);

    /// <summary>First of the last two coefficients, leaving out the constant term.</summary>
    internal static int TailStart(int n) => Math.Max(n - 2, Math.Min(1, n - 1));

    // Automatic sizing passes lastOnly because it also checks residuals between the nodes,
    // and the second coefficient would only enlarge grids. A fixed axis with one node has only
    // a constant term, which more nodes on the other axes cannot reduce.
    internal double[] ErrorEstimatePerDim(bool lastOnly)
    {
        if (_tensorValues == null)
            throw new InvalidOperationException("Call Build() first");

        var perDim = new double[NumDimensions];
        for (int d = 0; d < NumDimensions; d++)
        {
            double maxErrThisDim = 0.0;
            int start = lastOnly ? Math.Max(1, _nNodes[d] - 1) : TailStart(_nNodes[d]);
            int[] otherShape = _nNodes.Where((_, i) => i != d).ToArray();
            int otherTotal = TensorShape.Length(otherShape, nameof(ErrorEstimatePerDim));

            for (int otherFlat = 0; otherFlat < otherTotal; otherFlat++)
            {
                double[] values1d = Extract1DSlice(_tensorValues, _nNodes, d, otherFlat, otherShape);
                double[] coeffs = BarycentricKernel.ChebyshevCoefficients1D(values1d);
                for (int k = start; k < coeffs.Length; k++)
                    maxErrThisDim = Math.Max(maxErrThisDim, Math.Abs(coeffs[k]));
            }
            perDim[d] = maxErrThisDim;
        }
        return perDim;
    }

    /// <summary>
    /// Estimate the supremum-norm interpolation error using Chebyshev coefficient decay.
    /// Sums the per-dimension max magnitudes of the last two coefficients.
    /// After adaptive construction the cached estimate also includes the largest
    /// validation residual on the accepted or capped grid.
    /// </summary>
    /// <returns>Estimated maximum interpolation error.</returns>
    public double ErrorEstimate()
    {
        if (_cachedErrorEstimate.HasValue)
            return _cachedErrorEstimate.Value;
        double total = ErrorEstimatePerDim().Sum();
        _cachedErrorEstimate = total;
        return total;
    }

    /// <summary>
    /// 1-D capacity estimator: returns the first doubling-loop node count at
    /// which a 1-D Chebyshev build over <paramref name="domain"/> hits
    /// <paramref name="errorThreshold"/>, or <paramref name="maxN"/> if the
    /// threshold is not met before the cap.
    /// Useful as a sizing pass before committing to a multi-dimensional build.
    /// </summary>
    /// <param name="function">Function to approximate; f(point) -&gt; double, where the point has one coordinate.</param>
    /// <param name="domain">(lo, hi) bounds for the single dimension.</param>
    /// <param name="errorThreshold">Finite positive target supremum-norm error.</param>
    /// <param name="maxN">Cap on the returned node count. Default 64. If the doubling loop cannot achieve <paramref name="errorThreshold"/> within this cap, returns <paramref name="maxN"/>.</param>
    /// <returns>Resolved node count on the single dimension.</returns>
    public static int GetOptimalN1(
        Func<double[], double> function,
        (double lo, double hi) domain,
        double errorThreshold,
        int maxN = 64)
    {
        var cheb = new ChebyshevApproximation(
            function, new[] { new[] { domain.lo, domain.hi } },
            nNodes: null, errorThreshold: errorThreshold, maxN: maxN);
        cheb.Build();
        return cheb._nNodes[0];
    }

    /// <summary>
    /// Get Chebyshev coefficients for a 1D array of values at Type I nodes.
    /// </summary>
    /// <param name="values">Values sampled at one-dimensional Chebyshev Type-I nodes.</param>
    /// <returns>Chebyshev coefficients in increasing polynomial degree order.</returns>
    public static double[] ChebyshevCoefficients1D(double[] values)
    {
        return BarycentricKernel.ChebyshevCoefficients1D(values);
    }

    // ------------------------------------------------------------------
    // Serialization
    // ------------------------------------------------------------------

    /// <summary>
    /// Save the built interpolant to a file.
    /// </summary>
    /// <param name="path">Destination file path.</param>
    /// <param name="format">"json" (default) or "binary". Binary writes the
    /// documented .pcb primitive layout for dense approximations.</param>
    public void Save(string path, string format = "json")
    {
        if (_tensorValues == null)
            throw new InvalidOperationException(
                "Cannot save an unbuilt interpolant. Call Build() first.");

        switch (format)
        {
            case "json":
                SaveJson(path);
                break;
            case "binary":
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
        var state = new SerializationState
        {
            JsonVersion = Internal.ModelFile.JsonVersion,
            NumDimensions = NumDimensions,
            Domain = _domain,
            NNodes = _nNodes,
            MaxDerivativeOrder = MaxDerivativeOrder,
            TensorValues = _tensorValues!,
            BuildTime = BuildTime,
            NEvaluations = NEvaluations,
            OriginalNNodes = OriginalNNodes,
            ErrorThreshold = ErrorThreshold,
            AdaptiveErrorEstimate = ErrorThreshold.HasValue ? _cachedErrorEstimate : null,
            BuildWarning = BuildWarning,
            MaxN = MaxN,
            Descriptor = Descriptor,
            SpecialPoints = _specialPoints,
            RegisteredDerivativeOrders = _registeredDerivativeOrders.Count > 0
                ? _registeredDerivativeOrders.Select(o => (int[])o.Clone()).ToArray()
                : null,
        };

        Internal.ModelFile.WriteJson(path, state);
    }

    private void SaveBinary(string path)
    {
        Internal.ModelFile.WriteBinary(path, w =>
        {
            Internal.PcbFormat.WriteHeader(w, Internal.PcbFormat.ClassTagApproximation);
            Internal.PcbFormat.WriteApproximationBody(w, _domain, _nNodes, _tensorValues!);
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
    /// Load a previously saved dense interpolant. Auto-detects JSON vs binary
    /// .pcb by sniffing the first 4 bytes for the PCB\0 magic.
    /// </summary>
    /// <param name="path">Path to the saved file.</param>
    /// <param name="maxDerivativeOrder">Derivative limit of the loaded model. By default, the limit
    /// saved in a JSON file, or 2 for a .pcb file, which does not store it. It must not be below the
    /// orders of the derivative IDs saved in a JSON file.</param>
    /// <returns>The restored interpolant.</returns>
    /// <exception cref="InvalidDataException">If a .pcb file has a non-approximation class tag
    /// or if the serialized state is malformed or has derivative IDs above
    /// <paramref name="maxDerivativeOrder"/>.</exception>
    public static ChebyshevApproximation Load(string path, int? maxDerivativeOrder = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(maxDerivativeOrder ?? 0, nameof(maxDerivativeOrder));
        if (Internal.PcbFormat.IsBinary(path))
            return LoadBinary(path, maxDerivativeOrder ?? 2);
        return LoadJson(path, maxDerivativeOrder);
    }

    private static ChebyshevApproximation LoadBinary(string path, int maxDerivativeOrder)
    {
        using var fs = File.OpenRead(path);
        using var r = new BinaryReader(fs);
        var header = Internal.PcbFormat.ReadHeader(r);
        if (header.ClassTag != Internal.PcbFormat.ClassTagApproximation)
            throw new InvalidDataException(
                $"binary file class_tag={header.ClassTag} is not ChebyshevApproximation " +
                $"(tag {Internal.PcbFormat.ClassTagApproximation}); " +
                $"call ChebyshevSpline.Load instead if class_tag={Internal.PcbFormat.ClassTagSpline}");

        var (domain, nNodes, tensor) = Internal.PcbFormat.ReadApproximationBody(r);
        Internal.ModelFile.CheckMatrixSize([nNodes]);
        var obj = FromValues(tensor, domain, nNodes, maxDerivativeOrder);
        obj._constructorType = "load";
        return obj;
    }

    private static ChebyshevApproximation LoadJson(string path, int? maxDerivativeOrder) =>
        Internal.ModelFile.LoadJson<SerializationState, ChebyshevApproximation>(path, state =>
        {
            state.MaxDerivativeOrder = maxDerivativeOrder ?? state.MaxDerivativeOrder;
            Internal.ModelFile.CheckMatrixSize([state.NNodes]);
            var obj = FromValues(
                state.TensorValues, state.Domain, state.NNodes, state.MaxDerivativeOrder);

            if (state.OriginalNNodes is { Length: > 0 } requested)
            {
                if (requested.Length != state.NumDimensions || requested.Any(n => n < 1))
                    throw new ArgumentException("OriginalNNodes must be null or at least 1 for every dimension.");
                obj.OriginalNNodes = requested;
            }
            if (state.SpecialPoints is { } points &&
                (points.Length != state.NumDimensions || points.Any(p => p is null || !p.All(double.IsFinite))))
                throw new ArgumentException("SpecialPoints must hold finite values for every dimension.");

            obj.BuildTime = state.BuildTime;
            obj.NEvaluations = state.NEvaluations;
            obj._cachedErrorEstimate = state.AdaptiveErrorEstimate;
            obj.BuildWarning = state.BuildWarning;
            obj.ErrorThreshold = state.ErrorThreshold;
            obj.MaxN = state.MaxN;
            obj.Descriptor = state.Descriptor;
            obj._specialPoints = state.SpecialPoints;
            Internal.ModelFile.RestoreDerivatives(
                state.RegisteredDerivativeOrders, state.NumDimensions, state.MaxDerivativeOrder,
                obj._registeredDerivativeOrders, obj._derivativeIdRegistry);
            obj._constructorType = "load";
            return obj;
        });

    // ------------------------------------------------------------------
    // Static factories
    // ------------------------------------------------------------------

    /// <summary>
    /// Generate Chebyshev nodes without evaluating any function.
    /// </summary>
    /// <param name="domain">Lower and upper bounds for each dimension.</param>
    /// <param name="nNodes">Number of Chebyshev nodes per dimension.</param>
    /// <returns>A <see cref="NodeInfo"/> containing per-dimension nodes, the full Cartesian grid, and the tensor shape.</returns>
    /// <exception cref="ArgumentException">If dimensions, domains, or node counts are invalid, or if the full grid is too large to materialize.</exception>
    public static NodeInfo Nodes(double[][] domain, int[] nNodes)
    {
        ValidateFixedGridArguments(nameof(Nodes), domain, nNodes);

        int numDimensions = domain.Length;
        int totalPoints = TensorShape.Length(nNodes, nameof(Nodes));

        double[][] nodesPerDim = new double[numDimensions][];
        for (int d = 0; d < numDimensions; d++)
            nodesPerDim[d] = BarycentricKernel.MakeNodesForDim(domain[d][0], domain[d][1], nNodes[d]);

        return new NodeInfo
        {
            NodesPerDim = nodesPerDim,
            FullGrid = EvaluationArguments.GridPoints(nodesPerDim, totalPoints),
            Shape = (int[])nNodes.Clone()
        };
    }

    /// <summary>
    /// Create an interpolant from pre-computed function values.
    /// </summary>
    /// <param name="tensorValues">Flat row-major tensor of values sampled on <see cref="Nodes"/>.</param>
    /// <param name="domain">Lower and upper bounds for each dimension.</param>
    /// <param name="nNodes">Number of Chebyshev nodes per dimension.</param>
    /// <param name="maxDerivativeOrder">Maximum derivative order to support.</param>
    /// <returns>A built interpolant with <see cref="Function"/> set to null.</returns>
    /// <exception cref="ArgumentException">If the tensor length does not match the grid shape or contains NaN/Infinity.</exception>
    public static ChebyshevApproximation FromValues(
        double[] tensorValues,
        double[][] domain,
        int[] nNodes,
        int maxDerivativeOrder = 2)
    {
        // Validation
        ArgumentNullException.ThrowIfNull(tensorValues);
        ValidateFixedGridArguments(nameof(FromValues), domain, nNodes);
        ArgumentOutOfRangeException.ThrowIfNegative(maxDerivativeOrder);

        int numDimensions = domain.Length;
        int expectedTotal = TensorShape.Length(nNodes, nameof(FromValues));

        if (tensorValues.Length != expectedTotal)
            throw new ArgumentException(
                $"tensor_values.shape=({tensorValues.Length}) does not match " +
                $"n_nodes=({string.Join(", ", nNodes)})");

        for (int i = 0; i < tensorValues.Length; i++)
        {
            if (double.IsNaN(tensorValues[i]) || double.IsInfinity(tensorValues[i]))
                throw new ArgumentException("tensor_values contains NaN or Inf");
        }

        var obj = new ChebyshevApproximation
        {
            NumDimensions = numDimensions,
            _domain = domain.Select(d => (double[])d.Clone()).ToArray(),
            _nNodes = (int[])nNodes.Clone(),
            MaxDerivativeOrder = maxDerivativeOrder,
            BuildTime = 0.0,
            NEvaluations = 0,
        };
        obj.StoreValues((double[])tensorValues.Clone());
        obj._constructorType = "from_values";

        return obj;
    }

    /// <summary>
    /// Fit a model to existing results at scattered points, by least squares.
    /// </summary>
    /// <remarks>
    /// The fit does not pass through the samples, so it smooths noise. Use <see cref="FromValues"/>
    /// if you can choose the points.
    /// <para>
    /// The model is only reliable where there are samples. Correlated inputs leave parts of the domain
    /// empty. There the model can be very wrong, and so can <see cref="Integrate()"/>,
    /// <see cref="SobolIndices()"/> and the extrema, which use the whole domain. Leave some samples out of
    /// the fit and compare the model with them to measure the error near the data. That check cannot see
    /// the empty parts, and <see cref="ErrorEstimate"/> does not measure the error of the fit.
    /// </para>
    /// </remarks>
    /// <param name="points">One row per sample, with one coordinate per dimension.</param>
    /// <param name="values">One result per row of <paramref name="points"/>.</param>
    /// <param name="domain">Lower and upper bounds for each dimension. All samples must be inside.</param>
    /// <param name="degree">
    /// Highest total degree p. In d dimensions the fit has (p + d)! / (p! d!) terms. Use at least three
    /// times as many samples. The model stores (p + 1)^d values.
    /// </param>
    /// <param name="maxDerivativeOrder">Maximum derivative order to support.</param>
    /// <returns>
    /// A built model with <see cref="Function"/> set to null. <see cref="BuildWarning"/> is set when the
    /// condition number of the fit is above 500: the samples are then too few or leave parts of the domain
    /// empty. No warning does not mean that the fit is good where there are few samples.
    /// </returns>
    /// <exception cref="ArgumentException">
    /// If a sample is outside the domain or not finite, or if the samples do not determine every term.
    /// </exception>
    public static ChebyshevApproximation FromSamples(
        double[][] points,
        double[] values,
        double[][] domain,
        int degree,
        int maxDerivativeOrder = 2)
    {
        ValidateDomainArguments(nameof(FromSamples), domain);
        EvaluationArguments.ValidatePointsInDomain(points, domain.Length, domain);
        ArgumentNullException.ThrowIfNull(values);
        if (values.Length != points.Length)
            throw new ArgumentException($"Got {values.Length} values for {points.Length} points", nameof(values));
        if (!values.All(double.IsFinite))
            throw new ArgumentException("values contains NaN or Inf", nameof(values));
        ArgumentOutOfRangeException.ThrowIfNegative(degree);

        int n = degree + 1;
        int[] shape = Enumerable.Repeat(n, domain.Length).ToArray();
        int gridSize = TensorShape.Length(shape, nameof(FromSamples));
        var terms = Enumerable.Range(0, gridSize)
            .Select(flat => (Flat: flat, Powers: Sensitivity.UnravelIndex(flat, shape)))
            .Where(term => term.Powers.Sum() <= degree)
            .ToArray();

        TensorShape.Length([points.Length, terms.Length], nameof(FromSamples));
        var basis = new DenseMatrix(points.Length, terms.Length);
        for (int i = 0; i < points.Length; i++)
        {
            double[][] polynomials = points[i]
                .Select((x, d) => ChebyshevTT.ChebyshevPolynomials(
                    2 * (x - domain[d][0]) / (domain[d][1] - domain[d][0]) - 1, n))
                .ToArray();
            for (int j = 0; j < terms.Length; j++)
            {
                double product = 1;
                for (int d = 0; d < shape.Length; d++)
                    product *= polynomials[d][terms[j].Powers[d]];
                basis[i, j] = product;
            }
        }

        var (u, s, vt) = MatrixFactorization.ThinSvd(basis);
        double roundoff = (Math.BitIncrement(1.0) - 1) * Math.Max(points.Length, terms.Length) * s[0];
        int rank = s.Count(singular => singular > roundoff);
        if (rank < terms.Length)
            throw new ArgumentException(
                $"{points.Length} samples determine only {rank} of the {terms.Length} terms of degree {degree}. " +
                "Use a lower degree or samples that are more spread out", nameof(points));
        var fitted = vt.TransposeThisAndMultiply(
            u.TransposeThisAndMultiply(Vector<double>.Build.Dense(values)).PointwiseDivide(s));

        var tensor = new double[gridSize];
        for (int j = 0; j < terms.Length; j++)
            tensor[terms[j].Flat] = fitted[j];

        // Turn the coefficients into values at the nodes, one axis at a time. Differentiate multiplies
        // an axis by any square matrix.
        var atNodes = new double[n, n];
        double[] nodes = BarycentricKernel.MakeNodesForDim(-1, 1, n);
        for (int i = 0; i < n; i++)
        {
            double[] polynomials = ChebyshevTT.ChebyshevPolynomials(nodes[i], n);
            for (int k = 0; k < n; k++)
                atNodes[i, k] = polynomials[k];
        }
        int trail = gridSize;
        for (int d = 0; d < shape.Length; d++)
        {
            trail /= n;
            tensor = BarycentricKernel.Differentiate(tensor, trail, atNodes, order: 1);
        }

        var model = FromValues(tensor, domain, shape, maxDerivativeOrder);
        model._constructorType = "from_samples";
        // Uniform samples, three or more per term, mostly stay below this. It is a rule of thumb.
        double condition = s[0] / s[^1];
        if (condition > 500)
            model.BuildWarning =
                "The samples are too few or leave parts of the domain empty (condition number " +
                $"{condition:G2}). The model can be very wrong away from them. Use a lower degree, " +
                "a smaller domain or more samples.";
        return model;
    }

    /// <summary>
    /// Build one interpolant per output of a function that returns several numbers, such as one
    /// price per strike. The function is called once per node, and all outputs share the grid.
    /// </summary>
    /// <param name="function">Function of one point. It must return equally many numbers at every point.</param>
    /// <param name="domain">Lower and upper bounds for each dimension.</param>
    /// <param name="nNodes">Number of Chebyshev nodes per dimension.</param>
    /// <param name="maxDerivativeOrder">Maximum derivative order to support.</param>
    /// <param name="nWorkers">Number of threads that may call the function at once: null (one), -1 (all cores), or a positive int.</param>
    /// <param name="progress">Optional progress reporter; receives the number of function calls made so far.</param>
    /// <returns>Built interpolants in the order of the outputs. Each has <see cref="Function"/> set to
    /// null, like the result of <see cref="FromValues"/>.</returns>
    /// <exception cref="ArgumentException">If the function returns no numbers, a different count than
    /// before, or NaN or infinity. The message names the point.</exception>
    public static ChebyshevApproximation[] BuildOutputs(
        Func<double[], double[]> function,
        double[][] domain,
        int[] nNodes,
        int maxDerivativeOrder = 2,
        int? nWorkers = null,
        IProgress<int>? progress = null)
    {
        ArgumentNullException.ThrowIfNull(function);
        ValidateFixedGridArguments(nameof(BuildOutputs), domain, nNodes);
        ArgumentOutOfRangeException.ThrowIfNegative(maxDerivativeOrder);

        var axes = domain.Select((d, i) => BarycentricKernel.MakeNodesForDim(d[0], d[1], nNodes[i])).ToArray();
        double[][] rows = SampledFunction.EvaluateOutputs(
            function, SampledFunction.GridPoints(axes), nWorkers, RunningTotal.Of(progress));

        double[] Output(int j) => Array.ConvertAll(rows, row => row[j]);
        var models = new ChebyshevApproximation[rows[0].Length];
        models[0] = FromValues(Output(0), domain, nNodes, maxDerivativeOrder);
        for (int j = 1; j < models.Length; j++)
        {
            models[j] = FromGrid(models[0], Output(j));
            models[j]._constructorType = models[0]._constructorType;
        }
        return models;
    }

    /// <summary>
    /// Create a new instance with new tensor values. It shares the nodes, weights and
    /// differentiation matrices of the source, which nothing changes in place.
    /// </summary>
    internal static ChebyshevApproximation FromGrid(ChebyshevApproximation source, double[] tensorValues)
    {
        return new ChebyshevApproximation
        {
            NumDimensions = source.NumDimensions,
            _domain = source._domain.Select(d => (double[])d.Clone()).ToArray(),
            _nNodes = (int[])source._nNodes.Clone(),
            MaxDerivativeOrder = source.MaxDerivativeOrder,
            _nodeArrays = source._nodeArrays,
            _weights = source._weights,
            _diffMatrices = source._diffMatrices,
            _tensorValues = tensorValues,
            BuildTime = 0.0,
            NEvaluations = 0,
            _cachedErrorEstimate = null,
        };
    }

    // ------------------------------------------------------------------
    // Extrusion and slicing
    // ------------------------------------------------------------------

    /// <summary>
    /// Add one or more dimensions where the represented interpolant is constant.
    /// </summary>
    /// <param name="extrudeParams">Tuples of output dimension index, domain bounds, and node count for each inserted dimension.</param>
    /// <returns>A built approximation with the inserted dimensions and no source function attached.</returns>
    public ChebyshevApproximation Extrude(params (int dimIndex, double[] bounds, int nNodes)[] extrudeParams)
    {
        if (_tensorValues == null)
            throw new InvalidOperationException("Call Build() first");

        var sorted = ExtrudeSlice.NormalizeExtrusionParams(extrudeParams, NumDimensions);

        double[] tensor = (double[])_tensorValues.Clone();
        int[] shape = (int[])_nNodes.Clone();
        var nodes = _nodeArrays.ToList();
        var weights = _weights!.ToList();
        var diffMats = _diffMatrices!.ToList();
        var domain = _domain.Select(d => (double[])d.Clone()).ToList();
        var nNodes = _nNodes.ToList();

        foreach (var (dimIdx, bounds, n) in sorted)
        {
            tensor = ExtrudeSlice.ExtrudeTensor(tensor, shape, dimIdx, n);
            // Update shape
            var shapeList = shape.ToList();
            shapeList.Insert(dimIdx, n);
            shape = shapeList.ToArray();

            var newNodes = BarycentricKernel.MakeNodesForDim(bounds[0], bounds[1], n);
            var newWeights = BarycentricKernel.RootWeights(newNodes);
            var newDiffMat = BarycentricKernel.ComputeDifferentiationMatrix(newNodes, newWeights);
            nodes.Insert(dimIdx, newNodes);
            weights.Insert(dimIdx, newWeights);
            diffMats.Insert(dimIdx, newDiffMat);
            domain.Insert(dimIdx, (double[])bounds.Clone());
            nNodes.Insert(dimIdx, n);
        }

        int newNdim = NumDimensions + sorted.Length;
        var result = new ChebyshevApproximation
        {
            NumDimensions = newNdim,
            _domain = domain.ToArray(),
            _nNodes = nNodes.ToArray(),
            MaxDerivativeOrder = MaxDerivativeOrder,
            _nodeArrays = nodes.ToArray(),
            _weights = weights.ToArray(),
            _diffMatrices = diffMats.ToArray(),
            _tensorValues = tensor,
            BuildTime = 0.0,
            NEvaluations = 0,
            _cachedErrorEstimate = null,
        };
        return result;
    }

    /// <summary>
    /// Fix one or more dimensions at given values using barycentric interpolation.
    /// </summary>
    /// <param name="sliceParams">Tuples of current dimension index and value to fix.</param>
    /// <returns>A built lower-dimensional approximation with no source function attached.</returns>
    public ChebyshevApproximation Slice(params (int dimIndex, double value)[] sliceParams)
    {
        if (_tensorValues == null)
            throw new InvalidOperationException("Call Build() first");

        var sorted = ExtrudeSlice.NormalizeSlicingParams(sliceParams, _domain);

        double[] tensor = (double[])_tensorValues.Clone();
        double[] errors = ExtrudeSlice.RoundingErrors(tensor);
        int[] shape = (int[])_nNodes.Clone();
        var nodes = _nodeArrays.ToList();
        var weights = _weights!.ToList();
        var diffMats = _diffMatrices!.ToList();
        var domain = _domain.Select(d => (double[])d.Clone()).ToList();
        var nNodes = _nNodes.ToList();

        foreach (var (dimIdx, value) in sorted)
        {
            (tensor, errors) = ExtrudeSlice.SliceTensor(
                tensor, errors, shape, dimIdx, nodes[dimIdx], weights[dimIdx], value);

            // Update shape
            var shapeList = shape.ToList();
            shapeList.RemoveAt(dimIdx);
            shape = shapeList.ToArray();

            nodes.RemoveAt(dimIdx);
            weights.RemoveAt(dimIdx);
            diffMats.RemoveAt(dimIdx);
            domain.RemoveAt(dimIdx);
            nNodes.RemoveAt(dimIdx);
        }

        ExtrudeSlice.ClearRounding(tensor, errors);
        int newNdim = NumDimensions - sorted.Length;
        var result = new ChebyshevApproximation
        {
            NumDimensions = newNdim,
            _domain = domain.ToArray(),
            _nNodes = nNodes.ToArray(),
            MaxDerivativeOrder = MaxDerivativeOrder,
            _nodeArrays = nodes.ToArray(),
            _weights = weights.ToArray(),
            _diffMatrices = diffMats.ToArray(),
            _tensorValues = tensor,
            BuildTime = 0.0,
            NEvaluations = 0,
            _cachedErrorEstimate = null,
        };
        return result;
    }

    // ------------------------------------------------------------------
    // Calculus: integration, roots, optimization
    // ------------------------------------------------------------------

    /// <summary>Integrate over every dimension.</summary>
    /// <returns>The integral over the whole domain.</returns>
    public double Integrate() => IntegrateAll(Calculus.AllRanges(NumDimensions));

    /// <summary>Integrate over a box inside the domain.</summary>
    /// <param name="bounds">One pair per dimension, in dimension order.</param>
    public double Integrate((double lo, double hi)[] bounds) =>
        IntegrateAll(Calculus.AllRanges(bounds, _domain));

    /// <summary>Integrate out some dimensions over their whole domain.</summary>
    /// <param name="dims">Dimensions to integrate out. At least one dimension must stay.</param>
    /// <returns>An interpolant over the remaining dimensions.</returns>
    public ChebyshevApproximation IntegrateOut(params int[] dims) =>
        IntegrateOut(Calculus.SomeRanges(dims, NumDimensions));

    /// <summary>Integrate out some dimensions, each over a range inside its domain.</summary>
    /// <param name="dims">Dimension and bounds of every integral. At least one dimension must stay.</param>
    /// <returns>An interpolant over the remaining dimensions.</returns>
    public ChebyshevApproximation IntegrateOut(params (int dim, double lo, double hi)[] dims) =>
        IntegrateOut(Calculus.SomeRanges(dims, _domain));

    private double IntegrateAll(SortedDictionary<int, (double Lo, double Hi)?> ranges) => IntegrateOut(ranges)._tensorValues![0];

    private ChebyshevApproximation IntegrateOut(SortedDictionary<int, (double Lo, double Hi)?> ranges)
    {
        if (_tensorValues == null)
            throw new InvalidOperationException("Call Build() first");

        double[] tensor = (double[])_tensorValues.Clone();
        double[] errors = ExtrudeSlice.RoundingErrors(tensor);
        int[] shape = (int[])_nNodes.Clone();
        var nodes = _nodeArrays.ToList();
        var wts = _weights!.ToList();
        var diffMats = _diffMatrices!.ToList();
        var domain = _domain.Select(d => (double[])d.Clone()).ToList();
        var nNodes = _nNodes.ToList();

        // Process dimensions in descending order
        foreach (var (d, range) in ranges.Reverse())
        {
            double[] w = Calculus.IntegrationWeights(nNodes[d], domain[d], range);
            tensor = BarycentricKernel.TensordotVector(tensor, shape, d, w);
            errors = BarycentricKernel.TensordotVector(errors, shape, d, ExtrudeSlice.ErrorWeights(w));

            // Update shape
            var shapeList = shape.ToList();
            shapeList.RemoveAt(d);
            shape = shapeList.ToArray();

            nodes.RemoveAt(d);
            wts.RemoveAt(d);
            diffMats.RemoveAt(d);
            domain.RemoveAt(d);
            nNodes.RemoveAt(d);
        }

        ExtrudeSlice.ClearRounding(tensor, errors);
        int newNdim = NumDimensions - ranges.Count;
        var result = new ChebyshevApproximation
        {
            NumDimensions = newNdim,
            _domain = domain.ToArray(),
            _nNodes = nNodes.ToArray(),
            MaxDerivativeOrder = MaxDerivativeOrder,
            _nodeArrays = nodes.ToArray(),
            _weights = wts.ToArray(),
            _diffMatrices = diffMats.ToArray(),
            _tensorValues = tensor,
            BuildTime = 0.0,
            NEvaluations = 0,
            _cachedErrorEstimate = null,
        };
        return result;
    }

    /// <summary>
    /// Find real roots of the represented one-dimensional interpolant.
    /// </summary>
    /// <param name="dim">Dimension to search. Required for multi-dimensional approximations.</param>
    /// <param name="fixedDims">Values for every non-search dimension when the approximation is multi-dimensional.</param>
    public double[] Roots(int? dim = null, Dictionary<int, double>? fixedDims = null)
    {
        if (_tensorValues == null)
            throw new InvalidOperationException("Call Build() first");

        var (targetDim, sliceParams) = Calculus.ValidateCalculusArgs(NumDimensions, dim, fixedDims, _domain);

        ChebyshevApproximation sliced = sliceParams.Length > 0 ? Slice(sliceParams) : this;
        return Calculus.Roots1D(sliced);
    }

    /// <summary>
    /// Find the minimum of the represented one-dimensional interpolant.
    /// </summary>
    /// <param name="dim">Dimension to optimize. Required for multi-dimensional approximations.</param>
    /// <param name="fixedDims">Values for every non-search dimension when the approximation is multi-dimensional.</param>
    public (double value, double location) Minimize(int? dim = null, Dictionary<int, double>? fixedDims = null)
    {
        if (_tensorValues == null)
            throw new InvalidOperationException("Call Build() first");

        var (targetDim, sliceParams) = Calculus.ValidateCalculusArgs(NumDimensions, dim, fixedDims, _domain);
        ChebyshevApproximation sliced = sliceParams.Length > 0 ? Slice(sliceParams) : this;

        return Calculus.Optimize1D(sliced, "min");
    }

    /// <summary>
    /// Find the maximum of the represented one-dimensional interpolant.
    /// </summary>
    /// <param name="dim">Dimension to optimize. Required for multi-dimensional approximations.</param>
    /// <param name="fixedDims">Values for every non-search dimension when the approximation is multi-dimensional.</param>
    public (double value, double location) Maximize(int? dim = null, Dictionary<int, double>? fixedDims = null)
    {
        if (_tensorValues == null)
            throw new InvalidOperationException("Call Build() first");

        var (targetDim, sliceParams) = Calculus.ValidateCalculusArgs(NumDimensions, dim, fixedDims, _domain);
        ChebyshevApproximation sliced = sliceParams.Length > 0 ? Slice(sliceParams) : this;

        return Calculus.Optimize1D(sliced, "max");
    }

    // ------------------------------------------------------------------
    // Arithmetic operators
    // ------------------------------------------------------------------

    /// <summary>Add two interpolants with the same grid.</summary>
    public static ChebyshevApproximation operator +(ChebyshevApproximation a, ChebyshevApproximation b)
    {
        Algebra.CheckCompatible(a, b);
        double[] newValues = new double[a._tensorValues!.Length];
        for (int i = 0; i < newValues.Length; i++)
            newValues[i] = a._tensorValues[i] + b._tensorValues![i];
        return FromGrid(a, newValues);
    }

    /// <summary>Subtract two interpolants with the same grid.</summary>
    public static ChebyshevApproximation operator -(ChebyshevApproximation a, ChebyshevApproximation b)
    {
        Algebra.CheckCompatible(a, b);
        double[] newValues = new double[a._tensorValues!.Length];
        for (int i = 0; i < newValues.Length; i++)
            newValues[i] = a._tensorValues[i] - b._tensorValues![i];
        return FromGrid(a, newValues);
    }

    /// <summary>Multiply interpolant by a scalar.</summary>
    public static ChebyshevApproximation operator *(ChebyshevApproximation a, double scalar)
    {
        ArgumentNullException.ThrowIfNull(a);
        if (a._tensorValues == null)
            throw new InvalidOperationException("Operand is not built. Call Build() first.");
        Algebra.ValidateFiniteScalar(scalar, nameof(scalar));

        double[] newValues = new double[a._tensorValues!.Length];
        for (int i = 0; i < newValues.Length; i++)
            newValues[i] = a._tensorValues[i] * scalar;
        return FromGrid(a, newValues);
    }

    /// <summary>Multiply scalar by interpolant.</summary>
    public static ChebyshevApproximation operator *(double scalar, ChebyshevApproximation a)
    {
        return a * scalar;
    }

    /// <summary>Divide interpolant by a scalar.</summary>
    public static ChebyshevApproximation operator /(ChebyshevApproximation a, double scalar)
    {
        ArgumentNullException.ThrowIfNull(a);
        if (a._tensorValues == null)
            throw new InvalidOperationException("Operand is not built. Call Build() first.");
        Algebra.ValidateFiniteNonZeroDivisor(scalar, nameof(scalar));
        return a * (1.0 / scalar);
    }

    /// <summary>Negate interpolant.</summary>
    public static ChebyshevApproximation operator -(ChebyshevApproximation a)
    {
        return a * -1.0;
    }

    // ------------------------------------------------------------------
    // Printing
    // ------------------------------------------------------------------

    /// <inheritdoc/>
    public override string ToString()
    {
        string status = Built ? "built" : "not built";

        int maxDisplay = 6;
        string nodesStr, domainStr;
        if (NumDimensions > maxDisplay)
        {
            nodesStr = "[" + string.Join(", ", _nNodes.Take(maxDisplay)) + ", ...]";
            domainStr = string.Join(" x ", _domain.Take(maxDisplay).Select(d => $"[{d[0]}, {d[1]}]")) + " x ...";
        }
        else
        {
            nodesStr = "[" + string.Join(", ", _nNodes) + "]";
            domainStr = string.Join(" x ", _domain.Select(d => $"[{d[0]}, {d[1]}]"));
        }

        var sb = new StringBuilder();
        sb.AppendLine($"ChebyshevApproximation ({NumDimensions}D, {status})");
        sb.AppendLine(_nNodes.Length == NumDimensions
            ? $"  Nodes:       {nodesStr} ({TensorShape.CheckedProduct(_nNodes, nameof(ToString)):N0} total)"
            : "  Nodes:       auto");
        sb.AppendLine($"  Domain:      {domainStr}");

        if (Built)
        {
            sb.AppendLine($"  Build:       {BuildTime:F3}s, {NEvaluations:N0} evaluations");
            sb.AppendLine($"  Error est:   {ErrorEstimate():E2}");
        }

        sb.Append($"  Derivatives: up to order {MaxDerivativeOrder}");
        if (!string.IsNullOrEmpty(Descriptor))
            sb.AppendLine().Append($"  Descriptor:  {Descriptor}");
        return sb.ToString();
    }

    /// <summary>
    /// Compact representation of the interpolant.
    /// </summary>
    public string ToReprString()
    {
        return $"ChebyshevApproximation(dims={NumDimensions}, nodes=[{string.Join(", ", _nNodes)}], built={Built})";
    }

    // ------------------------------------------------------------------
    // Private helpers
    // ------------------------------------------------------------------

    private static void ValidateFixedGridArguments(
        string caller,
        double[][] domain,
        int[] nNodes)
    {
        ValidateDomainArguments(caller, domain);
        ArgumentNullException.ThrowIfNull(nNodes);
        if (nNodes.Length != domain.Length)
            throw new ArgumentException(
                $"len(nNodes)={nNodes.Length} must equal numDimensions={domain.Length}");
        ValidateNodeCounts(caller, nNodes);
    }

    private static void ValidateDomainArguments(string caller, double[][] domain)
    {
        ArgumentNullException.ThrowIfNull(domain);
        if (domain.Length == 0)
            throw new ArgumentException($"{caller} requires at least one dimension", nameof(domain));

        for (int d = 0; d < domain.Length; d++)
        {
            if (domain[d] is null)
                throw new ArgumentException($"domain[{d}] must contain exactly two bounds [lo, hi]", nameof(domain));

            if (domain[d].Length != 2)
                throw new ArgumentException($"domain[{d}] must contain exactly two bounds [lo, hi]");

            double lo = domain[d][0];
            double hi = domain[d][1];
            if (!double.IsFinite(lo) || !double.IsFinite(hi) || lo >= hi)
                throw new ArgumentException(
                    $"domain[{d}]: lo={lo} must be strictly less than hi={hi}; both bounds must be finite");
        }
    }

    private static void ValidateNodeCounts(string caller, int[] nNodes)
    {
        for (int d = 0; d < nNodes.Length; d++)
        {
            if (nNodes[d] <= 0)
                throw new ArgumentException(
                    $"{caller} requires nNodes[{d}] to be positive, got {nNodes[d]}");
        }
    }

    private static double[] Extract1DSlice(double[] data, int[] shape, int dim, int otherFlat, int[] otherShape)
    {
        int ndim = shape.Length;
        int nDim = shape[dim];
        double[] slice = new double[nDim];

        // Compute strides
        int[] strides = new int[ndim];
        strides[ndim - 1] = 1;
        for (int i = ndim - 2; i >= 0; i--)
            strides[i] = TensorShape.Length(shape.Skip(i + 1), nameof(Extract1DSlice));

        // Decompose otherFlat into multi-index for other dimensions
        int[] otherStrides = new int[otherShape.Length];
        if (otherShape.Length > 0)
        {
            otherStrides[otherShape.Length - 1] = 1;
            for (int i = otherShape.Length - 2; i >= 0; i--)
                otherStrides[i] = TensorShape.Length(otherShape.Skip(i + 1), nameof(Extract1DSlice));
        }

        int baseIdx = 0;
        int remaining = otherFlat;
        int otherDim = 0;
        for (int d = 0; d < ndim; d++)
        {
            if (d == dim)
                continue;
            int coord = remaining / otherStrides[otherDim];
            remaining %= otherStrides[otherDim];
            baseIdx += coord * strides[d];
            otherDim++;
        }

        for (int k = 0; k < nDim; k++)
            slice[k] = data[baseIdx + k * strides[dim]];

        return slice;
    }

    // ------------------------------------------------------------------
    // Metadata and workflow accessors
    // ------------------------------------------------------------------

    /// <summary>
    /// How this model was made: "from_values" (<see cref="FromValues"/> or <see cref="SetOriginalFunctionValues"/>),
    /// "from_samples" (<see cref="FromSamples"/>), "load", "clone", or "function" for everything else. Sums, slices and other derived models
    /// also report "function".
    /// </summary>
    public string GetConstructorType() => _constructorType;

    /// <summary>
    /// Total number of evaluation points (product of nNodes across all dimensions).
    /// </summary>
    /// <returns>The total count of Chebyshev nodes in the tensor grid.</returns>
    public int GetNumEvaluationPoints()
    {
        if (_nNodes.Length != NumDimensions)
            throw new InvalidOperationException("Call Build() to resolve adaptive node counts first.");
        return TensorShape.Length(_nNodes, nameof(GetNumEvaluationPoints));
    }

    /// <summary>
    /// Flat row-major array of all Chebyshev node coordinates.
    /// Length is GetNumEvaluationPoints() * NumDimensions. Result is lazily built and cached internally.
    /// </summary>
    /// <returns>A snapshot of shape [numPoints, ndim] flattened to 1D in row-major order.</returns>
    public double[] GetEvaluationPoints()
    {
        if (_evaluationPointsCache != null) return CloneHelpers.DeepCopy(_evaluationPointsCache)!;

        int num = GetNumEvaluationPoints();
        _ = TensorShape.Length([num, NumDimensions], nameof(GetEvaluationPoints));
        EnsureGridNodes();
        double[,] grid = SampledFunction.GridPoints(_nodeArrays);
        var points = MemoryMarshal.CreateReadOnlySpan(ref grid[0, 0], grid.Length);
        _evaluationPointsCache = points.ToArray();
        return CloneHelpers.DeepCopy(_evaluationPointsCache)!;
    }

    /// <summary>
    /// Special points read from a saved file that contains them. This class does not use or create
    /// any, so this is normally null. <see cref="ChebyshevSpline.GetSpecialPoints"/> returns the knots of a spline.
    /// </summary>
    /// <returns>Special points per dimension, or null.</returns>
    public double[][]? GetSpecialPoints() => Internal.CloneHelpers.DeepCopy(_specialPoints);

    /// <summary>
    /// Populate this interpolant's tensor values from a precomputed flat array.
    /// Call it instead of <see cref="Build()"/>. Performs the same
    /// numerical pre-computation as the <see cref="FromValues"/> factory.
    /// <see cref="Function"/> becomes null, so a later <see cref="Build()"/> cannot replace the values.
    /// </summary>
    /// <param name="values">Flat C-order tensor of length nNodes[0]*nNodes[1]*...</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="values"/> is null.</exception>
    /// <exception cref="ArgumentException">Thrown when values length does not match the expected product of nNodes.</exception>
    /// <exception cref="InvalidOperationException">Thrown when the interpolant is already constructed or its node counts are automatic.</exception>
    public void SetOriginalFunctionValues(double[] values)
    {
        ArgumentNullException.ThrowIfNull(values);
        if (Built)
            throw new InvalidOperationException(
                "interpolant is already constructed; SetOriginalFunctionValues is for unconstructed deferred objects");

        int expected = GetNumEvaluationPoints();
        if (values.Length != expected)
            throw new ArgumentException(
                $"values has {values.Length} entries, expected {expected} for nNodes=[{string.Join(",", _nNodes)}]");
        for (int i = 0; i < values.Length; i++)
        {
            if (!double.IsFinite(values[i]))
                throw new ArgumentException("values contains NaN or Inf", nameof(values));
        }

        StoreValues((double[])values.Clone());
        Source = null;
        _evaluationPointsCache = null;
        _constructorType = "from_values";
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
    /// Returns a deep copy of this approximation. The source <see cref="Function"/>
    /// callable is not duplicated; clones cannot be rebuilt without re-supplying
    /// the function. All precomputed state, descriptor, derivative-id registry,
    /// and special points are deep-copied.
    /// </summary>
    /// <returns>A fully independent <see cref="ChebyshevApproximation"/> with <see cref="Function"/> set to null.</returns>
    public ChebyshevApproximation Clone()
    {
        var copy = new ChebyshevApproximation();
        copy.NumDimensions = NumDimensions;
        copy.NNodes = Internal.CloneHelpers.DeepCopy(_nNodes)!;
        copy.Domain = Internal.CloneHelpers.DeepCopy(_domain)!;
        copy.NodeArrays = Internal.CloneHelpers.DeepCopy(_nodeArrays)!;
        copy.TensorValues = Internal.CloneHelpers.DeepCopy(_tensorValues);
        copy.Weights = Internal.CloneHelpers.DeepCopy(_weights);
        copy.DiffMatrices = Internal.CloneHelpers.DeepCopy(_diffMatrices);
        copy.MaxDerivativeOrder = MaxDerivativeOrder;
        copy.MaxN = MaxN;
        copy.ErrorThreshold = ErrorThreshold;
        copy._cachedErrorEstimate = _cachedErrorEstimate;
        copy.BuildWarning = BuildWarning;
        copy.OriginalNNodes = Internal.CloneHelpers.DeepCopy(OriginalNNodes)!;
        copy.NEvaluations = NEvaluations;
        copy.BuildTime = BuildTime;
        copy.Descriptor = Descriptor;
        copy._specialPoints = Internal.CloneHelpers.DeepCopy(_specialPoints);
        copy._constructorType = "clone";
        copy._evaluationPointsCache = null;
        foreach (var kv in _derivativeIdRegistry)
            copy._derivativeIdRegistry[kv.Key] = kv.Value;
        foreach (var orders in _registeredDerivativeOrders)
            copy._registeredDerivativeOrders.Add((int[])orders.Clone());
        return copy;
    }

    // ------------------------------------------------------------------
    // Sobol sensitivity indices
    // ------------------------------------------------------------------

    /// <summary>
    /// First-order and total-order Sobol indices for inputs that are uniform on the domain.
    /// </summary>
    /// <remarks>They come from the coefficients of the model, without random sampling.</remarks>
    /// <returns>First-order and total-order indices in your dimension order, and the variance of the output.</returns>
    /// <exception cref="InvalidOperationException">If <see cref="Build()"/> has not been called.</exception>
    public SobolResult SobolIndices() => SobolIndices(new InputDistribution?[NumDimensions]);

    /// <summary>
    /// First-order and total-order Sobol indices for inputs with the given distributions.
    /// </summary>
    /// <remarks>
    /// The inputs are independent. A model knows nothing outside its domain, so each
    /// distribution is conditioned on the domain.
    /// </remarks>
    /// <param name="distributions">One entry per dimension. Null means uniform on the domain.</param>
    /// <returns>First-order and total-order indices in your dimension order, and the variance of the output.</returns>
    /// <exception cref="InvalidOperationException">If <see cref="Build()"/> has not been called.</exception>
    /// <exception cref="ArgumentException">
    /// If the number of entries is wrong, or a distribution has no probability in the domain.
    /// </exception>
    public SobolResult SobolIndices(IReadOnlyList<InputDistribution?> distributions)
    {
        if (_tensorValues == null)
            throw new InvalidOperationException(
                "SobolIndices requires a built ChebyshevApproximation. Call Build() first.");
        Sensitivity.ValidateDistributions(distributions, _domain);
        return Sensitivity.ComputeSobolFromPieces(
            [_tensorValues], [_nNodes], Array.ConvertAll(_domain, d => new[] { (d[0], d[1]) }), distributions);
    }

    // ------------------------------------------------------------------
    // Serialization state
    // ------------------------------------------------------------------

    internal class SerializationState : Internal.SavedModel
    {
        public double[] TensorValues { get; set; } = [];
        public int NEvaluations { get; set; }
        public int?[]? OriginalNNodes { get; set; }
        public double? ErrorThreshold { get; set; }
        public double? AdaptiveErrorEstimate { get; set; }
        public string? BuildWarning { get; set; }
        public int MaxN { get; set; } = 64;
        public double[][]? SpecialPoints { get; set; }
    }
}

/// <summary>
/// Information about Chebyshev nodes for a given configuration.
/// </summary>
public class NodeInfo
{
    /// <summary>Chebyshev nodes for each dimension, sorted ascending.</summary>
    public double[][] NodesPerDim { get; set; } = Array.Empty<double[]>();

    /// <summary>Full grid (Cartesian product of all nodes), shape (totalPoints, numDimensions).</summary>
    public double[][] FullGrid { get; set; } = Array.Empty<double[]>();

    /// <summary>Expected tensor shape (== nNodes).</summary>
    public int[] Shape { get; set; } = Array.Empty<int>();
}
