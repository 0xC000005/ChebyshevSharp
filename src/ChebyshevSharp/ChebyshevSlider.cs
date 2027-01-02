using System.Diagnostics;
using System.Text;
using System.Text.Json;
using ChebyshevSharp.Internal;

namespace ChebyshevSharp;

/// <summary>
/// Chebyshev Sliding approximation for high-dimensional functions.
/// Decomposes f(x₁, …, xₙ) into a sum of low-dimensional Chebyshev
/// interpolants (slides) around a pivot point z:
///     f(x) ≈ f(z) + Σᵢ [sᵢ(x_groupᵢ) - f(z)]
/// where each slide sᵢ is a <see cref="ChebyshevApproximation"/> built on a
/// subset of dimensions with the remaining dimensions fixed at z.
/// </summary>
/// <remarks>
/// This trades accuracy for dramatically reduced build cost: instead of
/// evaluating f at n₁ × n₂ × … × nₐ grid points (exponential), the slider
/// evaluates the pivot once and then evaluates n₁ × n₂ + n₃ × n₄ + …
/// slide-grid points (sum of products within each group).
/// Reference: Ruiz &amp; Zeron (2022), Ch. 7.
/// </remarks>
public class ChebyshevSlider
{
    private double[][] _domain = Array.Empty<double[]>();
    private int[] _nNodes = Array.Empty<int>();
    private int[][] _partition = Array.Empty<int[]>();
    private double[] _pivotPoint = Array.Empty<double>();

    /// <summary>
    /// Function of one point used by <see cref="Build"/>. Null if the function takes many points
    /// per call, and for objects restored from saved numerical state or created by
    /// transformation APIs.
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

    /// <summary>Grouping of dimension indices into slides.</summary>
    public int[][] Partition
    {
        get => CloneHelpers.DeepCopy(_partition)!;
        internal set => _partition = value ?? Array.Empty<int[]>();
    }

    /// <summary>Reference point z around which slides are built.</summary>
    public double[] PivotPoint
    {
        get => CloneHelpers.DeepCopy(_pivotPoint)!;
        internal set => _pivotPoint = value ?? Array.Empty<double>();
    }

    internal double[][] DomainStorage
    {
        get => _domain;
        set => _domain = value ?? Array.Empty<double[]>();
    }

    internal int[] NNodesStorage
    {
        get => _nNodes;
        set => _nNodes = value ?? Array.Empty<int>();
    }

    internal int[][] PartitionStorage
    {
        get => _partition;
        set => _partition = value ?? Array.Empty<int[]>();
    }

    internal double[] PivotPointStorage
    {
        get => _pivotPoint;
        set => _pivotPoint = value ?? Array.Empty<double>();
    }

    /// <summary>Function value at the pivot point: f(z).</summary>
    public double PivotValue { get; internal set; }

    /// <summary>One ChebyshevApproximation per partition group.</summary>
    internal ChebyshevApproximation[] Slides { get; set; } = Array.Empty<ChebyshevApproximation>();

    /// <summary>Maps dimension index → slide index.</summary>
    internal Dictionary<int, int> DimToSlide { get; set; } = new();

    /// <summary>Whether Build() has been called.</summary>
    public bool Built { get; internal set; }

    /// <summary>Free text about the model. It is saved, cloned and shown by <see cref="ToString"/>.</summary>
    public string? Descriptor { get; set; }

    /// <summary>Wall-clock time (seconds) for the most recent Build() call.</summary>
    public double BuildTime { get; internal set; }

    private double? _cachedErrorEstimate;
    private string _constructorType = "function";
    private double[]? _evaluationPointsCache;
    private readonly Dictionary<Internal.TupleKey, int> _derivativeIdRegistry = new();
    private readonly List<int[]> _registeredDerivativeOrders = new();
    private IProgress<int>? _progress;

    /// <summary>
    /// Create a new ChebyshevSlider.
    /// </summary>
    /// <param name="function">Function to approximate: f(point) → double.</param>
    /// <param name="domain">Bounds for each dimension as double[ndim][2].</param>
    /// <param name="nNodes">Number of Chebyshev nodes per dimension.</param>
    /// <param name="partition">Grouping of dimension indices into slides. Each dimension must appear exactly once.</param>
    /// <param name="pivotPoint">Reference point z around which slides are built.</param>
    /// <param name="maxDerivativeOrder">Maximum derivative order to support (default 2).</param>
    /// <param name="nWorkers">Number of parallel workers for function evaluation. null = sequential; -1 = <see cref="Environment.ProcessorCount"/>; positive = exact count.</param>
    /// <param name="progress">Optional progress reporter; receives the number of slide evaluations made so far in this build. The pivot evaluation is not counted.</param>
    /// <remarks>Thread safety: the user-supplied function must be thread-safe when <paramref name="nWorkers"/> is non-null.</remarks>
    public ChebyshevSlider(
        Func<double[], double> function,
        double[][] domain,
        int[] nNodes,
        int[][] partition,
        double[] pivotPoint,
        int maxDerivativeOrder = 2,
        int? nWorkers = null,
        IProgress<int>? progress = null)
        : this(new SampledFunction(function, nWorkers), domain, nNodes, partition, pivotPoint, maxDerivativeOrder, progress)
    {
    }

    /// <summary>
    /// Create a new ChebyshevSlider from a function that takes many points per call.
    /// The function gets a matrix with one point per row and returns one value per row.
    /// </summary>
    /// <inheritdoc cref="ChebyshevSlider(Func{double[], double}, double[][], int[], int[][], double[], int, int?, IProgress{int})" path="/param[@name!='function' and @name!='nWorkers']"/>
    public ChebyshevSlider(
        Func<double[,], double[]> function,
        double[][] domain,
        int[] nNodes,
        int[][] partition,
        double[] pivotPoint,
        int maxDerivativeOrder = 2,
        IProgress<int>? progress = null)
        : this(new SampledFunction(function), domain, nNodes, partition, pivotPoint, maxDerivativeOrder, progress)
    {
    }

    private ChebyshevSlider(
        SampledFunction source,
        double[][] domain,
        int[] nNodes,
        int[][] partition,
        double[] pivotPoint,
        int maxDerivativeOrder,
        IProgress<int>? progress)
    {
        ValidateConstructionArguments(domain, nNodes, partition, pivotPoint);
        ArgumentOutOfRangeException.ThrowIfNegative(maxDerivativeOrder);

        Source = source;
        NumDimensions = domain.Length;
        _domain = domain.Select(d => (double[])d.Clone()).ToArray();
        _nNodes = (int[])nNodes.Clone();
        MaxDerivativeOrder = maxDerivativeOrder;
        _progress = progress;
        _partition = partition.Select(g => (int[])g.Clone()).ToArray();
        _pivotPoint = (double[])pivotPoint.Clone();

        // Build dim → slide mapping
        DimToSlide = BuildDimToSlide(_partition);
    }

    /// <summary>Internal parameterless constructor for factories.</summary>
    internal ChebyshevSlider() { }

    // ------------------------------------------------------------------
    // Validation helpers
    // ------------------------------------------------------------------

    private static void ValidateConstructionArguments(
        double[][] domain,
        int[] nNodes,
        int[][] partition,
        double[] pivotPoint)
    {
        ArgumentNullException.ThrowIfNull(domain);
        ArgumentNullException.ThrowIfNull(nNodes);
        ArgumentNullException.ThrowIfNull(partition);
        ArgumentNullException.ThrowIfNull(pivotPoint);

        int numDimensions = domain.Length;
        if (numDimensions == 0)
            throw new ArgumentException("domain must have at least one dimension.", nameof(domain));
        if (nNodes.Length != numDimensions)
            throw new ArgumentException(
                $"nNodes has {nNodes.Length} entries but numDimensions={numDimensions}.",
                nameof(nNodes));
        if (pivotPoint.Length != numDimensions)
            throw new ArgumentException(
                $"pivotPoint has {pivotPoint.Length} entries but numDimensions={numDimensions}.",
                nameof(pivotPoint));

        for (int d = 0; d < numDimensions; d++)
        {
            if (domain[d] == null)
                throw new ArgumentException($"domain[{d}] must not be null.", nameof(domain));
            if (domain[d].Length != 2)
                throw new ArgumentException(
                    $"domain[{d}] must contain exactly two bounds.",
                    nameof(domain));

            double lo = domain[d][0];
            double hi = domain[d][1];
            if (!double.IsFinite(lo) || !double.IsFinite(hi) || lo >= hi)
                throw new ArgumentException(
                    $"domain[{d}] must contain finite ordered bounds lo < hi, got [{lo}, {hi}].",
                    nameof(domain));

            if (nNodes[d] <= 0)
                throw new ArgumentOutOfRangeException(
                    nameof(nNodes),
                    nNodes[d],
                    $"nNodes[{d}] must be positive.");

            double pivot = pivotPoint[d];
            if (!double.IsFinite(pivot))
                throw new ArgumentException(
                    $"pivotPoint[{d}] must be finite.",
                    nameof(pivotPoint));
            if (pivot < lo || pivot > hi)
                throw new ArgumentOutOfRangeException(
                    nameof(pivotPoint),
                    pivot,
                    $"pivotPoint[{d}] must be inside domain [{lo}, {hi}].");
        }

        ValidatePartition(partition, numDimensions);
    }

    internal static void ValidatePartition(int[][] partition, int numDimensions)
    {
        ArgumentNullException.ThrowIfNull(partition);

        var allDims = new List<int>();
        for (int groupIdx = 0; groupIdx < partition.Length; groupIdx++)
        {
            var group = partition[groupIdx];
            if (group == null)
                throw new ArgumentException(
                    $"partition[{groupIdx}] must not be null.",
                    nameof(partition));
            if (group.Length == 0)
                throw new ArgumentException(
                    $"partition[{groupIdx}] must not be empty.",
                    nameof(partition));
            allDims.AddRange(group);
        }
        allDims.Sort();

        var expected = Enumerable.Range(0, numDimensions).ToList();
        if (!allDims.SequenceEqual(expected))
        {
            throw new ArgumentException(
                $"Partition must cover all dimensions 0..{numDimensions - 1} exactly once. " +
                $"Got dimensions: [{string.Join(", ", allDims)}]");
        }
    }

    internal static Dictionary<int, int> BuildDimToSlide(int[][] partition)
    {
        var map = new Dictionary<int, int>();
        for (int slideIdx = 0; slideIdx < partition.Length; slideIdx++)
            foreach (int d in partition[slideIdx])
                map[d] = slideIdx;
        return map;
    }

    // ------------------------------------------------------------------
    // Build
    // ------------------------------------------------------------------

    /// <summary>
    /// Build all slides by evaluating the function at slide-specific grids.
    /// For each slide, dimensions outside the group are fixed at pivot values.
    /// </summary>
    /// <exception cref="InvalidOperationException">If this object has no function.</exception>
    /// <exception cref="ArgumentException">If the function returns NaN or Infinity at the pivot or a slide grid point.</exception>
    public void Build()
    {
        if (Source == null)
            throw new InvalidOperationException("Function is null. Cannot build.");

        var sw = Stopwatch.StartNew();

        var source = Source;
        double pivotValue = source.Evaluate(_pivotPoint, null);

        var builtSlides = new ChebyshevApproximation[_partition.Length];
        var progress = RunningTotal.Of(_progress);
        for (int slideIdx = 0; slideIdx < _partition.Length; slideIdx++)
        {
            int[] group = _partition[slideIdx];

            // A slide varies its own inputs and keeps the others at the pivot.
            double[] EvaluateSlide(double[,] slidePoints)
            {
                double[,] points = SampledFunction.NewPoints(slidePoints.GetLength(0), NumDimensions);
                for (int row = 0; row < points.GetLength(0); row++)
                {
                    for (int d = 0; d < NumDimensions; d++) points[row, d] = _pivotPoint[d];
                    for (int i = 0; i < group.Length; i++) points[row, group[i]] = slidePoints[row, i];
                }
                return source.Evaluate(points, progress);
            }

            var slide = new ChebyshevApproximation(
                new SampledFunction(EvaluateSlide),
                Array.ConvertAll(group, d => _domain[d]), Array.ConvertAll(group, d => _nNodes[d]),
                MaxDerivativeOrder, deferBuild: false, progress: null);
            slide.Build();
            builtSlides[slideIdx] = slide;
        }

        sw.Stop();
        Slides = builtSlides;
        PivotValue = pivotValue;
        BuildTime = sw.Elapsed.TotalSeconds;
        Built = true;
        _cachedErrorEstimate = null;
    }

    // ------------------------------------------------------------------
    // Evaluation
    // ------------------------------------------------------------------

    /// <summary>Evaluate the slider at a point, without derivatives.</summary>
    /// <param name="point">Evaluation point inside the full declared domain.</param>
    /// <returns>Approximated function value.</returns>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    /// <exception cref="ArgumentException">If <paramref name="point"/> has the wrong length or contains a non-finite value.</exception>
    /// <exception cref="ArgumentOutOfRangeException">If a point coordinate is outside the declared domain.</exception>
    public double Eval(double[] point) => Eval(point, new int[NumDimensions]);

    /// <summary>
    /// Evaluate the slider approximation at a point.
    /// Uses Equation 7.5: f(x) ≈ f(z) + Σᵢ [sᵢ(x_groupᵢ) - f(z)].
    /// For derivatives, only the slide containing that dimension contributes.
    /// Cross-group mixed partials are exactly zero.
    /// </summary>
    /// <param name="point">Evaluation point inside the full declared domain.</param>
    /// <param name="derivativeOrder">Derivative order for each dimension (0 = function value).</param>
    /// <returns>Approximated function value or derivative.</returns>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    /// <exception cref="ArgumentException">If <paramref name="point"/> or <paramref name="derivativeOrder"/> has the wrong length.</exception>
    /// <exception cref="ArgumentOutOfRangeException">If a point coordinate is outside the declared domain or a derivative order exceeds <see cref="MaxDerivativeOrder"/>.</exception>
    public double Eval(double[] point, int[] derivativeOrder)
    {
        if (!Built)
            throw new InvalidOperationException("Call Build() before Eval().");
        EvaluationArguments.ValidatePointInDomain(point, NumDimensions, _domain);
        EvaluationArguments.ValidateDerivativeOrder(derivativeOrder, NumDimensions, maxDerivativeOrder: MaxDerivativeOrder);

        bool isDerivative = false;
        for (int i = 0; i < derivativeOrder.Length; i++)
        {
            if (derivativeOrder[i] > 0) { isDerivative = true; break; }
        }

        if (isDerivative)
        {
            // Find which slides have differentiated dimensions
            int activeSlide = -1;
            bool multipleActive = false;
            for (int d = 0; d < derivativeOrder.Length; d++)
            {
                if (derivativeOrder[d] > 0)
                {
                    int si = DimToSlide[d];
                    if (activeSlide == -1)
                        activeSlide = si;
                    else if (si != activeSlide)
                    {
                        multipleActive = true;
                        break;
                    }
                }
            }

            // Cross-group mixed partials are exactly zero
            if (multipleActive)
                return 0.0;

            // Single slide contributes
            var group = _partition[activeSlide];
            var subPoint = new double[group.Length];
            var subDeriv = new int[group.Length];
            for (int i = 0; i < group.Length; i++)
            {
                subPoint[i] = point[group[i]];
                subDeriv[i] = derivativeOrder[group[i]];
            }
            return Slides[activeSlide].Eval(subPoint, subDeriv);
        }
        else
        {
            // Eq 7.5: f(x) ≈ v + Σ [s_i(x_i) - v]. Start from the first slide instead of v,
            // so that a single slide keeps small values beside a large v.
            double result = 0;
            for (int slideIdx = 0; slideIdx < _partition.Length; slideIdx++)
            {
                var group = _partition[slideIdx];
                var subPoint = new double[group.Length];
                var subDeriv = new int[group.Length];
                for (int i = 0; i < group.Length; i++)
                {
                    subPoint[i] = point[group[i]];
                    // subDeriv[i] already 0
                }
                double slideVal = Slides[slideIdx].Eval(subPoint, subDeriv);
                result += slideIdx == 0 ? slideVal : slideVal - PivotValue;
            }
            return result;
        }
    }

    /// <summary>Evaluate at multiple points. Takes as long as calling <c>Eval</c> in a loop.</summary>
    /// <param name="points">Evaluation points inside the declared domain, one row per point.</param>
    /// <param name="derivativeOrder">Derivative order for each dimension. Omit it for values.</param>
    /// <returns>One result per point.</returns>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    /// <exception cref="ArgumentException">If a point row or <paramref name="derivativeOrder"/> has the wrong length.</exception>
    /// <exception cref="ArgumentOutOfRangeException">If a point coordinate is outside the declared domain or a derivative order exceeds <see cref="MaxDerivativeOrder"/>.</exception>
    public double[] EvalBatch(double[][] points, int[]? derivativeOrder = null)
    {
        if (!Built)
            throw new InvalidOperationException("Call Build() before EvalBatch().");
        derivativeOrder ??= new int[NumDimensions];
        EvaluationArguments.ValidatePointsInDomain(points, NumDimensions, _domain);
        EvaluationArguments.ValidateDerivativeOrder(derivativeOrder, NumDimensions, maxDerivativeOrder: MaxDerivativeOrder);
        return points.Select(point => Eval(point, derivativeOrder)).ToArray();
    }

    /// <summary>Evaluate several derivatives at many points. Takes as long as calling <c>Eval</c> in a loop.</summary>
    /// <param name="points">Evaluation points inside the declared domain, one row per point.</param>
    /// <param name="derivativeOrders">Each inner array specifies derivative order per dimension.</param>
    /// <returns>One row per point, with one result per derivative order.</returns>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    /// <exception cref="ArgumentException">If a point row or a derivative-order row has the wrong length.</exception>
    /// <exception cref="ArgumentOutOfRangeException">If a point coordinate is outside the declared domain or a derivative order exceeds <see cref="MaxDerivativeOrder"/>.</exception>
    public double[][] EvalBatch(double[][] points, int[][] derivativeOrders)
    {
        if (!Built)
            throw new InvalidOperationException("Call Build() before EvalBatch().");
        EvaluationArguments.ValidatePointsInDomain(points, NumDimensions, _domain);
        EvaluationArguments.ValidateDerivativeOrders(derivativeOrders, NumDimensions, maxDerivativeOrder: MaxDerivativeOrder);
        return Array.ConvertAll(points, point => Array.ConvertAll(derivativeOrders, order => Eval(point, order)));
    }

    /// <summary>
    /// Evaluate every combination of one list of coordinates per dimension, such as a spot and volatility ladder.
    /// Takes as long as <see cref="EvalBatch(double[][], int[])"/> and saves listing the points.
    /// </summary>
    /// <param name="axes">One list of coordinates per dimension, in any order. Use one number to hold an input fixed.</param>
    /// <param name="derivativeOrder">Derivative order per dimension. Omit it for values.</param>
    /// <returns>One result per combination, as a flat array. The last dimension changes fastest.</returns>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    /// <exception cref="ArgumentException">If <paramref name="axes"/> or <paramref name="derivativeOrder"/> has the wrong length.</exception>
    /// <exception cref="ArgumentOutOfRangeException">If a coordinate is outside the declared domain or a derivative order exceeds <see cref="MaxDerivativeOrder"/>.</exception>
    public double[] EvalGrid(double[][] axes, int[]? derivativeOrder = null) =>
        EvalBatch(EvaluationArguments.GridPoints(axes, EvaluationArguments.ValidateAxes(axes, Domain)), derivativeOrder);

    /// <summary>
    /// Evaluate slider at multiple derivative orders for the same point.
    /// </summary>
    /// <param name="point">Evaluation point inside the declared domain.</param>
    /// <param name="derivativeOrders">Each inner array specifies derivative order per dimension.</param>
    /// <returns>Results for each derivative order.</returns>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    /// <exception cref="ArgumentException">If <paramref name="point"/> or any derivative-order row has the wrong length.</exception>
    /// <exception cref="ArgumentOutOfRangeException">If a point coordinate is outside the declared domain or a derivative order exceeds <see cref="MaxDerivativeOrder"/>.</exception>
    public double[] EvalMulti(double[] point, int[][] derivativeOrders)
    {
        if (!Built)
            throw new InvalidOperationException("Call Build() before EvalMulti().");
        EvaluationArguments.ValidatePointInDomain(point, NumDimensions, _domain);
        EvaluationArguments.ValidateDerivativeOrders(derivativeOrders, NumDimensions, maxDerivativeOrder: MaxDerivativeOrder);
        var results = new double[derivativeOrders.Length];
        for (int i = 0; i < derivativeOrders.Length; i++)
            results[i] = Eval(point, derivativeOrders[i]);
        return results;
    }

    // ------------------------------------------------------------------
    // Error estimation
    // ------------------------------------------------------------------

    /// <summary>
    /// Estimate the sliding approximation error.
    /// Returns the sum of per-slide Chebyshev error estimates.
    /// Note: this captures per-slide interpolation error only; cross-group
    /// interaction error inherent to the sliding decomposition is not included.
    /// </summary>
    /// <returns>Estimated interpolation error (per-slide sum).</returns>
    public double ErrorEstimate()
    {
        if (!Built)
            throw new InvalidOperationException("Call Build() before ErrorEstimate().");
        if (_cachedErrorEstimate.HasValue)
            return _cachedErrorEstimate.Value;
        double sum = 0;
        foreach (var slide in Slides)
            sum += slide.ErrorEstimate();
        _cachedErrorEstimate = sum;
        return sum;
    }

    // ------------------------------------------------------------------
    // Integration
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
    /// <returns>A slider over the remaining dimensions.</returns>
    public ChebyshevSlider IntegrateOut(params int[] dims) =>
        IntegrateOut(Calculus.SomeRanges(dims, NumDimensions));

    /// <summary>Integrate out some dimensions, each over a range inside its domain.</summary>
    /// <param name="dims">Dimension and bounds of every integral. At least one dimension must stay.</param>
    /// <returns>A slider over the remaining dimensions.</returns>
    public ChebyshevSlider IntegrateOut(params (int dim, double lo, double hi)[] dims) =>
        IntegrateOut(Calculus.SomeRanges(dims, _domain));

    private double IntegrateAll(SortedDictionary<int, (double Lo, double Hi)?> ranges) => IntegratePivot(ranges).Value;

    private double Volume(IEnumerable<int> dims, SortedDictionary<int, (double Lo, double Hi)?> ranges) =>
        dims.Aggregate(1.0, (volume, d) =>
            volume * (ranges[d] is var (lo, hi) ? hi - lo : _domain[d][1] - _domain[d][0]));

    /// <summary>
    /// The pivot value of the integral of pv + Σ_i [s_i - pv]: its constant part, and the slides
    /// that lose every dimension. <c>Error</c> bounds its rounding error.
    /// </summary>
    private (double Value, double Error) IntegratePivot(SortedDictionary<int, (double Lo, double Hi)?> ranges)
    {
        if (!Built)
            throw new InvalidOperationException("Call Build() before integrating.");

        double value = PivotValue * Volume(ranges.Keys, ranges);
        double error = ExtrudeSlice.RoundingLevel * Math.Abs(value);
        for (int i = 0; i < _partition.Length; i++)
        {
            int[] group = _partition[i];
            if (!group.All(ranges.ContainsKey))
                continue;

            double integral = group.All(d => ranges[d] is null)
                ? Slides[i].Integrate()
                : Slides[i].Integrate(group.Select(d => ranges[d] ?? (_domain[d][0], _domain[d][1])).ToArray());
            double outside = Volume(ranges.Keys.Except(group), ranges);
            double inside = Volume(group, ranges);
            value += outside * (integral - PivotValue * inside);
            double size = inside * Slides[i].TensorValuesStorage!.Max(Math.Abs);
            error += ExtrudeSlice.RoundingLevel * outside * size;
        }
        return (value, error);
    }

    private ChebyshevSlider IntegrateOut(SortedDictionary<int, (double Lo, double Hi)?> ranges)
    {
        var (pvNew, error) = IntegratePivot(ranges);
        double shift = pvNew - PivotValue * Volume(ranges.Keys, ranges);

        int[] survive = Enumerable.Range(0, NumDimensions).Where(d => !ranges.ContainsKey(d)).ToArray();
        var newPartition = new List<int[]>();
        var newSlides = new List<ChebyshevApproximation>();
        for (int i = 0; i < _partition.Length; i++)
        {
            int[] group = _partition[i];
            int[] kept = group.Where(d => !ranges.ContainsKey(d)).ToArray();
            if (kept.Length == 0)
                continue; // already in the pivot value

            var slide = Slides[i];
            int[] local = Enumerable.Range(0, group.Length).Where(k => ranges.ContainsKey(group[k])).ToArray();
            if (local.Any(k => ranges[group[k]] is not null))
                slide = slide.IntegrateOut(local.Select(k =>
                {
                    var (lo, hi) = ranges[group[k]] ?? (_domain[group[k]][0], _domain[group[k]][1]);
                    return (k, lo, hi);
                }).ToArray());
            else if (local.Length > 0)
                slide = slide.IntegrateOut(local);

            // Every remaining slide must equal the new pivot value at the pivot.
            double outside = Volume(ranges.Keys.Except(group), ranges);
            newSlides.Add(ChebyshevApproximation.FromGrid(
                slide, Array.ConvertAll(slide.TensorValuesStorage!, v => outside * v + shift)));
            newPartition.Add(kept.Select(d => Array.IndexOf(survive, d)).ToArray());
        }

        pvNew = ClearRounding(newSlides, pvNew, error);

        var newDomain = survive.Select(d => (double[])_domain[d].Clone()).ToArray();
        var newNNodes = survive.Select(d => _nNodes[d]).ToArray();
        var newPivotPoint = survive.Select(d => _pivotPoint[d]).ToArray();
        var newPartitionArr = newPartition.ToArray();

        var result = new ChebyshevSlider();
        result.NumDimensions = survive.Length;
        result.DomainStorage = newDomain;
        result.NNodesStorage = newNNodes;
        result.MaxDerivativeOrder = MaxDerivativeOrder;
        result.PartitionStorage = newPartitionArr;
        result.PivotPointStorage = newPivotPoint;
        result.PivotValue = pvNew;
        result.Slides = newSlides.ToArray();
        result.DimToSlide = BuildDimToSlide(newPartitionArr);
        result.Built = true;
        result.BuildTime = 0.0;
        result._constructorType = _constructorType;
        return result;
    }

    /// <summary>
    /// Total slide-grid evaluations used during build. <see cref="Build"/>
    /// also evaluates the pivot once.
    /// </summary>
    public int TotalBuildEvals
    {
        get
        {
            long total = 0;
            foreach (var group in _partition)
            {
                int[] slideShape = group.Select(d => _nNodes[d]).ToArray();
                int slideEvals = TensorShape.Length(slideShape, nameof(TotalBuildEvals));
                total = checked(total + slideEvals);
            }
            return TensorShape.RequireArrayLength(total, nameof(TotalBuildEvals));
        }
    }

    // ------------------------------------------------------------------
    // Serialization
    // ------------------------------------------------------------------

    /// <summary>
    /// Save the built slider to a JSON file.
    /// </summary>
    /// <param name="path">Destination file path.</param>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    public void Save(string path)
    {
        if (!Built)
            throw new InvalidOperationException("Cannot save an unbuilt slider. Call Build() first.");

        Internal.ModelFile.WriteJson(path, new SliderSerializationState
        {
            JsonVersion = Internal.ModelFile.JsonVersion,
            NumDimensions = NumDimensions,
            Domain = _domain,
            NNodes = _nNodes,
            MaxDerivativeOrder = MaxDerivativeOrder,
            Partition = _partition,
            PivotPoint = _pivotPoint,
            PivotValue = PivotValue,
            BuildTime = BuildTime,
            Slides = Slides.Select(s => new SlideState
            {
                NumDimensions = s.NumDimensions,
                TensorValues = s.TensorValuesStorage!,
                BuildTime = s.BuildTime,
                NEvaluations = s.NEvaluations,
            }).ToArray(),
            Descriptor = Descriptor,
            RegisteredDerivativeOrders = _registeredDerivativeOrders.Count > 0
                ? _registeredDerivativeOrders.ToArray()
                : null,
        });
    }

    /// <summary>
    /// Load a previously saved slider from a JSON file.
    /// </summary>
    /// <param name="path">Path to the saved file.</param>
    /// <returns>A fully functional slider with no callable source function attached.</returns>
    /// <exception cref="InvalidDataException">If the file contains a malformed ChebyshevSlider state.</exception>
    public static ChebyshevSlider Load(string path) =>
        Internal.ModelFile.LoadJson<SliderSerializationState, ChebyshevSlider>(path, state =>
        {
            if (state.Type != "ChebyshevSlider")
                throw new ArgumentException($"Expected type 'ChebyshevSlider', got '{state.Type}'");

            ValidateConstructionArguments(
                state.Domain, state.NNodes, state.Partition, state.PivotPoint);
            if (!double.IsFinite(state.PivotValue))
                throw new ArgumentException("PivotValue must be finite.");
            if (state.Slides?.Length != state.Partition.Length || state.Slides.Any(s => s is null))
                throw new ArgumentException("Slides must hold one slide per partition group.");
            Internal.ModelFile.CheckMatrixSize([state.NNodes]);

            var slides = state.Partition.Zip(state.Slides, (group, saved) =>
            {
                var slide = ChebyshevApproximation.FromValues(
                    saved.TensorValues,
                    group.Select(d => state.Domain[d]).ToArray(),
                    group.Select(d => state.NNodes[d]).ToArray(),
                    state.MaxDerivativeOrder);
                slide.BuildTime = saved.BuildTime;
                slide.NEvaluations = saved.NEvaluations;
                return slide;
            }).ToArray();

            var slider = new ChebyshevSlider
            {
                NumDimensions = state.NumDimensions,
                DomainStorage = state.Domain,
                NNodesStorage = state.NNodes,
                MaxDerivativeOrder = state.MaxDerivativeOrder,
                PartitionStorage = state.Partition,
                PivotPointStorage = state.PivotPoint,
                PivotValue = state.PivotValue,
                Slides = slides,
                DimToSlide = BuildDimToSlide(state.Partition),
                Built = true,
                BuildTime = state.BuildTime,
                Descriptor = state.Descriptor,
                _constructorType = "load",
            };
            Internal.ModelFile.RestoreDerivatives(
                state.RegisteredDerivativeOrders, state.NumDimensions, state.MaxDerivativeOrder,
                slider._registeredDerivativeOrders, slider._derivativeIdRegistry);
            return slider;
        });


    // ------------------------------------------------------------------
    // Internal factory for arithmetic operators
    // ------------------------------------------------------------------

    /// <summary>
    /// Create a new slider sharing grid metadata from source with new slides and pivotValue.
    /// </summary>
    internal static ChebyshevSlider FromSlides(
        ChebyshevSlider source, ChebyshevApproximation[] slides, double pivotValue)
    {
        return new ChebyshevSlider
        {
            NumDimensions = source.NumDimensions,
            DomainStorage = source._domain.Select(d => (double[])d.Clone()).ToArray(),
            NNodesStorage = (int[])source._nNodes.Clone(),
            MaxDerivativeOrder = source.MaxDerivativeOrder,
            PartitionStorage = source._partition.Select(g => (int[])g.Clone()).ToArray(),
            PivotPointStorage = (double[])source._pivotPoint.Clone(),
            Slides = slides,
            PivotValue = pivotValue,
            DimToSlide = new Dictionary<int, int>(source.DimToSlide),
            Built = true,
            BuildTime = 0.0,
        };
    }

    // ------------------------------------------------------------------
    // Extrusion and slicing
    // ------------------------------------------------------------------

    /// <summary>
    /// Add new dimensions where the function is constant.
    /// Each new dimension becomes its own single-dim slide group with constant
    /// tensor values equal to PivotValue, so it contributes nothing to the
    /// sliding sum.
    /// </summary>
    /// <param name="extrudeParams">Tuples of (dimIndex, bounds, nNodes).</param>
    /// <returns>A new, higher-dimensional slider (already built).</returns>
    public ChebyshevSlider Extrude(params (int dimIndex, double[] bounds, int nNodes)[] extrudeParams)
    {
        if (!Built)
            throw new InvalidOperationException("Call Build() first.");

        var sorted = ExtrudeSlice.NormalizeExtrusionParams(extrudeParams, NumDimensions);

        var domain = _domain.Select(d => (double[])d.Clone()).ToList();
        var nNodes = _nNodes.ToList();
        var pivotPoint = _pivotPoint.ToList();
        var partition = _partition.Select(g => g.ToList()).ToList();
        var slides = Slides.ToList();

        foreach (var (dimIdx, bounds, n) in sorted)
        {
            double lo = bounds[0], hi = bounds[1];

            // Remap partition indices >= dimIdx
            foreach (var group in partition)
            {
                for (int i = 0; i < group.Count; i++)
                    if (group[i] >= dimIdx)
                        group[i]++;
            }

            // Create new 1D constant slide
            var newTensor = new double[n];
            Array.Fill(newTensor, PivotValue);

            var newSlide = ChebyshevApproximation.FromValues(
                newTensor,
                domain: new[] { new[] { lo, hi } },
                nNodes: new[] { n },
                maxDerivativeOrder: MaxDerivativeOrder);

            // Add new group and slide
            partition.Add(new List<int> { dimIdx });
            slides.Add(newSlide);

            // Insert into domain/nNodes/pivotPoint
            domain.Insert(dimIdx, new[] { lo, hi });
            nNodes.Insert(dimIdx, n);
            pivotPoint.Insert(dimIdx, 0.5 * (lo + hi));
        }

        int newNdim = NumDimensions + sorted.Length;
        var newPartition = partition.Select(g => g.ToArray()).ToArray();

        return new ChebyshevSlider
        {
            NumDimensions = newNdim,
            DomainStorage = domain.ToArray(),
            NNodesStorage = nNodes.ToArray(),
            MaxDerivativeOrder = MaxDerivativeOrder,
            PartitionStorage = newPartition,
            PivotPointStorage = pivotPoint.ToArray(),
            Slides = slides.ToArray(),
            PivotValue = PivotValue,
            DimToSlide = BuildDimToSlide(newPartition),
            Built = true,
        };
    }

    /// <summary>
    /// Fix one or more dimensions at given values, reducing dimensionality.
    /// </summary>
    /// <param name="sliceParams">Tuples of (dimIndex, value).</param>
    /// <returns>A new, lower-dimensional slider (already built).</returns>
    public ChebyshevSlider Slice(params (int dimIndex, double value)[] sliceParams)
    {
        if (!Built)
            throw new InvalidOperationException("Call Build() first.");

        var sorted = ExtrudeSlice.NormalizeSlicingParams(sliceParams, _domain);

        var domain = _domain.Select(d => (double[])d.Clone()).ToList();
        var nNodes = _nNodes.ToList();
        var pivotPoint = _pivotPoint.ToList();
        var partition = _partition.Select(g => g.ToList()).ToList();
        var slides = Slides.ToList();
        double pivotValue = PivotValue;
        double shiftError = 0.0;  // Rounding error of the constants added to the remaining slides.

        foreach (var (dimIdx, value) in sorted) // descending order
        {
            // Find which slide group contains dimIdx
            int slideIdx = -1;
            int localDimIdx = -1;
            for (int si = 0; si < partition.Count; si++)
            {
                int idx = partition[si].IndexOf(dimIdx);
                if (idx >= 0)
                {
                    slideIdx = si;
                    localDimIdx = idx;
                    break;
                }
            }

            if (partition[slideIdx].Count > 1)
            {
                // Case 1: Multi-dim group — slice the ChebyshevApproximation
                slides[slideIdx] = slides[slideIdx].Slice((localDimIdx, value));
                partition[slideIdx].Remove(dimIdx);
            }
            else
            {
                // Case 2: Single-dim group — evaluate and absorb
                var slide = slides[slideIdx];
                double[] slideValues = slide.TensorValuesStorage!;
                var (result, error) = ExtrudeSlice.SliceTensor(
                    slideValues, ExtrudeSlice.RoundingErrors(slideValues), slide.NNodes, 0,
                    slide.NodeArraysStorage[0], slide.WeightsStorage![0], value);
                double sVal = result[0];
                double delta = sVal - pivotValue;
                shiftError += error[0] + ExtrudeSlice.RoundingLevel * Math.Abs(pivotValue);

                // Add delta to each remaining slide's tensor_values
                for (int i = 0; i < slides.Count; i++)
                {
                    if (i != slideIdx)
                    {
                        var tv = slides[i].TensorValuesStorage!;
                        var newTv = new double[tv.Length];
                        for (int j = 0; j < tv.Length; j++)
                            newTv[j] = tv[j] + delta;
                        slides[i] = ChebyshevApproximation.FromGrid(slides[i], newTv);
                    }
                }

                pivotValue = sVal;

                // Remove group and slide
                partition.RemoveAt(slideIdx);
                slides.RemoveAt(slideIdx);
            }

            // Remap all partition indices > dimIdx down by 1
            foreach (var group in partition)
            {
                for (int i = 0; i < group.Count; i++)
                    if (group[i] > dimIdx)
                        group[i]--;
            }

            domain.RemoveAt(dimIdx);
            nNodes.RemoveAt(dimIdx);
            pivotPoint.RemoveAt(dimIdx);
        }

        pivotValue = ClearRounding(slides, pivotValue, shiftError);

        int newNdim = NumDimensions - sorted.Length;
        var newPartition = partition.Select(g => g.ToArray()).ToArray();

        return new ChebyshevSlider
        {
            NumDimensions = newNdim,
            DomainStorage = domain.ToArray(),
            NNodesStorage = nNodes.ToArray(),
            MaxDerivativeOrder = MaxDerivativeOrder,
            PartitionStorage = newPartition,
            PivotPointStorage = pivotPoint.ToArray(),
            Slides = slides.ToArray(),
            PivotValue = pivotValue,
            DimToSlide = BuildDimToSlide(newPartition),
            Built = true,
        };
    }

    /// <summary>Clear the slides and the pivot value that are zero up to the given rounding error.</summary>
    private static double ClearRounding(List<ChebyshevApproximation> slides, double pivotValue, double error)
    {
        foreach (var slide in slides)
        {
            double[] values = slide.TensorValuesStorage!;
            ExtrudeSlice.ClearRounding(values, Enumerable.Repeat(error, values.Length).ToArray());
        }
        return Math.Abs(pivotValue) <= error ? 0.0 : pivotValue;
    }

    // ------------------------------------------------------------------
    // Calculus: roots / minimize / maximize (via 1-D projection)
    // ------------------------------------------------------------------

    /// <summary>
    /// Find the real roots of the slider along a specified dimension.
    /// Reduces to a 1-D problem by slicing all other dimensions to their
    /// fixed values, then delegates to <see cref="ChebyshevApproximation.Roots"/>.
    /// </summary>
    /// <param name="dim">Target dimension. For 1-D sliders, defaults to 0.</param>
    /// <param name="fixedDims">For multi-D sliders, <c>{dim_index: value}</c>
    /// for all dimensions except <paramref name="dim"/>.</param>
    /// <returns>Sorted real root locations in the physical domain. Empty if no roots.</returns>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    /// <exception cref="ArgumentException">If <paramref name="dim"/> or <paramref name="fixedDims"/> validation fails.</exception>
    public double[] Roots(int? dim = null, Dictionary<int, double>? fixedDims = null)
    {
        if (!Built)
            throw new InvalidOperationException("Call Build() first");

        var (validatedDim, sliceParams) =
            Internal.Calculus.ValidateCalculusArgs(NumDimensions, dim, fixedDims, _domain);

        var sliced = sliceParams.Length > 0 ? Slice(sliceParams) : this;
        return sliced.Slides[0].Roots();
    }

    /// <summary>
    /// Find the minimum value of the slider along a specified dimension.
    /// Reduces to a 1-D problem by slicing all other dimensions to their fixed
    /// values, then delegates to <see cref="ChebyshevApproximation.Minimize"/>.
    /// </summary>
    /// <param name="dim">Target dimension. For 1-D sliders, defaults to 0.</param>
    /// <param name="fixedDims">For multi-D, <c>{dim_index: value}</c> for all
    /// dims except <paramref name="dim"/>.</param>
    /// <returns>Tuple <c>(value, location)</c> where value is the minimum and
    /// location is its coordinate in the target dimension.</returns>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    /// <exception cref="ArgumentException">If validation fails.</exception>
    public (double value, double location) Minimize(int? dim = null, Dictionary<int, double>? fixedDims = null)
    {
        if (!Built)
            throw new InvalidOperationException("Call Build() first");

        var (validatedDim, sliceParams) =
            Internal.Calculus.ValidateCalculusArgs(NumDimensions, dim, fixedDims, _domain);

        var sliced = sliceParams.Length > 0 ? Slice(sliceParams) : this;
        return sliced.Slides[0].Minimize();
    }

    /// <summary>
    /// Find the maximum value of the slider along a specified dimension.
    /// See <see cref="Minimize"/> for parameter details.
    /// </summary>
    public (double value, double location) Maximize(int? dim = null, Dictionary<int, double>? fixedDims = null)
    {
        if (!Built)
            throw new InvalidOperationException("Call Build() first");

        var (validatedDim, sliceParams) =
            Internal.Calculus.ValidateCalculusArgs(NumDimensions, dim, fixedDims, _domain);

        var sliced = sliceParams.Length > 0 ? Slice(sliceParams) : this;
        return sliced.Slides[0].Maximize();
    }

    // ------------------------------------------------------------------
    // Arithmetic operators
    // ------------------------------------------------------------------

    internal void CheckSliderCompatible(ChebyshevSlider other)
    {
        ArgumentNullException.ThrowIfNull(other);

        if (GetType() != other.GetType())
            throw new InvalidOperationException(
                $"Cannot combine {GetType().Name} with {other.GetType().Name}");
        if (!Built || !other.Built)
            throw new InvalidOperationException("Both sliders must be built.");
        if (NumDimensions != other.NumDimensions)
            throw new InvalidOperationException(
                $"Dimension mismatch: {NumDimensions} vs {other.NumDimensions}");
        if (!_nNodes.SequenceEqual(other._nNodes))
            throw new InvalidOperationException("Node count mismatch.");
        for (int d = 0; d < NumDimensions; d++)
        {
            if (!Algebra.SameInterval(_domain[d], other._domain[d]))
                throw new InvalidOperationException($"Domain mismatch at dimension {d}.");
        }
        if (MaxDerivativeOrder != other.MaxDerivativeOrder)
            throw new InvalidOperationException("MaxDerivativeOrder mismatch.");

        // Slider-specific checks
        if (_partition.Length != other._partition.Length)
            throw new ArgumentException(
                $"Partition mismatch: {FormatPartition(_partition)} vs {FormatPartition(other._partition)}");
        for (int i = 0; i < _partition.Length; i++)
        {
            if (!_partition[i].SequenceEqual(other._partition[i]))
                throw new ArgumentException(
                    $"Partition mismatch: {FormatPartition(_partition)} vs {FormatPartition(other._partition)}");
        }
        if (!_pivotPoint.SequenceEqual(other._pivotPoint))
            throw new ArgumentException(
                $"Pivot point mismatch: [{string.Join(", ", _pivotPoint)}] vs [{string.Join(", ", other._pivotPoint)}]");
    }

    private static string FormatPartition(int[][] partition)
    {
        return "[" + string.Join(", ", partition.Select(g => "[" + string.Join(", ", g) + "]")) + "]";
    }

    /// <summary>Pointwise addition of two sliders on the same grid.</summary>
    public static ChebyshevSlider operator +(ChebyshevSlider a, ChebyshevSlider b)
    {
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);
        a.CheckSliderCompatible(b);
        var slides = new ChebyshevApproximation[a.Slides.Length];
        for (int i = 0; i < slides.Length; i++)
        {
            var tvA = a.Slides[i].TensorValuesStorage!;
            var tvB = b.Slides[i].TensorValuesStorage!;
            var sum = new double[tvA.Length];
            for (int j = 0; j < tvA.Length; j++)
                sum[j] = tvA[j] + tvB[j];
            slides[i] = ChebyshevApproximation.FromGrid(a.Slides[i], sum);
        }
        return FromSlides(a, slides, a.PivotValue + b.PivotValue);
    }

    /// <summary>Pointwise subtraction of two sliders on the same grid.</summary>
    public static ChebyshevSlider operator -(ChebyshevSlider a, ChebyshevSlider b)
    {
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);
        a.CheckSliderCompatible(b);
        var slides = new ChebyshevApproximation[a.Slides.Length];
        for (int i = 0; i < slides.Length; i++)
        {
            var tvA = a.Slides[i].TensorValuesStorage!;
            var tvB = b.Slides[i].TensorValuesStorage!;
            var diff = new double[tvA.Length];
            for (int j = 0; j < tvA.Length; j++)
                diff[j] = tvA[j] - tvB[j];
            slides[i] = ChebyshevApproximation.FromGrid(a.Slides[i], diff);
        }
        return FromSlides(a, slides, a.PivotValue - b.PivotValue);
    }

    /// <summary>Scalar multiplication.</summary>
    public static ChebyshevSlider operator *(ChebyshevSlider a, double scalar)
    {
        ArgumentNullException.ThrowIfNull(a);
        if (!a.Built)
            throw new InvalidOperationException("Operand is not built. Call Build() first.");
        Algebra.ValidateFiniteScalar(scalar, nameof(scalar));

        var slides = new ChebyshevApproximation[a.Slides.Length];
        for (int i = 0; i < slides.Length; i++)
        {
            var tv = a.Slides[i].TensorValuesStorage!;
            var scaled = new double[tv.Length];
            for (int j = 0; j < tv.Length; j++)
                scaled[j] = tv[j] * scalar;
            slides[i] = ChebyshevApproximation.FromGrid(a.Slides[i], scaled);
        }
        return FromSlides(a, slides, a.PivotValue * scalar);
    }

    /// <summary>Scalar multiplication (scalar on left).</summary>
    public static ChebyshevSlider operator *(double scalar, ChebyshevSlider a) => a * scalar;

    /// <summary>Scalar division.</summary>
    public static ChebyshevSlider operator /(ChebyshevSlider a, double scalar)
    {
        ArgumentNullException.ThrowIfNull(a);
        if (!a.Built)
            throw new InvalidOperationException("Operand is not built. Call Build() first.");
        Algebra.ValidateFiniteNonZeroDivisor(scalar, nameof(scalar));
        return a * (1.0 / scalar);
    }

    /// <summary>Unary negation.</summary>
    public static ChebyshevSlider operator -(ChebyshevSlider a) => a * -1.0;

    // ------------------------------------------------------------------
    // Display
    // ------------------------------------------------------------------

    /// <summary>Compact repr string.</summary>
    public string ToReprString()
    {
        return $"ChebyshevSlider(" +
            $"dims={NumDimensions}, " +
            $"slides={_partition.Length}, " +
            $"partition={FormatPartition(_partition)}, " +
            $"built={Built})";
    }

    /// <summary>Multi-line display string.</summary>
    public override string ToString()
    {
        string status = Built ? "built" : "not built";
        int totalSlideEvals = TotalBuildEvals;
        string fullTensorEvals = FormatFullTensorEvalCount(_nNodes);

        const int maxDisplay = 6;

        // Nodes line
        string nodesStr;
        if (NumDimensions > maxDisplay)
        {
            nodesStr = "[" + string.Join(", ", _nNodes.Take(maxDisplay)) + ", ...]";
        }
        else
        {
            nodesStr = "[" + string.Join(", ", _nNodes) + "]";
        }

        // Domain line
        string domainStr;
        if (NumDimensions > maxDisplay)
        {
            domainStr = string.Join(" x ",
                _domain.Take(maxDisplay).Select(d => $"[{d[0]}, {d[1]}]")) + " x ...";
        }
        else
        {
            domainStr = string.Join(" x ",
                _domain.Select(d => $"[{d[0]}, {d[1]}]"));
        }

        // Pivot line
        string pivotStr;
        if (NumDimensions > maxDisplay)
        {
            pivotStr = "[" + string.Join(", ", _pivotPoint.Take(maxDisplay)) + ", ...]";
        }
        else
        {
            pivotStr = "[" + string.Join(", ", _pivotPoint) + "]";
        }

        // Partition line
        string partitionStr;
        if (_partition.Length > maxDisplay)
        {
            partitionStr = "[" +
                string.Join(", ", _partition.Take(maxDisplay).Select(g => "[" + string.Join(", ", g) + "]")) +
                ", ...]";
        }
        else
        {
            partitionStr = FormatPartition(_partition);
        }

        var lines = new List<string>
        {
            $"ChebyshevSlider ({NumDimensions}D, {_partition.Length} slides, {status})",
            $"  Partition: {partitionStr}",
            $"  Pivot:     {pivotStr}",
            $"  Nodes:     {nodesStr} ({totalSlideEvals:N0} slide-grid evals vs {fullTensorEvals:N0} full tensor)",
            $"  Domain:    {domainStr}",
        };

        if (Built && Slides.Length > 0)
        {
            lines.Add($"  Error est: {ErrorEstimate():E2}");
            lines.Add("  Slides:");
            for (int i = 0; i < _partition.Length; i++)
            {
                var group = _partition[i];
                int slideEvals = TensorShape.Length(group.Select(d => _nNodes[d]), nameof(ToString));
                lines.Add(
                    $"    [{i}] dims [{string.Join(", ", group)}]: " +
                    $"{slideEvals:N0} slide-grid evals, " +
                    $"built in {Slides[i].BuildTime:F3}s");
            }
        }

        if (!string.IsNullOrEmpty(Descriptor))
            lines.Add($"  Descriptor: {Descriptor}");
        return string.Join("\n", lines);
    }

    private static string FormatFullTensorEvalCount(int[] nNodes)
    {
        return TensorShape.TryCheckedProduct(nNodes, out long product)
            ? $"{product:N0}"
            : $">{long.MaxValue:N0}";
    }

    // ------------------------------------------------------------------
    // Ergonomics accessors
    // ------------------------------------------------------------------

    /// <summary>
    /// How this slider was made: "load", "clone", or "function" for everything else.
    /// <see cref="IntegrateOut(int[])"/> keeps the label of its source.
    /// </summary>
    public string GetConstructorType() => _constructorType;

    /// <summary>
    /// Total number of evaluation points across all slides.
    /// </summary>
    /// <returns>The sum of GetNumEvaluationPoints() from each slide.</returns>
    public int GetNumEvaluationPoints()
    {
        if (Slides == null) return 0;
        long total = 0;
        foreach (var slide in Slides) total = checked(total + slide.GetNumEvaluationPoints());
        return TensorShape.RequireArrayLength(total, nameof(GetNumEvaluationPoints));
    }

    /// <summary>
    /// Flat row-major array of all slider evaluation points, expanded to full ndim using PivotPoint.
    /// Each slide's local coordinates are mapped to full-ndim space via the Partition and PivotPoint.
    /// Length is GetNumEvaluationPoints() * NumDimensions. Result is lazily built and cached internally.
    /// </summary>
    /// <returns>A snapshot of full-ndim node coordinates, flattened in row-major order.</returns>
    public double[] GetEvaluationPoints()
    {
        if (_evaluationPointsCache != null) return CloneHelpers.DeepCopy(_evaluationPointsCache)!;

        int total = GetNumEvaluationPoints();
        int coordinateCount = TensorShape.Length([total, NumDimensions], nameof(GetEvaluationPoints));
        var points = new double[coordinateCount];
        int offset = 0;

        for (int slideIdx = 0; slideIdx < Slides!.Length; slideIdx++)
        {
            var slide = Slides[slideIdx];
            var group = _partition[slideIdx];
            var slidePts = slide.GetEvaluationPoints();
            int slideNum = slide.GetNumEvaluationPoints();
            int gdim = group.Length;

            for (int p = 0; p < slideNum; p++)
            {
                for (int d = 0; d < NumDimensions; d++)
                    points[offset + p * NumDimensions + d] = _pivotPoint[d];
                for (int gi = 0; gi < gdim; gi++)
                    points[offset + p * NumDimensions + group[gi]] = slidePts[p * gdim + gi];
            }
            offset += slideNum * NumDimensions;
        }

        _evaluationPointsCache = points;
        return CloneHelpers.DeepCopy(points)!;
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
    /// Returns a deep copy of this slider. The source <see cref="Function"/>
    /// callable is not duplicated; clones cannot be rebuilt without re-supplying
    /// the function. All precomputed slides and state are deep-copied.
    /// </summary>
    /// <returns>A fully independent <see cref="ChebyshevSlider"/> with <see cref="Function"/> set to null.</returns>
    public ChebyshevSlider Clone()
    {
        var copy = new ChebyshevSlider();
        copy.NumDimensions = NumDimensions;
        copy.DomainStorage = Internal.CloneHelpers.DeepCopy(_domain)!;
        copy.NNodesStorage = Internal.CloneHelpers.DeepCopy(_nNodes)!;
        copy.PartitionStorage = Internal.CloneHelpers.DeepCopy(_partition)!;
        copy.PivotPointStorage = Internal.CloneHelpers.DeepCopy(_pivotPoint)!;
        copy.PivotValue = PivotValue;
        copy.MaxDerivativeOrder = MaxDerivativeOrder;
        copy.Built = Built;
        copy.BuildTime = BuildTime;
        copy.Descriptor = Descriptor;
        copy._constructorType = "clone";
        copy._evaluationPointsCache = null;
        copy.DimToSlide = new System.Collections.Generic.Dictionary<int, int>(DimToSlide);
        if (Slides != null)
        {
            copy.Slides = new ChebyshevApproximation[Slides.Length];
            for (int i = 0; i < Slides.Length; i++)
                copy.Slides[i] = Slides[i].Clone();
        }
        foreach (var kv in _derivativeIdRegistry)
            copy._derivativeIdRegistry[kv.Key] = kv.Value;
        foreach (var orders in _registeredDerivativeOrders)
            copy._registeredDerivativeOrders.Add((int[])orders.Clone());
        return copy;
    }

    // ------------------------------------------------------------------
    // Serialization state classes
    // ------------------------------------------------------------------

    internal class SliderSerializationState : Internal.SavedModel
    {
        public string Type { get; set; } = "ChebyshevSlider";
        public int[][] Partition { get; set; } = [];
        public double[] PivotPoint { get; set; } = [];
        public double PivotValue { get; set; }
        public SlideState[] Slides { get; set; } = [];
    }

    /// <summary>A saved slide. Its grid follows from the partition.</summary>
    internal class SlideState
    {
        /// <summary>Not read. Without it, release 0.11.1 loads the file and returns wrong values.</summary>
        public int NumDimensions { get; set; }
        public double[] TensorValues { get; set; } = [];
        public double BuildTime { get; set; }
        public int NEvaluations { get; set; }
    }
}
