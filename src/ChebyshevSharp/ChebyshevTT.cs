using System.Diagnostics;
using System.Linq;
using System.Numerics.Tensors;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using ChebyshevSharp.Internal;

namespace ChebyshevSharp;

/// <summary>
/// Chebyshev interpolation in Tensor Train (TT) format.
/// Useful when the dense tensor grid is too large but the sampled tensor has
/// low numerical TT rank. The default TT-Cross build path samples adaptively;
/// TT-SVD is a dense-grid alternative for intentionally small grids.
/// </summary>
public class ChebyshevTT
{
    private readonly SampledFunction? _function;
    private readonly int _numDimensions;
    private readonly double[][] _domain;
    private readonly int[] _nNodes;
    private int _maxRank;
    private readonly double _tolerance;
    private readonly int _maxSweeps;

    // Build-time state
    private TensorTrainKernel.TtCore[]? _coeffCores;
    private int[]? _ttRanks;
    private double _buildTime;
    private int _totalBuildEvals;
    private double? _cachedErrorEstimate;
    private int[] _dimOrder = Array.Empty<int>();
    private double[]? _evaluationPointsCache;
    private readonly Dictionary<Internal.TupleKey, int> _derivativeIdRegistry = new();
    private readonly List<int[]> _registeredDerivativeOrders = new();
    private readonly IProgress<int>? _progress;

    /// <summary>Residuals for the latest TT-Cross build, before coefficient conversion.</summary>
    public CrossDiagnostics? CrossDiagnostics { get; private set; }

    /// <summary>
    /// Warning if TT-Cross missed tolerance, if the rank limit kept TT-SVD or <see cref="Reorder"/>
    /// from meeting it, or if the model is wrong at one of the <c>checkPoints</c> of the build.
    /// </summary>
    public string? BuildWarning { get; private set; }

    /// <summary>
    /// Build method that produced the current cores: <c>"cross"</c> or <c>"svd"</c>.
    /// <c>null</c> before <see cref="Build"/> is called.
    /// </summary>
    public string? Method { get; private set; }

    // Overrides GetConstructorType() when set explicitly (e.g. "clone"). null means fall back to Method.
    private string? _constructorType;

    /// <summary>Number of input dimensions.</summary>
    public int NumDimensions => _numDimensions;

    /// <summary>Bounds [lo, hi] for each dimension, in the caller's order.</summary>
    public double[][] Domain => CloneDomain(ToCallerOrder(_domain));

    /// <summary>Number of Chebyshev nodes per dimension, in the caller's order.</summary>
    public int[] NNodes => ToCallerOrder(_nNodes);

    /// <summary>Largest derivative order per dimension that the evaluation methods accept.</summary>
    public int MaxDerivativeOrder { get; }

    /// <summary>Whether <see cref="Build"/>, <see cref="Load"/> or another factory gave the model its cores.</summary>
    public bool Built { get; private set; }

    /// <summary>Free text about the model. It is saved, cloned and shown by <see cref="ToString"/>.</summary>
    public string? Descriptor { get; set; }

    /// <summary>Maximum TT rank.</summary>
    public int MaxRank => _maxRank;

    /// <summary>Total number of function evaluations used during build.</summary>
    public int TotalBuildEvals => _totalBuildEvals;

    /// <summary>
    /// TT ranks [1, r_1, r_2, ..., r_{d-1}, 1]. Only available after <see cref="Build"/>.
    /// </summary>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    public int[] TtRanks
    {
        get
        {
            CheckBuilt();
            return (int[])_ttRanks!.Clone();
        }
    }

    /// <summary>
    /// Ratio of full tensor elements to TT storage elements.
    /// </summary>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    public double CompressionRatio
    {
        get
        {
            CheckBuilt();
            double fullSize = FullGridSizeAsDouble();
            int ttSize = 0;
            for (int i = 0; i < _coeffCores!.Length; i++) ttSize += _coeffCores[i].Size;
            return fullSize / ttSize;
        }
    }

    /// <summary>
    /// Create a new ChebyshevTT interpolant.
    /// </summary>
    /// <param name="function">Function to approximate. Signature: f(point) -> double.</param>
    /// <param name="domain">Bounds [lo, hi] for each dimension.</param>
    /// <param name="nNodes">Number of Chebyshev nodes per dimension.</param>
    /// <param name="maxRank">Maximum positive TT rank. Default is 10.</param>
    /// <param name="tolerance">Finite positive convergence tolerance for TT-Cross. Default is 1e-6.</param>
    /// <param name="maxSweeps">Maximum positive number of TT-Cross sweeps. Default is 10.</param>
    /// <param name="maxDerivativeOrder">Maximum derivative order to support. Default is 2.</param>
    /// <param name="progress">Optional TT-Cross progress reporter; receives the
    /// cumulative sweep count after each completed sweep.</param>
    public ChebyshevTT(
        Func<double[], double> function,
        double[][] domain,
        int[] nNodes,
        int maxRank = 10,
        double tolerance = 1e-6,
        int maxSweeps = 10,
        int maxDerivativeOrder = 2,
        IProgress<int>? progress = null)
        : this(new SampledFunction(function), domain, nNodes, maxRank, tolerance, maxSweeps, maxDerivativeOrder, progress)
    {
    }

    /// <summary>
    /// Create a new ChebyshevTT interpolant from a function that takes many points per call.
    /// The function gets a matrix with one point per row and returns one value per row.
    /// </summary>
    /// <inheritdoc cref="ChebyshevTT(Func{double[], double}, double[][], int[], int, double, int, int, IProgress{int})" path="/param[@name!='function']"/>
    public ChebyshevTT(
        Func<double[,], double[]> function,
        double[][] domain,
        int[] nNodes,
        int maxRank = 10,
        double tolerance = 1e-6,
        int maxSweeps = 10,
        int maxDerivativeOrder = 2,
        IProgress<int>? progress = null)
        : this(new SampledFunction(function), domain, nNodes, maxRank, tolerance, maxSweeps, maxDerivativeOrder, progress)
    {
    }

    private ChebyshevTT(
        SampledFunction source,
        double[][] domain,
        int[] nNodes,
        int maxRank,
        double tolerance,
        int maxSweeps,
        int maxDerivativeOrder,
        IProgress<int>? progress)
    {
        ValidateFixedGridArguments(domain, nNodes);
        ValidatePositiveRank(maxRank, nameof(maxRank));
        ValidatePositiveFiniteTolerance(tolerance, nameof(tolerance));
        ValidatePositiveInteger(maxSweeps, nameof(maxSweeps));
        ArgumentOutOfRangeException.ThrowIfNegative(maxDerivativeOrder);

        _function = source;
        _numDimensions = domain.Length;
        _domain = CloneDomain(domain);
        _nNodes = (int[])nNodes.Clone();
        _maxRank = maxRank;
        _tolerance = tolerance;
        _maxSweeps = maxSweeps;
        MaxDerivativeOrder = maxDerivativeOrder;
        _progress = progress;
        _dimOrder = Enumerable.Range(0, domain.Length).ToArray();
    }

    // Private constructor for deserialization
    private ChebyshevTT(
        double[][] domain,
        int[] nNodes,
        int maxRank,
        double tolerance,
        int maxSweeps,
        TensorTrainKernel.TtCore[] coeffCores,
        int[] ttRanks,
        double buildTime,
        int totalBuildEvals,
        int maxDerivativeOrder = 2,
        bool built = true)
    {
        _function = null;
        _numDimensions = domain.Length;
        _domain = domain;
        _nNodes = nNodes;
        _maxRank = maxRank;
        _tolerance = tolerance;
        _maxSweeps = maxSweeps;
        _coeffCores = built ? coeffCores : null;
        _ttRanks = built ? ttRanks : null;
        _buildTime = buildTime;
        _totalBuildEvals = totalBuildEvals;
        MaxDerivativeOrder = maxDerivativeOrder;
        Built = built;
        _dimOrder = Enumerable.Range(0, domain.Length).ToArray();
    }

    private static void ValidateFixedGridArguments(double[][] domain, int[] nNodes)
    {
        ArgumentNullException.ThrowIfNull(domain);
        ArgumentNullException.ThrowIfNull(nNodes);

        if (domain.Length == 0)
            throw new ArgumentException("domain must have at least one dimension", nameof(domain));
        if (nNodes.Length != domain.Length)
            throw new ArgumentException(
                $"nNodes has {nNodes.Length} entries but domain has {domain.Length}", nameof(nNodes));

        for (int d = 0; d < domain.Length; d++)
        {
            if (domain[d] is null)
                throw new ArgumentException($"domain[{d}] must not be null.", nameof(domain));
            if (domain[d].Length != 2)
                throw new ArgumentException($"domain[{d}] must contain exactly two bounds [lo, hi].", nameof(domain));

            double lo = domain[d][0];
            double hi = domain[d][1];
            if (!double.IsFinite(lo) || !double.IsFinite(hi) || lo >= hi)
                throw new ArgumentException(
                    $"domain[{d}] must contain finite bounds with lo < hi; got [{lo}, {hi}].",
                    nameof(domain));

            if (nNodes[d] <= 0)
                throw new ArgumentException($"nNodes[{d}] must be positive; got {nNodes[d]}.", nameof(nNodes));
        }
    }

    private static double[][] CloneDomain(double[][] domain)
    {
        return domain.Select(d => (double[])d.Clone()).ToArray();
    }

    // ------------------------------------------------------------------
    // Build
    // ------------------------------------------------------------------

    /// <summary>
    /// Build TT approximation and convert to Chebyshev coefficient cores.
    /// </summary>
    /// <param name="seed">Random seed for TT-Cross. The default, 0, makes builds repeatable. Null starts at random. Ignored for method="svd".</param>
    /// <param name="method">"cross" (default) or "svd".</param>
    /// <param name="checkPoints">
    /// Points inside the domain where something happens that a few random samples can miss, such as
    /// a narrow peak. TT-Cross must fit the grid node nearest to each one. The finished model is then
    /// compared with the function at the points themselves. <see cref="BuildWarning"/> is set if the
    /// error there is larger than the tolerance times the root mean square of the model on its grid.
    /// </param>
    /// <exception cref="ArgumentException">If method is not "cross" or "svd", if a check point is not inside the domain, or if the function returns NaN or Infinity at a sampled point.</exception>
    /// <exception cref="InvalidOperationException">If this TT was loaded or created from values without the original function.</exception>
    public void Build(int? seed = 0, string method = "cross", double[][]? checkPoints = null)
    {
        if (method != "cross" && method != "svd")
            throw new ArgumentException($"method must be 'cross' or 'svd', got '{method}'");
        var function = GetRequiredFunction(nameof(Build));
        checkPoints ??= [];
        EvaluationArguments.ValidatePointsInDomain(checkPoints, _numDimensions, ToCallerOrder(_domain), nameof(checkPoints));
        string? warning = null;
        CrossDiagnostics? diagnostics = null;

        var sw = Stopwatch.StartNew();
        double[] checkValues = function.Evaluate(checkPoints, null);

        // Step 1: Generate Chebyshev Type I nodes per dimension
        double[][] grids = new double[_numDimensions][];
        for (int d = 0; d < _numDimensions; d++)
            grids[d] = BarycentricKernel.MakeNodesForDim(_domain[d][0], _domain[d][1], _nNodes[d]);

        // Step 2: Build value cores
        TensorTrainKernel.TtCore[] valueCores;
        int nEvals;

        // Cores are in storage order, and the function takes the caller's order.
        // Each row is reordered in place, because the kernel does not read its points again.
        double[] Sample(double[,] points)
        {
            var stored = new double[_numDimensions];
            for (int row = 0; row < points.GetLength(0); row++)
            {
                for (int k = 0; k < stored.Length; k++) stored[k] = points[row, k];
                for (int k = 0; k < stored.Length; k++) points[row, _dimOrder[k]] = stored[k];
            }
            return function.Evaluate(points, null);
        }

        if (method == "cross")
        {
            int[][] checkNodes = Array.ConvertAll(checkPoints, point =>
                ToStorageOrder(point).Zip(grids, NearestNode).ToArray());
            (valueCores, nEvals, diagnostics) = TensorTrainKernel.TtCross(
                Sample, grids, _maxRank, _tolerance, _maxSweeps, seed, _progress, checkNodes);
            if (diagnostics.StopReason != "tolerance")
                warning = $"TT-Cross stopped ({diagnostics.StopReason}) without meeting tolerance {_tolerance:e2}.";
        }
        else
        {
            (valueCores, nEvals, bool capped) = TensorTrainKernel.TtSvd(
                Sample, grids, _maxRank, _tolerance);
            if (capped) warning = CapWarning("TT-SVD", _maxRank, _tolerance);
        }

        // Step 3: Convert value cores to coefficient cores via DCT-II
        var coeffCores = TensorTrainKernel.ValueToCoeffCores(valueCores);

        // Step 4: Extract TT ranks
        var ttRanks = new int[_numDimensions + 1];
        ttRanks[0] = 1;
        for (int i = 0; i < _numDimensions; i++)
            ttRanks[i + 1] = coeffCores[i].RRight;

        _coeffCores = coeffCores;
        _ttRanks = ttRanks;
        _totalBuildEvals = checked(nEvals + checkPoints.Length);
        Method = method;
        CrossDiagnostics = diagnostics;
        _cachedErrorEstimate = null;
        Built = true;
        BuildWarning = warning ?? CheckPointWarning(checkPoints, checkValues, valueCores);

        sw.Stop();
        _buildTime = sw.Elapsed.TotalSeconds;
    }

    private static int NearestNode(double x, double[] grid) =>
        Enumerable.Range(0, grid.Length).MinBy(i => Math.Abs(grid[i] - x));

    /// <summary>A good average over the nodes can hide one bad node, and says nothing between them.</summary>
    private string? CheckPointWarning(double[][] points, double[] expected, TensorTrainKernel.TtCore[] valueCores)
    {
        if (points.Length == 0) return null;
        var (error, worst) = EvalBatch(points)
            .Select((value, i) => (Error: Math.Abs(value - expected[i]), Index: i)).MaxBy(check => check.Error);
        if (error <= _tolerance * TensorTrainKernel.RootMeanSquare(valueCores)) return null;
        return $"The model meets tolerance {_tolerance:e2} on average over its nodes but is off by {error:e2} " +
            $"at check point {SampledFunction.Describe(points[worst])}. Use more nodes or a smaller tolerance.";
    }

    private double FullGridSizeAsDouble()
    {
        double total = 1.0;
        for (int i = 0; i < _numDimensions; i++) total *= _nNodes[i];
        return total;
    }

    private int FullGridSizeAsIntForMaterialization(string caller)
    {
        long total = TensorShape.ProductAtMost(_nNodes, int.MaxValue);
        if (total > int.MaxValue)
        {
            throw new OverflowException(
                $"{caller} requires materializing the full Chebyshev grid, but the grid is too large. " +
                "Use sparse TT evaluation for high-dimensional tensors.");
        }
        return (int)total;
    }

    private SampledFunction GetRequiredFunction(string caller)
    {
        if (_function == null)
        {
            throw new InvalidOperationException(
                $"{caller} requires Function to be callable; this TT was loaded or created from values without the original function.");
        }
        return _function;
    }

    private void CheckBuilt()
    {
        if (!Built)
            throw new InvalidOperationException("Call Build() before using this method.");
    }

    private static void ValidatePositiveRank(int maxRank, string paramName)
    {
        if (maxRank <= 0)
            throw new ArgumentOutOfRangeException(paramName, maxRank, $"{paramName} must be positive.");
    }

    private static void ValidatePositiveInteger(int value, string paramName)
    {
        if (value <= 0)
            throw new ArgumentOutOfRangeException(paramName, value, $"{paramName} must be positive.");
    }

    private static void ValidatePositiveFiniteTolerance(double tolerance, string paramName)
    {
        if (!double.IsFinite(tolerance) || tolerance <= 0.0)
            throw new ArgumentOutOfRangeException(
                paramName,
                tolerance,
                $"{paramName} must be finite and positive.");
    }

    private static void ValidateNonNegativeFiniteTolerance(double tolerance, string paramName)
    {
        if (!double.IsFinite(tolerance) || tolerance < 0.0)
            throw new ArgumentOutOfRangeException(
                paramName,
                tolerance,
                $"{paramName} must be finite and non-negative.");
    }

    /// <summary>Returns true if _dimOrder is the identity permutation [0, 1, ..., d-1].</summary>
    private bool IsIdentityDimOrder()
    {
        for (int i = 0; i < _dimOrder.Length; i++)
            if (_dimOrder[i] != i) return false;
        return true;
    }

    // The public members use the caller's dimensions; the cores, _domain and _nNodes use storage order.
    private T[] ToStorageOrder<T>(T[] items) => Array.ConvertAll(_dimOrder, dim => items[dim]);

    private T[] ToCallerOrder<T>(T[] items)
    {
        var result = new T[items.Length];
        for (int k = 0; k < items.Length; k++)
            result[_dimOrder[k]] = items[k];
        return result;
    }

    // ------------------------------------------------------------------
    // Eval
    // ------------------------------------------------------------------

    /// <summary>
    /// Evaluate at a single point via TT inner product with Chebyshev polynomial basis.
    /// Cost: O(d * n * r^2) per point.
    /// </summary>
    /// <param name="point">Query point inside the declared domain, one coordinate per dimension.</param>
    /// <returns>Interpolated value.</returns>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    public double Eval(double[] point)
    {
        CheckPoint(point);
        return EvalCore([point], [new int[_numDimensions]])[0][0];
    }

    /// <summary>
    /// Evaluate a value or a derivative at a single point.
    /// </summary>
    /// <param name="point">Query point inside the declared domain, one coordinate per dimension.</param>
    /// <param name="derivativeOrder">Derivative order per dimension, from 0 to <see cref="MaxDerivativeOrder"/>.</param>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    public double Eval(double[] point, int[] derivativeOrder)
    {
        CheckPoint(point);
        EvaluationArguments.ValidateDerivativeOrder(
            derivativeOrder, _numDimensions, maxDerivativeOrder: MaxDerivativeOrder);
        return EvalCore([point], [derivativeOrder])[0][0];
    }

    private void CheckPoint(double[] point)
    {
        CheckBuilt();
        EvaluationArguments.ValidatePointInDomain(point, _numDimensions, ToCallerOrder(_domain));
    }

    /// <summary>
    /// Every order at every point, one row per point. An order differentiates some cores. The
    /// cores before the first and after the last of them give the same product for every order,
    /// so each of those products is computed once per point.
    /// </summary>
    private double[][] EvalCore(double[][] points, int[][] derivativeOrders)
    {
        var results = new double[points.Length][];
        int last = _numDimensions - 1;
        // Plain loops: this setup runs on every Eval, and small trains take a tenth of a microsecond.
        int[][] orders = Array.ConvertAll(derivativeOrders, ToStorageOrder);
        var spans = new (int First, int Last)[orders.Length];
        var highest = new int[_numDimensions];
        int lastFirst = -1, firstLast = last;
        for (int q = 0; q < orders.Length; q++)
        {
            int first = last, final = -1;
            for (int k = 0; k <= last; k++)
            {
                if (orders[q][k] == 0) continue;
                first = Math.Min(first, k);
                final = k;
                highest[k] = Math.Max(highest[k], orders[q][k]);
            }
            // A value differentiates nothing, so it can end at the last core.
            if (final < 0) final = last;
            spans[q] = (first, final);
            lastFirst = Math.Max(lastFirst, first);
            firstLast = Math.Min(firstLast, final);
        }

        for (int p = 0; p < points.Length; p++)
        {
            double[] point = ToStorageOrder(points[p]);

            // bases[k][m] is derivative m of the polynomials of core k.
            var bases = new double[_numDimensions][][];
            for (int k = 0; k <= last; k++)
            {
                double a = _domain[k][0], b = _domain[k][1];
                double scaled = 2.0 * (point[k] - a) / (b - a) - 1.0;
                bases[k] = new double[highest[k] + 1][];
                bases[k][0] = ChebyshevPolynomials(scaled, _nNodes[k]);
                for (int m = 1; m <= highest[k]; m++)
                    bases[k][m] = DifferentiateBasis(bases[k][m - 1], scaled, m);
            }

            // right[k] is the product of all cores after core k.
            var right = new double[_numDimensions][];
            right[last] = [1.0];
            for (int k = last; k > firstLast; k--)
                right[k - 1] = TimesRight(_coeffCores![k], bases[k][0], right[k]);

            results[p] = new double[orders.Length];
            double[] left = [1.0];
            for (int k = 0; k <= lastFirst; k++)
            {
                // Row j belongs to polynomial j of core k.
                double[] open = TimesMatrix(left, _coeffCores![k].Data);
                for (int q = 0; q < orders.Length; q++)
                {
                    if (spans[q].First != k) continue;
                    double[] row = TimesMatrix(bases[k][orders[q][k]], open);
                    for (int i = k + 1; i <= spans[q].Last; i++)
                        row = TimesMatrix(bases[i][orders[q][i]], TimesMatrix(row, _coeffCores[i].Data));
                    results[p][q] = ChainRule(TensorPrimitives.Dot<double>(row, right[spans[q].Last]), orders[q]);
                }
                if (k < lastFirst) left = TimesMatrix(bases[k][0], open);
            }
        }
        return results;
    }

    /// <summary>Row vector times a row-major matrix.</summary>
    private static double[] TimesMatrix(double[] vector, double[] matrix)
    {
        int columns = matrix.Length / vector.Length;
        if (columns == 1) return [TensorPrimitives.Dot<double>(vector, matrix)];
        var result = new double[columns];
        for (int i = 0; i < vector.Length; i++)
            TensorPrimitives.MultiplyAdd(matrix.AsSpan(i * columns, columns), vector[i], result, result);
        return result;
    }

    /// <summary>Contract a core with its polynomials and with the product of the cores after it.</summary>
    private static double[] TimesRight(TensorTrainKernel.TtCore core, double[] basis, double[] right)
    {
        int size = core.Data.Length / core.RLeft;
        var weights = new double[size];
        for (int j = 0; j < basis.Length; j++)
            TensorPrimitives.Multiply(right, basis[j], weights.AsSpan(j * right.Length));
        var result = new double[core.RLeft];
        for (int i = 0; i < result.Length; i++)
            result[i] = TensorPrimitives.Dot(core.Data.AsSpan(i * size, size), weights);
        return result;
    }

    /// <summary>
    /// Scale a derivative on [-1, 1] to the domain, one factor at a time: a power of
    /// 2 / (b - a) can overflow when the derivative itself does not.
    /// </summary>
    private double ChainRule(double value, int[] order)
    {
        for (int d = 0; d < _numDimensions; d++)
            for (int m = 0; m < order[d]; m++)
                value *= 2.0 / (_domain[d][1] - _domain[d][0]);
        return value;
    }

    /// <summary>
    /// Evaluate a value or a derivative at many points.
    /// </summary>
    /// <param name="points">Query points inside the declared domain, one coordinate per dimension.</param>
    /// <param name="derivativeOrder">Derivative order per dimension, 0 for none. Null gives the values.</param>
    /// <returns>One result per point.</returns>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    public double[] EvalBatch(double[][] points, int[]? derivativeOrder = null)
    {
        CheckBuilt();
        EvaluationArguments.ValidatePointsInDomain(points, _numDimensions, ToCallerOrder(_domain));
        derivativeOrder ??= new int[_numDimensions];
        EvaluationArguments.ValidateDerivativeOrder(
            derivativeOrder, _numDimensions, maxDerivativeOrder: MaxDerivativeOrder);
        return Array.ConvertAll(EvalCore(points, [derivativeOrder]), row => row[0]);
    }

    /// <summary>
    /// Evaluate several derivatives at many points. The orders share the work on the cores they
    /// do not differentiate, so one call is faster than one call per order.
    /// </summary>
    /// <param name="points">Query points inside the declared domain, one coordinate per dimension.</param>
    /// <param name="derivativeOrders">One derivative order per dimension in each inner array,
    /// from 0 to <see cref="MaxDerivativeOrder"/>.</param>
    /// <returns>One row per point, with one result per derivative order.</returns>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    /// <exception cref="ArgumentException">If a point or a derivative-order row has the wrong length.</exception>
    /// <exception cref="ArgumentOutOfRangeException">If a point coordinate is outside the declared domain or a derivative order exceeds <see cref="MaxDerivativeOrder"/>.</exception>
    public double[][] EvalBatch(double[][] points, int[][] derivativeOrders)
    {
        CheckBuilt();
        EvaluationArguments.ValidatePointsInDomain(points, _numDimensions, ToCallerOrder(_domain));
        EvaluationArguments.ValidateDerivativeOrders(
            derivativeOrders, _numDimensions, maxDerivativeOrder: MaxDerivativeOrder);
        return EvalCore(points, derivativeOrders);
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

    // ------------------------------------------------------------------
    // EvalMulti — derivatives of the interpolant
    // ------------------------------------------------------------------

    /// <summary>
    /// Evaluate the interpolant and its derivatives at a single point.
    /// </summary>
    /// <param name="point">Evaluation point inside the declared domain.</param>
    /// <param name="derivativeOrders">One derivative order per dimension in each inner array,
    /// from 0 to <see cref="MaxDerivativeOrder"/>.</param>
    /// <returns>One result per derivative order specification.</returns>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    /// <exception cref="ArgumentException">If <paramref name="point"/> or a derivative-order row has the wrong length.</exception>
    /// <exception cref="ArgumentOutOfRangeException">If a point coordinate is outside the declared domain or a derivative order exceeds <see cref="MaxDerivativeOrder"/>.</exception>
    /// <remarks>
    /// Derivatives differentiate the Chebyshev basis exactly, including at the domain
    /// endpoints. The orders share the work on the cores they do not differentiate.
    /// </remarks>
    public double[] EvalMulti(double[] point, int[][] derivativeOrders)
    {
        CheckPoint(point);
        EvaluationArguments.ValidateDerivativeOrders(
            derivativeOrders, _numDimensions, maxDerivativeOrder: MaxDerivativeOrder);
        return EvalCore([point], derivativeOrders)[0];
    }

    // ------------------------------------------------------------------
    // Error estimation
    // ------------------------------------------------------------------

    /// <summary>
    /// Estimate interpolation error from Chebyshev coefficient cores. For each dimension,
    /// takes the root sum of squares of every coefficient of the full tensor at the last
    /// index of that dimension, or at the one before it if larger, and sums the results.
    /// The constant term is not counted.
    /// </summary>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    public double ErrorEstimate()
    {
        CheckBuilt();

        if (_cachedErrorEstimate.HasValue)
            return _cachedErrorEstimate.Value;

        // With every other core orthogonal, one core's slices hold the norms of the full tensor's slices.
        var cores = (Internal.TensorTrainKernel.TtCore[])_coeffCores!.Clone();
        Internal.TensorTrainKernel.OrthRightSweep(cores, 0);
        double totalError = 0.0;
        for (int d = 0; d < _numDimensions; d++)
        {
            if (d > 0)
                (cores[d - 1], cores[d]) = Internal.TensorTrainKernel.OrthLeftCore(cores[d - 1], cores[d]);

            var core = cores[d];
            double largest = 0;
            for (int node = ChebyshevApproximation.TailStart(core.NNodes); node < core.NNodes; node++)
            {
                double norm = 0;
                for (int i = 0; i < core.RLeft; i++)
                    for (int k = 0; k < core.RRight; k++)
                        norm = double.Hypot(norm, core[i, node, k]);
                largest = Math.Max(largest, norm);
            }
            totalError += largest;
        }

        _cachedErrorEstimate = totalError;
        return totalError;
    }

    // ------------------------------------------------------------------
    // Integration
    // ------------------------------------------------------------------

    /// <summary>Integrate over every dimension.</summary>
    /// <returns>The integral over the whole domain.</returns>
    public double Integrate() => IntegrateAll(Calculus.AllRanges(_numDimensions));

    /// <summary>Integrate over a box inside the domain.</summary>
    /// <param name="bounds">One pair per dimension, in dimension order.</param>
    public double Integrate((double lo, double hi)[] bounds) =>
        IntegrateAll(Calculus.AllRanges(bounds, ToCallerOrder(_domain)));

    /// <summary>Integrate out some dimensions over their whole domain.</summary>
    /// <param name="dims">Dimensions to integrate out. At least one dimension must stay.</param>
    /// <returns>A tensor train over the remaining dimensions.</returns>
    public ChebyshevTT IntegrateOut(params int[] dims) =>
        IntegrateOut(Calculus.SomeRanges(dims, _numDimensions));

    /// <summary>Integrate out some dimensions, each over a range inside its domain.</summary>
    /// <param name="dims">Dimension and bounds of every integral. At least one dimension must stay.</param>
    /// <returns>A tensor train over the remaining dimensions.</returns>
    public ChebyshevTT IntegrateOut(params (int dim, double lo, double hi)[] dims) =>
        IntegrateOut(Calculus.SomeRanges(dims, ToCallerOrder(_domain)));

    /// <summary>Quadrature weights by storage position. The ranges use the caller's dimensions.</summary>
    private SortedDictionary<int, double[]> StorageWeights(SortedDictionary<int, (double Lo, double Hi)?> ranges)
    {
        CheckBuilt();
        var weights = new SortedDictionary<int, double[]>();
        foreach (var (dim, range) in ranges)
        {
            int k = Array.IndexOf(_dimOrder, dim);
            weights[k] = Calculus.IntegrationWeights(_nNodes[k], _domain[k], range);
        }
        return weights;
    }

    private double IntegrateAll(SortedDictionary<int, (double Lo, double Hi)?> ranges)
    {
        double[,]? result = null;
        foreach (var (k, w) in StorageWeights(ranges))
        {
            var M = Calculus.IntegrateTtAlongDim(TensorTrainKernel.CoeffCoreToValueCore(_coeffCores![k]), w);
            result = result is null ? M : MatMul(result, M);
        }
        return result![0, 0];
    }

    private ChebyshevTT IntegrateOut(SortedDictionary<int, (double Lo, double Hi)?> ranges)
    {
        var weights = StorageWeights(ranges);
        if (weights.Count == 0)
            return Clone();

        // Highest position first, so that the lower positions stay valid.
        var newCores = _coeffCores!;
        foreach (var (k, w) in weights.Reverse())
            newCores = TensorTrainExtrude.ContractCore(newCores, k, w);

        return WithoutPositions(weights.Keys, newCores);
    }

    /// <summary>The model that remains when <paramref name="cores"/> lack the given storage positions.</summary>
    private ChebyshevTT WithoutPositions(ICollection<int> removed, TensorTrainKernel.TtCore[] cores)
    {
        int[] kept = Enumerable.Range(0, _numDimensions).Where(k => !removed.Contains(k)).ToArray();
        int[] keptDims = kept.Select(k => _dimOrder[k]).ToArray();
        var result = BuildResultFromCores(
            cores, kept.Select(k => (double[])_domain[k].Clone()).ToArray(), kept.Select(k => _nNodes[k]).ToArray());
        result._dimOrder = keptDims.Select(d => keptDims.Count(other => other < d)).ToArray();
        return result;
    }

    /// <summary>
    /// Plain (m, k) x (k, n) -> (m, n) matrix multiply for the Integrate path.
    /// </summary>
    private static double[,] MatMul(double[,] a, double[,] b)
    {
        int m = a.GetLength(0);
        int k = a.GetLength(1);
        int kB = b.GetLength(0);
        int n = b.GetLength(1);
        if (k != kB)
            throw new ArgumentException(
                $"MatMul shape mismatch: ({m}, {k}) x ({kB}, {n})");
        var result = new double[m, n];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
            {
                double s = 0;
                for (int l = 0; l < k; l++) s += a[i, l] * b[l, j];
                result[i, j] = s;
            }
        return result;
    }

    // ------------------------------------------------------------------
    // Roots / Minimize / Maximize
    // ------------------------------------------------------------------

    /// <summary>
    /// Build a 1-D ChebyshevApproximation from this 1-D TT. Uses ToDense() to
    /// extract the values vector (which already applies the inverse permutation
    /// so values are in user frame), then constructs a ChebyshevApproximation
    /// via FromValues.
    /// </summary>
    /// <remarks>
    /// Precondition: this TT must be 1-D. Call Slice() to reduce a multi-D
    /// TT to 1-D before calling this helper.
    /// </remarks>
    private ChebyshevApproximation To1DChebyshev()
    {
        if (_numDimensions != 1)
            throw new InvalidOperationException(
                $"To1DChebyshev requires a 1-D TT, got {_numDimensions}-D");

        double[] values = ToDense();
        double a = _domain[0][0];
        double b = _domain[0][1];
        return ChebyshevApproximation.FromValues(
            values,
            domain: new[] { new[] { a, b } },
            nNodes: new[] { _nNodes[0] });
    }

    /// <summary>
    /// Find the real roots of the TT-approximated function along a specified dimension.
    /// Reduces to a 1-D problem by slicing all other dimensions to their fixed
    /// values, then delegates to <see cref="ChebyshevApproximation.Roots"/>.
    /// </summary>
    /// <param name="dim">User-frame dimension. For 1-D TTs, defaults to 0.</param>
    /// <param name="fixedDims">For multi-D, <c>{dim_index: value}</c> for all
    /// user-frame dims except <paramref name="dim"/>. Validated against
    /// user-frame domain.</param>
    /// <returns>Sorted real root locations in the physical domain. Empty if no roots.</returns>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    /// <exception cref="ArgumentException">If validation fails.</exception>
    /// <remarks>
    /// Under non-identity <see cref="DimOrder"/>, dim and fixedDims keys translate
    /// to storage frame transparently inside <see cref="Slice"/> and
    /// <see cref="ToDense"/>.
    /// </remarks>
    public double[] Roots(int? dim = null, Dictionary<int, double>? fixedDims = null)
    {
        CheckBuilt();

        var (_, sliceParams) =
            Internal.Calculus.ValidateCalculusArgs(_numDimensions, dim, fixedDims, ToCallerOrder(_domain));

        return Slice(sliceParams).To1DChebyshev().Roots();
    }

    /// <summary>
    /// Find the minimum value of the TT along a user-frame dimension.
    /// </summary>
    /// <param name="dim">User-frame dimension. For 1-D TTs, defaults to 0.</param>
    /// <param name="fixedDims">For multi-D, <c>{dim_index: value}</c> for all
    /// user-frame dims except <paramref name="dim"/>. Validated against
    /// user-frame domain.</param>
    /// <returns>Tuple of (minimum value, location where minimum is achieved).</returns>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    /// <exception cref="ArgumentException">If validation fails.</exception>
    public (double value, double location) Minimize(int? dim = null, Dictionary<int, double>? fixedDims = null)
    {
        CheckBuilt();

        var (_, sliceParams) =
            Internal.Calculus.ValidateCalculusArgs(_numDimensions, dim, fixedDims, ToCallerOrder(_domain));

        return Slice(sliceParams).To1DChebyshev().Minimize();
    }

    /// <summary>
    /// Find the maximum value of the TT along a user-frame dimension.
    /// </summary>
    /// <param name="dim">User-frame dimension. For 1-D TTs, defaults to 0.</param>
    /// <param name="fixedDims">For multi-D, <c>{dim_index: value}</c> for all
    /// user-frame dims except <paramref name="dim"/>. Validated against
    /// user-frame domain.</param>
    /// <returns>Tuple of (maximum value, location where maximum is achieved).</returns>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    /// <exception cref="ArgumentException">If validation fails.</exception>
    public (double value, double location) Maximize(int? dim = null, Dictionary<int, double>? fixedDims = null)
    {
        CheckBuilt();

        var (_, sliceParams) =
            Internal.Calculus.ValidateCalculusArgs(_numDimensions, dim, fixedDims, ToCallerOrder(_domain));

        return Slice(sliceParams).To1DChebyshev().Maximize();
    }

    // ------------------------------------------------------------------
    // Canonicalization
    // ------------------------------------------------------------------

    /// <summary>
    /// Left-orthogonalize cores [0..position-1] in place by absorbing each
    /// core's R factor into the next core's left bond. The represented tensor
    /// is unchanged.
    /// </summary>
    /// <param name="position">Pivot index, must be in [1, NumDimensions - 1].</param>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    /// <exception cref="ArgumentOutOfRangeException">If position is outside [1, NumDimensions - 1].</exception>
    public void OrthLeft(int position)
    {
        CheckBuilt();
        if (position < 1 || position >= _numDimensions)
            throw new ArgumentOutOfRangeException(nameof(position),
                $"position must be in [1, {_numDimensions - 1}] for OrthLeft, got {position}");
        TensorTrainKernel.OrthLeftSweep(_coeffCores!, position);
        _cachedErrorEstimate = null;
        // TT ranks may change (QR reduces rank to min(rL*n, rR)); refresh.
        for (int i = 0; i < _numDimensions; i++)
            _ttRanks![i + 1] = _coeffCores![i].RRight;
    }

    /// <summary>
    /// Right-orthogonalize cores [position+1..NumDimensions-1] in place by
    /// absorbing each core's L factor into the previous core's right bond.
    /// The represented tensor is unchanged.
    /// </summary>
    /// <param name="position">Pivot index, must be in [0, NumDimensions - 2].</param>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    /// <exception cref="ArgumentOutOfRangeException">If position is outside [0, NumDimensions - 2].</exception>
    public void OrthRight(int position)
    {
        CheckBuilt();
        if (position < 0 || position >= _numDimensions - 1)
            throw new ArgumentOutOfRangeException(nameof(position),
                $"position must be in [0, {_numDimensions - 2}] for OrthRight, got {position}");
        TensorTrainKernel.OrthRightSweep(_coeffCores!, position);
        _cachedErrorEstimate = null;
        for (int i = 0; i < _numDimensions; i++)
            _ttRanks![i + 1] = _coeffCores![i].RRight;
    }

    /// <summary>
    /// Frobenius inner product of the Chebyshev coefficient tensors of two TTs.
    /// Both TTs must share the same <see cref="NumDimensions"/>, <see cref="Domain"/>,
    /// <see cref="NNodes"/>, and <see cref="DimOrder"/>.
    /// </summary>
    /// <param name="other">The other TT.</param>
    /// <returns>Σ_{i_1,…,i_d} C_self[i] * C_other[i].</returns>
    /// <exception cref="ArgumentNullException">If <paramref name="other"/> is null.</exception>
    /// <exception cref="InvalidOperationException">If either TT has not been built.</exception>
    /// <exception cref="ArgumentException">If the dimensions, domain, node counts, or dimension orders do not match.</exception>
    public double InnerProduct(ChebyshevTT other)
    {
        if (other is null)
            throw new ArgumentNullException(nameof(other));
        CheckBuilt();
        other.CheckBuilt();
        if (other._numDimensions != _numDimensions)
            throw new ArgumentException(
                $"InnerProduct requires matching numDimensions; got {_numDimensions} vs {other._numDimensions}");
        // Contracting cores of different dimensions does not give the inner product.
        if (!_dimOrder.SequenceEqual(other._dimOrder))
            throw new ArgumentException(
                $"InnerProduct requires matching _dimOrder; " +
                $"got [{string.Join(", ", _dimOrder)}] vs [{string.Join(", ", other._dimOrder)}]. " +
                $"Call other.Reorder(self.DimOrder) first.");
        for (int d = 0; d < _numDimensions; d++)
        {
            if (other._nNodes[d] != _nNodes[d])
                throw new ArgumentException(
                    $"InnerProduct requires matching nNodes; got [{string.Join(", ", NNodes)}] vs [{string.Join(", ", other.NNodes)}]");
            if (!Algebra.SameInterval(_domain[d], other._domain[d]))
                throw new ArgumentException(
                    $"InnerProduct requires matching domain at dim {_dimOrder[d]}; got [{_domain[d][0]}, {_domain[d][1]}] vs [{other._domain[d][0]}, {other._domain[d][1]}]");
        }
        return TensorTrainAlgebra.InnerProductCores(_coeffCores!, other._coeffCores!);
    }

    // ------------------------------------------------------------------
    // Static factories
    // ------------------------------------------------------------------

    /// <summary>
    /// Compute the Chebyshev Type I node positions per dimension scaled to
    /// the user's domain. Static factory matching <see cref="ChebyshevApproximation.Nodes"/>.
    /// </summary>
    /// <param name="domain">Bounds [lo, hi] per dimension.</param>
    /// <param name="nNodes">Number of nodes per dimension.</param>
    /// <returns>(NodesPerDim[d][j], Shape[d]) — node arrays in ascending order.</returns>
    public static (double[][] NodesPerDim, int[] Shape) Nodes(double[][] domain, int[] nNodes)
    {
        ValidateFixedGridArguments(domain, nNodes);

        var nodesPerDim = new double[domain.Length][];
        for (int d = 0; d < domain.Length; d++)
            nodesPerDim[d] = BarycentricKernel.MakeNodesForDim(domain[d][0], domain[d][1], nNodes[d]);
        return (nodesPerDim, (int[])nNodes.Clone());
    }

    /// <summary>
    /// Build a TT directly from a precomputed dense tensor (skips function evaluation).
    /// Uses TT-SVD for compression. The resulting TT cannot be rebuilt
    /// because no callable source function is attached.
    /// </summary>
    /// <param name="tensorValues">Flat row-major dense tensor of length Π nNodes.</param>
    /// <param name="domain">Bounds [lo, hi] per dimension.</param>
    /// <param name="nNodes">Number of nodes per dimension.</param>
    /// <param name="maxRank">Maximum positive TT rank (default: the largest node count, but at least 10).</param>
    /// <param name="tolerance">Finite non-negative SVD truncation tolerance (default 1e-6).</param>
    /// <exception cref="ArgumentException">If tensorValues length doesn't match Π nNodes, or contains NaN/Infinity.</exception>
    public static ChebyshevTT FromValues(
        double[] tensorValues,
        double[][] domain,
        int[] nNodes,
        int? maxRank = null,
        double tolerance = 1e-6)
    {
        ArgumentNullException.ThrowIfNull(tensorValues);
        ValidateFixedGridArguments(domain, nNodes);
        int cap = maxRank ?? Math.Max(10, nNodes.Max());
        ValidatePositiveRank(cap, nameof(maxRank));
        ValidateNonNegativeFiniteTolerance(tolerance, nameof(tolerance));
        long expected = TensorShape.CheckedProduct(nNodes, nameof(FromValues));
        if (tensorValues.LongLength != expected)
            throw new ArgumentException(
                $"tensorValues has shape mismatch: length {tensorValues.LongLength} but expected Π nNodes = {expected}");
        for (int i = 0; i < tensorValues.Length; i++)
            if (!double.IsFinite(tensorValues[i]))
                throw new ArgumentException($"tensorValues[{i}] is NaN or Infinity (must be finite)");

        var (valueCores, capped) = TensorTrainExtrude.FromValuesTtSvd(tensorValues, nNodes, cap, tolerance);
        var coeffCores = TensorTrainKernel.ValueToCoeffCores(valueCores);

        var ttRanks = new int[domain.Length + 1];
        ttRanks[0] = 1;
        for (int i = 0; i < domain.Length; i++) ttRanks[i + 1] = coeffCores[i].RRight;

        var tt = new ChebyshevTT(
            domain: CloneDomain(domain),
            nNodes: (int[])nNodes.Clone(),
            maxRank: cap,
            tolerance: tolerance,
            maxSweeps: 0,
            coeffCores: coeffCores,
            ttRanks: ttRanks,
            buildTime: 0.0,
            totalBuildEvals: 0);
        tt.Method = "svd";
        if (capped) tt.BuildWarning = CapWarning("TT-SVD", cap, tolerance);
        return tt;
    }

    private static string CapWarning(string step, int maxRank, double tolerance) =>
        $"{step} stopped at maxRank={maxRank} without meeting tolerance {tolerance:e2}.";

    /// <summary>
    /// Internal accessor for tests: return (rLeft, nNodes, rRight, flat data) of
    /// core <paramref name="k"/>. Exposes the live data buffer (not a copy).
    /// </summary>
    internal (int RLeft, int NNodes, int RRight, double[] Data) GetCoreShape(int k)
    {
        CheckBuilt();
        var c = _coeffCores![k];
        return (c.RLeft, c.NNodes, c.RRight, c.Data);
    }

    // ------------------------------------------------------------------
    // Materialization, extrusion, slicing
    // ------------------------------------------------------------------

    /// <summary>
    /// Materialize the TT chain into a full row-major dense tensor.
    /// Length is Π NNodes; <c>dense[flat]</c> equals <c>Eval(point_at_grid_idx)</c>
    /// where flat is the row-major index into the grid shape.
    /// Use sparingly: storage is Π NNodes doubles.
    /// </summary>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    /// <exception cref="OverflowException">If the full tensor would be too large to materialize as a managed array.</exception>
    public double[] ToDense()
    {
        CheckBuilt();
        int total = FullGridSizeAsIntForMaterialization(nameof(ToDense));
        long byteSize = TensorShape.CheckedByteSize(total, sizeof(double), nameof(ToDense));
        if (byteSize > int.MaxValue)
            throw new OverflowException(
                $"ToDense would allocate {total} doubles ({byteSize} bytes), exceeding int.MaxValue. " +
                "Use ToDense for low-dimensional inspection only.");

        var dense = TensorTrainExtrude.ToDenseEinsumChain(_coeffCores!, _nNodes);
        if (IsIdentityDimOrder()) return dense;

        // dense has axes in storage order (_nNodes[k] gives size of storage axis k).
        // Transpose into original-dim order: output[flat over orig dims] = dense[flat over storage dims]
        // where storageIdx[k] = origIdx[_dimOrder[k]] (storage pos k holds orig dim _dimOrder[k]).
        int n = _numDimensions;
        // Build origNNodes: size of each original-dim axis.
        var origNNodes = new int[n];
        for (int k = 0; k < n; k++) origNNodes[_dimOrder[k]] = _nNodes[k];

        var result = new double[total];
        var origIdx = new int[n];
        var storageIdx = new int[n];
        for (long flat = 0; flat < total; flat++)
        {
            long rem = flat;
            for (int k = n - 1; k >= 0; k--)
            {
                origIdx[k] = (int)(rem % origNNodes[k]);
                rem /= origNNodes[k];
            }
            for (int k = 0; k < n; k++) storageIdx[k] = origIdx[_dimOrder[k]];
            long storageFlat = 0;
            for (int k = 0; k < n; k++) storageFlat = storageFlat * _nNodes[k] + storageIdx[k];
            result[flat] = dense[storageFlat];
        }
        return result;
    }

    /// <summary>
    /// Add one or more dimensions where the function is constant.
    /// </summary>
    /// <param name="extrudeParams">Index in the result, domain bounds and node count of every new dimension.</param>
    /// <returns>A tensor train with the new dimensions and no source function.</returns>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    /// <exception cref="ArgumentException">If an index is out of range or repeats, bounds are not finite and increasing, or a node count is below 2.</exception>
    public ChebyshevTT Extrude(params (int dimIndex, double[] bounds, int nNodes)[] extrudeParams)
    {
        CheckBuilt();
        var result = Clone();
        foreach (var (dim, bounds, n) in ExtrudeSlice.NormalizeExtrusionParams(extrudeParams, _numDimensions))
            result = result.ExtrudeOne(dim, bounds, n);
        return result;
    }

    private ChebyshevTT ExtrudeOne(int dim, double[] bounds, int n)
    {
        // After a reorder the position of a core says nothing about its dimension, so the end is
        // as good as any place.
        int position = IsIdentityDimOrder() ? dim : _numDimensions;
        var domain = _domain.Select(d => (double[])d.Clone()).ToList();
        var nNodes = _nNodes.ToList();
        var order = _dimOrder.Select(d => d < dim ? d : d + 1).ToList();
        domain.Insert(position, (double[])bounds.Clone());
        nNodes.Insert(position, n);
        order.Insert(position, dim);

        var result = BuildResultFromCores(
            TensorTrainExtrude.ExtrudeCores(_coeffCores!, position, n), domain.ToArray(), nNodes.ToArray());
        result._dimOrder = order.ToArray();
        return result;
    }

    /// <summary>
    /// Fix one or more dimensions at given values.
    /// </summary>
    /// <param name="sliceParams">Dimension index and value of every dimension to fix. At least one dimension must stay.</param>
    /// <returns>A tensor train over the remaining dimensions, with no source function.</returns>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    /// <exception cref="ArgumentException">If an index is out of range or repeats, a value is outside the domain, or no dimension would stay.</exception>
    public ChebyshevTT Slice(params (int dimIndex, double value)[] sliceParams)
    {
        CheckBuilt();
        var result = Clone();
        foreach (var (dim, value) in ExtrudeSlice.NormalizeSlicingParams(sliceParams, ToCallerOrder(_domain)))
            result = result.SliceOne(dim, value);
        return result;
    }

    private ChebyshevTT SliceOne(int dim, double value)
    {
        int k = Array.IndexOf(_dimOrder, dim);
        double[] nodes = BarycentricKernel.MakeNodesForDim(_domain[k][0], _domain[k][1], _nNodes[k]);
        return WithoutPositions([k], TensorTrainExtrude.SliceCores(_coeffCores!, k, value, nodes));
    }

    /// <summary>
    /// Internal helper: assemble a fresh ChebyshevTT from a set of coefficient cores.
    /// Used by Extrude, Slice, and the algebra operators.
    /// </summary>
    internal ChebyshevTT BuildResultFromCores(
        TensorTrainKernel.TtCore[] cores, double[][] newDomain, int[] newNNodes, int? maxRank = null)
    {
        int newD = newNNodes.Length;
        var ttRanks = new int[newD + 1];
        ttRanks[0] = 1;
        for (int i = 0; i < newD; i++) ttRanks[i + 1] = cores[i].RRight;
        var tt = new ChebyshevTT(
            domain: newDomain,
            nNodes: newNNodes,
            maxRank: maxRank ?? _maxRank,
            tolerance: _tolerance,
            maxSweeps: _maxSweeps,
            coeffCores: cores,
            ttRanks: ttRanks,
            buildTime: 0.0,
            totalBuildEvals: 0,
            maxDerivativeOrder: MaxDerivativeOrder);
        tt.Method = Method;
        return tt;
    }

    // ------------------------------------------------------------------
    // Scalar algebra
    // ------------------------------------------------------------------

    /// <summary>Scalar multiplication: <c>tt * scalar</c>.</summary>
    public static ChebyshevTT operator *(ChebyshevTT tt, double scalar)
    {
        if (tt is null) throw new ArgumentNullException(nameof(tt));
        tt.CheckBuilt();
        Algebra.ValidateFiniteScalar(scalar, nameof(scalar));
        var newCores = TensorTrainAlgebra.ScalarMulCores(tt._coeffCores!, scalar);
        var domainCopy = tt._domain.Select(d => (double[])d.Clone()).ToArray();
        var nNodesCopy = (int[])tt._nNodes.Clone();
        var result = tt.BuildResultFromCores(newCores, domainCopy, nNodesCopy);
        result._dimOrder = (int[])tt._dimOrder.Clone();
        return result;
    }

    /// <summary>Scalar multiplication: <c>scalar * tt</c>.</summary>
    public static ChebyshevTT operator *(double scalar, ChebyshevTT tt) => tt * scalar;

    /// <summary>Scalar division: <c>tt / scalar</c>.</summary>
    /// <exception cref="DivideByZeroException">If <paramref name="scalar"/> is zero.</exception>
    public static ChebyshevTT operator /(ChebyshevTT tt, double scalar)
    {
        if (tt is null) throw new ArgumentNullException(nameof(tt));
        tt.CheckBuilt();
        Algebra.ValidateFiniteNonZeroDivisor(scalar, nameof(scalar));
        return tt * (1.0 / scalar);
    }

    /// <summary>Unary negation: <c>-tt</c>.</summary>
    public static ChebyshevTT operator -(ChebyshevTT tt)
    {
        if (tt is null) throw new ArgumentNullException(nameof(tt));
        tt.CheckBuilt();
        var newCores = TensorTrainAlgebra.NegateCores(tt._coeffCores!);
        var domainCopy = tt._domain.Select(d => (double[])d.Clone()).ToArray();
        var nNodesCopy = (int[])tt._nNodes.Clone();
        var result = tt.BuildResultFromCores(newCores, domainCopy, nNodesCopy);
        result._dimOrder = (int[])tt._dimOrder.Clone();
        return result;
    }

    /// <summary>Scale this TT in place by <paramref name="scalar"/>.</summary>
    public void ScalarMulInPlace(double scalar)
    {
        CheckBuilt();
        Algebra.ValidateFiniteScalar(scalar, nameof(scalar));
        TensorTrainAlgebra.ScalarMulCoresInPlace(_coeffCores!, scalar);
        _cachedErrorEstimate = null;
    }

    /// <summary>Divide this TT in place by <paramref name="scalar"/>.</summary>
    /// <exception cref="DivideByZeroException">If <paramref name="scalar"/> is zero.</exception>
    public void ScalarDivInPlace(double scalar)
    {
        CheckBuilt();
        Algebra.ValidateFiniteNonZeroDivisor(scalar, nameof(scalar));
        TensorTrainAlgebra.ScalarMulCoresInPlace(_coeffCores!, 1.0 / scalar);
        _cachedErrorEstimate = null;
    }

    /// <summary>Negate this TT in place.</summary>
    public void NegateInPlace()
    {
        CheckBuilt();
        TensorTrainAlgebra.NegateCoresInPlace(_coeffCores!);
        _cachedErrorEstimate = null;
    }

    // ------------------------------------------------------------------
    // Binary algebra
    // ------------------------------------------------------------------

    /// <summary>Default tolerance for TT-SVD rounding after addition/subtraction.</summary>
    public const double DefaultRoundTolerance = 1e-12;

    /// <summary>Validate two TTs share the same grid (numDim, domain, nNodes) and dim_order.</summary>
    private static void CheckCompatible(ChebyshevTT a, ChebyshevTT b)
    {
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        a.CheckBuilt();
        b.CheckBuilt();
        if (a._numDimensions != b._numDimensions)
            throw new ArgumentException(
                $"Dimension mismatch: {a._numDimensions} vs {b._numDimensions}");
        // Before the grids: these differ too when only the order does.
        for (int k = 0; k < a._numDimensions; k++)
            if (a._dimOrder[k] != b._dimOrder[k])
                throw new ArgumentException(
                    $"dim_order mismatch at storage position {k}: {a._dimOrder[k]} vs {b._dimOrder[k]}. " +
                    "Call Reorder() on one operand to align before adding/subtracting.");
        for (int d = 0; d < a._numDimensions; d++)
        {
            if (a._nNodes[d] != b._nNodes[d])
                throw new ArgumentException(
                    $"nNodes mismatch at dim {a._dimOrder[d]}: {a._nNodes[d]} vs {b._nNodes[d]}");
            if (!Algebra.SameInterval(a._domain[d], b._domain[d]))
                throw new ArgumentException(
                    $"Domain mismatch at dim {a._dimOrder[d]}: [{a._domain[d][0]}, {a._domain[d][1]}] vs [{b._domain[d][0]}, {b._domain[d][1]}]");
        }
    }

    /// <summary>Binary addition: <c>a + b</c>. Result is rounded to the larger of the two TTs' maxRank.</summary>
    public static ChebyshevTT operator +(ChebyshevTT a, ChebyshevTT b)
    {
        CheckCompatible(a, b);
        var summed = TensorTrainAlgebra.AddCores(a._coeffCores!, b._coeffCores!);
        int mr = Math.Max(a._maxRank, b._maxRank);
        var rounded = TensorTrainAlgebra.RoundCores(summed, mr, DefaultRoundTolerance);
        var domainCopy = a._domain.Select(d => (double[])d.Clone()).ToArray();
        var nNodesCopy = (int[])a._nNodes.Clone();
        var result = a.BuildResultFromCores(rounded, domainCopy, nNodesCopy, mr);
        result._dimOrder = (int[])a._dimOrder.Clone();
        return result;
    }

    /// <summary>Binary subtraction: <c>a - b</c>.</summary>
    public static ChebyshevTT operator -(ChebyshevTT a, ChebyshevTT b)
    {
        CheckCompatible(a, b);
        var negB = TensorTrainAlgebra.NegateCores(b._coeffCores!);
        var summed = TensorTrainAlgebra.AddCores(a._coeffCores!, negB);
        int mr = Math.Max(a._maxRank, b._maxRank);
        var rounded = TensorTrainAlgebra.RoundCores(summed, mr, DefaultRoundTolerance);
        var domainCopy = a._domain.Select(d => (double[])d.Clone()).ToArray();
        var nNodesCopy = (int[])a._nNodes.Clone();
        var result = a.BuildResultFromCores(rounded, domainCopy, nNodesCopy, mr);
        result._dimOrder = (int[])a._dimOrder.Clone();
        return result;
    }

    /// <summary>In-place addition: <c>this += other</c> followed by TT-SVD rounding.</summary>
    public void AddInPlace(ChebyshevTT other)
    {
        CheckCompatible(this, other);
        var summed = TensorTrainAlgebra.AddCores(_coeffCores!, other._coeffCores!);
        int mr = Math.Max(_maxRank, other._maxRank);
        _coeffCores = TensorTrainAlgebra.RoundCores(summed, mr, DefaultRoundTolerance);
        _maxRank = mr;
        _cachedErrorEstimate = null;
        for (int i = 0; i < _numDimensions; i++)
            _ttRanks![i + 1] = _coeffCores[i].RRight;
    }

    /// <summary>In-place subtraction: <c>this -= other</c> followed by TT-SVD rounding.</summary>
    public void SubInPlace(ChebyshevTT other)
    {
        CheckCompatible(this, other);
        var negOther = TensorTrainAlgebra.NegateCores(other._coeffCores!);
        var summed = TensorTrainAlgebra.AddCores(_coeffCores!, negOther);
        int mr = Math.Max(_maxRank, other._maxRank);
        _coeffCores = TensorTrainAlgebra.RoundCores(summed, mr, DefaultRoundTolerance);
        _maxRank = mr;
        _cachedErrorEstimate = null;
        for (int i = 0; i < _numDimensions; i++)
            _ttRanks![i + 1] = _coeffCores[i].RRight;
    }

    /// <summary>Round TT to lower rank in place via TT-SVD recompression.</summary>
    /// <param name="tolerance">Finite non-negative relative singular-value cutoff. Zero keeps rank-only truncation.</param>
    /// <exception cref="ArgumentOutOfRangeException">If <paramref name="tolerance"/> is negative, NaN, or infinite.</exception>
    public void RoundInPlace(double tolerance)
    {
        CheckBuilt();
        ValidateNonNegativeFiniteTolerance(tolerance, nameof(tolerance));
        _coeffCores = TensorTrainAlgebra.RoundCores(_coeffCores!, _maxRank, tolerance);
        _cachedErrorEstimate = null;
        for (int i = 0; i < _numDimensions; i++)
            _ttRanks![i + 1] = _coeffCores[i].RRight;
    }

    // ------------------------------------------------------------------
    // Chebyshev polynomial evaluation
    // ------------------------------------------------------------------

    /// <summary>
    /// Evaluate Chebyshev polynomials T_0(x), T_1(x), ..., T_{n-1}(x) via three-term recurrence.
    /// </summary>
    internal static double[] ChebyshevPolynomials(double x, int n)
    {
        double[] T = new double[n];
        if (n == 0) return T;
        T[0] = 1.0;
        if (n == 1) return T;
        T[1] = x;
        for (int k = 2; k < n; k++)
            T[k] = 2.0 * x * T[k - 1] - T[k - 2];
        return T;
    }

    /// <summary>
    /// Raise the basis from derivative order m-1 to m by differentiating the
    /// three-term recurrence m times.
    /// </summary>
    private static double[] DifferentiateBasis(double[] lower, double x, int m)
    {
        double[] D = new double[lower.Length];
        if (D.Length > 1) D[1] = m * lower[0];
        for (int k = 2; k < D.Length; k++)
            D[k] = 2.0 * m * lower[k - 1] + 2.0 * x * D[k - 1] - D[k - 2];
        return D;
    }

    // ------------------------------------------------------------------
    // Serialization
    // ------------------------------------------------------------------

    /// <summary>
    /// Save the built TT interpolant to a JSON file.
    /// The original function is not saved — only numerical data needed for evaluation.
    /// </summary>
    /// <param name="path">Destination file path.</param>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    public void Save(string path)
    {
        CheckBuilt();

        var state = new TTSerializationState
        {
            Method = Method,
            NumDimensions = _numDimensions,
            Domain = _domain,
            NNodes = _nNodes,
            MaxRank = _maxRank,
            Tolerance = _tolerance,
            MaxSweeps = _maxSweeps,
            TtRanks = _ttRanks!,
            BuildTime = _buildTime,
            TotalBuildEvals = _totalBuildEvals,
            BuildWarning = BuildWarning,
            CrossDiagnostics = CrossDiagnostics,
            Cores = new CoreData[_numDimensions],
            Descriptor = Descriptor,
            MaxDerivativeOrder = MaxDerivativeOrder,
            RegisteredDerivativeOrders = _registeredDerivativeOrders.Count > 0
                ? _registeredDerivativeOrders.ToArray()
                : null,
            JsonVersion = Internal.ModelFile.JsonVersion,
            DimOrder = (int[])_dimOrder.Clone(),
        };

        for (int i = 0; i < _numDimensions; i++)
        {
            var core = _coeffCores![i];
            state.Cores[i] = new CoreData
            {
                RLeft = core.RLeft,
                NNodes = core.NNodes,
                RRight = core.RRight,
                Data = core.Data,
            };
        }

        Internal.ModelFile.WriteJson(path, state);
    }

    /// <summary>
    /// Load a previously saved TT interpolant from a JSON file.
    /// The loaded object can evaluate immediately; no rebuild is needed.
    /// </summary>
    /// <param name="path">Path to the saved file.</param>
    /// <returns>The restored TT interpolant.</returns>
    /// <exception cref="InvalidDataException">If the file contains a malformed ChebyshevTT state.</exception>
    public static ChebyshevTT Load(string path) =>
        Internal.ModelFile.LoadJson<TTSerializationState, ChebyshevTT>(path, state =>
        {
            int d = state.NumDimensions;
            ValidateFixedGridArguments(state.Domain, state.NNodes);
            ValidatePositiveRank(state.MaxRank, nameof(state.MaxRank));
            ValidateNonNegativeFiniteTolerance(state.Tolerance, nameof(state.Tolerance));
            ArgumentOutOfRangeException.ThrowIfNegative(state.MaxSweeps);
            ArgumentOutOfRangeException.ThrowIfNegative(state.MaxDerivativeOrder);
            ValidatePermutation(state.DimOrder, d);
            if (state.TtRanks?.Length != d + 1 || state.TtRanks[0] != 1 || state.TtRanks[d] != 1)
                throw new ArgumentException($"TtRanks must hold {d + 1} ranks that start and end with 1.");
            if (state.Cores?.Length != d)
                throw new ArgumentException($"Cores must hold {d} cores.");

            var cores = state.Cores.Select((core, i) =>
            {
                if (core?.Data is null || core.NNodes != state.NNodes[i] ||
                    core.RLeft != state.TtRanks[i] || core.RRight != state.TtRanks[i + 1] ||
                    core.Data.Length != TensorShape.Length([core.RLeft, core.NNodes, core.RRight], nameof(Load)) ||
                    !core.Data.All(double.IsFinite))
                    throw new ArgumentException($"Cores[{i}] must hold finite values that match its ranks and node count.");
                return new TensorTrainKernel.TtCore(core.RLeft, core.NNodes, core.RRight, core.Data);
            }).ToArray();

            var tt = new ChebyshevTT(
                state.Domain, state.NNodes, state.MaxRank, state.Tolerance, state.MaxSweeps,
                cores, state.TtRanks, state.BuildTime, state.TotalBuildEvals,
                maxDerivativeOrder: state.MaxDerivativeOrder)
            {
                Method = state.Method,
                BuildWarning = state.BuildWarning,
                CrossDiagnostics = state.CrossDiagnostics,
                Descriptor = state.Descriptor,
                _dimOrder = state.DimOrder,
            };
            Internal.ModelFile.RestoreDerivatives(
                state.RegisteredDerivativeOrders, d, tt.MaxDerivativeOrder,
                tt._registeredDerivativeOrders, tt._derivativeIdRegistry);
            return tt;
        });


    // ------------------------------------------------------------------
    // ToString
    // ------------------------------------------------------------------

    /// <inheritdoc/>
    public override string ToString()
    {
        string status = Built ? "built" : "not built";
        double fullTensorSize = FullGridSizeAsDouble();

        int maxDisplay = 6;
        string nodesStr, domainStr;
        int[] nNodes = NNodes;
        double[][] domain = Domain;

        if (_numDimensions > maxDisplay)
        {
            nodesStr = "[" + string.Join(", ", nNodes.Take(maxDisplay)) + ", ...]";
            domainStr = string.Join(" x ",
                domain.Take(maxDisplay).Select(d => $"[{d[0]}, {d[1]}]")) + " x ...";
        }
        else
        {
            nodesStr = "[" + string.Join(", ", nNodes) + "]";
            domainStr = string.Join(" x ", domain.Select(d => $"[{d[0]}, {d[1]}]"));
        }

        var sb = new StringBuilder();
        sb.AppendLine($"ChebyshevTT ({_numDimensions}D, {status})");
        sb.AppendLine($"  Nodes:       {nodesStr}");

        if (Built)
        {
            int ttStorage = 0;
            for (int i = 0; i < _coeffCores!.Length; i++) ttStorage += _coeffCores[i].Size;

            sb.AppendLine($"  TT ranks:    [{string.Join(", ", _ttRanks!)}]");
            sb.AppendLine($"  Compression: {fullTensorSize:N0} -> {ttStorage:N0} elements ({(double)fullTensorSize / ttStorage:F1}x)");
            sb.AppendLine($"  Build:       {_buildTime:F3}s ({_totalBuildEvals:N0} function evals)");
            sb.AppendLine($"  Domain:      {domainStr}");
            sb.Append($"  Error est:   {ErrorEstimate():E2}");
        }
        else
        {
            sb.Append($"  Domain:      {domainStr}");
        }

        if (!string.IsNullOrEmpty(Descriptor))
            sb.AppendLine().Append($"  Descriptor:  {Descriptor}");
        return sb.ToString();
    }

    // ------------------------------------------------------------------
    // Metadata and workflow accessors
    // ------------------------------------------------------------------

    /// <summary>Returns one of: "clone" (if cloned), "cross"/"svd" (build method used), or "function" if not yet built.</summary>
    public string GetConstructorType() => _constructorType ?? Method ?? "function";

    /// <summary>
    /// Total number of evaluation points in the full Chebyshev grid (product of nNodes).
    /// </summary>
    /// <returns>The total count of Chebyshev nodes across all dimensions.</returns>
    public int GetNumEvaluationPoints()
    {
        return FullGridSizeAsIntForMaterialization(nameof(GetNumEvaluationPoints));
    }

    /// <summary>
    /// Flat row-major array of the full Chebyshev grid coordinates.
    /// Generated on-demand using the domain and nNodes, independent of the sparse TT sampling.
    /// Length is GetNumEvaluationPoints() * NumDimensions. Result is lazily built and cached internally.
    /// </summary>
    /// <returns>A snapshot of full-grid node coordinates, flattened in row-major order of the original dimensions, like <see cref="ToDense"/>.</returns>
    public double[] GetEvaluationPoints()
    {
        if (_evaluationPointsCache != null) return CloneHelpers.DeepCopy(_evaluationPointsCache)!;

        int num = GetNumEvaluationPoints();
        int ndim = _numDimensions;

        var nodeArrays = new double[ndim][];
        for (int d = 0; d < ndim; d++)
            nodeArrays[_dimOrder[d]] = BarycentricKernel.MakeNodesForDim(_domain[d][0], _domain[d][1], _nNodes[d]);

        int coordinateCount = TensorShape.Length([num, ndim], nameof(GetEvaluationPoints));
        var points = new double[coordinateCount];
        var indices = new int[ndim];

        for (int flat = 0; flat < num; flat++)
        {
            int rem = flat;
            for (int d = ndim - 1; d >= 0; d--)
            {
                indices[d] = rem % nodeArrays[d].Length;
                rem /= nodeArrays[d].Length;
            }
            for (int d = 0; d < ndim; d++)
                points[flat * ndim + d] = nodeArrays[d][indices[d]];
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
        EvaluationArguments.ValidateDerivativeOrder(
            orders,
            _numDimensions,
            nameof(orders),
            MaxDerivativeOrder);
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
    // DimOrder + Reorder
    // ------------------------------------------------------------------

    /// <summary>
    /// Storage permutation: <c>DimOrder[k]</c> is the original-dimension index stored
    /// at TT position k. Identity by default; non-identity for TTs produced by
    /// <see cref="Reorder"/>. Returns a defensive clone;
    /// mutating the returned array does not affect this TT.
    /// </summary>
    public int[] DimOrder => (int[])_dimOrder.Clone();

    /// <summary>
    /// Realign storage to a target permutation via TT-swap (adjacent-axis SVDs in
    /// coefficient space). Functional API; returns a new TT. Inherits all build
    /// parameters (maxRank, tolerance, maxSweeps, descriptor, maxDerivativeOrder,
    /// Method) from this TT.
    /// </summary>
    /// <param name="newOrder">Target permutation; must be a permutation of [0, NumDimensions-1].</param>
    /// <param name="maxRank">Optional override for swap-time SVD truncation. Default: this TT's maxRank. The result keeps the larger of the two.</param>
    /// <param name="tolerance">Optional relative-tolerance cutoff. Default: this TT's tolerance.</param>
    /// <returns>A new TT with <c>DimOrder == newOrder</c>. <see cref="BuildWarning"/> is set when
    /// <paramref name="maxRank"/> is too small to keep <paramref name="tolerance"/>.</returns>
    /// <exception cref="ArgumentException">If <paramref name="newOrder"/> is not a valid permutation.</exception>
    public ChebyshevTT Reorder(int[] newOrder, int? maxRank = null, double? tolerance = null)
    {
        CheckBuilt();
        ValidatePermutation(newOrder, _numDimensions);
        int rank = maxRank ?? _maxRank;
        double tol = tolerance ?? _tolerance;
        ValidatePositiveRank(rank, nameof(maxRank));
        ValidateNonNegativeFiniteTolerance(tol, nameof(tolerance));

        // Short-circuit: reorder to current dim_order is just a clone.
        if (newOrder.SequenceEqual(_dimOrder))
        {
            var copy = Clone();
            copy._maxRank = Math.Max(_maxRank, rank);
            return copy;
        }

        // Bubble-sort current_order directly into newOrder.
        // newOrder is the absolute target: result._dim_order == list(new_order).
        var currentOrder = (int[])_dimOrder.Clone();
        var cores = new Internal.TensorTrainKernel.TtCore[_coeffCores!.Length];
        for (int k = 0; k < cores.Length; k++) cores[k] = _coeffCores[k].Copy();

        // Track domain and nNodes in storage order; swap alongside currentOrder.
        var domain = _domain.Select(d => (double[])d.Clone()).ToArray();
        var nNodes = (int[])_nNodes.Clone();

        // Truncating a swap is only accurate when every other core is orthogonal.
        Internal.TensorTrainKernel.OrthRightSweep(cores, 0);

        bool capped = false;
        for (int k = 0; k < _numDimensions; k++)
        {
            int targetOrig = newOrder[k];
            int j = Array.IndexOf(currentOrder, targetOrig);
            if (j > k)
                Internal.TensorTrainKernel.OrthLeftSweep(cores, j - 1);
            while (j > k)
            {
                (cores, bool swapCapped) = Internal.TensorTrainAlgebra.TtSwapAdjacent(cores, j - 1, rank, tol);
                capped |= swapCapped;
                (currentOrder[j - 1], currentOrder[j]) = (currentOrder[j], currentOrder[j - 1]);
                (nNodes[j - 1], nNodes[j]) = (nNodes[j], nNodes[j - 1]);
                (domain[j - 1], domain[j]) = (domain[j], domain[j - 1]);
                j--;
            }
        }

        // Sanity check that the adjacent swaps reached the requested order.
        if (!currentOrder.SequenceEqual(newOrder))
            throw new InvalidOperationException(
                "Reorder bubble-sort failed to converge to target permutation");

        var result = BuildResultFromCores(cores, domain, nNodes, Math.Max(rank, _maxRank));
        result.Descriptor = Descriptor;
        result._dimOrder = (int[])newOrder.Clone();
        if (capped) result.BuildWarning = CapWarning(nameof(Reorder), rank, tol);
        return result;
    }

    private static void ValidatePermutation(int[] perm, int n)
    {
        if (perm == null) throw new ArgumentNullException(nameof(perm));
        if (perm.Length != n)
            throw new ArgumentException(
                $"Permutation length {perm.Length} != numDimensions {n}", nameof(perm));
        var seen = new bool[n];
        foreach (int v in perm)
        {
            if (v < 0 || v >= n)
                throw new ArgumentException(
                    $"Permutation entry {v} out of range [0, {n - 1}]", nameof(perm));
            if (seen[v])
                throw new ArgumentException($"Duplicate entry {v} in permutation", nameof(perm));
            seen[v] = true;
        }
    }

    // ------------------------------------------------------------------
    // SobolIndices (TT-native)
    // ------------------------------------------------------------------

    /// <summary>
    /// First-order and total-order Sobol indices for inputs that are uniform on the domain.
    /// </summary>
    /// <remarks>
    /// They come from the coefficient cores, without random sampling and without the dense
    /// tensor. The cost is O(d · n · (n + r) · r²).
    /// </remarks>
    /// <returns>First-order and total-order indices in your dimension order, and the variance of the output.</returns>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    public SobolResult SobolIndices() => SobolIndices(new InputDistribution?[_numDimensions]);

    /// <summary>
    /// First-order and total-order Sobol indices for inputs with the given distributions.
    /// </summary>
    /// <remarks>
    /// The inputs are independent. A model knows nothing outside its domain, so each
    /// distribution is conditioned on the domain.
    /// </remarks>
    /// <param name="distributions">One entry per dimension. Null means uniform on the domain.</param>
    /// <returns>First-order and total-order indices in your dimension order, and the variance of the output.</returns>
    /// <exception cref="InvalidOperationException">If <see cref="Build"/> has not been called.</exception>
    /// <exception cref="ArgumentException">
    /// If the number of entries is wrong, or a distribution has no probability in the domain.
    /// </exception>
    public SobolResult SobolIndices(IReadOnlyList<InputDistribution?> distributions)
    {
        CheckBuilt();
        Internal.Sensitivity.ValidateDistributions(distributions, ToCallerOrder(_domain));

        var (first, total, variance) = Internal.Sensitivity.ComputeSobolFromTtCores(
            _coeffCores!, _domain, Array.ConvertAll(_dimOrder, d => distributions[d]));
        return new SobolResult(ToCallerOrder(first), ToCallerOrder(total), variance);
    }

    /// <summary>
    /// Test-only accessor: returns the raw coefficient cores array.
    /// Visible to the test project via InternalsVisibleTo.
    /// </summary>
    internal Internal.TensorTrainKernel.TtCore[] GetCoeffCoresForTest() => _coeffCores!;

    // ------------------------------------------------------------------
    // WithAutoOrder
    // ------------------------------------------------------------------

    /// <summary>
    /// Build a TT, looking for a dimension order that needs smaller ranks. Inputs that
    /// interact should sit next to each other. This builds the given order, searches for a
    /// better one on the finished model, and builds the best order it finds.
    /// </summary>
    /// <param name="function">Source function in original-dim order.</param>
    /// <param name="domain">Domain in original-dim order.</param>
    /// <param name="nNodes">Node counts in original-dim order.</param>
    /// <param name="maxRank">TT rank cap. Default 10.</param>
    /// <param name="tolerance">Finite positive TT-Cross tolerance. Default 1e-6.</param>
    /// <param name="maxSweeps">TT-Cross max sweeps. Default 10.</param>
    /// <param name="nTrials">Maximum passes over the dimensions. The search stops earlier when a pass finds nothing better. 0 keeps the given order. Default 5.</param>
    /// <param name="seed">Seed for the builds. The default, 0, makes results repeatable.</param>
    /// <param name="progress">Optional progress reporter; receives the number of TT-Cross sweeps made so far, over all builds.</param>
    /// <param name="checkPoints">Points that every build must fit, in original-dim order. See <see cref="Build"/>.</param>
    /// <returns>
    /// The build that met <paramref name="tolerance"/> with the smaller ranks, with <c>DimOrder</c>
    /// set. If neither met it, the one with the smaller residual, with <c>BuildWarning</c> set.
    /// </returns>
    /// <remarks>
    /// The search does not call <paramref name="function"/>. There are two full builds at most.
    /// When the given order misses <paramref name="tolerance"/>, there is also one with at most
    /// four nodes per dimension and a higher rank limit. <see cref="TotalBuildEvals"/> counts the
    /// calls of all these builds.
    /// </remarks>
    public static ChebyshevTT WithAutoOrder(
        Func<double[], double> function,
        double[][] domain,
        int[] nNodes,
        int maxRank = 10,
        double tolerance = 1e-6,
        int maxSweeps = 10,
        int nTrials = 5,
        int? seed = 0,
        IProgress<int>? progress = null,
        double[][]? checkPoints = null) =>
        WithAutoOrder(new SampledFunction(function), domain, nNodes, maxRank, tolerance, maxSweeps, nTrials, seed, progress, checkPoints);

    /// <summary>
    /// Build a TT from a function that takes many points per call, looking for a dimension order
    /// that needs smaller ranks.
    /// The function gets a matrix with one point per row and returns one value per row.
    /// </summary>
    /// <inheritdoc cref="WithAutoOrder(Func{double[], double}, double[][], int[], int, double, int, int, int?, IProgress{int}, double[][])" path="/param[@name!='function'] | /returns | /remarks"/>
    public static ChebyshevTT WithAutoOrder(
        Func<double[,], double[]> function,
        double[][] domain,
        int[] nNodes,
        int maxRank = 10,
        double tolerance = 1e-6,
        int maxSweeps = 10,
        int nTrials = 5,
        int? seed = 0,
        IProgress<int>? progress = null,
        double[][]? checkPoints = null) =>
        WithAutoOrder(new SampledFunction(function), domain, nNodes, maxRank, tolerance, maxSweeps, nTrials, seed, progress, checkPoints);

    private static ChebyshevTT WithAutoOrder(
        SampledFunction source,
        double[][] domain,
        int[] nNodes,
        int maxRank,
        double tolerance,
        int maxSweeps,
        int nTrials,
        int? seed,
        IProgress<int>? progress,
        double[][]? checkPoints)
    {
        ValidateFixedGridArguments(domain, nNodes);
        ValidatePositiveRank(maxRank, nameof(maxRank));
        ValidatePositiveFiniteTolerance(tolerance, nameof(tolerance));
        ValidatePositiveInteger(maxSweeps, nameof(maxSweeps));
        if (nTrials < 0)
            throw new ArgumentOutOfRangeException(nameof(nTrials), nTrials, "nTrials must be non-negative.");

        int calls = 0;
        var total = RunningTotal.Of(progress);
        ChebyshevTT BuildWith(int[] order, int[] counts, int rank)
        {
            var tt = new ChebyshevTT(source,
                order.Select(d => domain[d]).ToArray(), order.Select(d => counts[d]).ToArray(),
                rank, tolerance, maxSweeps, maxDerivativeOrder: 2, total)
            { _dimOrder = (int[])order.Clone() };
            tt.Build(seed, checkPoints: checkPoints);
            calls += tt._totalBuildEvals;
            return tt;
        }

        // Report the calls of every build, not only of the one that is returned.
        ChebyshevTT Chosen(ChebyshevTT tt)
        {
            tt._totalBuildEvals = calls;
            return tt;
        }

        int[] given = Enumerable.Range(0, domain.Length).ToArray();
        var first = BuildWith(given, nNodes, maxRank);
        if (nTrials == 0 || domain.Length <= 2) return Chosen(first);

        // The ranks of a fit that missed tolerance are not reliable, so search a coarser
        // model with more room instead.
        var model = MetTolerance(first) ? first
            : BuildWith(given, nNodes.Select(n => Math.Min(n, 4)).ToArray(), checked(4 * maxRank));
        int[] found = Sift(model, nTrials);
        if (found.SequenceEqual(given)) return Chosen(first);

        var second = BuildWith(found, nNodes, maxRank);
        bool better = (MetTolerance(first), MetTolerance(second)) switch
        {
            (true, true) => second.TtRanks.Sum() < first.TtRanks.Sum(),
            (true, false) => false,
            (false, true) => true,
            _ => Residual(second) < Residual(first),
        };
        return Chosen(better ? second : first);
    }

    // A warning about a check point does not make the ranks less reliable.
    private static bool MetTolerance(ChebyshevTT tt) => tt.CrossDiagnostics!.StopReason == "tolerance";

    private static double Residual(ChebyshevTT tt) =>
        Math.Max(tt.CrossDiagnostics!.SelectionError, tt.CrossDiagnostics.VerificationError ?? 0);

    /// <summary>
    /// Find a dimension order with smaller ranks by sifting (Rudell, 1993): each pass moves
    /// every dimension through all positions and keeps the best.
    /// </summary>
    private static int[] Sift(ChebyshevTT tt, int passes)
    {
        // Counting ranks below the model's own error would count noise.
        double precision = Math.Max(tt._tolerance, 3 * Residual(tt));
        int cap = checked(4 * tt._maxRank);
        int last = tt._numDimensions - 1;

        // Swaps positions left and left + 1, leaving the given state as it was.
        SiftState Swap(SiftState state, int left)
        {
            var cores = (TensorTrainKernel.TtCore[])state.Cores.Clone();
            var order = (int[])state.Order.Clone();
            // Every core outside the pair must be orthogonal. The swap keeps it so.
            for (int k = state.Center; k < left; k++)
                (cores[k], cores[k + 1]) = TensorTrainKernel.OrthLeftCore(cores[k], cores[k + 1]);
            for (int k = state.Center; k > left + 1; k--)
                (cores[k - 1], cores[k]) = TensorTrainKernel.OrthRightCore(cores[k - 1], cores[k]);
            var pair = TensorTrainAlgebra.TtSwapAdjacent(cores[left..(left + 2)], 0, cap, precision).Cores;
            (cores[left], cores[left + 1]) = (pair[0], pair[1]);
            (order[left], order[left + 1]) = (order[left + 1], order[left]);
            return new SiftState(cores, order, left, cores.Sum(core => core.RRight));
        }

        var start = (TensorTrainKernel.TtCore[])tt._coeffCores!.Clone();
        TensorTrainKernel.OrthRightSweep(start, 0);
        var best = new SiftState(start, tt.DimOrder, 0, 0);
        for (int left = 0; left < last; left++)  // Swap there and back, to drop ranks below the precision.
            best = Swap(Swap(best, left), left);

        for (int pass = 0; pass < passes; pass++)
        {
            int size = best.Size;
            for (int dim = 0; dim <= last; dim++)
            {
                var origin = best;
                int position = Array.IndexOf(origin.Order, dim);
                var moved = origin;
                for (int left = position - 1; left >= 0; left--)
                {
                    moved = Swap(moved, left);
                    if (moved.Size < best.Size) best = moved;
                }
                moved = origin;
                for (int left = position; left < last; left++)
                {
                    moved = Swap(moved, left);
                    if (moved.Size < best.Size) best = moved;
                }
            }
            if (best.Size == size) break;
        }
        return best.Order;
    }

    /// <summary>A reordered chain whose cores are orthogonal except the one at <c>Center</c>.</summary>
    private sealed record SiftState(TensorTrainKernel.TtCore[] Cores, int[] Order, int Center, int Size);

    // ------------------------------------------------------------------
    // Clone
    // ------------------------------------------------------------------

    /// <summary>
    /// Returns a deep copy of this tensor train. The source function callable is
    /// not duplicated; clones cannot be rebuilt without re-supplying the function.
    /// All TT cores and state are deep-copied.
    /// </summary>
    /// <returns>A fully independent <see cref="ChebyshevTT"/>.</returns>
    public ChebyshevTT Clone()
    {
        TensorTrainKernel.TtCore[]? clonedCores = null;
        if (_coeffCores != null)
        {
            clonedCores = new TensorTrainKernel.TtCore[_coeffCores.Length];
            for (int i = 0; i < _coeffCores.Length; i++)
                clonedCores[i] = _coeffCores[i].Copy();
        }

        var copy = new ChebyshevTT(
            domain: Internal.CloneHelpers.DeepCopy(_domain)!,
            nNodes: Internal.CloneHelpers.DeepCopy(_nNodes)!,
            maxRank: _maxRank,
            tolerance: _tolerance,
            maxSweeps: _maxSweeps,
            coeffCores: clonedCores ?? System.Array.Empty<TensorTrainKernel.TtCore>(),
            ttRanks: _ttRanks != null ? (int[])_ttRanks.Clone() : System.Array.Empty<int>(),
            buildTime: _buildTime,
            totalBuildEvals: _totalBuildEvals,
            maxDerivativeOrder: MaxDerivativeOrder,
            built: Built);
        copy.Method = Method;
        copy._constructorType = "clone";
        copy.BuildWarning = BuildWarning;
        copy.CrossDiagnostics = CrossDiagnostics;
        copy.Descriptor = Descriptor;
        copy._dimOrder = (int[])_dimOrder.Clone();
        copy._evaluationPointsCache = null;
        foreach (var kv in _derivativeIdRegistry)
            copy._derivativeIdRegistry[kv.Key] = kv.Value;
        foreach (var orders in _registeredDerivativeOrders)
            copy._registeredDerivativeOrders.Add((int[])orders.Clone());
        return copy;
    }

    // ------------------------------------------------------------------
    // Serialization DTO
    // ------------------------------------------------------------------

    internal class TTSerializationState : Internal.SavedModel
    {
        public string? Method { get; set; }
        public int MaxRank { get; set; }
        public double Tolerance { get; set; }
        public int MaxSweeps { get; set; }
        public int[] TtRanks { get; set; } = null!;
        public int TotalBuildEvals { get; set; }
        public string? BuildWarning { get; set; }
        public CrossDiagnostics? CrossDiagnostics { get; set; }
        public CoreData[] Cores { get; set; } = null!;
        public int[] DimOrder { get; set; } = null!;
    }

    internal class CoreData
    {
        public int RLeft { get; set; }
        public int NNodes { get; set; }
        public int RRight { get; set; }
        public double[] Data { get; set; } = null!;
    }
}
