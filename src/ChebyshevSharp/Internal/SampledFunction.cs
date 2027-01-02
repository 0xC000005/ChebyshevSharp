using System.Globalization;
using System.Runtime.ExceptionServices;

namespace ChebyshevSharp.Internal;

/// <summary>
/// The user's function, which takes either one point or many points per call. Every build
/// samples it here, and NaN and infinity are errors that name the point.
/// </summary>
internal sealed class SampledFunction
{
    private readonly Func<double[,], double[]>? _batch;
    private readonly int? _nWorkers;

    /// <summary>The function of one point, or null if it takes many.</summary>
    internal Func<double[], double>? Pointwise { get; }

    internal SampledFunction(Func<double[], double> function, int? nWorkers = null)
    {
        ArgumentNullException.ThrowIfNull(function);
        Pointwise = function;
        _nWorkers = NormalizeNWorkers(nWorkers);
    }

    internal SampledFunction(Func<double[,], double[]> function)
    {
        ArgumentNullException.ThrowIfNull(function);
        _batch = function;
    }

    /// <summary>
    /// Validate and normalize the <c>nWorkers</c> argument.
    /// </summary>
    /// <param name="nWorkers">Raw user value: null (sequential), -1 (auto), or positive int.</param>
    /// <returns>null for sequential; positive int for the effective worker count.</returns>
    /// <exception cref="ArgumentException">On 0 or value &lt; -1.</exception>
    internal static int? NormalizeNWorkers(int? nWorkers)
    {
        if (nWorkers is null) return null;
        if (nWorkers == 0 || nWorkers < -1)
            throw new ArgumentException(
                $"nWorkers={nWorkers} not allowed (use null for sequential, " +
                "-1 for ProcessorCount, or a positive int).",
                nameof(nWorkers));
        return nWorkers == -1 ? Environment.ProcessorCount : nWorkers;
    }

    /// <summary>An empty array for points, one per row.</summary>
    internal static double[,] NewPoints(int count, int dimensions)
    {
        _ = TensorShape.Length([count, dimensions], nameof(NewPoints));
        return new double[count, dimensions];
    }

    /// <summary>Every point of a grid, one per row. The last axis changes fastest.</summary>
    internal static double[,] GridPoints(double[][] axes)
    {
        int total = TensorShape.Length(axes.Select(axis => axis.Length), nameof(GridPoints));
        double[,] points = NewPoints(total, axes.Length);
        int repeat = 1;
        for (int d = axes.Length - 1; d >= 0; d--)
        {
            double[] axis = axes[d];
            for (int row = 0; row < total; row++)
                points[row, d] = axis[row / repeat % axis.Length];
            repeat *= axis.Length;
        }
        return points;
    }

    /// <summary>
    /// Values at <paramref name="points"/>, one point per row. A function that takes many
    /// points gets all of them in one call, and may overwrite the array.
    /// </summary>
    internal double[] Evaluate(double[,] points, RunningTotal? progress)
    {
        int count = points.GetLength(0);
        if (_batch != null)
        {
            double[]? values = _batch(points);
            if (values?.Length != count)
                throw new ArgumentException(
                    $"The function must return one value per row of its input: {count} expected, " +
                    $"{values?.Length.ToString(CultureInfo.InvariantCulture) ?? "null"} returned.", "function");
            for (int i = 0; i < count; i++) RequireFinite(values[i], points, i);
            progress?.Add(count);
            // The function may use its array again for the next call.
            return (double[])values.Clone();
        }

        var results = new double[count];
        void EvaluateRow(int i)
        {
            results[i] = Pointwise!(Row(points, i));
            RequireFinite(results[i], points, i);
            progress?.Add(1);
        }
        ForEachRow(count, _nWorkers, EvaluateRow);
        return results;
    }

    /// <summary>
    /// Results of a function that returns several numbers, one row per point.
    /// </summary>
    internal static double[][] EvaluateOutputs(
        Func<double[], double[]> function, double[,] points, int? nWorkers, RunningTotal? progress)
    {
        var results = new double[points.GetLength(0)][];
        int outputs = 0;
        void EvaluateRow(int i)
        {
            double[] values = function(Row(points, i)) ?? [];
            // The first result sets the length, so a wrong one stops a slow build early.
            int expected = Interlocked.CompareExchange(ref outputs, values.Length, 0);
            if (values.Length == 0 || (expected != 0 && values.Length != expected))
                throw new ArgumentException(
                    "The function must return the same number of values at every point, and at least one. " +
                    $"It returned {values.Length} at {Describe(points, i)}" +
                    (expected == 0 ? "." : $" and {expected} elsewhere."), nameof(function));
            // The function may use its array again for the next call.
            results[i] = (double[])values.Clone();
            for (int j = 0; j < values.Length; j++) RequireFinite(results[i][j], points, i, j);
            progress?.Add(1);
        }
        ForEachRow(results.Length, NormalizeNWorkers(nWorkers), EvaluateRow);
        return results;
    }

    private static void ForEachRow(int count, int? nWorkers, Action<int> evaluateRow)
    {
        if (nWorkers is null or 1)
        {
            for (int i = 0; i < count; i++) evaluateRow(i);
            return;
        }

        try
        {
            Parallel.For(0, count, new ParallelOptions { MaxDegreeOfParallelism = nWorkers.Value }, evaluateRow);
        }
        catch (AggregateException ex)
        {
            // Callers see the same exception type as in a sequential build.
            ExceptionDispatchInfo.Throw(ex.InnerExceptions[0]);
        }
    }

    /// <summary>Values at a list of points. The function gets a copy of them, and no call if there are none.</summary>
    internal double[] Evaluate(double[][] points, RunningTotal? progress)
    {
        if (points.Length == 0) return [];
        double[,] rows = NewPoints(points.Length, points[0].Length);
        for (int i = 0; i < points.Length; i++)
            for (int d = 0; d < points[i].Length; d++) rows[i, d] = points[i][d];
        return Evaluate(rows, progress);
    }

    /// <summary>The value at one point.</summary>
    internal double Evaluate(double[] point, RunningTotal? progress) => Evaluate(new[] { point }, progress)[0];

    internal static double[] Row(double[,] points, int row)
    {
        var point = new double[points.GetLength(1)];
        for (int d = 0; d < point.Length; d++) point[d] = points[row, d];
        return point;
    }

    private static void RequireFinite(double value, double[,] points, int row, int? output = null)
    {
        if (double.IsFinite(value)) return;
        throw new ArgumentException(
            string.Create(CultureInfo.InvariantCulture, $"The function returned a non-finite value ({value})") +
            (output is null ? "" : $" in result[{output}]") + " at " + Describe(points, row) + ".", "function");
    }

    private static string Describe(double[,] points, int row) => Describe(Row(points, row));

    internal static string Describe(double[] point) =>
        "[" + string.Join(", ", point.Select(x => x.ToString(CultureInfo.InvariantCulture))) + "]";
}
