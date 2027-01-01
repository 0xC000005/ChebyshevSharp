namespace ChebyshevSharp.Internal;

/// <summary>
/// Counts the reports it receives and passes the count on, so the steps of one build form a
/// single running total. The reported values are ignored. The lock keeps totals in order.
/// </summary>
internal sealed class RunningTotal : IProgress<int>
{
    private readonly IProgress<int> _inner;
    private readonly object _lock = new();
    private int _count;

    private RunningTotal(IProgress<int> inner) => _inner = inner;

    internal static RunningTotal? Of(IProgress<int>? inner) => inner is null ? null : new(inner);

    public void Report(int value)
    {
        lock (_lock) _inner.Report(++_count);
    }
}

/// <summary>
/// Build-time helpers for parallel function evaluation and progress reporting.
/// Phase 6: <c>nWorkers</c> ctor kwarg + <see cref="System.IProgress{T}"/> wiring.
/// Mirrors PyChebyshev <c>_parallel.py</c> (v0.19.0).
/// </summary>
internal static class ParallelBuild
{
    /// <summary>
    /// Validate and normalize the user-supplied <c>nWorkers</c> ctor kwarg.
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

    /// <summary>Call the function. NaN and infinity are errors that name the point.</summary>
    internal static double FiniteValue(Func<double[], double> function, double[] point)
    {
        double value = function(point);
        if (!double.IsFinite(value))
            throw new ArgumentException(
                string.Create(System.Globalization.CultureInfo.InvariantCulture,
                    $"The function returned a non-finite value ({value}) at [") +
                string.Join(", ", point.Select(x => x.ToString(System.Globalization.CultureInfo.InvariantCulture))) + "].",
                nameof(function));
        return value;
    }

    /// <summary>
    /// Evaluate <paramref name="function"/> at every <paramref name="points"/> entry,
    /// optionally in parallel via <see cref="System.Threading.Tasks.Parallel.For(int, int, System.Action{int})"/>,
    /// optionally reporting to <paramref name="progress"/> after each successful evaluation.
    /// </summary>
    /// <param name="function">Picklable-equivalent in Python; here, must be thread-safe when <paramref name="effectiveWorkers"/> is non-null.</param>
    /// <param name="points">Flat array of input points.</param>
    /// <param name="effectiveWorkers">Already normalized via <see cref="NormalizeNWorkers"/>; null = sequential.</param>
    /// <param name="progress">Optional running total; receives one report per evaluation.</param>
    /// <returns>Result array of length <c>points.Length</c>.</returns>
    internal static double[] EvaluateInParallel(
        Func<double[], double> function,
        double[][] points,
        int? effectiveWorkers,
        RunningTotal? progress)
    {
        var results = new double[points.Length];
        if (effectiveWorkers is null or 1)
        {
            for (int i = 0; i < points.Length; i++)
            {
                results[i] = FiniteValue(function, points[i]);
                progress?.Report(1);
            }
            return results;
        }

        var opts = new System.Threading.Tasks.ParallelOptions
        {
            MaxDegreeOfParallelism = effectiveWorkers.Value,
        };
        try
        {
            System.Threading.Tasks.Parallel.For(0, points.Length, opts, i =>
            {
                results[i] = FiniteValue(function, points[i]);
                progress?.Report(1);
            });
        }
        catch (AggregateException ex)
        {
            // Callers see the same exception type as in a sequential build.
            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(ex.InnerExceptions[0]);
        }
        return results;
    }
}
