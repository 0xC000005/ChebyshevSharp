namespace ChebyshevSharp.Internal;

/// <summary>
/// Counts the steps of one build, over all its parts, and passes the count on.
/// The lock keeps totals in order.
/// </summary>
internal sealed class RunningTotal : IProgress<int>
{
    private readonly IProgress<int> _inner;
    private readonly object _lock = new();
    private int _count;

    private RunningTotal(IProgress<int> inner) => _inner = inner;

    internal static RunningTotal? Of(IProgress<int>? inner) => inner switch
    {
        null => null,
        // A part of a larger build adds to the same count.
        RunningTotal total => total,
        _ => new(inner),
    };

    /// <summary>One more step. The reported value is ignored.</summary>
    public void Report(int value) => Add(1);

    internal void Add(int steps)
    {
        lock (_lock) _inner.Report(_count += steps);
    }
}
