using System.Text;
using System.Text.Json;

namespace ChebyshevSharp.Internal;

/// <summary>Fields that every saved JSON model has.</summary>
internal abstract class SavedModel
{
    public int JsonVersion { get; set; }
    public int NumDimensions { get; set; }
    public double[][] Domain { get; set; } = [];
    public int[] NNodes { get; set; } = [];
    public int MaxDerivativeOrder { get; set; } = 2;
    public double BuildTime { get; set; }
    public string? Descriptor { get; set; }
    public int[][]? RegisteredDerivativeOrders { get; set; }
}

internal static class ModelFile
{
    internal const int JsonVersion = 2;

    internal static void WriteJson<T>(string path, T state)
    {
        File.WriteAllBytes(path, JsonSerializer.SerializeToUtf8Bytes(state));
    }

    /// <summary>Load a model and report invalid contents as <see cref="InvalidDataException"/>.</summary>
    internal static TModel LoadJson<TState, TModel>(string path, Func<TState, TModel> restore)
        where TState : SavedModel
    {
        using var file = File.OpenRead(path);
        try
        {
            var state = JsonSerializer.Deserialize<TState>(file)
                ?? throw new InvalidDataException("The file contains no model.");
            if (state.JsonVersion > JsonVersion)
                throw new InvalidDataException(
                    $"The file uses format version {state.JsonVersion}, saved by a newer version of ChebyshevSharp. " +
                    $"This version reads up to {JsonVersion}.");
            if (state.Domain?.Length != state.NumDimensions)
                throw new InvalidDataException("Domain must hold bounds for every dimension.");
            return restore(state);
        }
        catch (Exception ex) when (ex is JsonException or ArgumentException or OverflowException)
        {
            throw new InvalidDataException($"Malformed {typeof(TModel).Name} file: {ex.Message}", ex);
        }
    }

    /// <summary>
    /// Loading rebuilds an n × n matrix per axis, so a small file with a huge n could
    /// ask for many gigabytes. Refuse more than 2 GB in total.
    /// </summary>
    internal static void CheckMatrixSize(IEnumerable<int[]> grids)
    {
        double bytes = grids.Sum(grid => grid.Sum(n => (double)n * n)) * sizeof(double);
        if (bytes > int.MaxValue)
            throw new InvalidDataException(
                $"The node counts need {bytes / 1e9:F1} GB of differentiation matrices. The limit is 2 GB.");
    }

    internal static void RestoreDerivatives(
        int[][]? saved, int numDimensions, int maxOrder, List<int[]> orders, Dictionary<TupleKey, int> ids)
    {
        foreach (int[] order in saved ?? [])
        {
            if (order?.Length != numDimensions || order.Any(o => o < 0 || o > maxOrder))
                throw new InvalidDataException(
                    $"RegisteredDerivativeOrders must hold {numDimensions} orders from 0 to {maxOrder} per entry.");
            ids[new TupleKey(order)] = orders.Count;
            orders.Add(order);
        }
    }

    internal static void WriteBinary(string path, Action<BinaryWriter> write)
    {
        using var buffer = new MemoryStream();
        using (var writer = new BinaryWriter(buffer, Encoding.UTF8, leaveOpen: true))
            write(writer);

        using var file = File.Create(path);
        buffer.WriteTo(file);
    }
}
