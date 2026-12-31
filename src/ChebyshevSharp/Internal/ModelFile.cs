using System.Text;
using System.Text.Json;

namespace ChebyshevSharp.Internal;

internal static class ModelFile
{
    internal static void WriteJson<T>(string path, T state)
    {
        ValidatePath(path);
        File.WriteAllBytes(path, JsonSerializer.SerializeToUtf8Bytes(state));
    }

    internal static void WriteBinary(string path, Action<BinaryWriter> write)
    {
        ValidatePath(path);
        using var buffer = new MemoryStream();
        using (var writer = new BinaryWriter(buffer, Encoding.UTF8, leaveOpen: true))
            write(writer);

        using var file = File.Create(path);
        buffer.WriteTo(file);
    }

    private static void ValidatePath(string path)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        // .NET can collapse "link/.." before the OS follows the directory link.
        if (Path.GetFileName(path) is "" or "." ||
            path.Split([Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar]).Contains(".."))
            throw new IOException("Specify a model filename without '..' path components.");
    }
}
