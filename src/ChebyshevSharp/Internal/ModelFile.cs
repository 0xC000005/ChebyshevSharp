using System.Text;
using System.Text.Json;

namespace ChebyshevSharp.Internal;

internal static class ModelFile
{
    internal static void WriteJson<T>(string path, T state)
    {
        File.WriteAllBytes(path, JsonSerializer.SerializeToUtf8Bytes(state));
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
