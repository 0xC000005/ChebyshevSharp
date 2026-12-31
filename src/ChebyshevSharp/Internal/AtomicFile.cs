using System.Text;
using System.Text.Json;

namespace ChebyshevSharp.Internal;

/// <summary>Close a complete sibling file before replacing the destination.</summary>
internal static class AtomicFile
{
    private static string ResolveSaveTarget(string path)
    {
        var file = new FileInfo(path);
        if (file.LinkTarget == null) return file.FullName;
        if (OperatingSystem.IsWindows()) return file.ResolveLinkTarget(true)!.FullName;

        // On Unix, expand directory links before interpreting ".." in a link
        // target. Normalizing it against the alias can overwrite a different file.
        var pending = new Stack<string>(file.FullName.Split('/').Reverse());
        string current = "/";
        int links = 0;
        while (pending.TryPop(out var part))
        {
            if (part is "" or ".") continue;
            if (part == "..")
            {
                current = Path.GetDirectoryName(current) ?? "/";
                continue;
            }

            string next = Path.Combine(current, part);
            if (new FileInfo(next).LinkTarget is string link)
            {
                if (++links > 40) throw new IOException($"Too many symbolic links resolving '{path}'.");
                if (Path.IsPathRooted(link)) current = "/";
                foreach (var segment in link.Split('/').Reverse()) pending.Push(segment);
                continue;
            }
            if (pending.Count > 0 && !Directory.Exists(next))
                throw new DirectoryNotFoundException(next);
            current = next;
        }
        return current;
    }

    internal static void WriteJson<T>(string path, T state) =>
        Write(path, stream => JsonSerializer.Serialize(stream, state));

    internal static void WriteBinary(string path, Action<BinaryWriter> write) =>
        Write(path, stream =>
        {
            using var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
            write(writer);
        });

    private static void Write(string path, Action<Stream> write)
    {
        string target = ResolveSaveTarget(path);
        string temp = Path.Combine(Path.GetDirectoryName(target)!, Path.GetRandomFileName());
        UnixFileMode? mode = null;
        if (File.Exists(target))
        {
            // A rename only requires directory access. Check the file too.
            using var writable = File.OpenHandle(target, FileMode.Open, FileAccess.Write, FileShare.ReadWrite | FileShare.Delete);
            if (!OperatingSystem.IsWindows())
            {
                mode = File.GetUnixFileMode(writable);
                if ((mode & (UnixFileMode.UserWrite | UnixFileMode.GroupWrite | UnixFileMode.OtherWrite)) == 0)
                    throw new UnauthorizedAccessException($"Read-only destination: {target}");
            }
        }
        var options = new FileStreamOptions { Mode = FileMode.CreateNew, Access = FileAccess.Write };
        if (!OperatingSystem.IsWindows() && mode.HasValue)
            options.UnixCreateMode = UnixFileMode.UserRead | UnixFileMode.UserWrite;
        var stream = new FileStream(temp, options);
        try
        {
            using (stream)
            {
                write(stream);
                // Creation alone applies umask even for an existing destination.
                if (!OperatingSystem.IsWindows() && mode.HasValue)
                    File.SetUnixFileMode(stream.SafeFileHandle, mode.Value & (UnixFileMode)0x1FF);
            }
            File.Move(temp, target, overwrite: true);
        }
        catch
        {
            File.Delete(temp);
            throw;
        }
    }
}
