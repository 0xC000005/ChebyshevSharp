using System.Text;
using System.Text.Json;
using Microsoft.Win32.SafeHandles;
using Mono.Unix;
using Mono.Unix.Native;

namespace ChebyshevSharp.Internal;

/// <summary>Close a complete sibling file before replacing the destination.</summary>
internal static class AtomicFile
{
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
        ArgumentException.ThrowIfNullOrEmpty(path);
        if (path.Contains('\0')) throw new ArgumentException("Invalid save path.", nameof(path));
        if (!OperatingSystem.IsWindows())
        {
            WriteUnix(path, write);
            return;
        }

        var file = new FileInfo(path);
        string target = file.LinkTarget == null ? file.FullName : file.ResolveLinkTarget(true)!.FullName;
        bool replacing = File.Exists(target);
        if (replacing)
        {
            using var writable = File.OpenHandle(target, FileMode.Open, FileAccess.Write, FileShare.ReadWrite | FileShare.Delete);
        }
        string temp = Path.Combine(Path.GetDirectoryName(target)!, Path.GetRandomFileName());
        var stream = new FileStream(temp, FileMode.CreateNew, FileAccess.Write);
        try
        {
            using (stream) write(stream);
            // ReplaceFile on Windows supports readers that share delete access.
            if (replacing) File.Replace(temp, target, null);
            else File.Move(temp, target);
        }
        catch
        {
            File.Delete(temp);
            throw;
        }
    }

    [System.Runtime.Versioning.UnsupportedOSPlatform("windows")]
    private static void WriteUnix(string path, Action<Stream> write)
    {
        // Let the OS traverse the original directory path, including symlinks
        // before "..". Only a link at the final name needs special handling.
        string target = path;
        for (int links = 0; UnixPath.TryReadLink(target) is { Length: > 0 } link; links++)
        {
            if (links >= 40) throw new IOException($"Too many symbolic links resolving '{path}'.");
            target = Path.Combine(Path.GetDirectoryName(target)!, link);
        }

        FilePermissions? mode = null;
        if (Syscall.lstat(target, out var info) == 0)
        {
            if ((info.st_mode & FilePermissions.S_IFMT) != FilePermissions.S_IFREG)
                throw new IOException($"Expected a regular file: {target}");
            mode = info.st_mode & FilePermissions.ACCESSPERMS;
            if ((mode & (FilePermissions.S_IWUSR | FilePermissions.S_IWGRP | FilePermissions.S_IWOTH)) == 0 ||
                Syscall.access(target, AccessModes.W_OK) != 0)
                throw new UnauthorizedAccessException($"Read-only destination: {target}");
        }
        else if (Stdlib.GetLastError() != Errno.ENOENT)
            throw new IOException($"Cannot inspect '{target}': {Stdlib.GetLastError()}");

        string temp = Path.Combine(Path.GetDirectoryName(target)!, Path.GetRandomFileName());
        const OpenFlags flags = OpenFlags.O_WRONLY | OpenFlags.O_CREAT | OpenFlags.O_EXCL | OpenFlags.O_CLOEXEC;
        int fd = Syscall.open(temp, flags, mode.HasValue ? FilePermissions.S_IRUSR | FilePermissions.S_IWUSR : FilePermissions.DEFFILEMODE);
        if (fd < 0) throw new IOException($"Cannot create temporary file for '{target}': {Stdlib.GetLastError()}");
        try
        {
            using (var handle = new SafeFileHandle((IntPtr)fd, ownsHandle: true))
            using (var stream = new FileStream(handle, FileAccess.Write))
            {
                write(stream);
                if (mode.HasValue) File.SetUnixFileMode(handle, (UnixFileMode)mode.Value);
            }
            if (Stdlib.rename(temp, target) != 0)
                throw new IOException($"Cannot replace '{target}': {Stdlib.GetLastError()}");
        }
        catch
        {
            Syscall.unlink(temp);
            throw;
        }
    }
}
