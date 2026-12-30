using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using Microsoft.Win32;

[assembly: AssemblyTitle("Kane3D Studio")]
[assembly: AssemblyProduct("Kane3D Studio")]
[assembly: AssemblyCompany("Tianle Guo")]
[assembly: AssemblyVersion("2.6.1.4")]
[assembly: AssemblyFileVersion("2.6.1.4")]

internal static class Engine
{
    internal const string Product = "Kane3D Studio";
    internal const string Version = "2.6.1rc4";
    internal const string Publisher = "Tianle Guo";
    private const string App = "Kane3D.exe", Remover = "Uninstall.exe";
    private const string Key = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\Kane3DStudio-2.6.1rc4";
    private static readonly StringComparer IgnoreCase = StringComparer.OrdinalIgnoreCase;

    private static string Folder(Environment.SpecialFolder id)
    {
        string path = Environment.GetFolderPath(id, Environment.SpecialFolderOption.DoNotVerify);
        if (String.IsNullOrWhiteSpace(path) || !Path.IsPathRooted(path))
            throw new IOException("Windows could not find your profile folder.");
        return Path.GetFullPath(path);
    }

    internal static string Home
    {
        get { return Path.Combine(Folder(Environment.SpecialFolder.LocalApplicationData), "Programs", Product + " " + Version); }
    }

    internal static string Executable { get { return Path.Combine(Home, App); } }
    private static string Uninstall { get { return Path.Combine(Home, Remover); } }
    private static string Link(Environment.SpecialFolder id) { return Path.Combine(Folder(id), Product + " " + Version + ".lnk"); }

    private static Stream Resource(string name)
    {
        var data = Assembly.GetExecutingAssembly().GetManifestResourceStream(name);
        if (data == null) throw new InvalidDataException("An installer component is missing.");
        return data;
    }

    private static string Hash(Stream input)
    {
        using (var sha = SHA256.Create())
            return BitConverter.ToString(sha.ComputeHash(input)).Replace("-", "").ToLowerInvariant();
    }

    private static string HashFile(string path)
    {
        using (var input = File.OpenRead(path)) return Hash(input);
    }

    // Reject junctions and links in every existing component, including the
    // final file. Missing components are normal during installation or retry.
    private static void CheckPath(string path)
    {
        for (string p = path; p != null; p = Path.GetDirectoryName(p))
        {
            try
            {
                if ((File.GetAttributes(p) & FileAttributes.ReparsePoint) != 0)
                    throw new IOException("Setup cannot use linked or redirected files in the application folder.");
            }
            catch (FileNotFoundException) {}
            catch (DirectoryNotFoundException) {}
        }
    }

    private static readonly Regex Device = new Regex(
        @"^(CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[0-9¹²³]) *(?:\.|$)",
        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

    private static string Relative(string name)
    {
        name = name.Replace('/', '\\');
        foreach (string part in name.Split('\\'))
            if (part.Length == 0 || part[0] == ' ' || part.EndsWith(" ") || part.EndsWith(".") ||
                part.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0 || Device.IsMatch(part))
                throw new InvalidDataException("Invalid filename in package.");
        if (IgnoreCase.Equals(name.Split('\\')[0], Remover))
            throw new InvalidDataException("This filename is reserved for removal.");
        return name;
    }

    private static string Child(string root, string relative)
    {
        string path = Path.GetFullPath(Path.Combine(root, Relative(relative)));
        if (!path.StartsWith(root + "\\", StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("A file would leave the installation folder.");
        return path;
    }

    private sealed class Entry
    {
        internal string Digest;
        internal long Length;
    }

    private static Dictionary<string, Entry> Manifest()
    {
        var files = new Dictionary<string, Entry>(IgnoreCase);
        using (var reader = new StreamReader(Resource("files"), new UTF8Encoding(false, true)))
        {
            string row;
            while ((row = reader.ReadLine()) != null)
            {
                string[] fields = row.Split('\t');
                if (fields.Length != 3 || fields[0].Length != 64) throw new InvalidDataException("Invalid file list.");
                files.Add(Relative(fields[2]), new Entry { Digest = fields[0], Length = Int64.Parse(fields[1]) });
            }
        }
        if (!files.ContainsKey(App) || !files.Keys.Any(p => p.StartsWith("_internal\\", StringComparison.OrdinalIgnoreCase)))
            throw new InvalidDataException("Application files are missing.");
        return files;
    }

    internal static long Size { get { return Manifest().Values.Sum(x => x.Length); } }

    // Never enumerate a user directory for deletion. Only prune empty folders
    // that are ancestors of files supplied in this package.
    private static void Prune(string root, IEnumerable<string> files)
    {
        var folders = new HashSet<string>(IgnoreCase);
        foreach (string path in files)
            for (string p = Path.GetDirectoryName(path); p != null && p.StartsWith(root + "\\", StringComparison.OrdinalIgnoreCase); p = Path.GetDirectoryName(p))
                folders.Add(p);
        foreach (string path in folders.OrderByDescending(s => s.Length))
        {
            try { CheckPath(path); Directory.Delete(path, false); }
            catch (IOException) {}
            catch (UnauthorizedAccessException) {}
        }
    }

    private static bool DeleteMatched(string path, string digest)
    {
        CheckPath(path);
        try
        {
            using (var file = File.Open(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete))
            {
                if (Hash(file) != digest) return false;
                File.Delete(path);
                return true;
            }
        }
        catch (FileNotFoundException) { return true; }
        catch (DirectoryNotFoundException) { return true; }
    }

#if SETUP
    // A null destination is used only for the read-only build verification.
    internal static void Extract(string root, Action<int, string> progress)
    {
        var files = Manifest();
        var created = new List<string>();
        long done = 0, total = Math.Max(1, files.Values.Sum(f => f.Length));
        int previous = -1;
        try
        {
            using (var archive = new ZipArchive(Resource("payload"), ZipArchiveMode.Read))
            {
                var buffer = new byte[131072];
                foreach (var item in archive.Entries)
                {
                    string name = item.FullName.Replace('/', '\\');
                    if (name.EndsWith("\\"))
                    {
                        Relative(name.Substring(0, name.Length - 1));
                        if (item.Length != 0) throw new InvalidDataException("Unexpected directory content.");
                        continue;
                    }
                    name = Relative(name);
                    Entry entry;
                    if (!files.TryGetValue(name, out entry) || item.Length != entry.Length)
                        throw new InvalidDataException("A file does not match the package list.");
                    files.Remove(name);
                    Stream output = Stream.Null;
                    if (root != null)
                    {
                        string path = Child(root, name);
                        CheckPath(path);
                        Directory.CreateDirectory(Path.GetDirectoryName(path));
                        output = File.Open(path, FileMode.CreateNew, FileAccess.Write, FileShare.None);
                        created.Add(path);
                    }
                    using (output)
                    using (var source = item.Open())
                    using (var sha = SHA256.Create())
                    {
                        int n;
                        long left = entry.Length;
                        while ((n = source.Read(buffer, 0, buffer.Length)) > 0)
                        {
                            if ((left -= n) < 0) throw new InvalidDataException("An entry exceeds its declared size.");
                            sha.TransformBlock(buffer, 0, n, buffer, 0);
                            output.Write(buffer, 0, n);
                            done += n;
                            int percent = (int)(done * 95 / total);
                            if (previous != percent)
                            {
                                progress(percent, "Installing application files");
                                previous = percent;
                            }
                        }
                        sha.TransformFinalBlock(buffer, 0, 0);
                        if (left != 0 || !IgnoreCase.Equals(BitConverter.ToString(sha.Hash).Replace("-", ""), entry.Digest))
                            throw new InvalidDataException("The package is damaged. Use a fresh copy of the installer.");
                    }
                }
                if (files.Count != 0) throw new InvalidDataException("The package is incomplete.");
            }
            using (var input = Resource("remover"))
            {
                if (input.ReadByte() != 'M' || input.ReadByte() != 'Z') throw new InvalidDataException("Invalid uninstaller.");
                input.Position = 0;
                if (root != null)
                {
                    string path = Path.Combine(root, Remover);
                    using (var output = File.Open(path, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                    {
                        created.Add(path);
                        input.CopyTo(output);
                    }
                }
            }
        }
        catch
        {
            if (root != null)
            {
                foreach (string path in created)
                {
                    try { CheckPath(path); File.Delete(path); }
                    catch (IOException) {}
                    catch (UnauthorizedAccessException) {}
                }
                Prune(root, created);
            }
            throw;
        }
    }

    // Expand the verified application into a fresh test folder. No registry
    // entries or shortcuts are created, and no application is started.
    internal static void ExtractForTest(string destination)
    {
        string root = Path.GetFullPath(destination);
        CheckPath(root);
        if (Directory.Exists(root) || File.Exists(root))
            throw new IOException("The test directory already exists.");
        Directory.CreateDirectory(root);
        Extract(root, delegate {});
    }

    private static string MakeLink(string target)
    {
        CheckPath(target);
        if (File.Exists(target) || Directory.Exists(target)) throw new IOException("A shortcut already exists.");
        string temp = Path.Combine(Path.GetDirectoryName(target), Guid.NewGuid().ToString("N") + ".lnk");
        dynamic shell = Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell", true));
        dynamic link = shell.CreateShortcut(temp);
        link.TargetPath = Executable;
        link.WorkingDirectory = Home;
        link.IconLocation = Executable + ",0";
        link.Description = Product + " " + Version;
        try
        {
            link.Save();
            string digest = HashFile(temp);
            File.Move(temp, target);
            return digest;
        }
        finally { if (File.Exists(temp)) File.Delete(temp); }
    }

    internal static string Install(bool desktop, bool menu, Action<int, string> progress)
    {
        CheckPath(Home);
        using (var old = Registry.CurrentUser.OpenSubKey(Key))
            if (old != null || Directory.Exists(Home) || File.Exists(Home))
                throw new IOException("The installation folder or app registration already exists. Uninstall this version first and move any files you kept.");

        string parent = Path.GetDirectoryName(Home);
        Directory.CreateDirectory(parent);
        string stage = Path.Combine(parent, ".k3-" + Guid.NewGuid().ToString("N").Substring(0, 12));
        if (Directory.Exists(stage)) throw new IOException("Please try again.");
        Directory.CreateDirectory(stage);
        bool extracted = false, moved = false, registered = false;
        try
        {
            Extract(stage, progress);
            extracted = true;
            progress(96, "Registering the application");
            Directory.Move(stage, Home);
            moved = true;
            using (var settings = Registry.CurrentUser.CreateSubKey(Key))
            {
                registered = true;
                settings.SetValue("DisplayName", Product + " " + Version);
                settings.SetValue("DisplayVersion", Version);
                settings.SetValue("Publisher", Publisher);
                settings.SetValue("InstallLocation", Home);
                settings.SetValue("DisplayIcon", "\"" + Executable + "\",0");
                settings.SetValue("UninstallString", "\"" + Uninstall + "\"");
                settings.SetValue("UninstallerHash", HashFile(Uninstall));
                settings.SetValue("NoModify", 1);
                settings.SetValue("NoRepair", 1);
                settings.SetValue("EstimatedSize", (int)((Size + 1023) / 1024));

                progress(98, "Finishing setup");
                bool skipped = false;
                foreach (var id in new[] { Environment.SpecialFolder.DesktopDirectory, Environment.SpecialFolder.Programs })
                {
                    if (id == Environment.SpecialFolder.DesktopDirectory ? !desktop : !menu) continue;
                    try
                    {
                        string path = Link(id), digest = MakeLink(path);
                        try { settings.SetValue(id.ToString(), digest); }
                        catch { DeleteMatched(path, digest); throw; }
                    }
                    catch (Exception) { skipped = true; }
                }
                return skipped ? "Some shortcuts were unavailable or already existed. Open the application from the installation folder." : "";
            }
        }
        catch
        {
            if (registered) Registry.CurrentUser.DeleteSubKey(Key, false);
            string folder = moved ? Home : stage;
            if (extracted)
            {
                RemoveFiles(folder, delegate {});
                using (var input = Resource("remover")) DeleteMatched(Path.Combine(folder, Remover), Hash(input));
            }
            try { CheckPath(folder); Directory.Delete(folder, false); } catch (IOException) {}
            throw;
        }
    }
#endif

    internal static int RemoveFiles(string root, Action<int, string> progress)
    {
        var files = Manifest();
        int kept = 0, previous = -1;
        long done = 0, total = Math.Max(1, files.Values.Sum(f => f.Length));
        foreach (var file in files)
        {
            if (!DeleteMatched(Child(root, file.Key), file.Value.Digest)) ++kept;
            done += file.Value.Length;
            int percent = (int)(done * 98 / total);
            if (previous != percent) { progress(percent, "Removing unchanged application files"); previous = percent; }
        }
        Prune(root, files.Keys.Select(p => Child(root, p)));
        return kept;
    }

#if REMOVE
    private static string verifiedDigest;

    internal static string Remove(Action<int, string> progress)
    {
        CheckPath(Uninstall);
        string digest = HashFile(Uninstall);
        using (var settings = Registry.CurrentUser.OpenSubKey(Key))
        {
            if (settings == null || (string)settings.GetValue("InstallLocation") != Home ||
                !IgnoreCase.Equals(Assembly.GetExecutingAssembly().Location, Uninstall) ||
                (string)settings.GetValue("UninstallerHash") != digest)
                throw new IOException("This copy does not match the registered installation.");
            foreach (var process in Process.GetProcessesByName(Path.GetFileNameWithoutExtension(App)))
                using (process)
                {
                    try
                    {
                        if (IgnoreCase.Equals(process.MainModule.FileName, Executable))
                            throw new IOException("Close Kane3D Studio before continuing.");
                    }
                    catch (InvalidOperationException) {}
                    catch (System.ComponentModel.Win32Exception) {}
                }
            int kept = RemoveFiles(Home, progress);
            foreach (var id in new[] { Environment.SpecialFolder.DesktopDirectory, Environment.SpecialFolder.Programs })
            {
                string hash = settings.GetValue(id.ToString()) as string;
                if (hash != null && !DeleteMatched(Link(id), hash)) ++kept;
            }
            bool remaining = kept > 0 || Directory.EnumerateFileSystemEntries(Home).Skip(1).Any();
            Registry.CurrentUser.DeleteSubKey(Key);
            verifiedDigest = digest;
            return remaining ? "Your added or changed files were kept." : "";
        }
    }

    // Windows locks this executable while it runs. After exit, delete only
    // this exact binary and then attempt a non-recursive empty-directory delete.
    // No paths from the user or environment are inserted into shell code.
    internal static void FinishRemoval()
    {
        if (verifiedDigest == null) throw new InvalidOperationException("Removal has not completed.");
        CheckPath(Uninstall);
        string script = @"
            $ErrorActionPreference = 'Stop'
            $p = Get-Process -Id ([int]$env:K3D_PARENT) -ErrorAction SilentlyContinue
            if ($p) { if (!$p.WaitForExit(60000)) { exit 1 } }
            $dir = $env:K3D_HOME
            $file = [IO.Path]::Combine($dir,'Uninstall.exe')
            for ($d = [IO.DirectoryInfo]$dir; $d; $d = $d.Parent) {
                if ($d.Attributes -band [IO.FileAttributes]::ReparsePoint) { exit 1 }
            }
            if ([IO.File]::GetAttributes($file) -band [IO.FileAttributes]::ReparsePoint) { exit 1 }
            $sha = [Security.Cryptography.SHA256]::Create()
            $stream = [IO.File]::Open($file, 'Open', 'Read', 'Read, Delete')
            try {
                $hash = [BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-', '')
                if ($hash -ne $env:K3D_HASH) { exit 1 }
                [IO.File]::Delete($file)
            } finally { $stream.Dispose(); $sha.Dispose() }
            try { [IO.Directory]::Delete($dir, $false) } catch [IO.IOException] {}
        ";
        var info = new ProcessStartInfo(Path.Combine(Environment.SystemDirectory, @"WindowsPowerShell\v1.0\powershell.exe"),
            "-NoLogo -NoProfile -NonInteractive -Command \"" + script + "\"");
        info.WorkingDirectory = Environment.SystemDirectory;
        info.UseShellExecute = false;
        info.CreateNoWindow = true;
        info.EnvironmentVariables["K3D_PARENT"] = Process.GetCurrentProcess().Id.ToString();
        info.EnvironmentVariables["K3D_HOME"] = Home;
        info.EnvironmentVariables["K3D_HASH"] = verifiedDigest;
        Process.Start(info).Dispose();
    }
#endif
}
