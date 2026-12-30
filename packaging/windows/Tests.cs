#if TEST
using System;
using System.IO;

internal static class Tests
{
    static void Require(bool ok)
    {
        if (!ok) throw new Exception("Installer test failed");
    }

    static void Main()
    {
        // Only use the build's private mock directory. No system integration.
        string folder = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "mock");
        string exe = Path.Combine(folder, "Kane3D.exe");
        string lib = Path.Combine(folder, "_internal", "lib.dll");
        string output = Path.Combine(folder, "my results.txt");
        Directory.CreateDirectory(folder);
        File.WriteAllText(exe, "existing");
        bool stopped = false;
        try { Engine.Extract(folder, delegate {}); }
        catch (IOException) { stopped = true; }
        Require(stopped && File.ReadAllText(exe) == "existing");
        File.Delete(exe);
        Engine.Extract(folder, delegate {});
        Require(File.ReadAllText(exe) == "sample" && File.ReadAllText(lib) == "library");
        Require(File.Exists(Path.Combine(folder, "Uninstall.exe")));
        File.WriteAllText(lib, "my changes");
        File.WriteAllText(output, "my outputs");
        Require(Engine.RemoveFiles(folder, delegate {}) == 1 && !File.Exists(exe));
        Require(File.ReadAllText(lib) == "my changes" && File.ReadAllText(output) == "my outputs");
        File.WriteAllText(lib, "library");
        Require(Engine.RemoveFiles(folder, delegate {}) == 0 && !Directory.Exists(Path.GetDirectoryName(lib)));
        Console.WriteLine("Mock extraction, overwrite protection, removal, preservation and retry passed.");
    }
}
#endif
