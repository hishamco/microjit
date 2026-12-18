#:property TargetFramework=net10.0
#:property Nullable=enable
#:property ImplicitUsings=enable
#:property PublishAot=false

// Renders the SVG masters in assets/ at 2x pixel density using headless Chrome/Chromium/Edge.
// Usage: dotnet run assets/render.cs

using System.Diagnostics;

string root = Path.GetDirectoryName(Path.GetFullPath("assets/logo.svg"))!;
if (!File.Exists(Path.Combine(root, "logo.svg")))
{
    Console.Error.WriteLine("Run from repository root: dotnet run assets/render.cs");
    return 1;
}

string? browser = FindBrowser();
if (browser is null)
{
    Console.Error.WriteLine("No headless Chromium browser found (tried google-chrome, chromium, chromium-browser, msedge).");
    return 1;
}

(string Source, string Output, int Width, int Height)[] targets =
[
    ("banner.svg", "banner.png", 1200, 360),
    ("logo.svg", "logo.png", 512, 512),
    ("logo.svg", "icon.png", 128, 128),
];

string tempDir = Path.Combine(Path.GetTempPath(), $"microjit-render-{Guid.NewGuid():N}");
Directory.CreateDirectory(tempDir);

try
{
    foreach (var (source, output, width, height) in targets)
    {
        string svg = File.ReadAllText(Path.Combine(root, source));
        string htmlPath = Path.Combine(tempDir, $"{Path.GetFileNameWithoutExtension(output)}.html");
        string html = $$"""
            <!doctype html>
            <html>
            <head>
              <meta charset="utf-8">
              <style>
                html, body { margin: 0; padding: 0; width: {{width}}px; height: {{height}}px; overflow: hidden; background: transparent; }
                svg { display: block; width: {{width}}px; height: {{height}}px; }
              </style>
            </head>
            <body>{{svg}}</body>
            </html>
            """;
        File.WriteAllText(htmlPath, html);

        string outPath = Path.Combine(root, output);
        var psi = new ProcessStartInfo(browser)
        {
            RedirectStandardError = true,
            RedirectStandardOutput = true,
        };
        psi.ArgumentList.Add("--headless=new");
        psi.ArgumentList.Add("--disable-gpu");
        psi.ArgumentList.Add("--no-sandbox");
        psi.ArgumentList.Add("--hide-scrollbars");
        psi.ArgumentList.Add("--default-background-color=00000000");
        psi.ArgumentList.Add("--force-device-scale-factor=2");
        psi.ArgumentList.Add($"--window-size={width},{height}");
        psi.ArgumentList.Add($"--screenshot={outPath}");
        psi.ArgumentList.Add(new Uri(htmlPath).AbsoluteUri);

        using var proc = Process.Start(psi)!;
        string stderr = proc.StandardError.ReadToEnd();
        proc.WaitForExit();
        if (proc.ExitCode != 0 || !File.Exists(outPath))
        {
            Console.Error.WriteLine($"Failed rendering {output} (exit {proc.ExitCode}):\n{stderr}");
            return 1;
        }

        Console.WriteLine($"Rendered {output}: {width * 2} x {height * 2} ({width} x {height} at 2x)");
    }
    return 0;
}
finally
{
    try { Directory.Delete(tempDir, recursive: true); } catch { }
}

static string? FindBrowser()
{
    string[] candidates =
    [
        "google-chrome",
        "chromium",
        "chromium-browser",
        "msedge",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        @"C:\Program Files\Google\Chrome\Application\chrome.exe",
        @"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ];

    foreach (string candidate in candidates)
    {
        if (Path.IsPathRooted(candidate))
        {
            if (File.Exists(candidate)) return candidate;
            continue;
        }
        try
        {
            var psi = new ProcessStartInfo(OperatingSystem.IsWindows() ? "where" : "which", candidate)
            {
                RedirectStandardOutput = true,
                RedirectStandardError = true,
            };
            using var p = Process.Start(psi);
            string? path = p?.StandardOutput.ReadLine();
            p?.WaitForExit();
            if (p?.ExitCode == 0 && !string.IsNullOrWhiteSpace(path))
                return path.Trim();
        }
        catch { }
    }
    return null;
}
