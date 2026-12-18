#:property TargetFramework=net10.0
#:property Nullable=enable
#:property ImplicitUsings=enable
#:property PublishAot=false

// Prints the SemVer preview version for packages built from main.
//
// Reads release tags (v<major>.<minor>.<patch>[-<prerelease>]) on stdin and takes the
// highest one by SemVer precedence:
// - before any release tag exists: <default_version>-preview.<run number> (default 0.1.0);
// - after a release like v0.1.0: 0.1.1-preview.<run number>;
// - after a prerelease like v0.2.0-beta.1: 0.2.0-beta.1.preview.<run number>.
//
// Usage:
//   git ls-remote --tags --refs origin 'v*' | sed 's|.*refs/tags/||' | dotnet run .github/scripts/preview-version.cs -- <run number> [default_version]

using System.Text.RegularExpressions;

if (args.Length is < 1 or > 2 || !args[0].All(char.IsAsciiDigit) || args[0].Length == 0)
{
    Console.Error.WriteLine("usage: dotnet run preview-version.cs -- <run number> [default_version] < tags");
    return 1;
}

string run = args[0];
string defaultVersion = args.Length == 2 ? args[1] : "0.1.0";

var tagRegex = new Regex(@"^v(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$", RegexOptions.CultureInvariant);
var versions = new List<SemVerTag>();

string? line;
while ((line = Console.In.ReadLine()) is not null)
{
    var m = tagRegex.Match(line.Trim());
    if (!m.Success) continue;
    versions.Add(new SemVerTag(
        int.Parse(m.Groups[1].ValueSpan),
        int.Parse(m.Groups[2].ValueSpan),
        int.Parse(m.Groups[3].ValueSpan),
        m.Groups[4].Success ? m.Groups[4].Value : null));
}

if (versions.Count == 0)
{
    Console.WriteLine($"{defaultVersion}-preview.{run}");
    return 0;
}

versions.Sort();
var best = versions[^1];
Console.WriteLine(best.Prerelease is null
    ? $"{best.Major}.{best.Minor}.{best.Patch + 1}-preview.{run}"
    : $"{best.Major}.{best.Minor}.{best.Patch}-{best.Prerelease}.preview.{run}");
return 0;

sealed record SemVerTag(int Major, int Minor, int Patch, string? Prerelease) : IComparable<SemVerTag>
{
    public int CompareTo(SemVerTag? other)
    {
        if (other is null) return 1;
        int c = Major.CompareTo(other.Major);
        if (c != 0) return c;
        c = Minor.CompareTo(other.Minor);
        if (c != 0) return c;
        c = Patch.CompareTo(other.Patch);
        if (c != 0) return c;

        // A release (Prerelease == null) sorts above its prereleases.
        if (Prerelease is null && other.Prerelease is null) return 0;
        if (Prerelease is null) return 1;
        if (other.Prerelease is null) return -1;

        var a = Prerelease.Split('.');
        var b = other.Prerelease.Split('.');
        int len = Math.Min(a.Length, b.Length);
        for (int i = 0; i < len; i++)
        {
            bool aNum = long.TryParse(a[i], out long ai);
            bool bNum = long.TryParse(b[i], out long bi);
            c = (aNum, bNum) switch
            {
                (true, true) => ai.CompareTo(bi),
                (true, false) => -1, // numeric identifiers always have lower precedence than non-numeric
                (false, true) => 1,
                (false, false) => string.CompareOrdinal(a[i], b[i]),
            };
            if (c != 0) return c;
        }
        return a.Length.CompareTo(b.Length);
    }
}
