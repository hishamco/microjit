using System.Diagnostics;
using System.Text;
using System.Text.RegularExpressions;
using MicroJit.Sample.Regine;
using MicroJit.Runtime;
using Regine;
using Regine.Analysis;
using Regine.Bytecode;
using Regine.Parser;

// Use Regine's exact ~45 KB benchmark corpus!
static string BuildCorpus()
{
    var sb = new StringBuilder(60_000);
    string[] lines =
    [
        "2026-12-13 10:15:42 INFO  [auth-svc] User alice.smith+prod@example-corp.co.uk logged in from 192.168.10.42 in 12ms",
        "2026-12-13 10:15:43 WARN  [gateway] Slow request GET https://api.example.com/v2/orders?limit=50&sort=desc status=200",
        "2026-12-13 10:15:44 INFO  [billing] Charged $149.95 to order \"ORD-994821-XYZ\" for customer bob_jones@acme.org",
        "2026-12-13 10:15:45 DEBUG [parser] Payload: <div class=\"card\"><span>Hello World</span></div> latency=4ms",
        "2026-12-13 10:15:46 ERROR [worker] Retry failed for host 10.240.88.199 ref=https://status.internal.net/inc/404",
        "The quick brown fox jumps over the lazy dog while Inspector Lestrade reviews case notes in London.",
        "Configuration: max_connections = 256, timeout_ms = 5000, retry_policy = exponential, region = us-west-2.",
        "In the shadows of Baker Street, Dr. Watson observed a peculiar telegram sent to Moriarty at midnight.",
    ];
    for (int rep = 0; rep < 60; rep++)
    {
        foreach (var line in lines)
        {
            sb.Append(line);
            sb.Append('\n');
        }
    }
    sb.Append("2026-12-31 23:59:59 INFO [final] Sherlock Holmes solved the mystery at final.boss@bakerstreet.uk for $999.00!\n");
    return sb.ToString();
}

string corpus = BuildCorpus();

(string Name, string Pattern)[] workloads =
[
    ("IsoDate", @"(\d{4})-(\d{2})-(\d{2})"),
    ("Email", @"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"),
    ("Url", @"https?://[^\s/$.?#].[^\s]*"),
    ("WordRun", @"\b\w+\b"),
    ("JsonString", @"""([^""\\]|\\.)*"""),
    ("LookbehindPrice", @"(?<=\$)\d+(?:\.\d{2})?"),
];

Console.WriteLine($"=== Regine + MicroJit Benchmark (Corpus = {corpus.Length:N0} chars, 100% NativeAOT-compatible) ===");
Console.WriteLine($"{"Workload",-16} | {"Matches",7} | {"Tier0 Interp (AOT)",18} | {"MicroJit x64 (AOT)",18} | {"Regine IL (JIT)",15} | {".NET Compiled",13} | {"vs AOT Tier0",12}");
Console.WriteLine(new string('-', 118));

Span<char> bt = stackalloc char[512];

foreach (var (name, pattern) in workloads)
{
    var parsed = RegExpParser.Parse(pattern.AsSpan(), RegExpFlags.None);
    var analyzed = RegExpAnalyzer.Analyze(parsed);
    var bytecode = BytecodeCompiler.Compile(analyzed);

    using var mj = RegineMicroJitCompiler.TryCompileCountMatches(bytecode, JitBackendKind.NativeJit);
    if (mj is null)
    {
        Console.WriteLine($"{name,-16} | SKIPPED (unsupported bytecode)");
        continue;
    }

    var reInterp = new RegExp(pattern, "g", new RegExpOptions { ExecutionMode = RegExpExecutionMode.Interpreted });
    var reIl = new RegExp(pattern, "g", new RegExpOptions { ExecutionMode = RegExpExecutionMode.Compiled });
    var dotNetRx = new Regex(pattern, RegexOptions.Compiled);

    // Correctness verification
    int cInterp = reInterp.Count(corpus);
    int cIl = reIl.Count(corpus);
    int cMj = mj.CountMatches(corpus);
    int cNet = dotNetRx.Count(corpus);

    if (cMj != cInterp || cMj != cIl || cMj != cNet)
        throw new Exception($"Mismatch on {name}: Interp={cInterp}, IL={cIl}, MicroJit={cMj}, .NET={cNet}");

    // Warmup
    for (int i = 0; i < 20; i++)
    {
        _ = reInterp.Count(corpus);
        _ = reIl.Count(corpus);
        _ = mj.CountMatches(corpus);
        _ = dotNetRx.Count(corpus);
    }

    const int iters = 200;

    var swInterp = Stopwatch.StartNew();
    for (int i = 0; i < iters; i++) _ = reInterp.Count(corpus);
    swInterp.Stop();

    var swMj = Stopwatch.StartNew();
    using (var session = mj.CreateSession())
    {
        for (int i = 0; i < iters; i++)
        {
            if (mj.UsesBacktrackBuffer) _ = session.InvokeWithCharsReadAndWrite(corpus, bt);
            else _ = session.InvokeWithReadOnlyChars(corpus);
        }
    }
    swMj.Stop();

    var swIl = Stopwatch.StartNew();
    for (int i = 0; i < iters; i++) _ = reIl.Count(corpus);
    swIl.Stop();

    var swNet = Stopwatch.StartNew();
    for (int i = 0; i < iters; i++) _ = dotNetRx.Count(corpus);
    swNet.Stop();

    double usInterp = swInterp.Elapsed.TotalMicroseconds / iters;
    double usMj = swMj.Elapsed.TotalMicroseconds / iters;
    double usIl = swIl.Elapsed.TotalMicroseconds / iters;
    double usNet = swNet.Elapsed.TotalMicroseconds / iters;
    double speedup = usInterp / usMj;

    Console.WriteLine($"{name,-16} | {cMj,7} | {usInterp,15:F1} us | {usMj,15:F1} us | {usIl,12:F1} us | {usNet,10:F1} us | {speedup,10:F2}x");
}

// Cold compile-time comparison on Email + IsoDate
Console.WriteLine();
Console.WriteLine("=== Cold Compile Time Comparison (Email pattern, 200x) ===");
const string emailPat = @"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}";
var emailAnalyzed = RegExpAnalyzer.Analyze(RegExpParser.Parse(emailPat.AsSpan(), RegExpFlags.None));
var emailBc = BytecodeCompiler.Compile(emailAnalyzed);

// Warmup
using (var _ = RegineMicroJitCompiler.TryCompileCountMatches(emailBc)) { }
_ = new RegExp(emailPat, "g", new RegExpOptions { ExecutionMode = RegExpExecutionMode.Compiled, UseCache = false });

const int compRuns = 200;
var swCompMj = Stopwatch.StartNew();
for (int i = 0; i < compRuns; i++)
{
    using var m = RegineMicroJitCompiler.TryCompileCountMatches(emailBc)!;
}
swCompMj.Stop();

var swCompIl = Stopwatch.StartNew();
for (int i = 0; i < compRuns; i++)
{
    _ = new RegExp(emailPat, "g", new RegExpOptions { ExecutionMode = RegExpExecutionMode.Compiled, UseCache = false });
}
swCompIl.Stop();

Console.WriteLine($"  MicroJit x64 compile: {swCompMj.Elapsed.TotalMicroseconds / compRuns:F1} us/pattern | Regine DynamicMethod IL compile: {swCompIl.Elapsed.TotalMicroseconds / compRuns:F1} us/pattern ({swCompIl.Elapsed.TotalMicroseconds / swCompMj.Elapsed.TotalMicroseconds:F1}x faster)");
