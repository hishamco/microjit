using System.Diagnostics;
using MicroJit.Runtime;

namespace MicroJit.Fuzzer;

internal static class Program
{
    public static int Main(string[] args)
    {
        int seed = 20261218;
        int scale = 1;
        string suite = "all";
        bool stopOnFirst = false;

        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--seed" when i + 1 < args.Length:
                    seed = int.Parse(args[++i]);
                    break;
                case "--scale" when i + 1 < args.Length:
                    scale = Math.Max(1, int.Parse(args[++i]));
                    break;
                case "--suite" when i + 1 < args.Length:
                    suite = args[++i].ToLowerInvariant();
                    break;
                case "--stop-on-first":
                    stopOnFirst = true;
                    break;
                case "--help" or "-h":
                    PrintUsage();
                    return 0;
                default:
                    Console.Error.WriteLine($"Unknown argument: {args[i]}");
                    PrintUsage();
                    return 2;
            }
        }

        Console.WriteLine($"MicroJit Fuzz & Stress Campaign");
        Console.WriteLine($"  Seed: {seed} | Scale: {scale}x | Suite: {suite} | NativeJit: {JitCompiler.IsNativeJitSupported}");
        Console.WriteLine();

        var totalSw = Stopwatch.StartNew();
        var results = new List<SuiteResult>();

        bool Run(string name) => suite == "all" || suite == name;

        if (Run("scalar") || Run("diff"))
            results.Add(RunAndPrint(() => DifferentialFuzzTargets.RunMixedScalarAndEdgeFuzz(seed, 1000 * scale, stopOnFirst)));

        if (Run("buffer") || Run("diff"))
            results.Add(RunAndPrint(() => DifferentialFuzzTargets.RunBufferAndWindowFuzz(seed + 1, 500 * scale, stopOnFirst)));

        if (Run("simd") || Run("diff"))
            results.Add(RunAndPrint(() => DifferentialFuzzTargets.RunSimdScanFuzz(seed + 2, 600 * scale, stopOnFirst)));

        if (Run("cf") || Run("diff"))
            results.Add(RunAndPrint(() => DifferentialFuzzTargets.RunControlFlowCallsAndHelpersFuzz(seed + 3, 250 * scale, stopOnFirst)));

        if (Run("f64") || Run("diff"))
            results.Add(RunAndPrint(() => DifferentialFuzzTargets.RunDirectF64AndTranscendentalsFuzz(seed + 8, 500 * scale, stopOnFirst)));

        if (Run("crossarch"))
            results.Add(RunAndPrint(() => DifferentialFuzzTargets.RunCrossArchEmitterFuzz(seed + 4, 200 * scale, stopOnFirst)));

        if (Run("verifier"))
            results.Add(RunAndPrint(() => VerifierAndStressFuzzTargets.RunAdversarialVerifierFuzz(seed + 5, 450 * scale, stopOnFirst)));

        if (Run("leaks"))
            results.Add(RunAndPrint(() => VerifierAndStressFuzzTargets.RunLeakAndHandleTableStress(seed + 6, scale)));

        if (Run("concurrency"))
            results.Add(RunAndPrint(() => VerifierAndStressFuzzTargets.RunConcurrencyStress(seed + 7, scale)));

        totalSw.Stop();

        long totalChecks = results.Sum(r => r.Checks);
        int totalFindings = results.Sum(r => r.Findings.Count);

        Console.WriteLine();
        Console.WriteLine($"=== Campaign Summary ({totalSw.Elapsed.TotalSeconds:F2}s, {totalChecks:N0} checks) ===");
        if (totalFindings == 0)
        {
            Console.WriteLine("ALL SUITES PASSED — 0 findings.");
            return 0;
        }

        Console.WriteLine($"FOUND {totalFindings} ISSUE(S):");
        foreach (var r in results)
        {
            foreach (var f in r.Findings.Take(10))
                Console.WriteLine($"  [{f.Suite} iter={f.Iteration} seed={f.Seed}] {f.Summary}");
            if (r.Findings.Count > 10)
                Console.WriteLine($"  [{r.Name}] ... and {r.Findings.Count - 10} more.");
        }
        return 1;
    }

    private static SuiteResult RunAndPrint(Func<SuiteResult> runner)
    {
        var r = runner();
        string status = r.Findings.Count == 0 ? "PASS" : $"FAIL ({r.Findings.Count} findings)";
        Console.WriteLine($"[{status}] {r.Name,-24} | {r.Iterations,8:N0} iters | {r.Checks,10:N0} checks | {r.Elapsed.TotalSeconds,5:F2}s");
        return r;
    }

    private static void PrintUsage()
    {
        Console.WriteLine("Usage: dotnet run -c Release --project tools/MicroJit.Fuzzer -- [options]");
        Console.WriteLine("  --seed <int>          Base PRNG seed (default: 20261218)");
        Console.WriteLine("  --scale <int>         Iteration/duration multiplier (default: 1)");
        Console.WriteLine("  --suite <name>        all | diff | scalar | buffer | simd | cf | f64 | crossarch | verifier | leaks | concurrency");
        Console.WriteLine("  --stop-on-first       Stop a suite on its first finding");
    }
}
