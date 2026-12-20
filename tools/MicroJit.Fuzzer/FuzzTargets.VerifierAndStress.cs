using System.Diagnostics;
using MicroJit.Ir;
using MicroJit.Runtime;

namespace MicroJit.Fuzzer;

internal static class VerifierAndStressFuzzTargets
{
    /// <summary>
    /// Suite 6: Adversarial IR Verifier fuzzing.
    /// Constructs deliberately malformed IR modules via Build(verify: false) and ensures IrVerifier.Verify
    /// ALWAYS rejects them cleanly with IrVerificationException (never crashes or silently accepts unsound windows/CFG).
    /// </summary>
    public static SuiteResult RunAdversarialVerifierFuzz(int baseSeed, int iterations, bool stopOnFirst)
    {
        var sw = Stopwatch.StartNew();
        var findings = new List<FuzzFinding>();
        long checks = 0;

        for (int iter = 0; iter < iterations; iter++)
        {
            int seed = unchecked(baseSeed + iter * 8191);
            var rng = new Random(seed);
            int caseKind = iter % 12;

            var mb = new IrModuleBuilder();
            var fn = mb.DefineFunction($"bad_{iter}", IrType.I32, IrType.I32);
            var x = fn.ArgI32(0);

            switch (caseKind)
            {
                case 0:
                {
                    // Integer overflow in window offset + access size (e.g. int.MaxValue - 2 + 8 wraps negative!)
                    var win = fn.CheckBufWindow(new BufferId(0), x, 16, writable: false);
                    int badOff = rng.Next(4) switch
                    {
                        0 => int.MaxValue,
                        1 => int.MaxValue - 3,
                        2 => int.MinValue,
                        _ => -1,
                    };
                    fn.Return(fn.WindowLoadI32(win, badOff));
                    break;
                }
                case 1:
                {
                    // Offset right at boundary + 1
                    int wLen = rng.Next(4, 24);
                    var win = fn.CheckBufWindow(new BufferId(0), x, wLen, writable: false);
                    fn.Return(fn.WindowLoadI32(win, wLen - 3));
                    break;
                }
                case 2:
                {
                    // Write through read-only window
                    var win = fn.CheckBufWindow(new BufferId(0), x, 16, writable: false);
                    fn.WindowStoreI32(win, 0, x);
                    fn.Return(x);
                    break;
                }
                case 3:
                {
                    // Non-dominating window defined inside an If branch, used after merge!
                    ValWindow leaked = default;
                    fn.If(fn.GtS(x, fn.ConstI32(0)), () =>
                    {
                        leaked = fn.CheckBufWindow(new BufferId(0), fn.ConstI32(0), 16);
                    });
                    fn.Return(fn.WindowLoadI32(leaked, 0));
                    break;
                }
                case 4:
                {
                    // Non-dominating window defined inside a loop body, used after loop exit!
                    ValWindow leaked = default;
                    var i = fn.DeclareLocalI32();
                    fn.While(() => fn.LtS(fn.LoadLocal(i), x), () =>
                    {
                        leaked = fn.CheckBufWindow(new BufferId(0), fn.ConstI32(0), 16);
                        fn.StoreLocal(i, fn.Add(fn.LoadLocal(i), fn.ConstI32(1)));
                    });
                    fn.Return(fn.WindowLoadI32(leaked, 0));
                    break;
                }
                case 5:
                {
                    // Defined label never marked
                    _ = fn.DefineLabel();
                    fn.Return(x);
                    break;
                }
                case 6:
                {
                    // Duplicate MarkLabel
                    var lbl = fn.DefineLabel();
                    fn.MarkLabel(lbl);
                    fn.MarkLabel(lbl);
                    fn.Return(x);
                    break;
                }
                case 7:
                {
                    // Missing terminator (falls off end of function)
                    _ = fn.Add(x, fn.ConstI32(1));
                    break;
                }
                case 8:
                {
                    // Non-dominating window across diamond Switch case
                    var c0 = fn.DefineLabel();
                    var c1 = fn.DefineLabel();
                    var join = fn.DefineLabel();
                    fn.Switch(x, c1, c0);
                    fn.MarkLabel(c0);
                    var w = fn.CheckBufWindow(new BufferId(0), fn.ConstI32(0), 16);
                    fn.Jump(join);
                    fn.MarkLabel(c1);
                    fn.Jump(join);
                    fn.MarkLabel(join);
                    fn.Return(fn.WindowLoadI32(w, 0));
                    break;
                }
                case 9:
                {
                    // Non-dominating SCALAR ValI32 defined inside an If branch, used after merge (uninitialized stack read!)
                    ValI32 leaked = default;
                    fn.If(fn.GtS(x, fn.ConstI32(0)), () =>
                    {
                        leaked = fn.Add(x, fn.ConstI32(42));
                    });
                    fn.Return(leaked);
                    break;
                }
                case 10:
                {
                    // Non-dominating SCALAR ValI64 defined inside a While body, used after loop exit!
                    ValI64 leaked = default;
                    var i = fn.DeclareLocalI32();
                    fn.While(() => fn.LtS(fn.LoadLocal(i), x), () =>
                    {
                        leaked = fn.Add(fn.ToI64(x), fn.ConstI64(99));
                        fn.StoreLocal(i, fn.Add(fn.LoadLocal(i), fn.ConstI32(1)));
                    });
                    fn.Return(fn.ToI32(leaked));
                    break;
                }
                default:
                {
                    // Non-dominating SCALAR ValF64 defined inside Switch case 0, used after merge!
                    var c0 = fn.DefineLabel();
                    var c1 = fn.DefineLabel();
                    var join = fn.DefineLabel();
                    fn.Switch(x, c1, c0);
                    fn.MarkLabel(c0);
                    var f = fn.Add(fn.ToF64(x), fn.ConstF64(1.5));
                    fn.Jump(join);
                    fn.MarkLabel(c1);
                    fn.Jump(join);
                    fn.MarkLabel(join);
                    fn.Return(fn.ToI32(f));
                    break;
                }
            }

            var mod = mb.Build(verify: false);
            checks++;

            try
            {
                IrVerifier.Verify(mod);
                findings.Add(new FuzzFinding("AdversarialVerifier", iter, seed,
                    $"Case {caseKind} was ACCEPTED by IrVerifier instead of throwing IrVerificationException!"));
                if (stopOnFirst) break;
            }
            catch (IrVerificationException)
            {
                // Expected!
            }
            catch (Exception ex)
            {
                findings.Add(new FuzzFinding("AdversarialVerifier", iter, seed,
                    $"Case {caseKind} threw unexpected {ex.GetType().Name} instead of IrVerificationException: {ex.Message}"));
                if (stopOnFirst) break;
            }
        }

        sw.Stop();
        return new SuiteResult("AdversarialVerifier", iterations, checks, sw.Elapsed, findings);
    }

    /// <summary>
    /// Suite 7: Memory, executable slab VMA, file descriptor, finalizer reclamation, and HandleTable leak campaign.
    /// </summary>
    public static SuiteResult RunLeakAndHandleTableStress(int baseSeed, int scale)
    {
        var sw = Stopwatch.StartNew();
        var findings = new List<FuzzFinding>();
        long checks = 0;

        // --- Part A: HandleTable randomized fuzz + generation wrap-around ABA check ---
        var rng = new Random(baseSeed);
        var table = new HandleTable(4);
        var live = new List<(ObjectHandle Handle, string Expected)>();
        var freed = new List<ObjectHandle>();

        int handleOps = 25_000 * scale;
        for (int i = 0; i < handleOps; i++)
        {
            int op = rng.Next(100);
            if (op < 45 || live.Count == 0)
            {
                string s = $"obj_{i}";
                var h = table.Alloc(s);
                live.Add((h, s));
            }
            else if (op < 75)
            {
                int idx = rng.Next(live.Count);
                var (h, exp) = live[idx];
                if (!table.TryGet(h, out var got) || !ReferenceEquals(got, exp))
                {
                    findings.Add(new FuzzFinding("LeakAndHandleTable", i, baseSeed, $"HandleTable live lookup failed for {h}"));
                    break;
                }
            }
            else if (op < 95)
            {
                int idx = rng.Next(live.Count);
                var (h, _) = live[idx];
                live.RemoveAt(idx);
                if (!table.Free(h))
                {
                    findings.Add(new FuzzFinding("LeakAndHandleTable", i, baseSeed, $"HandleTable.Free returned false for live {h}"));
                    break;
                }
                if (freed.Count < 256) freed.Add(h);
                if (table.TryGet(h, out _))
                {
                    findings.Add(new FuzzFinding("LeakAndHandleTable", i, baseSeed, $"HandleTable stale handle {h} still resolved after Free"));
                    break;
                }
            }
            else
            {
                table.Clear();
                foreach (var (h, _) in live)
                {
                    if (table.TryGet(h, out _))
                    {
                        findings.Add(new FuzzFinding("LeakAndHandleTable", i, baseSeed, $"HandleTable handle {h} survived Clear()"));
                        break;
                    }
                }
                live.Clear();
                freed.Clear();
            }
            checks++;
        }

        if (table.LiveCount != live.Count)
            findings.Add(new FuzzFinding("LeakAndHandleTable", handleOps, baseSeed, $"HandleTable.LiveCount={table.LiveCount} != expected {live.Count}"));

        // Generation wrap-around check (> 4096 cycles on slot 0)
        var wrapTable = new HandleTable(4);
        var first = wrapTable.Alloc("gen1");
        wrapTable.Free(first);
        for (int g = 0; g < 4094; g++)
        {
            var h = wrapTable.Alloc("tmp");
            if (h.Raw == 0)
            {
                findings.Add(new FuzzFinding("LeakAndHandleTable", g, baseSeed, "HandleTable produced Null handle on generation wrap!"));
                break;
            }
            wrapTable.Free(h);
        }
        checks++;

        // --- Part B: Executable slab VMA, FD, and RSS leak check across small + large + un-disposed modules ---
        if (JitCompiler.IsNativeJitSupported)
        {
            // Warm up runtime + shared scan stubs + initial slab
            CompileAndRunSmallModules(200, disposeExplicitly: true);
            ForceFullGc();

            var baseline = CaptureMemorySnapshot();

            int rounds = 4 * scale;
            int smallPerRound = 1500;   // Rotates through many 64 KB dual-mapped slabs!
            int largePerRound = 20;     // Standalone > 32 KB mmap/munmap blocks!
            int gcFinalizedPerRound = 200; // Intentionally un-disposed -> tests finalizer cleanup!

            var snapshots = new List<MemorySnapshot> { baseline };
            for (int r = 0; r < rounds; r++)
            {
                CompileAndRunSmallModules(smallPerRound, disposeExplicitly: true);
                CompileAndRunLargeStandaloneModules(largePerRound);
                CompileAndRunSmallModules(gcFinalizedPerRound, disposeExplicitly: false);
                ForceFullGc();
                snapshots.Add(CaptureMemorySnapshot());
                checks += smallPerRound + largePerRound + gcFinalizedPerRound;
            }

            var finalSnap = snapshots[^1];
            // Only the 1 currently active slab in ExecutableCodeArena.Shared (+ X64ScanStubs slab) should remain mapped!
            int slabDelta = finalSnap.MicroJitSlabMappings - baseline.MicroJitSlabMappings;
            int fdDelta = finalSnap.OpenFdCount - baseline.OpenFdCount;
            long rssDeltaMb = (finalSnap.VmRssBytes - baseline.VmRssBytes) / (1024 * 1024);

            Console.WriteLine(
                $"  [LeakCheck] Baseline: slabs={baseline.MicroJitSlabMappings}, fds={baseline.OpenFdCount}, VmRSS={baseline.VmRssBytes / (1024 * 1024)} MB | " +
                $"After {rounds} rounds ({rounds * (smallPerRound + largePerRound + gcFinalizedPerRound):N0} modules): " +
                $"slabs={finalSnap.MicroJitSlabMappings} (delta={slabDelta:+#;-#;0}), fds={finalSnap.OpenFdCount} (delta={fdDelta:+#;-#;0}), VmRSS={finalSnap.VmRssBytes / (1024 * 1024)} MB (delta={rssDeltaMb:+#;-#;0} MB)");

            if (slabDelta > 4)
            {
                findings.Add(new FuzzFinding("LeakAndHandleTable", rounds, baseSeed,
                    $"Possible executable slab leak! microjit_slab mappings grew from {baseline.MicroJitSlabMappings} to {finalSnap.MicroJitSlabMappings} (delta={slabDelta})."));
            }
            if (fdDelta > 10)
            {
                findings.Add(new FuzzFinding("LeakAndHandleTable", rounds, baseSeed,
                    $"Possible file descriptor leak! Open FDs grew from {baseline.OpenFdCount} to {finalSnap.OpenFdCount} (delta={fdDelta})."));
            }
            if (rssDeltaMb > 128)
            {
                findings.Add(new FuzzFinding("LeakAndHandleTable", rounds, baseSeed,
                    $"Possible native/managed memory leak! VmRSS grew by {rssDeltaMb} MB across {rounds} rounds."));
            }
        }

        sw.Stop();
        return new SuiteResult("LeakAndHandleTable", handleOps + (4 * scale), checks, sw.Elapsed, findings);
    }

    private static void CompileAndRunSmallModules(int count, bool disposeExplicitly)
    {
        for (int i = 0; i < count; i++)
        {
            var mb = new IrModuleBuilder();
            mb.AddConstData("microjit-const-data-leak-probe-0123456789ABCDEF"u8);
            var fn = mb.DefineFunction("f", IrType.I64, IrType.I64);
            var x = fn.ArgI64(0);
            var acc = fn.DeclareLocalI64();
            fn.StoreLocal(acc, x);
            for (int k = 0; k < 6; k++)
                fn.StoreLocal(acc, fn.Add(fn.LoadLocal(acc), fn.ConstI64(k + 1)));
            fn.Return(fn.LoadLocal(acc));

            var mod = JitCompiler.Compile(mb.Build(), null, JitBackendKind.NativeJit);
            long v = mod.GetFunction("f").InvokeI64(i);
            if (v != i + 21) throw new InvalidOperationException($"Corrupted result: {v}");
            if (disposeExplicitly) mod.Dispose();
        }
    }

    private static void CompileAndRunLargeStandaloneModules(int count)
    {
        for (int i = 0; i < count; i++)
        {
            var mb = new IrModuleBuilder();
            var fn = mb.DefineFunction("big", IrType.I64, IrType.I64);
            var acc = fn.ArgI64(0);
            // ~6000 non-imm12 adds -> > 40 KB on both x64 and ARM64 -> forces AllocateStandalone (> 32 KB threshold)
            for (int k = 0; k < 6000; k++)
                acc = fn.Add(acc, fn.ConstI64(100_001));
            fn.Return(acc);

            using var mod = JitCompiler.Compile(mb.Build(), null, JitBackendKind.NativeJit);
            if (mod.MachineCodeBytes <= 32 * 1024)
                throw new InvalidOperationException($"Expected standalone block > 32 KB, got {mod.MachineCodeBytes} bytes");
            long v = mod.GetFunction("big").InvokeI64(i);
            if (v != i + 6000L * 100_001L) throw new InvalidOperationException($"Corrupted big result: {v}");
        }
    }

    private static void ForceFullGc()
    {
        for (int i = 0; i < 3; i++)
        {
            GC.Collect(GC.MaxGeneration, GCCollectionMode.Aggressive, blocking: true, compacting: true);
            GC.WaitForPendingFinalizers();
        }
        GC.Collect(GC.MaxGeneration, GCCollectionMode.Aggressive, blocking: true, compacting: true);
    }

    private readonly record struct MemorySnapshot(int MicroJitSlabMappings, int OpenFdCount, long VmRssBytes);

    private static MemorySnapshot CaptureMemorySnapshot()
    {
        int slabs = 0;
        int fds = 0;
        long rss = Process.GetCurrentProcess().WorkingSet64;

        if (OperatingSystem.IsLinux())
        {
            try
            {
                foreach (var line in File.ReadLines("/proc/self/maps"))
                {
                    if (line.Contains("microjit_slab", StringComparison.Ordinal))
                        slabs++;
                }
            }
            catch { /* best effort */ }

            try
            {
                fds = Directory.GetFileSystemEntries("/proc/self/fd").Length;
            }
            catch { /* best effort */ }

            try
            {
                foreach (var line in File.ReadLines("/proc/self/status"))
                {
                    if (line.StartsWith("VmRSS:", StringComparison.Ordinal))
                    {
                        var parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
                        if (parts.Length >= 2 && long.TryParse(parts[1], out long kb))
                            rss = kb * 1024;
                        break;
                    }
                }
            }
            catch { /* best effort */ }
        }

        return new MemorySnapshot(slabs, fds, rss);
    }

    /// <summary>
    /// Suite 8: Multi-threaded concurrent compilation, execution, and aggressive mid-flight Dispose() stress.
    /// Verifies lock-free ref-counting in CompiledModule and thread-safe slab rotation in ExecutableCodeArena.
    /// </summary>
    public static SuiteResult RunConcurrencyStress(int baseSeed, int scale)
    {
        var sw = Stopwatch.StartNew();
        var findings = new List<FuzzFinding>();
        long checks = 0;

        if (!JitCompiler.IsNativeJitSupported)
        {
            sw.Stop();
            return new SuiteResult("ConcurrencyStress", 0, 0, sw.Elapsed, findings);
        }

        int threadCount = Math.Clamp(Environment.ProcessorCount, 4, 8);
        int durationMs = 2_000 * scale;
        var cts = new CancellationTokenSource(durationMs);
        var errors = new System.Collections.Concurrent.ConcurrentBag<string>();

        // Shared hot module slot swapped & disposed rapidly by producer threads while consumer threads execute!
        CompiledModule? sharedModule = BuildStressModule(0);
        object swapLock = new();

        var tasks = new Task[threadCount];
        for (int t = 0; t < threadCount; t++)
        {
            int tid = t;
            tasks[t] = Task.Run(() =>
            {
                var rng = new Random(unchecked(baseSeed + tid * 9973));
                int localIter = 0;
                while (!cts.IsCancellationRequested)
                {
                    localIter++;
                    try
                    {
                        if (tid % 3 == 0)
                        {
                            // Producer: compile a fresh module into the shared arena & swap/dispose old one
                            var next = BuildStressModule(localIter);
                            CompiledModule? prev;
                            lock (swapLock)
                            {
                                prev = sharedModule;
                                sharedModule = next;
                            }
                            prev?.Dispose();
                            Interlocked.Increment(ref checks);
                        }
                        else
                        {
                            // Consumer: grab current module and invoke (racing against Dispose!)
                            CompiledModule? cur;
                            lock (swapLock) { cur = sharedModule; }
                            if (cur is null) continue;

                            try
                            {
                                using var session = cur.CreateSession("stress");
                                for (int k = 0; k < 20; k++)
                                {
                                    int n = rng.Next(1, 50);
                                    long r = session.InvokeI64(n);
                                    long expected = (long)n * (n + 1) / 2;
                                    if (r != expected)
                                        errors.Add($"Thread {tid}: sum({n}) returned {r}, expected {expected}");
                                    Interlocked.Increment(ref checks);
                                }
                            }
                            catch (ObjectDisposedException)
                            {
                                // Expected race when producer disposed between read and CreateSession
                            }
                        }
                    }
                    catch (Exception ex)
                    {
                        errors.Add($"Thread {tid} iter {localIter}: unexpected {ex.GetType().Name}: {ex.Message}");
                        break;
                    }
                }
            });
        }

        Task.WaitAll(tasks);
        sharedModule?.Dispose();

        foreach (var err in errors.Take(10))
            findings.Add(new FuzzFinding("ConcurrencyStress", 0, baseSeed, err));

        sw.Stop();
        return new SuiteResult("ConcurrencyStress", threadCount, checks, sw.Elapsed, findings);
    }

    private static CompiledModule BuildStressModule(int tag)
    {
        var mb = new IrModuleBuilder();
        var fn = mb.DefineFunction("stress", IrType.I64, IrType.I64);
        var n = fn.ArgI64(0);
        var acc = fn.DeclareLocalI64();
        var i = fn.DeclareLocalI64();
        fn.StoreLocal(acc, fn.ConstI64(0));
        fn.StoreLocal(i, fn.ConstI64(1));
        fn.While(() => fn.LeS(fn.LoadLocal(i), n), () =>
        {
            fn.StoreLocal(acc, fn.Add(fn.LoadLocal(acc), fn.LoadLocal(i)));
            fn.StoreLocal(i, fn.Add(fn.LoadLocal(i), fn.ConstI64(1)));
        }, fuelPerIteration: 1);
        // Pad code size slightly based on tag so arena bump-allocations span varied alignments
        for (int p = 0; p < (tag & 7); p++)
            fn.StoreLocal(acc, fn.Add(fn.LoadLocal(acc), fn.ConstI64(0)));
        fn.Return(fn.LoadLocal(acc));
        return JitCompiler.Compile(mb.Build(), null, JitBackendKind.NativeJit);
    }
}
