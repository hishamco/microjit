using System.Collections.Immutable;
using System.Runtime.CompilerServices;
using MicroJit.Expressions;
using MicroJit.Ir;
using MicroJit.Runtime;
using Xunit;

namespace MicroJit.Tests;

public sealed class HighDensityFrontendTests
{
    // =========================================================================
    // Proposal 1: IrOp.CopyDataToBuf
    // =========================================================================

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void CopyDataToBuf_CopiesExactBytesAcrossAllVectorAndTailLengths(JitBackendKind backend)
    {
        int[] lengths = [0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 95, 96, 97, 127, 128, 129, 255, 4096, 16384];
        const int maxLen = 16384;
        const int srcPad = 13; // Intentionally unaligned source offset
        const int dstPad = 7;  // Intentionally unaligned destination offset

        byte[] sourceBlob = new byte[srcPad + maxLen + 19];
        for (int i = 0; i < sourceBlob.Length; i++)
            sourceBlob[i] = (byte)((i * 37 + 11) & 0xFF);

        var mb = new IrModuleBuilder();
        var dataId = mb.AddConstData(sourceBlob);
        var fn = mb.DefineFunction("copy", IrType.I32, IrType.I32, IrType.I32, IrType.I32);
        fn.CopyDataToBuf(new BufferId(0), fn.ArgI32(0), dataId, fn.ArgI32(1), fn.ArgI32(2));
        fn.Return(fn.ArgI32(2));

        using var mod = JitCompiler.Compile(mb.Build(), null, backend);
        using var session = mod.CreateSession("copy");

        byte[] dest = new byte[dstPad + maxLen + 17];
        foreach (int len in lengths)
        {
            const byte sentinel = 0xA5;
            dest.AsSpan().Fill(sentinel);

            int copied = (int)session.InvokeWithBytes(dest, dstPad, srcPad, len);
            Assert.Equal(len, copied);

            // Guard bytes before dstPad must be untouched
            for (int i = 0; i < dstPad; i++)
                Assert.Equal(sentinel, dest[i]);

            // Copied range must match sourceBlob bit-for-bit
            Assert.True(
                dest.AsSpan(dstPad, len).SequenceEqual(sourceBlob.AsSpan(srcPad, len)),
                $"Mismatch for len={len} on backend={backend}");

            // Guard bytes after dstPad + len must be untouched
            for (int i = dstPad + len; i < dest.Length; i++)
                Assert.Equal(sentinel, dest[i]);
        }
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void CopyDataToBuf_TrapsWithExactOrderingOnAllInvalidInputs(JitBackendKind backend)
    {
        byte[] blob = [1, 2, 3, 4, 5, 6, 7, 8];

        var mb = new IrModuleBuilder();
        var dataId = mb.AddConstData(blob);

        var fnBuf0 = mb.DefineFunction("copy0", IrType.I32, IrType.I32, IrType.I32, IrType.I32);
        fnBuf0.CopyDataToBuf(new BufferId(0), fnBuf0.ArgI32(0), dataId, fnBuf0.ArgI32(1), fnBuf0.ArgI32(2));
        fnBuf0.Return(fnBuf0.ConstI32(1));

        var fnBadBuf = mb.DefineFunction("copy_bad_buf", IrType.I32);
        fnBadBuf.CopyDataToBuf(new BufferId(1), fnBadBuf.ConstI32(0), dataId, fnBadBuf.ConstI32(0), fnBadBuf.ConstI32(4));
        fnBadBuf.Return(fnBadBuf.ConstI32(1));

        using var mod = JitCompiler.Compile(mb.Build(), null, backend);
        var copy0 = mod.GetFunction("copy0");
        var badBuf = mod.GetFunction("copy_bad_buf");

        byte[] rwBuf = new byte[8];
        byte[] roBuf = new byte[8];

        // 1. InvalidBufferId (only BufferId(0) supplied, accesses BufferId(1))
        BackendTestData.AssertTrap(TrapKind.InvalidBufferId, () => badBuf.InvokeWithBytes(rwBuf));

        // 2. ReadOnlyBuffer (even for len == 0 and even when dstOff is OOB: writability is checked before range!)
        BackendTestData.AssertTrap(TrapKind.ReadOnlyBuffer, () => copy0.InvokeWithReadOnlyBytes(roBuf, 0, 0, 4));
        BackendTestData.AssertTrap(TrapKind.ReadOnlyBuffer, () => copy0.InvokeWithReadOnlyBytes(roBuf, 0, 0, 0));
        BackendTestData.AssertTrap(TrapKind.ReadOnlyBuffer, () => copy0.InvokeWithReadOnlyBytes(roBuf, 999, 0, 4));

        // 3. BufferOutOfBounds (negative len, negative dstOff, dstOff + len > bufLen, int.MaxValue overflow)
        BackendTestData.AssertTrap(TrapKind.BufferOutOfBounds, () => copy0.InvokeWithBytes(rwBuf, 0, 0, -1));
        BackendTestData.AssertTrap(TrapKind.BufferOutOfBounds, () => copy0.InvokeWithBytes(rwBuf, -1, 0, 4));
        BackendTestData.AssertTrap(TrapKind.BufferOutOfBounds, () => copy0.InvokeWithBytes(rwBuf, 5, 0, 4));
        BackendTestData.AssertTrap(TrapKind.BufferOutOfBounds, () => copy0.InvokeWithBytes(rwBuf, int.MaxValue, 0, 1));
        BackendTestData.AssertTrap(TrapKind.BufferOutOfBounds, () => copy0.InvokeWithBytes(rwBuf, 1, 0, int.MaxValue));

        // 4. DataOutOfBounds (negative srcOff, srcOff + len > dataLen, int.MaxValue overflow)
        BackendTestData.AssertTrap(TrapKind.DataOutOfBounds, () => copy0.InvokeWithBytes(rwBuf, 0, -1, 4));
        BackendTestData.AssertTrap(TrapKind.DataOutOfBounds, () => copy0.InvokeWithBytes(rwBuf, 0, 5, 4));
        BackendTestData.AssertTrap(TrapKind.DataOutOfBounds, () => copy0.InvokeWithBytes(rwBuf, 0, int.MaxValue, 1));

        // Zero-length copy at exact end boundary of valid writable buffer succeeds as a no-op
        Assert.Equal(1, copy0.InvokeWithBytes(rwBuf, 8, 8, 0));
    }

    [Fact]
    public void CopyDataToBuf_VerifierRejectsInvalidIrAndCrossArchEmitsCleanly()
    {
        // Invalid dataId rejected by IrVerifier
        var badMb = new IrModuleBuilder();
        var badFn = badMb.DefineFunction("bad", IrType.Void);
        badFn.CopyDataToBuf(new BufferId(0), badFn.ConstI32(0), new DataId(5), badFn.ConstI32(0), badFn.ConstI32(1));
        badFn.Return();
        Assert.Throws<IrVerificationException>(() => badMb.Build());

        // Negative bufferId rejected by IrVerifier
        var badBufMb = new IrModuleBuilder();
        var goodData = badBufMb.AddConstData([1, 2, 3, 4]);
        var badBufFn = badBufMb.DefineFunction("bad_buf", IrType.Void);
        badBufFn.CopyDataToBuf(new BufferId(-1), badBufFn.ConstI32(0), goodData, badBufFn.ConstI32(0), badBufFn.ConstI32(1));
        badBufFn.Return();
        Assert.Throws<IrVerificationException>(() => badBufMb.Build());

        // Valid module emits cleanly on Win64, SysV x64, and ARM64
        var mb = new IrModuleBuilder();
        var dataId = mb.AddConstData("Hello, MicroJit!"u8);
        var fn = mb.DefineFunction("copy", IrType.Void, IrType.I32);
        fn.CopyDataToBuf(new BufferId(0), fn.ArgI32(0), dataId, fn.ConstI32(0), fn.ConstI32(16));
        fn.Return();
        var ir = mb.Build();

        Assert.NotEmpty(JitCompiler.EmitX64MachineCode(ir, windowsAbi: true));
        Assert.NotEmpty(JitCompiler.EmitX64MachineCode(ir, windowsAbi: false));
        Assert.NotEmpty(JitCompiler.EmitArm64MachineCode(ir));
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void CopyDataToBuf_WorksViaJitExpressionApi(JitBackendKind backend)
    {
        byte[] html = "<html><body>Hello World!</body></html>"u8.ToArray();
        var dstOff = JitExpression.Parameter(JitType.Int32, "dstOff");
        var body = JitExpression.Block(
            JitExpression.CopyDataToBuf(new BufferId(0), dstOff, new DataId(0), 0, html.Length),
            dstOff + html.Length);

        var lambda = JitExpression.Lambda(body, dstOff);
        using var compiled = lambda.Compile(new JitCompileOptions
        {
            Backend = backend,
            ConstData = [html],
        });

        byte[] output = new byte[64];
        int endPos = compiled.InvokeInt32(output.AsSpan(), 4);
        Assert.Equal(4 + html.Length, endPos);
        Assert.True(output.AsSpan(4, html.Length).SequenceEqual(html));
    }

    // =========================================================================
    // Proposal 2: CompilationOptions.RetainIr = false
    // =========================================================================

    [Fact]
    public void CompilationOptions_DefaultsRetainIrToTrue()
    {
        Assert.True(default(CompilationOptions).RetainIr);
        Assert.True(CompilationOptions.Default.RetainIr);
        Assert.True(new CompilationOptions { ModuleState = "abc" }.RetainIr);
        Assert.False(new CompilationOptions { RetainIr = false }.RetainIr);
    }

    [Fact]
    public void RetainIrFalse_AllowsIrModuleCollectionWhileNativeModuleRemainsExecutable()
    {
        if (!JitCompiler.IsNativeJitSupported) return;

        var helpers = new HostHelperRegistry();
        helpers.RegisterI32(static x => x * 3);

        var (compiled, irWeakRef) = CompileWithReleasedIr(helpers);
        using (compiled)
        {
            Assert.Equal(JitBackendKind.NativeJit, compiled.ActiveBackend);
            Assert.False(compiled.HasRetainedIr);
            Assert.False(compiled.TryGetIrModule(out var discarded));
            Assert.Null(discarded);
            Assert.Throws<InvalidOperationException>(() => _ = compiled.IrModule);

            // Force full GC to verify CompiledModule holds NO strong reference to IrModule
            for (int i = 0; i < 3; i++)
            {
                GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true, compacting: true);
                GC.WaitForPendingFinalizers();
            }
            Assert.False(irWeakRef.TryGetTarget(out _), "Expected IrModule to be garbage-collected when RetainIr = false.");

            // Module must still support lookup by name & FuncId, ConstData, CopyDataToBuf, CallLocal, and CallHelper
            byte[] buf = new byte[16];
            int result = (int)compiled.GetFunction("entry").InvokeWithBytes(buf, 7);
            Assert.Equal(21 + 5, result);
            Assert.Equal("HELLO"u8.ToArray(), buf[..5]);

            using var session = compiled.CreateSession("entry");
            buf.AsSpan().Clear();
            Assert.Equal(30 + 5, (int)session.InvokeWithBytes(buf, 10));
            Assert.Equal("HELLO"u8.ToArray(), buf[..5]);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static (CompiledModule Module, WeakReference<IrModule> IrRef) CompileWithReleasedIr(HostHelperRegistry helpers)
    {
        var mb = new IrModuleBuilder();
        var hTriple = mb.DeclareHelper(IrType.I32, IrType.I32);
        var dataId = mb.AddConstData("HELLO"u8);

        var helperFn = mb.DefineFunction("add_len", IrType.I32, IrType.I32);
        helperFn.Return(helperFn.Add(helperFn.ArgI32(0), helperFn.DataLen(dataId)));

        var entry = mb.DefineFunction("entry", IrType.I32, IrType.I32);
        entry.CopyDataToBuf(new BufferId(0), entry.ConstI32(0), dataId, entry.ConstI32(0), entry.ConstI32(5));
        var tripled = entry.CallHelperI32(hTriple, entry.ArgI32(0).AsValue());
        entry.Return(entry.CallLocalI32(new FuncId(helperFn.Id), tripled.AsValue()));

        var ir = mb.Build();
        var weakRef = new WeakReference<IrModule>(ir);
        var compiled = JitCompiler.Compile(ir, helpers, new CompilationOptions
        {
            Backend = JitBackendKind.NativeJit,
            RetainIr = false,
        });
        return (compiled, weakRef);
    }

    [Fact]
    public void RetainIrFalse_StillRetainsIrForInterpreterBackend()
    {
        var mb = new IrModuleBuilder();
        var fn = mb.DefineFunction("id", IrType.I32, IrType.I32);
        fn.Return(fn.ArgI32(0));

        using var mod = JitCompiler.Compile(mb.Build(), new CompilationOptions
        {
            Backend = JitBackendKind.Interpreter,
            RetainIr = false,
        });

        Assert.True(mod.HasRetainedIr);
        Assert.True(mod.TryGetIrModule(out var ir));
        Assert.NotNull(ir);
        Assert.Equal(42, mod.GetFunction("id").InvokeI32(42));
    }

    [Fact]
    public void RetainIrFalse_WorksThroughExpressionsAndProgramBuilder()
    {
        if (!JitCompiler.IsNativeJitSupported) return;

        var x = JitExpression.Parameter(JitType.Int32, "x");
        var lambda = JitExpression.Func<int, int>(x * 2 + 1, x);
        using var expr = lambda.Compile(new JitCompileOptions { Backend = JitBackendKind.NativeJit, RetainIr = false });
        Assert.False(expr.HasRetainedIr);
        Assert.False(expr.TryGetIrModule(out _));
        Assert.Equal(15, expr.Delegate(7));

        var program = new JitProgramBuilder();
        program.DefineFunction("dbl", JitExpression.Lambda(x * 2, x));
        using var mod = program.Compile(new CompilationOptions { Backend = JitBackendKind.NativeJit, RetainIr = false });
        Assert.False(mod.HasRetainedIr);
        Assert.Equal(24, mod.GetFunction("dbl").InvokeI32(12));
    }

    // =========================================================================
    // Proposal 3: Zero-Allocation / Zero-GCHandle [ThreadStatic] ExecutionHost
    // =========================================================================

    [Fact]
    public void HostHelperInvocation_AllocatesZeroBytesInSteadyStateOnNativeJit()
    {
        if (!JitCompiler.IsNativeJitSupported) return;

        var helpers = new HostHelperRegistry();
        helpers.RegisterWithHost(new IrFunctionSignature(IrType.I32, IrType.I32), static (host, args) =>
        {
            var modState = (IntBox)host.ModuleState!;
            var callState = (IntBox)host.CallState!;
            return (int)args[0] + modState.Value + callState.Value;
        });

        var mb = new IrModuleBuilder();
        var hId = mb.DeclareHelper(IrType.I32, IrType.I32);
        var fn = mb.DefineFunction("eval", IrType.I32, IrType.I32);
        fn.Return(fn.CallHelperI32(hId, fn.ArgI32(0).AsValue()));

        var modBox = new IntBox(100);
        var callBox = new IntBox(7);

        using var mod = JitCompiler.Compile(mb.Build(), helpers, new CompilationOptions
        {
            Backend = JitBackendKind.NativeJit,
            RetainIr = false,
            ModuleState = modBox,
        });
        var compiledFn = mod.GetFunction("eval");

        // Warm up thread-static ExecutionHost & JIT paths
        for (int i = 0; i < 10; i++)
            Assert.Equal(107 + i, compiledFn.InvokeI32(i, callState: callBox));

        long beforeOneOff = GC.GetAllocatedBytesForCurrentThread();
        int sumOneOff = 0;
        for (int i = 0; i < 1000; i++)
            sumOneOff += compiledFn.InvokeI32(i, callState: callBox);
        long allocOneOff = GC.GetAllocatedBytesForCurrentThread() - beforeOneOff;

        Assert.Equal(1000 * 107 + (999 * 1000) / 2, sumOneOff);
        Assert.Equal(0, allocOneOff);

        using var session = compiledFn.CreateSession(callState: callBox);
        // Warm up session path
        Assert.Equal(108, session.InvokeI32(1));

        long beforeSession = GC.GetAllocatedBytesForCurrentThread();
        int sumSession = 0;
        for (int i = 0; i < 1000; i++)
            sumSession += session.InvokeI32(i);
        long allocSession = GC.GetAllocatedBytesForCurrentThread() - beforeSession;

        Assert.Equal(sumOneOff, sumSession);
        Assert.Equal(0, allocSession);
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void HostHelpers_SupportDeepReEntrancyAndExceptionUnwindingWithStateIsolation(JitBackendKind backend)
    {
        CompiledModule? modB = null;
        CompiledModule? modC = null;

        var helpersC = new HostHelperRegistry();
        helpersC.RegisterWithHost(new IrFunctionSignature(IrType.I32, IrType.I32), static (host, args) =>
        {
            Assert.Equal("ModC", host.ModuleState);
            Assert.Equal("CallC", host.CallState);
            int v = (int)args[0];
            if (v < 0)
                throw new InvalidOperationException($"BoomC:{v}");
            return v * 10;
        });

        var helpersB = new HostHelperRegistry();
        helpersB.RegisterWithHost(new IrFunctionSignature(IrType.I32, IrType.I32), (host, args) =>
        {
            Assert.Equal("ModB", host.ModuleState);
            Assert.Equal("CallB", host.CallState);
            int inner = modC!.GetFunction("c").InvokeI32(args[0], callState: "CallC");
            // After nested call completes, frame B's state must still be intact!
            Assert.Equal("ModB", host.ModuleState);
            Assert.Equal("CallB", host.CallState);
            return inner + 2;
        });

        var helpersA = new HostHelperRegistry();
        helpersA.RegisterWithHost(new IrFunctionSignature(IrType.I32, IrType.I32), (host, args) =>
        {
            Assert.Equal("ModA", host.ModuleState);
            Assert.Equal("CallA", host.CallState);
            using var sB = modB!.CreateSession("b", callState: "CallB");
            int inner = sB.InvokeI32(args[0]);
            Assert.Equal("ModA", host.ModuleState);
            Assert.Equal("CallA", host.CallState);
            return inner + 1;
        });

        static IrModule BuildCallThrough(string name)
        {
            var mb = new IrModuleBuilder();
            var h = mb.DeclareHelper(IrType.I32, IrType.I32);
            var fn = mb.DefineFunction(name, IrType.I32, IrType.I32);
            fn.Return(fn.CallHelperI32(h, fn.ArgI32(0).AsValue()));
            return mb.Build();
        }

        using var modA = JitCompiler.Compile(BuildCallThrough("a"), helpersA, new CompilationOptions { Backend = backend, ModuleState = "ModA" });
        using var modBLocal = JitCompiler.Compile(BuildCallThrough("b"), helpersB, new CompilationOptions { Backend = backend, ModuleState = "ModB" });
        using var modCLocal = JitCompiler.Compile(BuildCallThrough("c"), helpersC, new CompilationOptions { Backend = backend, ModuleState = "ModC" });
        modB = modBLocal;
        modC = modCLocal;

        // Normal 3-level re-entrant execution (one-off + session)
        Assert.Equal(43, modA.GetFunction("a").InvokeI32(4, callState: "CallA"));
        using var sessionA = modA.CreateSession("a", callState: "CallA");
        Assert.Equal(53, sessionA.InvokeI32(5));

        // Exception thrown in frame C must unwind cleanly through B and A and restore ThreadStatic stack!
        var ex1 = Assert.Throws<InvalidOperationException>(() => modA.GetFunction("a").InvokeI32(-7, callState: "CallA"));
        Assert.Equal("BoomC:-7", ex1.Message);

        InvalidOperationException? ex2 = null;
        try
        {
            sessionA.InvokeI32(-9);
        }
        catch (InvalidOperationException ex)
        {
            ex2 = ex;
        }
        Assert.NotNull(ex2);
        Assert.Equal("BoomC:-9", ex2.Message);

        // Subsequent normal call on the same thread and same session must still work cleanly
        Assert.Equal(63, sessionA.InvokeI32(6));
    }

    // =========================================================================
    // Proposal 4: Shared Sealed HostHelperRegistry + ModuleState + CallState
    // =========================================================================

    [Fact]
    public void HostHelperRegistry_SealPreventsMutationAndCloneReturnsUnsealedCopy()
    {
        var reg = new HostHelperRegistry();
        reg.RegisterI32(static x => x + 1);
        Assert.False(reg.IsSealed);

        reg.Seal();
        Assert.True(reg.IsSealed);
        Assert.Throws<InvalidOperationException>(() => reg.RegisterI32(static x => x + 2));

        var clone = reg.Clone();
        Assert.False(clone.IsSealed);
        Assert.Equal(1, clone.Count);
        clone.RegisterI32(static x => x + 2);
        Assert.Equal(2, clone.Count);
        Assert.Equal(1, reg.Count);
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void SharedSealedRegistry_SupportsManyModulesConcurrentlyWithDistinctModuleAndCallState(JitBackendKind backend)
    {
        var sharedHelpers = new HostHelperRegistry();
        var hCompute = sharedHelpers.RegisterWithHost(new IrFunctionSignature(IrType.I32, IrType.I32), static (host, args) =>
        {
            var modState = (IntBox)host.ModuleState!;
            var callState = (IntBox)host.CallState!;
            return (int)args[0] * modState.Value + callState.Value;
        });
        sharedHelpers.Seal();

        const int moduleCount = 64;
        var modules = new CompiledModule[moduleCount];
        try
        {
            for (int m = 0; m < moduleCount; m++)
            {
                var mb = new IrModuleBuilder();
                var h = mb.DeclareHelper(IrType.I32, IrType.I32);
                Assert.Equal(hCompute, h);
                var fn = mb.DefineFunction("run", IrType.I32, IrType.I32);
                fn.Return(fn.CallHelperI32(h, fn.ArgI32(0).AsValue()));

                modules[m] = JitCompiler.Compile(mb.Build(), sharedHelpers, new CompilationOptions
                {
                    Backend = backend,
                    RetainIr = false,
                    ModuleState = new IntBox(m + 1),
                });
                Assert.Equal(m + 1, ((IntBox)modules[m].ModuleState!).Value);
            }

            Parallel.For(0, 16, threadIdx =>
            {
                var callBox = new IntBox(threadIdx * 100);
                for (int round = 0; round < 50; round++)
                {
                    int m = (threadIdx * 7 + round) % moduleCount;
                    int x = round + 1;
                    int expected = x * (m + 1) + threadIdx * 100;

                    int actual = modules[m].GetFunction("run").InvokeI32(x, callState: callBox);
                    Assert.Equal(expected, actual);

                    using var session = modules[m].CreateSession("run", callState: callBox);
                    Assert.Equal(expected, session.InvokeI32(x));

                    var altBox = new IntBox(threadIdx * 100 + 5);
                    session.SetCallState(altBox);
                    Assert.Equal(expected + 5, session.InvokeI32(x));
                }
            });
        }
        finally
        {
            foreach (var mod in modules)
                mod?.Dispose();
        }
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void ExecutionSession_PreservesLazilyCreatedHandleTableAcrossCalls(JitBackendKind backend)
    {
        var helpers = new HostHelperRegistry();
        var hAlloc = helpers.RegisterWithHost(new IrFunctionSignature(IrType.I32, IrType.I32), static (host, args) =>
            (int)host.Handles.Alloc($"v{(int)args[0]}").Raw);
        var hReadLen = helpers.RegisterWithHost(new IrFunctionSignature(IrType.I32, IrType.I32), static (host, args) =>
            host.Handles.Get<string>(new ObjectHandle((uint)args[0])).Length);

        var mb = new IrModuleBuilder();
        var mAlloc = mb.DeclareHelper(IrType.I32, IrType.I32);
        var mRead = mb.DeclareHelper(IrType.I32, IrType.I32);
        var fn = mb.DefineFunction("op", IrType.I32, IrType.I32, IrType.I32);
        var isRead = fn.Ne(fn.ArgI32(0), fn.ConstI32(0));
        fn.If(isRead, () =>
        {
            fn.Return(fn.CallHelperI32(mRead, fn.ArgI32(1).AsValue()));
        });
        fn.Return(fn.CallHelperI32(mAlloc, fn.ArgI32(1).AsValue()));

        using var mod = JitCompiler.Compile(mb.Build(), helpers, backend);
        using var session = mod.CreateSession("op"); // handles intentionally null -> lazily created on first call

        int handleRaw = session.InvokeI32(0, 12345);
        int len = session.InvokeI32(1, handleRaw);
        Assert.Equal("v12345".Length, len);
    }

    // =========================================================================
    // Proposal 5: Scoped CodeArena & CodeArenaStats
    // =========================================================================

    [Fact]
    public void CodeArena_SharedCannotBeDisposedAndInvalidSlabSizeThrows()
    {
        Assert.Throws<InvalidOperationException>(() => CodeArena.Shared.Dispose());
        Assert.Throws<ArgumentOutOfRangeException>(() => new CodeArena(0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new CodeArena(-4096));
    }

    [Fact]
    public void CodeArena_IsolatesSlabLifetimeTracksStatsAndAllowsSurvivingModulesAfterArenaDispose()
    {
        if (!JitCompiler.IsNativeJitSupported) return;

        var mb = new IrModuleBuilder();
        var fn = mb.DefineFunction("add1", IrType.I32, IrType.I32);
        fn.Return(fn.Add(fn.ArgI32(0), fn.ConstI32(1)));
        var ir = mb.Build();

        var arena = new CodeArena(slabSizeBytes: 16 * 1024);
        Assert.False(arena.IsDisposed);
        Assert.True(arena.SlabSizeBytes >= 16 * 1024);
        Assert.Equal(new CodeArenaStats(0, 0, 0, 0), arena.GetStats());

        var mod1 = JitCompiler.Compile(ir, new CompilationOptions { Backend = JitBackendKind.NativeJit, CodeArena = arena });
        var mod2 = JitCompiler.Compile(ir, new CompilationOptions { Backend = JitBackendKind.NativeJit, CodeArena = arena });

        var statsLive = arena.GetStats();
        Assert.Equal(2, statsLive.LiveBlockCount);
        Assert.Equal(mod1.MachineCodeBytes + mod2.MachineCodeBytes, statsLive.LiveCodeBytes);
        Assert.True(statsLive.MappedBytes >= statsLive.LiveCodeBytes);

        // Dispose mod1 -> LiveBlockCount drops to 1 while mod2 keeps slab mapped
        mod1.Dispose();
        var statsAfterOne = arena.GetStats();
        Assert.Equal(1, statsAfterOne.LiveBlockCount);
        Assert.Equal(mod2.MachineCodeBytes, statsAfterOne.LiveCodeBytes);

        // Dispose arena while mod2 is still alive -> new compiles fail, mod2 still executes safely!
        arena.Dispose();
        Assert.True(arena.IsDisposed);
        Assert.Throws<ObjectDisposedException>(() => JitCompiler.Compile(ir, new CompilationOptions { Backend = JitBackendKind.NativeJit, CodeArena = arena }));
        Assert.Equal(42, mod2.GetFunction("add1").InvokeI32(41));

        // Disposing the last surviving module unmaps the arena's slab completely
        mod2.Dispose();
        var statsFinal = arena.GetStats();
        Assert.Equal(0, statsFinal.ActiveSlabCount);
        Assert.Equal(0, statsFinal.MappedBytes);
        Assert.Equal(0, statsFinal.LiveCodeBytes);
        Assert.Equal(0, statsFinal.LiveBlockCount);
    }

    [Fact]
    public void CodeArena_TracksStandaloneBlocksAndWorksWithExpressions()
    {
        if (!JitCompiler.IsNativeJitSupported) return;

        // Build a large function (> 4 KB) so an 8 KB arena forces a standalone allocation (> slabSize / 2)
        var mb = new IrModuleBuilder();
        var fn = mb.DefineFunction("big", IrType.I32, IrType.I32);
        var acc = fn.ArgI32(0);
        for (int i = 0; i < 2000; i++)
            acc = fn.Add(acc, fn.ConstI32(1));
        fn.Return(acc);

        using var arena = new CodeArena(slabSizeBytes: 8 * 1024);
        using (var mod = JitCompiler.Compile(mb.Build(), new CompilationOptions { Backend = JitBackendKind.NativeJit, CodeArena = arena }))
        {
            Assert.True(mod.MachineCodeBytes > arena.SlabSizeBytes / 2);
            var stats = arena.GetStats();
            Assert.Equal(0, stats.ActiveSlabCount); // Standalone block, not a slab
            Assert.Equal(1, stats.LiveBlockCount);
            Assert.Equal(mod.MachineCodeBytes, stats.LiveCodeBytes);
            Assert.True(stats.MappedBytes >= mod.MachineCodeBytes);
            Assert.Equal(2005, mod.GetFunction("big").InvokeI32(5));
        }

        Assert.Equal(new CodeArenaStats(0, 0, 0, 0), arena.GetStats());

        // Verify CodeArena works through MicroJit.Expressions.JitCompileOptions too
        var x = JitExpression.Parameter(JitType.Int32, "x");
        var expr = JitExpression.Func<int, int>(x * 3, x);
        using (var compiled = expr.Compile(new JitCompileOptions { Backend = JitBackendKind.NativeJit, CodeArena = arena, RetainIr = false }))
        {
            Assert.Equal(1, arena.GetStats().LiveBlockCount);
            Assert.Equal(27, compiled.Delegate(9));
        }
    }

    private sealed class IntBox(int value)
    {
        public int Value { get; } = value;
    }
}
