using MicroJit.Expressions;
using MicroJit.Ir;
using MicroJit.Runtime;
using Xunit;

namespace MicroJit.Tests;

public sealed class DirectF64AndTranscendentalTests
{
    private static void AssertCloseOrBitEqual(double expected, double actual, double relTol = 1e-12)
    {
        if (double.IsNaN(expected))
        {
            Assert.True(double.IsNaN(actual), $"Expected NaN, got {actual}");
            return;
        }
        if (double.IsInfinity(expected) || expected == 0.0)
        {
            Assert.Equal(expected, actual);
            return;
        }
        double diff = Math.Abs(expected - actual);
        double scale = Math.Max(1.0, Math.Abs(expected));
        Assert.True(diff <= relTol * scale, $"Expected {expected:G17}, got {actual:G17} (diff={diff:G6})");
    }

    // =========================================================================
    // Direct libm Transcendental Intrinsics (All 15 ops, parity & edge cases)
    // =========================================================================

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void TranscendentalUnaryOps_MatchSystemMathAcrossNormalAndEdgeInputs(JitBackendKind backend)
    {
        (string Name, Func<IrFunctionBuilder, ValF64, ValF64> Emit, Func<double, double> Ref, double[] Inputs)[] cases =
        [
            ("sin",   (f, x) => f.Sin(x),   Math.Sin,   [0.0, -0.0, 0.5, -1.25, Math.PI / 2, 120.5, double.NaN, double.PositiveInfinity]),
            ("cos",   (f, x) => f.Cos(x),   Math.Cos,   [0.0, -0.0, 0.5, -1.25, Math.PI, 4.75, double.NaN]),
            ("tan",   (f, x) => f.Tan(x),   Math.Tan,   [0.0, 0.25, -0.75, 1.0, double.NaN]),
            ("asin",  (f, x) => f.Asin(x),  Math.Asin,  [0.0, 0.5, -0.5, 1.0, -1.0, 2.0, double.NaN]),
            ("acos",  (f, x) => f.Acos(x),  Math.Acos,  [0.0, 0.5, -0.5, 1.0, -1.0, -2.0, double.NaN]),
            ("atan",  (f, x) => f.Atan(x),  Math.Atan,  [0.0, 1.0, -1.0, 100.0, double.PositiveInfinity, double.NegativeInfinity, double.NaN]),
            ("sinh",  (f, x) => f.Sinh(x),  Math.Sinh,  [0.0, 1.0, -1.0, 3.5, double.NaN]),
            ("cosh",  (f, x) => f.Cosh(x),  Math.Cosh,  [0.0, 1.0, -1.0, 3.5, double.NaN]),
            ("tanh",  (f, x) => f.Tanh(x),  Math.Tanh,  [0.0, 1.0, -1.0, 50.0, -50.0, double.NaN]),
            ("exp",   (f, x) => f.Exp(x),   Math.Exp,   [0.0, 1.0, -2.5, 10.0, 1000.0, -1000.0, double.NaN]),
            ("log",   (f, x) => f.Log(x),   Math.Log,   [1.0, Math.E, 0.5, 100.0, 0.0, -1.0, double.PositiveInfinity, double.NaN]),
            ("log10", (f, x) => f.Log10(x), Math.Log10, [1.0, 10.0, 1000.0, 0.01, 0.0, -5.0, double.NaN]),
            ("log2",  (f, x) => f.Log2(x),  Math.Log2,  [1.0, 2.0, 1024.0, 0.125, 0.0, -2.0, double.NaN]),
        ];

        var mb = new IrModuleBuilder();
        foreach (var (name, emit, _, _) in cases)
        {
            var fn = mb.DefineFunction(name, IrType.F64, IrType.F64);
            fn.Return(emit(fn, fn.ArgF64(0)));

            // Also test via standard ABI (extra unused I32 param disqualifies DirectF64 ABI)
            var fnStd = mb.DefineFunction(name + "_std", IrType.F64, IrType.F64, IrType.I32);
            fnStd.Return(emit(fnStd, fnStd.ArgF64(0)));
        }

        using var mod = JitCompiler.Compile(mb.Build(), null, backend);
        foreach (var (name, _, reference, inputs) in cases)
        {
            var fDirect = mod.GetFunction(name);
            var fStd = mod.GetFunction(name + "_std");

            if (backend == JitBackendKind.NativeJit)
            {
                Assert.True(fDirect.UsesDirectF64Abi, $"Expected {name} to use DirectF64 ABI.");
                Assert.False(fStd.UsesDirectF64Abi, $"Expected {name}_std (with I32 param) to use standard ABI.");
            }

            using var sDirect = fDirect.CreateSession();
            foreach (double x in inputs)
            {
                double expected = reference(x);
                AssertCloseOrBitEqual(expected, fDirect.InvokeF64(x));
                AssertCloseOrBitEqual(expected, sDirect.InvokeF64(x));
                AssertCloseOrBitEqual(expected, BitConverter.Int64BitsToDouble(fDirect.InvokeRaw(BitConverter.DoubleToInt64Bits(x))));
                AssertCloseOrBitEqual(expected, BitConverter.Int64BitsToDouble(fStd.InvokeRaw(BitConverter.DoubleToInt64Bits(x), 0)));
            }
        }
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void TranscendentalBinaryOps_PowAndAtan2MatchSystemMathIncludingAliasedOperands(JitBackendKind backend)
    {
        var mb = new IrModuleBuilder();
        var fPow = mb.DefineFunction("pow", IrType.F64, IrType.F64, IrType.F64);
        fPow.Return(fPow.Pow(fPow.ArgF64(0), fPow.ArgF64(1)));

        var fPowSelf = mb.DefineFunction("pow_self", IrType.F64, IrType.F64);
        var x = fPowSelf.ArgF64(0);
        fPowSelf.Return(fPowSelf.Pow(x, x));

        var fAtan2 = mb.DefineFunction("atan2", IrType.F64, IrType.F64, IrType.F64);
        fAtan2.Return(fAtan2.Atan2(fAtan2.ArgF64(0), fAtan2.ArgF64(1)));

        using var mod = JitCompiler.Compile(mb.Build(), null, backend);
        var powFn = mod.GetFunction("pow");
        var powSelfFn = mod.GetFunction("pow_self");
        var atan2Fn = mod.GetFunction("atan2");

        (double a, double b)[] powPairs = [(2.0, 10.0), (9.0, 0.5), (2.5, -3.0), (0.0, 0.0), (-2.0, 3.0), (-2.0, 0.5), (double.NaN, 2.0)];
        foreach (var (a, b) in powPairs)
            AssertCloseOrBitEqual(Math.Pow(a, b), powFn.InvokeF64(a, b));

        AssertCloseOrBitEqual(Math.Pow(3.5, 3.5), powSelfFn.InvokeF64(3.5));

        (double y, double xv)[] atan2Pairs = [(1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0), (0.0, 1.0), (1.0, 0.0), (double.NaN, 1.0)];
        foreach (var (y, xv) in atan2Pairs)
            AssertCloseOrBitEqual(Math.Atan2(y, xv), atan2Fn.InvokeF64(y, xv));
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void ChainedTranscendentalsWithLocalsAndSpills_PreserveAllValuesAcrossLibmCalls(JitBackendKind backend)
    {
        // Formula with 4 args, locals, and 6 chained libm calls forcing live-register spills across calls
        var mb = new IrModuleBuilder();
        var fn = mb.DefineFunction("complex_math", IrType.F64, IrType.F64, IrType.F64, IrType.F64, IrType.F64);
        var a = fn.ArgF64(0);
        var b = fn.ArgF64(1);
        var c = fn.ArgF64(2);
        var d = fn.ArgF64(3);

        var locAcc = fn.DeclareLocalF64();
        var t1 = fn.Mul(fn.Sin(a), fn.Cos(b));
        fn.StoreLocal(locAcc, t1);
        var t2 = fn.Pow(fn.Exp(c), fn.Log(fn.Add(fn.Abs(d), fn.ConstF64(1.0))));
        var t3 = fn.Atan2(fn.Tan(a), fn.Tanh(b));
        fn.Return(fn.Add(fn.LoadLocal(locAcc), fn.Sub(t2, t3)));

        using var mod = JitCompiler.Compile(mb.Build(), null, backend);
        var f = mod.GetFunction("complex_math");
        if (backend == JitBackendKind.NativeJit)
            Assert.True(f.UsesDirectF64Abi);

        double va = 0.7, vb = 1.1, vc = 0.5, vd = -3.25;
        double expected = Math.Sin(va) * Math.Cos(vb) + Math.Pow(Math.Exp(vc), Math.Log(Math.Abs(vd) + 1.0)) - Math.Atan2(Math.Tan(va), Math.Tanh(vb));

        AssertCloseOrBitEqual(expected, f.InvokeF64(va, vb, vc, vd));
        using var sess = f.CreateSession();
        AssertCloseOrBitEqual(expected, sess.InvokeF64(va, vb, vc, vd));
    }

    // =========================================================================
    // Trap-Free Direct-XMM Leaf ABI: Correctness, NaN, Register Pressure, Lifetimes
    // =========================================================================

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void DirectF64_HandlesZeroFramePureLeafForwardDagNanBranchesAndSignMasks(JitBackendKind backend)
    {
        // PricingRule + NaN comparison edge cases + Neg/Abs sign bit preservation
        var mb = new IrModuleBuilder();

        var fnPricing = mb.DefineFunction("pricing", IrType.F64, IrType.F64, IrType.F64, IrType.F64, IrType.F64);
        var x = fnPricing.ArgF64(0);
        var y = fnPricing.ArgF64(1);
        var z = fnPricing.ArgF64(2);
        var w = fnPricing.ArgF64(3);
        var res = fnPricing.DeclareLocalF64();
        fnPricing.IfElse(
            fnPricing.Gt(x, fnPricing.ConstF64(100.0)),
            () => fnPricing.StoreLocal(res, fnPricing.Mul(fnPricing.Mul(x, y), fnPricing.ConstF64(0.85))),
            () => fnPricing.StoreLocal(res, fnPricing.Mul(x, y)));
        fnPricing.Return(fnPricing.Sub(fnPricing.Add(fnPricing.LoadLocal(res), fnPricing.Min(z, fnPricing.ConstF64(25.0))), fnPricing.Abs(w)));

        // Neg & Abs bit-level sign tests
        var fnNegAbs = mb.DefineFunction("neg_abs", IrType.F64, IrType.F64, IrType.F64);
        fnNegAbs.Return(fnNegAbs.Add(fnNegAbs.Neg(fnNegAbs.ArgF64(0)), fnNegAbs.Abs(fnNegAbs.ArgF64(1))));

        // High register pressure pure leaf (12 simultaneous live intermediates -> forces stack frame spilling without libm!)
        var fnHeavy = mb.DefineFunction("heavy_spill", IrType.F64, IrType.F64, IrType.F64);
        var hx = fnHeavy.ArgF64(0);
        var hy = fnHeavy.ArgF64(1);
        var terms = new ValF64[12];
        for (int k = 0; k < 12; k++)
            terms[k] = fnHeavy.Add(fnHeavy.Mul(hx, fnHeavy.ConstF64(k + 1.5)), fnHeavy.Mul(hy, fnHeavy.ConstF64(k + 0.25)));
        var sum = terms[0];
        for (int k = 1; k < 12; k++)
            sum = fnHeavy.Add(sum, terms[k]);
        fnHeavy.Return(sum);

        using var mod = JitCompiler.Compile(mb.Build(), null, backend);
        var fPricing = mod.GetFunction("pricing");
        var fNegAbs = mod.GetFunction("neg_abs");
        var fHeavy = mod.GetFunction("heavy_spill");

        if (backend == JitBackendKind.NativeJit)
        {
            Assert.True(fPricing.UsesDirectF64Abi);
            Assert.True(fNegAbs.UsesDirectF64Abi);
            Assert.True(fHeavy.UsesDirectF64Abi);
        }

        // Branch taken (x > 100)
        AssertCloseOrBitEqual(120.5 * 4.75 * 0.85 + 16.0 - 3.25, fPricing.InvokeF64(120.5, 4.75, 16.0, -3.25));
        // Branch not taken (x <= 100)
        AssertCloseOrBitEqual(50.0 * 4.0 + 25.0 - 2.5, fPricing.InvokeF64(50.0, 4.0, 30.0, 2.5));
        // NaN comparison: (NaN > 100) is FALSE -> takes else branch -> NaN
        Assert.True(double.IsNaN(fPricing.InvokeF64(double.NaN, 4.0, 10.0, 1.0)));

        // Neg & Abs
        AssertCloseOrBitEqual(-10.5 + 7.25, fNegAbs.InvokeF64(10.5, -7.25));
        AssertCloseOrBitEqual(10.5 + 7.25, fNegAbs.InvokeF64(-10.5, 7.25));

        // Heavy register pressure spill
        double expHeavy = 0;
        for (int k = 0; k < 12; k++)
            expHeavy += 3.0 * (k + 1.5) + 5.0 * (k + 0.25);
        AssertCloseOrBitEqual(expHeavy, fHeavy.InvokeF64(3.0, 5.0));
    }

    [Fact]
    public void DirectF64Abi_DisqualifiesLoopsTrapsBuffersHelpersAndHonorsDisposal()
    {
        if (!JitCompiler.IsNativeJitSupported) return;

        // 1. Loop (backward jump) -> disqualified
        {
            var mb = new IrModuleBuilder();
            var fn = mb.DefineFunction("loop", IrType.F64, IrType.F64);
            var loc = fn.DeclareLocalF64();
            fn.StoreLocal(loc, fn.ArgF64(0));
            fn.While(() => fn.Gt(fn.LoadLocal(loc), fn.ConstF64(0.0)), () =>
            {
                fn.StoreLocal(loc, fn.Sub(fn.LoadLocal(loc), fn.ConstF64(1.0)));
            });
            fn.Return(fn.LoadLocal(loc));

            using var mod = JitCompiler.Compile(mb.Build(), null, JitBackendKind.NativeJit);
            Assert.False(mod.GetFunction("loop").UsesDirectF64Abi);
            Assert.Equal(0.0, mod.GetFunction("loop").InvokeF64(5.0));
        }

        // 2. Integer DivS (can trap) -> disqualified
        {
            var mb = new IrModuleBuilder();
            var fn = mb.DefineFunction("div_int", IrType.F64, IrType.F64);
            var q = fn.DivS(fn.ConstI32(10), fn.ToI32(fn.ArgF64(0)));
            fn.Return(fn.ToF64(q));

            using var mod = JitCompiler.Compile(mb.Build(), null, JitBackendKind.NativeJit);
            Assert.False(mod.GetFunction("div_int").UsesDirectF64Abi);
            BackendTestData.AssertTrap(TrapKind.DivideByZero, () => mod.GetFunction("div_int").InvokeF64(0.0));
        }

        // 3. Explicit Trap -> disqualified
        {
            var mb = new IrModuleBuilder();
            var fn = mb.DefineFunction("trapper", IrType.F64, IrType.F64);
            fn.Trap(TrapKind.ExplicitTrap);

            using var mod = JitCompiler.Compile(mb.Build(), null, JitBackendKind.NativeJit);
            Assert.False(mod.GetFunction("trapper").UsesDirectF64Abi);
            BackendTestData.AssertTrap(TrapKind.ExplicitTrap, () => mod.GetFunction("trapper").InvokeF64(1.0));
        }

        // 4. Disposed ExecutionSession and CompiledModule must throw ObjectDisposedException on DirectF64 path
        {
            var mb = new IrModuleBuilder();
            var fn = mb.DefineFunction("sq", IrType.F64, IrType.F64);
            fn.Return(fn.Mul(fn.ArgF64(0), fn.ArgF64(0)));

            var mod = JitCompiler.Compile(mb.Build(), null, JitBackendKind.NativeJit);
            var f = mod.GetFunction("sq");
            Assert.True(f.UsesDirectF64Abi);

            var session = f.CreateSession();
            Assert.Equal(9.0, session.InvokeF64(3.0));
            session.Dispose();

            bool sessionThrew = false;
            try { session.InvokeF64(3.0); }
            catch (ObjectDisposedException) { sessionThrew = true; }
            Assert.True(sessionThrew);

            mod.Dispose();
            Assert.Throws<ObjectDisposedException>(() => f.InvokeF64(3.0));
        }
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void TranscendentalsAndDirectF64_WorkThroughJitExpressionsAndCrossArchEmitters(JitBackendKind backend)
    {
        var x = JitExpression.Parameter(JitType.Double, "x");
        var y = JitExpression.Parameter(JitType.Double, "y");
        var z = JitExpression.Parameter(JitType.Double, "z");

        var expr = JitExpression.Func<double, double, double, double>(
            JitExpression.Sin(x) * JitExpression.Cos(y) + JitExpression.Pow(JitExpression.Abs(z) + 1.0, 0.5) + JitExpression.Atan2(y, x),
            x, y, z);

        using var compiled = expr.Compile(new JitCompileOptions { Backend = backend, RetainIr = false });
        if (backend == JitBackendKind.NativeJit)
            Assert.True(compiled.Function.UsesDirectF64Abi);

        double expected = Math.Sin(1.2) * Math.Cos(0.4) + Math.Pow(Math.Abs(-8.0) + 1.0, 0.5) + Math.Atan2(0.4, 1.2);
        AssertCloseOrBitEqual(expected, compiled.Delegate(1.2, 0.4, -8.0));
        AssertCloseOrBitEqual(expected, compiled.InvokeDouble(1.2, 0.4, -8.0));

        // Cross-arch emission check (Win64, SysV x64, ARM64)
        var ir = expr.ToIrModule();
        Assert.NotEmpty(JitCompiler.EmitX64MachineCode(ir, windowsAbi: true));
        Assert.NotEmpty(JitCompiler.EmitX64MachineCode(ir, windowsAbi: false));
        Assert.NotEmpty(JitCompiler.EmitArm64MachineCode(ir));
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void DirectF64_InvokeRawForwarding_And_CallLocalTarget_WorkAcrossBackends(JitBackendKind backend)
    {
        // 1. Single-function Direct-F64 module (no standard entry emitted): InvokeRaw & session.InvokeRaw must forward cleanly
        {
            var mb = new IrModuleBuilder();
            var fn = mb.DefineFunction("f", IrType.F64, IrType.F64, IrType.F64);
            fn.Return(fn.Add(fn.Sin(fn.ArgF64(0)), fn.Mul(fn.ArgF64(1), fn.ConstF64(2.0))));

            using var mod = JitCompiler.Compile(mb.Build(), null, backend);
            var f = mod.GetFunction("f");
            if (backend == JitBackendKind.NativeJit)
                Assert.True(f.UsesDirectF64Abi);

            double expected = Math.Sin(0.75) + 3.5 * 2.0;
            long a0 = BitConverter.DoubleToInt64Bits(0.75);
            long a1 = BitConverter.DoubleToInt64Bits(3.5);

            AssertCloseOrBitEqual(expected, BitConverter.Int64BitsToDouble(f.InvokeRaw(a0, a1)));
            using var session = f.CreateSession();
            AssertCloseOrBitEqual(expected, BitConverter.Int64BitsToDouble(session.InvokeRaw(a0, a1)));
            AssertCloseOrBitEqual(expected, session.InvokeF64(0.75, 3.5));
        }

        // 2. Multi-function module where caller does CallLocal into a Direct-F64 callee:
        //    both CallLocal (standard entry) and direct external InvokeF64 (Direct-F64 entry) must work!
        {
            var mb = new IrModuleBuilder();
            var callee = mb.DefineFunction("callee", IrType.F64, IrType.F64);
            callee.Return(callee.Add(callee.Cos(callee.ArgF64(0)), callee.ConstF64(1.0)));

            var caller = mb.DefineFunction("caller", IrType.F64, IrType.F64);
            var v = caller.CallLocalF64(new FuncId(callee.Id), caller.ArgF64(0).AsValue());
            caller.Return(caller.Mul(v, caller.ConstF64(3.0)));

            using var mod = JitCompiler.Compile(mb.Build(), null, backend);
            var fCallee = mod.GetFunction("callee");
            var fCaller = mod.GetFunction("caller");
            if (backend == JitBackendKind.NativeJit)
            {
                Assert.True(fCallee.UsesDirectF64Abi);
                Assert.False(fCaller.UsesDirectF64Abi); // CallLocal disqualifies caller from Direct-F64
            }

            double expectedCallee = Math.Cos(0.5) + 1.0;
            AssertCloseOrBitEqual(expectedCallee, fCallee.InvokeF64(0.5));
            AssertCloseOrBitEqual(expectedCallee * 3.0, fCaller.InvokeF64(0.5));
        }
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void FusedEqNeF64Branches_And_DirectF64ArgReuseAndDiamonds_PreserveNaNAndParameterParity(JitBackendKind backend)
    {
        var mb = new IrModuleBuilder();

        // 1. Direct-F64 fused EqF64 / NeF64 (BranchIfTrue & BranchIfFalse) with NaN, -0.0/+0.0, and diamond arg preservation
        var fnDirect = mb.DefineFunction("direct_eq_ne", IrType.F64, IrType.F64, IrType.F64, IrType.F64, IrType.F64);
        {
            var a = fnDirect.ArgF64(0);
            var b = fnDirect.ArgF64(1);
            var c = fnDirect.ArgF64(2);
            var d = fnDirect.ArgF64(3);

            var lblNotEq = fnDirect.DefineLabel();
            var lblAfterNe = fnDirect.DefineLabel();

            // BranchIfFalse on EqF64 (NaN must jump to lblNotEq!)
            fnDirect.BranchIfFalse(fnDirect.Eq(a, b), lblNotEq);
            // Early return writing Xmm0 must not corrupt Arg(0) on the else path!
            fnDirect.Return(fnDirect.Add(c, fnDirect.ConstF64(10.0)));

            fnDirect.MarkLabel(lblNotEq);
            // BranchIfTrue on NeF64 with constant (NaN must jump to lblAfterNe!)
            fnDirect.BranchIfTrue(fnDirect.Ne(b, fnDirect.ConstF64(5.0)), lblAfterNe);
            fnDirect.Return(fnDirect.Sub(d, a));

            fnDirect.MarkLabel(lblAfterNe);
            fnDirect.Return(fnDirect.Add(a, d));
        }

        // 2. Standard-ABI loop with 8 pinned F64 locals + fused EqF64/NeF64 BranchIfTrue/BranchIfFalse
        var fnLoop = mb.DefineFunction("std_loop_f64", IrType.F64, IrType.F64, IrType.I32);
        {
            var locals = new LocalF64[8];
            for (int i = 0; i < 8; i++)
            {
                locals[i] = fnLoop.DeclareLocalF64();
                fnLoop.StoreLocal(locals[i], fnLoop.Add(fnLoop.ArgF64(0), fnLoop.ConstF64(i * 0.5)));
            }

            var iter = fnLoop.DeclareLocalI32();
            fnLoop.StoreLocal(iter, fnLoop.ArgI32(1));
            var lblLoop = fnLoop.DefineLabel();
            var lblExit = fnLoop.DefineLabel();
            var lblNan = fnLoop.DefineLabel();

            fnLoop.MarkLabel(lblLoop);
            fnLoop.BranchIfTrue(fnLoop.LeS(fnLoop.LoadLocal(iter), fnLoop.ConstI32(0)), lblExit);
            // Fused EqF64 BranchIfTrue (self-compare is false ONLY for NaN!)
            var v0 = fnLoop.LoadLocal(locals[0]);
            fnLoop.BranchIfFalse(fnLoop.Eq(v0, v0), lblNan);

            for (int i = 0; i < 7; i++)
                fnLoop.StoreLocal(locals[i], fnLoop.Add(fnLoop.Mul(fnLoop.LoadLocal(locals[i]), fnLoop.ConstF64(0.5)), fnLoop.LoadLocal(locals[i + 1])));

            fnLoop.StoreLocal(iter, fnLoop.Sub(fnLoop.LoadLocal(iter), fnLoop.ConstI32(1)));
            fnLoop.Jump(lblLoop);

            fnLoop.MarkLabel(lblNan);
            fnLoop.Return(fnLoop.ConstF64(-999.0));

            fnLoop.MarkLabel(lblExit);
            fnLoop.Return(fnLoop.Sub(fnLoop.Abs(fnLoop.Neg(fnLoop.LoadLocal(locals[0]))), fnLoop.LoadLocal(locals[7])));
        }

        // 3. Multi-arg CallLocal with swapped/duplicate arguments
        var fnCallee = mb.DefineFunction("swap_callee", IrType.I64, IrType.I64, IrType.I64, IrType.I32, IrType.F64);
        fnCallee.Return(fnCallee.Add(
            fnCallee.Sub(fnCallee.Mul(fnCallee.ArgI64(0), fnCallee.ConstI64(10)), fnCallee.ArgI64(1)),
            fnCallee.Add(fnCallee.ToI64(fnCallee.ArgI32(2)), fnCallee.ToI64(fnCallee.ArgF64(3)))));

        var fnCaller = mb.DefineFunction("swap_caller", IrType.I64, IrType.I64, IrType.I64);
        {
            var x = fnCaller.Add(fnCaller.ArgI64(0), fnCaller.ConstI64(1));
            var y = fnCaller.Add(fnCaller.ArgI64(1), fnCaller.ConstI64(2));
            // Pass (y, x, (int)x, (double)y) to exercise parallel argument register moves
            var r = fnCaller.CallLocalI64(
                new FuncId(fnCallee.Id),
                y.AsValue(),
                x.AsValue(),
                fnCaller.ToI32(x).AsValue(),
                fnCaller.ToF64(y).AsValue());
            fnCaller.Return(r);
        }

        var ir = mb.Build();
        Assert.NotEmpty(JitCompiler.EmitX64MachineCode(ir, windowsAbi: false));
        Assert.NotEmpty(JitCompiler.EmitX64MachineCode(ir, windowsAbi: true));
        Assert.NotEmpty(JitCompiler.EmitArm64MachineCode(ir));
        Assert.NotEmpty(JitCompiler.EmitWasmModule(ir));

        using var mod = JitCompiler.Compile(ir, null, backend);
        var fDirect = mod.GetFunction("direct_eq_ne");
        Assert.Equal(17.0, fDirect.InvokeF64(3.0, 3.0, 7.0, 100.0));
        Assert.Equal(17.0, fDirect.InvokeF64(-0.0, +0.0, 7.0, 100.0));
        Assert.Equal(97.0, fDirect.InvokeF64(3.0, 5.0, 7.0, 100.0));
        Assert.Equal(103.0, fDirect.InvokeF64(3.0, 4.0, 7.0, 100.0));
        Assert.Equal(103.0, fDirect.InvokeF64(3.0, double.NaN, 7.0, 100.0));
        Assert.True(double.IsNaN(fDirect.InvokeF64(double.NaN, 3.0, 7.0, 100.0)));

        var fLoop = mod.GetFunction("std_loop_f64");
        Assert.Equal(-999.0, BitConverter.Int64BitsToDouble(fLoop.InvokeRaw(BitConverter.DoubleToInt64Bits(double.NaN), 3)));
        double finiteLoop = BitConverter.Int64BitsToDouble(fLoop.InvokeRaw(BitConverter.DoubleToInt64Bits(2.0), 4));
        Assert.False(double.IsNaN(finiteLoop));

        var fSwap = mod.GetFunction("swap_caller");
        // x = 5, y = 9 -> (9 * 10 - 5) + (5 + 9) = 85 + 14 = 99
        Assert.Equal(99L, fSwap.InvokeI64(4L, 7L));
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void ScanIntrinsics_And_UnsignedBoundsChecks_MatchAcrossAllVectorBoundaries(JitBackendKind backend)
    {
        var mb = new IrModuleBuilder();
        var bmp = mb.AddAsciiBitmapRanges(('a', 'z'), ('0', '9'));
        var blob = mb.AddConstData([10, 20, 30, 40, 50]);

        var fnSkipBmp = mb.DefineFunction("skip_bmp", IrType.I32, IrType.I32);
        fnSkipBmp.Return(fnSkipBmp.SkipCharBitmapU16(new BufferId(0), fnSkipBmp.ArgI32(0), bmp));

        var fnFindCh = mb.DefineFunction("find_ch", IrType.I32, IrType.I32);
        fnFindCh.Return(fnFindCh.FindCharU16(new BufferId(0), fnFindCh.ArgI32(0), fnFindCh.ConstI32('!')));

        var fnFindRng = mb.DefineFunction("find_rng", IrType.I32, IrType.I32);
        fnFindRng.Return(fnFindRng.FindCharRangeU16(new BufferId(0), fnFindRng.ArgI32(0), fnFindRng.ConstI32('A'), fnFindRng.ConstI32('Z')));

        var fnDataDyn = mb.DefineFunction("data_dyn", IrType.I32, IrType.I32);
        fnDataDyn.Return(fnDataDyn.DataLoadU16(blob, fnDataDyn.ArgI32(0)));

        var fnBufDyn = mb.DefineFunction("buf_dyn", IrType.I32, IrType.I32);
        fnBufDyn.Return(fnBufDyn.BufLoadI32(new BufferId(0), fnBufDyn.ArgI32(0)));

        using var mod = JitCompiler.Compile(mb.Build(), null, backend);
        var fSkipBmp = mod.GetFunction("skip_bmp");
        var fFindCh = mod.GetFunction("find_ch");
        var fFindRng = mod.GetFunction("find_rng");
        var fDataDyn = mod.GetFunction("data_dyn");
        var fBufDyn = mod.GetFunction("buf_dyn");

        // Test every length across 8, 16, 24, 32, 48, 64 char boundaries (VEX-128 -> AVX2-256 transitions)
        for (int len = 0; len <= 72; len++)
        {
            string s = new string('a', len) + "!Z" + new string('b', 10);
            Assert.Equal(len, (int)fSkipBmp.InvokeWithReadOnlyChars(s, 0));
            Assert.Equal(len, (int)fFindCh.InvokeWithReadOnlyChars(s, 0));
            Assert.Equal(len + 1, (int)fFindRng.InvokeWithReadOnlyChars(s, 0));
        }

        // Single-branch unsigned bounds checks must trap on negative AND int.MaxValue overflow offsets
        Assert.Equal(20 | (30 << 8), fDataDyn.InvokeI32(1));
        BackendTestData.AssertTrap(TrapKind.DataOutOfBounds, () => fDataDyn.InvokeI32(-1));
        BackendTestData.AssertTrap(TrapKind.DataOutOfBounds, () => fDataDyn.InvokeI32(4));
        BackendTestData.AssertTrap(TrapKind.DataOutOfBounds, () => fDataDyn.InvokeI32(int.MaxValue));

        byte[] rawBuf = [1, 2, 3, 4, 5, 6];
        Assert.Equal(0x05040302, (int)fBufDyn.InvokeWithReadOnlyBytes(rawBuf, 1));
        BackendTestData.AssertTrap(TrapKind.BufferOutOfBounds, () => fBufDyn.InvokeWithReadOnlyBytes(rawBuf, -1));
        BackendTestData.AssertTrap(TrapKind.BufferOutOfBounds, () => fBufDyn.InvokeWithReadOnlyBytes(rawBuf, 3));
        BackendTestData.AssertTrap(TrapKind.BufferOutOfBounds, () => fBufDyn.InvokeWithReadOnlyBytes(rawBuf, int.MaxValue));
    }
}
