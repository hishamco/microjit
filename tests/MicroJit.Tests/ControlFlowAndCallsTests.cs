using MicroJit.Ir;
using MicroJit.Runtime;
using Xunit;

namespace MicroJit.Tests;

public sealed class ControlFlowAndCallsTests
{
    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void FusedCompareAndBranch_AllIntegerComparisons(JitBackendKind backend)
    {
        var mb = new IrModuleBuilder();
        var fn = mb.DefineFunction("classify", IrType.I32, IrType.I32, IrType.I32);
        var a = fn.ArgI32(0);
        var b = fn.ArgI32(1);
        var res = fn.DeclareLocalI32();

        fn.IfElse(fn.LtS(a, b),
            () => fn.StoreLocal(res, fn.ConstI32(-1)),
            () => fn.IfElse(fn.GtS(a, b),
                () => fn.StoreLocal(res, fn.ConstI32(1)),
                () => fn.StoreLocal(res, fn.ConstI32(0))));
        fn.Return(fn.LoadLocal(res));

        using var cm = JitCompiler.Compile(mb.Build(), null, backend);
        var f = cm.GetFunction("classify");
        Assert.Equal(-1, f.InvokeI32(-10, 5));
        Assert.Equal(0, f.InvokeI32(42, 42));
        Assert.Equal(1, f.InvokeI32(100, -3));
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void SwitchJumpTable_HandlesInBoundsOutOfBoundsAndNegative(JitBackendKind backend)
    {
        var mb = new IrModuleBuilder();
        var fn = mb.DefineFunction("sw", IrType.I32, IrType.I32);
        var l0 = fn.DefineLabel();
        var l1 = fn.DefineLabel();
        var l2 = fn.DefineLabel();
        var l3 = fn.DefineLabel();
        var lDef = fn.DefineLabel();

        fn.Switch(fn.ArgI32(0), lDef, l0, l1, l2, l3);
        fn.MarkLabel(l0); fn.Return(fn.ConstI32(10));
        fn.MarkLabel(l1); fn.Return(fn.ConstI32(20));
        fn.MarkLabel(l2); fn.Return(fn.ConstI32(30));
        fn.MarkLabel(l3); fn.Return(fn.ConstI32(40));
        fn.MarkLabel(lDef); fn.Return(fn.ConstI32(-99));

        using var cm = JitCompiler.Compile(mb.Build(), null, backend);
        var f = cm.GetFunction("sw");

        Assert.Equal(10, f.InvokeI32(0));
        Assert.Equal(20, f.InvokeI32(1));
        Assert.Equal(30, f.InvokeI32(2));
        Assert.Equal(40, f.InvokeI32(3));
        Assert.Equal(-99, f.InvokeI32(4));
        Assert.Equal(-99, f.InvokeI32(int.MaxValue));
        Assert.Equal(-99, f.InvokeI32(-1));
        Assert.Equal(-99, f.InvokeI32(int.MinValue));
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void ManyLocals_PinnedAndStackBacked_SurviveLoopsAndCalls(JitBackendKind backend)
    {
        var mb = new IrModuleBuilder();
        var helper = mb.DeclareHelper(IrType.I32, IrType.I32);

        // 8 I32 locals + 4 F64 locals (> pinned register count on both x64 and ARM64)
        var fn = mb.DefineFunction("many_locals", IrType.F64, IrType.I32);
        var iLocs = Enumerable.Range(0, 8).Select(_ => fn.DeclareLocalI32()).ToArray();
        var fLocs = Enumerable.Range(0, 4).Select(_ => fn.DeclareLocalF64()).ToArray();
        var n = fn.ArgI32(0);

        var idx = iLocs[0];
        fn.While(() => fn.LtS(fn.LoadLocal(idx), n), () =>
        {
            var cur = fn.LoadLocal(idx);
            var h = fn.CallHelperI32(helper, cur.AsValue()); // Forces non-leaf + register preservation across call!
            for (int k = 1; k < 8; k++)
                fn.StoreLocal(iLocs[k], fn.Add(fn.LoadLocal(iLocs[k]), fn.Add(h, fn.ConstI32(k))));
            for (int k = 0; k < 4; k++)
                fn.StoreLocal(fLocs[k], fn.Add(fn.LoadLocal(fLocs[k]), fn.ToF64(fn.LoadLocal(iLocs[k + 1]))));
            fn.StoreLocal(idx, fn.Add(cur, fn.ConstI32(1)));
        });

        var total = fn.ConstF64(0.0);
        for (int k = 1; k < 8; k++) total = fn.Add(total, fn.ToF64(fn.LoadLocal(iLocs[k])));
        for (int k = 0; k < 4; k++) total = fn.Add(total, fn.LoadLocal(fLocs[k]));
        fn.Return(total);

        var reg = new HostHelperRegistry();
        reg.RegisterI32(x => x * 2 + 1);

        using var cm = JitCompiler.Compile(mb.Build(), reg, backend);
        double actual = BitConverter.Int64BitsToDouble(cm.GetFunction("many_locals").InvokeRaw(10));

        int[] expI = new int[8];
        double[] expF = new double[4];
        for (int i = 0; i < 10; i++)
        {
            int h = i * 2 + 1;
            for (int k = 1; k < 8; k++) expI[k] += h + k;
            for (int k = 0; k < 4; k++) expF[k] += expI[k + 1];
        }
        double expected = expI.Skip(1).Sum(v => (double)v) + expF.Sum();
        BackendTestData.AssertDoubleBitsEqual(expected, actual);
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void CallLocal_FourArgsMixedTypesAndMutualRecursion(JitBackendKind backend)
    {
        var mb = new IrModuleBuilder();

        var fMix = mb.DeclareFunction("mix4", IrType.F64, IrType.I32, IrType.I64, IrType.F64, IrType.I32);
        var bMix = mb.GetBuilder(fMix);
        var r = bMix.Add(
            bMix.Add(bMix.ToF64(bMix.ArgI32(0)), bMix.ToF64(bMix.ArgI64(1))),
            bMix.Mul(bMix.ArgF64(2), bMix.ToF64(bMix.ArgI32(3))));
        bMix.Return(r);

        var fCaller = mb.DefineFunction("caller", IrType.F64, IrType.I32);
        var x = fCaller.ArgI32(0);
        fCaller.Return(fCaller.CallLocalF64(fMix, x.AsValue(), fCaller.ConstI64(1000).AsValue(), fCaller.ConstF64(2.5).AsValue(), fCaller.ConstI32(4).AsValue()));

        // Mutual recursion: is_even / is_odd
        var fEven = mb.DeclareFunction("is_even", IrType.I32, IrType.I32);
        var fOdd = mb.DeclareFunction("is_odd", IrType.I32, IrType.I32);

        var bEven = mb.GetBuilder(fEven);
        var en = bEven.ArgI32(0);
        var eRes = bEven.DeclareLocalI32();
        bEven.IfElse(bEven.Eq(en, bEven.ConstI32(0)),
            () => bEven.StoreLocal(eRes, bEven.ConstI32(1)),
            () => bEven.StoreLocal(eRes, bEven.CallLocalI32(fOdd, bEven.Sub(en, bEven.ConstI32(1)).AsValue())));
        bEven.Return(bEven.LoadLocal(eRes));

        var bOdd = mb.GetBuilder(fOdd);
        var on = bOdd.ArgI32(0);
        var oRes = bOdd.DeclareLocalI32();
        bOdd.IfElse(bOdd.Eq(on, bOdd.ConstI32(0)),
            () => bOdd.StoreLocal(oRes, bOdd.ConstI32(0)),
            () => bOdd.StoreLocal(oRes, bOdd.CallLocalI32(fEven, bOdd.Sub(on, bOdd.ConstI32(1)).AsValue())));
        bOdd.Return(bOdd.LoadLocal(oRes));

        using var cm = JitCompiler.Compile(mb.Build(), null, backend);
        Assert.Equal(1017.0, BitConverter.Int64BitsToDouble(cm.GetFunction("caller").InvokeRaw(7)));
        Assert.Equal(1, cm.GetFunction(fEven).InvokeI32(18));
        Assert.Equal(0, cm.GetFunction(fEven).InvokeI32(19));
        Assert.Equal(1, cm.GetFunction(fOdd).InvokeI32(19));
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void CallHelper_WithHandleTableAndExceptionPropagation(JitBackendKind backend)
    {
        var mb = new IrModuleBuilder();
        var hAppend = mb.DeclareHelper(IrType.I32, IrType.I32, IrType.I32);
        var hBoom = mb.DeclareHelper(IrType.I32);

        var fn = mb.DefineFunction("use_handles", IrType.I32, IrType.I32, IrType.I32);
        fn.Return(fn.CallHelperI32(hAppend, fn.ArgI32(0).AsValue(), fn.ArgI32(1).AsValue()));

        var fBoom = mb.DefineFunction("boom", IrType.I32);
        fBoom.Return(fBoom.CallHelperI32(hBoom));

        var reg = new HostHelperRegistry();
        reg.RegisterWithHost(new IrFunctionSignature(IrType.I32, IrType.I32, IrType.I32), (host, args) =>
        {
            var handle = new ObjectHandle((uint)args[0]);
            var list = host.Handles.Get<List<int>>(handle);
            list.Add((int)args[1]);
            return list.Count;
        });
        reg.Register(new IrFunctionSignature(IrType.I32), (_, _) => throw new InvalidOperationException("Host error 42"));

        var handles = new HandleTable();
        var list = new List<int> { 10, 20 };
        var hList = handles.Alloc(list);

        using var cm = JitCompiler.Compile(mb.Build(), reg, backend);
        Assert.Equal(3, cm.GetFunction("use_handles").InvokeI32((long)hList.Raw, 30, handles: handles));
        Assert.Equal([10, 20, 30], list);

        var ex = Assert.Throws<InvalidOperationException>(() => cm.GetFunction("boom").InvokeI32());
        Assert.Equal("Host error 42", ex.Message);
    }
}
