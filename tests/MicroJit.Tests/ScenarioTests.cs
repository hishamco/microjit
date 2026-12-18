using System.Text;
using MicroJit.Ir;
using MicroJit.Runtime;
using Xunit;

namespace MicroJit.Tests;

/// <summary>
/// End-to-end integration scenarios modeling NCalc, Regex, Jint (NaN-boxing), and Fluid (template buffers).
/// </summary>
public sealed class ScenarioTests
{
    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void NCalcStyleFormula_EvaluatesExact(JitBackendKind backend)
    {
        var mb = new IrModuleBuilder();
        var fn = mb.DefineFunction("formula", IrType.F64, IrType.F64, IrType.F64, IrType.F64);
        var x = fn.ArgF64(0);
        var y = fn.ArgF64(1);
        var z = fn.ArgF64(2);
        var num = fn.Add(fn.Mul(x, y), fn.Sqrt(z));
        var den = fn.Add(fn.Max(x, fn.ConstF64(1.0)), fn.Floor(y));
        fn.Return(fn.Div(num, den));

        using var cm = JitCompiler.Compile(mb.Build(), null, backend);
        using var session = cm.CreateSession("formula");

        double expected = (3.5 * 4.7 + Math.Sqrt(16.0)) / (Math.Max(3.5, 1.0) + Math.Floor(4.7));
        BackendTestData.AssertDoubleBitsEqual(expected, session.InvokeF64(3.5, 4.7, 16.0));
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void RegexStyleIdentifierAndLiteralScanner_MatchesExact(JitBackendKind backend)
    {
        var mb = new IrModuleBuilder();
        var startBmp = mb.AddAsciiBitmapRanges(('a', 'z'), ('A', 'Z'), ('_', '_'));
        var contBmp = mb.AddAsciiBitmapRanges(('a', 'z'), ('A', 'Z'), ('0', '9'), ('_', '_'));
        var httpLit = mb.AddConstData(Encoding.Unicode.GetBytes("http"));

        var fn = mb.DefineFunction("count_ids", IrType.I32);
        var pos = fn.DeclareLocalI32();
        var count = fn.DeclareLocalI32();
        var charLen = fn.ShrU(fn.BufLen(new BufferId(0)), fn.ConstI32(1));

        var loop = fn.DefineLabel();
        var done = fn.DefineLabel();
        fn.MarkLabel(loop);
        fn.CheckFuel(1);
        var start = fn.FindCharBitmapU16(new BufferId(0), fn.LoadLocal(pos), startBmp);
        fn.BranchIfTrue(fn.LtS(start, fn.ConstI32(0)), done);
        var end = fn.SkipCharBitmapU16(new BufferId(0), fn.Add(start, fn.ConstI32(1)), contBmp);
        fn.StoreLocal(count, fn.Add(fn.LoadLocal(count), fn.ConstI32(1)));
        fn.StoreLocal(pos, end);
        fn.BranchIfTrue(fn.LtS(end, charLen), loop);
        fn.MarkLabel(done);
        fn.Return(fn.LoadLocal(count));

        var fMatch = mb.DefineFunction("has_http", IrType.I32, IrType.I32);
        fMatch.Return(fMatch.MatchBytes(new BufferId(0), fMatch.Shl(fMatch.ArgI32(0), fMatch.ConstI32(1)), httpLit, fMatch.ConstI32(0), fMatch.ConstI32(8)));

        using var cm = JitCompiler.Compile(mb.Build(), null, backend);
        string sample = "  var foo_1 = bar2 + 12345; // _baz99 & https://example.com";

        Assert.Equal(7L, cm.GetFunction("count_ids").InvokeWithReadOnlyChars(sample));
        int httpIdx = sample.IndexOf("https", StringComparison.Ordinal);
        Assert.Equal(1L, cm.GetFunction("has_http").InvokeWithReadOnlyChars(sample, httpIdx));
        Assert.Equal(0L, cm.GetFunction("has_http").InvokeWithReadOnlyChars(sample, 0));
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void JintStyleNanBoxedLoop_ComputesExactSum(JitBackendKind backend)
    {
        var mb = new IrModuleBuilder();
        var fn = mb.DefineFunction("nanbox_sum", IrType.I64, IrType.I32);
        var i = fn.DeclareLocalI32();
        var accBox = fn.DeclareLocalI64();
        fn.StoreLocal(accBox, fn.BitCastToI64(fn.ConstF64(0.0)));
        var limit = fn.ArgI32(0);

        fn.While(() => fn.LtS(fn.LoadLocal(i), limit), () =>
        {
            var cur = fn.BitCastToF64(fn.LoadLocal(accBox));
            fn.StoreLocal(accBox, fn.BitCastToI64(fn.Add(cur, fn.ToF64(fn.LoadLocal(i)))));
            fn.StoreLocal(i, fn.Add(fn.LoadLocal(i), fn.ConstI32(1)));
        });
        fn.Return(fn.LoadLocal(accBox));

        using var cm = JitCompiler.Compile(mb.Build(), null, backend);
        long bits = cm.GetFunction("nanbox_sum").InvokeI64(1000);
        BackendTestData.AssertDoubleBitsEqual(499500.0, BitConverter.Int64BitsToDouble(bits));
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void FluidStyleTemplateWriter_RendersAndBoundsChecks(JitBackendKind backend)
    {
        var mb = new IrModuleBuilder();
        var prefix = mb.AddConstData(Encoding.Unicode.GetBytes("Hello, "));

        var fn = mb.DefineFunction("render", IrType.I32);
        var outPos = fn.DeclareLocalI32();
        var idx = fn.DeclareLocalI32();
        var prefixChars = fn.ConstI32(7);

        fn.While(() => fn.LtS(fn.LoadLocal(idx), prefixChars), () =>
        {
            var bo = fn.Shl(fn.LoadLocal(idx), fn.ConstI32(1));
            fn.BufStoreU16(new BufferId(1), bo, fn.DataLoadU16(prefix, bo));
            fn.StoreLocal(idx, fn.Add(fn.LoadLocal(idx), fn.ConstI32(1)));
        });
        fn.StoreLocal(outPos, prefixChars);
        fn.StoreLocal(idx, fn.ConstI32(0));

        var inChars = fn.ShrU(fn.BufLen(new BufferId(0)), fn.ConstI32(1));
        fn.While(() => fn.LtS(fn.LoadLocal(idx), inChars), () =>
        {
            var ch = fn.BufLoadU16(new BufferId(0), fn.Shl(fn.LoadLocal(idx), fn.ConstI32(1)));
            var chLoc = fn.DeclareLocalI32();
            fn.StoreLocal(chLoc, ch);
            fn.If(fn.And(fn.GeS(ch, fn.ConstI32('a')), fn.LeS(ch, fn.ConstI32('z'))),
                () => fn.StoreLocal(chLoc, fn.Sub(ch, fn.ConstI32(32))));
            fn.BufStoreU16(new BufferId(1), fn.Shl(fn.LoadLocal(outPos), fn.ConstI32(1)), fn.LoadLocal(chLoc));
            fn.StoreLocal(outPos, fn.Add(fn.LoadLocal(outPos), fn.ConstI32(1)));
            fn.StoreLocal(idx, fn.Add(fn.LoadLocal(idx), fn.ConstI32(1)));
        });
        fn.Return(fn.LoadLocal(outPos));

        using var cm = JitCompiler.Compile(mb.Build(), null, backend);
        using var session = cm.CreateSession("render");

        Span<char> output = stackalloc char[64];
        int written = (int)session.InvokeWithCharsReadAndWrite("sebastien", output);
        Assert.Equal("Hello, SEBASTIEN", output[..written].ToString());

        char[] tiny = new char[5];
        BackendTestData.AssertTrap(TrapKind.BufferOutOfBounds, () => cm.GetFunction("render").InvokeWithCharsReadAndWrite("sebastien", tiny));
    }
}
