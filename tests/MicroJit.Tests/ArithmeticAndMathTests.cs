using MicroJit.Ir;
using MicroJit.Runtime;
using Xunit;

namespace MicroJit.Tests;

public sealed class ArithmeticAndMathTests
{
    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void I32_AllArithmeticAndBitwiseOps_MatchCSharp(JitBackendKind backend)
    {
        var mb = new IrModuleBuilder();
        var fn = mb.DefineFunction("i32_ops", IrType.I32, IrType.I32, IrType.I32);
        var a = fn.ArgI32(0);
        var b = fn.ArgI32(1);

        var v = fn.Add(a, b);
        v = fn.Sub(v, fn.ConstI32(7));
        v = fn.Mul(v, fn.Neg(b));
        v = fn.Xor(v, fn.And(a, b));
        v = fn.Or(v, fn.Shl(a, fn.ConstI32(3)));
        v = fn.Add(v, fn.ShrS(b, fn.ConstI32(1)));
        v = fn.Add(v, fn.ShrU(a, fn.ConstI32(2)));
        v = fn.DivS(v, fn.ConstI32(3));
        v = fn.Add(v, fn.RemS(a, fn.ConstI32(5)));
        fn.Return(v);

        using var cm = JitCompiler.Compile(mb.Build(), null, backend);
        var f = cm.GetFunction("i32_ops");

        foreach (var (x, y) in new[] { (17, 9), (-100, 13), (0, 1), (int.MaxValue / 4, -7), (-1, -1) })
        {
            int expected = unchecked(x + y);
            expected = unchecked(expected - 7);
            expected = unchecked(expected * (-y));
            expected ^= (x & y);
            expected |= (x << 3);
            expected = unchecked(expected + (y >> 1));
            expected = unchecked(expected + (int)((uint)x >> 2));
            expected /= 3;
            expected = unchecked(expected + (x % 5));

            Assert.Equal(expected, f.InvokeI32(x, y));
        }
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void I32_VariableShiftMasking_MatchesSpec(JitBackendKind backend)
    {
        var mb = new IrModuleBuilder();
        var fShl = mb.DefineFunction("shl", IrType.I32, IrType.I32, IrType.I32);
        fShl.Return(fShl.Shl(fShl.ArgI32(0), fShl.ArgI32(1)));

        var fShrS = mb.DefineFunction("shrs", IrType.I32, IrType.I32, IrType.I32);
        fShrS.Return(fShrS.ShrS(fShrS.ArgI32(0), fShrS.ArgI32(1)));

        var fShrU = mb.DefineFunction("shru", IrType.I32, IrType.I32, IrType.I32);
        fShrU.Return(fShrU.ShrU(fShrU.ArgI32(0), fShrU.ArgI32(1)));

        using var cm = JitCompiler.Compile(mb.Build(), null, backend);
        Assert.Equal(-16 << (35 & 31), cm.GetFunction("shl").InvokeI32(-16, 35));
        Assert.Equal(-16 >> (35 & 31), cm.GetFunction("shrs").InvokeI32(-16, 35));
        Assert.Equal((int)(unchecked((uint)(-16)) >> (35 & 31)), cm.GetFunction("shru").InvokeI32(-16, 35));
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void I64_AllArithmeticBitwiseAndLargeImmediates_MatchCSharp(JitBackendKind backend)
    {
        const long bigImm = 0x1234_5678_9ABC_DEF0L;
        var mb = new IrModuleBuilder();
        var fn = mb.DefineFunction("i64_ops", IrType.I64, IrType.I64, IrType.I64);
        var a = fn.ArgI64(0);
        var b = fn.ArgI64(1);

        var v = fn.Xor(fn.Add(a, fn.ConstI64(bigImm)), b);
        v = fn.Sub(v, fn.Mul(b, fn.ConstI64(13)));
        v = fn.Or(v, fn.And(a, fn.Neg(b)));
        v = fn.Add(fn.Shl(v, fn.ConstI64(5)), fn.ShrU(v, fn.ConstI64(7)));
        v = fn.Add(fn.DivS(v, fn.ConstI64(11)), fn.RemS(a, fn.ConstI64(17)));
        v = fn.Add(v, fn.ShrS(a, b));
        fn.Return(v);

        using var cm = JitCompiler.Compile(mb.Build(), null, backend);
        var f = cm.GetFunction("i64_ops");

        foreach (var (x, y) in new[] { (1234567890123L, 5L), (-987654321098L, 67L), (0L, 1L) })
        {
            long expected = unchecked((x + bigImm) ^ y);
            expected = unchecked(expected - y * 13L);
            expected |= (x & unchecked(-y));
            expected = unchecked((expected << 5) + (long)((ulong)expected >> 7));
            expected = unchecked((expected / 11L) + (x % 17L));
            expected = unchecked(expected + (x >> ((int)y & 63)));

            Assert.Equal(expected, f.InvokeI64(x, y));
        }
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void CompileTimeConstantFolding_ProducesExactResults(JitBackendKind backend)
    {
        var mb = new IrModuleBuilder();
        var f32 = mb.DefineFunction("fold32", IrType.I32);
        var c32 = f32.Xor(
            f32.Or(
                f32.And(f32.Mul(f32.Add(f32.ConstI32(10), f32.ConstI32(20)), f32.Sub(f32.ConstI32(9), f32.ConstI32(4))), f32.ConstI32(0xFF)),
                f32.Shl(f32.ConstI32(3), f32.ConstI32(4))),
            f32.Neg(f32.ShrU(f32.ConstI32(-16), f32.ConstI32(2))));
        f32.Return(c32);

        var f64 = mb.DefineFunction("fold64", IrType.F64);
        var cf = f64.Div(
            f64.Mul(f64.Add(f64.ConstF64(1.5), f64.ConstF64(2.5)), f64.Sub(f64.ConstF64(10.0), f64.ConstF64(3.0))),
            f64.ConstF64(4.0));
        f64.Return(cf);

        using var cm = JitCompiler.Compile(mb.Build(), null, backend);
        int exp32 = (((10 + 20) * (9 - 4) & 0xFF) | (3 << 4)) ^ (-(int)(unchecked((uint)(-16)) >> 2));
        Assert.Equal(exp32, cm.GetFunction("fold32").InvokeI32());
        BackendTestData.AssertDoubleBitsEqual(((1.5 + 2.5) * (10.0 - 3.0)) / 4.0, cm.GetFunction("fold64").InvokeF64());
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void F64_MathOpsAndSpecialValues_MatchIEEE754(JitBackendKind backend)
    {
        var mb = new IrModuleBuilder();
        var fSqrt = mb.DefineFunction("sqrt", IrType.F64, IrType.F64); fSqrt.Return(fSqrt.Sqrt(fSqrt.ArgF64(0)));
        var fAbs = mb.DefineFunction("abs", IrType.F64, IrType.F64); fAbs.Return(fAbs.Abs(fAbs.ArgF64(0)));
        var fNeg = mb.DefineFunction("neg", IrType.F64, IrType.F64); fNeg.Return(fNeg.Neg(fNeg.ArgF64(0)));
        var fFloor = mb.DefineFunction("floor", IrType.F64, IrType.F64); fFloor.Return(fFloor.Floor(fFloor.ArgF64(0)));
        var fCeil = mb.DefineFunction("ceil", IrType.F64, IrType.F64); fCeil.Return(fCeil.Ceil(fCeil.ArgF64(0)));
        var fMin = mb.DefineFunction("min", IrType.F64, IrType.F64, IrType.F64); fMin.Return(fMin.Min(fMin.ArgF64(0), fMin.ArgF64(1)));
        var fMax = mb.DefineFunction("max", IrType.F64, IrType.F64, IrType.F64); fMax.Return(fMax.Max(fMax.ArgF64(0), fMax.ArgF64(1)));

        using var cm = JitCompiler.Compile(mb.Build(), null, backend);

        BackendTestData.AssertDoubleBitsEqual(4.0, cm.GetFunction("sqrt").InvokeF64(16.0));
        Assert.True(double.IsNaN(cm.GetFunction("sqrt").InvokeF64(-1.0)));
        BackendTestData.AssertDoubleBitsEqual(42.5, cm.GetFunction("abs").InvokeF64(-42.5));
        BackendTestData.AssertDoubleBitsEqual(0.0, cm.GetFunction("abs").InvokeF64(-0.0));
        BackendTestData.AssertDoubleBitsEqual(-0.0, cm.GetFunction("neg").InvokeF64(0.0));
        BackendTestData.AssertDoubleBitsEqual(2.0, cm.GetFunction("floor").InvokeF64(2.9));
        BackendTestData.AssertDoubleBitsEqual(-3.0, cm.GetFunction("floor").InvokeF64(-2.1));
        BackendTestData.AssertDoubleBitsEqual(3.0, cm.GetFunction("ceil").InvokeF64(2.1));
        BackendTestData.AssertDoubleBitsEqual(-2.0, cm.GetFunction("ceil").InvokeF64(-2.9));
        BackendTestData.AssertDoubleBitsEqual(-5.0, cm.GetFunction("min").InvokeF64(3.0, -5.0));
        BackendTestData.AssertDoubleBitsEqual(3.0, cm.GetFunction("max").InvokeF64(3.0, -5.0));
        Assert.True(double.IsPositiveInfinity(cm.GetFunction("max").InvokeF64(double.PositiveInfinity, 1.0)));
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void F64_Comparisons_HandleNaNAndSignedZero(JitBackendKind backend)
    {
        var mb = new IrModuleBuilder();
        var fn = mb.DefineFunction("cmp_mask", IrType.I32, IrType.F64, IrType.F64);
        var a = fn.ArgF64(0);
        var b = fn.ArgF64(1);
        var mask = fn.Or(fn.Shl(fn.Eq(a, b), fn.ConstI32(0)),
                   fn.Or(fn.Shl(fn.Ne(a, b), fn.ConstI32(1)),
                   fn.Or(fn.Shl(fn.Lt(a, b), fn.ConstI32(2)),
                   fn.Or(fn.Shl(fn.Le(a, b), fn.ConstI32(3)),
                   fn.Or(fn.Shl(fn.Gt(a, b), fn.ConstI32(4)),
                         fn.Shl(fn.Ge(a, b), fn.ConstI32(5)))))));
        fn.Return(mask);

        using var cm = JitCompiler.Compile(mb.Build(), null, backend);
        var f = cm.GetFunction("cmp_mask");

        static int Eval(CompiledFunction f, double x, double y) =>
            (int)f.InvokeRaw(BitConverter.DoubleToInt64Bits(x), BitConverter.DoubleToInt64Bits(y));

        Assert.Equal(0b000010, Eval(f, double.NaN, 1.0));         // only Ne
        Assert.Equal(0b000010, Eval(f, 1.0, double.NaN));         // only Ne
        Assert.Equal(0b000010, Eval(f, double.NaN, double.NaN));  // only Ne
        Assert.Equal(0b101001, Eval(f, -0.0, +0.0));              // Eq, Le, Ge
        Assert.Equal(0b001110, Eval(f, -5.0, 2.0));               // Ne, Lt, Le
        Assert.Equal(0b110010, Eval(f, 7.0, 2.0));                // Ne, Gt, Ge
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void ConversionsAndBitcasts_AllPathsExact(JitBackendKind backend)
    {
        var mb = new IrModuleBuilder();
        var fSext = mb.DefineFunction("sext", IrType.I64, IrType.I32); fSext.Return(fSext.ToI64(fSext.ArgI32(0)));
        var fZext = mb.DefineFunction("zext", IrType.I64, IrType.I32); fZext.Return(fZext.ToI64Unsigned(fZext.ArgI32(0)));
        var fTrunc = mb.DefineFunction("trunc", IrType.I32, IrType.I64); fTrunc.Return(fTrunc.ToI32(fTrunc.ArgI64(0)));
        var fI32F = mb.DefineFunction("i32f", IrType.F64, IrType.I32); fI32F.Return(fI32F.ToF64(fI32F.ArgI32(0)));
        var fI64F = mb.DefineFunction("i64f", IrType.F64, IrType.I64); fI64F.Return(fI64F.ToF64(fI64F.ArgI64(0)));
        var fFI32 = mb.DefineFunction("fi32", IrType.I32, IrType.F64); fFI32.Return(fFI32.ToI32(fFI32.ArgF64(0)));
        var fFI64 = mb.DefineFunction("fi64", IrType.I64, IrType.F64); fFI64.Return(fFI64.ToI64(fFI64.ArgF64(0)));
        var fBit = mb.DefineFunction("bit", IrType.I64, IrType.F64);
        fBit.Return(fBit.BitCastToI64(fBit.BitCastToF64(fBit.BitCastToI64(fBit.ArgF64(0)))));

        using var cm = JitCompiler.Compile(mb.Build(), null, backend);

        Assert.Equal(-1L, cm.GetFunction("sext").InvokeI64(-1));
        Assert.Equal(0xFFFF_FFFFL, cm.GetFunction("zext").InvokeI64(-1));
        Assert.Equal(unchecked((int)0x1234_5678_9ABC_DEF0L), cm.GetFunction("trunc").InvokeI32(0x1234_5678_9ABC_DEF0L));
        Assert.Equal(-42.0, BitConverter.Int64BitsToDouble(cm.GetFunction("i32f").InvokeRaw(-42)));
        Assert.Equal(1_000_000_000_000.0, BitConverter.Int64BitsToDouble(cm.GetFunction("i64f").InvokeRaw(1_000_000_000_000L)));
        Assert.Equal(-123, (int)cm.GetFunction("fi32").InvokeRaw(BitConverter.DoubleToInt64Bits(-123.9)));
        Assert.Equal(9876543210L, cm.GetFunction("fi64").InvokeRaw(BitConverter.DoubleToInt64Bits(9876543210.7)));
        long piBits = BitConverter.DoubleToInt64Bits(Math.PI);
        Assert.Equal(piBits, cm.GetFunction("bit").InvokeRaw(piBits));
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void HighRegisterPressure_SpillsAndReloadsCorrectly(JitBackendKind backend)
    {
        // Simultaneously live 12 GPRs and 8 XMMs to force register-cache eviction to stack slots
        var mb = new IrModuleBuilder();

        var fGpr = mb.DefineFunction("gpr_pressure", IrType.I64, IrType.I64);
        var x = fGpr.ArgI64(0);
        var g = new ValI64[12];
        for (int i = 0; i < 12; i++)
            g[i] = fGpr.Add(fGpr.Mul(x, fGpr.ConstI64(i + 1)), fGpr.ConstI64(i * 10));
        var gSum = g[0];
        for (int i = 1; i < 12; i++)
            gSum = fGpr.Add(gSum, g[i]);
        fGpr.Return(gSum);

        var fFp = mb.DefineFunction("fp_pressure", IrType.F64, IrType.F64);
        var fx = fFp.ArgF64(0);
        var fv = new ValF64[8];
        for (int i = 0; i < 8; i++)
            fv[i] = fFp.Add(fFp.Mul(fx, fFp.ConstF64(i + 1.5)), fFp.ConstF64(i * 0.25));
        var fSum = fv[0];
        for (int i = 1; i < 8; i++)
            fSum = fFp.Add(fSum, fv[i]);
        fFp.Return(fSum);

        using var cm = JitCompiler.Compile(mb.Build(), null, backend);

        long expectedG = Enumerable.Range(0, 12).Sum(i => 7L * (i + 1) + i * 10L);
        Assert.Equal(expectedG, cm.GetFunction("gpr_pressure").InvokeI64(7));

        double expectedF = Enumerable.Range(0, 8).Sum(i => 3.0 * (i + 1.5) + i * 0.25);
        BackendTestData.AssertDoubleBitsEqual(expectedF, cm.GetFunction("fp_pressure").InvokeF64(3.0));
    }
}
