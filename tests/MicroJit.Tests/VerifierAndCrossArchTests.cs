using System.Buffers.Binary;
using MicroJit.Backends.X64;
using MicroJit.Ir;
using MicroJit.Runtime;
using Xunit;

namespace MicroJit.Tests;

public sealed class VerifierAndCrossArchTests
{
    [Fact]
    public void Verifier_RejectsUnmarkedLabel()
    {
        var mb = new IrModuleBuilder();
        var fn = mb.DefineFunction("bad_label", IrType.I32);
        var l = fn.DefineLabel();
        fn.Jump(l);

        Assert.Throws<IrVerificationException>(() => mb.Build());
    }

    [Fact]
    public void Verifier_RejectsDuplicateLabel()
    {
        var mb = new IrModuleBuilder();
        var fn = mb.DefineFunction("dup_label", IrType.I32);
        var l = fn.DefineLabel();
        fn.MarkLabel(l);
        fn.MarkLabel(l);
        fn.Return(fn.ConstI32(0));

        Assert.Throws<IrVerificationException>(() => mb.Build());
    }

    [Fact]
    public void Verifier_RejectsMissingTerminator()
    {
        var mb = new IrModuleBuilder();
        var fn = mb.DefineFunction("no_ret", IrType.I32);
        fn.ConstI32(1);

        Assert.Throws<IrVerificationException>(() => mb.Build());
    }

    [Fact]
    public void Verifier_RejectsSmallBitmapData()
    {
        var mb = new IrModuleBuilder();
        var smallData = mb.AddConstData([1, 2, 3]); // < 16 bytes
        var fn = mb.DefineFunction("bad_bmp", IrType.I32);
        fn.Return(fn.FindCharBitmapU16(new BufferId(0), fn.ConstI32(0), smallData));

        Assert.Throws<IrVerificationException>(() => mb.Build());
    }

    [Fact]
    public void Builder_RejectsCrossFunctionValueHandles()
    {
        var mb = new IrModuleBuilder();
        var f1 = mb.DefineFunction("f1", IrType.I32, IrType.I32);
        var f2 = mb.DefineFunction("f2", IrType.I32);
        var foreignArg = f1.ArgI32(0);

        Assert.Throws<InvalidOperationException>(() => f2.Add(foreignArg, f2.ConstI32(1)));
    }

    [Fact]
    public void Compiler_RejectsHelperSignatureMismatch()
    {
        var mb = new IrModuleBuilder();
        var h = mb.DeclareHelper(IrType.F64, IrType.F64);
        var fn = mb.DefineFunction("f", IrType.F64, IrType.F64);
        fn.Return(fn.CallHelperF64(h, fn.ArgF64(0).AsValue()));
        var mod = mb.Build();

        Assert.Throws<InvalidOperationException>(() => JitCompiler.Compile(mod, helpers: null));

        var wrongReg = new HostHelperRegistry();
        wrongReg.RegisterI32(x => x);
        Assert.Throws<InvalidOperationException>(() => JitCompiler.Compile(mod, wrongReg));
    }

    [Fact]
    public void IrDumper_ProducesReadableOutput()
    {
        var mb = new IrModuleBuilder();
        var fn = mb.DefineFunction("add1", IrType.I32, IrType.I32);
        fn.Return(fn.Add(fn.ArgI32(0), fn.ConstI32(1)));
        string dump = IrVerifier.Dump(mb.Build());

        Assert.Contains("fn add1(i32) -> i32", dump);
        Assert.Contains("AddI32", dump);
        Assert.Contains("Return", dump);
    }

    [Fact]
    public void Arm64Codegen_EmitsValidAlignedARMv8Instructions()
    {
        var mb = new IrModuleBuilder();
        var bmp = mb.AddAsciiBitmapRanges(('a', 'z'));
        var h = mb.DeclareHelper(IrType.I32, IrType.I32);

        var fn = mb.DefineFunction("arm_full", IrType.F64, IrType.F64, IrType.F64, IrType.I32);
        var locSum = fn.DeclareLocalF64();
        var locIdx = fn.DeclareLocalI32();
        fn.StoreLocal(locSum, fn.Add(fn.Sqrt(fn.ArgF64(0)), fn.Floor(fn.Ceil(fn.ArgF64(1)))));
        fn.StoreLocal(locIdx, fn.FindCharBitmapU16(new BufferId(0), fn.ArgI32(2), bmp));
        var hRes = fn.CallHelperI32(h, fn.LoadLocal(locIdx).AsValue());
        fn.Return(fn.Min(fn.LoadLocal(locSum), fn.ToF64(hRes)));

        var mod = mb.Build();
        byte[] arm64 = JitCompiler.EmitArm64MachineCode(mod);

        Assert.Equal(0, arm64.Length % 4);
        Assert.True(arm64.Length >= 128);

        bool hasRet = false, hasFsqrt = false, hasFrintm = false, hasFrintp = false, hasFadd = false, hasFcsel = false;
        for (int off = 0; off < arm64.Length; off += 4)
        {
            uint insn = BinaryPrimitives.ReadUInt32LittleEndian(arm64.AsSpan(off, 4));
            if (insn == 0xD65F_03C0u) hasRet = true;
            if (insn == 0x1E61_C000u) hasFsqrt = true;
            if (insn == 0x1E65_4000u) hasFrintm = true;
            if (insn == 0x1E64_C000u) hasFrintp = true;
            if (insn == 0x1E61_2800u) hasFadd = true;
            if ((insn & 0xFFE0_0C00u) == 0x1E60_0C00u) hasFcsel = true;
        }

        Assert.True(hasRet, "Expected ARM64 RET");
        Assert.True(hasFsqrt, "Expected ARM64 FSQRT");
        Assert.True(hasFrintm, "Expected ARM64 FRINTM (Floor)");
        Assert.True(hasFrintp, "Expected ARM64 FRINTP (Ceil)");
        Assert.True(hasFadd, "Expected ARM64 FADD");
        Assert.True(hasFcsel, "Expected ARM64 FCSEL (Min)");
    }

    [Fact]
    public void X64Codegen_WindowsAbiAndNoSse41Fallback_EmitCleanly()
    {
        var mb = new IrModuleBuilder();
        var fn = mb.DefineFunction("win_nosse41", IrType.F64, IrType.F64, IrType.F64, IrType.F64, IrType.F64);
        var r = fn.Add(fn.Floor(fn.ArgF64(0)), fn.Ceil(fn.ArgF64(1)));
        r = fn.Add(r, fn.Mul(fn.ArgF64(2), fn.ArgF64(3)));
        fn.Return(r);
        var mod = mb.Build();

        var winImg = X64BaselineCompiler.CompileModule(mod, forceWindowsAbi: true, forceSse41: false);
        Assert.True(winImg.MachineCode.Length > 64);

        var sysvNoSse41 = X64BaselineCompiler.CompileModule(mod, forceWindowsAbi: false, forceSse41: false);
        Assert.True(sysvNoSse41.MachineCode.Length > 64);
    }

    [Fact]
    public void Verifier_RejectsInvalidWindowOffsetsAndReadOnlyWindowStore()
    {
        // Offset + width exceeds verified window byte length
        var mb1 = new IrModuleBuilder();
        var fn1 = mb1.DefineFunction("win_oob_static", IrType.I32);
        var w1 = fn1.CheckBufWindow(new BufferId(0), fn1.ConstI32(0), 10);
        fn1.Return(fn1.WindowLoadI32(w1, 8)); // [8..12) > 10!
        Assert.Throws<IrVerificationException>(() => mb1.Build());

        // Negative window offset
        var mb2 = new IrModuleBuilder();
        var fn2 = mb2.DefineFunction("win_neg_off", IrType.I32);
        var w2 = fn2.CheckBufWindow(new BufferId(0), fn2.ConstI32(0), 10);
        fn2.Return(fn2.WindowLoadU8(w2, -1));
        Assert.Throws<IrVerificationException>(() => mb2.Build());

        // Writing to a read-only window
        var mb3 = new IrModuleBuilder();
        var fn3 = mb3.DefineFunction("win_ro_store", IrType.I32);
        var w3 = fn3.CheckBufWindow(new BufferId(0), fn3.ConstI32(0), 10, writable: false);
        fn3.WindowStoreU8(w3, 0, fn3.ConstI32(42));
        fn3.Return(fn3.ConstI32(0));
        Assert.Throws<IrVerificationException>(() => mb3.Build());

        // IrType.Ptr cannot appear in function signatures
        Assert.Throws<ArgumentException>(() => new IrFunctionSignature(IrType.Ptr));
        Assert.Throws<ArgumentException>(() => new IrFunctionSignature(IrType.I32, IrType.Ptr));
    }

    [Fact]
    public void Verifier_RejectsNonDominatingWindowUseAcrossBranchMerge()
    {
        var mb = new IrModuleBuilder();
        var fn = mb.DefineFunction("win_bad_dom", IrType.I32, IrType.I32);
        var lblSkip = fn.DefineLabel();

        fn.BranchIfTrue(fn.ArgI32(0), lblSkip);
        var win = fn.CheckBufWindow(new BufferId(0), fn.ConstI32(0), 8);
        fn.MarkLabel(lblSkip);
        // Unsafe! When ArgI32(0) != 0, CheckBufWindow was bypassed, so win does NOT dominate this load.
        fn.Return(fn.WindowLoadI32(win, 0));

        Assert.Throws<IrVerificationException>(() => mb.Build());
    }

    [Fact]
    public void CrossArch_BufWindowAndAvx2Sse2ScanStubs_EmitCleanly()
    {
        // ARM64 with both small (<= 4095) and large (> 4095) window lengths & unaligned offsets
        var mb = new IrModuleBuilder();
        var fn = mb.DefineFunction("arm_win", IrType.I32, IrType.I32);
        var w = fn.CheckBufWindow(new BufferId(0), fn.ArgI32(0), 8192, writable: true);
        fn.WindowStoreU16(w, 3, fn.ConstI32(0x1234));     // unaligned offset
        fn.WindowStoreI32(w, 5000, fn.ConstI32(0x5678));  // > 4095 offset
        fn.Return(fn.Add(fn.WindowLoadU16(w, 3), fn.WindowLoadI32(w, 5000)));
        var mod = mb.Build();

        string dump = IrVerifier.Dump(mod);
        Assert.Contains("CheckBufWindow", dump);
        Assert.Contains("WindowLoadU16", dump);
        Assert.Contains("WindowStoreI32", dump);

        byte[] arm64 = JitCompiler.EmitArm64MachineCode(mod);
        Assert.Equal(0, arm64.Length % 4);
        Assert.True(arm64.Length >= 128);

        var winImg = X64BaselineCompiler.CompileModule(mod, forceWindowsAbi: true, forceSse41: true);
        Assert.True(winImg.MachineCode.Length > 64);

        // Verify all 4 combinations of X64ScanStubs (SysV/Win64 x AVX2/SSE2) compile & patch labels cleanly
        foreach (bool isWin in new[] { false, true })
        {
            foreach (bool useAvx2 in new[] { false, true })
            {
                var stubs = X64ScanStubs.Build(forceWindowsAbi: isWin, forceAvx2: useAvx2);
                try
                {
                    Assert.Equal(useAvx2, stubs.UsesAvx2);
                    Assert.True(stubs.CodeBlock.CodeLength > 256);
                    Assert.NotEqual(nint.Zero, stubs.FindCharBitmapU16);
                    Assert.NotEqual(nint.Zero, stubs.SkipCharBitmapU16);
                }
                finally
                {
                    stubs.CodeBlock.Dispose();
                }
            }
        }
    }
}
