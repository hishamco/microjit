#if NET8_0_OR_GREATER
using System.Runtime.Intrinsics.X86;
using MicroJit.Ir;
using MicroJit.Runtime;

namespace MicroJit.Backends.X64;

/// <summary>
/// Emits slab-resident native x86-64 AVX2 (256-bit, 16 UTF-16 chars / 32 UTF-8 bytes per iter)
/// and SSE2 (128-bit fallback) scan stubs once per process.
/// Includes an AVX2 VPSHUFB nibble-LUT ASCII bitmap scanner for FindCharBitmapU16 / SkipCharBitmapU16.
/// Called directly from JIT'd code with ZERO GC transition (~1 ns call overhead).
/// </summary>
internal static class X64ScanStubs
{
    public sealed class StubTable
    {
        public ExecutableCodeBlock CodeBlock { get; }
        public bool UsesAvx2 { get; }
        public nint MatchBytes { get; }
        public nint FindCharU16 { get; }
        public nint FindCharRangeU16 { get; }
        public nint FindCharBitmapU16 { get; }
        public nint SkipCharRangeU16 { get; }
        public nint SkipCharBitmapU16 { get; }
        public nint FindByteU8 { get; }
        public nint CopyDataToBuf { get; }

        public StubTable(
            ExecutableCodeBlock block,
            bool usesAvx2,
            int offMatchBytes,
            int offFindCharU16,
            int offFindCharRangeU16,
            int offFindCharBitmapU16,
            int offSkipCharRangeU16,
            int offSkipCharBitmapU16,
            int offFindByteU8,
            int offCopyDataToBuf)
        {
            CodeBlock = block;
            UsesAvx2 = usesAvx2;
            nint b = block.BaseAddress;
            MatchBytes = b + offMatchBytes;
            FindCharU16 = b + offFindCharU16;
            FindCharRangeU16 = b + offFindCharRangeU16;
            FindCharBitmapU16 = b + offFindCharBitmapU16;
            SkipCharRangeU16 = b + offSkipCharRangeU16;
            SkipCharBitmapU16 = b + offSkipCharBitmapU16;
            FindByteU8 = b + offFindByteU8;
            CopyDataToBuf = b + offCopyDataToBuf;
        }
    }

    public static StubTable Build(bool? forceWindowsAbi = null, bool? forceAvx2 = null)
    {
        bool isWindows = forceWindowsAbi ?? OperatingSystem.IsWindows();
        bool useAvx2 = forceAvx2 ?? X64CpuFeatures.HasAvx2;
        var asm = new X64Assembler();

        // Embedded 16-byte PC-relative bitmask LUT for AVX2 VPSHUFB bitmap stubs: [1,2,4,8,16,32,64,128, 0..0]
        int lblBitMaskLut = asm.CreateLabel();
        asm.Align(16);
        asm.BindLabel(lblBitMaskLut);
        for (int b = 0; b < 8; b++) asm.Emit8((byte)(1 << b));
        for (int b = 0; b < 8; b++) asm.Emit8(0);

        asm.Align(16); int offMatchBytes = asm.Position; EmitMatchBytes(asm, isWindows);
        asm.Align(16); int offFindCharU16 = asm.Position; EmitFindCharU16(asm, isWindows, useAvx2);
        asm.Align(16); int offFindCharRange = asm.Position; EmitCharRangeU16(asm, isWindows, useAvx2, isSkip: false);
        asm.Align(16); int offFindCharBmp = asm.Position; EmitCharBitmapU16(asm, isWindows, useAvx2, isSkip: false, lblBitMaskLut);
        asm.Align(16); int offSkipCharRange = asm.Position; EmitCharRangeU16(asm, isWindows, useAvx2, isSkip: true);
        asm.Align(16); int offSkipCharBmp = asm.Position; EmitCharBitmapU16(asm, isWindows, useAvx2, isSkip: true, lblBitMaskLut);
        asm.Align(16); int offFindByteU8 = asm.Position; EmitFindByteU8(asm, isWindows, useAvx2);
        asm.Align(16); int offCopyDataToBuf = asm.Position; EmitCopyDataToBuf(asm, isWindows, useAvx2);

        asm.PatchAllLabels();
        var block = ExecutableCodeBlock.AllocateAndSeal(asm.WrittenSpan);
        return new StubTable(block, useAvx2, offMatchBytes, offFindCharU16, offFindCharRange, offFindCharBmp, offSkipCharRange, offSkipCharBmp, offFindByteU8, offCopyDataToBuf);
    }

    private static void NormalizeArgs(X64Assembler asm, bool isWindows)
    {
        if (isWindows)
        {
            asm.Mov64(X64Reg.R11, X64Reg.Rcx);
            asm.Mov64(X64Reg.R10, X64Reg.R9);
            asm.Mov64(X64Reg.R9, X64Reg.R8);
            asm.Mov64(X64Reg.R8, X64Reg.Rdx);
        }
        else
        {
            asm.Mov64(X64Reg.R11, X64Reg.Rdi);
            asm.Mov64(X64Reg.R8, X64Reg.Rsi);
            asm.Mov64(X64Reg.R9, X64Reg.Rdx);
            asm.Mov64(X64Reg.R10, X64Reg.Rcx);
        }
    }

    private static void BroadcastU16Sse2(X64Assembler asm, X64Xmm dstXmm, X64Reg srcReg)
    {
        asm.MovdXmmFromGpr32(dstXmm, srcReg);
        asm.Pshuflw(dstXmm, dstXmm, 0x00);
        asm.Pshufd(dstXmm, dstXmm, 0x00);
    }

    private static void BroadcastU16Avx2(X64Assembler asm, X64Xmm dstYmm, X64Reg srcReg)
    {
        asm.VmovdXmmFromGpr32(dstYmm, srcReg);
        asm.Vpbroadcastw256(dstYmm, dstYmm);
    }

    private static void EmitU16SlicePreamble(X64Assembler asm, int lblEmpty, int lblInvalidBuf)
    {
        asm.MovLoad32(X64Reg.Rax, X64Reg.R11, NativeExecContext.OffsetBufferCount);
        asm.Cmp32(X64Reg.R8, X64Reg.Rax);
        asm.Jcc(X64Cond.AE, lblInvalidBuf);

        asm.MovLoad64(X64Reg.Rdx, X64Reg.R11, NativeExecContext.OffsetBuffers);
        asm.Mov32(X64Reg.R8, X64Reg.R8);
        asm.Shl64Imm(X64Reg.R8, 4);
        asm.Add64(X64Reg.Rdx, X64Reg.R8);

        asm.MovLoad32(X64Reg.Rcx, X64Reg.Rdx, NativeBufferDescriptor.OffsetByteLength);
        asm.Shr32Imm(X64Reg.Rcx, 1);

        asm.Test32(X64Reg.R9, X64Reg.R9);
        asm.Jcc(X64Cond.S, lblEmpty);
        asm.Cmp32(X64Reg.R9, X64Reg.Rcx);
        asm.Jcc(X64Cond.GE, lblEmpty);

        asm.MovLoad64(X64Reg.Rdx, X64Reg.Rdx, NativeBufferDescriptor.OffsetPtr);
        asm.Sub32(X64Reg.Rcx, X64Reg.R9);
        asm.Movsxd(X64Reg.Rax, X64Reg.R9);
        asm.Add64(X64Reg.Rax, X64Reg.Rax);
        asm.Add64(X64Reg.Rdx, X64Reg.Rax);
        asm.Mov32(X64Reg.R8, X64Reg.R9);
    }

    // 1. FindCharU16: VEX-128 zero-VZEROUPPER prefix + AVX2 16 chars/iter (or SSE2 8 chars/iter) + scalar tail
    private static void EmitFindCharU16(X64Assembler asm, bool isWindows, bool useAvx2)
    {
        NormalizeArgs(asm, isWindows);
        int lblSimdLoop = asm.CreateLabel();
        int lblSimdFound = asm.CreateLabel();
        int lblScalarLoop = asm.CreateLabel();
        int lblScalarFound = asm.CreateLabel();
        int lblNotFound = asm.CreateLabel();
        int lblInvalidBuf = asm.CreateLabel();

        EmitU16SlicePreamble(asm, lblNotFound, lblInvalidBuf);
        asm.AndImm32(X64Reg.R10, 0xFFFF);

        if (useAvx2)
        {
            int lblVex128Loop = asm.CreateLabel();
            int lblVex128Found = asm.CreateLabel();
            int lblAvx2Entry = asm.CreateLabel();

            // Check first 8..23 chars with VEX-128 (L=0 keeps upper YMM clean -> ZERO VZEROUPPER!)
            asm.CmpImm32(X64Reg.Rcx, 8);
            asm.Jcc(X64Cond.L, lblScalarLoop);
            asm.VmovdXmmFromGpr32(X64Xmm.Xmm0, X64Reg.R10);
            asm.Vpbroadcastw128(X64Xmm.Xmm0, X64Xmm.Xmm0);

            asm.BindLabel(lblVex128Loop);
            asm.VmovdquLoad128(X64Xmm.Xmm1, X64Reg.Rdx, 0);
            asm.Vpcmpeqw128(X64Xmm.Xmm1, X64Xmm.Xmm1, X64Xmm.Xmm0);
            asm.Vpmovmskb128(X64Reg.Rax, X64Xmm.Xmm1);
            asm.Test32(X64Reg.Rax, X64Reg.Rax);
            asm.Jcc(X64Cond.NE, lblVex128Found);
            asm.AddImm64(X64Reg.Rdx, 16);
            asm.AddImm32(X64Reg.R8, 8);
            asm.SubImm32(X64Reg.Rcx, 8);
            asm.CmpImm32(X64Reg.Rcx, 16);
            asm.Jcc(X64Cond.GE, lblAvx2Entry);
            asm.CmpImm32(X64Reg.Rcx, 8);
            asm.Jcc(X64Cond.GE, lblVex128Loop);
            asm.Jmp(lblScalarLoop);

            asm.BindLabel(lblVex128Found);
            asm.Bsf32(X64Reg.Rax, X64Reg.Rax);
            asm.Shr32Imm(X64Reg.Rax, 1);
            asm.Add32(X64Reg.Rax, X64Reg.R8);
            asm.Movsxd(X64Reg.Rax, X64Reg.Rax);
            asm.Ret();

            // Widen Xmm0 -> Ymm0 and run 16-chars/iter AVX2 loop for longer scans
            asm.BindLabel(lblAvx2Entry);
            asm.Vpbroadcastw256(X64Xmm.Xmm0, X64Xmm.Xmm0);

            asm.BindLabel(lblSimdLoop);
            asm.VmovdquLoad256(X64Xmm.Xmm1, X64Reg.Rdx, 0);
            asm.Vpcmpeqw256(X64Xmm.Xmm1, X64Xmm.Xmm1, X64Xmm.Xmm0);
            asm.Vpmovmskb256(X64Reg.Rax, X64Xmm.Xmm1);
            asm.Test32(X64Reg.Rax, X64Reg.Rax);
            asm.Jcc(X64Cond.NE, lblSimdFound);
            asm.AddImm64(X64Reg.Rdx, 32);
            asm.AddImm32(X64Reg.R8, 16);
            asm.SubImm32(X64Reg.Rcx, 16);
            asm.CmpImm32(X64Reg.Rcx, 16);
            asm.Jcc(X64Cond.GE, lblSimdLoop);
            asm.Vzeroupper();
            asm.Jmp(lblScalarLoop);

            asm.BindLabel(lblSimdFound);
            asm.Vzeroupper();
            asm.Bsf32(X64Reg.Rax, X64Reg.Rax);
            asm.Shr32Imm(X64Reg.Rax, 1);
            asm.Add32(X64Reg.Rax, X64Reg.R8);
            asm.Movsxd(X64Reg.Rax, X64Reg.Rax);
            asm.Ret();
        }
        else
        {
            BroadcastU16Sse2(asm, X64Xmm.Xmm0, X64Reg.R10);
            asm.BindLabel(lblSimdLoop);
            asm.CmpImm32(X64Reg.Rcx, 8);
            asm.Jcc(X64Cond.L, lblScalarLoop);
            asm.MovdquLoad(X64Xmm.Xmm1, X64Reg.Rdx, 0);
            asm.Pcmpeqw(X64Xmm.Xmm1, X64Xmm.Xmm0);
            asm.Pmovmskb(X64Reg.Rax, X64Xmm.Xmm1);
            asm.Test32(X64Reg.Rax, X64Reg.Rax);
            asm.Jcc(X64Cond.NE, lblSimdFound);
            asm.AddImm64(X64Reg.Rdx, 16);
            asm.AddImm32(X64Reg.R8, 8);
            asm.SubImm32(X64Reg.Rcx, 8);
            asm.Jmp(lblSimdLoop);

            asm.BindLabel(lblSimdFound);
            asm.Bsf32(X64Reg.Rax, X64Reg.Rax);
            asm.Shr32Imm(X64Reg.Rax, 1);
            asm.Add32(X64Reg.Rax, X64Reg.R8);
            asm.Movsxd(X64Reg.Rax, X64Reg.Rax);
            asm.Ret();
        }

        asm.BindLabel(lblScalarLoop);
        asm.Test32(X64Reg.Rcx, X64Reg.Rcx);
        asm.Jcc(X64Cond.LE, lblNotFound);
        asm.MovLoadU16(X64Reg.Rax, X64Reg.Rdx, 0);
        asm.Cmp32(X64Reg.Rax, X64Reg.R10);
        asm.Jcc(X64Cond.E, lblScalarFound);
        asm.AddImm64(X64Reg.Rdx, 2);
        asm.AddImm32(X64Reg.R8, 1);
        asm.SubImm32(X64Reg.Rcx, 1);
        asm.Jmp(lblScalarLoop);

        asm.BindLabel(lblScalarFound);
        asm.Movsxd(X64Reg.Rax, X64Reg.R8);
        asm.Ret();

        asm.BindLabel(lblInvalidBuf);
        asm.MovStoreMemImm32(X64Reg.R11, NativeExecContext.OffsetTrapCode, (int)TrapKind.InvalidBufferId);
        asm.BindLabel(lblNotFound);
        asm.MovImm64(X64Reg.Rax, -1);
        asm.Ret();
    }

    // 2. FindByteU8: VEX-128 zero-VZEROUPPER prefix + AVX2 32 bytes/iter (or SSE2 16 bytes/iter) + scalar tail
    private static void EmitFindByteU8(X64Assembler asm, bool isWindows, bool useAvx2)
    {
        NormalizeArgs(asm, isWindows);
        int lblSimdLoop = asm.CreateLabel();
        int lblSimdFound = asm.CreateLabel();
        int lblScalarLoop = asm.CreateLabel();
        int lblScalarFound = asm.CreateLabel();
        int lblNotFound = asm.CreateLabel();
        int lblInvalidBuf = asm.CreateLabel();

        asm.MovLoad32(X64Reg.Rax, X64Reg.R11, NativeExecContext.OffsetBufferCount);
        asm.Cmp32(X64Reg.R8, X64Reg.Rax);
        asm.Jcc(X64Cond.AE, lblInvalidBuf);

        asm.MovLoad64(X64Reg.Rdx, X64Reg.R11, NativeExecContext.OffsetBuffers);
        asm.Mov32(X64Reg.R8, X64Reg.R8);
        asm.Shl64Imm(X64Reg.R8, 4);
        asm.Add64(X64Reg.Rdx, X64Reg.R8);

        asm.MovLoad32(X64Reg.Rcx, X64Reg.Rdx, NativeBufferDescriptor.OffsetByteLength);
        asm.Test32(X64Reg.R9, X64Reg.R9);
        asm.Jcc(X64Cond.S, lblNotFound);
        asm.Cmp32(X64Reg.R9, X64Reg.Rcx);
        asm.Jcc(X64Cond.GE, lblNotFound);

        asm.MovLoad64(X64Reg.Rdx, X64Reg.Rdx, NativeBufferDescriptor.OffsetPtr);
        asm.Sub32(X64Reg.Rcx, X64Reg.R9);
        asm.Movsxd(X64Reg.Rax, X64Reg.R9);
        asm.Add64(X64Reg.Rdx, X64Reg.Rax);
        asm.Mov32(X64Reg.R8, X64Reg.R9);
        asm.AndImm32(X64Reg.R10, 0xFF);

        if (useAvx2)
        {
            int lblVex128Loop = asm.CreateLabel();
            int lblVex128Found = asm.CreateLabel();
            int lblAvx2Entry = asm.CreateLabel();

            asm.CmpImm32(X64Reg.Rcx, 16);
            asm.Jcc(X64Cond.L, lblScalarLoop);
            asm.VmovdXmmFromGpr32(X64Xmm.Xmm0, X64Reg.R10);
            asm.Vpbroadcastb128(X64Xmm.Xmm0, X64Xmm.Xmm0);

            asm.BindLabel(lblVex128Loop);
            asm.VmovdquLoad128(X64Xmm.Xmm1, X64Reg.Rdx, 0);
            asm.Vpcmpeqb128(X64Xmm.Xmm1, X64Xmm.Xmm1, X64Xmm.Xmm0);
            asm.Vpmovmskb128(X64Reg.Rax, X64Xmm.Xmm1);
            asm.Test32(X64Reg.Rax, X64Reg.Rax);
            asm.Jcc(X64Cond.NE, lblVex128Found);
            asm.AddImm64(X64Reg.Rdx, 16);
            asm.AddImm32(X64Reg.R8, 16);
            asm.SubImm32(X64Reg.Rcx, 16);
            asm.CmpImm32(X64Reg.Rcx, 32);
            asm.Jcc(X64Cond.GE, lblAvx2Entry);
            asm.CmpImm32(X64Reg.Rcx, 16);
            asm.Jcc(X64Cond.GE, lblVex128Loop);
            asm.Jmp(lblScalarLoop);

            asm.BindLabel(lblVex128Found);
            asm.Bsf32(X64Reg.Rax, X64Reg.Rax);
            asm.Add32(X64Reg.Rax, X64Reg.R8);
            asm.Movsxd(X64Reg.Rax, X64Reg.Rax);
            asm.Ret();

            asm.BindLabel(lblAvx2Entry);
            asm.Vpbroadcastb256(X64Xmm.Xmm0, X64Xmm.Xmm0);

            asm.BindLabel(lblSimdLoop);
            asm.VmovdquLoad256(X64Xmm.Xmm1, X64Reg.Rdx, 0);
            asm.Vpcmpeqb256(X64Xmm.Xmm1, X64Xmm.Xmm1, X64Xmm.Xmm0);
            asm.Vpmovmskb256(X64Reg.Rax, X64Xmm.Xmm1);
            asm.Test32(X64Reg.Rax, X64Reg.Rax);
            asm.Jcc(X64Cond.NE, lblSimdFound);
            asm.AddImm64(X64Reg.Rdx, 32);
            asm.AddImm32(X64Reg.R8, 32);
            asm.SubImm32(X64Reg.Rcx, 32);
            asm.CmpImm32(X64Reg.Rcx, 32);
            asm.Jcc(X64Cond.GE, lblSimdLoop);
            asm.Vzeroupper();
            asm.Jmp(lblScalarLoop);

            asm.BindLabel(lblSimdFound);
            asm.Vzeroupper();
            asm.Bsf32(X64Reg.Rax, X64Reg.Rax);
            asm.Add32(X64Reg.Rax, X64Reg.R8);
            asm.Movsxd(X64Reg.Rax, X64Reg.Rax);
            asm.Ret();
        }
        else
        {
            asm.MovdXmmFromGpr32(X64Xmm.Xmm0, X64Reg.R10);
            asm.Punpcklbw(X64Xmm.Xmm0, X64Xmm.Xmm0);
            asm.Punpcklwd(X64Xmm.Xmm0, X64Xmm.Xmm0);
            asm.Pshufd(X64Xmm.Xmm0, X64Xmm.Xmm0, 0x00);

            asm.BindLabel(lblSimdLoop);
            asm.CmpImm32(X64Reg.Rcx, 16);
            asm.Jcc(X64Cond.L, lblScalarLoop);
            asm.MovdquLoad(X64Xmm.Xmm1, X64Reg.Rdx, 0);
            asm.Pcmpeqb(X64Xmm.Xmm1, X64Xmm.Xmm0);
            asm.Pmovmskb(X64Reg.Rax, X64Xmm.Xmm1);
            asm.Test32(X64Reg.Rax, X64Reg.Rax);
            asm.Jcc(X64Cond.NE, lblSimdFound);
            asm.AddImm64(X64Reg.Rdx, 16);
            asm.AddImm32(X64Reg.R8, 16);
            asm.SubImm32(X64Reg.Rcx, 16);
            asm.Jmp(lblSimdLoop);

            asm.BindLabel(lblSimdFound);
            asm.Bsf32(X64Reg.Rax, X64Reg.Rax);
            asm.Add32(X64Reg.Rax, X64Reg.R8);
            asm.Movsxd(X64Reg.Rax, X64Reg.Rax);
            asm.Ret();
        }

        asm.BindLabel(lblScalarLoop);
        asm.Test32(X64Reg.Rcx, X64Reg.Rcx);
        asm.Jcc(X64Cond.LE, lblNotFound);
        asm.MovLoadU8(X64Reg.Rax, X64Reg.Rdx, 0);
        asm.Cmp32(X64Reg.Rax, X64Reg.R10);
        asm.Jcc(X64Cond.E, lblScalarFound);
        asm.AddImm64(X64Reg.Rdx, 1);
        asm.AddImm32(X64Reg.R8, 1);
        asm.SubImm32(X64Reg.Rcx, 1);
        asm.Jmp(lblScalarLoop);

        asm.BindLabel(lblScalarFound);
        asm.Movsxd(X64Reg.Rax, X64Reg.R8);
        asm.Ret();

        asm.BindLabel(lblInvalidBuf);
        asm.MovStoreMemImm32(X64Reg.R11, NativeExecContext.OffsetTrapCode, (int)TrapKind.InvalidBufferId);
        asm.BindLabel(lblNotFound);
        asm.MovImm64(X64Reg.Rax, -1);
        asm.Ret();
    }

    // 3 & 4. FindCharRangeU16 / SkipCharRangeU16: VEX-128 zero-VZEROUPPER prefix + AVX2 16 chars/iter (or SSE2 8 chars/iter) + scalar tail
    private static void EmitCharRangeU16(X64Assembler asm, bool isWindows, bool useAvx2, bool isSkip)
    {
        NormalizeArgs(asm, isWindows);
        int lblSimdLoop = asm.CreateLabel();
        int lblSimdFound = asm.CreateLabel();
        int lblScalarLoop = asm.CreateLabel();
        int lblScalarFound = asm.CreateLabel();
        int lblEmpty = asm.CreateLabel();
        int lblDoneEnd = asm.CreateLabel();
        int lblInvalidBuf = asm.CreateLabel();

        EmitU16SlicePreamble(asm, lblEmpty, lblInvalidBuf);

        asm.Mov32(X64Reg.R9, X64Reg.R10);
        asm.AndImm32(X64Reg.R9, 0xFFFF);  // lo
        asm.Shr32Imm(X64Reg.R10, 16);
        asm.AndImm32(X64Reg.R10, 0xFFFF); // hi

        asm.Cmp32(X64Reg.R9, X64Reg.R10);
        asm.Jcc(X64Cond.G, isSkip ? lblScalarFound : lblDoneEnd);

        asm.Sub32(X64Reg.R10, X64Reg.R9); // width = hi - lo

        if (useAvx2)
        {
            int lblVex128Loop = asm.CreateLabel();
            int lblVex128Found = asm.CreateLabel();
            int lblAvx2Entry = asm.CreateLabel();

            asm.CmpImm32(X64Reg.Rcx, 8);
            asm.Jcc(X64Cond.L, lblScalarLoop);

            asm.Mov32(X64Reg.Rax, X64Reg.R9);
            asm.AddImm32(X64Reg.Rax, 0x8000);
            asm.VmovdXmmFromGpr32(X64Xmm.Xmm0, X64Reg.Rax);
            asm.Vpbroadcastw128(X64Xmm.Xmm0, X64Xmm.Xmm0);

            asm.Mov32(X64Reg.Rax, X64Reg.R10);
            asm.AddImm32(X64Reg.Rax, 0x8000);
            asm.VmovdXmmFromGpr32(X64Xmm.Xmm2, X64Reg.Rax);
            asm.Vpbroadcastw128(X64Xmm.Xmm2, X64Xmm.Xmm2);

            asm.BindLabel(lblVex128Loop);
            asm.VmovdquLoad128(X64Xmm.Xmm1, X64Reg.Rdx, 0);
            asm.Vpsubw128(X64Xmm.Xmm1, X64Xmm.Xmm1, X64Xmm.Xmm0);
            asm.Vpcmpgtw128(X64Xmm.Xmm1, X64Xmm.Xmm1, X64Xmm.Xmm2);
            asm.Vpmovmskb128(X64Reg.Rax, X64Xmm.Xmm1);
            if (!isSkip)
                asm.XorImm32(X64Reg.Rax, 0xFFFF); // 16-bit invert (8 chars = 16 byte sign bits)
            asm.Test32(X64Reg.Rax, X64Reg.Rax);
            asm.Jcc(X64Cond.NE, lblVex128Found);
            asm.AddImm64(X64Reg.Rdx, 16);
            asm.AddImm32(X64Reg.R8, 8);
            asm.SubImm32(X64Reg.Rcx, 8);
            asm.CmpImm32(X64Reg.Rcx, 16);
            asm.Jcc(X64Cond.GE, lblAvx2Entry);
            asm.CmpImm32(X64Reg.Rcx, 8);
            asm.Jcc(X64Cond.GE, lblVex128Loop);
            asm.Jmp(lblScalarLoop);

            asm.BindLabel(lblVex128Found);
            asm.Bsf32(X64Reg.Rax, X64Reg.Rax);
            asm.Shr32Imm(X64Reg.Rax, 1);
            asm.Add32(X64Reg.Rax, X64Reg.R8);
            asm.Movsxd(X64Reg.Rax, X64Reg.Rax);
            asm.Ret();

            asm.BindLabel(lblAvx2Entry);
            asm.Vpbroadcastw256(X64Xmm.Xmm0, X64Xmm.Xmm0);
            asm.Vpbroadcastw256(X64Xmm.Xmm2, X64Xmm.Xmm2);

            asm.BindLabel(lblSimdLoop);
            asm.VmovdquLoad256(X64Xmm.Xmm1, X64Reg.Rdx, 0);
            asm.Vpsubw256(X64Xmm.Xmm1, X64Xmm.Xmm1, X64Xmm.Xmm0);
            asm.Vpcmpgtw256(X64Xmm.Xmm1, X64Xmm.Xmm1, X64Xmm.Xmm2);
            asm.Vpmovmskb256(X64Reg.Rax, X64Xmm.Xmm1);
            if (!isSkip)
                asm.Not32(X64Reg.Rax); // 32-bit invert (all 16 chars = 32 bits)
            asm.Test32(X64Reg.Rax, X64Reg.Rax);
            asm.Jcc(X64Cond.NE, lblSimdFound);
            asm.AddImm64(X64Reg.Rdx, 32);
            asm.AddImm32(X64Reg.R8, 16);
            asm.SubImm32(X64Reg.Rcx, 16);
            asm.CmpImm32(X64Reg.Rcx, 16);
            asm.Jcc(X64Cond.GE, lblSimdLoop);
            asm.Vzeroupper();
            asm.Jmp(lblScalarLoop);

            asm.BindLabel(lblSimdFound);
            asm.Vzeroupper();
            asm.Bsf32(X64Reg.Rax, X64Reg.Rax);
            asm.Shr32Imm(X64Reg.Rax, 1);
            asm.Add32(X64Reg.Rax, X64Reg.R8);
            asm.Movsxd(X64Reg.Rax, X64Reg.Rax);
            asm.Ret();
        }
        else
        {
            asm.Mov32(X64Reg.Rax, X64Reg.R9);
            asm.AddImm32(X64Reg.Rax, 0x8000);
            BroadcastU16Sse2(asm, X64Xmm.Xmm0, X64Reg.Rax);

            asm.Mov32(X64Reg.Rax, X64Reg.R10);
            asm.AddImm32(X64Reg.Rax, 0x8000);
            BroadcastU16Sse2(asm, X64Xmm.Xmm2, X64Reg.Rax);

            asm.BindLabel(lblSimdLoop);
            asm.CmpImm32(X64Reg.Rcx, 8);
            asm.Jcc(X64Cond.L, lblScalarLoop);
            asm.MovdquLoad(X64Xmm.Xmm1, X64Reg.Rdx, 0);
            asm.Psubw(X64Xmm.Xmm1, X64Xmm.Xmm0);
            asm.Pcmpgtw(X64Xmm.Xmm1, X64Xmm.Xmm2);
            asm.Pmovmskb(X64Reg.Rax, X64Xmm.Xmm1);
            if (!isSkip)
                asm.XorImm32(X64Reg.Rax, 0xFFFF);
            asm.Test32(X64Reg.Rax, X64Reg.Rax);
            asm.Jcc(X64Cond.NE, lblSimdFound);
            asm.AddImm64(X64Reg.Rdx, 16);
            asm.AddImm32(X64Reg.R8, 8);
            asm.SubImm32(X64Reg.Rcx, 8);
            asm.Jmp(lblSimdLoop);

            asm.BindLabel(lblSimdFound);
            asm.Bsf32(X64Reg.Rax, X64Reg.Rax);
            asm.Shr32Imm(X64Reg.Rax, 1);
            asm.Add32(X64Reg.Rax, X64Reg.R8);
            asm.Movsxd(X64Reg.Rax, X64Reg.Rax);
            asm.Ret();
        }

        asm.BindLabel(lblScalarLoop);
        asm.Test32(X64Reg.Rcx, X64Reg.Rcx);
        asm.Jcc(X64Cond.LE, lblDoneEnd);
        asm.MovLoadU16(X64Reg.Rax, X64Reg.Rdx, 0);
        asm.Sub32(X64Reg.Rax, X64Reg.R9);
        asm.AndImm32(X64Reg.Rax, 0xFFFF);
        asm.Cmp32(X64Reg.Rax, X64Reg.R10);
        asm.Jcc(isSkip ? X64Cond.A : X64Cond.BE, lblScalarFound);
        asm.AddImm64(X64Reg.Rdx, 2);
        asm.AddImm32(X64Reg.R8, 1);
        asm.SubImm32(X64Reg.Rcx, 1);
        asm.Jmp(lblScalarLoop);

        asm.BindLabel(lblScalarFound);
        asm.Movsxd(X64Reg.Rax, X64Reg.R8);
        asm.Ret();

        asm.BindLabel(lblDoneEnd);
        if (isSkip) asm.Movsxd(X64Reg.Rax, X64Reg.R8);
        else asm.MovImm64(X64Reg.Rax, -1);
        asm.Ret();

        asm.BindLabel(lblEmpty);
        if (isSkip)
        {
            int lblNonNeg = asm.CreateLabel();
            asm.Test32(X64Reg.R9, X64Reg.R9);
            asm.Jcc(X64Cond.NS, lblNonNeg);
            asm.Xor32(X64Reg.Rax, X64Reg.Rax);
            asm.Ret();
            asm.BindLabel(lblNonNeg);
            asm.Movsxd(X64Reg.Rax, X64Reg.R9);
            asm.Ret();
        }
        else
        {
            asm.MovImm64(X64Reg.Rax, -1);
            asm.Ret();
        }

        asm.BindLabel(lblInvalidBuf);
        asm.MovStoreMemImm32(X64Reg.R11, NativeExecContext.OffsetTrapCode, (int)TrapKind.InvalidBufferId);
        asm.MovImm64(X64Reg.Rax, isSkip ? 0 : -1);
        asm.Ret();
    }

    // 5 & 6. FindCharBitmapU16 / SkipCharBitmapU16:
    // 1-cycle register BT + CMOVAE prefix/tail (zero microcoded BT [mem], zero VZEROUPPER on <= 16-char runs)
    // escalating to 16 UTF-16 chars/iter AVX2 VPSHUFB Nibble-LUT on long spans (>= 32 chars)!
    private static void EmitCharBitmapU16(X64Assembler asm, bool isWindows, bool useAvx2, bool isSkip, int lblBitMaskLut)
    {
        NormalizeArgs(asm, isWindows);
        int lblLoop = asm.CreateLabel();
        int lblFound = asm.CreateLabel();
        int lblDoneEnd = asm.CreateLabel();
        int lblEmpty = asm.CreateLabel();
        int lblInvalidBuf = asm.CreateLabel();
        int lblDataOob = asm.CreateLabel();

        EmitU16SlicePreamble(asm, lblEmpty, lblInvalidBuf);

        asm.MovLoad32(X64Reg.Rax, X64Reg.R11, NativeExecContext.OffsetDataCount);
        asm.Cmp32(X64Reg.R10, X64Reg.Rax);
        asm.Jcc(X64Cond.AE, lblDataOob);

        asm.MovLoad64(X64Reg.R9, X64Reg.R11, NativeExecContext.OffsetData);
        asm.Mov32(X64Reg.R10, X64Reg.R10);
        asm.Shl64Imm(X64Reg.R10, 4);
        asm.Add64(X64Reg.R9, X64Reg.R10);
        asm.MovLoad32(X64Reg.Rax, X64Reg.R9, NativeDataDescriptor.OffsetByteLength);
        asm.CmpImm32(X64Reg.Rax, 16);
        asm.Jcc(X64Cond.L, lblDataOob);
        asm.MovLoad64(X64Reg.R9, X64Reg.R9, NativeDataDescriptor.OffsetPtr); // R9 = 16-byte ASCII bitmap ptr

        // Load entire 128-bit ASCII bitmap into volatile GPR pair (R10 = bits 0..63, R11 = bits 64..127)
        // to use 1-cycle register BT instead of microcoded ~12-cycle BT [mem], reg!
        asm.MovLoad64(X64Reg.R10, X64Reg.R9, 0);
        asm.MovLoad64(X64Reg.R11, X64Reg.R9, 8);

        if (useAvx2)
        {
            // Slices < 32 chars go straight to the 2-cycle register-BT loop without touching YMM!
            asm.CmpImm32(X64Reg.Rcx, 32);
            asm.Jcc(X64Cond.L, lblLoop);

            // Scan up to the first 16 chars with register-BT (keeping upper YMM clean -> ZERO VZEROUPPER
            // on typical words / whitespace runs in e.g. \b\w+\b), escalating to 256-bit AVX2 VPSHUFB if still running.
            asm.VmovqXmmFromGpr(X64Xmm.Xmm0, X64Reg.R9);
            asm.VmovqXmmFromGpr(X64Xmm.Xmm1, X64Reg.Rcx);
            asm.MovImm32(X64Reg.Rcx, 16);

            int lblPrefixLoop = asm.CreateLabel();
            asm.BindLabel(lblPrefixLoop);
            asm.MovLoadU16(X64Reg.Rax, X64Reg.Rdx, 0);
            asm.CmpImm32(X64Reg.Rax, 128);
            if (isSkip)
            {
                asm.Jcc(X64Cond.AE, lblFound);
                asm.Mov64(X64Reg.R9, X64Reg.R10);
                asm.CmpImm32(X64Reg.Rax, 64);
                asm.Cmovcc64(X64Cond.AE, X64Reg.R9, X64Reg.R11);
                asm.Bt64(X64Reg.R9, X64Reg.Rax);
                asm.Jcc(X64Cond.AE, lblFound);
            }
            else
            {
                int lblPrefixNext = asm.CreateLabel();
                asm.Jcc(X64Cond.AE, lblPrefixNext);
                asm.Mov64(X64Reg.R9, X64Reg.R10);
                asm.CmpImm32(X64Reg.Rax, 64);
                asm.Cmovcc64(X64Cond.AE, X64Reg.R9, X64Reg.R11);
                asm.Bt64(X64Reg.R9, X64Reg.Rax);
                asm.Jcc(X64Cond.B, lblFound);
                asm.BindLabel(lblPrefixNext);
            }
            asm.AddImm64(X64Reg.Rdx, 2);
            asm.AddImm32(X64Reg.R8, 1);
            asm.SubImm32(X64Reg.Rcx, 1);
            asm.Jcc(X64Cond.NE, lblPrefixLoop);

            asm.VmovqGprFromXmm(X64Reg.Rcx, X64Xmm.Xmm1);
            asm.SubImm32(X64Reg.Rcx, 16);
            asm.VmovqGprFromXmm(X64Reg.R9, X64Xmm.Xmm0);

            int lblAvxLoop = asm.CreateLabel();
            int lblAvxFound = asm.CreateLabel();

            if (isWindows)
            {
                // Preserve callee-saved XMM6, XMM7 on Win64
                asm.SubImm64(X64Reg.Rsp, 40);
                asm.VmovdquStore128(X64Reg.Rsp, 0, X64Xmm.Xmm6);
                asm.VmovdquStore128(X64Reg.Rsp, 16, X64Xmm.Xmm7);
            }

            // Setup AVX2 constants:
            // Ymm0 = broadcast 16-byte ASCII bitmap
            // Ymm2 = broadcast 16-byte bitMaskLut [1,2,4,8,16,32,64,128, 0..]
            // Ymm3 = 0x0007 (low 3-bit mask)
            // Ymm4 = 0xFF80 (non-ASCII detector mask)
            // Ymm5 = 0x0000
            asm.Vbroadcasti128(X64Xmm.Xmm0, X64Reg.R9, 0);
            asm.LeaRipLabel(X64Reg.Rax, lblBitMaskLut);
            asm.Vbroadcasti128(X64Xmm.Xmm2, X64Reg.Rax, 0);
            asm.MovImm32(X64Reg.Rax, 0x0007);
            BroadcastU16Avx2(asm, X64Xmm.Xmm3, X64Reg.Rax);
            asm.MovImm32(X64Reg.Rax, 0xFF80);
            BroadcastU16Avx2(asm, X64Xmm.Xmm4, X64Reg.Rax);
            asm.Vpxor256(X64Xmm.Xmm5, X64Xmm.Xmm5, X64Xmm.Xmm5);

            asm.BindLabel(lblAvxLoop);
            asm.VmovdquLoad256(X64Xmm.Xmm1, X64Reg.Rdx, 0);             // 16 UTF-16 chars
            asm.Vpand256(X64Xmm.Xmm6, X64Xmm.Xmm1, X64Xmm.Xmm4);        // c & 0xFF80
            asm.Vpcmpeqw256(X64Xmm.Xmm6, X64Xmm.Xmm6, X64Xmm.Xmm5);     // 0xFFFF iff ASCII (<128)
            asm.Vpsrlw256Imm(X64Xmm.Xmm6, X64Xmm.Xmm6, 8);              // 0x00FF iff ASCII else 0x0000
            asm.Vpsrlw256Imm(X64Xmm.Xmm7, X64Xmm.Xmm1, 3);              // c >> 3
            asm.Vpshufb256(X64Xmm.Xmm7, X64Xmm.Xmm0, X64Xmm.Xmm7);      // bmp[c >> 3]
            asm.Vpand256(X64Xmm.Xmm1, X64Xmm.Xmm1, X64Xmm.Xmm3);        // c & 7
            asm.Vpshufb256(X64Xmm.Xmm1, X64Xmm.Xmm2, X64Xmm.Xmm1);      // 1 << (c & 7)
            asm.Vpand256(X64Xmm.Xmm7, X64Xmm.Xmm7, X64Xmm.Xmm1);        // bmp[c>>3] & (1<<(c&7))
            asm.Vpand256(X64Xmm.Xmm7, X64Xmm.Xmm7, X64Xmm.Xmm6);        // zero high byte + non-ASCII
            asm.Vpcmpeqw256(X64Xmm.Xmm7, X64Xmm.Xmm7, X64Xmm.Xmm5);     // 0xFFFF = NO match, 0x0000 = MATCH
            asm.Vpmovmskb256(X64Reg.Rax, X64Xmm.Xmm7);
            if (!isSkip)
                asm.Not32(X64Reg.Rax);                                  // 1 bits = MATCH
            asm.Test32(X64Reg.Rax, X64Reg.Rax);
            asm.Jcc(X64Cond.NE, lblAvxFound);

            asm.AddImm64(X64Reg.Rdx, 32);
            asm.AddImm32(X64Reg.R8, 16);
            asm.SubImm32(X64Reg.Rcx, 16);
            asm.CmpImm32(X64Reg.Rcx, 16);
            asm.Jcc(X64Cond.GE, lblAvxLoop);

            if (isWindows)
            {
                asm.VmovdquLoad128(X64Xmm.Xmm6, X64Reg.Rsp, 0);
                asm.VmovdquLoad128(X64Xmm.Xmm7, X64Reg.Rsp, 16);
                asm.AddImm64(X64Reg.Rsp, 40);
            }
            asm.Vzeroupper();
            asm.Jmp(lblLoop);

            asm.BindLabel(lblAvxFound);
            if (isWindows)
            {
                asm.VmovdquLoad128(X64Xmm.Xmm6, X64Reg.Rsp, 0);
                asm.VmovdquLoad128(X64Xmm.Xmm7, X64Reg.Rsp, 16);
                asm.AddImm64(X64Reg.Rsp, 40);
            }
            asm.Vzeroupper();
            asm.Bsf32(X64Reg.Rax, X64Reg.Rax);
            asm.Shr32Imm(X64Reg.Rax, 1);
            asm.Add32(X64Reg.Rax, X64Reg.R8);
            asm.Movsxd(X64Reg.Rax, X64Reg.Rax);
            asm.Ret();
        }

        // Scalar register-BT fast-path & tail
        asm.BindLabel(lblLoop);
        asm.Test32(X64Reg.Rcx, X64Reg.Rcx);
        asm.Jcc(X64Cond.LE, lblDoneEnd);
        asm.MovLoadU16(X64Reg.Rax, X64Reg.Rdx, 0);
        asm.CmpImm32(X64Reg.Rax, 128);
        if (isSkip)
        {
            asm.Jcc(X64Cond.AE, lblFound);
            asm.Mov64(X64Reg.R9, X64Reg.R10);
            asm.CmpImm32(X64Reg.Rax, 64);
            asm.Cmovcc64(X64Cond.AE, X64Reg.R9, X64Reg.R11);
            asm.Bt64(X64Reg.R9, X64Reg.Rax);
            asm.Jcc(X64Cond.AE, lblFound);
        }
        else
        {
            int lblNext = asm.CreateLabel();
            asm.Jcc(X64Cond.AE, lblNext);
            asm.Mov64(X64Reg.R9, X64Reg.R10);
            asm.CmpImm32(X64Reg.Rax, 64);
            asm.Cmovcc64(X64Cond.AE, X64Reg.R9, X64Reg.R11);
            asm.Bt64(X64Reg.R9, X64Reg.Rax);
            asm.Jcc(X64Cond.B, lblFound);
            asm.BindLabel(lblNext);
        }
        asm.AddImm64(X64Reg.Rdx, 2);
        asm.AddImm32(X64Reg.R8, 1);
        asm.SubImm32(X64Reg.Rcx, 1);
        asm.Jmp(lblLoop);

        asm.BindLabel(lblFound);
        asm.Movsxd(X64Reg.Rax, X64Reg.R8);
        asm.Ret();

        asm.BindLabel(lblDoneEnd);
        if (isSkip) asm.Movsxd(X64Reg.Rax, X64Reg.R8);
        else asm.MovImm64(X64Reg.Rax, -1);
        asm.Ret();

        asm.BindLabel(lblEmpty);
        if (isSkip)
        {
            int lblNonNeg = asm.CreateLabel();
            asm.Test32(X64Reg.R9, X64Reg.R9);
            asm.Jcc(X64Cond.NS, lblNonNeg);
            asm.Xor32(X64Reg.Rax, X64Reg.Rax);
            asm.Ret();
            asm.BindLabel(lblNonNeg);
            asm.Movsxd(X64Reg.Rax, X64Reg.R9);
            asm.Ret();
        }
        else
        {
            asm.MovImm64(X64Reg.Rax, -1);
            asm.Ret();
        }

        asm.BindLabel(lblInvalidBuf);
        asm.MovStoreMemImm32(X64Reg.R11, NativeExecContext.OffsetTrapCode, (int)TrapKind.InvalidBufferId);
        asm.MovImm64(X64Reg.Rax, isSkip ? 0 : -1);
        asm.Ret();

        asm.BindLabel(lblDataOob);
        asm.MovStoreMemImm32(X64Reg.R11, NativeExecContext.OffsetTrapCode, (int)TrapKind.DataOutOfBounds);
        asm.MovImm64(X64Reg.Rax, isSkip ? 0 : -1);
        asm.Ret();
    }

    // 7. MatchBytes(ctx, packedBufDataIds, packedOffsets, byteLen) — Native 8-byte SWAR compare loop
    private static void EmitMatchBytes(X64Assembler asm, bool isWindows)
    {
        NormalizeArgs(asm, isWindows);
        int lblLoop8 = asm.CreateLabel();
        int lblLoop1 = asm.CreateLabel();
        int lblMatch = asm.CreateLabel();
        int lblMismatch = asm.CreateLabel();
        int lblInvalidBuf = asm.CreateLabel();
        int lblDataOob = asm.CreateLabel();

        asm.Mov32(X64Reg.Rax, X64Reg.R8);
        asm.MovLoad32(X64Reg.Rcx, X64Reg.R11, NativeExecContext.OffsetBufferCount);
        asm.Cmp32(X64Reg.Rax, X64Reg.Rcx);
        asm.Jcc(X64Cond.AE, lblInvalidBuf);

        asm.Mov64(X64Reg.Rdx, X64Reg.R8);
        asm.Shr64Imm(X64Reg.Rdx, 32);
        asm.MovLoad32(X64Reg.Rcx, X64Reg.R11, NativeExecContext.OffsetDataCount);
        asm.Cmp32(X64Reg.Rdx, X64Reg.Rcx);
        asm.Jcc(X64Cond.AE, lblDataOob);

        asm.MovLoad64(X64Reg.Rcx, X64Reg.R11, NativeExecContext.OffsetBuffers);
        asm.Mov32(X64Reg.Rax, X64Reg.Rax);
        asm.Shl64Imm(X64Reg.Rax, 4);
        asm.Add64(X64Reg.Rcx, X64Reg.Rax);
        asm.Mov64(X64Reg.R8, X64Reg.Rcx);

        asm.MovLoad64(X64Reg.Rcx, X64Reg.R11, NativeExecContext.OffsetData);
        asm.Mov32(X64Reg.Rdx, X64Reg.Rdx);
        asm.Shl64Imm(X64Reg.Rdx, 4);
        asm.Add64(X64Reg.Rdx, X64Reg.Rcx);

        asm.Test32(X64Reg.R10, X64Reg.R10);
        asm.Jcc(X64Cond.S, lblMismatch);

        asm.Movsxd(X64Reg.Rax, X64Reg.R9);
        asm.Test64(X64Reg.Rax, X64Reg.Rax);
        asm.Jcc(X64Cond.S, lblMismatch);

        asm.Shr64Imm(X64Reg.R9, 32);
        asm.Movsxd(X64Reg.R9, X64Reg.R9);
        asm.Test64(X64Reg.R9, X64Reg.R9);
        asm.Jcc(X64Cond.S, lblMismatch);

        asm.Movsxd(X64Reg.R10, X64Reg.R10);
        asm.MovqXmmFromGpr(X64Xmm.Xmm0, X64Reg.Rax);
        asm.Mov64(X64Reg.Rcx, X64Reg.Rax);
        asm.Add64(X64Reg.Rcx, X64Reg.R10);
        asm.MovLoadS32To64(X64Reg.Rax, X64Reg.R8, NativeBufferDescriptor.OffsetByteLength);
        asm.Cmp64(X64Reg.Rcx, X64Reg.Rax);
        asm.Jcc(X64Cond.G, lblMismatch);

        asm.Mov64(X64Reg.Rcx, X64Reg.R9);
        asm.Add64(X64Reg.Rcx, X64Reg.R10);
        asm.MovLoadS32To64(X64Reg.Rax, X64Reg.Rdx, NativeDataDescriptor.OffsetByteLength);
        asm.Cmp64(X64Reg.Rcx, X64Reg.Rax);
        asm.Jcc(X64Cond.G, lblDataOob);

        asm.MovqGprFromXmm(X64Reg.Rax, X64Xmm.Xmm0);
        asm.MovLoad64(X64Reg.R8, X64Reg.R8, NativeBufferDescriptor.OffsetPtr);
        asm.Add64(X64Reg.R8, X64Reg.Rax);

        asm.MovLoad64(X64Reg.Rdx, X64Reg.Rdx, NativeDataDescriptor.OffsetPtr);
        asm.Add64(X64Reg.R9, X64Reg.Rdx);
        asm.Mov64(X64Reg.Rcx, X64Reg.R10);

        asm.BindLabel(lblLoop8);
        asm.CmpImm64(X64Reg.Rcx, 8);
        asm.Jcc(X64Cond.L, lblLoop1);
        asm.MovLoad64(X64Reg.Rax, X64Reg.R8, 0);
        asm.MovLoad64(X64Reg.Rdx, X64Reg.R9, 0);
        asm.Cmp64(X64Reg.Rax, X64Reg.Rdx);
        asm.Jcc(X64Cond.NE, lblMismatch);
        asm.AddImm64(X64Reg.R8, 8);
        asm.AddImm64(X64Reg.R9, 8);
        asm.SubImm64(X64Reg.Rcx, 8);
        asm.Jmp(lblLoop8);

        asm.BindLabel(lblLoop1);
        asm.Test64(X64Reg.Rcx, X64Reg.Rcx);
        asm.Jcc(X64Cond.LE, lblMatch);
        asm.MovLoadU8(X64Reg.Rax, X64Reg.R8, 0);
        asm.MovLoadU8(X64Reg.Rdx, X64Reg.R9, 0);
        asm.Cmp32(X64Reg.Rax, X64Reg.Rdx);
        asm.Jcc(X64Cond.NE, lblMismatch);
        asm.AddImm64(X64Reg.R8, 1);
        asm.AddImm64(X64Reg.R9, 1);
        asm.SubImm64(X64Reg.Rcx, 1);
        asm.Jmp(lblLoop1);

        asm.BindLabel(lblMatch);
        asm.MovImm64(X64Reg.Rax, 1);
        asm.Ret();

        asm.BindLabel(lblInvalidBuf);
        asm.MovStoreMemImm32(X64Reg.R11, NativeExecContext.OffsetTrapCode, (int)TrapKind.InvalidBufferId);
        asm.Xor32(X64Reg.Rax, X64Reg.Rax);
        asm.Ret();

        asm.BindLabel(lblDataOob);
        asm.MovStoreMemImm32(X64Reg.R11, NativeExecContext.OffsetTrapCode, (int)TrapKind.DataOutOfBounds);
        asm.BindLabel(lblMismatch);
        asm.Xor32(X64Reg.Rax, X64Reg.Rax);
        asm.Ret();
    }

    // 8. CopyDataToBuf(ctx, packedBufDataIds, packedOffsets, byteLen) — Native AVX2/SSE2/GPR bulk copy
    private static void EmitCopyDataToBuf(X64Assembler asm, bool isWindows, bool useAvx2)
    {
        NormalizeArgs(asm, isWindows);
        int lblLoop64 = asm.CreateLabel();
        int lblCheck32 = asm.CreateLabel();
        int lblLoop16 = asm.CreateLabel();
        int lblLoop8 = asm.CreateLabel();
        int lblLoop1 = asm.CreateLabel();
        int lblDone = asm.CreateLabel();
        int lblInvalidBuf = asm.CreateLabel();
        int lblDataOob = asm.CreateLabel();
        int lblReadOnly = asm.CreateLabel();
        int lblBufOob = asm.CreateLabel();

        // 1. Validate bufId < ctx->BufferCount
        asm.Mov32(X64Reg.Rax, X64Reg.R8);
        asm.MovLoad32(X64Reg.Rcx, X64Reg.R11, NativeExecContext.OffsetBufferCount);
        asm.Cmp32(X64Reg.Rax, X64Reg.Rcx);
        asm.Jcc(X64Cond.AE, lblInvalidBuf);

        // 2. Validate dataId < ctx->DataCount
        asm.Mov64(X64Reg.Rdx, X64Reg.R8);
        asm.Shr64Imm(X64Reg.Rdx, 32);
        asm.MovLoad32(X64Reg.Rcx, X64Reg.R11, NativeExecContext.OffsetDataCount);
        asm.Cmp32(X64Reg.Rdx, X64Reg.Rcx);
        asm.Jcc(X64Cond.AE, lblDataOob);

        // Load descriptor pointers: R8 = &Buffers[bufId], Rdx = &Data[dataId]
        asm.MovLoad64(X64Reg.Rcx, X64Reg.R11, NativeExecContext.OffsetBuffers);
        asm.Mov32(X64Reg.Rax, X64Reg.Rax);
        asm.Shl64Imm(X64Reg.Rax, 4);
        asm.Add64(X64Reg.Rcx, X64Reg.Rax);
        asm.Mov64(X64Reg.R8, X64Reg.Rcx);

        asm.MovLoad64(X64Reg.Rcx, X64Reg.R11, NativeExecContext.OffsetData);
        asm.Mov32(X64Reg.Rdx, X64Reg.Rdx);
        asm.Shl64Imm(X64Reg.Rdx, 4);
        asm.Add64(X64Reg.Rdx, X64Reg.Rcx);

        // 3. Validate BufferFlags.Writable
        asm.MovLoad32(X64Reg.Rcx, X64Reg.R8, NativeBufferDescriptor.OffsetFlags);
        asm.TestImm32(X64Reg.Rcx, (int)BufferFlags.Writable);
        asm.Jcc(X64Cond.E, lblReadOnly);

        // 4. Validate byteLen >= 0, dstOff >= 0, dstOff + byteLen <= buf.ByteLength
        asm.Test32(X64Reg.R10, X64Reg.R10);
        asm.Jcc(X64Cond.S, lblBufOob);

        asm.Movsxd(X64Reg.Rax, X64Reg.R9);
        asm.Test64(X64Reg.Rax, X64Reg.Rax);
        asm.Jcc(X64Cond.S, lblBufOob);

        asm.Movsxd(X64Reg.R10, X64Reg.R10);
        asm.MovqXmmFromGpr(X64Xmm.Xmm0, X64Reg.Rax); // save dstOff
        asm.Mov64(X64Reg.Rcx, X64Reg.Rax);
        asm.Add64(X64Reg.Rcx, X64Reg.R10);
        asm.MovLoadS32To64(X64Reg.Rax, X64Reg.R8, NativeBufferDescriptor.OffsetByteLength);
        asm.Cmp64(X64Reg.Rcx, X64Reg.Rax);
        asm.Jcc(X64Cond.G, lblBufOob);

        // 5. Validate srcOff >= 0, srcOff + byteLen <= data.ByteLength
        asm.Shr64Imm(X64Reg.R9, 32);
        asm.Movsxd(X64Reg.R9, X64Reg.R9);
        asm.Test64(X64Reg.R9, X64Reg.R9);
        asm.Jcc(X64Cond.S, lblDataOob);

        asm.Mov64(X64Reg.Rcx, X64Reg.R9);
        asm.Add64(X64Reg.Rcx, X64Reg.R10);
        asm.MovLoadS32To64(X64Reg.Rax, X64Reg.Rdx, NativeDataDescriptor.OffsetByteLength);
        asm.Cmp64(X64Reg.Rcx, X64Reg.Rax);
        asm.Jcc(X64Cond.G, lblDataOob);

        // 6. Fast-exit on byteLen == 0
        asm.Test64(X64Reg.R10, X64Reg.R10);
        asm.Jcc(X64Cond.LE, lblDone);

        // 7. Compute pointers: R8 = buf.Ptr + dstOff, R9 = data.Ptr + srcOff, Rcx = byteLen
        asm.MovqGprFromXmm(X64Reg.Rax, X64Xmm.Xmm0);
        asm.MovLoad64(X64Reg.R8, X64Reg.R8, NativeBufferDescriptor.OffsetPtr);
        asm.Add64(X64Reg.R8, X64Reg.Rax);

        asm.MovLoad64(X64Reg.Rdx, X64Reg.Rdx, NativeDataDescriptor.OffsetPtr);
        asm.Add64(X64Reg.R9, X64Reg.Rdx);
        asm.Mov64(X64Reg.Rcx, X64Reg.R10);

        if (useAvx2)
        {
            int lblAvx2Done = asm.CreateLabel();
            asm.CmpImm64(X64Reg.Rcx, 64);
            asm.Jcc(X64Cond.L, lblLoop16);

            asm.BindLabel(lblLoop64);
            asm.CmpImm64(X64Reg.Rcx, 64);
            asm.Jcc(X64Cond.L, lblCheck32);
            asm.VmovdquLoad256(X64Xmm.Xmm0, X64Reg.R9, 0);
            asm.VmovdquLoad256(X64Xmm.Xmm1, X64Reg.R9, 32);
            asm.VmovdquStore256(X64Reg.R8, 0, X64Xmm.Xmm0);
            asm.VmovdquStore256(X64Reg.R8, 32, X64Xmm.Xmm1);
            asm.AddImm64(X64Reg.R9, 64);
            asm.AddImm64(X64Reg.R8, 64);
            asm.SubImm64(X64Reg.Rcx, 64);
            asm.Jmp(lblLoop64);

            asm.BindLabel(lblCheck32);
            asm.CmpImm64(X64Reg.Rcx, 32);
            asm.Jcc(X64Cond.L, lblAvx2Done);
            asm.VmovdquLoad256(X64Xmm.Xmm0, X64Reg.R9, 0);
            asm.VmovdquStore256(X64Reg.R8, 0, X64Xmm.Xmm0);
            asm.AddImm64(X64Reg.R9, 32);
            asm.AddImm64(X64Reg.R8, 32);
            asm.SubImm64(X64Reg.Rcx, 32);

            asm.BindLabel(lblAvx2Done);
            asm.Vzeroupper();
        }

        asm.BindLabel(lblLoop16);
        asm.CmpImm64(X64Reg.Rcx, 16);
        asm.Jcc(X64Cond.L, lblLoop8);
        asm.MovdquLoad(X64Xmm.Xmm0, X64Reg.R9, 0);
        asm.MovdquStore(X64Reg.R8, 0, X64Xmm.Xmm0);
        asm.AddImm64(X64Reg.R9, 16);
        asm.AddImm64(X64Reg.R8, 16);
        asm.SubImm64(X64Reg.Rcx, 16);
        asm.Jmp(lblLoop16);

        asm.BindLabel(lblLoop8);
        asm.CmpImm64(X64Reg.Rcx, 8);
        asm.Jcc(X64Cond.L, lblLoop1);
        asm.MovLoad64(X64Reg.Rax, X64Reg.R9, 0);
        asm.MovStore64(X64Reg.R8, 0, X64Reg.Rax);
        asm.AddImm64(X64Reg.R9, 8);
        asm.AddImm64(X64Reg.R8, 8);
        asm.SubImm64(X64Reg.Rcx, 8);
        asm.Jmp(lblLoop8);

        asm.BindLabel(lblLoop1);
        asm.Test64(X64Reg.Rcx, X64Reg.Rcx);
        asm.Jcc(X64Cond.LE, lblDone);
        asm.MovLoadU8(X64Reg.Rax, X64Reg.R9, 0);
        asm.MovStore8(X64Reg.R8, 0, X64Reg.Rax);
        asm.AddImm64(X64Reg.R9, 1);
        asm.AddImm64(X64Reg.R8, 1);
        asm.SubImm64(X64Reg.Rcx, 1);
        asm.Jmp(lblLoop1);

        asm.BindLabel(lblDone);
        asm.Xor32(X64Reg.Rax, X64Reg.Rax);
        asm.Ret();

        asm.BindLabel(lblInvalidBuf);
        asm.MovStoreMemImm32(X64Reg.R11, NativeExecContext.OffsetTrapCode, (int)TrapKind.InvalidBufferId);
        asm.Xor32(X64Reg.Rax, X64Reg.Rax);
        asm.Ret();

        asm.BindLabel(lblReadOnly);
        asm.MovStoreMemImm32(X64Reg.R11, NativeExecContext.OffsetTrapCode, (int)TrapKind.ReadOnlyBuffer);
        asm.Xor32(X64Reg.Rax, X64Reg.Rax);
        asm.Ret();

        asm.BindLabel(lblBufOob);
        asm.MovStoreMemImm32(X64Reg.R11, NativeExecContext.OffsetTrapCode, (int)TrapKind.BufferOutOfBounds);
        asm.Xor32(X64Reg.Rax, X64Reg.Rax);
        asm.Ret();

        asm.BindLabel(lblDataOob);
        asm.MovStoreMemImm32(X64Reg.R11, NativeExecContext.OffsetTrapCode, (int)TrapKind.DataOutOfBounds);
        asm.Xor32(X64Reg.Rax, X64Reg.Rax);
        asm.Ret();
    }
}
#endif
