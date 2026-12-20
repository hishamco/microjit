using System.Runtime.InteropServices;
#if NET8_0_OR_GREATER
using System.Runtime.Intrinsics.X86;
#endif
using MicroJit.Ir;
using MicroJit.Runtime;

namespace MicroJit.Backends.X64;

internal sealed class CompiledNativeImage
{
    public byte[] MachineCode { get; }
    public int[] FunctionOffsets { get; }
    public int[]? DirectF64Offsets { get; }

    public CompiledNativeImage(byte[] machineCode, int[] functionOffsets, int[]? directF64Offsets = null)
    {
        MachineCode = machineCode;
        FunctionOffsets = functionOffsets;
        DirectF64Offsets = directF64Offsets;
    }
}

/// <summary>
/// Single-pass Winch-style x86-64 baseline JIT compiler.
/// - Pins hot locals directly into callee-saved (and leaf-function) hardware registers across branches and loops.
/// - Performs compile-time constant folding, immediate ALU encoding, and fused compare-and-branch.
/// - Enforces full memory safety (inline buffer/data bounds checks, read-only checks, div-by-zero/overflow traps, fuel checks, recursion guard).
/// - Emits a trap-free, zero-context direct-XMM fast path for eligible pure/transcendental F64 functions.
/// - Supports both System V (Linux/macOS) and Windows x64 ABIs.
/// </summary>
internal static class X64BaselineCompiler
{
    private const X64Reg RegCtx = X64Reg.R12;
    private const X64Reg RegHelpers = X64Reg.R13;
    private const X64Reg RegBuffers = X64Reg.R14;

    private const X64Reg Tmp0 = X64Reg.Rax;
    private const X64Reg Tmp1 = X64Reg.Rcx;
    private const X64Reg Tmp2 = X64Reg.Rdx;
    private const X64Reg Tmp3 = X64Reg.R10;
    private const X64Reg Tmp4 = X64Reg.R11;

    private const X64Xmm FpTmp0 = X64Xmm.Xmm0;
    private const X64Xmm FpTmp1 = X64Xmm.Xmm1;

    private static readonly X64Reg[] AllAllocatableGprs = [X64Reg.Rbx, X64Reg.R15, X64Reg.R8, X64Reg.R9, X64Reg.Rsi, X64Reg.Rdi];
    private static readonly X64Xmm[] AllAllocatableXmms = [X64Xmm.Xmm2, X64Xmm.Xmm3, X64Xmm.Xmm4, X64Xmm.Xmm5];

    private enum ValKind : byte { None, ConstI32, ConstI64, ConstF64, Gpr, FixedGpr, Xmm, FixedXmm, Stack }
    private enum LocalHomeKind : byte { Stack, PinnedGpr, PinnedXmm }

    private struct LocalHome
    {
        public LocalHomeKind Kind;
        public byte Reg;
        public int StackDisp;
    }

    private struct ValState
    {
        public ValKind Kind;
        public byte Reg;
        public int StackDisp;
        public long ConstVal;
        public int RemainingUses;
        public bool MustHome;
    }

    public static CompiledNativeImage CompileModule(IrModule module, bool? forceWindowsAbi = null, bool? forceSse41 = null)
    {
#if NET8_0_OR_GREATER
        bool isWindows = forceWindowsAbi ?? OperatingSystem.IsWindows();
        bool hasSse41 = forceSse41 ?? Sse41.IsSupported;
#else
        bool isWindows = forceWindowsAbi ?? RuntimeInformation.IsOSPlatform(OSPlatform.Windows);
        bool hasSse41 = forceSse41 ?? false;
#endif

        var asm = new X64Assembler();
        var funcOffsets = new int[module.Functions.Length];
        int[]? directF64Offsets = null;
        bool[]? callLocalTargets = module.Functions.Length > 1 ? DirectF64AbiAnalyzer.FindCallLocalTargets(module) : null;

        for (int i = 0; i < module.Functions.Length; i++)
        {
            var fn = module.Functions[i];
            bool isCallLocalTarget = callLocalTargets is not null && callLocalTargets[i];

            if (DirectF64AbiAnalyzer.CanUseDirectF64Abi(fn, hasHardwareFloorCeil: hasSse41, out bool hasLibmCalls))
            {
                if (directF64Offsets is null)
                {
                    directF64Offsets = new int[module.Functions.Length];
                    Array.Fill(directF64Offsets, -1);
                }

                // Only emit a standard (NativeExecContext*, long...) body if another function in the module CallLocals it.
                if (isCallLocalTarget)
                {
                    asm.Align(16);
                    funcOffsets[i] = asm.Position;
                    CompileFunction(asm, module, fn, isWindows, hasSse41, isCallLocalTarget: true);
                }
                else
                {
                    funcOffsets[i] = -1;
                }

                asm.Align(16);
                directF64Offsets[i] = asm.Position;
                X64DirectF64Compiler.CompileFunction(asm, fn, isWindows, hasSse41, hasLibmCalls);
            }
            else
            {
                asm.Align(16);
                funcOffsets[i] = asm.Position;
                CompileFunction(asm, module, fn, isWindows, hasSse41, isCallLocalTarget);
            }
        }

        asm.PatchAllLabels();
        return new CompiledNativeImage(asm.ToArray(), funcOffsets, directF64Offsets);
    }

    private static void CompileFunction(
        X64Assembler asm,
        IrModule module,
        IrFunction fn,
        bool isWindows,
        bool hasSse41,
        bool isCallLocalTarget)
    {
        var instrs = fn.Instructions;
        int valCount = fn.ValueTypes.Length;
        var vals = new ValState[valCount];

        // --- Pass 0: Linear liveness / use-count / leaf & resource detection ---
        var defIndex = new int[valCount];
        Array.Fill(defIndex, -1);
        var lastUseIndex = new int[valCount];
        Array.Fill(lastUseIndex, -1);

        bool isLeafFn = true;
        bool hasCallLocal = false;
        bool usesBuiltInHelpers = false;
        bool usesBuffers = false;
        var barrierPrefix = new int[instrs.Length + 1];
        for (int i = 0; i < instrs.Length; i++)
        {
            ref readonly var ins = ref instrs[i];
            if (ins.Op == IrOp.CallLocal) hasCallLocal = true;

            bool isBuiltInHelperCall = ins.Op is IrOp.CallHelper
                or IrOp.MatchBytes or IrOp.CopyDataToBuf or IrOp.FindCharU16 or IrOp.FindCharRangeU16 or IrOp.FindCharBitmapU16
                or IrOp.SkipCharRangeU16 or IrOp.SkipCharBitmapU16 or IrOp.FindByteU8
                || (!hasSse41 && ins.Op is IrOp.FloorF64 or IrOp.CeilF64);
            if (isBuiltInHelperCall) usesBuiltInHelpers = true;

            if (ins.Op is IrOp.BufLen or IrOp.BufLoadU8 or IrOp.BufLoadU16 or IrOp.BufLoadI32 or IrOp.BufLoadI64 or IrOp.BufLoadF64
                or IrOp.BufStoreU8 or IrOp.BufStoreU16 or IrOp.BufStoreI32 or IrOp.BufStoreI64 or IrOp.BufStoreF64
                or IrOp.CheckBufWindow)
            {
                usesBuffers = true;
            }

            bool isCall = ins.Op == IrOp.CallLocal || isBuiltInHelperCall || NativeMathTable.IsTranscendental(ins.Op);
            if (isCall) isLeafFn = false;

            bool isBarrier = isCall || ins.Op is IrOp.Label or IrOp.Jump or IrOp.BranchIfTrue or IrOp.BranchIfFalse or IrOp.Switch;
            barrierPrefix[i + 1] = barrierPrefix[i] + (isBarrier ? 1 : 0);

            if (ins.Dest >= 0) defIndex[ins.Dest] = i;

            void MarkUse(int v)
            {
                if (v < 0) return;
                vals[v].RemainingUses++;
                lastUseIndex[v] = i;
            }

            switch (ins.Op)
            {
                case IrOp.StoreLocal: MarkUse(ins.Src1); break;
                case IrOp.CallLocal:
                case IrOp.CallHelper:
                    foreach (int a in fn.CallArgs[ins.Src0].ArgValueIds) MarkUse(a);
                    break;
                case IrOp.Arg: case IrOp.LoadLocal: case IrOp.Label: case IrOp.Jump:
                case IrOp.ConstI32: case IrOp.ConstI64: case IrOp.ConstF64:
                case IrOp.BufLen: case IrOp.DataLen: case IrOp.CheckFuel: case IrOp.Trap: case IrOp.Nop:
                    break;
                case IrOp.BranchIfTrue: case IrOp.BranchIfFalse: case IrOp.Switch: case IrOp.Return:
                case IrOp.CheckBufWindow:
                case IrOp.WindowLoadU8: case IrOp.WindowLoadU16: case IrOp.WindowLoadI32: case IrOp.WindowLoadI64: case IrOp.WindowLoadF64:
                    MarkUse(ins.Src0);
                    break;
                case IrOp.WindowStoreU8: case IrOp.WindowStoreU16: case IrOp.WindowStoreI32: case IrOp.WindowStoreI64: case IrOp.WindowStoreF64:
                    MarkUse(ins.Src0); MarkUse(ins.Src1);
                    break;
                default:
                    MarkUse(ins.Src0); MarkUse(ins.Src1); MarkUse(ins.Src2);
                    break;
            }
        }

        bool needsRecursionGuard = hasCallLocal || isCallLocalTarget;

        // --- Assign Register-Pinned Locals ---
        // Rbx & R15 are callee-saved (survive ALL calls + branches).
        // In leaf functions, R8 & R9 (GPR) and Xmm4 & Xmm5 (F64) are also never clobbered!
        var localHomes = new LocalHome[fn.Locals.Length];
        ReadOnlySpan<X64Reg> pinGprPool = isLeafFn
            ? [X64Reg.Rbx, X64Reg.R15, X64Reg.R8, X64Reg.R9]
            : [X64Reg.Rbx, X64Reg.R15];
        ReadOnlySpan<X64Xmm> pinXmmPool = isLeafFn
            ? [X64Xmm.Xmm4, X64Xmm.Xmm5]
            : [];

        int pinnedGprUsed = 0;
        int pinnedXmmUsed = 0;
        uint claimedGprMask = 0;
        uint claimedXmmMask = 0;

        int savedRegsBytes = isWindows ? 56 : 40;
        int paramCount = fn.Signature.Parameters.Length;
        int argsBaseDisp = -(savedRegsBytes + 8);
        int nextSlotDisp = argsBaseDisp - paramCount * 8;

        for (int loc = 0; loc < fn.Locals.Length; loc++)
        {
            var lt = fn.Locals[loc];
            if (lt is IrType.I32 or IrType.I64 && pinnedGprUsed < pinGprPool.Length)
            {
                var reg = pinGprPool[pinnedGprUsed++];
                localHomes[loc] = new LocalHome { Kind = LocalHomeKind.PinnedGpr, Reg = (byte)reg };
                claimedGprMask |= 1u << (int)reg;
            }
            else if (lt == IrType.F64 && pinnedXmmUsed < pinXmmPool.Length)
            {
                var reg = pinXmmPool[pinnedXmmUsed++];
                localHomes[loc] = new LocalHome { Kind = LocalHomeKind.PinnedXmm, Reg = (byte)reg };
                claimedXmmMask |= 1u << (int)reg;
            }
            else
            {
                localHomes[loc] = new LocalHome { Kind = LocalHomeKind.Stack, StackDisp = nextSlotDisp };
                nextSlotDisp -= 8;
            }
        }

        var cacheGprs = new X64Reg[AllAllocatableGprs.Length - pinnedGprUsed];
        int cgIdx = 0;
        for (int r = 0; r < AllAllocatableGprs.Length; r++)
        {
            if ((claimedGprMask & (1u << (int)AllAllocatableGprs[r])) == 0)
                cacheGprs[cgIdx++] = AllAllocatableGprs[r];
        }
        var cacheXmms = new X64Xmm[AllAllocatableXmms.Length - pinnedXmmUsed];
        int cxIdx = 0;
        for (int r = 0; r < AllAllocatableXmms.Length; r++)
        {
            if ((claimedXmmMask & (1u << (int)AllAllocatableXmms[r])) == 0)
                cacheXmms[cxIdx++] = AllAllocatableXmms[r];
        }

        for (int v = 0; v < valCount; v++)
        {
            int defIdx = defIndex[v];
            if (defIdx >= 0 && lastUseIndex[v] > defIdx)
            {
                var defOp = instrs[defIdx].Op;
                if (defOp is IrOp.Arg or IrOp.ConstI32 or IrOp.ConstI64 or IrOp.ConstF64)
                    continue;

                if (barrierPrefix[lastUseIndex[v] + 1] != barrierPrefix[defIdx + 1])
                {
                    vals[v].MustHome = true;
                    vals[v].StackDisp = nextSlotDisp;
                    nextSlotDisp -= 8;
                }
            }
        }

        for (int v = 0; v < valCount; v++)
        {
            int defIdx = defIndex[v];
            if (!vals[v].MustHome && vals[v].RemainingUses > 0
                && (defIdx < 0 || instrs[defIdx].Op is not (IrOp.Arg or IrOp.ConstI32 or IrOp.ConstI64 or IrOp.ConstF64)))
            {
                vals[v].StackDisp = nextSlotDisp;
                nextSlotDisp -= 8;
            }
        }

        int outgoingAreaBytes = isLeafFn ? 0 : 64;
        int slotsBytes = -(nextSlotDisp + savedRegsBytes);
        int totalFromRbp = (savedRegsBytes + slotsBytes + outgoingAreaBytes + 15) & ~15;
        int subRsp = totalFromRbp - savedRegsBytes;

        // Labels
        var irLabels = new int[fn.LabelCount];
        for (int l = 0; l < fn.LabelCount; l++) irLabels[l] = asm.CreateLabel();
        int lblEpilogueDec = asm.CreateLabel();
        int lblEpilogueNoDec = asm.CreateLabel();
        int lblTrapStackOverflow = asm.CreateLabel();
        int lblTrapDivZero = asm.CreateLabel();
        int lblTrapIntOverflow = asm.CreateLabel();
        int lblTrapInvalidBuf = asm.CreateLabel();
        int lblTrapReadOnlyBuf = asm.CreateLabel();
        int lblTrapBufOob = asm.CreateLabel();
        int lblTrapDataOob = asm.CreateLabel();
        int lblTrapFuel = asm.CreateLabel();

        var gprOwner = new int[cacheGprs.Length];
        var xmmOwner = new int[cacheXmms.Length];
        Array.Fill(gprOwner, -1);
        Array.Fill(xmmOwner, -1);

        var pendingSwitchTables = new List<(int TableLabel, int[] TargetIrLabels)>();

        // --- Prologue ---
        asm.Push(X64Reg.Rbp);
        asm.Mov64(X64Reg.Rbp, X64Reg.Rsp);
        asm.Push(X64Reg.Rbx);
        asm.Push(X64Reg.R12);
        asm.Push(X64Reg.R13);
        asm.Push(X64Reg.R14);
        asm.Push(X64Reg.R15);
        if (isWindows)
        {
            asm.Push(X64Reg.Rsi);
            asm.Push(X64Reg.Rdi);
        }
        if (subRsp > 0)
            asm.SubImm64(X64Reg.Rsp, subRsp);

        if (isWindows)
        {
            asm.Mov64(RegCtx, X64Reg.Rcx);
            if (paramCount > 0) asm.MovStore64(X64Reg.Rbp, argsBaseDisp, X64Reg.Rdx);
            if (paramCount > 1) asm.MovStore64(X64Reg.Rbp, argsBaseDisp - 8, X64Reg.R8);
            if (paramCount > 2) asm.MovStore64(X64Reg.Rbp, argsBaseDisp - 16, X64Reg.R9);
            if (paramCount > 3) { asm.MovLoad64(Tmp0, X64Reg.Rbp, 48); asm.MovStore64(X64Reg.Rbp, argsBaseDisp - 24, Tmp0); }
        }
        else
        {
            asm.Mov64(RegCtx, X64Reg.Rdi);
            if (paramCount > 0) asm.MovStore64(X64Reg.Rbp, argsBaseDisp, X64Reg.Rsi);
            if (paramCount > 1) asm.MovStore64(X64Reg.Rbp, argsBaseDisp - 8, X64Reg.Rdx);
            if (paramCount > 2) asm.MovStore64(X64Reg.Rbp, argsBaseDisp - 16, X64Reg.Rcx);
            if (paramCount > 3) asm.MovStore64(X64Reg.Rbp, argsBaseDisp - 24, X64Reg.R8);
        }

        if (usesBuiltInHelpers)
            asm.MovLoad64(RegHelpers, RegCtx, NativeExecContext.OffsetBuiltInHelpers);
        if (usesBuffers)
            asm.MovLoad64(RegBuffers, RegCtx, NativeExecContext.OffsetBuffers);

        // Recursion depth check (only needed if this function calls or can be called via CallLocal)
        if (needsRecursionGuard)
        {
            asm.MovLoad32(Tmp0, RegCtx, NativeExecContext.OffsetRecursionDepth);
            asm.MovLoad32(Tmp1, RegCtx, NativeExecContext.OffsetMaxRecursionDepth);
            asm.Cmp32(Tmp0, Tmp1);
            asm.Jcc(X64Cond.GE, lblTrapStackOverflow);
            asm.AddImm32(Tmp0, 1);
            asm.MovStore32(RegCtx, NativeExecContext.OffsetRecursionDepth, Tmp0);
        }

        // Zero-initialize all locals (register-pinned AND stack-backed)
        bool zeroedTmp0 = false;
        for (int loc = 0; loc < localHomes.Length; loc++)
        {
            ref readonly var lh = ref localHomes[loc];
            if (lh.Kind == LocalHomeKind.PinnedGpr)
                asm.Xor32((X64Reg)lh.Reg, (X64Reg)lh.Reg);
            else if (lh.Kind == LocalHomeKind.PinnedXmm)
                asm.Xorpd((X64Xmm)lh.Reg, (X64Xmm)lh.Reg);
            else
            {
                if (!zeroedTmp0) { asm.Xor32(Tmp0, Tmp0); zeroedTmp0 = true; }
                asm.MovStore64(X64Reg.Rbp, lh.StackDisp, Tmp0);
            }
        }

        // --- Winch Register Cache Helpers ---

        void FreeValueIfDead(int v)
        {
            if (v < 0) return;
            vals[v].RemainingUses--;
            if (vals[v].RemainingUses <= 0)
            {
                if (vals[v].Kind == ValKind.Gpr)
                {
                    int slot = Array.IndexOf(cacheGprs, (X64Reg)vals[v].Reg);
                    if (slot >= 0 && gprOwner[slot] == v) gprOwner[slot] = -1;
                }
                else if (vals[v].Kind == ValKind.Xmm)
                {
                    int slot = Array.IndexOf(cacheXmms, (X64Xmm)vals[v].Reg);
                    if (slot >= 0 && xmmOwner[slot] == v) xmmOwner[slot] = -1;
                }
            }
        }

        void SpillAllLiveRegs()
        {
            for (int s = 0; s < gprOwner.Length; s++)
            {
                int v = gprOwner[s];
                if (v >= 0)
                {
                    if (vals[v].RemainingUses > 0 && vals[v].Kind == ValKind.Gpr)
                    {
                        asm.MovStore64(X64Reg.Rbp, vals[v].StackDisp, cacheGprs[s]);
                        vals[v].Kind = ValKind.Stack;
                    }
                    gprOwner[s] = -1;
                }
            }
            for (int s = 0; s < xmmOwner.Length; s++)
            {
                int v = xmmOwner[s];
                if (v >= 0)
                {
                    if (vals[v].RemainingUses > 0 && vals[v].Kind == ValKind.Xmm)
                    {
                        asm.MovsdStore(X64Reg.Rbp, vals[v].StackDisp, cacheXmms[s]);
                        vals[v].Kind = ValKind.Stack;
                    }
                    xmmOwner[s] = -1;
                }
            }
        }

        bool IsConstI32(int v, out int imm)
        {
            if (vals[v].Kind == ValKind.ConstI32) { imm = (int)vals[v].ConstVal; return true; }
            imm = 0; return false;
        }

        bool IsConstI64(int v, out long imm)
        {
            if (vals[v].Kind == ValKind.ConstI64) { imm = vals[v].ConstVal; return true; }
            imm = 0; return false;
        }

        bool IsConstF64(int v, out double imm)
        {
            if (vals[v].Kind == ValKind.ConstF64) { imm = BitConverter.Int64BitsToDouble(vals[v].ConstVal); return true; }
            imm = 0; return false;
        }

        void DefineConstI32(int dest, int imm)
        {
            if (dest < 0 || vals[dest].RemainingUses == 0) return;
            if (vals[dest].MustHome) { asm.MovImm32(Tmp0, imm); DefineGprResult(dest, Tmp0, false); }
            else { vals[dest].Kind = ValKind.ConstI32; vals[dest].ConstVal = imm; }
        }

        void DefineConstI64(int dest, long imm)
        {
            if (dest < 0 || vals[dest].RemainingUses == 0) return;
            if (vals[dest].MustHome) { asm.MovImm64(Tmp0, imm); DefineGprResult(dest, Tmp0, true); }
            else { vals[dest].Kind = ValKind.ConstI64; vals[dest].ConstVal = imm; }
        }

        void DefineConstF64(int dest, double imm)
        {
            if (dest < 0 || vals[dest].RemainingUses == 0) return;
            long bits = BitConverter.DoubleToInt64Bits(imm);
            if (vals[dest].MustHome) { asm.MovImm64(Tmp0, bits); asm.MovqXmmFromGpr(FpTmp0, Tmp0); DefineXmmResult(dest, FpTmp0); }
            else { vals[dest].Kind = ValKind.ConstF64; vals[dest].ConstVal = bits; }
        }

        X64Reg LoadGprInto(int v, X64Reg target, bool is64)
        {
            ref var st = ref vals[v];
            switch (st.Kind)
            {
                case ValKind.ConstI32: asm.MovImm32(target, (int)st.ConstVal); break;
                case ValKind.ConstI64: asm.MovImm64(target, st.ConstVal); break;
                case ValKind.Gpr:
                case ValKind.FixedGpr:
                    if ((X64Reg)st.Reg != target)
                    {
                        if (is64) asm.Mov64(target, (X64Reg)st.Reg);
                        else asm.Mov32(target, (X64Reg)st.Reg);
                    }
                    break;
                case ValKind.Stack:
                    if (is64) asm.MovLoad64(target, X64Reg.Rbp, st.StackDisp);
                    else asm.MovLoad32(target, X64Reg.Rbp, st.StackDisp);
                    break;
                default:
                    throw new InvalidOperationException($"Value v{v} invalid kind {st.Kind}.");
            }
            FreeValueIfDead(v);
            return target;
        }

        X64Reg GetGprOrLoad(int v, X64Reg fallback, bool is64)
        {
            ref var st = ref vals[v];
            if (st.Kind is ValKind.Gpr or ValKind.FixedGpr)
            {
                var reg = (X64Reg)st.Reg;
                FreeValueIfDead(v);
                return reg;
            }
            return LoadGprInto(v, fallback, is64);
        }

        X64Xmm LoadXmmInto(int v, X64Xmm target)
        {
            ref var st = ref vals[v];
            switch (st.Kind)
            {
                case ValKind.ConstF64:
                    asm.MovImm64(Tmp0, st.ConstVal);
                    asm.MovqXmmFromGpr(target, Tmp0);
                    break;
                case ValKind.Xmm:
                case ValKind.FixedXmm:
                    if ((X64Xmm)st.Reg != target)
                        asm.Movsd(target, (X64Xmm)st.Reg);
                    break;
                case ValKind.Stack:
                    asm.MovsdLoad(target, X64Reg.Rbp, st.StackDisp);
                    break;
                default:
                    throw new InvalidOperationException($"Value v{v} invalid FP kind {st.Kind}.");
            }
            FreeValueIfDead(v);
            return target;
        }

        X64Reg PrepareGprDest(int dest, int curIdx, int lhsVal, int rhsVal, out bool isDirectFixed)
        {
            isDirectFixed = false;
            if (dest < 0 || vals[dest].RemainingUses == 0 || vals[dest].MustHome)
                return Tmp0;

            int avoidReg = -1;
            if (rhsVal >= 0 && rhsVal != lhsVal && vals[rhsVal].Kind is ValKind.Gpr or ValKind.FixedGpr)
                avoidReg = vals[rhsVal].Reg;

            // 1. Target Return (Rax) or pinned StoreLocal directly when next instruction consumes this single-use value.
            if (vals[dest].RemainingUses == 1 && curIdx + 1 < instrs.Length)
            {
                ref readonly var next = ref instrs[curIdx + 1];
                if (next.Op == IrOp.Return && next.Src0 == dest && avoidReg != (int)X64Reg.Rax)
                {
                    isDirectFixed = true;
                    return X64Reg.Rax;
                }
                if (next.Op == IrOp.StoreLocal && next.Src1 == dest)
                {
                    ref readonly var lh = ref localHomes[next.Src0];
                    if (lh.Kind == LocalHomeKind.PinnedGpr && avoidReg != lh.Reg)
                    {
                        isDirectFixed = true;
                        return (X64Reg)lh.Reg;
                    }
                }
            }

            // 2. Reuse dying lhs cache GPR in place.
            if (lhsVal >= 0 && vals[lhsVal].Kind == ValKind.Gpr)
            {
                int lhsReg = vals[lhsVal].Reg;
                bool lhsDiesHere = (lhsVal != rhsVal && vals[lhsVal].RemainingUses == 1)
                    || (lhsVal == rhsVal && vals[lhsVal].RemainingUses == 2);
                if (lhsDiesHere && lhsReg != avoidReg)
                    return (X64Reg)lhsReg;
            }

            // 3. Otherwise claim the first free cache GPR that doesn't collide with rhs.
            for (int s = 0; s < cacheGprs.Length; s++)
            {
                if (gprOwner[s] == -1 && (int)cacheGprs[s] != avoidReg)
                    return cacheGprs[s];
            }

            return Tmp0;
        }

        void CommitGprDest(int dest, X64Reg dstReg, bool isDirectFixed, bool is64)
        {
            if (dest < 0 || vals[dest].RemainingUses == 0) return;

            if (isDirectFixed)
            {
                vals[dest].Kind = ValKind.FixedGpr;
                vals[dest].Reg = (byte)dstReg;
                return;
            }

            if (!vals[dest].MustHome)
            {
                int slot = Array.IndexOf(cacheGprs, dstReg);
                if (slot >= 0 && gprOwner[slot] == -1)
                {
                    gprOwner[slot] = dest;
                    vals[dest].Kind = ValKind.Gpr;
                    vals[dest].Reg = (byte)dstReg;
                    return;
                }
            }

            DefineGprResult(dest, dstReg, is64);
        }

        bool CanAliasPinnedLocal(int defIdx, int localIdx, int lastUse)
        {
            if (lastUse <= defIdx) return false;
            for (int k = defIdx + 1; k <= lastUse; k++)
            {
                var op = instrs[k].Op;
                if (op is IrOp.Label or IrOp.Jump or IrOp.BranchIfTrue or IrOp.BranchIfFalse or IrOp.Switch
                    or IrOp.CallLocal or IrOp.CallHelper
                    or IrOp.MatchBytes or IrOp.CopyDataToBuf or IrOp.FindCharU16 or IrOp.FindCharRangeU16 or IrOp.FindCharBitmapU16
                    or IrOp.SkipCharRangeU16 or IrOp.SkipCharBitmapU16 or IrOp.FindByteU8
                    || NativeMathTable.IsTranscendental(op)
                    || (!hasSse41 && op is IrOp.FloorF64 or IrOp.CeilF64))
                    return false;
                if (k < lastUse && op == IrOp.StoreLocal && instrs[k].Src0 == localIdx)
                    return false;
            }
            return true;
        }

        void DefineGprResult(int dest, X64Reg srcReg, bool is64)
        {
            if (dest < 0 || vals[dest].RemainingUses == 0) return;

            if (vals[dest].MustHome)
            {
                if (is64) asm.MovStore64(X64Reg.Rbp, vals[dest].StackDisp, srcReg);
                else { asm.Movsxd(Tmp4, srcReg); asm.MovStore64(X64Reg.Rbp, vals[dest].StackDisp, Tmp4); }
                vals[dest].Kind = ValKind.Stack;
                return;
            }

            for (int s = 0; s < cacheGprs.Length; s++)
            {
                if (gprOwner[s] == -1)
                {
                    gprOwner[s] = dest;
                    if (cacheGprs[s] != srcReg)
                    {
                        if (is64) asm.Mov64(cacheGprs[s], srcReg);
                        else asm.Mov32(cacheGprs[s], srcReg);
                    }
                    vals[dest].Kind = ValKind.Gpr;
                    vals[dest].Reg = (byte)cacheGprs[s];
                    return;
                }
            }

            asm.MovStore64(X64Reg.Rbp, vals[dest].StackDisp, srcReg);
            vals[dest].Kind = ValKind.Stack;
        }

        void DefineXmmResult(int dest, X64Xmm srcXmm)
        {
            if (dest < 0 || vals[dest].RemainingUses == 0) return;

            if (vals[dest].MustHome)
            {
                asm.MovsdStore(X64Reg.Rbp, vals[dest].StackDisp, srcXmm);
                vals[dest].Kind = ValKind.Stack;
                return;
            }

            for (int s = 0; s < cacheXmms.Length; s++)
            {
                if (xmmOwner[s] == -1)
                {
                    xmmOwner[s] = dest;
                    if (cacheXmms[s] != srcXmm)
                        asm.Movsd(cacheXmms[s], srcXmm);
                    vals[dest].Kind = ValKind.Xmm;
                    vals[dest].Reg = (byte)cacheXmms[s];
                    return;
                }
            }

            asm.MovsdStore(X64Reg.Rbp, vals[dest].StackDisp, srcXmm);
            vals[dest].Kind = ValKind.Stack;
        }

        void EmitCheckedBufferAddress(int bufId, int offsetValId, int width, bool isWrite)
        {
            LoadGprInto(offsetValId, Tmp1, is64: false);

            asm.MovLoad32(Tmp0, RegCtx, NativeExecContext.OffsetBufferCount);
            asm.CmpImm32(Tmp0, bufId);
            asm.Jcc(X64Cond.BE, lblTrapInvalidBuf);

            long descOff64 = (long)bufId * NativeBufferDescriptor.StructSize;
            X64Reg descBase = RegBuffers;
            int descOff;
            if (descOff64 + NativeBufferDescriptor.StructSize <= int.MaxValue)
            {
                descOff = (int)descOff64;
            }
            else
            {
                asm.MovImm64(Tmp4, descOff64);
                asm.Add64(Tmp4, RegBuffers);
                descBase = Tmp4;
                descOff = 0;
            }

            if (isWrite)
            {
                asm.MovLoad32(Tmp0, descBase, descOff + NativeBufferDescriptor.OffsetFlags);
                asm.TestImm32(Tmp0, (int)BufferFlags.Writable);
                asm.Jcc(X64Cond.E, lblTrapReadOnlyBuf);
            }

            asm.Test32(Tmp1, Tmp1);
            asm.Jcc(X64Cond.S, lblTrapBufOob);
            asm.Movsxd(Tmp2, Tmp1);
            asm.Mov64(Tmp0, Tmp2);
            asm.AddImm64(Tmp0, width);
            asm.MovLoadS32To64(Tmp3, descBase, descOff + NativeBufferDescriptor.OffsetByteLength);
            asm.Cmp64(Tmp0, Tmp3);
            asm.Jcc(X64Cond.G, lblTrapBufOob);

            asm.MovLoad64(Tmp3, descBase, descOff + NativeBufferDescriptor.OffsetPtr);
            asm.Add64(Tmp3, Tmp2);
        }

        X64Reg LoadWindowBase(int winValId)
        {
            if (vals[winValId].Kind is ValKind.Gpr or ValKind.FixedGpr)
            {
                var r = (X64Reg)vals[winValId].Reg;
                FreeValueIfDead(winValId);
                return r;
            }
            return LoadGprInto(winValId, Tmp3, true);
        }

        void EmitCheckedDataAddress(int dataId, int offsetValId, int width)
        {
            LoadGprInto(offsetValId, Tmp1, is64: false);
            asm.Test32(Tmp1, Tmp1);
            asm.Jcc(X64Cond.S, lblTrapDataOob);

            asm.MovLoad64(Tmp4, RegCtx, NativeExecContext.OffsetData);
            long descOff64 = (long)dataId * NativeDataDescriptor.StructSize;
            int descOff;
            if (descOff64 + NativeDataDescriptor.StructSize <= int.MaxValue)
            {
                descOff = (int)descOff64;
            }
            else
            {
                asm.MovImm64(Tmp3, descOff64);
                asm.Add64(Tmp4, Tmp3);
                descOff = 0;
            }

            asm.Movsxd(Tmp2, Tmp1);
            asm.Mov64(Tmp0, Tmp2);
            asm.AddImm64(Tmp0, width);
            asm.MovLoadS32To64(Tmp3, Tmp4, descOff + NativeDataDescriptor.OffsetByteLength);
            asm.Cmp64(Tmp0, Tmp3);
            asm.Jcc(X64Cond.G, lblTrapDataOob);

            asm.MovLoad64(Tmp3, Tmp4, descOff + NativeDataDescriptor.OffsetPtr);
            asm.Add64(Tmp3, Tmp2);
        }

        void EmitCallBuiltInHelper(int helperIdx)
        {
            if (isWindows)
            {
                asm.Mov64(X64Reg.R9, Tmp2);
                asm.Mov64(X64Reg.R8, Tmp1);
                asm.Mov64(X64Reg.Rdx, Tmp0);
                asm.Mov64(X64Reg.Rcx, RegCtx);
            }
            else
            {
                asm.Mov64(X64Reg.Rsi, Tmp0);
                asm.Mov64(Tmp3, Tmp2);
                asm.Mov64(X64Reg.Rdx, Tmp1);
                asm.Mov64(X64Reg.Rcx, Tmp3);
                asm.Mov64(X64Reg.Rdi, RegCtx);
            }

            asm.CallMem(RegHelpers, helperIdx * 8);
            asm.CmpMem32Imm(RegCtx, NativeExecContext.OffsetTrapCode, 0);
            asm.Jcc(X64Cond.NE, lblEpilogueDec);
        }

        static X64Cond InvertCond(X64Cond c) => (X64Cond)((byte)c ^ 1);

        // --- Pass 1: Emit instructions ---
        for (int i = 0; i < instrs.Length; i++)
        {
            ref readonly var ins = ref instrs[i];

            switch (ins.Op)
            {
                case IrOp.Nop: break;

                case IrOp.ConstI32: DefineConstI32(ins.Dest, (int)ins.Imm); break;
                case IrOp.ConstI64: DefineConstI64(ins.Dest, ins.Imm); break;
                case IrOp.ConstF64: DefineConstF64(ins.Dest, BitConverter.Int64BitsToDouble(ins.Imm)); break;

                case IrOp.Arg:
                {
                    if (ins.Dest >= 0 && vals[ins.Dest].RemainingUses > 0)
                    {
                        vals[ins.Dest].Kind = ValKind.Stack;
                        vals[ins.Dest].StackDisp = argsBaseDisp - ins.Src0 * 8;
                    }
                    break;
                }

                case IrOp.LoadLocal:
                {
                    ref readonly var lh = ref localHomes[ins.Src0];
                    if (lh.Kind == LocalHomeKind.PinnedGpr)
                    {
                        if (ins.Dest >= 0 && vals[ins.Dest].RemainingUses > 0 && CanAliasPinnedLocal(i, ins.Src0, lastUseIndex[ins.Dest]))
                        {
                            vals[ins.Dest].Kind = ValKind.FixedGpr;
                            vals[ins.Dest].Reg = lh.Reg;
                        }
                        else
                        {
                            DefineGprResult(ins.Dest, (X64Reg)lh.Reg, ins.ResultType == IrType.I64);
                        }
                    }
                    else if (lh.Kind == LocalHomeKind.PinnedXmm)
                    {
                        if (ins.Dest >= 0 && vals[ins.Dest].RemainingUses > 0 && CanAliasPinnedLocal(i, ins.Src0, lastUseIndex[ins.Dest]))
                        {
                            vals[ins.Dest].Kind = ValKind.FixedXmm;
                            vals[ins.Dest].Reg = lh.Reg;
                        }
                        else
                        {
                            DefineXmmResult(ins.Dest, (X64Xmm)lh.Reg);
                        }
                    }
                    else if (ins.ResultType == IrType.F64) { asm.MovsdLoad(FpTmp0, X64Reg.Rbp, lh.StackDisp); DefineXmmResult(ins.Dest, FpTmp0); }
                    else if (ins.ResultType == IrType.I64) { asm.MovLoad64(Tmp0, X64Reg.Rbp, lh.StackDisp); DefineGprResult(ins.Dest, Tmp0, true); }
                    else { asm.MovLoad32(Tmp0, X64Reg.Rbp, lh.StackDisp); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;
                }

                case IrOp.StoreLocal:
                {
                    ref readonly var lh = ref localHomes[ins.Src0];
                    var locType = fn.Locals[ins.Src0];
                    if (lh.Kind == LocalHomeKind.PinnedGpr)
                    {
                        LoadGprInto(ins.Src1, (X64Reg)lh.Reg, locType == IrType.I64);
                    }
                    else if (lh.Kind == LocalHomeKind.PinnedXmm)
                    {
                        LoadXmmInto(ins.Src1, (X64Xmm)lh.Reg);
                    }
                    else if (locType == IrType.F64) { LoadXmmInto(ins.Src1, FpTmp0); asm.MovsdStore(X64Reg.Rbp, lh.StackDisp, FpTmp0); }
                    else if (locType == IrType.I64) { LoadGprInto(ins.Src1, Tmp0, true); asm.MovStore64(X64Reg.Rbp, lh.StackDisp, Tmp0); }
                    else { LoadGprInto(ins.Src1, Tmp0, false); asm.MovStore32(X64Reg.Rbp, lh.StackDisp, Tmp0); }
                    break;
                }

                // --- I32 ALU (compute-in-place dest + constant folding + immediate ops) ---
                case IrOp.AddI32:
                    if (IsConstI32(ins.Src0, out int ca32) && IsConstI32(ins.Src1, out int cb32))
                    { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, unchecked(ca32 + cb32)); }
                    else if (IsConstI32(ins.Src1, out int immR))
                    { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadGprInto(ins.Src0, dst, false); FreeValueIfDead(ins.Src1); asm.AddImm32(dst, immR); CommitGprDest(ins.Dest, dst, df, false); }
                    else if (IsConstI32(ins.Src0, out int immL))
                    { var dst = PrepareGprDest(ins.Dest, i, ins.Src1, -1, out bool df); FreeValueIfDead(ins.Src0); LoadGprInto(ins.Src1, dst, false); asm.AddImm32(dst, immL); CommitGprDest(ins.Dest, dst, df, false); }
                    else
                    { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, ins.Src1, out bool df); LoadGprInto(ins.Src0, dst, false); var rhs = GetGprOrLoad(ins.Src1, Tmp1, false); asm.Add32(dst, rhs); CommitGprDest(ins.Dest, dst, df, false); }
                    break;

                case IrOp.SubI32:
                    if (IsConstI32(ins.Src0, out int sa32) && IsConstI32(ins.Src1, out int sb32))
                    { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, unchecked(sa32 - sb32)); }
                    else if (IsConstI32(ins.Src1, out int subImm))
                    { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadGprInto(ins.Src0, dst, false); FreeValueIfDead(ins.Src1); asm.SubImm32(dst, subImm); CommitGprDest(ins.Dest, dst, df, false); }
                    else
                    { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, ins.Src1, out bool df); LoadGprInto(ins.Src0, dst, false); var rhs = GetGprOrLoad(ins.Src1, Tmp1, false); asm.Sub32(dst, rhs); CommitGprDest(ins.Dest, dst, df, false); }
                    break;

                case IrOp.MulI32:
                    if (IsConstI32(ins.Src0, out int ma32) && IsConstI32(ins.Src1, out int mb32))
                    { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, unchecked(ma32 * mb32)); }
                    else
                    { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, ins.Src1, out bool df); LoadGprInto(ins.Src0, dst, false); var rhs = GetGprOrLoad(ins.Src1, Tmp1, false); asm.Imul32(dst, rhs); CommitGprDest(ins.Dest, dst, df, false); }
                    break;

                case IrOp.DivSI32:
                case IrOp.RemSI32:
                {
                    LoadGprInto(ins.Src0, Tmp0, false);
                    LoadGprInto(ins.Src1, Tmp1, false);
                    asm.Test32(Tmp1, Tmp1);
                    asm.Jcc(X64Cond.E, lblTrapDivZero);
                    int lblOk = asm.CreateLabel();
                    asm.CmpImm32(Tmp1, -1);
                    asm.Jcc(X64Cond.NE, lblOk);
                    asm.CmpImm32(Tmp0, int.MinValue);
                    asm.Jcc(X64Cond.E, lblTrapIntOverflow);
                    asm.BindLabel(lblOk);
                    asm.Cdq();
                    asm.Idiv32(Tmp1);
                    DefineGprResult(ins.Dest, ins.Op == IrOp.DivSI32 ? X64Reg.Rax : X64Reg.Rdx, false);
                    break;
                }
                case IrOp.NegI32:
                    if (IsConstI32(ins.Src0, out int na32)) { FreeValueIfDead(ins.Src0); DefineConstI32(ins.Dest, unchecked(-na32)); }
                    else { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadGprInto(ins.Src0, dst, false); asm.Neg32(dst); CommitGprDest(ins.Dest, dst, df, false); }
                    break;
                case IrOp.AndI32:
                    if (IsConstI32(ins.Src0, out int aa32) && IsConstI32(ins.Src1, out int ab32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, aa32 & ab32); }
                    else { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, ins.Src1, out bool df); LoadGprInto(ins.Src0, dst, false); var rhs = GetGprOrLoad(ins.Src1, Tmp1, false); asm.And32(dst, rhs); CommitGprDest(ins.Dest, dst, df, false); }
                    break;
                case IrOp.OrI32:
                    if (IsConstI32(ins.Src0, out int oa32) && IsConstI32(ins.Src1, out int ob32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, oa32 | ob32); }
                    else { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, ins.Src1, out bool df); LoadGprInto(ins.Src0, dst, false); var rhs = GetGprOrLoad(ins.Src1, Tmp1, false); asm.Or32(dst, rhs); CommitGprDest(ins.Dest, dst, df, false); }
                    break;
                case IrOp.XorI32:
                    if (IsConstI32(ins.Src0, out int xa32) && IsConstI32(ins.Src1, out int xb32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, xa32 ^ xb32); }
                    else { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, ins.Src1, out bool df); LoadGprInto(ins.Src0, dst, false); var rhs = GetGprOrLoad(ins.Src1, Tmp1, false); asm.Xor32(dst, rhs); CommitGprDest(ins.Dest, dst, df, false); }
                    break;
                case IrOp.ShlI32:
                    if (IsConstI32(ins.Src0, out int la32) && IsConstI32(ins.Src1, out int lb32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, la32 << (lb32 & 31)); }
                    else if (IsConstI32(ins.Src1, out int shlImm)) { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadGprInto(ins.Src0, dst, false); FreeValueIfDead(ins.Src1); asm.Shl32Imm(dst, (byte)(shlImm & 31)); CommitGprDest(ins.Dest, dst, df, false); }
                    else { LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, X64Reg.Rcx, false); asm.Shl32Cl(Tmp0); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;
                case IrOp.ShrSI32:
                    if (IsConstI32(ins.Src0, out int ra32) && IsConstI32(ins.Src1, out int rb32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, ra32 >> (rb32 & 31)); }
                    else { LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, X64Reg.Rcx, false); asm.Sar32Cl(Tmp0); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;
                case IrOp.ShrUI32:
                    if (IsConstI32(ins.Src0, out int ua32) && IsConstI32(ins.Src1, out int ub32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, (int)((uint)ua32 >> (ub32 & 31))); }
                    else if (IsConstI32(ins.Src1, out int shrImm)) { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadGprInto(ins.Src0, dst, false); FreeValueIfDead(ins.Src1); asm.Shr32Imm(dst, (byte)(shrImm & 31)); CommitGprDest(ins.Dest, dst, df, false); }
                    else { LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, X64Reg.Rcx, false); asm.Shr32Cl(Tmp0); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;

                // --- I64 ALU ---
                case IrOp.AddI64:
                    if (IsConstI64(ins.Src0, out long ca64) && IsConstI64(ins.Src1, out long cb64))
                    { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, unchecked(ca64 + cb64)); }
                    else if (IsConstI64(ins.Src1, out long a64Imm) && a64Imm >= int.MinValue && a64Imm <= int.MaxValue)
                    { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadGprInto(ins.Src0, dst, true); FreeValueIfDead(ins.Src1); asm.AddImm64(dst, (int)a64Imm); CommitGprDest(ins.Dest, dst, df, true); }
                    else if (IsConstI64(ins.Src0, out long a64ImmL) && a64ImmL >= int.MinValue && a64ImmL <= int.MaxValue)
                    { var dst = PrepareGprDest(ins.Dest, i, ins.Src1, -1, out bool df); FreeValueIfDead(ins.Src0); LoadGprInto(ins.Src1, dst, true); asm.AddImm64(dst, (int)a64ImmL); CommitGprDest(ins.Dest, dst, df, true); }
                    else
                    { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, ins.Src1, out bool df); LoadGprInto(ins.Src0, dst, true); var rhs = GetGprOrLoad(ins.Src1, Tmp1, true); asm.Add64(dst, rhs); CommitGprDest(ins.Dest, dst, df, true); }
                    break;
                case IrOp.SubI64:
                    if (IsConstI64(ins.Src0, out long sa64) && IsConstI64(ins.Src1, out long sb64))
                    { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, unchecked(sa64 - sb64)); }
                    else if (IsConstI64(ins.Src1, out long s64Imm) && s64Imm >= int.MinValue && s64Imm <= int.MaxValue)
                    { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadGprInto(ins.Src0, dst, true); FreeValueIfDead(ins.Src1); asm.SubImm64(dst, (int)s64Imm); CommitGprDest(ins.Dest, dst, df, true); }
                    else
                    { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, ins.Src1, out bool df); LoadGprInto(ins.Src0, dst, true); var rhs = GetGprOrLoad(ins.Src1, Tmp1, true); asm.Sub64(dst, rhs); CommitGprDest(ins.Dest, dst, df, true); }
                    break;
                case IrOp.MulI64:
                    if (IsConstI64(ins.Src0, out long ma64) && IsConstI64(ins.Src1, out long mb64))
                    { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, unchecked(ma64 * mb64)); }
                    else
                    { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, ins.Src1, out bool df); LoadGprInto(ins.Src0, dst, true); var rhs = GetGprOrLoad(ins.Src1, Tmp1, true); asm.Imul64(dst, rhs); CommitGprDest(ins.Dest, dst, df, true); }
                    break;
                case IrOp.DivSI64:
                case IrOp.RemSI64:
                {
                    LoadGprInto(ins.Src0, Tmp0, true);
                    LoadGprInto(ins.Src1, Tmp1, true);
                    asm.Test64(Tmp1, Tmp1);
                    asm.Jcc(X64Cond.E, lblTrapDivZero);
                    int lblOk = asm.CreateLabel();
                    asm.CmpImm64(Tmp1, -1);
                    asm.Jcc(X64Cond.NE, lblOk);
                    asm.MovImm64(Tmp3, long.MinValue);
                    asm.Cmp64(Tmp0, Tmp3);
                    asm.Jcc(X64Cond.E, lblTrapIntOverflow);
                    asm.BindLabel(lblOk);
                    asm.Cqo();
                    asm.Idiv64(Tmp1);
                    DefineGprResult(ins.Dest, ins.Op == IrOp.DivSI64 ? X64Reg.Rax : X64Reg.Rdx, true);
                    break;
                }
                case IrOp.NegI64:
                    if (IsConstI64(ins.Src0, out long na64)) { FreeValueIfDead(ins.Src0); DefineConstI64(ins.Dest, unchecked(-na64)); }
                    else { LoadGprInto(ins.Src0, Tmp0, true); asm.Neg64(Tmp0); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.AndI64:
                    if (IsConstI64(ins.Src0, out long aa64) && IsConstI64(ins.Src1, out long ab64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, aa64 & ab64); }
                    else { LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true); asm.And64(Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.OrI64:
                    if (IsConstI64(ins.Src0, out long oa64) && IsConstI64(ins.Src1, out long ob64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, oa64 | ob64); }
                    else { LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true); asm.Or64(Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.XorI64:
                    if (IsConstI64(ins.Src0, out long xa64) && IsConstI64(ins.Src1, out long xb64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, xa64 ^ xb64); }
                    else { LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true); asm.Xor64(Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.ShlI64:
                    if (IsConstI64(ins.Src0, out long la64) && IsConstI64(ins.Src1, out long lb64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, la64 << ((int)lb64 & 63)); }
                    else if (IsConstI64(ins.Src1, out long s64l)) { LoadGprInto(ins.Src0, Tmp0, true); FreeValueIfDead(ins.Src1); asm.Shl64Imm(Tmp0, (byte)((int)s64l & 63)); DefineGprResult(ins.Dest, Tmp0, true); }
                    else { LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, X64Reg.Rcx, true); asm.Shl64Cl(Tmp0); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.ShrSI64:
                    if (IsConstI64(ins.Src0, out long ra64) && IsConstI64(ins.Src1, out long rb64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, ra64 >> ((int)rb64 & 63)); }
                    else { LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, X64Reg.Rcx, true); asm.Sar64Cl(Tmp0); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.ShrUI64:
                    if (IsConstI64(ins.Src0, out long ua64) && IsConstI64(ins.Src1, out long ub64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, (long)((ulong)ua64 >> ((int)ub64 & 63))); }
                    else if (IsConstI64(ins.Src1, out long s64u)) { LoadGprInto(ins.Src0, Tmp0, true); FreeValueIfDead(ins.Src1); asm.Shr64Imm(Tmp0, (byte)((int)s64u & 63)); DefineGprResult(ins.Dest, Tmp0, true); }
                    else { LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, X64Reg.Rcx, true); asm.Shr64Cl(Tmp0); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;

                // --- F64 ALU (with constant folding) ---
                case IrOp.AddF64:
                    if (IsConstF64(ins.Src0, out double fa0) && IsConstF64(ins.Src1, out double fb0)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstF64(ins.Dest, fa0 + fb0); }
                    else { LoadXmmInto(ins.Src0, FpTmp0); LoadXmmInto(ins.Src1, FpTmp1); asm.Addsd(FpTmp0, FpTmp1); DefineXmmResult(ins.Dest, FpTmp0); }
                    break;
                case IrOp.SubF64:
                    if (IsConstF64(ins.Src0, out double fa1) && IsConstF64(ins.Src1, out double fb1)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstF64(ins.Dest, fa1 - fb1); }
                    else { LoadXmmInto(ins.Src0, FpTmp0); LoadXmmInto(ins.Src1, FpTmp1); asm.Subsd(FpTmp0, FpTmp1); DefineXmmResult(ins.Dest, FpTmp0); }
                    break;
                case IrOp.MulF64:
                    if (IsConstF64(ins.Src0, out double fa2) && IsConstF64(ins.Src1, out double fb2)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstF64(ins.Dest, fa2 * fb2); }
                    else { LoadXmmInto(ins.Src0, FpTmp0); LoadXmmInto(ins.Src1, FpTmp1); asm.Mulsd(FpTmp0, FpTmp1); DefineXmmResult(ins.Dest, FpTmp0); }
                    break;
                case IrOp.DivF64:
                    if (IsConstF64(ins.Src0, out double fa3) && IsConstF64(ins.Src1, out double fb3)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstF64(ins.Dest, fa3 / fb3); }
                    else { LoadXmmInto(ins.Src0, FpTmp0); LoadXmmInto(ins.Src1, FpTmp1); asm.Divsd(FpTmp0, FpTmp1); DefineXmmResult(ins.Dest, FpTmp0); }
                    break;
                case IrOp.NegF64:
                    LoadXmmInto(ins.Src0, FpTmp0);
                    asm.MovqGprFromXmm(Tmp0, FpTmp0);
                    asm.MovImm64(Tmp1, unchecked((long)0x8000_0000_0000_0000));
                    asm.Xor64(Tmp0, Tmp1);
                    asm.MovqXmmFromGpr(FpTmp0, Tmp0);
                    DefineXmmResult(ins.Dest, FpTmp0);
                    break;
                case IrOp.AbsF64:
                    LoadXmmInto(ins.Src0, FpTmp0);
                    asm.MovqGprFromXmm(Tmp0, FpTmp0);
                    asm.MovImm64(Tmp1, 0x7FFF_FFFF_FFFF_FFFF);
                    asm.And64(Tmp0, Tmp1);
                    asm.MovqXmmFromGpr(FpTmp0, Tmp0);
                    DefineXmmResult(ins.Dest, FpTmp0);
                    break;
                case IrOp.SqrtF64:
                    LoadXmmInto(ins.Src0, FpTmp0);
                    asm.Sqrtsd(FpTmp0, FpTmp0);
                    DefineXmmResult(ins.Dest, FpTmp0);
                    break;
                case IrOp.FloorF64:
                    if (hasSse41) { LoadXmmInto(ins.Src0, FpTmp0); asm.Roundsd(FpTmp0, FpTmp0, 1); DefineXmmResult(ins.Dest, FpTmp0); }
                    else
                    {
                        LoadXmmInto(ins.Src0, FpTmp0); SpillAllLiveRegs();
                        asm.MovqGprFromXmm(Tmp0, FpTmp0); asm.Xor32(Tmp1, Tmp1); asm.Xor32(Tmp2, Tmp2);
                        EmitCallBuiltInHelper(BuiltInHelperIndex.FloorF64);
                        asm.MovqXmmFromGpr(FpTmp0, X64Reg.Rax); DefineXmmResult(ins.Dest, FpTmp0);
                    }
                    break;
                case IrOp.CeilF64:
                    if (hasSse41) { LoadXmmInto(ins.Src0, FpTmp0); asm.Roundsd(FpTmp0, FpTmp0, 2); DefineXmmResult(ins.Dest, FpTmp0); }
                    else
                    {
                        LoadXmmInto(ins.Src0, FpTmp0); SpillAllLiveRegs();
                        asm.MovqGprFromXmm(Tmp0, FpTmp0); asm.Xor32(Tmp1, Tmp1); asm.Xor32(Tmp2, Tmp2);
                        EmitCallBuiltInHelper(BuiltInHelperIndex.CeilF64);
                        asm.MovqXmmFromGpr(FpTmp0, X64Reg.Rax); DefineXmmResult(ins.Dest, FpTmp0);
                    }
                    break;
                case IrOp.MinF64:
                    LoadXmmInto(ins.Src0, FpTmp0); LoadXmmInto(ins.Src1, FpTmp1); asm.Minsd(FpTmp0, FpTmp1); DefineXmmResult(ins.Dest, FpTmp0);
                    break;
                case IrOp.MaxF64:
                    LoadXmmInto(ins.Src0, FpTmp0); LoadXmmInto(ins.Src1, FpTmp1); asm.Maxsd(FpTmp0, FpTmp1); DefineXmmResult(ins.Dest, FpTmp0);
                    break;
                case IrOp.SinF64: case IrOp.CosF64: case IrOp.TanF64:
                case IrOp.AsinF64: case IrOp.AcosF64: case IrOp.AtanF64:
                case IrOp.SinhF64: case IrOp.CoshF64: case IrOp.TanhF64:
                case IrOp.ExpF64: case IrOp.LogF64: case IrOp.Log10F64: case IrOp.Log2F64:
                    LoadXmmInto(ins.Src0, X64Xmm.Xmm0);
                    SpillAllLiveRegs();
                    asm.MovImm64(Tmp0, NativeMathTable.GetFunctionPointer(ins.Op));
                    asm.CallReg(Tmp0);
                    DefineXmmResult(ins.Dest, X64Xmm.Xmm0);
                    break;
                case IrOp.PowF64:
                case IrOp.Atan2F64:
                    LoadXmmInto(ins.Src0, X64Xmm.Xmm0);
                    LoadXmmInto(ins.Src1, X64Xmm.Xmm1);
                    SpillAllLiveRegs();
                    asm.MovImm64(Tmp0, NativeMathTable.GetFunctionPointer(ins.Op));
                    asm.CallReg(Tmp0);
                    DefineXmmResult(ins.Dest, X64Xmm.Xmm0);
                    break;

                // --- Conversions & Bitcasts ---
                case IrOp.I32ToI64:        LoadGprInto(ins.Src0, Tmp0, false); asm.Movsxd(Tmp0, Tmp0); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.I32ToI64U:       LoadGprInto(ins.Src0, Tmp0, false); asm.Mov32(Tmp0, Tmp0); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.I64ToI32:        LoadGprInto(ins.Src0, Tmp0, true); asm.Mov32(Tmp0, Tmp0); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.I32ToF64:        LoadGprInto(ins.Src0, Tmp0, false); asm.Cvtsi2sd32(FpTmp0, Tmp0); DefineXmmResult(ins.Dest, FpTmp0); break;
                case IrOp.I64ToF64:        LoadGprInto(ins.Src0, Tmp0, true); asm.Cvtsi2sd64(FpTmp0, Tmp0); DefineXmmResult(ins.Dest, FpTmp0); break;
                case IrOp.F64ToI32:        LoadXmmInto(ins.Src0, FpTmp0); asm.Cvttsd2si32(Tmp0, FpTmp0); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.F64ToI64:        LoadXmmInto(ins.Src0, FpTmp0); asm.Cvttsd2si64(Tmp0, FpTmp0); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.BitCastI64ToF64: LoadGprInto(ins.Src0, Tmp0, true); asm.MovqXmmFromGpr(FpTmp0, Tmp0); DefineXmmResult(ins.Dest, FpTmp0); break;
                case IrOp.BitCastF64ToI64: LoadXmmInto(ins.Src0, FpTmp0); asm.MovqGprFromXmm(Tmp0, FpTmp0); DefineGprResult(ins.Dest, Tmp0, true); break;

                // --- Comparisons (with fused Compare-and-Branch + Immediate Compare!) ---
                case IrOp.EqI32: case IrOp.NeI32: case IrOp.LtSI32: case IrOp.LeSI32:
                case IrOp.GtSI32: case IrOp.GeSI32: case IrOp.LtUI32: case IrOp.GtUI32:
                {
                    var cond = ins.Op switch
                    {
                        IrOp.EqI32 => X64Cond.E, IrOp.NeI32 => X64Cond.NE,
                        IrOp.LtSI32 => X64Cond.L, IrOp.LeSI32 => X64Cond.LE,
                        IrOp.GtSI32 => X64Cond.G, IrOp.GeSI32 => X64Cond.GE,
                        IrOp.LtUI32 => X64Cond.B, _ => X64Cond.A,
                    };

                    bool fused = i + 1 < instrs.Length
                        && instrs[i + 1].Op is IrOp.BranchIfTrue or IrOp.BranchIfFalse
                        && instrs[i + 1].Src0 == ins.Dest
                        && vals[ins.Dest].RemainingUses == 1;

                    if (IsConstI32(ins.Src1, out int cmpImm))
                    {
                        var lhs = GetGprOrLoad(ins.Src0, Tmp0, false);
                        FreeValueIfDead(ins.Src1);
                        if (fused) SpillAllLiveRegs();
                        asm.CmpImm32(lhs, cmpImm);
                    }
                    else
                    {
                        var lhs = GetGprOrLoad(ins.Src0, Tmp0, false);
                        var rhs = GetGprOrLoad(ins.Src1, Tmp1, false);
                        if (fused) SpillAllLiveRegs();
                        asm.Cmp32(lhs, rhs);
                    }

                    if (fused)
                    {
                        ref readonly var br = ref instrs[++i];
                        vals[ins.Dest].RemainingUses = 0;
                        asm.Jcc(br.Op == IrOp.BranchIfTrue ? cond : InvertCond(cond), irLabels[br.Src1]);
                    }
                    else
                    {
                        asm.Setcc(cond, Tmp0);
                        asm.Movzx8To32(Tmp0, Tmp0);
                        DefineGprResult(ins.Dest, Tmp0, false);
                    }
                    break;
                }

                case IrOp.EqI64: case IrOp.NeI64: case IrOp.LtSI64: case IrOp.LeSI64:
                case IrOp.GtSI64: case IrOp.GeSI64:
                {
                    var cond = ins.Op switch
                    {
                        IrOp.EqI64 => X64Cond.E, IrOp.NeI64 => X64Cond.NE,
                        IrOp.LtSI64 => X64Cond.L, IrOp.LeSI64 => X64Cond.LE,
                        IrOp.GtSI64 => X64Cond.G, _ => X64Cond.GE,
                    };

                    bool fused = i + 1 < instrs.Length
                        && instrs[i + 1].Op is IrOp.BranchIfTrue or IrOp.BranchIfFalse
                        && instrs[i + 1].Src0 == ins.Dest
                        && vals[ins.Dest].RemainingUses == 1;

                    if (IsConstI64(ins.Src1, out long cmpImm64) && cmpImm64 >= int.MinValue && cmpImm64 <= int.MaxValue)
                    {
                        var lhs = GetGprOrLoad(ins.Src0, Tmp0, true);
                        FreeValueIfDead(ins.Src1);
                        if (fused) SpillAllLiveRegs();
                        asm.CmpImm64(lhs, (int)cmpImm64);
                    }
                    else
                    {
                        var lhs = GetGprOrLoad(ins.Src0, Tmp0, true);
                        var rhs = GetGprOrLoad(ins.Src1, Tmp1, true);
                        if (fused) SpillAllLiveRegs();
                        asm.Cmp64(lhs, rhs);
                    }

                    if (fused)
                    {
                        ref readonly var br = ref instrs[++i];
                        vals[ins.Dest].RemainingUses = 0;
                        asm.Jcc(br.Op == IrOp.BranchIfTrue ? cond : InvertCond(cond), irLabels[br.Src1]);
                    }
                    else
                    {
                        asm.Setcc(cond, Tmp0);
                        asm.Movzx8To32(Tmp0, Tmp0);
                        DefineGprResult(ins.Dest, Tmp0, false);
                    }
                    break;
                }

                case IrOp.EqF64:
                    LoadXmmInto(ins.Src0, FpTmp0); LoadXmmInto(ins.Src1, FpTmp1);
                    asm.Ucomisd(FpTmp0, FpTmp1);
                    asm.Setcc(X64Cond.E, Tmp0); asm.Setcc(X64Cond.NP, Tmp1); asm.And32(Tmp0, Tmp1); asm.Movzx8To32(Tmp0, Tmp0);
                    DefineGprResult(ins.Dest, Tmp0, false);
                    break;
                case IrOp.NeF64:
                    LoadXmmInto(ins.Src0, FpTmp0); LoadXmmInto(ins.Src1, FpTmp1);
                    asm.Ucomisd(FpTmp0, FpTmp1);
                    asm.Setcc(X64Cond.NE, Tmp0); asm.Setcc(X64Cond.P, Tmp1); asm.Or32(Tmp0, Tmp1); asm.Movzx8To32(Tmp0, Tmp0);
                    DefineGprResult(ins.Dest, Tmp0, false);
                    break;
                case IrOp.GtF64:
                    LoadXmmInto(ins.Src0, FpTmp0); LoadXmmInto(ins.Src1, FpTmp1);
                    asm.Ucomisd(FpTmp0, FpTmp1); asm.Setcc(X64Cond.A, Tmp0); asm.Movzx8To32(Tmp0, Tmp0);
                    DefineGprResult(ins.Dest, Tmp0, false);
                    break;
                case IrOp.GeF64:
                    LoadXmmInto(ins.Src0, FpTmp0); LoadXmmInto(ins.Src1, FpTmp1);
                    asm.Ucomisd(FpTmp0, FpTmp1); asm.Setcc(X64Cond.AE, Tmp0); asm.Movzx8To32(Tmp0, Tmp0);
                    DefineGprResult(ins.Dest, Tmp0, false);
                    break;
                case IrOp.LtF64:
                    LoadXmmInto(ins.Src0, FpTmp0); LoadXmmInto(ins.Src1, FpTmp1);
                    asm.Ucomisd(FpTmp1, FpTmp0); asm.Setcc(X64Cond.A, Tmp0); asm.Movzx8To32(Tmp0, Tmp0);
                    DefineGprResult(ins.Dest, Tmp0, false);
                    break;
                case IrOp.LeF64:
                    LoadXmmInto(ins.Src0, FpTmp0); LoadXmmInto(ins.Src1, FpTmp1);
                    asm.Ucomisd(FpTmp1, FpTmp0); asm.Setcc(X64Cond.AE, Tmp0); asm.Movzx8To32(Tmp0, Tmp0);
                    DefineGprResult(ins.Dest, Tmp0, false);
                    break;

                // --- Bounds-Checked Buffers ---
                case IrOp.BufLen:
                {
                    asm.MovLoad32(Tmp0, RegCtx, NativeExecContext.OffsetBufferCount);
                    asm.CmpImm32(Tmp0, ins.Aux);
                    asm.Jcc(X64Cond.BE, lblTrapInvalidBuf);
                    long descOff64 = (long)ins.Aux * NativeBufferDescriptor.StructSize;
                    if (descOff64 + NativeBufferDescriptor.OffsetByteLength <= int.MaxValue)
                    {
                        asm.MovLoad32(Tmp0, RegBuffers, (int)descOff64 + NativeBufferDescriptor.OffsetByteLength);
                    }
                    else
                    {
                        asm.MovImm64(Tmp4, descOff64);
                        asm.Add64(Tmp4, RegBuffers);
                        asm.MovLoad32(Tmp0, Tmp4, NativeBufferDescriptor.OffsetByteLength);
                    }
                    DefineGprResult(ins.Dest, Tmp0, false);
                    break;
                }
                case IrOp.BufLoadU8:  EmitCheckedBufferAddress(ins.Aux, ins.Src0, 1, false); asm.MovLoadU8(Tmp0, Tmp3, 0); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.BufLoadU16: EmitCheckedBufferAddress(ins.Aux, ins.Src0, 2, false); asm.MovLoadU16(Tmp0, Tmp3, 0); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.BufLoadI32: EmitCheckedBufferAddress(ins.Aux, ins.Src0, 4, false); asm.MovLoad32(Tmp0, Tmp3, 0); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.BufLoadI64: EmitCheckedBufferAddress(ins.Aux, ins.Src0, 8, false); asm.MovLoad64(Tmp0, Tmp3, 0); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.BufLoadF64: EmitCheckedBufferAddress(ins.Aux, ins.Src0, 8, false); asm.MovsdLoad(FpTmp0, Tmp3, 0); DefineXmmResult(ins.Dest, FpTmp0); break;

                case IrOp.BufStoreU8:  EmitCheckedBufferAddress(ins.Aux, ins.Src0, 1, true); LoadGprInto(ins.Src1, Tmp0, false); asm.MovStore8(Tmp3, 0, Tmp0); break;
                case IrOp.BufStoreU16: EmitCheckedBufferAddress(ins.Aux, ins.Src0, 2, true); LoadGprInto(ins.Src1, Tmp0, false); asm.MovStore16(Tmp3, 0, Tmp0); break;
                case IrOp.BufStoreI32: EmitCheckedBufferAddress(ins.Aux, ins.Src0, 4, true); LoadGprInto(ins.Src1, Tmp0, false); asm.MovStore32(Tmp3, 0, Tmp0); break;
                case IrOp.BufStoreI64: EmitCheckedBufferAddress(ins.Aux, ins.Src0, 8, true); LoadGprInto(ins.Src1, Tmp0, true); asm.MovStore64(Tmp3, 0, Tmp0); break;
                case IrOp.BufStoreF64: EmitCheckedBufferAddress(ins.Aux, ins.Src0, 8, true); LoadXmmInto(ins.Src1, FpTmp0); asm.MovsdStore(Tmp3, 0, FpTmp0); break;

                // --- Hoisted Bounds-Checked Buffer Windows (zero per-access bounds check!) ---
                case IrOp.CheckBufWindow:
                    EmitCheckedBufferAddress(ins.Aux, ins.Src0, (int)ins.Imm, ins.Src1 != 0);
                    DefineGprResult(ins.Dest, Tmp3, true);
                    break;
                case IrOp.WindowLoadU8:
                {
                    X64Reg baseReg = LoadWindowBase(ins.Src0);
                    asm.MovLoadU8(Tmp0, baseReg, (int)ins.Imm);
                    DefineGprResult(ins.Dest, Tmp0, false);
                    break;
                }
                case IrOp.WindowLoadU16:
                {
                    X64Reg baseReg = LoadWindowBase(ins.Src0);
                    asm.MovLoadU16(Tmp0, baseReg, (int)ins.Imm);
                    DefineGprResult(ins.Dest, Tmp0, false);
                    break;
                }
                case IrOp.WindowLoadI32:
                {
                    X64Reg baseReg = LoadWindowBase(ins.Src0);
                    asm.MovLoad32(Tmp0, baseReg, (int)ins.Imm);
                    DefineGprResult(ins.Dest, Tmp0, false);
                    break;
                }
                case IrOp.WindowLoadI64:
                {
                    X64Reg baseReg = LoadWindowBase(ins.Src0);
                    asm.MovLoad64(Tmp0, baseReg, (int)ins.Imm);
                    DefineGprResult(ins.Dest, Tmp0, true);
                    break;
                }
                case IrOp.WindowLoadF64:
                {
                    X64Reg baseReg = LoadWindowBase(ins.Src0);
                    asm.MovsdLoad(FpTmp0, baseReg, (int)ins.Imm);
                    DefineXmmResult(ins.Dest, FpTmp0);
                    break;
                }
                case IrOp.WindowStoreU8:
                {
                    LoadGprInto(ins.Src1, Tmp0, false);
                    X64Reg baseReg = LoadWindowBase(ins.Src0);
                    asm.MovStore8(baseReg, (int)ins.Imm, Tmp0);
                    break;
                }
                case IrOp.WindowStoreU16:
                {
                    LoadGprInto(ins.Src1, Tmp0, false);
                    X64Reg baseReg = LoadWindowBase(ins.Src0);
                    asm.MovStore16(baseReg, (int)ins.Imm, Tmp0);
                    break;
                }
                case IrOp.WindowStoreI32:
                {
                    LoadGprInto(ins.Src1, Tmp0, false);
                    X64Reg baseReg = LoadWindowBase(ins.Src0);
                    asm.MovStore32(baseReg, (int)ins.Imm, Tmp0);
                    break;
                }
                case IrOp.WindowStoreI64:
                {
                    LoadGprInto(ins.Src1, Tmp0, true);
                    X64Reg baseReg = LoadWindowBase(ins.Src0);
                    asm.MovStore64(baseReg, (int)ins.Imm, Tmp0);
                    break;
                }
                case IrOp.WindowStoreF64:
                {
                    LoadXmmInto(ins.Src1, FpTmp0);
                    X64Reg baseReg = LoadWindowBase(ins.Src0);
                    asm.MovsdStore(baseReg, (int)ins.Imm, FpTmp0);
                    break;
                }

                // --- Read-Only Constant Data ---
                case IrOp.DataLen:     asm.MovImm32(Tmp0, module.ConstData[ins.Aux].Length); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.DataLoadU8:  EmitCheckedDataAddress(ins.Aux, ins.Src0, 1); asm.MovLoadU8(Tmp0, Tmp3, 0); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.DataLoadU16: EmitCheckedDataAddress(ins.Aux, ins.Src0, 2); asm.MovLoadU16(Tmp0, Tmp3, 0); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.DataLoadI64: EmitCheckedDataAddress(ins.Aux, ins.Src0, 8); asm.MovLoad64(Tmp0, Tmp3, 0); DefineGprResult(ins.Dest, Tmp0, true); break;

                // --- High-Level Scan Intrinsics (slab-resident native SIMD stubs!) ---
                case IrOp.MatchBytes:
                {
                    LoadGprInto(ins.Src0, Tmp3, false);
                    LoadGprInto(ins.Src1, Tmp1, false);
                    LoadGprInto(ins.Src2, Tmp2, false);
                    SpillAllLiveRegs();
                    asm.Mov32(Tmp3, Tmp3);
                    asm.Shl64Imm(Tmp1, 32);
                    asm.Or64(Tmp1, Tmp3);
                    asm.MovImm64(Tmp0, ins.Imm);
                    EmitCallBuiltInHelper(BuiltInHelperIndex.MatchBytes);
                    DefineGprResult(ins.Dest, X64Reg.Rax, false);
                    break;
                }
                case IrOp.CopyDataToBuf:
                {
                    LoadGprInto(ins.Src0, Tmp3, false);
                    LoadGprInto(ins.Src1, Tmp1, false);
                    LoadGprInto(ins.Src2, Tmp2, false);
                    SpillAllLiveRegs();
                    asm.Mov32(Tmp3, Tmp3);
                    asm.Shl64Imm(Tmp1, 32);
                    asm.Or64(Tmp1, Tmp3);
                    asm.MovImm64(Tmp0, ins.Imm);
                    EmitCallBuiltInHelper(BuiltInHelperIndex.CopyDataToBuf);
                    break;
                }
                case IrOp.FindCharU16:
                case IrOp.FindByteU8:
                {
                    LoadGprInto(ins.Src0, Tmp1, false);
                    LoadGprInto(ins.Src1, Tmp2, false);
                    SpillAllLiveRegs();
                    asm.MovImm32(Tmp0, ins.Aux);
                    EmitCallBuiltInHelper(ins.Op == IrOp.FindCharU16 ? BuiltInHelperIndex.FindCharU16 : BuiltInHelperIndex.FindByteU8);
                    DefineGprResult(ins.Dest, X64Reg.Rax, false);
                    break;
                }
                case IrOp.FindCharRangeU16:
                case IrOp.SkipCharRangeU16:
                {
                    LoadGprInto(ins.Src0, Tmp1, false);
                    LoadGprInto(ins.Src1, Tmp3, false);
                    LoadGprInto(ins.Src2, Tmp2, false);
                    SpillAllLiveRegs();
                    asm.MovImm32(Tmp0, 0xFFFF);
                    asm.And32(Tmp3, Tmp0);
                    asm.And32(Tmp2, Tmp0);
                    asm.Shl64Imm(Tmp2, 16);
                    asm.Or64(Tmp2, Tmp3);
                    asm.MovImm32(Tmp0, ins.Aux);
                    EmitCallBuiltInHelper(ins.Op == IrOp.FindCharRangeU16 ? BuiltInHelperIndex.FindCharRangeU16 : BuiltInHelperIndex.SkipCharRangeU16);
                    DefineGprResult(ins.Dest, X64Reg.Rax, false);
                    break;
                }
                case IrOp.FindCharBitmapU16:
                case IrOp.SkipCharBitmapU16:
                {
                    LoadGprInto(ins.Src0, Tmp1, false);
                    SpillAllLiveRegs();
                    asm.MovImm32(Tmp0, ins.Aux);
                    asm.MovImm32(Tmp2, (int)ins.Imm);
                    EmitCallBuiltInHelper(ins.Op == IrOp.FindCharBitmapU16 ? BuiltInHelperIndex.FindCharBitmapU16 : BuiltInHelperIndex.SkipCharBitmapU16);
                    DefineGprResult(ins.Dest, X64Reg.Rax, false);
                    break;
                }

                // --- Control Flow ---
                case IrOp.Label:         SpillAllLiveRegs(); asm.BindLabel(irLabels[ins.Src0]); break;
                case IrOp.Jump:
                    SpillAllLiveRegs();
                    if (!(i + 1 < instrs.Length && instrs[i + 1].Op == IrOp.Label && instrs[i + 1].Src0 == ins.Src0))
                        asm.Jmp(irLabels[ins.Src0]);
                    break;
                case IrOp.BranchIfTrue:  LoadGprInto(ins.Src0, Tmp0, false); SpillAllLiveRegs(); asm.Test32(Tmp0, Tmp0); asm.Jcc(X64Cond.NE, irLabels[ins.Src1]); break;
                case IrOp.BranchIfFalse: LoadGprInto(ins.Src0, Tmp0, false); SpillAllLiveRegs(); asm.Test32(Tmp0, Tmp0); asm.Jcc(X64Cond.E, irLabels[ins.Src1]); break;

                case IrOp.Switch:
                {
                    var tbl = fn.SwitchTables[ins.Aux];
                    LoadGprInto(ins.Src0, Tmp0, false);
                    SpillAllLiveRegs();
                    asm.CmpImm32(Tmp0, tbl.TargetLabels.Length);
                    asm.Jcc(X64Cond.AE, irLabels[tbl.DefaultLabel]);
                    int tableLabel = asm.CreateLabel();
                    pendingSwitchTables.Add((tableLabel, tbl.TargetLabels));
                    asm.Mov32(Tmp0, Tmp0);
                    asm.LeaRipLabel(Tmp3, tableLabel);
                    asm.MovLoadS32Sib(Tmp4, Tmp3, Tmp0, scaleShift: 2);
                    asm.Add64(Tmp3, Tmp4);
                    asm.JmpReg(Tmp3);
                    break;
                }

                case IrOp.CheckFuel:
                    asm.SubMem64Imm(RegCtx, NativeExecContext.OffsetFuel, (int)ins.Imm);
                    asm.Jcc(X64Cond.LE, lblTrapFuel);
                    break;

                case IrOp.Trap:
                    asm.MovStoreMemImm32(RegCtx, NativeExecContext.OffsetTrapCode, (int)ins.Imm);
                    asm.Xor32(X64Reg.Rax, X64Reg.Rax);
                    if (i != instrs.Length - 1)
                        asm.Jmp(lblEpilogueDec);
                    break;

                case IrOp.Return:
                    if (ins.Src0 >= 0)
                    {
                        if (fn.Signature.ReturnType == IrType.F64) { LoadXmmInto(ins.Src0, FpTmp0); asm.MovqGprFromXmm(X64Reg.Rax, FpTmp0); }
                        else if (fn.Signature.ReturnType == IrType.I64) { LoadGprInto(ins.Src0, X64Reg.Rax, true); }
                        else { LoadGprInto(ins.Src0, X64Reg.Rax, false); asm.Movsxd(X64Reg.Rax, X64Reg.Rax); }
                    }
                    else asm.Xor32(X64Reg.Rax, X64Reg.Rax);
                    if (i != instrs.Length - 1)
                        asm.Jmp(lblEpilogueDec);
                    break;

                // --- Calls ---
                case IrOp.CallLocal:
                {
                    var argIds = fn.CallArgs[ins.Src0].ArgValueIds;
                    for (int a = 0; a < argIds.Length; a++)
                    {
                        int argVal = argIds[a];
                        if (fn.ValueTypes[argVal] == IrType.F64) { LoadXmmInto(argVal, FpTmp0); asm.MovsdStore(X64Reg.Rsp, 32 + a * 8, FpTmp0); }
                        else if (fn.ValueTypes[argVal] == IrType.I64) { LoadGprInto(argVal, Tmp0, true); asm.MovStore64(X64Reg.Rsp, 32 + a * 8, Tmp0); }
                        else { LoadGprInto(argVal, Tmp0, false); asm.Movsxd(Tmp0, Tmp0); asm.MovStore64(X64Reg.Rsp, 32 + a * 8, Tmp0); }
                    }
                    SpillAllLiveRegs();

                    if (isWindows)
                    {
                        asm.Mov64(X64Reg.Rcx, RegCtx);
                        if (argIds.Length > 0) asm.MovLoad64(X64Reg.Rdx, X64Reg.Rsp, 32); else asm.Xor32(X64Reg.Rdx, X64Reg.Rdx);
                        if (argIds.Length > 1) asm.MovLoad64(X64Reg.R8, X64Reg.Rsp, 40);  else asm.Xor32(X64Reg.R8, X64Reg.R8);
                        if (argIds.Length > 2) asm.MovLoad64(X64Reg.R9, X64Reg.Rsp, 48);  else asm.Xor32(X64Reg.R9, X64Reg.R9);
                        if (argIds.Length > 3) { asm.MovLoad64(Tmp0, X64Reg.Rsp, 56); asm.MovStore64(X64Reg.Rsp, 32, Tmp0); }
                    }
                    else
                    {
                        asm.Mov64(X64Reg.Rdi, RegCtx);
                        if (argIds.Length > 0) asm.MovLoad64(X64Reg.Rsi, X64Reg.Rsp, 32); else asm.Xor32(X64Reg.Rsi, X64Reg.Rsi);
                        if (argIds.Length > 1) asm.MovLoad64(X64Reg.Rdx, X64Reg.Rsp, 40); else asm.Xor32(X64Reg.Rdx, X64Reg.Rdx);
                        if (argIds.Length > 2) asm.MovLoad64(X64Reg.Rcx, X64Reg.Rsp, 48); else asm.Xor32(X64Reg.Rcx, X64Reg.Rcx);
                        if (argIds.Length > 3) asm.MovLoad64(X64Reg.R8, X64Reg.Rsp, 56);  else asm.Xor32(X64Reg.R8, X64Reg.R8);
                    }

                    asm.MovLoad64(Tmp3, RegCtx, NativeExecContext.OffsetLocalFunctions);
                    long fnOff64 = (long)ins.Aux * 8;
                    if (fnOff64 <= int.MaxValue)
                    {
                        asm.CallMem(Tmp3, (int)fnOff64);
                    }
                    else
                    {
                        asm.MovImm64(Tmp4, fnOff64);
                        asm.Add64(Tmp3, Tmp4);
                        asm.CallMem(Tmp3, 0);
                    }
                    asm.CmpMem32Imm(RegCtx, NativeExecContext.OffsetTrapCode, 0);
                    asm.Jcc(X64Cond.NE, lblEpilogueDec);

                    if (ins.Dest >= 0)
                    {
                        if (ins.ResultType == IrType.F64) { asm.MovqXmmFromGpr(FpTmp0, X64Reg.Rax); DefineXmmResult(ins.Dest, FpTmp0); }
                        else DefineGprResult(ins.Dest, X64Reg.Rax, ins.ResultType == IrType.I64);
                    }
                    break;
                }

                case IrOp.CallHelper:
                {
                    var argIds = fn.CallArgs[ins.Src0].ArgValueIds;
                    for (int a = 0; a < argIds.Length; a++)
                    {
                        int argVal = argIds[a];
                        if (fn.ValueTypes[argVal] == IrType.F64) { LoadXmmInto(argVal, FpTmp0); asm.MovsdStore(X64Reg.Rsp, 32 + a * 8, FpTmp0); }
                        else if (fn.ValueTypes[argVal] == IrType.I64) { LoadGprInto(argVal, Tmp0, true); asm.MovStore64(X64Reg.Rsp, 32 + a * 8, Tmp0); }
                        else { LoadGprInto(argVal, Tmp0, false); asm.Movsxd(Tmp0, Tmp0); asm.MovStore64(X64Reg.Rsp, 32 + a * 8, Tmp0); }
                    }
                    SpillAllLiveRegs();

                    asm.MovImm32(Tmp0, ins.Aux);
                    asm.Lea(Tmp1, X64Reg.Rsp, 32);
                    asm.MovImm32(Tmp2, argIds.Length);
                    EmitCallBuiltInHelper(BuiltInHelperIndex.DispatchUserHelper);

                    if (ins.Dest >= 0)
                    {
                        if (ins.ResultType == IrType.F64) { asm.MovqXmmFromGpr(FpTmp0, X64Reg.Rax); DefineXmmResult(ins.Dest, FpTmp0); }
                        else DefineGprResult(ins.Dest, X64Reg.Rax, ins.ResultType == IrType.I64);
                    }
                    break;
                }

                default:
                    throw new NotSupportedException($"Opcode {ins.Op} not supported in X64BaselineCompiler.");
            }
        }

        // --- Epilogue ---
        asm.BindLabel(lblEpilogueDec);
        if (needsRecursionGuard)
            asm.AddMem32Imm(RegCtx, NativeExecContext.OffsetRecursionDepth, -1);

        asm.BindLabel(lblEpilogueNoDec);
        asm.Lea(X64Reg.Rsp, X64Reg.Rbp, -savedRegsBytes);
        if (isWindows)
        {
            asm.Pop(X64Reg.Rdi);
            asm.Pop(X64Reg.Rsi);
        }
        asm.Pop(X64Reg.R15);
        asm.Pop(X64Reg.R14);
        asm.Pop(X64Reg.R13);
        asm.Pop(X64Reg.R12);
        asm.Pop(X64Reg.Rbx);
        asm.Pop(X64Reg.Rbp);
        asm.Ret();

        // --- Trap Stubs (emit only stubs actually referenced by this function) ---
        void EmitTrapStub(int lbl, TrapKind kind, bool decDepth)
        {
            if (!asm.IsLabelReferenced(lbl)) return;
            asm.BindLabel(lbl);
            asm.MovStoreMemImm32(RegCtx, NativeExecContext.OffsetTrapCode, (int)kind);
            asm.Xor32(X64Reg.Rax, X64Reg.Rax);
            asm.Jmp(decDepth ? lblEpilogueDec : lblEpilogueNoDec);
        }

        EmitTrapStub(lblTrapStackOverflow, TrapKind.StackOverflow, false);
        EmitTrapStub(lblTrapDivZero, TrapKind.DivideByZero, true);
        EmitTrapStub(lblTrapIntOverflow, TrapKind.IntegerOverflow, true);
        EmitTrapStub(lblTrapInvalidBuf, TrapKind.InvalidBufferId, true);
        EmitTrapStub(lblTrapReadOnlyBuf, TrapKind.ReadOnlyBuffer, true);
        EmitTrapStub(lblTrapBufOob, TrapKind.BufferOutOfBounds, true);
        EmitTrapStub(lblTrapDataOob, TrapKind.DataOutOfBounds, true);
        EmitTrapStub(lblTrapFuel, TrapKind.FuelExhausted, true);

        // --- Switch Jump Tables ---
        foreach (var (tableLabel, targets) in pendingSwitchTables)
        {
            asm.Align(4, 0xCC);
            asm.BindLabel(tableLabel);
            int tableBasePos = asm.Position;
            for (int t = 0; t < targets.Length; t++)
                asm.Emit32(asm.GetLabelOffset(irLabels[targets[t]]) - tableBasePos);
        }
    }
}
