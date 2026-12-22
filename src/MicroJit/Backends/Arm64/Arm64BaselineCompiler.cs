using MicroJit.Backends.X64;
using MicroJit.Ir;
using MicroJit.Runtime;

namespace MicroJit.Backends.Arm64;

/// <summary>
/// Single-pass Winch-style ARM64 (AArch64) baseline JIT compiler targeting AAPCS64 (Linux, macOS, Windows ARM64).
/// Uses identical NativeExecContext ABI and memory-safety guarantees as X64BaselineCompiler.
/// </summary>
internal static class Arm64BaselineCompiler
{
    // Pinned callee-saved runtime registers
    private const Arm64Reg RegCtx = Arm64Reg.X19;
    private const Arm64Reg RegHelpers = Arm64Reg.X20;
    private const Arm64Reg RegBuffers = Arm64Reg.X21;

    // Dedicated ALU scratch registers (caller-saved)
    private const Arm64Reg Tmp0 = Arm64Reg.X9;
    private const Arm64Reg Tmp1 = Arm64Reg.X10;
    private const Arm64Reg Tmp2 = Arm64Reg.X11;
    private const Arm64Reg Tmp3 = Arm64Reg.X12;
    private const Arm64Reg Tmp4 = Arm64Reg.X13;
    private const Arm64Reg TmpAddr = Arm64Reg.X14;

    private const Arm64FpReg FpTmp0 = Arm64FpReg.D0;
    private const Arm64FpReg FpTmp1 = Arm64FpReg.D1;

    // Value cache registers (subset not claimed by pinned locals)
    private static readonly Arm64Reg[] AllAllocatableGprs = [Arm64Reg.X22, Arm64Reg.X23, Arm64Reg.X24, Arm64Reg.X25, Arm64Reg.X26, Arm64Reg.X27, Arm64Reg.X28];
    private static readonly Arm64FpReg[] AllAllocatableFps = [Arm64FpReg.D2, Arm64FpReg.D3, Arm64FpReg.D4, Arm64FpReg.D5, Arm64FpReg.D6, Arm64FpReg.D7];

    private enum ValKind : byte { None, ConstI32, ConstI64, ConstF64, Gpr, FixedGpr, Fp, FixedFp, Stack }
    private enum LocalHomeKind : byte { Stack, PinnedGpr, PinnedFp }

    private struct LocalHome
    {
        public LocalHomeKind Kind;
        public byte Reg;
        public int SpOffset;
    }

    private struct ValState
    {
        public ValKind Kind;
        public byte Reg;
        public sbyte Slot;
        public bool MustHome;
        public int SpOffset; // Positive offset from SP (since SP is fixed throughout function body!)
        public int RemainingUses;
        public long ConstVal;
    }

    private static void MarkUse(int v, int instrIdx, ValState[] vals, int[] lastUseIndex)
    {
        if (v < 0) return;
        vals[v].RemainingUses++;
        lastUseIndex[v] = instrIdx;
    }

    private static void ReleaseGprTracking(
        int v,
        int idx,
        int valCount,
        Span<bool> isTrackedLive,
        int[] lastUseIndex,
        ref int curLiveGprs)
    {
        if ((uint)v < (uint)valCount && isTrackedLive[v] && lastUseIndex[v] == idx)
        {
            isTrackedLive[v] = false;
            curLiveGprs--;
        }
    }

    public static CompiledNativeImage CompileModule(IrModule module)
    {
        int fnCount = module.Functions.Length;
        int totalInstrs = 0;
        for (int i = 0; i < fnCount; i++)
            totalInstrs += module.Functions[i].Instructions.Length;

        var asm = new Arm64Assembler(Math.Max(256, totalInstrs * 8));
        var funcOffsets = new int[fnCount];
        int[]? directF64Offsets = null;
        bool[]? callLocalTargets = fnCount > 1 ? DirectF64AbiAnalyzer.FindCallLocalTargets(module) : null;

        var funcEntryLabels = new int[fnCount];
        for (int i = 0; i < fnCount; i++)
            funcEntryLabels[i] = asm.CreateLabel();

        for (int i = 0; i < fnCount; i++)
        {
            var fn = module.Functions[i];
            bool isCallLocalTarget = callLocalTargets is not null && callLocalTargets[i];

            if (DirectF64AbiAnalyzer.CanUseDirectF64Abi(fn, hasHardwareFloorCeil: true, out bool hasLibmCalls))
            {
                if (directF64Offsets is null)
                {
                    directF64Offsets = new int[fnCount];
                    Array.Fill(directF64Offsets, -1);
                }

                // Only emit a standard (NativeExecContext*, long...) body if another function in the module CallLocals it.
                if (isCallLocalTarget)
                {
                    asm.Align(16);
                    funcOffsets[i] = asm.Position;
                    asm.BindLabel(funcEntryLabels[i]);
                    CompileFunction(asm, module, fn, funcEntryLabels, isCallLocalTarget: true);
                }
                else
                {
                    funcOffsets[i] = -1;
                }

                asm.Align(16);
                directF64Offsets[i] = asm.Position;
                Arm64DirectF64Compiler.CompileFunction(asm, fn, hasLibmCalls);
            }
            else
            {
                asm.Align(16);
                funcOffsets[i] = asm.Position;
                asm.BindLabel(funcEntryLabels[i]);
                CompileFunction(asm, module, fn, funcEntryLabels, isCallLocalTarget);
            }
        }

        asm.PatchAllLabels();
        return new CompiledNativeImage(asm.Buffer, asm.Position, funcOffsets, directF64Offsets);
    }

    private static void CompileFunction(
        Arm64Assembler asm,
        IrModule module,
        IrFunction fn,
        int[] funcEntryLabels,
        bool isCallLocalTarget)
    {
        var instrs = fn.Instructions;
        int valCount = fn.ValueTypes.Length;
        var vals = valCount == 0 ? Array.Empty<ValState>() : new ValState[valCount];
        var lastUseIndex = valCount == 0 ? Array.Empty<int>() : new int[valCount];
        if (valCount > 0) Array.Fill(lastUseIndex, -1);

        // --- Pass 0: Linear liveness / use-count / leaf & resource detection ---
        Span<int> defIndex = valCount <= 256 ? stackalloc int[valCount] : new int[valCount];
        defIndex.Fill(-1);

        bool isLeafFn = true;
        bool hasCallLocal = false;
        bool usesBuiltInHelpers = false;
        bool usesBuffers = false;
        uint argUsedMask = 0;
        ulong localReadBeforeWrite = 0;
        ulong localInitBeforeRead = 0;
        bool inEntryBlock = true;

        Span<int> barrierPrefix = instrs.Length < 256 ? stackalloc int[instrs.Length + 1] : new int[instrs.Length + 1];
        barrierPrefix[0] = 0;

        for (int i = 0; i < instrs.Length; i++)
        {
            ref readonly var ins = ref instrs[i];
            if (ins.Op == IrOp.CallLocal) hasCallLocal = true;

            bool isBuiltInHelperCall = ins.Op is IrOp.CallHelper
                or IrOp.MatchBytes or IrOp.CopyDataToBuf or IrOp.FindCharU16 or IrOp.FindCharRangeU16 or IrOp.FindCharBitmapU16
                or IrOp.SkipCharRangeU16 or IrOp.SkipCharBitmapU16 or IrOp.FindByteU8;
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

            if (inEntryBlock)
            {
                if (ins.Op is IrOp.Label or IrOp.Jump or IrOp.BranchIfTrue or IrOp.BranchIfFalse or IrOp.Switch or IrOp.Return or IrOp.Trap)
                {
                    inEntryBlock = false;
                }
                else if (ins.Op == IrOp.LoadLocal && (uint)ins.Src0 < 64)
                {
                    localReadBeforeWrite |= 1UL << ins.Src0;
                }
                else if (ins.Op == IrOp.StoreLocal && (uint)ins.Src0 < 64 && (localReadBeforeWrite & (1UL << ins.Src0)) == 0)
                {
                    localInitBeforeRead |= 1UL << ins.Src0;
                }
            }

            if (ins.Op == IrOp.Arg && (uint)ins.Src0 < IrFunctionSignature.MaxParameters)
                argUsedMask |= 1u << ins.Src0;

            if (ins.Dest >= 0) defIndex[ins.Dest] = i;

            switch (ins.Op)
            {
                case IrOp.StoreLocal:
                    MarkUse(ins.Src1, i, vals, lastUseIndex);
                    break;
                case IrOp.CallLocal:
                case IrOp.CallHelper:
                {
                    var callArgIds = fn.CallArgs[ins.Src0].ArgValueIds;
                    for (int a = 0; a < callArgIds.Length; a++)
                        MarkUse(callArgIds[a], i, vals, lastUseIndex);
                    break;
                }
                case IrOp.Arg: case IrOp.LoadLocal: case IrOp.Label: case IrOp.Jump:
                case IrOp.ConstI32: case IrOp.ConstI64: case IrOp.ConstF64:
                case IrOp.BufLen: case IrOp.DataLen: case IrOp.CheckFuel: case IrOp.Trap: case IrOp.Nop:
                    break;
                case IrOp.BranchIfTrue: case IrOp.BranchIfFalse: case IrOp.Switch: case IrOp.Return:
                case IrOp.CheckBufWindow:
                case IrOp.WindowLoadU8: case IrOp.WindowLoadU16: case IrOp.WindowLoadI32: case IrOp.WindowLoadI64: case IrOp.WindowLoadF64:
                    MarkUse(ins.Src0, i, vals, lastUseIndex);
                    break;
                case IrOp.WindowStoreU8: case IrOp.WindowStoreU16: case IrOp.WindowStoreI32: case IrOp.WindowStoreI64: case IrOp.WindowStoreF64:
                    MarkUse(ins.Src0, i, vals, lastUseIndex);
                    MarkUse(ins.Src1, i, vals, lastUseIndex);
                    break;
                default:
                    MarkUse(ins.Src0, i, vals, lastUseIndex);
                    MarkUse(ins.Src1, i, vals, lastUseIndex);
                    MarkUse(ins.Src2, i, vals, lastUseIndex);
                    break;
            }
        }

        bool needsRecursionGuard = hasCallLocal || isCallLocalTarget;

        // Pin up to 4 integer locals in callee-saved X22..X25 (survive calls + branches!)
        // and up to 8 F64 locals in volatile D16..D23 for leaf functions (disjoint from D2..D7 cache!).
        var localHomes = fn.Locals.Length == 0 ? Array.Empty<LocalHome>() : new LocalHome[fn.Locals.Length];
        ReadOnlySpan<Arm64Reg> pinGprPool = [Arm64Reg.X22, Arm64Reg.X23, Arm64Reg.X24, Arm64Reg.X25];
        ReadOnlySpan<Arm64FpReg> pinFpPool = isLeafFn
            ? [Arm64FpReg.D16, Arm64FpReg.D17, Arm64FpReg.D18, Arm64FpReg.D19, Arm64FpReg.D20, Arm64FpReg.D21, Arm64FpReg.D22, Arm64FpReg.D23]
            : [];
        int pinGprIdx = 0, pinFpIdx = 0;
        uint claimedGprMask = 0;

        const int helperArgsOff = 0;
        int argsBaseOff = isLeafFn ? 0 : 32;
        int paramSlots = argUsedMask == 0 ? 0 : fn.Signature.Parameters.Length;
        int nextSpOff = argsBaseOff + paramSlots * 8;

        for (int loc = 0; loc < fn.Locals.Length; loc++)
        {
            var lt = fn.Locals[loc];
            if (lt is IrType.I32 or IrType.I64 && pinGprIdx < pinGprPool.Length)
            {
                var r = pinGprPool[pinGprIdx++];
                localHomes[loc] = new LocalHome { Kind = LocalHomeKind.PinnedGpr, Reg = (byte)r };
                claimedGprMask |= 1u << (int)r;
            }
            else if (lt == IrType.F64 && pinFpIdx < pinFpPool.Length)
            {
                var r = pinFpPool[pinFpIdx++];
                localHomes[loc] = new LocalHome { Kind = LocalHomeKind.PinnedFp, Reg = (byte)r };
            }
            else
            {
                localHomes[loc] = new LocalHome { Kind = LocalHomeKind.Stack, SpOffset = nextSpOff };
                nextSpOff += 8;
            }
        }

        for (int v = 0; v < valCount; v++)
        {
            int defIdx = defIndex[v];
            if (defIdx >= 0 && lastUseIndex[v] > defIdx)
            {
                var defOp = instrs[defIdx].Op;
                if (defOp is IrOp.Arg or IrOp.ConstI32 or IrOp.ConstI64 or IrOp.ConstF64)
                    continue;

                if (barrierPrefix[lastUseIndex[v]] != barrierPrefix[defIdx + 1])
                {
                    vals[v].MustHome = true;
                    vals[v].SpOffset = nextSpOff;
                    nextSpOff += 8;
                }
            }
        }

        for (int v = 0; v < valCount; v++)
        {
            int defIdx = defIndex[v];
            if (!vals[v].MustHome && vals[v].RemainingUses > 0
                && (defIdx < 0 || instrs[defIdx].Op is not (IrOp.Arg or IrOp.ConstI32 or IrOp.ConstI64 or IrOp.ConstF64)))
            {
                vals[v].SpOffset = nextSpOff;
                nextSpOff += 8;
            }
        }

        int maxLiveGprs = 0;
        int curLiveGprs = 0;
        Span<bool> isTrackedLive = valCount <= 256 ? stackalloc bool[valCount] : new bool[valCount];
        isTrackedLive.Clear();

        for (int i = 0; i < instrs.Length; i++)
        {
            ref readonly var ins = ref instrs[i];
            if (ins.Dest >= 0 && vals[ins.Dest].RemainingUses > 0 && !vals[ins.Dest].MustHome)
            {
                bool needsGprSlot = ins.ResultType != IrType.F64
                    && ins.Op is not (IrOp.ConstI32 or IrOp.ConstI64 or IrOp.ConstF64 or IrOp.Arg);
                if (needsGprSlot)
                {
                    isTrackedLive[ins.Dest] = true;
                    curLiveGprs++;
                    if (curLiveGprs > maxLiveGprs) maxLiveGprs = curLiveGprs;
                }
            }

            switch (ins.Op)
            {
                case IrOp.StoreLocal:
                    ReleaseGprTracking(ins.Src1, i, valCount, isTrackedLive, lastUseIndex, ref curLiveGprs);
                    break;
                case IrOp.CallLocal:
                case IrOp.CallHelper:
                {
                    var callArgIds = fn.CallArgs[ins.Src0].ArgValueIds;
                    for (int a = 0; a < callArgIds.Length; a++)
                        ReleaseGprTracking(callArgIds[a], i, valCount, isTrackedLive, lastUseIndex, ref curLiveGprs);
                    break;
                }
                case IrOp.Arg: case IrOp.LoadLocal: case IrOp.Label: case IrOp.Jump:
                case IrOp.ConstI32: case IrOp.ConstI64: case IrOp.ConstF64:
                case IrOp.BufLen: case IrOp.DataLen: case IrOp.CheckFuel: case IrOp.Trap: case IrOp.Nop:
                    break;
                case IrOp.BranchIfTrue: case IrOp.BranchIfFalse: case IrOp.Switch: case IrOp.Return:
                case IrOp.CheckBufWindow:
                case IrOp.WindowLoadU8: case IrOp.WindowLoadU16: case IrOp.WindowLoadI32: case IrOp.WindowLoadI64: case IrOp.WindowLoadF64:
                    ReleaseGprTracking(ins.Src0, i, valCount, isTrackedLive, lastUseIndex, ref curLiveGprs);
                    break;
                case IrOp.WindowStoreU8: case IrOp.WindowStoreU16: case IrOp.WindowStoreI32: case IrOp.WindowStoreI64: case IrOp.WindowStoreF64:
                    ReleaseGprTracking(ins.Src0, i, valCount, isTrackedLive, lastUseIndex, ref curLiveGprs);
                    ReleaseGprTracking(ins.Src1, i, valCount, isTrackedLive, lastUseIndex, ref curLiveGprs);
                    break;
                default:
                    ReleaseGprTracking(ins.Src0, i, valCount, isTrackedLive, lastUseIndex, ref curLiveGprs);
                    ReleaseGprTracking(ins.Src1, i, valCount, isTrackedLive, lastUseIndex, ref curLiveGprs);
                    ReleaseGprTracking(ins.Src2, i, valCount, isTrackedLive, lastUseIndex, ref curLiveGprs);
                    break;
            }
        }

        int availGprCount = Math.Min(AllAllocatableGprs.Length - pinGprIdx, maxLiveGprs);
        Arm64Reg[] cacheGprs;
        if (availGprCount == 0)
        {
            cacheGprs = Array.Empty<Arm64Reg>();
        }
        else if (pinGprIdx == 0 && availGprCount == AllAllocatableGprs.Length)
        {
            cacheGprs = AllAllocatableGprs;
        }
        else
        {
            cacheGprs = new Arm64Reg[availGprCount];
            int cgIdx = 0;
            for (int r = 0; r < AllAllocatableGprs.Length && cgIdx < availGprCount; r++)
            {
                if ((claimedGprMask & (1u << (int)AllAllocatableGprs[r])) == 0)
                    cacheGprs[cgIdx++] = AllAllocatableGprs[r];
            }
        }

        var cacheFps = AllAllocatableFps;

        uint usedGprMask = claimedGprMask;
        for (int r = 0; r < cacheGprs.Length; r++)
            usedGprMask |= 1u << (int)cacheGprs[r];
        if (usesBuiltInHelpers) usedGprMask |= 1u << (int)RegHelpers;
        if (usesBuffers) usedGprMask |= 1u << (int)RegBuffers;

        bool savePair21_22 = (usedGprMask & ((1u << (int)Arm64Reg.X21) | (1u << (int)Arm64Reg.X22))) != 0;
        bool savePair23_24 = (usedGprMask & ((1u << (int)Arm64Reg.X23) | (1u << (int)Arm64Reg.X24))) != 0;
        bool savePair25_26 = (usedGprMask & ((1u << (int)Arm64Reg.X25) | (1u << (int)Arm64Reg.X26))) != 0;
        bool savePair27_28 = (usedGprMask & ((1u << (int)Arm64Reg.X27) | (1u << (int)Arm64Reg.X28))) != 0;

        int savedPairs = 2 // FP/LR + X19/X20
            + (savePair21_22 ? 1 : 0)
            + (savePair23_24 ? 1 : 0)
            + (savePair25_26 ? 1 : 0)
            + (savePair27_28 ? 1 : 0);
        int savedRegsSize = savedPairs * 16;

        int localAreaSize = (nextSpOff + 15) & ~15;

        // Labels
        var irLabels = fn.LabelCount == 0 ? Array.Empty<int>() : new int[fn.LabelCount];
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

        var gprOwner = cacheGprs.Length == 0 ? Array.Empty<int>() : new int[cacheGprs.Length];
        var fpOwner = new int[cacheFps.Length];
        if (gprOwner.Length > 0) Array.Fill(gprOwner, -1);
        Array.Fill(fpOwner, -1);

        List<(int TableLabel, int[] TargetIrLabels)>? pendingSwitchTables = null;

        // --- Prologue ---
        asm.StpPre(Arm64Reg.Fp, Arm64Reg.Lr, Arm64Reg.Sp, -savedRegsSize);
        asm.Mov64(Arm64Reg.Fp, Arm64Reg.Sp);
        asm.Stp(Arm64Reg.X19, Arm64Reg.X20, Arm64Reg.Sp, 16);
        int pairDisp = 32;
        int off21_22 = 0, off23_24 = 0, off25_26 = 0, off27_28 = 0;
        if (savePair21_22) { off21_22 = pairDisp; asm.Stp(Arm64Reg.X21, Arm64Reg.X22, Arm64Reg.Sp, pairDisp); pairDisp += 16; }
        if (savePair23_24) { off23_24 = pairDisp; asm.Stp(Arm64Reg.X23, Arm64Reg.X24, Arm64Reg.Sp, pairDisp); pairDisp += 16; }
        if (savePair25_26) { off25_26 = pairDisp; asm.Stp(Arm64Reg.X25, Arm64Reg.X26, Arm64Reg.Sp, pairDisp); pairDisp += 16; }
        if (savePair27_28) { off27_28 = pairDisp; asm.Stp(Arm64Reg.X27, Arm64Reg.X28, Arm64Reg.Sp, pairDisp); }

        if (localAreaSize > 0)
        {
            if (localAreaSize <= 4095)
                asm.SubImm64(Arm64Reg.Sp, Arm64Reg.Sp, localAreaSize);
            else
            {
                asm.MovImm64(Tmp0, localAreaSize);
                asm.SubSp(Arm64Reg.Sp, Arm64Reg.Sp, Tmp0);
            }
        }

        // Save ctx & used incoming args X1..X4
        asm.Mov64(RegCtx, Arm64Reg.X0);
        if ((argUsedMask & 1u) != 0) asm.Str64(Arm64Reg.X1, Arm64Reg.Sp, argsBaseOff);
        if ((argUsedMask & 2u) != 0) asm.Str64(Arm64Reg.X2, Arm64Reg.Sp, argsBaseOff + 8);
        if ((argUsedMask & 4u) != 0) asm.Str64(Arm64Reg.X3, Arm64Reg.Sp, argsBaseOff + 16);
        if ((argUsedMask & 8u) != 0) asm.Str64(Arm64Reg.X4, Arm64Reg.Sp, argsBaseOff + 24);

        // Pin runtime pointers only when used
        if (usesBuiltInHelpers)
            asm.Ldr64(RegHelpers, RegCtx, NativeExecContext.OffsetBuiltInHelpers);
        if (usesBuffers)
            asm.Ldr64(RegBuffers, RegCtx, NativeExecContext.OffsetBuffers);

        // Recursion depth guard (only needed if this function calls or can be called via CallLocal)
        if (needsRecursionGuard)
        {
            asm.Ldr32(Tmp0, RegCtx, NativeExecContext.OffsetRecursionDepth);
            asm.Ldr32(Tmp1, RegCtx, NativeExecContext.OffsetMaxRecursionDepth);
            asm.Cmp(false, Tmp0, Tmp1);
            asm.BCond(Arm64Cond.Ge, lblTrapStackOverflow);
            asm.AddImm32(Tmp0, Tmp0, 1);
            asm.Str32(Tmp0, RegCtx, NativeExecContext.OffsetRecursionDepth);
        }

        // Zero-initialize locals that are not unconditionally overwritten in the entry block before any read
        for (int loc = 0; loc < localHomes.Length; loc++)
        {
            if ((uint)loc < 64 && (localInitBeforeRead & (1UL << loc)) != 0)
                continue;

            ref readonly var lh = ref localHomes[loc];
            if (lh.Kind == LocalHomeKind.PinnedGpr)
                asm.MovImm64((Arm64Reg)lh.Reg, 0);
            else if (lh.Kind == LocalHomeKind.PinnedFp)
                asm.FmovFromGpr((Arm64FpReg)lh.Reg, Arm64Reg.Xzr);
            else
                StoreStack64(Arm64Reg.Xzr, lh.SpOffset);
        }

        // --- Helpers for stack slots (handles >32KB offsets cleanly too) ---

        void LoadStack64(Arm64Reg dst, int spOff)
        {
            if (spOff <= 32760) asm.Ldr64(dst, Arm64Reg.Sp, spOff);
            else { asm.MovImm64(TmpAddr, spOff); asm.AddSp(TmpAddr, Arm64Reg.Sp, TmpAddr); asm.Ldr64(dst, TmpAddr, 0); }
        }

        void LoadStack32(Arm64Reg dst, int spOff)
        {
            if (spOff <= 16380) asm.Ldr32(dst, Arm64Reg.Sp, spOff);
            else { asm.MovImm64(TmpAddr, spOff); asm.AddSp(TmpAddr, Arm64Reg.Sp, TmpAddr); asm.Ldr32(dst, TmpAddr, 0); }
        }

        void StoreStack64(Arm64Reg src, int spOff)
        {
            if (spOff <= 32760) asm.Str64(src, Arm64Reg.Sp, spOff);
            else
            {
                if (src == TmpAddr) throw new InvalidOperationException("ARM64 StoreStack64 source register cannot alias TmpAddr.");
                asm.MovImm64(TmpAddr, spOff); asm.AddSp(TmpAddr, Arm64Reg.Sp, TmpAddr); asm.Str64(src, TmpAddr, 0);
            }
        }

        void StoreStack32(Arm64Reg src, int spOff)
        {
            if (spOff <= 16380) asm.Str32(src, Arm64Reg.Sp, spOff);
            else
            {
                if (src == TmpAddr) throw new InvalidOperationException("ARM64 StoreStack32 source register cannot alias TmpAddr.");
                asm.MovImm64(TmpAddr, spOff); asm.AddSp(TmpAddr, Arm64Reg.Sp, TmpAddr); asm.Str32(src, TmpAddr, 0);
            }
        }

        void LoadStackF64(Arm64FpReg dst, int spOff)
        {
            if (spOff <= 32760) asm.LdrF64(dst, Arm64Reg.Sp, spOff);
            else { asm.MovImm64(TmpAddr, spOff); asm.AddSp(TmpAddr, Arm64Reg.Sp, TmpAddr); asm.LdrF64(dst, TmpAddr, 0); }
        }

        void StoreStackF64(Arm64FpReg src, int spOff)
        {
            if (spOff <= 32760) asm.StrF64(src, Arm64Reg.Sp, spOff);
            else { asm.MovImm64(TmpAddr, spOff); asm.AddSp(TmpAddr, Arm64Reg.Sp, TmpAddr); asm.StrF64(src, TmpAddr, 0); }
        }

        void FreeValueIfDead(int v)
        {
            if (v < 0) return;
            vals[v].RemainingUses--;
            if (vals[v].RemainingUses <= 0)
            {
                if (vals[v].Kind == ValKind.Gpr)
                {
                    int slot = vals[v].Slot;
                    if (slot >= 0 && gprOwner[slot] == v) gprOwner[slot] = -1;
                }
                else if (vals[v].Kind == ValKind.Fp)
                {
                    int slot = vals[v].Slot;
                    if (slot >= 0 && fpOwner[slot] == v) fpOwner[slot] = -1;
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
                        StoreStack64(cacheGprs[s], vals[v].SpOffset);
                        vals[v].Kind = ValKind.Stack;
                    }
                    gprOwner[s] = -1;
                }
            }
            for (int s = 0; s < fpOwner.Length; s++)
            {
                int v = fpOwner[s];
                if (v >= 0)
                {
                    if (vals[v].RemainingUses > 0 && vals[v].Kind == ValKind.Fp)
                    {
                        StoreStackF64(cacheFps[s], vals[v].SpOffset);
                        vals[v].Kind = ValKind.Stack;
                    }
                    fpOwner[s] = -1;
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
            if (vals[dest].MustHome)
            {
                if (bits == 0) asm.FmovFromGpr(FpTmp0, Arm64Reg.Xzr);
                else { asm.MovImm64(Tmp0, bits); asm.FmovFromGpr(FpTmp0, Tmp0); }
                DefineFpResult(dest, FpTmp0);
            }
            else
            {
                vals[dest].Kind = ValKind.ConstF64;
                vals[dest].ConstVal = bits;
            }
        }

        void LoadGprInto(int v, Arm64Reg target, bool is64)
        {
            ref var st = ref vals[v];
            switch (st.Kind)
            {
                case ValKind.ConstI32: asm.MovImm32(target, (int)st.ConstVal); break;
                case ValKind.ConstI64: asm.MovImm64(target, st.ConstVal); break;
                case ValKind.Gpr:
                case ValKind.FixedGpr:
                    if (is64) asm.Mov64(target, (Arm64Reg)st.Reg);
                    else if ((Arm64Reg)st.Reg != target) asm.Mov32(target, (Arm64Reg)st.Reg);
                    break;
                case ValKind.Stack:
                    if (is64) LoadStack64(target, st.SpOffset);
                    else LoadStack32(target, st.SpOffset);
                    break;
                default:
                    throw new InvalidOperationException($"ARM64 value v{v} invalid kind {st.Kind}.");
            }
            FreeValueIfDead(v);
        }

        Arm64Reg GetGprOrLoad(int v, Arm64Reg fallback, bool is64)
        {
            ref var st = ref vals[v];
            if (st.Kind is ValKind.Gpr or ValKind.FixedGpr)
            {
                var reg = (Arm64Reg)st.Reg;
                FreeValueIfDead(v);
                return reg;
            }
            LoadGprInto(v, fallback, is64);
            return fallback;
        }

        void LoadFpInto(int v, Arm64FpReg target)
        {
            ref var st = ref vals[v];
            switch (st.Kind)
            {
                case ValKind.ConstF64:
                    if (st.ConstVal == 0)
                        asm.FmovFromGpr(target, Arm64Reg.Xzr);
                    else
                    {
                        asm.MovImm64(Tmp0, st.ConstVal);
                        asm.FmovFromGpr(target, Tmp0);
                    }
                    break;
                case ValKind.Fp:
                case ValKind.FixedFp:
                    asm.Fmov(target, (Arm64FpReg)st.Reg);
                    break;
                case ValKind.Stack:
                    LoadStackF64(target, st.SpOffset);
                    break;
                default:
                    throw new InvalidOperationException($"ARM64 FP value v{v} invalid kind {st.Kind}.");
            }
            FreeValueIfDead(v);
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
                    || NativeMathTable.IsTranscendental(op))
                    return false;
                if (k < lastUse && op == IrOp.StoreLocal && instrs[k].Src0 == localIdx)
                    return false;
            }
            return true;
        }

        void DefineGprResult(int dest, Arm64Reg src, bool is64)
        {
            if (dest < 0 || vals[dest].RemainingUses == 0) return;

            if (vals[dest].MustHome)
            {
                if (is64) StoreStack64(src, vals[dest].SpOffset);
                else { asm.Sxtw(Tmp4, src); StoreStack64(Tmp4, vals[dest].SpOffset); }
                vals[dest].Kind = ValKind.Stack;
                return;
            }

            for (int s = 0; s < cacheGprs.Length; s++)
            {
                if (gprOwner[s] == -1)
                {
                    gprOwner[s] = dest;
                    if (is64) asm.Mov64(cacheGprs[s], src);
                    else if (cacheGprs[s] != src) asm.Mov32(cacheGprs[s], src);
                    vals[dest].Kind = ValKind.Gpr;
                    vals[dest].Reg = (byte)cacheGprs[s];
                    vals[dest].Slot = (sbyte)s;
                    return;
                }
            }

            StoreStack64(src, vals[dest].SpOffset);
            vals[dest].Kind = ValKind.Stack;
        }

        void DefineFpResult(int dest, Arm64FpReg src)
        {
            if (dest < 0 || vals[dest].RemainingUses == 0) return;

            if (vals[dest].MustHome)
            {
                StoreStackF64(src, vals[dest].SpOffset);
                vals[dest].Kind = ValKind.Stack;
                return;
            }

            for (int s = 0; s < cacheFps.Length; s++)
            {
                if (fpOwner[s] == -1)
                {
                    fpOwner[s] = dest;
                    asm.Fmov(cacheFps[s], src);
                    vals[dest].Kind = ValKind.Fp;
                    vals[dest].Reg = (byte)cacheFps[s];
                    vals[dest].Slot = (sbyte)s;
                    return;
                }
            }

            StoreStackF64(src, vals[dest].SpOffset);
            vals[dest].Kind = ValKind.Stack;
        }

        void EmitCheckedBufferAddress(int bufId, int offsetValId, int width, bool isWrite)
        {
            // LoadGprInto(..., Tmp1, false) writes 32-bit W10, zero-extending X10 to (ulong)(uint)offset32.
            LoadGprInto(offsetValId, Tmp1, false);
            asm.Ldr32(Tmp0, RegCtx, NativeExecContext.OffsetBufferCount);
            if (bufId <= 4095)
            {
                asm.CmpImm(false, Tmp0, bufId);
            }
            else
            {
                asm.MovImm32(Tmp2, bufId);
                asm.Cmp(false, Tmp0, Tmp2);
            }
            asm.BCond(Arm64Cond.Ls, lblTrapInvalidBuf); // BufferCount <= bufId

            long descOff64 = (long)bufId * NativeBufferDescriptor.StructSize;
            Arm64Reg descBase = RegBuffers;
            int descOff;
            if (descOff64 + NativeBufferDescriptor.StructSize <= 16380)
            {
                descOff = (int)descOff64;
            }
            else
            {
                asm.MovImm64(Tmp4, descOff64);
                asm.Add(true, Tmp4, RegBuffers, Tmp4);
                descBase = Tmp4;
                descOff = 0;
            }

            if (isWrite)
            {
                asm.Ldr32(Tmp0, descBase, descOff + NativeBufferDescriptor.OffsetFlags);
                asm.MovImm32(Tmp2, (int)BufferFlags.Writable);
                asm.Tst(false, Tmp0, Tmp2);
                asm.BCond(Arm64Cond.Eq, lblTrapReadOnlyBuf);
            }

            // Single-branch 64-bit unsigned check: (ulong)(uint)offset32 + (ulong)width > (ulong)ByteLength
            if (width <= 4095)
            {
                asm.AddImm64(Tmp0, Tmp1, width);
            }
            else
            {
                asm.MovImm64(Tmp0, width);
                asm.Add(true, Tmp0, Tmp1, Tmp0);
            }
            asm.Ldr32(Tmp3, descBase, descOff + NativeBufferDescriptor.OffsetByteLength);
            asm.Cmp(true, Tmp0, Tmp3);
            asm.BCond(Arm64Cond.Hi, lblTrapBufOob);

            asm.Ldr64(TmpAddr, descBase, descOff + NativeBufferDescriptor.OffsetPtr);
            asm.Add(true, TmpAddr, TmpAddr, Tmp1);
        }

        (Arm64Reg Base, int ScaledOff) PrepareWindowAddr(int winValId, int constOff, int align)
        {
            Arm64Reg baseReg;
            if (vals[winValId].Kind is ValKind.Gpr or ValKind.FixedGpr)
            {
                baseReg = (Arm64Reg)vals[winValId].Reg;
                FreeValueIfDead(winValId);
            }
            else
            {
                LoadGprInto(winValId, TmpAddr, true);
                baseReg = TmpAddr;
            }

            if (constOff == 0 || ((constOff % align) == 0 && (constOff / align) <= 4095))
                return (baseReg, constOff);

            if (constOff <= 4095)
            {
                asm.AddImm64(TmpAddr, baseReg, constOff);
            }
            else
            {
                asm.MovImm64(Tmp4, constOff);
                asm.Add(true, TmpAddr, baseReg, Tmp4);
            }
            return (TmpAddr, 0);
        }

        bool EmitCheckedDataAddress(int dataId, int offsetValId, int width)
        {
            int dataLen = module.ConstData[dataId].Length;
            long descOff64 = (long)dataId * NativeDataDescriptor.StructSize;

            void LoadDataPtr()
            {
                asm.Ldr64(Tmp4, RegCtx, NativeExecContext.OffsetData);
                if (descOff64 + NativeDataDescriptor.StructSize <= 16380)
                {
                    asm.Ldr64(TmpAddr, Tmp4, (int)descOff64 + NativeDataDescriptor.OffsetPtr);
                }
                else
                {
                    asm.MovImm64(Tmp3, descOff64);
                    asm.Add(true, Tmp4, Tmp4, Tmp3);
                    asm.Ldr64(TmpAddr, Tmp4, NativeDataDescriptor.OffsetPtr);
                }
            }

            if (IsConstI32(offsetValId, out int constOff))
            {
                FreeValueIfDead(offsetValId);
                if (dataLen < width || (uint)constOff > (uint)(dataLen - width))
                {
                    asm.B(lblTrapDataOob);
                    return false;
                }
                LoadDataPtr();
                if (constOff > 0)
                {
                    if (constOff <= 4095)
                        asm.AddImm64(TmpAddr, TmpAddr, constOff);
                    else
                    {
                        asm.MovImm32(Tmp1, constOff);
                        asm.Add(true, TmpAddr, TmpAddr, Tmp1);
                    }
                }
                return true;
            }

            LoadGprInto(offsetValId, Tmp1, false);
            if (dataLen < width)
            {
                asm.B(lblTrapDataOob);
                return false;
            }

            int maxOff = dataLen - width;
            if (maxOff <= 4095)
            {
                asm.CmpImm(false, Tmp1, maxOff);
            }
            else
            {
                asm.MovImm32(Tmp2, maxOff);
                asm.Cmp(false, Tmp1, Tmp2);
            }
            asm.BCond(Arm64Cond.Hi, lblTrapDataOob);

            LoadDataPtr();
            asm.Add(true, TmpAddr, TmpAddr, Tmp1);
            return true;
        }

        // Calls BuiltInHelpers[idx](ctx, X1=Tmp0, X2=Tmp1, X3=Tmp2) -> result in X0
        void EmitCallBuiltInHelper(int helperIdx)
        {
            asm.Mov64(Arm64Reg.X0, RegCtx);
            asm.Mov64(Arm64Reg.X1, Tmp0);
            asm.Mov64(Arm64Reg.X2, Tmp1);
            asm.Mov64(Arm64Reg.X3, Tmp2);
            asm.Ldr64(Tmp4, RegHelpers, helperIdx * 8);
            asm.Blr(Tmp4);
            asm.Ldr32(Tmp4, RegCtx, NativeExecContext.OffsetTrapCode);
            asm.Cbnz(false, Tmp4, lblEpilogueDec);
        }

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
                        vals[ins.Dest].SpOffset = argsBaseOff + ins.Src0 * 8;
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
                            DefineGprResult(ins.Dest, (Arm64Reg)lh.Reg, ins.ResultType == IrType.I64);
                        }
                    }
                    else if (lh.Kind == LocalHomeKind.PinnedFp)
                    {
                        if (ins.Dest >= 0 && vals[ins.Dest].RemainingUses > 0 && CanAliasPinnedLocal(i, ins.Src0, lastUseIndex[ins.Dest]))
                        {
                            vals[ins.Dest].Kind = ValKind.FixedFp;
                            vals[ins.Dest].Reg = lh.Reg;
                        }
                        else
                        {
                            DefineFpResult(ins.Dest, (Arm64FpReg)lh.Reg);
                        }
                    }
                    else if (ins.ResultType == IrType.F64) { LoadStackF64(FpTmp0, lh.SpOffset); DefineFpResult(ins.Dest, FpTmp0); }
                    else if (ins.ResultType == IrType.I64) { LoadStack64(Tmp0, lh.SpOffset); DefineGprResult(ins.Dest, Tmp0, true); }
                    else { LoadStack32(Tmp0, lh.SpOffset); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;
                }

                case IrOp.StoreLocal:
                {
                    ref readonly var lh = ref localHomes[ins.Src0];
                    var t = fn.Locals[ins.Src0];
                    if (lh.Kind == LocalHomeKind.PinnedGpr) LoadGprInto(ins.Src1, (Arm64Reg)lh.Reg, t == IrType.I64);
                    else if (lh.Kind == LocalHomeKind.PinnedFp) LoadFpInto(ins.Src1, (Arm64FpReg)lh.Reg);
                    else if (t == IrType.F64) { LoadFpInto(ins.Src1, FpTmp0); StoreStackF64(FpTmp0, lh.SpOffset); }
                    else if (t == IrType.I64) { var src = GetGprOrLoad(ins.Src1, Tmp0, true); StoreStack64(src, lh.SpOffset); }
                    else { var src = GetGprOrLoad(ins.Src1, Tmp0, false); StoreStack32(src, lh.SpOffset); }
                    break;
                }

                // --- I32 ALU (constant folding + imm12) ---
                case IrOp.AddI32:
                    if (IsConstI32(ins.Src0, out int ca32) && IsConstI32(ins.Src1, out int cb32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, unchecked(ca32 + cb32)); }
                    else if (IsConstI32(ins.Src1, out int a32R) && (uint)a32R <= 4095u) { var lhs = GetGprOrLoad(ins.Src0, Tmp0, false); FreeValueIfDead(ins.Src1); asm.AddImm32(Tmp0, lhs, a32R); DefineGprResult(ins.Dest, Tmp0, false); }
                    else if (IsConstI32(ins.Src0, out int a32L) && (uint)a32L <= 4095u) { FreeValueIfDead(ins.Src0); var rhs = GetGprOrLoad(ins.Src1, Tmp0, false); asm.AddImm32(Tmp0, rhs, a32L); DefineGprResult(ins.Dest, Tmp0, false); }
                    else { var lhs = GetGprOrLoad(ins.Src0, Tmp0, false); var rhs = GetGprOrLoad(ins.Src1, Tmp1, false); asm.Add(false, Tmp0, lhs, rhs); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;
                case IrOp.SubI32:
                    if (IsConstI32(ins.Src0, out int sa32) && IsConstI32(ins.Src1, out int sb32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, unchecked(sa32 - sb32)); }
                    else if (IsConstI32(ins.Src1, out int s32R) && (uint)s32R <= 4095u) { var lhs = GetGprOrLoad(ins.Src0, Tmp0, false); FreeValueIfDead(ins.Src1); asm.SubImm32(Tmp0, lhs, s32R); DefineGprResult(ins.Dest, Tmp0, false); }
                    else { var lhs = GetGprOrLoad(ins.Src0, Tmp0, false); var rhs = GetGprOrLoad(ins.Src1, Tmp1, false); asm.Sub(false, Tmp0, lhs, rhs); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;
                case IrOp.MulI32:
                    if (IsConstI32(ins.Src0, out int ma32) && IsConstI32(ins.Src1, out int mb32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, unchecked(ma32 * mb32)); }
                    else { var lhs = GetGprOrLoad(ins.Src0, Tmp0, false); var rhs = GetGprOrLoad(ins.Src1, Tmp1, false); asm.Mul(false, Tmp0, lhs, rhs); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;
                case IrOp.DivSI32:
                case IrOp.RemSI32:
                {
                    LoadGprInto(ins.Src0, Tmp0, false);
                    LoadGprInto(ins.Src1, Tmp1, false);
                    asm.Cbz(false, Tmp1, lblTrapDivZero);
                    int lblOk = asm.CreateLabel();
                    asm.MovImm32(Tmp2, -1);
                    asm.Cmp(false, Tmp1, Tmp2);
                    asm.BCond(Arm64Cond.Ne, lblOk);
                    asm.MovImm32(Tmp2, int.MinValue);
                    asm.Cmp(false, Tmp0, Tmp2);
                    asm.BCond(Arm64Cond.Eq, lblTrapIntOverflow);
                    asm.BindLabel(lblOk);
                    asm.Sdiv(false, Tmp2, Tmp0, Tmp1);
                    if (ins.Op == IrOp.DivSI32)
                        DefineGprResult(ins.Dest, Tmp2, false);
                    else
                    {
                        asm.Msub(false, Tmp3, Tmp2, Tmp1, Tmp0);
                        DefineGprResult(ins.Dest, Tmp3, false);
                    }
                    break;
                }
                case IrOp.NegI32:
                    if (IsConstI32(ins.Src0, out int na32)) { FreeValueIfDead(ins.Src0); DefineConstI32(ins.Dest, unchecked(-na32)); }
                    else { var s = GetGprOrLoad(ins.Src0, Tmp0, false); asm.Sub(false, Tmp0, Arm64Reg.Xzr, s); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;
                case IrOp.AndI32:
                    if (IsConstI32(ins.Src0, out int aa32) && IsConstI32(ins.Src1, out int ab32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, aa32 & ab32); }
                    else { var lhs = GetGprOrLoad(ins.Src0, Tmp0, false); var rhs = GetGprOrLoad(ins.Src1, Tmp1, false); asm.And(false, Tmp0, lhs, rhs); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;
                case IrOp.OrI32:
                    if (IsConstI32(ins.Src0, out int oa32) && IsConstI32(ins.Src1, out int ob32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, oa32 | ob32); }
                    else { var lhs = GetGprOrLoad(ins.Src0, Tmp0, false); var rhs = GetGprOrLoad(ins.Src1, Tmp1, false); asm.Orr(false, Tmp0, lhs, rhs); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;
                case IrOp.XorI32:
                    if (IsConstI32(ins.Src0, out int xa32) && IsConstI32(ins.Src1, out int xb32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, xa32 ^ xb32); }
                    else { var lhs = GetGprOrLoad(ins.Src0, Tmp0, false); var rhs = GetGprOrLoad(ins.Src1, Tmp1, false); asm.Eor(false, Tmp0, lhs, rhs); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;
                case IrOp.ShlI32:
                    if (IsConstI32(ins.Src0, out int la32) && IsConstI32(ins.Src1, out int lb32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, la32 << (lb32 & 31)); }
                    else { var lhs = GetGprOrLoad(ins.Src0, Tmp0, false); var rhs = GetGprOrLoad(ins.Src1, Tmp1, false); asm.Lslv(false, Tmp0, lhs, rhs); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;
                case IrOp.ShrSI32:
                    if (IsConstI32(ins.Src0, out int ra32) && IsConstI32(ins.Src1, out int rb32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, ra32 >> (rb32 & 31)); }
                    else { var lhs = GetGprOrLoad(ins.Src0, Tmp0, false); var rhs = GetGprOrLoad(ins.Src1, Tmp1, false); asm.Asrv(false, Tmp0, lhs, rhs); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;
                case IrOp.ShrUI32:
                    if (IsConstI32(ins.Src0, out int ua32) && IsConstI32(ins.Src1, out int ub32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, (int)((uint)ua32 >> (ub32 & 31))); }
                    else { var lhs = GetGprOrLoad(ins.Src0, Tmp0, false); var rhs = GetGprOrLoad(ins.Src1, Tmp1, false); asm.Lsrv(false, Tmp0, lhs, rhs); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;

                // --- I64 ALU (constant folding + imm12) ---
                case IrOp.AddI64:
                    if (IsConstI64(ins.Src0, out long ca64) && IsConstI64(ins.Src1, out long cb64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, unchecked(ca64 + cb64)); }
                    else if (IsConstI64(ins.Src1, out long a64R) && (ulong)a64R <= 4095UL) { var lhs = GetGprOrLoad(ins.Src0, Tmp0, true); FreeValueIfDead(ins.Src1); asm.AddImm64(Tmp0, lhs, (int)a64R); DefineGprResult(ins.Dest, Tmp0, true); }
                    else if (IsConstI64(ins.Src0, out long a64L) && (ulong)a64L <= 4095UL) { FreeValueIfDead(ins.Src0); var rhs = GetGprOrLoad(ins.Src1, Tmp0, true); asm.AddImm64(Tmp0, rhs, (int)a64L); DefineGprResult(ins.Dest, Tmp0, true); }
                    else { var lhs = GetGprOrLoad(ins.Src0, Tmp0, true); var rhs = GetGprOrLoad(ins.Src1, Tmp1, true); asm.Add(true, Tmp0, lhs, rhs); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.SubI64:
                    if (IsConstI64(ins.Src0, out long sa64) && IsConstI64(ins.Src1, out long sb64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, unchecked(sa64 - sb64)); }
                    else if (IsConstI64(ins.Src1, out long s64R) && (ulong)s64R <= 4095UL) { var lhs = GetGprOrLoad(ins.Src0, Tmp0, true); FreeValueIfDead(ins.Src1); asm.SubImm64(Tmp0, lhs, (int)s64R); DefineGprResult(ins.Dest, Tmp0, true); }
                    else { var lhs = GetGprOrLoad(ins.Src0, Tmp0, true); var rhs = GetGprOrLoad(ins.Src1, Tmp1, true); asm.Sub(true, Tmp0, lhs, rhs); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.MulI64:
                    if (IsConstI64(ins.Src0, out long ma64) && IsConstI64(ins.Src1, out long mb64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, unchecked(ma64 * mb64)); }
                    else { var lhs = GetGprOrLoad(ins.Src0, Tmp0, true); var rhs = GetGprOrLoad(ins.Src1, Tmp1, true); asm.Mul(true, Tmp0, lhs, rhs); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.DivSI64:
                case IrOp.RemSI64:
                {
                    LoadGprInto(ins.Src0, Tmp0, true);
                    LoadGprInto(ins.Src1, Tmp1, true);
                    asm.Cbz(true, Tmp1, lblTrapDivZero);
                    int lblOk = asm.CreateLabel();
                    asm.MovImm64(Tmp2, -1);
                    asm.Cmp(true, Tmp1, Tmp2);
                    asm.BCond(Arm64Cond.Ne, lblOk);
                    asm.MovImm64(Tmp2, long.MinValue);
                    asm.Cmp(true, Tmp0, Tmp2);
                    asm.BCond(Arm64Cond.Eq, lblTrapIntOverflow);
                    asm.BindLabel(lblOk);
                    asm.Sdiv(true, Tmp2, Tmp0, Tmp1);
                    if (ins.Op == IrOp.DivSI64)
                        DefineGprResult(ins.Dest, Tmp2, true);
                    else
                    {
                        asm.Msub(true, Tmp3, Tmp2, Tmp1, Tmp0);
                        DefineGprResult(ins.Dest, Tmp3, true);
                    }
                    break;
                }
                case IrOp.NegI64:
                    if (IsConstI64(ins.Src0, out long na64)) { FreeValueIfDead(ins.Src0); DefineConstI64(ins.Dest, unchecked(-na64)); }
                    else { var s = GetGprOrLoad(ins.Src0, Tmp0, true); asm.Sub(true, Tmp0, Arm64Reg.Xzr, s); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.AndI64:
                    if (IsConstI64(ins.Src0, out long aa64) && IsConstI64(ins.Src1, out long ab64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, aa64 & ab64); }
                    else { var lhs = GetGprOrLoad(ins.Src0, Tmp0, true); var rhs = GetGprOrLoad(ins.Src1, Tmp1, true); asm.And(true, Tmp0, lhs, rhs); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.OrI64:
                    if (IsConstI64(ins.Src0, out long oa64) && IsConstI64(ins.Src1, out long ob64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, oa64 | ob64); }
                    else { var lhs = GetGprOrLoad(ins.Src0, Tmp0, true); var rhs = GetGprOrLoad(ins.Src1, Tmp1, true); asm.Orr(true, Tmp0, lhs, rhs); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.XorI64:
                    if (IsConstI64(ins.Src0, out long xa64) && IsConstI64(ins.Src1, out long xb64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, xa64 ^ xb64); }
                    else { var lhs = GetGprOrLoad(ins.Src0, Tmp0, true); var rhs = GetGprOrLoad(ins.Src1, Tmp1, true); asm.Eor(true, Tmp0, lhs, rhs); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.ShlI64:
                    if (IsConstI64(ins.Src0, out long la64) && IsConstI64(ins.Src1, out long lb64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, la64 << ((int)lb64 & 63)); }
                    else { var lhs = GetGprOrLoad(ins.Src0, Tmp0, true); var rhs = GetGprOrLoad(ins.Src1, Tmp1, true); asm.Lslv(true, Tmp0, lhs, rhs); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.ShrSI64:
                    if (IsConstI64(ins.Src0, out long ra64) && IsConstI64(ins.Src1, out long rb64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, ra64 >> ((int)rb64 & 63)); }
                    else { var lhs = GetGprOrLoad(ins.Src0, Tmp0, true); var rhs = GetGprOrLoad(ins.Src1, Tmp1, true); asm.Asrv(true, Tmp0, lhs, rhs); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.ShrUI64:
                    if (IsConstI64(ins.Src0, out long ua64) && IsConstI64(ins.Src1, out long ub64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, (long)((ulong)ua64 >> ((int)ub64 & 63))); }
                    else { var lhs = GetGprOrLoad(ins.Src0, Tmp0, true); var rhs = GetGprOrLoad(ins.Src1, Tmp1, true); asm.Lsrv(true, Tmp0, lhs, rhs); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;

                // --- F64 ALU (baseline ARMv8.0 hardware instructions via FpTmp0=D0, FpTmp1=D1) ---
                case IrOp.AddF64:
                    if (IsConstF64(ins.Src0, out double fa0) && IsConstF64(ins.Src1, out double fb0)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstF64(ins.Dest, fa0 + fb0); }
                    else { LoadFpInto(ins.Src0, FpTmp0); LoadFpInto(ins.Src1, FpTmp1); asm.Fadd(FpTmp0, FpTmp0, FpTmp1); DefineFpResult(ins.Dest, FpTmp0); }
                    break;
                case IrOp.SubF64:
                    if (IsConstF64(ins.Src0, out double fa1) && IsConstF64(ins.Src1, out double fb1)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstF64(ins.Dest, fa1 - fb1); }
                    else { LoadFpInto(ins.Src0, FpTmp0); LoadFpInto(ins.Src1, FpTmp1); asm.Fsub(FpTmp0, FpTmp0, FpTmp1); DefineFpResult(ins.Dest, FpTmp0); }
                    break;
                case IrOp.MulF64:
                    if (IsConstF64(ins.Src0, out double fa2) && IsConstF64(ins.Src1, out double fb2)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstF64(ins.Dest, fa2 * fb2); }
                    else { LoadFpInto(ins.Src0, FpTmp0); LoadFpInto(ins.Src1, FpTmp1); asm.Fmul(FpTmp0, FpTmp0, FpTmp1); DefineFpResult(ins.Dest, FpTmp0); }
                    break;
                case IrOp.DivF64:
                    if (IsConstF64(ins.Src0, out double fa3) && IsConstF64(ins.Src1, out double fb3)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstF64(ins.Dest, fa3 / fb3); }
                    else { LoadFpInto(ins.Src0, FpTmp0); LoadFpInto(ins.Src1, FpTmp1); asm.Fdiv(FpTmp0, FpTmp0, FpTmp1); DefineFpResult(ins.Dest, FpTmp0); }
                    break;
                case IrOp.NegF64:
                    if (IsConstF64(ins.Src0, out double fn0)) { FreeValueIfDead(ins.Src0); DefineConstF64(ins.Dest, -fn0); }
                    else { LoadFpInto(ins.Src0, FpTmp0); asm.Fneg(FpTmp0, FpTmp0); DefineFpResult(ins.Dest, FpTmp0); }
                    break;
                case IrOp.AbsF64:
                    if (IsConstF64(ins.Src0, out double fabs0)) { FreeValueIfDead(ins.Src0); DefineConstF64(ins.Dest, Math.Abs(fabs0)); }
                    else { LoadFpInto(ins.Src0, FpTmp0); asm.Fabs(FpTmp0, FpTmp0); DefineFpResult(ins.Dest, FpTmp0); }
                    break;
                case IrOp.SqrtF64:  LoadFpInto(ins.Src0, FpTmp0); asm.Fsqrt(FpTmp0, FpTmp0); DefineFpResult(ins.Dest, FpTmp0); break;
                case IrOp.FloorF64: LoadFpInto(ins.Src0, FpTmp0); asm.Frintm(FpTmp0, FpTmp0); DefineFpResult(ins.Dest, FpTmp0); break;
                case IrOp.CeilF64:  LoadFpInto(ins.Src0, FpTmp0); asm.Frintp(FpTmp0, FpTmp0); DefineFpResult(ins.Dest, FpTmp0); break;
                case IrOp.MinF64:
                    LoadFpInto(ins.Src0, FpTmp0); LoadFpInto(ins.Src1, FpTmp1);
                    asm.Fcmp(FpTmp0, FpTmp1);
                    asm.Fcsel(FpTmp0, FpTmp0, FpTmp1, Arm64Cond.Mi);
                    DefineFpResult(ins.Dest, FpTmp0);
                    break;
                case IrOp.MaxF64:
                    LoadFpInto(ins.Src0, FpTmp0); LoadFpInto(ins.Src1, FpTmp1);
                    asm.Fcmp(FpTmp0, FpTmp1);
                    asm.Fcsel(FpTmp0, FpTmp0, FpTmp1, Arm64Cond.Gt);
                    DefineFpResult(ins.Dest, FpTmp0);
                    break;
                case IrOp.SinF64: case IrOp.CosF64: case IrOp.TanF64:
                case IrOp.AsinF64: case IrOp.AcosF64: case IrOp.AtanF64:
                case IrOp.SinhF64: case IrOp.CoshF64: case IrOp.TanhF64:
                case IrOp.ExpF64: case IrOp.LogF64: case IrOp.Log10F64: case IrOp.Log2F64:
                    LoadFpInto(ins.Src0, Arm64FpReg.D0);
                    SpillAllLiveRegs();
                    asm.MovImm64(Arm64Reg.X16, NativeMathTable.GetFunctionPointer(ins.Op));
                    asm.Blr(Arm64Reg.X16);
                    DefineFpResult(ins.Dest, Arm64FpReg.D0);
                    break;
                case IrOp.PowF64:
                case IrOp.Atan2F64:
                    LoadFpInto(ins.Src0, Arm64FpReg.D0);
                    LoadFpInto(ins.Src1, Arm64FpReg.D1);
                    SpillAllLiveRegs();
                    asm.MovImm64(Arm64Reg.X16, NativeMathTable.GetFunctionPointer(ins.Op));
                    asm.Blr(Arm64Reg.X16);
                    DefineFpResult(ins.Dest, Arm64FpReg.D0);
                    break;

                // --- Conversions & Bitcasts ---
                case IrOp.I32ToI64:
                    if (IsConstI32(ins.Src0, out int c32to64)) { FreeValueIfDead(ins.Src0); DefineConstI64(ins.Dest, c32to64); }
                    else { var s = GetGprOrLoad(ins.Src0, Tmp0, false); asm.Sxtw(Tmp0, s); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.I32ToI64U:
                    if (IsConstI32(ins.Src0, out int c32to64u)) { FreeValueIfDead(ins.Src0); DefineConstI64(ins.Dest, (uint)c32to64u); }
                    else { var s = GetGprOrLoad(ins.Src0, Tmp0, false); asm.Mov32(Tmp0, s); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.I64ToI32:
                    if (IsConstI64(ins.Src0, out long c64to32)) { FreeValueIfDead(ins.Src0); DefineConstI32(ins.Dest, (int)c64to32); }
                    else { var s = GetGprOrLoad(ins.Src0, Tmp0, true); asm.Mov32(Tmp0, s); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;
                case IrOp.I32ToF64:        { var s = GetGprOrLoad(ins.Src0, Tmp0, false); asm.Scvtf(false, FpTmp0, s); DefineFpResult(ins.Dest, FpTmp0); break; }
                case IrOp.I64ToF64:        { var s = GetGprOrLoad(ins.Src0, Tmp0, true); asm.Scvtf(true, FpTmp0, s); DefineFpResult(ins.Dest, FpTmp0); break; }
                case IrOp.F64ToI32:        LoadFpInto(ins.Src0, FpTmp0); asm.Fcvtzs(false, Tmp0, FpTmp0); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.F64ToI64:        LoadFpInto(ins.Src0, FpTmp0); asm.Fcvtzs(true, Tmp0, FpTmp0); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.BitCastI64ToF64: { var s = GetGprOrLoad(ins.Src0, Tmp0, true); asm.FmovFromGpr(FpTmp0, s); DefineFpResult(ins.Dest, FpTmp0); break; }
                case IrOp.BitCastF64ToI64: LoadFpInto(ins.Src0, FpTmp0); asm.FmovToGpr(Tmp0, FpTmp0); DefineGprResult(ins.Dest, Tmp0, true); break;

                // --- Comparisons (with fused compare-and-branch + imm12!) ---
                case IrOp.EqI32: case IrOp.NeI32: case IrOp.LtSI32: case IrOp.LeSI32:
                case IrOp.GtSI32: case IrOp.GeSI32: case IrOp.LtUI32: case IrOp.GtUI32:
                {
                    var cond = ins.Op switch
                    {
                        IrOp.EqI32 => Arm64Cond.Eq, IrOp.NeI32 => Arm64Cond.Ne,
                        IrOp.LtSI32 => Arm64Cond.Lt, IrOp.LeSI32 => Arm64Cond.Le,
                        IrOp.GtSI32 => Arm64Cond.Gt, IrOp.GeSI32 => Arm64Cond.Ge,
                        IrOp.LtUI32 => Arm64Cond.Cc, _ => Arm64Cond.Hi,
                    };
                    bool fused = i + 1 < instrs.Length
                        && instrs[i + 1].Op is IrOp.BranchIfTrue or IrOp.BranchIfFalse
                        && instrs[i + 1].Src0 == ins.Dest
                        && vals[ins.Dest].RemainingUses == 1;

                    if (IsConstI32(ins.Src1, out int cmpImm) && (uint)cmpImm <= 4095u)
                    {
                        var lhs = GetGprOrLoad(ins.Src0, Tmp0, false);
                        FreeValueIfDead(ins.Src1);
                        if (fused) SpillAllLiveRegs();
                        asm.CmpImm(false, lhs, cmpImm);
                    }
                    else
                    {
                        var lhs = GetGprOrLoad(ins.Src0, Tmp0, false);
                        var rhs = GetGprOrLoad(ins.Src1, Tmp1, false);
                        if (fused) SpillAllLiveRegs();
                        asm.Cmp(false, lhs, rhs);
                    }

                    if (fused)
                    {
                        ref readonly var br = ref instrs[++i];
                        vals[ins.Dest].RemainingUses = 0;
                        asm.BCond(br.Op == IrOp.BranchIfTrue ? cond : (Arm64Cond)((byte)cond ^ 1), irLabels[br.Src1]);
                    }
                    else
                    {
                        asm.Cset(Tmp0, cond);
                        DefineGprResult(ins.Dest, Tmp0, false);
                    }
                    break;
                }
                case IrOp.EqI64: case IrOp.NeI64: case IrOp.LtSI64: case IrOp.LeSI64:
                case IrOp.GtSI64: case IrOp.GeSI64:
                {
                    var cond = ins.Op switch
                    {
                        IrOp.EqI64 => Arm64Cond.Eq, IrOp.NeI64 => Arm64Cond.Ne,
                        IrOp.LtSI64 => Arm64Cond.Lt, IrOp.LeSI64 => Arm64Cond.Le,
                        IrOp.GtSI64 => Arm64Cond.Gt, _ => Arm64Cond.Ge,
                    };
                    bool fused = i + 1 < instrs.Length
                        && instrs[i + 1].Op is IrOp.BranchIfTrue or IrOp.BranchIfFalse
                        && instrs[i + 1].Src0 == ins.Dest
                        && vals[ins.Dest].RemainingUses == 1;

                    if (IsConstI64(ins.Src1, out long cmpImm64) && (ulong)cmpImm64 <= 4095UL)
                    {
                        var lhs = GetGprOrLoad(ins.Src0, Tmp0, true);
                        FreeValueIfDead(ins.Src1);
                        if (fused) SpillAllLiveRegs();
                        asm.CmpImm(true, lhs, (int)cmpImm64);
                    }
                    else
                    {
                        var lhs = GetGprOrLoad(ins.Src0, Tmp0, true);
                        var rhs = GetGprOrLoad(ins.Src1, Tmp1, true);
                        if (fused) SpillAllLiveRegs();
                        asm.Cmp(true, lhs, rhs);
                    }

                    if (fused)
                    {
                        ref readonly var br = ref instrs[++i];
                        vals[ins.Dest].RemainingUses = 0;
                        asm.BCond(br.Op == IrOp.BranchIfTrue ? cond : (Arm64Cond)((byte)cond ^ 1), irLabels[br.Src1]);
                    }
                    else
                    {
                        asm.Cset(Tmp0, cond);
                        DefineGprResult(ins.Dest, Tmp0, false);
                    }
                    break;
                }
                case IrOp.EqF64: case IrOp.NeF64: case IrOp.LtF64: case IrOp.LeF64: case IrOp.GtF64: case IrOp.GeF64:
                {
                    LoadFpInto(ins.Src0, FpTmp0);
                    LoadFpInto(ins.Src1, FpTmp1);
                    bool fused = i + 1 < instrs.Length
                        && instrs[i + 1].Op is IrOp.BranchIfTrue or IrOp.BranchIfFalse
                        && instrs[i + 1].Src0 == ins.Dest
                        && vals[ins.Dest].RemainingUses == 1;

                    if (fused) SpillAllLiveRegs();

                    Arm64Cond cond;
                    if (ins.Op == IrOp.LeF64)
                    {
                        // FCMP b, a -> GE (ordered b >= a; NaN sets C=1,Z=0,N=0,V=1 so GE is false!)
                        asm.Fcmp(FpTmp1, FpTmp0);
                        cond = Arm64Cond.Ge;
                    }
                    else
                    {
                        asm.Fcmp(FpTmp0, FpTmp1);
                        cond = ins.Op switch
                        {
                            IrOp.EqF64 => Arm64Cond.Eq, // Z=1 (NaN -> Z=0)
                            IrOp.NeF64 => Arm64Cond.Ne, // Z=0 (NaN -> Z=0 -> true!)
                            IrOp.LtF64 => Arm64Cond.Mi, // N=1 (NaN -> N=0)
                            IrOp.GtF64 => Arm64Cond.Gt, // Z=0 && N==V (NaN -> V=1, N=0 -> false)
                            _ => Arm64Cond.Ge,          // N==V (NaN -> false)
                        };
                    }

                    if (fused)
                    {
                        ref readonly var br = ref instrs[++i];
                        vals[ins.Dest].RemainingUses = 0;
                        asm.BCond(br.Op == IrOp.BranchIfTrue ? cond : (Arm64Cond)((byte)cond ^ 1), irLabels[br.Src1]);
                    }
                    else
                    {
                        asm.Cset(Tmp0, cond);
                        DefineGprResult(ins.Dest, Tmp0, false);
                    }
                    break;
                }

                // --- Bounds-Checked Buffers ---
                case IrOp.BufLen:
                {
                    asm.Ldr32(Tmp0, RegCtx, NativeExecContext.OffsetBufferCount);
                    if (ins.Aux <= 4095)
                        asm.CmpImm(false, Tmp0, ins.Aux);
                    else
                    {
                        asm.MovImm32(Tmp1, ins.Aux);
                        asm.Cmp(false, Tmp0, Tmp1);
                    }
                    asm.BCond(Arm64Cond.Ls, lblTrapInvalidBuf);
                    long descOff64 = (long)ins.Aux * NativeBufferDescriptor.StructSize;
                    if (descOff64 + NativeBufferDescriptor.OffsetByteLength <= 16380)
                    {
                        asm.Ldr32(Tmp0, RegBuffers, (int)descOff64 + NativeBufferDescriptor.OffsetByteLength);
                    }
                    else
                    {
                        asm.MovImm64(Tmp4, descOff64);
                        asm.Add(true, Tmp4, RegBuffers, Tmp4);
                        asm.Ldr32(Tmp0, Tmp4, NativeBufferDescriptor.OffsetByteLength);
                    }
                    DefineGprResult(ins.Dest, Tmp0, false);
                    break;
                }
                case IrOp.BufLoadU8:  EmitCheckedBufferAddress(ins.Aux, ins.Src0, 1, false); asm.LdrU8(Tmp0, TmpAddr, 0); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.BufLoadU16: EmitCheckedBufferAddress(ins.Aux, ins.Src0, 2, false); asm.LdrU16(Tmp0, TmpAddr, 0); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.BufLoadI32: EmitCheckedBufferAddress(ins.Aux, ins.Src0, 4, false); asm.Ldr32(Tmp0, TmpAddr, 0); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.BufLoadI64: EmitCheckedBufferAddress(ins.Aux, ins.Src0, 8, false); asm.Ldr64(Tmp0, TmpAddr, 0); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.BufLoadF64: EmitCheckedBufferAddress(ins.Aux, ins.Src0, 8, false); asm.LdrF64(FpTmp0, TmpAddr, 0); DefineFpResult(ins.Dest, FpTmp0); break;

                case IrOp.BufStoreU8:  EmitCheckedBufferAddress(ins.Aux, ins.Src0, 1, true); { var src = GetGprOrLoad(ins.Src1, Tmp0, false); asm.Str8(src, TmpAddr, 0); } break;
                case IrOp.BufStoreU16: EmitCheckedBufferAddress(ins.Aux, ins.Src0, 2, true); { var src = GetGprOrLoad(ins.Src1, Tmp0, false); asm.Str16(src, TmpAddr, 0); } break;
                case IrOp.BufStoreI32: EmitCheckedBufferAddress(ins.Aux, ins.Src0, 4, true); { var src = GetGprOrLoad(ins.Src1, Tmp0, false); asm.Str32(src, TmpAddr, 0); } break;
                case IrOp.BufStoreI64: EmitCheckedBufferAddress(ins.Aux, ins.Src0, 8, true); { var src = GetGprOrLoad(ins.Src1, Tmp0, true); asm.Str64(src, TmpAddr, 0); } break;
                case IrOp.BufStoreF64: EmitCheckedBufferAddress(ins.Aux, ins.Src0, 8, true); LoadFpInto(ins.Src1, FpTmp0); asm.StrF64(FpTmp0, TmpAddr, 0); break;

                // --- Hoisted Bounds-Checked Buffer Windows ---
                case IrOp.CheckBufWindow:
                    EmitCheckedBufferAddress(ins.Aux, ins.Src0, (int)ins.Imm, ins.Src1 != 0);
                    if (ins.Dest >= 0 && vals[ins.Dest].SpOffset > 32760)
                    {
                        asm.Mov64(Tmp0, TmpAddr);
                        DefineGprResult(ins.Dest, Tmp0, true);
                    }
                    else
                    {
                        DefineGprResult(ins.Dest, TmpAddr, true);
                    }
                    break;
                case IrOp.WindowLoadU8:
                {
                    var (b, off) = PrepareWindowAddr(ins.Src0, (int)ins.Imm, 1);
                    asm.LdrU8(Tmp0, b, off);
                    DefineGprResult(ins.Dest, Tmp0, false);
                    break;
                }
                case IrOp.WindowLoadU16:
                {
                    var (b, off) = PrepareWindowAddr(ins.Src0, (int)ins.Imm, 2);
                    asm.LdrU16(Tmp0, b, off);
                    DefineGprResult(ins.Dest, Tmp0, false);
                    break;
                }
                case IrOp.WindowLoadI32:
                {
                    var (b, off) = PrepareWindowAddr(ins.Src0, (int)ins.Imm, 4);
                    asm.Ldr32(Tmp0, b, off);
                    DefineGprResult(ins.Dest, Tmp0, false);
                    break;
                }
                case IrOp.WindowLoadI64:
                {
                    var (b, off) = PrepareWindowAddr(ins.Src0, (int)ins.Imm, 8);
                    asm.Ldr64(Tmp0, b, off);
                    DefineGprResult(ins.Dest, Tmp0, true);
                    break;
                }
                case IrOp.WindowLoadF64:
                {
                    var (b, off) = PrepareWindowAddr(ins.Src0, (int)ins.Imm, 8);
                    asm.LdrF64(FpTmp0, b, off);
                    DefineFpResult(ins.Dest, FpTmp0);
                    break;
                }
                case IrOp.WindowStoreU8:
                {
                    var src = GetGprOrLoad(ins.Src1, Tmp0, false);
                    var (b, off) = PrepareWindowAddr(ins.Src0, (int)ins.Imm, 1);
                    asm.Str8(src, b, off);
                    break;
                }
                case IrOp.WindowStoreU16:
                {
                    var src = GetGprOrLoad(ins.Src1, Tmp0, false);
                    var (b, off) = PrepareWindowAddr(ins.Src0, (int)ins.Imm, 2);
                    asm.Str16(src, b, off);
                    break;
                }
                case IrOp.WindowStoreI32:
                {
                    var src = GetGprOrLoad(ins.Src1, Tmp0, false);
                    var (b, off) = PrepareWindowAddr(ins.Src0, (int)ins.Imm, 4);
                    asm.Str32(src, b, off);
                    break;
                }
                case IrOp.WindowStoreI64:
                {
                    var src = GetGprOrLoad(ins.Src1, Tmp0, true);
                    var (b, off) = PrepareWindowAddr(ins.Src0, (int)ins.Imm, 8);
                    asm.Str64(src, b, off);
                    break;
                }
                case IrOp.WindowStoreF64:
                {
                    LoadFpInto(ins.Src1, FpTmp0);
                    var (b, off) = PrepareWindowAddr(ins.Src0, (int)ins.Imm, 8);
                    asm.StrF64(FpTmp0, b, off);
                    break;
                }

                // --- Constant Data ---
                case IrOp.DataLen:
                    DefineConstI32(ins.Dest, module.ConstData[ins.Aux].Length);
                    break;
                case IrOp.DataLoadU8:
                    if (EmitCheckedDataAddress(ins.Aux, ins.Src0, 1)) { asm.LdrU8(Tmp0, TmpAddr, 0); DefineGprResult(ins.Dest, Tmp0, false); }
                    else DefineConstI32(ins.Dest, 0);
                    break;
                case IrOp.DataLoadU16:
                    if (EmitCheckedDataAddress(ins.Aux, ins.Src0, 2)) { asm.LdrU16(Tmp0, TmpAddr, 0); DefineGprResult(ins.Dest, Tmp0, false); }
                    else DefineConstI32(ins.Dest, 0);
                    break;
                case IrOp.DataLoadI64:
                    if (EmitCheckedDataAddress(ins.Aux, ins.Src0, 8)) { asm.Ldr64(Tmp0, TmpAddr, 0); DefineGprResult(ins.Dest, Tmp0, true); }
                    else DefineConstI64(ins.Dest, 0);
                    break;

                // --- Scan Intrinsics ---
                case IrOp.MatchBytes:
                {
                    LoadGprInto(ins.Src0, Tmp3, false);
                    LoadGprInto(ins.Src1, Tmp1, false);
                    LoadGprInto(ins.Src2, Tmp2, false);
                    SpillAllLiveRegs();
                    asm.Mov32(Tmp3, Tmp3);
                    asm.MovImm32(Tmp4, 32);
                    asm.Lslv(true, Tmp1, Tmp1, Tmp4);
                    asm.Orr(true, Tmp1, Tmp1, Tmp3);
                    asm.MovImm64(Tmp0, ins.Imm);
                    EmitCallBuiltInHelper(BuiltInHelperIndex.MatchBytes);
                    DefineGprResult(ins.Dest, Arm64Reg.X0, false);
                    break;
                }
                case IrOp.CopyDataToBuf:
                {
                    LoadGprInto(ins.Src0, Tmp3, false);
                    LoadGprInto(ins.Src1, Tmp1, false);
                    LoadGprInto(ins.Src2, Tmp2, false);
                    SpillAllLiveRegs();
                    asm.Mov32(Tmp3, Tmp3);
                    asm.MovImm32(Tmp4, 32);
                    asm.Lslv(true, Tmp1, Tmp1, Tmp4);
                    asm.Orr(true, Tmp1, Tmp1, Tmp3);
                    asm.MovImm64(Tmp0, ins.Imm);
                    EmitCallBuiltInHelper(BuiltInHelperIndex.CopyDataToBuf);
                    break;
                }
                case IrOp.FindCharU16:
                case IrOp.FindByteU8:
                    LoadGprInto(ins.Src0, Tmp1, false);
                    LoadGprInto(ins.Src1, Tmp2, false);
                    SpillAllLiveRegs();
                    asm.MovImm32(Tmp0, ins.Aux);
                    EmitCallBuiltInHelper(ins.Op == IrOp.FindCharU16 ? BuiltInHelperIndex.FindCharU16 : BuiltInHelperIndex.FindByteU8);
                    DefineGprResult(ins.Dest, Arm64Reg.X0, false);
                    break;
                case IrOp.FindCharRangeU16:
                case IrOp.SkipCharRangeU16:
                    LoadGprInto(ins.Src0, Tmp1, false);
                    LoadGprInto(ins.Src1, Tmp3, false);
                    LoadGprInto(ins.Src2, Tmp2, false);
                    SpillAllLiveRegs();
                    asm.MovImm32(Tmp0, 0xFFFF);
                    asm.And(false, Tmp3, Tmp3, Tmp0);
                    asm.And(false, Tmp2, Tmp2, Tmp0);
                    asm.MovImm32(Tmp4, 16);
                    asm.Lslv(true, Tmp2, Tmp2, Tmp4);
                    asm.Orr(true, Tmp2, Tmp2, Tmp3);
                    asm.MovImm32(Tmp0, ins.Aux);
                    EmitCallBuiltInHelper(ins.Op == IrOp.FindCharRangeU16 ? BuiltInHelperIndex.FindCharRangeU16 : BuiltInHelperIndex.SkipCharRangeU16);
                    DefineGprResult(ins.Dest, Arm64Reg.X0, false);
                    break;
                case IrOp.FindCharBitmapU16:
                case IrOp.SkipCharBitmapU16:
                    LoadGprInto(ins.Src0, Tmp1, false);
                    SpillAllLiveRegs();
                    asm.MovImm32(Tmp0, ins.Aux);
                    asm.MovImm32(Tmp2, (int)ins.Imm);
                    EmitCallBuiltInHelper(ins.Op == IrOp.FindCharBitmapU16 ? BuiltInHelperIndex.FindCharBitmapU16 : BuiltInHelperIndex.SkipCharBitmapU16);
                    DefineGprResult(ins.Dest, Arm64Reg.X0, false);
                    break;

                // --- Control Flow ---
                case IrOp.Label:
                    SpillAllLiveRegs();
                    asm.BindLabel(irLabels[ins.Src0]);
                    break;
                case IrOp.Jump:
                    SpillAllLiveRegs();
                    if (!(i + 1 < instrs.Length && instrs[i + 1].Op == IrOp.Label && instrs[i + 1].Src0 == ins.Src0))
                        asm.B(irLabels[ins.Src0]);
                    break;
                case IrOp.BranchIfTrue:
                {
                    var condReg = GetGprOrLoad(ins.Src0, Tmp0, false);
                    SpillAllLiveRegs();
                    asm.Cbnz(false, condReg, irLabels[ins.Src1]);
                    break;
                }
                case IrOp.BranchIfFalse:
                {
                    var condReg = GetGprOrLoad(ins.Src0, Tmp0, false);
                    SpillAllLiveRegs();
                    asm.Cbz(false, condReg, irLabels[ins.Src1]);
                    break;
                }
                case IrOp.Switch:
                {
                    var tbl = fn.SwitchTables[ins.Aux];
                    LoadGprInto(ins.Src0, Tmp0, false);
                    SpillAllLiveRegs();
                    if (tbl.TargetLabels.Length <= 4095)
                        asm.CmpImm(false, Tmp0, tbl.TargetLabels.Length);
                    else
                    {
                        asm.MovImm32(Tmp1, tbl.TargetLabels.Length);
                        asm.Cmp(false, Tmp0, Tmp1);
                    }
                    asm.BCond(Arm64Cond.Cs, irLabels[tbl.DefaultLabel]);
                    int tableLabel = asm.CreateLabel();
                    pendingSwitchTables ??= new List<(int, int[])>(2);
                    pendingSwitchTables.Add((tableLabel, tbl.TargetLabels));
                    asm.Mov32(Tmp0, Tmp0);
                    asm.Adr(Tmp2, tableLabel);
                    asm.LdrSwRegLsl2(Tmp3, Tmp2, Tmp0);
                    asm.Add(true, Tmp2, Tmp2, Tmp3);
                    asm.Br(Tmp2);
                    break;
                }
                case IrOp.CheckFuel:
                    asm.Ldr64(Tmp0, RegCtx, NativeExecContext.OffsetFuel);
                    if (ins.Imm >= 0 && ins.Imm <= 4095)
                        asm.SubImm64(Tmp0, Tmp0, (int)ins.Imm);
                    else
                    {
                        asm.MovImm64(Tmp1, ins.Imm);
                        asm.Sub(true, Tmp0, Tmp0, Tmp1);
                    }
                    asm.Str64(Tmp0, RegCtx, NativeExecContext.OffsetFuel);
                    asm.CmpImm(true, Tmp0, 0);
                    asm.BCond(Arm64Cond.Le, lblTrapFuel);
                    break;
                case IrOp.Trap:
                    asm.MovImm32(Tmp0, (int)ins.Imm);
                    asm.Str32(Tmp0, RegCtx, NativeExecContext.OffsetTrapCode);
                    asm.MovImm64(Arm64Reg.X0, 0);
                    if (i != instrs.Length - 1)
                        asm.B(lblEpilogueDec);
                    break;
                case IrOp.Return:
                    if (ins.Src0 >= 0)
                    {
                        if (fn.Signature.ReturnType == IrType.F64) { LoadFpInto(ins.Src0, FpTmp0); asm.FmovToGpr(Arm64Reg.X0, FpTmp0); }
                        else if (fn.Signature.ReturnType == IrType.I64) { LoadGprInto(ins.Src0, Arm64Reg.X0, true); }
                        else { LoadGprInto(ins.Src0, Arm64Reg.X0, false); asm.Sxtw(Arm64Reg.X0, Arm64Reg.X0); }
                    }
                    else
                    {
                        asm.MovImm64(Arm64Reg.X0, 0);
                    }
                    if (i != instrs.Length - 1)
                        asm.B(lblEpilogueDec);
                    break;

                // --- Calls ---
                case IrOp.CallLocal:
                {
                    // CacheGprs (X22..X28) and pinGprPool (X22..X25) are completely disjoint from X0..X4!
                    // So arguments can ALWAYS be loaded straight into X1..X4 without staging through SP!
                    var argIds = fn.CallArgs[ins.Src0].ArgValueIds;
                    for (int a = 0; a < argIds.Length; a++)
                    {
                        int v = argIds[a];
                        var targetReg = (Arm64Reg)(1 + a); // X1..X4
                        var vt = fn.ValueTypes[v];
                        if (vt == IrType.F64) { LoadFpInto(v, FpTmp0); asm.FmovToGpr(targetReg, FpTmp0); }
                        else if (vt == IrType.I64) { LoadGprInto(v, targetReg, true); }
                        else if (IsConstI32(v, out int cArg)) { FreeValueIfDead(v); asm.MovImm64(targetReg, cArg); }
                        else { LoadGprInto(v, targetReg, false); asm.Sxtw(targetReg, targetReg); }
                    }
                    SpillAllLiveRegs();
                    asm.Mov64(Arm64Reg.X0, RegCtx);
                    asm.Bl(funcEntryLabels[ins.Aux]);
                    asm.Ldr32(Tmp4, RegCtx, NativeExecContext.OffsetTrapCode);
                    asm.Cbnz(false, Tmp4, lblEpilogueDec);
                    if (ins.Dest >= 0)
                    {
                        if (ins.ResultType == IrType.F64) { asm.FmovFromGpr(FpTmp0, Arm64Reg.X0); DefineFpResult(ins.Dest, FpTmp0); }
                        else DefineGprResult(ins.Dest, Arm64Reg.X0, ins.ResultType == IrType.I64);
                    }
                    break;
                }
                case IrOp.CallHelper:
                {
                    var argIds = fn.CallArgs[ins.Src0].ArgValueIds;
                    for (int a = 0; a < argIds.Length; a++)
                    {
                        int v = argIds[a];
                        if (fn.ValueTypes[v] == IrType.F64) { LoadFpInto(v, FpTmp0); asm.StrF64(FpTmp0, Arm64Reg.Sp, helperArgsOff + a * 8); }
                        else if (fn.ValueTypes[v] == IrType.I64) { var src = GetGprOrLoad(v, Tmp0, true); asm.Str64(src, Arm64Reg.Sp, helperArgsOff + a * 8); }
                        else { LoadGprInto(v, Tmp0, false); asm.Sxtw(Tmp0, Tmp0); asm.Str64(Tmp0, Arm64Reg.Sp, helperArgsOff + a * 8); }
                    }
                    SpillAllLiveRegs();
                    asm.MovImm32(Tmp0, ins.Aux);
                    asm.Mov64(Tmp1, Arm64Reg.Sp); // &helperArgs[0]
                    asm.MovImm32(Tmp2, argIds.Length);
                    EmitCallBuiltInHelper(BuiltInHelperIndex.DispatchUserHelper);
                    if (ins.Dest >= 0)
                    {
                        if (ins.ResultType == IrType.F64) { asm.FmovFromGpr(FpTmp0, Arm64Reg.X0); DefineFpResult(ins.Dest, FpTmp0); }
                        else DefineGprResult(ins.Dest, Arm64Reg.X0, ins.ResultType == IrType.I64);
                    }
                    break;
                }

                default:
                    throw new NotSupportedException($"Opcode {ins.Op} not supported in Arm64BaselineCompiler.");
            }
        }

        // --- Epilogue ---
        asm.BindLabel(lblEpilogueDec);
        if (needsRecursionGuard)
        {
            asm.Ldr32(Tmp0, RegCtx, NativeExecContext.OffsetRecursionDepth);
            asm.SubImm32(Tmp0, Tmp0, 1);
            asm.Str32(Tmp0, RegCtx, NativeExecContext.OffsetRecursionDepth);
        }

        asm.BindLabel(lblEpilogueNoDec);
        if (localAreaSize > 0)
            asm.Mov64(Arm64Reg.Sp, Arm64Reg.Fp);
        if (savePair27_28) asm.Ldp(Arm64Reg.X27, Arm64Reg.X28, Arm64Reg.Sp, off27_28);
        if (savePair25_26) asm.Ldp(Arm64Reg.X25, Arm64Reg.X26, Arm64Reg.Sp, off25_26);
        if (savePair23_24) asm.Ldp(Arm64Reg.X23, Arm64Reg.X24, Arm64Reg.Sp, off23_24);
        if (savePair21_22) asm.Ldp(Arm64Reg.X21, Arm64Reg.X22, Arm64Reg.Sp, off21_22);
        asm.Ldp(Arm64Reg.X19, Arm64Reg.X20, Arm64Reg.Sp, 16);
        asm.LdpPost(Arm64Reg.Fp, Arm64Reg.Lr, Arm64Reg.Sp, savedRegsSize);
        asm.Ret();

        // --- Trap Stubs (emit only stubs actually referenced by this function!) ---
        void EmitTrapStub(int lbl, TrapKind kind, bool decDepth)
        {
            if (!asm.IsLabelReferenced(lbl)) return;
            asm.BindLabel(lbl);
            asm.MovImm32(Tmp0, (int)kind);
            asm.Str32(Tmp0, RegCtx, NativeExecContext.OffsetTrapCode);
            asm.MovImm64(Arm64Reg.X0, 0);
            asm.B(decDepth ? lblEpilogueDec : lblEpilogueNoDec);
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
        if (pendingSwitchTables is not null)
        {
            for (int k = 0; k < pendingSwitchTables.Count; k++)
            {
                var (tableLabel, targets) = pendingSwitchTables[k];
                asm.Align(4);
                asm.BindLabel(tableLabel);
                int tableBase = asm.Position;
                for (int t = 0; t < targets.Length; t++)
                    asm.EmitI32(asm.GetLabelOffset(irLabels[targets[t]]) - tableBase);
            }
        }
    }
}
