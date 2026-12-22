using MicroJit.Ir;
using MicroJit.Runtime;

namespace MicroJit.Backends.X64;

/// <summary>
/// Specialized x86-64 code generator for trap-free, strictly-acyclic, context-free <c>F64</c> functions
/// using the direct floating-point ABI: <c>double (double a0, double a1, double a2, double a3)</c>.
/// <para>
/// Eliminates <c>NativeExecContext*</c>, callee-saved register pushes/pops, recursion depth checks,
/// trap stubs, and GPR&lt;-&gt;XMM bit-cast marshaling. Uses volatile XMM/GPR registers, zero-copy incoming
/// parameter registers on System V pure leaves, RIP-relative constant pools, fused FP compare-and-branch,
/// and direct native <c>libm</c> calls.
/// </para>
/// </summary>
internal static class X64DirectF64Compiler
{
    private const X64Reg Tmp0 = X64Reg.Rax;
    private const X64Reg Tmp1 = X64Reg.Rcx;
    private const X64Reg Tmp2 = X64Reg.Rdx;
    private const X64Reg Tmp3 = X64Reg.R10;
    private const X64Reg Tmp4 = X64Reg.R11;

    private static readonly X64Reg[] SysVVolatileGprs = [X64Reg.R8, X64Reg.R9, X64Reg.Rsi, X64Reg.Rdi];
    private static readonly X64Reg[] WinVolatileGprs = [X64Reg.R8, X64Reg.R9];

    private static readonly X64Xmm[] SysVPureLeafCacheXmms = [X64Xmm.Xmm4, X64Xmm.Xmm5, X64Xmm.Xmm8, X64Xmm.Xmm9, X64Xmm.Xmm10, X64Xmm.Xmm11];
    private static readonly X64Xmm[] SysVVolatileCacheXmms = [X64Xmm.Xmm2, X64Xmm.Xmm3, X64Xmm.Xmm4, X64Xmm.Xmm5, X64Xmm.Xmm6, X64Xmm.Xmm7];
    private static readonly X64Xmm[] WinVolatileCacheXmms = [X64Xmm.Xmm2, X64Xmm.Xmm3, X64Xmm.Xmm4, X64Xmm.Xmm5];

    private enum ValKind : byte { None, ConstI32, ConstI64, ConstF64, Gpr, Xmm, FixedXmm, ArgXmm, Stack }
    private enum LocalHomeKind : byte { Stack, PinnedGpr, PinnedXmm }

    private struct LocalHome
    {
        public LocalHomeKind Kind;
        public byte Reg;
        public int StackOff;
    }

    private struct ValState
    {
        public ValKind Kind;
        public byte Reg;
        public sbyte Slot;
        public bool MustHome;
        public int StackOff;
        public int RemainingUses;
        public long ConstVal;
    }

    private struct ArgUseCounts
    {
        public int A0, A1, A2, A3;

        public readonly int Get(int idx) => idx switch
        {
            0 => A0,
            1 => A1,
            2 => A2,
            _ => A3,
        };

        public void Add(int idx, int count)
        {
            switch (idx)
            {
                case 0: A0 += count; break;
                case 1: A1 += count; break;
                case 2: A2 += count; break;
                default: A3 += count; break;
            }
        }

        public void Decrement(int idx)
        {
            switch (idx)
            {
                case 0: A0--; break;
                case 1: A1--; break;
                case 2: A2--; break;
                default: A3--; break;
            }
        }
    }

    private static void MarkUse(int v, int instrIdx, ValState[] vals, int[] lastUseIndex)
    {
        if (v < 0) return;
        vals[v].RemainingUses++;
        lastUseIndex[v] = instrIdx;
    }

    private static void ReleaseTracking(
        int v,
        int idx,
        int valCount,
        IrType[] valTypes,
        Span<bool> isTrackedLive,
        int[] lastUseIndex,
        ref int curLiveGprs,
        ref int curLiveXmms)
    {
        if ((uint)v < (uint)valCount && isTrackedLive[v] && lastUseIndex[v] == idx)
        {
            isTrackedLive[v] = false;
            if (valTypes[v] == IrType.F64) curLiveXmms--;
            else curLiveGprs--;
        }
    }

    public static void CompileFunction(
        X64Assembler asm,
        IrFunction fn,
        bool isWindows,
        bool hasSse41,
        bool hasLibmCalls)
    {
        var instrs = fn.Instructions;
        var valTypes = fn.ValueTypes;
        int valCount = valTypes.Length;
        var vals = valCount == 0 ? Array.Empty<ValState>() : new ValState[valCount];
        var lastUseIndex = valCount == 0 ? Array.Empty<int>() : new int[valCount];
        if (valCount > 0) Array.Fill(lastUseIndex, -1);

        // --- Pass 0: Linear liveness, barrier detection, and arg usage ---
        Span<int> defIndex = valCount <= 256 ? stackalloc int[valCount] : new int[valCount];
        defIndex.Fill(-1);

        uint argUsedMask = 0;
        ulong localReadBeforeWrite = 0;
        ulong localInitBeforeRead = 0;
        bool inEntryBlock = true;

        Span<int> barrierPrefix = instrs.Length < 256 ? stackalloc int[instrs.Length + 1] : new int[instrs.Length + 1];
        barrierPrefix[0] = 0;

        for (int i = 0; i < instrs.Length; i++)
        {
            ref readonly var ins = ref instrs[i];
            bool isCall = NativeMathTable.IsTranscendental(ins.Op)
                || (!hasSse41 && ins.Op is IrOp.FloorF64 or IrOp.CeilF64);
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
                case IrOp.Arg: case IrOp.LoadLocal: case IrOp.Label: case IrOp.Jump:
                case IrOp.ConstI32: case IrOp.ConstI64: case IrOp.ConstF64:
                case IrOp.Nop:
                    break;
                case IrOp.BranchIfTrue: case IrOp.BranchIfFalse: case IrOp.Switch: case IrOp.Return:
                    MarkUse(ins.Src0, i, vals, lastUseIndex);
                    break;
                default:
                    MarkUse(ins.Src0, i, vals, lastUseIndex);
                    MarkUse(ins.Src1, i, vals, lastUseIndex);
                    MarkUse(ins.Src2, i, vals, lastUseIndex);
                    break;
            }
        }

        // On SysV pure leaves (no libm calls), keep incoming args directly in Xmm0..Xmm3 with ZERO prologue moves!
        // Dedicated scratch registers Xmm6/Xmm7 avoid clobbering Xmm0..Xmm3, Xmm4..5/Xmm8..11 cache, and Xmm12..15 pinned locals.
        bool keepArgsInIncomingXmms = !isWindows && !hasLibmCalls;
        X64Xmm fpTmp0 = keepArgsInIncomingXmms ? X64Xmm.Xmm6 : X64Xmm.Xmm0;
        X64Xmm fpTmp1 = keepArgsInIncomingXmms ? X64Xmm.Xmm7 : X64Xmm.Xmm1;

        ArgUseCounts argRem = default;
        if (keepArgsInIncomingXmms && fn.LabelCount == 0)
        {
            for (int v = 0; v < valCount; v++)
            {
                int d = defIndex[v];
                if (d >= 0 && instrs[d].Op == IrOp.Arg && vals[v].RemainingUses > 0)
                    argRem.Add(instrs[d].Src0, vals[v].RemainingUses);
            }
        }

        // Allocate stack slots starting above Win64 32-byte shadow space when calling libm.
        int nextSlotOff = (isWindows && hasLibmCalls) ? 32 : 0;

        Span<int> argStackOff = stackalloc int[IrFunctionSignature.MaxParameters];
        argStackOff.Fill(-1);
        if (!keepArgsInIncomingXmms)
        {
            for (int a = 0; a < fn.Signature.Parameters.Length; a++)
            {
                if ((argUsedMask & (1u << a)) != 0)
                {
                    argStackOff[a] = nextSlotOff;
                    nextSlotOff += 8;
                }
            }
        }

        // Pin locals ONLY in volatile registers (zero callee-saved pushes!) and ONLY when !hasLibmCalls.
        var localHomes = fn.Locals.Length == 0 ? Array.Empty<LocalHome>() : new LocalHome[fn.Locals.Length];
        ReadOnlySpan<X64Reg> pinGprPool = hasLibmCalls
            ? []
            : (isWindows ? [X64Reg.R8, X64Reg.R9] : [X64Reg.R8, X64Reg.R9, X64Reg.Rsi, X64Reg.Rdi]);
        ReadOnlySpan<X64Xmm> pinXmmPool = hasLibmCalls
            ? []
            : (isWindows ? [X64Xmm.Xmm4, X64Xmm.Xmm5] : [X64Xmm.Xmm12, X64Xmm.Xmm13, X64Xmm.Xmm14, X64Xmm.Xmm15]);

        int pinnedGprUsed = 0;
        int pinnedXmmUsed = 0;
        uint claimedGprMask = 0;
        uint claimedXmmMask = 0;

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
                localHomes[loc] = new LocalHome { Kind = LocalHomeKind.Stack, StackOff = nextSlotOff };
                nextSlotOff += 8;
            }
        }

        var allGprs = isWindows ? WinVolatileGprs : SysVVolatileGprs;
        X64Reg[] cacheGprs;
        if (pinnedGprUsed == 0)
        {
            cacheGprs = allGprs;
        }
        else
        {
            cacheGprs = new X64Reg[allGprs.Length - pinnedGprUsed];
            int cgIdx = 0;
            for (int r = 0; r < allGprs.Length; r++)
            {
                if ((claimedGprMask & (1u << (int)allGprs[r])) == 0)
                    cacheGprs[cgIdx++] = allGprs[r];
            }
        }

        var allXmms = keepArgsInIncomingXmms
            ? SysVPureLeafCacheXmms
            : (isWindows ? WinVolatileCacheXmms : SysVVolatileCacheXmms);
        int claimedFromCacheXmms = 0;
        if (claimedXmmMask != 0)
        {
            for (int r = 0; r < allXmms.Length; r++)
            {
                if ((claimedXmmMask & (1u << (int)allXmms[r])) != 0)
                    claimedFromCacheXmms++;
            }
        }

        X64Xmm[] cacheXmms;
        if (claimedFromCacheXmms == 0)
        {
            cacheXmms = allXmms;
        }
        else
        {
            cacheXmms = new X64Xmm[allXmms.Length - claimedFromCacheXmms];
            int cxIdx = 0;
            for (int r = 0; r < allXmms.Length; r++)
            {
                if ((claimedXmmMask & (1u << (int)allXmms[r])) == 0)
                    cacheXmms[cxIdx++] = allXmms[r];
            }
        }

        // Determine MustHome values and conservative peak register pressure for zero-frame elision.
        bool anyMustHome = false;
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
                    vals[v].StackOff = nextSlotOff;
                    nextSlotOff += 8;
                    anyMustHome = true;
                }
            }
        }

        int maxLiveGprs = 0;
        int maxLiveXmms = 0;
        int curLiveGprs = 0;
        int curLiveXmms = 0;
        Span<bool> isTrackedLive = valCount <= 256 ? stackalloc bool[valCount] : new bool[valCount];
        isTrackedLive.Clear();

        for (int i = 0; i < instrs.Length; i++)
        {
            ref readonly var ins = ref instrs[i];
            if (ins.Dest >= 0 && vals[ins.Dest].RemainingUses > 0 && !vals[ins.Dest].MustHome)
            {
                bool needsRegSlot = ins.Op is not (IrOp.ConstI32 or IrOp.ConstI64 or IrOp.ConstF64 or IrOp.Arg);
                if (needsRegSlot)
                {
                    isTrackedLive[ins.Dest] = true;
                    if (ins.ResultType == IrType.F64)
                    {
                        curLiveXmms++;
                        if (curLiveXmms > maxLiveXmms) maxLiveXmms = curLiveXmms;
                    }
                    else
                    {
                        curLiveGprs++;
                        if (curLiveGprs > maxLiveGprs) maxLiveGprs = curLiveGprs;
                    }
                }
            }

            if (ins.Src0 >= 0 && ins.Op is not (IrOp.Arg or IrOp.LoadLocal or IrOp.StoreLocal or IrOp.Label or IrOp.Jump))
                ReleaseTracking(ins.Src0, i, valCount, valTypes, isTrackedLive, lastUseIndex, ref curLiveGprs, ref curLiveXmms);
            if (ins.Src1 >= 0 && ins.Op is not (IrOp.BranchIfTrue or IrOp.BranchIfFalse))
                ReleaseTracking(ins.Src1, i, valCount, valTypes, isTrackedLive, lastUseIndex, ref curLiveGprs, ref curLiveXmms);
            if (ins.Src2 >= 0)
                ReleaseTracking(ins.Src2, i, valCount, valTypes, isTrackedLive, lastUseIndex, ref curLiveGprs, ref curLiveXmms);
        }

        bool canElideFrame = !hasLibmCalls && nextSlotOff == 0 && !anyMustHome
            && maxLiveGprs <= cacheGprs.Length && maxLiveXmms <= cacheXmms.Length;

        if (!canElideFrame)
        {
            for (int v = 0; v < valCount; v++)
            {
                int defIdx = defIndex[v];
                if (!vals[v].MustHome && vals[v].RemainingUses > 0
                    && (defIdx < 0 || instrs[defIdx].Op is not (IrOp.Arg or IrOp.ConstI32 or IrOp.ConstI64 or IrOp.ConstF64)))
                {
                    vals[v].StackOff = nextSlotOff;
                    nextSlotOff += 8;
                }
            }
        }

        // At entry RSP % 16 == 8 (call pushed 8-byte return addr).
        // With zero pushes, before calling libm we need (RSP - frameSize) % 16 == 0 => frameSize % 16 == 8.
        int frameSize;
        if (hasLibmCalls)
            frameSize = ((nextSlotOff + 7) & ~15) + 8;
        else if (nextSlotOff > 0)
            frameSize = (nextSlotOff + 7) & ~7;
        else
            frameSize = 0;

        // Labels & lazy constant/jump pools
        var irLabels = fn.LabelCount == 0 ? Array.Empty<int>() : new int[fn.LabelCount];
        for (int l = 0; l < fn.LabelCount; l++) irLabels[l] = asm.CreateLabel();
        int lblEpilogue = asm.CreateLabel();

        Dictionary<long, int>? f64ConstLabels = null;
        List<(long Bits, int LabelId)>? pendingF64Consts = null;
        int absMaskLabel = -1;
        int negMaskLabel = -1;

        int GetF64ConstLabel(long bits)
        {
            if (pendingF64Consts is not null)
            {
                if (f64ConstLabels is not null)
                {
                    if (f64ConstLabels.TryGetValue(bits, out int existing))
                        return existing;
                }
                else
                {
                    for (int k = 0; k < pendingF64Consts.Count; k++)
                    {
                        if (pendingF64Consts[k].Bits == bits)
                            return pendingF64Consts[k].LabelId;
                    }
                }
            }

            int lbl = asm.CreateLabel();
            pendingF64Consts ??= new List<(long, int)>(8);
            pendingF64Consts.Add((bits, lbl));
            if (f64ConstLabels is not null)
            {
                f64ConstLabels[bits] = lbl;
            }
            else if (pendingF64Consts.Count > 16)
            {
                f64ConstLabels = new Dictionary<long, int>(32);
                for (int k = 0; k < pendingF64Consts.Count; k++)
                    f64ConstLabels[pendingF64Consts[k].Bits] = pendingF64Consts[k].LabelId;
            }
            return lbl;
        }

        var gprOwner = cacheGprs.Length == 0 ? Array.Empty<int>() : new int[cacheGprs.Length];
        var xmmOwner = cacheXmms.Length == 0 ? Array.Empty<int>() : new int[cacheXmms.Length];
        if (gprOwner.Length > 0) Array.Fill(gprOwner, -1);
        if (xmmOwner.Length > 0) Array.Fill(xmmOwner, -1);

        List<(int TableLabel, int[] TargetIrLabels)>? pendingSwitchTables = null;
        bool canReuseArgXmmsInPlace = keepArgsInIncomingXmms && fn.LabelCount == 0;

        // --- Ultra-Thin Prologue (ZERO callee-saved pushes, ZERO RBP, ZERO NativeExecContext!) ---
        if (frameSize > 0)
            asm.SubImm64(X64Reg.Rsp, frameSize);

        if (!keepArgsInIncomingXmms)
        {
            for (int a = 0; a < fn.Signature.Parameters.Length; a++)
            {
                if ((argUsedMask & (1u << a)) != 0)
                    asm.MovsdStore(X64Reg.Rsp, argStackOff[a], (X64Xmm)a);
            }
        }

        // Zero-initialize locals that are not unconditionally overwritten in the entry block before any read
        bool zeroedTmp0 = false;
        for (int loc = 0; loc < localHomes.Length; loc++)
        {
            if ((uint)loc < 64 && (localInitBeforeRead & (1UL << loc)) != 0)
                continue;

            ref readonly var lh = ref localHomes[loc];
            if (lh.Kind == LocalHomeKind.PinnedGpr)
                asm.Xor32((X64Reg)lh.Reg, (X64Reg)lh.Reg);
            else if (lh.Kind == LocalHomeKind.PinnedXmm)
                asm.Xorpd((X64Xmm)lh.Reg, (X64Xmm)lh.Reg);
            else
            {
                if (!zeroedTmp0) { asm.Xor32(Tmp0, Tmp0); zeroedTmp0 = true; }
                asm.MovStore64(X64Reg.Rsp, lh.StackOff, Tmp0);
            }
        }

        // --- Register Cache Helpers ---

        void FreeValueIfDead(int v)
        {
            if (v < 0) return;
            vals[v].RemainingUses--;
            if (vals[v].Kind == ValKind.ArgXmm && canReuseArgXmmsInPlace)
            {
                argRem.Decrement(vals[v].Reg);
                return;
            }
            if (vals[v].RemainingUses <= 0)
            {
                if (vals[v].Kind == ValKind.Gpr)
                {
                    int slot = vals[v].Slot;
                    if (slot >= 0 && gprOwner[slot] == v) gprOwner[slot] = -1;
                }
                else if (vals[v].Kind == ValKind.Xmm)
                {
                    int slot = vals[v].Slot;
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
                        asm.MovStore64(X64Reg.Rsp, vals[v].StackOff, cacheGprs[s]);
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
                        asm.MovsdStore(X64Reg.Rsp, vals[v].StackOff, cacheXmms[s]);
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

        bool IsConstF64Bits(int v, out long bits)
        {
            if (vals[v].Kind == ValKind.ConstF64) { bits = vals[v].ConstVal; return true; }
            bits = 0; return false;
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

        void EmitLoadF64Const(X64Xmm target, long bits)
        {
            if (bits == 0)
                asm.Xorpd(target, target);
            else
                asm.MovsdRipLabel(target, GetF64ConstLabel(bits));
        }

        void DefineConstF64(int dest, double imm)
        {
            if (dest < 0 || vals[dest].RemainingUses == 0) return;
            long bits = BitConverter.DoubleToInt64Bits(imm);
            if (vals[dest].MustHome) { EmitLoadF64Const(fpTmp0, bits); DefineXmmResult(dest, fpTmp0); }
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
                    if ((X64Reg)st.Reg != target)
                    {
                        if (is64) asm.Mov64(target, (X64Reg)st.Reg);
                        else asm.Mov32(target, (X64Reg)st.Reg);
                    }
                    break;
                case ValKind.Stack:
                    if (is64) asm.MovLoad64(target, X64Reg.Rsp, st.StackOff);
                    else asm.MovLoad32(target, X64Reg.Rsp, st.StackOff);
                    break;
                default:
                    throw new InvalidOperationException($"Value v{v} invalid kind {st.Kind}.");
            }
            FreeValueIfDead(v);
            return target;
        }

        X64Xmm LoadXmmInto(int v, X64Xmm target)
        {
            ref var st = ref vals[v];
            switch (st.Kind)
            {
                case ValKind.ConstF64:
                    EmitLoadF64Const(target, st.ConstVal);
                    break;
                case ValKind.Xmm:
                case ValKind.FixedXmm:
                case ValKind.ArgXmm:
                    if ((X64Xmm)st.Reg != target)
                        asm.Movsd(target, (X64Xmm)st.Reg);
                    break;
                case ValKind.Stack:
                    asm.MovsdLoad(target, X64Reg.Rsp, st.StackOff);
                    break;
                default:
                    throw new InvalidOperationException($"Value v{v} invalid FP kind {st.Kind}.");
            }
            FreeValueIfDead(v);
            return target;
        }

        X64Xmm GetXmmOrLoad(int v, X64Xmm fallback)
        {
            ref var st = ref vals[v];
            if (st.Kind is ValKind.Xmm or ValKind.FixedXmm or ValKind.ArgXmm)
            {
                var reg = (X64Xmm)st.Reg;
                FreeValueIfDead(v);
                return reg;
            }
            return LoadXmmInto(v, fallback);
        }

        // Picks an XMM register to compute an F64 result directly into, avoiding fpTmp0 -> cacheXmm ping-pong moves.
        X64Xmm PrepareXmmDest(int dest, int curIdx, int lhsVal, int rhsVal, out bool isDirectFixed)
        {
            isDirectFixed = false;
            if (dest < 0 || vals[dest].RemainingUses == 0 || vals[dest].MustHome)
                return fpTmp0;

            int avoidReg = -1;
            if (rhsVal >= 0 && rhsVal != lhsVal && vals[rhsVal].Kind is ValKind.Xmm or ValKind.FixedXmm or ValKind.ArgXmm)
                avoidReg = vals[rhsVal].Reg;

            // 1. If the next instruction immediately returns or stores this single-use value, target Xmm0 / PinnedXmm directly.
            if (vals[dest].RemainingUses == 1 && curIdx + 1 < instrs.Length)
            {
                ref readonly var next = ref instrs[curIdx + 1];
                if (next.Op == IrOp.Return && next.Src0 == dest && avoidReg != (int)X64Xmm.Xmm0)
                {
                    isDirectFixed = true;
                    return X64Xmm.Xmm0;
                }
                if (next.Op == IrOp.StoreLocal && next.Src1 == dest)
                {
                    ref readonly var lh = ref localHomes[next.Src0];
                    if (lh.Kind == LocalHomeKind.PinnedXmm && avoidReg != lh.Reg)
                    {
                        isDirectFixed = true;
                        return (X64Xmm)lh.Reg;
                    }
                }
            }

            // 2. Reuse dying lhs cache register (or dying incoming Xmm0..Xmm3 parameter in straight-line leaves) in place.
            if (lhsVal >= 0)
            {
                var lhsKind = vals[lhsVal].Kind;
                int lhsReg = vals[lhsVal].Reg;
                if (lhsKind == ValKind.Xmm)
                {
                    bool lhsDiesHere = (lhsVal != rhsVal && vals[lhsVal].RemainingUses == 1)
                        || (lhsVal == rhsVal && vals[lhsVal].RemainingUses == 2);
                    if (lhsDiesHere && lhsReg != avoidReg)
                        return (X64Xmm)lhsReg;
                }
                else if (canReuseArgXmmsInPlace)
                {
                    if (lhsKind == ValKind.ArgXmm)
                    {
                        int consumed = (lhsVal == rhsVal || (rhsVal >= 0 && vals[rhsVal].Kind == ValKind.ArgXmm && vals[rhsVal].Reg == lhsReg)) ? 2 : 1;
                        if (argRem.Get(lhsReg) == consumed && lhsReg != avoidReg)
                        {
                            isDirectFixed = true;
                            return (X64Xmm)lhsReg;
                        }
                    }
                    else if (lhsKind == ValKind.FixedXmm && lhsReg < 4 && argRem.Get(lhsReg) == 0)
                    {
                        bool lhsDiesHere = (lhsVal != rhsVal && vals[lhsVal].RemainingUses == 1)
                            || (lhsVal == rhsVal && vals[lhsVal].RemainingUses == 2);
                        if (lhsDiesHere && lhsReg != avoidReg)
                        {
                            isDirectFixed = true;
                            return (X64Xmm)lhsReg;
                        }
                    }
                }
            }

            // 3. Otherwise claim the first free volatile cache XMM that doesn't collide with rhs.
            for (int s = 0; s < cacheXmms.Length; s++)
            {
                if (xmmOwner[s] == -1 && (int)cacheXmms[s] != avoidReg)
                    return cacheXmms[s];
            }

            return fpTmp0;
        }

        void CommitXmmDest(int dest, X64Xmm dstReg, bool isDirectFixed)
        {
            if (dest < 0 || vals[dest].RemainingUses == 0) return;

            if (isDirectFixed)
            {
                vals[dest].Kind = ValKind.FixedXmm;
                vals[dest].Reg = (byte)dstReg;
                return;
            }

            if (!vals[dest].MustHome)
            {
                for (int s = 0; s < cacheXmms.Length; s++)
                {
                    if (cacheXmms[s] == dstReg && xmmOwner[s] == -1)
                    {
                        xmmOwner[s] = dest;
                        vals[dest].Kind = ValKind.Xmm;
                        vals[dest].Reg = (byte)dstReg;
                        vals[dest].Slot = (sbyte)s;
                        return;
                    }
                }
            }

            DefineXmmResult(dest, dstReg);
        }

        bool CanAliasPinnedLocal(int defIdx, int localIdx, int lastUse)
        {
            if (lastUse <= defIdx) return false;
            for (int k = defIdx + 1; k <= lastUse; k++)
            {
                var op = instrs[k].Op;
                if (op is IrOp.Label or IrOp.Jump or IrOp.BranchIfTrue or IrOp.BranchIfFalse or IrOp.Switch)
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
                if (is64) asm.MovStore64(X64Reg.Rsp, vals[dest].StackOff, srcReg);
                else { asm.Movsxd(Tmp4, srcReg); asm.MovStore64(X64Reg.Rsp, vals[dest].StackOff, Tmp4); }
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
                    vals[dest].Slot = (sbyte)s;
                    return;
                }
            }

            asm.MovStore64(X64Reg.Rsp, vals[dest].StackOff, srcReg);
            vals[dest].Kind = ValKind.Stack;
        }

        void DefineXmmResult(int dest, X64Xmm srcXmm)
        {
            if (dest < 0 || vals[dest].RemainingUses == 0) return;

            if (vals[dest].MustHome)
            {
                asm.MovsdStore(X64Reg.Rsp, vals[dest].StackOff, srcXmm);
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
                    vals[dest].Slot = (sbyte)s;
                    return;
                }
            }

            asm.MovsdStore(X64Reg.Rsp, vals[dest].StackOff, srcXmm);
            vals[dest].Kind = ValKind.Stack;
        }

        static X64Cond InvertCond(X64Cond c) => (X64Cond)((byte)c ^ 1);

        // --- Pass 1: Emit instructions ---
        int[]? stackArgOffs = null;
        if (!keepArgsInIncomingXmms)
        {
            stackArgOffs = new int[IrFunctionSignature.MaxParameters];
            argStackOff.CopyTo(stackArgOffs);
        }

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
                        if (keepArgsInIncomingXmms)
                        {
                            vals[ins.Dest].Kind = ValKind.ArgXmm;
                            vals[ins.Dest].Reg = (byte)ins.Src0;
                        }
                        else
                        {
                            vals[ins.Dest].Kind = ValKind.Stack;
                            vals[ins.Dest].StackOff = stackArgOffs![ins.Src0];
                        }
                    }
                    break;
                }

                case IrOp.LoadLocal:
                {
                    ref readonly var lh = ref localHomes[ins.Src0];
                    if (lh.Kind == LocalHomeKind.PinnedGpr)
                        DefineGprResult(ins.Dest, (X64Reg)lh.Reg, ins.ResultType == IrType.I64);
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
                    else if (ins.ResultType == IrType.F64) { asm.MovsdLoad(fpTmp0, X64Reg.Rsp, lh.StackOff); DefineXmmResult(ins.Dest, fpTmp0); }
                    else if (ins.ResultType == IrType.I64) { asm.MovLoad64(Tmp0, X64Reg.Rsp, lh.StackOff); DefineGprResult(ins.Dest, Tmp0, true); }
                    else { asm.MovLoad32(Tmp0, X64Reg.Rsp, lh.StackOff); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;
                }

                case IrOp.StoreLocal:
                {
                    ref readonly var lh = ref localHomes[ins.Src0];
                    var locType = fn.Locals[ins.Src0];
                    if (lh.Kind == LocalHomeKind.PinnedGpr)
                        LoadGprInto(ins.Src1, (X64Reg)lh.Reg, locType == IrType.I64);
                    else if (lh.Kind == LocalHomeKind.PinnedXmm)
                        LoadXmmInto(ins.Src1, (X64Xmm)lh.Reg);
                    else if (locType == IrType.F64) { LoadXmmInto(ins.Src1, fpTmp0); asm.MovsdStore(X64Reg.Rsp, lh.StackOff, fpTmp0); }
                    else if (locType == IrType.I64) { LoadGprInto(ins.Src1, Tmp0, true); asm.MovStore64(X64Reg.Rsp, lh.StackOff, Tmp0); }
                    else { LoadGprInto(ins.Src1, Tmp0, false); asm.MovStore32(X64Reg.Rsp, lh.StackOff, Tmp0); }
                    break;
                }

                // --- I32 ALU (non-trapping) ---
                case IrOp.AddI32:
                    if (IsConstI32(ins.Src0, out int ca32) && IsConstI32(ins.Src1, out int cb32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, unchecked(ca32 + cb32)); }
                    else if (IsConstI32(ins.Src1, out int immR)) { LoadGprInto(ins.Src0, Tmp0, false); FreeValueIfDead(ins.Src1); asm.AddImm32(Tmp0, immR); DefineGprResult(ins.Dest, Tmp0, false); }
                    else if (IsConstI32(ins.Src0, out int immL)) { FreeValueIfDead(ins.Src0); LoadGprInto(ins.Src1, Tmp0, false); asm.AddImm32(Tmp0, immL); DefineGprResult(ins.Dest, Tmp0, false); }
                    else { LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, Tmp1, false); asm.Add32(Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;
                case IrOp.SubI32:
                    if (IsConstI32(ins.Src0, out int sa32) && IsConstI32(ins.Src1, out int sb32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, unchecked(sa32 - sb32)); }
                    else if (IsConstI32(ins.Src1, out int subImm)) { LoadGprInto(ins.Src0, Tmp0, false); FreeValueIfDead(ins.Src1); asm.SubImm32(Tmp0, subImm); DefineGprResult(ins.Dest, Tmp0, false); }
                    else { LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, Tmp1, false); asm.Sub32(Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;
                case IrOp.MulI32:
                    if (IsConstI32(ins.Src0, out int ma32) && IsConstI32(ins.Src1, out int mb32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, unchecked(ma32 * mb32)); }
                    else if (IsConstI32(ins.Src1, out int mulImmR)) { LoadGprInto(ins.Src0, Tmp0, false); FreeValueIfDead(ins.Src1); asm.ImulImm32(Tmp0, Tmp0, mulImmR); DefineGprResult(ins.Dest, Tmp0, false); }
                    else if (IsConstI32(ins.Src0, out int mulImmL)) { FreeValueIfDead(ins.Src0); LoadGprInto(ins.Src1, Tmp0, false); asm.ImulImm32(Tmp0, Tmp0, mulImmL); DefineGprResult(ins.Dest, Tmp0, false); }
                    else { LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, Tmp1, false); asm.Imul32(Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;
                case IrOp.NegI32:
                    if (IsConstI32(ins.Src0, out int na32)) { FreeValueIfDead(ins.Src0); DefineConstI32(ins.Dest, unchecked(-na32)); }
                    else { LoadGprInto(ins.Src0, Tmp0, false); asm.Neg32(Tmp0); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;
                case IrOp.AndI32:
                    if (IsConstI32(ins.Src0, out int aa32) && IsConstI32(ins.Src1, out int ab32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, aa32 & ab32); }
                    else if (IsConstI32(ins.Src1, out int andImmR)) { LoadGprInto(ins.Src0, Tmp0, false); FreeValueIfDead(ins.Src1); asm.AndImm32(Tmp0, andImmR); DefineGprResult(ins.Dest, Tmp0, false); }
                    else if (IsConstI32(ins.Src0, out int andImmL)) { FreeValueIfDead(ins.Src0); LoadGprInto(ins.Src1, Tmp0, false); asm.AndImm32(Tmp0, andImmL); DefineGprResult(ins.Dest, Tmp0, false); }
                    else { LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, Tmp1, false); asm.And32(Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;
                case IrOp.OrI32:
                    if (IsConstI32(ins.Src0, out int oa32) && IsConstI32(ins.Src1, out int ob32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, oa32 | ob32); }
                    else if (IsConstI32(ins.Src1, out int orImmR)) { LoadGprInto(ins.Src0, Tmp0, false); FreeValueIfDead(ins.Src1); asm.OrImm32(Tmp0, orImmR); DefineGprResult(ins.Dest, Tmp0, false); }
                    else if (IsConstI32(ins.Src0, out int orImmL)) { FreeValueIfDead(ins.Src0); LoadGprInto(ins.Src1, Tmp0, false); asm.OrImm32(Tmp0, orImmL); DefineGprResult(ins.Dest, Tmp0, false); }
                    else { LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, Tmp1, false); asm.Or32(Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;
                case IrOp.XorI32:
                    if (IsConstI32(ins.Src0, out int xa32) && IsConstI32(ins.Src1, out int xb32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, xa32 ^ xb32); }
                    else if (IsConstI32(ins.Src1, out int xorImmR)) { LoadGprInto(ins.Src0, Tmp0, false); FreeValueIfDead(ins.Src1); asm.XorImm32(Tmp0, xorImmR); DefineGprResult(ins.Dest, Tmp0, false); }
                    else if (IsConstI32(ins.Src0, out int xorImmL)) { FreeValueIfDead(ins.Src0); LoadGprInto(ins.Src1, Tmp0, false); asm.XorImm32(Tmp0, xorImmL); DefineGprResult(ins.Dest, Tmp0, false); }
                    else { LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, Tmp1, false); asm.Xor32(Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;
                case IrOp.ShlI32:
                    if (IsConstI32(ins.Src0, out int la32) && IsConstI32(ins.Src1, out int lb32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, la32 << (lb32 & 31)); }
                    else if (IsConstI32(ins.Src1, out int shlImm)) { LoadGprInto(ins.Src0, Tmp0, false); FreeValueIfDead(ins.Src1); asm.Shl32Imm(Tmp0, (byte)(shlImm & 31)); DefineGprResult(ins.Dest, Tmp0, false); }
                    else { LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, X64Reg.Rcx, false); asm.Shl32Cl(Tmp0); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;
                case IrOp.ShrSI32:
                    if (IsConstI32(ins.Src0, out int ra32) && IsConstI32(ins.Src1, out int rb32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, ra32 >> (rb32 & 31)); }
                    else if (IsConstI32(ins.Src1, out int sarImm)) { LoadGprInto(ins.Src0, Tmp0, false); FreeValueIfDead(ins.Src1); asm.Sar32Imm(Tmp0, (byte)(sarImm & 31)); DefineGprResult(ins.Dest, Tmp0, false); }
                    else { LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, X64Reg.Rcx, false); asm.Sar32Cl(Tmp0); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;
                case IrOp.ShrUI32:
                    if (IsConstI32(ins.Src0, out int ua32) && IsConstI32(ins.Src1, out int ub32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, (int)((uint)ua32 >> (ub32 & 31))); }
                    else if (IsConstI32(ins.Src1, out int shrImm)) { LoadGprInto(ins.Src0, Tmp0, false); FreeValueIfDead(ins.Src1); asm.Shr32Imm(Tmp0, (byte)(shrImm & 31)); DefineGprResult(ins.Dest, Tmp0, false); }
                    else { LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, X64Reg.Rcx, false); asm.Shr32Cl(Tmp0); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;

                // --- I64 ALU (non-trapping) ---
                case IrOp.AddI64:
                    if (IsConstI64(ins.Src0, out long ca64) && IsConstI64(ins.Src1, out long cb64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, unchecked(ca64 + cb64)); }
                    else if (IsConstI64(ins.Src1, out long a64Imm) && a64Imm >= int.MinValue && a64Imm <= int.MaxValue) { LoadGprInto(ins.Src0, Tmp0, true); FreeValueIfDead(ins.Src1); asm.AddImm64(Tmp0, (int)a64Imm); DefineGprResult(ins.Dest, Tmp0, true); }
                    else if (IsConstI64(ins.Src0, out long a64ImmL) && a64ImmL >= int.MinValue && a64ImmL <= int.MaxValue) { FreeValueIfDead(ins.Src0); LoadGprInto(ins.Src1, Tmp0, true); asm.AddImm64(Tmp0, (int)a64ImmL); DefineGprResult(ins.Dest, Tmp0, true); }
                    else { LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true); asm.Add64(Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.SubI64:
                    if (IsConstI64(ins.Src0, out long sa64) && IsConstI64(ins.Src1, out long sb64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, unchecked(sa64 - sb64)); }
                    else if (IsConstI64(ins.Src1, out long s64Imm) && s64Imm >= int.MinValue && s64Imm <= int.MaxValue) { LoadGprInto(ins.Src0, Tmp0, true); FreeValueIfDead(ins.Src1); asm.SubImm64(Tmp0, (int)s64Imm); DefineGprResult(ins.Dest, Tmp0, true); }
                    else { LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true); asm.Sub64(Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.MulI64:
                    if (IsConstI64(ins.Src0, out long ma64) && IsConstI64(ins.Src1, out long mb64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, unchecked(ma64 * mb64)); }
                    else if (IsConstI64(ins.Src1, out long m64ImmR) && m64ImmR >= int.MinValue && m64ImmR <= int.MaxValue) { LoadGprInto(ins.Src0, Tmp0, true); FreeValueIfDead(ins.Src1); asm.ImulImm64(Tmp0, Tmp0, (int)m64ImmR); DefineGprResult(ins.Dest, Tmp0, true); }
                    else if (IsConstI64(ins.Src0, out long m64ImmL) && m64ImmL >= int.MinValue && m64ImmL <= int.MaxValue) { FreeValueIfDead(ins.Src0); LoadGprInto(ins.Src1, Tmp0, true); asm.ImulImm64(Tmp0, Tmp0, (int)m64ImmL); DefineGprResult(ins.Dest, Tmp0, true); }
                    else { LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true); asm.Imul64(Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.NegI64:
                    if (IsConstI64(ins.Src0, out long na64)) { FreeValueIfDead(ins.Src0); DefineConstI64(ins.Dest, unchecked(-na64)); }
                    else { LoadGprInto(ins.Src0, Tmp0, true); asm.Neg64(Tmp0); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.AndI64:
                    if (IsConstI64(ins.Src0, out long aa64) && IsConstI64(ins.Src1, out long ab64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, aa64 & ab64); }
                    else if (IsConstI64(ins.Src1, out long and64R) && and64R >= int.MinValue && and64R <= int.MaxValue) { LoadGprInto(ins.Src0, Tmp0, true); FreeValueIfDead(ins.Src1); asm.AndImm64(Tmp0, (int)and64R); DefineGprResult(ins.Dest, Tmp0, true); }
                    else if (IsConstI64(ins.Src0, out long and64L) && and64L >= int.MinValue && and64L <= int.MaxValue) { FreeValueIfDead(ins.Src0); LoadGprInto(ins.Src1, Tmp0, true); asm.AndImm64(Tmp0, (int)and64L); DefineGprResult(ins.Dest, Tmp0, true); }
                    else { LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true); asm.And64(Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.OrI64:
                    if (IsConstI64(ins.Src0, out long oa64) && IsConstI64(ins.Src1, out long ob64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, oa64 | ob64); }
                    else if (IsConstI64(ins.Src1, out long or64R) && or64R >= int.MinValue && or64R <= int.MaxValue) { LoadGprInto(ins.Src0, Tmp0, true); FreeValueIfDead(ins.Src1); asm.OrImm64(Tmp0, (int)or64R); DefineGprResult(ins.Dest, Tmp0, true); }
                    else if (IsConstI64(ins.Src0, out long or64L) && or64L >= int.MinValue && or64L <= int.MaxValue) { FreeValueIfDead(ins.Src0); LoadGprInto(ins.Src1, Tmp0, true); asm.OrImm64(Tmp0, (int)or64L); DefineGprResult(ins.Dest, Tmp0, true); }
                    else { LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true); asm.Or64(Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.XorI64:
                    if (IsConstI64(ins.Src0, out long xa64) && IsConstI64(ins.Src1, out long xb64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, xa64 ^ xb64); }
                    else if (IsConstI64(ins.Src1, out long xor64R) && xor64R >= int.MinValue && xor64R <= int.MaxValue) { LoadGprInto(ins.Src0, Tmp0, true); FreeValueIfDead(ins.Src1); asm.XorImm64(Tmp0, (int)xor64R); DefineGprResult(ins.Dest, Tmp0, true); }
                    else if (IsConstI64(ins.Src0, out long xor64L) && xor64L >= int.MinValue && xor64L <= int.MaxValue) { FreeValueIfDead(ins.Src0); LoadGprInto(ins.Src1, Tmp0, true); asm.XorImm64(Tmp0, (int)xor64L); DefineGprResult(ins.Dest, Tmp0, true); }
                    else { LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true); asm.Xor64(Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.ShlI64:
                    if (IsConstI64(ins.Src0, out long la64) && IsConstI64(ins.Src1, out long lb64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, la64 << ((int)lb64 & 63)); }
                    else if (IsConstI64(ins.Src1, out long s64l)) { LoadGprInto(ins.Src0, Tmp0, true); FreeValueIfDead(ins.Src1); asm.Shl64Imm(Tmp0, (byte)((int)s64l & 63)); DefineGprResult(ins.Dest, Tmp0, true); }
                    else { LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, X64Reg.Rcx, true); asm.Shl64Cl(Tmp0); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.ShrSI64:
                    if (IsConstI64(ins.Src0, out long ra64) && IsConstI64(ins.Src1, out long rb64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, ra64 >> ((int)rb64 & 63)); }
                    else if (IsConstI64(ins.Src1, out long s64sar)) { LoadGprInto(ins.Src0, Tmp0, true); FreeValueIfDead(ins.Src1); asm.Sar64Imm(Tmp0, (byte)((int)s64sar & 63)); DefineGprResult(ins.Dest, Tmp0, true); }
                    else { LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, X64Reg.Rcx, true); asm.Sar64Cl(Tmp0); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.ShrUI64:
                    if (IsConstI64(ins.Src0, out long ua64) && IsConstI64(ins.Src1, out long ub64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, (long)((ulong)ua64 >> ((int)ub64 & 63))); }
                    else if (IsConstI64(ins.Src1, out long s64u)) { LoadGprInto(ins.Src0, Tmp0, true); FreeValueIfDead(ins.Src1); asm.Shr64Imm(Tmp0, (byte)((int)s64u & 63)); DefineGprResult(ins.Dest, Tmp0, true); }
                    else { LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, X64Reg.Rcx, true); asm.Shr64Cl(Tmp0); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;

                // --- F64 ALU (compute-in-place dest + constant folding + RIP-relative memory operands) ---
                case IrOp.AddF64:
                    if (IsConstF64(ins.Src0, out double fa0) && IsConstF64(ins.Src1, out double fb0)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstF64(ins.Dest, fa0 + fb0); }
                    else if (IsConstF64Bits(ins.Src1, out long addBitsR)) { var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadXmmInto(ins.Src0, dst); FreeValueIfDead(ins.Src1); asm.AddsdRipLabel(dst, GetF64ConstLabel(addBitsR)); CommitXmmDest(ins.Dest, dst, df); }
                    else if (IsConstF64Bits(ins.Src0, out long addBitsL)) { var dst = PrepareXmmDest(ins.Dest, i, ins.Src1, -1, out bool df); FreeValueIfDead(ins.Src0); LoadXmmInto(ins.Src1, dst); asm.AddsdRipLabel(dst, GetF64ConstLabel(addBitsL)); CommitXmmDest(ins.Dest, dst, df); }
                    else { var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, ins.Src1, out bool df); LoadXmmInto(ins.Src0, dst); var rhs = GetXmmOrLoad(ins.Src1, fpTmp1); asm.Addsd(dst, rhs); CommitXmmDest(ins.Dest, dst, df); }
                    break;
                case IrOp.SubF64:
                    if (IsConstF64(ins.Src0, out double fa1) && IsConstF64(ins.Src1, out double fb1)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstF64(ins.Dest, fa1 - fb1); }
                    else if (IsConstF64Bits(ins.Src1, out long subBitsR)) { var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadXmmInto(ins.Src0, dst); FreeValueIfDead(ins.Src1); asm.SubsdRipLabel(dst, GetF64ConstLabel(subBitsR)); CommitXmmDest(ins.Dest, dst, df); }
                    else { var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, ins.Src1, out bool df); LoadXmmInto(ins.Src0, dst); var rhs = GetXmmOrLoad(ins.Src1, fpTmp1); asm.Subsd(dst, rhs); CommitXmmDest(ins.Dest, dst, df); }
                    break;
                case IrOp.MulF64:
                    if (IsConstF64(ins.Src0, out double fa2) && IsConstF64(ins.Src1, out double fb2)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstF64(ins.Dest, fa2 * fb2); }
                    else if (IsConstF64Bits(ins.Src1, out long mulBitsR)) { var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadXmmInto(ins.Src0, dst); FreeValueIfDead(ins.Src1); asm.MulsdRipLabel(dst, GetF64ConstLabel(mulBitsR)); CommitXmmDest(ins.Dest, dst, df); }
                    else if (IsConstF64Bits(ins.Src0, out long mulBitsL)) { var dst = PrepareXmmDest(ins.Dest, i, ins.Src1, -1, out bool df); FreeValueIfDead(ins.Src0); LoadXmmInto(ins.Src1, dst); asm.MulsdRipLabel(dst, GetF64ConstLabel(mulBitsL)); CommitXmmDest(ins.Dest, dst, df); }
                    else { var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, ins.Src1, out bool df); LoadXmmInto(ins.Src0, dst); var rhs = GetXmmOrLoad(ins.Src1, fpTmp1); asm.Mulsd(dst, rhs); CommitXmmDest(ins.Dest, dst, df); }
                    break;
                case IrOp.DivF64:
                    if (IsConstF64(ins.Src0, out double fa3) && IsConstF64(ins.Src1, out double fb3)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstF64(ins.Dest, fa3 / fb3); }
                    else if (IsConstF64Bits(ins.Src1, out long divBitsR)) { var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadXmmInto(ins.Src0, dst); FreeValueIfDead(ins.Src1); asm.DivsdRipLabel(dst, GetF64ConstLabel(divBitsR)); CommitXmmDest(ins.Dest, dst, df); }
                    else { var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, ins.Src1, out bool df); LoadXmmInto(ins.Src0, dst); var rhs = GetXmmOrLoad(ins.Src1, fpTmp1); asm.Divsd(dst, rhs); CommitXmmDest(ins.Dest, dst, df); }
                    break;
                case IrOp.NegF64:
                {
                    if (IsConstF64(ins.Src0, out double fn0)) { FreeValueIfDead(ins.Src0); DefineConstF64(ins.Dest, -fn0); break; }
                    if (negMaskLabel < 0) negMaskLabel = asm.CreateLabel();
                    var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, -1, out bool df);
                    LoadXmmInto(ins.Src0, dst);
                    asm.XorpdRipLabel(dst, negMaskLabel);
                    CommitXmmDest(ins.Dest, dst, df);
                    break;
                }
                case IrOp.AbsF64:
                {
                    if (IsConstF64(ins.Src0, out double fabs0)) { FreeValueIfDead(ins.Src0); DefineConstF64(ins.Dest, Math.Abs(fabs0)); break; }
                    if (absMaskLabel < 0) absMaskLabel = asm.CreateLabel();
                    var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, -1, out bool df);
                    LoadXmmInto(ins.Src0, dst);
                    asm.AndpdRipLabel(dst, absMaskLabel);
                    CommitXmmDest(ins.Dest, dst, df);
                    break;
                }
                case IrOp.SqrtF64:
                {
                    var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, -1, out bool df);
                    var src = GetXmmOrLoad(ins.Src0, dst);
                    asm.Sqrtsd(dst, src);
                    CommitXmmDest(ins.Dest, dst, df);
                    break;
                }
                case IrOp.FloorF64:
                    if (hasSse41) { var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, -1, out bool df); var src = GetXmmOrLoad(ins.Src0, dst); asm.Roundsd(dst, src, 1); CommitXmmDest(ins.Dest, dst, df); }
                    else
                    {
                        LoadXmmInto(ins.Src0, X64Xmm.Xmm0);
                        SpillAllLiveRegs();
                        asm.MovImm64(Tmp0, NativeMathTable.GetFunctionPointer(IrOp.FloorF64));
                        asm.CallReg(Tmp0);
                        DefineXmmResult(ins.Dest, X64Xmm.Xmm0);
                    }
                    break;
                case IrOp.CeilF64:
                    if (hasSse41) { var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, -1, out bool df); var src = GetXmmOrLoad(ins.Src0, dst); asm.Roundsd(dst, src, 2); CommitXmmDest(ins.Dest, dst, df); }
                    else
                    {
                        LoadXmmInto(ins.Src0, X64Xmm.Xmm0);
                        SpillAllLiveRegs();
                        asm.MovImm64(Tmp0, NativeMathTable.GetFunctionPointer(IrOp.CeilF64));
                        asm.CallReg(Tmp0);
                        DefineXmmResult(ins.Dest, X64Xmm.Xmm0);
                    }
                    break;
                case IrOp.MinF64:
                    if (IsConstF64(ins.Src0, out double minL) && IsConstF64(ins.Src1, out double minR)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstF64(ins.Dest, minL < minR ? minL : minR); }
                    else if (IsConstF64Bits(ins.Src1, out long minBitsR)) { var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadXmmInto(ins.Src0, dst); FreeValueIfDead(ins.Src1); asm.MinsdRipLabel(dst, GetF64ConstLabel(minBitsR)); CommitXmmDest(ins.Dest, dst, df); }
                    else { var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, ins.Src1, out bool df); LoadXmmInto(ins.Src0, dst); var rhs = GetXmmOrLoad(ins.Src1, fpTmp1); asm.Minsd(dst, rhs); CommitXmmDest(ins.Dest, dst, df); }
                    break;
                case IrOp.MaxF64:
                    if (IsConstF64(ins.Src0, out double maxL) && IsConstF64(ins.Src1, out double maxR)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstF64(ins.Dest, maxL > maxR ? maxL : maxR); }
                    else if (IsConstF64Bits(ins.Src1, out long maxBitsR)) { var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadXmmInto(ins.Src0, dst); FreeValueIfDead(ins.Src1); asm.MaxsdRipLabel(dst, GetF64ConstLabel(maxBitsR)); CommitXmmDest(ins.Dest, dst, df); }
                    else { var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, ins.Src1, out bool df); LoadXmmInto(ins.Src0, dst); var rhs = GetXmmOrLoad(ins.Src1, fpTmp1); asm.Maxsd(dst, rhs); CommitXmmDest(ins.Dest, dst, df); }
                    break;

                // --- Direct native libm transcendentals (zero GC transition, xmm0[,xmm1] -> xmm0!) ---
                case IrOp.SinF64: case IrOp.CosF64: case IrOp.TanF64:
                case IrOp.AsinF64: case IrOp.AcosF64: case IrOp.AtanF64:
                case IrOp.SinhF64: case IrOp.CoshF64: case IrOp.TanhF64:
                case IrOp.ExpF64: case IrOp.LogF64: case IrOp.Log10F64: case IrOp.Log2F64:
                {
                    LoadXmmInto(ins.Src0, X64Xmm.Xmm0);
                    SpillAllLiveRegs();
                    asm.MovImm64(Tmp0, NativeMathTable.GetFunctionPointer(ins.Op));
                    asm.CallReg(Tmp0);
                    if (ins.Dest >= 0 && vals[ins.Dest].RemainingUses == 1 && i + 1 < instrs.Length && instrs[i + 1].Op == IrOp.Return && instrs[i + 1].Src0 == ins.Dest)
                        CommitXmmDest(ins.Dest, X64Xmm.Xmm0, isDirectFixed: true);
                    else
                        DefineXmmResult(ins.Dest, X64Xmm.Xmm0);
                    break;
                }
                case IrOp.PowF64:
                case IrOp.Atan2F64:
                {
                    LoadXmmInto(ins.Src0, X64Xmm.Xmm0);
                    LoadXmmInto(ins.Src1, X64Xmm.Xmm1);
                    SpillAllLiveRegs();
                    asm.MovImm64(Tmp0, NativeMathTable.GetFunctionPointer(ins.Op));
                    asm.CallReg(Tmp0);
                    if (ins.Dest >= 0 && vals[ins.Dest].RemainingUses == 1 && i + 1 < instrs.Length && instrs[i + 1].Op == IrOp.Return && instrs[i + 1].Src0 == ins.Dest)
                        CommitXmmDest(ins.Dest, X64Xmm.Xmm0, isDirectFixed: true);
                    else
                        DefineXmmResult(ins.Dest, X64Xmm.Xmm0);
                    break;
                }

                // --- Conversions & Bitcasts ---
                case IrOp.I32ToI64:        LoadGprInto(ins.Src0, Tmp0, false); asm.Movsxd(Tmp0, Tmp0); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.I32ToI64U:       LoadGprInto(ins.Src0, Tmp0, false); asm.Mov32(Tmp0, Tmp0); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.I64ToI32:        LoadGprInto(ins.Src0, Tmp0, true); asm.Mov32(Tmp0, Tmp0); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.I32ToF64:        { LoadGprInto(ins.Src0, Tmp0, false); var dst = PrepareXmmDest(ins.Dest, i, -1, -1, out bool df); asm.Cvtsi2sd32(dst, Tmp0); CommitXmmDest(ins.Dest, dst, df); break; }
                case IrOp.I64ToF64:        { LoadGprInto(ins.Src0, Tmp0, true); var dst = PrepareXmmDest(ins.Dest, i, -1, -1, out bool df); asm.Cvtsi2sd64(dst, Tmp0); CommitXmmDest(ins.Dest, dst, df); break; }
                case IrOp.F64ToI32:        LoadXmmInto(ins.Src0, fpTmp0); asm.Cvttsd2si32(Tmp0, fpTmp0); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.F64ToI64:        LoadXmmInto(ins.Src0, fpTmp0); asm.Cvttsd2si64(Tmp0, fpTmp0); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.BitCastI64ToF64: LoadGprInto(ins.Src0, Tmp0, true); asm.MovqXmmFromGpr(fpTmp0, Tmp0); DefineXmmResult(ins.Dest, fpTmp0); break;
                case IrOp.BitCastF64ToI64: LoadXmmInto(ins.Src0, fpTmp0); asm.MovqGprFromXmm(Tmp0, fpTmp0); DefineGprResult(ins.Dest, Tmp0, true); break;

                // --- Integer Comparisons (with fused compare-and-branch) ---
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
                        LoadGprInto(ins.Src0, Tmp0, false); FreeValueIfDead(ins.Src1);
                        if (fused) SpillAllLiveRegs();
                        asm.CmpImm32(Tmp0, cmpImm);
                    }
                    else
                    {
                        LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, Tmp1, false);
                        if (fused) SpillAllLiveRegs();
                        asm.Cmp32(Tmp0, Tmp1);
                    }

                    if (fused)
                    {
                        ref readonly var br = ref instrs[++i];
                        vals[ins.Dest].RemainingUses = 0;
                        asm.Jcc(br.Op == IrOp.BranchIfTrue ? cond : InvertCond(cond), irLabels[br.Src1]);
                    }
                    else
                    {
                        asm.Setcc(cond, Tmp0); asm.Movzx8To32(Tmp0, Tmp0); DefineGprResult(ins.Dest, Tmp0, false);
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
                        LoadGprInto(ins.Src0, Tmp0, true); FreeValueIfDead(ins.Src1);
                        if (fused) SpillAllLiveRegs();
                        asm.CmpImm64(Tmp0, (int)cmpImm64);
                    }
                    else
                    {
                        LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true);
                        if (fused) SpillAllLiveRegs();
                        asm.Cmp64(Tmp0, Tmp1);
                    }

                    if (fused)
                    {
                        ref readonly var br = ref instrs[++i];
                        vals[ins.Dest].RemainingUses = 0;
                        asm.Jcc(br.Op == IrOp.BranchIfTrue ? cond : InvertCond(cond), irLabels[br.Src1]);
                    }
                    else
                    {
                        asm.Setcc(cond, Tmp0); asm.Movzx8To32(Tmp0, Tmp0); DefineGprResult(ins.Dest, Tmp0, false);
                    }
                    break;
                }

                // --- F64 Comparisons (NaN-safe, RIP-relative const compare, fused compare-and-branch!) ---
                case IrOp.EqF64:
                case IrOp.NeF64:
                {
                    bool isEq = ins.Op == IrOp.EqF64;
                    bool fused = i + 1 < instrs.Length
                        && instrs[i + 1].Op is IrOp.BranchIfTrue or IrOp.BranchIfFalse
                        && instrs[i + 1].Src0 == ins.Dest
                        && vals[ins.Dest].RemainingUses == 1;

                    if (IsConstF64Bits(ins.Src1, out long eqBitsR))
                    {
                        var a = GetXmmOrLoad(ins.Src0, fpTmp0); FreeValueIfDead(ins.Src1);
                        if (fused) SpillAllLiveRegs();
                        asm.UcomisdRipLabel(a, GetF64ConstLabel(eqBitsR));
                    }
                    else if (IsConstF64Bits(ins.Src0, out long eqBitsL))
                    {
                        FreeValueIfDead(ins.Src0); var b = GetXmmOrLoad(ins.Src1, fpTmp0);
                        if (fused) SpillAllLiveRegs();
                        asm.UcomisdRipLabel(b, GetF64ConstLabel(eqBitsL));
                    }
                    else
                    {
                        var a = GetXmmOrLoad(ins.Src0, fpTmp0);
                        var b = GetXmmOrLoad(ins.Src1, fpTmp1);
                        if (fused) SpillAllLiveRegs();
                        asm.Ucomisd(a, b);
                    }

                    if (fused)
                    {
                        ref readonly var br = ref instrs[++i];
                        vals[ins.Dest].RemainingUses = 0;
                        int target = irLabels[br.Src1];
                        bool jumpOnEqual = (isEq && br.Op == IrOp.BranchIfTrue) || (!isEq && br.Op == IrOp.BranchIfFalse);
                        if (jumpOnEqual)
                        {
                            int lblSkip = asm.CreateLabel();
                            asm.Jcc(X64Cond.P, lblSkip);
                            asm.Jcc(X64Cond.E, target);
                            asm.BindLabel(lblSkip);
                        }
                        else
                        {
                            asm.Jcc(X64Cond.P, target);
                            asm.Jcc(X64Cond.NE, target);
                        }
                    }
                    else if (isEq)
                    {
                        asm.Setcc(X64Cond.E, Tmp0); asm.Setcc(X64Cond.NP, Tmp1); asm.And32(Tmp0, Tmp1); asm.Movzx8To32(Tmp0, Tmp0);
                        DefineGprResult(ins.Dest, Tmp0, false);
                    }
                    else
                    {
                        asm.Setcc(X64Cond.NE, Tmp0); asm.Setcc(X64Cond.P, Tmp1); asm.Or32(Tmp0, Tmp1); asm.Movzx8To32(Tmp0, Tmp0);
                        DefineGprResult(ins.Dest, Tmp0, false);
                    }
                    break;
                }
                case IrOp.GtF64:
                case IrOp.GeF64:
                case IrOp.LtF64:
                case IrOp.LeF64:
                {
                    bool swap = ins.Op is IrOp.LtF64 or IrOp.LeF64;
                    var cond = ins.Op is IrOp.GtF64 or IrOp.LtF64 ? X64Cond.A : X64Cond.AE;

                    bool fused = i + 1 < instrs.Length
                        && instrs[i + 1].Op is IrOp.BranchIfTrue or IrOp.BranchIfFalse
                        && instrs[i + 1].Src0 == ins.Dest
                        && vals[ins.Dest].RemainingUses == 1;

                    if (!swap && IsConstF64Bits(ins.Src1, out long cmpBitsR))
                    {
                        var a = GetXmmOrLoad(ins.Src0, fpTmp0); FreeValueIfDead(ins.Src1);
                        if (fused) SpillAllLiveRegs();
                        asm.UcomisdRipLabel(a, GetF64ConstLabel(cmpBitsR));
                    }
                    else if (swap && IsConstF64Bits(ins.Src0, out long cmpBitsL))
                    {
                        FreeValueIfDead(ins.Src0);
                        var b = GetXmmOrLoad(ins.Src1, fpTmp0);
                        if (fused) SpillAllLiveRegs();
                        asm.UcomisdRipLabel(b, GetF64ConstLabel(cmpBitsL));
                    }
                    else
                    {
                        var a = GetXmmOrLoad(ins.Src0, fpTmp0);
                        var b = GetXmmOrLoad(ins.Src1, fpTmp1);
                        if (fused) SpillAllLiveRegs();
                        if (swap) asm.Ucomisd(b, a);
                        else asm.Ucomisd(a, b);
                    }

                    if (fused)
                    {
                        ref readonly var br = ref instrs[++i];
                        vals[ins.Dest].RemainingUses = 0;
                        asm.Jcc(br.Op == IrOp.BranchIfTrue ? cond : InvertCond(cond), irLabels[br.Src1]);
                    }
                    else
                    {
                        asm.Setcc(cond, Tmp0); asm.Movzx8To32(Tmp0, Tmp0); DefineGprResult(ins.Dest, Tmp0, false);
                    }
                    break;
                }

                // --- Strictly-Forward Control Flow ---
                case IrOp.Label:
                    SpillAllLiveRegs();
                    asm.BindLabel(irLabels[ins.Src0]);
                    break;
                case IrOp.Jump:
                    SpillAllLiveRegs();
                    if (!(i + 1 < instrs.Length && instrs[i + 1].Op == IrOp.Label && instrs[i + 1].Src0 == ins.Src0))
                        asm.Jmp(irLabels[ins.Src0]);
                    break;
                case IrOp.BranchIfTrue:
                    LoadGprInto(ins.Src0, Tmp0, false); SpillAllLiveRegs();
                    asm.Test32(Tmp0, Tmp0); asm.Jcc(X64Cond.NE, irLabels[ins.Src1]);
                    break;
                case IrOp.BranchIfFalse:
                    LoadGprInto(ins.Src0, Tmp0, false); SpillAllLiveRegs();
                    asm.Test32(Tmp0, Tmp0); asm.Jcc(X64Cond.E, irLabels[ins.Src1]);
                    break;
                case IrOp.Switch:
                {
                    var tbl = fn.SwitchTables[ins.Aux];
                    LoadGprInto(ins.Src0, Tmp0, false);
                    SpillAllLiveRegs();
                    asm.CmpImm32(Tmp0, tbl.TargetLabels.Length);
                    asm.Jcc(X64Cond.AE, irLabels[tbl.DefaultLabel]);
                    int tableLabel = asm.CreateLabel();
                    pendingSwitchTables ??= new List<(int, int[])>(2);
                    pendingSwitchTables.Add((tableLabel, tbl.TargetLabels));
                    asm.Mov32(Tmp0, Tmp0);
                    asm.LeaRipLabel(Tmp3, tableLabel);
                    asm.MovLoadS32Sib(Tmp4, Tmp3, Tmp0, scaleShift: 2);
                    asm.Add64(Tmp3, Tmp4);
                    asm.JmpReg(Tmp3);
                    break;
                }

                case IrOp.Return:
                    LoadXmmInto(ins.Src0, X64Xmm.Xmm0);
                    if (i != instrs.Length - 1)
                        asm.Jmp(lblEpilogue);
                    break;

                default:
                    throw new NotSupportedException($"Opcode {ins.Op} is not supported in X64DirectF64Compiler.");
            }
        }

        // --- Ultra-Thin Epilogue ---
        asm.BindLabel(lblEpilogue);
        if (frameSize > 0)
            asm.AddImm64(X64Reg.Rsp, frameSize);
        asm.Ret();

        // --- 16-Byte Aligned Vector Sign Masks (for Andpd/Xorpd Abs/Neg) ---
        if (absMaskLabel >= 0 || negMaskLabel >= 0)
        {
            asm.Align(16, 0xCC);
            if (absMaskLabel >= 0)
            {
                asm.BindLabel(absMaskLabel);
                asm.Emit64(0x7FFF_FFFF_FFFF_FFFFL);
                asm.Emit64(0x7FFF_FFFF_FFFF_FFFFL);
            }
            if (negMaskLabel >= 0)
            {
                asm.BindLabel(negMaskLabel);
                asm.Emit64(unchecked((long)0x8000_0000_0000_0000UL));
                asm.Emit64(unchecked((long)0x8000_0000_0000_0000UL));
            }
        }

        // --- 8-Byte Aligned F64 Constant Pool ---
        if (pendingF64Consts is not null)
        {
            asm.Align(8, 0xCC);
            for (int k = 0; k < pendingF64Consts.Count; k++)
            {
                var (bits, lbl) = pendingF64Consts[k];
                asm.BindLabel(lbl);
                asm.Emit64(bits);
            }
        }

        // --- Switch Jump Tables ---
        if (pendingSwitchTables is not null)
        {
            for (int k = 0; k < pendingSwitchTables.Count; k++)
            {
                var (tableLabel, targets) = pendingSwitchTables[k];
                asm.Align(4, 0xCC);
                asm.BindLabel(tableLabel);
                int tableBasePos = asm.Position;
                for (int t = 0; t < targets.Length; t++)
                    asm.Emit32(asm.GetLabelOffset(irLabels[targets[t]]) - tableBasePos);
            }
        }
    }
}
