using MicroJit.Ir;
using MicroJit.Runtime;

namespace MicroJit.Backends.Arm64;

/// <summary>
/// Specialized ARM64 (AArch64) code generator for trap-free, strictly-acyclic, context-free <c>F64</c> functions
/// using the direct AAPCS64 floating-point ABI: <c>double (double a0, double a1, double a2, double a3)</c>.
/// <para>
/// Eliminates <c>NativeExecContext*</c>, callee-saved <c>X19..X28</c> saves/restores, recursion depth checks,
/// trap stubs, and GPR&lt;-&gt;FP <c>fmov</c> marshaling. Pure leaves keep incoming arguments directly in <c>D0..D3</c>
/// with zero stack frame and zero prologue <c>fmov</c>s; functions with transcendentals save only <c>FP/LR</c>
/// and invoke <c>libm</c> directly.
/// </para>
/// </summary>
internal static class Arm64DirectF64Compiler
{
    // Volatile scratch GPRs
    private const Arm64Reg Tmp0 = Arm64Reg.X9;
    private const Arm64Reg Tmp1 = Arm64Reg.X10;
    private const Arm64Reg Tmp2 = Arm64Reg.X11;
    private const Arm64Reg Tmp3 = Arm64Reg.X12;
    private const Arm64Reg Tmp4 = Arm64Reg.X13;
    private const Arm64Reg TmpAddr = Arm64Reg.X14;

    // Volatile allocatable pools (ZERO callee-saved registers!)
    private static readonly Arm64Reg[] VolatileGprs =
    [
        Arm64Reg.X0, Arm64Reg.X1, Arm64Reg.X2, Arm64Reg.X3,
        Arm64Reg.X4, Arm64Reg.X5, Arm64Reg.X6, Arm64Reg.X7,
    ];

    private static readonly Arm64FpReg[] PureLeafCacheFps =
    [
        Arm64FpReg.D4, Arm64FpReg.D5, Arm64FpReg.D6, Arm64FpReg.D7,
        Arm64FpReg.D18, Arm64FpReg.D19,
        Arm64FpReg.D24, Arm64FpReg.D25, Arm64FpReg.D26, Arm64FpReg.D27,
    ];

    private static readonly Arm64FpReg[] LibmCacheFps =
    [
        Arm64FpReg.D2, Arm64FpReg.D3, Arm64FpReg.D4, Arm64FpReg.D5, Arm64FpReg.D6, Arm64FpReg.D7,
        Arm64FpReg.D24, Arm64FpReg.D25, Arm64FpReg.D26, Arm64FpReg.D27,
    ];

    private enum ValKind : byte { None, ConstI32, ConstI64, ConstF64, Gpr, Fp, FixedFp, Stack }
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
        public int SpOffset;
        public int RemainingUses;
        public long ConstVal;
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
        ref int curLiveFps)
    {
        if ((uint)v < (uint)valCount && isTrackedLive[v] && lastUseIndex[v] == idx)
        {
            isTrackedLive[v] = false;
            if (valTypes[v] == IrType.F64) curLiveFps--;
            else curLiveGprs--;
        }
    }

    public static void CompileFunction(Arm64Assembler asm, IrFunction fn, bool hasLibmCalls)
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
            bool isCall = NativeMathTable.IsTranscendental(ins.Op);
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

        // Pure leaves keep incoming args directly in D0..D3 with ZERO prologue fmovs!
        bool keepArgsInIncomingFps = !hasLibmCalls;
        Arm64FpReg fpTmp0 = keepArgsInIncomingFps ? Arm64FpReg.D16 : Arm64FpReg.D0;
        Arm64FpReg fpTmp1 = keepArgsInIncomingFps ? Arm64FpReg.D17 : Arm64FpReg.D1;

        int nextSpOff = 0;
        Span<int> argStackOff = stackalloc int[IrFunctionSignature.MaxParameters];
        argStackOff.Fill(-1);
        if (!keepArgsInIncomingFps)
        {
            for (int a = 0; a < fn.Signature.Parameters.Length; a++)
            {
                if ((argUsedMask & (1u << a)) != 0)
                {
                    argStackOff[a] = nextSpOff;
                    nextSpOff += 8;
                }
            }
        }

        var localHomes = fn.Locals.Length == 0 ? Array.Empty<LocalHome>() : new LocalHome[fn.Locals.Length];
        ReadOnlySpan<Arm64Reg> pinGprPool = hasLibmCalls ? [] : [Arm64Reg.X0, Arm64Reg.X1, Arm64Reg.X2, Arm64Reg.X3];
        ReadOnlySpan<Arm64FpReg> pinFpPool = hasLibmCalls ? [] : [Arm64FpReg.D20, Arm64FpReg.D21, Arm64FpReg.D22, Arm64FpReg.D23];
        int pinGprIdx = 0, pinFpIdx = 0;
        uint claimedGprMask = 0;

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

        Arm64Reg[] cacheGprs;
        if (pinGprIdx == 0)
        {
            cacheGprs = VolatileGprs;
        }
        else
        {
            cacheGprs = new Arm64Reg[VolatileGprs.Length - pinGprIdx];
            int cgIdx = 0;
            for (int r = 0; r < VolatileGprs.Length; r++)
            {
                if ((claimedGprMask & (1u << (int)VolatileGprs[r])) == 0)
                    cacheGprs[cgIdx++] = VolatileGprs[r];
            }
        }

        var cacheFps = keepArgsInIncomingFps ? PureLeafCacheFps : LibmCacheFps;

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
                    vals[v].SpOffset = nextSpOff;
                    nextSpOff += 8;
                    anyMustHome = true;
                }
            }
        }

        int maxLiveGprs = 0, maxLiveFps = 0, curLiveGprs = 0, curLiveFps = 0;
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
                        curLiveFps++;
                        if (curLiveFps > maxLiveFps) maxLiveFps = curLiveFps;
                    }
                    else
                    {
                        curLiveGprs++;
                        if (curLiveGprs > maxLiveGprs) maxLiveGprs = curLiveGprs;
                    }
                }
            }

            if (ins.Src0 >= 0 && ins.Op is not (IrOp.Arg or IrOp.LoadLocal or IrOp.StoreLocal or IrOp.Label or IrOp.Jump))
                ReleaseTracking(ins.Src0, i, valCount, valTypes, isTrackedLive, lastUseIndex, ref curLiveGprs, ref curLiveFps);
            if (ins.Src1 >= 0 && ins.Op is not (IrOp.BranchIfTrue or IrOp.BranchIfFalse))
                ReleaseTracking(ins.Src1, i, valCount, valTypes, isTrackedLive, lastUseIndex, ref curLiveGprs, ref curLiveFps);
            if (ins.Src2 >= 0)
                ReleaseTracking(ins.Src2, i, valCount, valTypes, isTrackedLive, lastUseIndex, ref curLiveGprs, ref curLiveFps);
        }

        bool canElideFrame = !hasLibmCalls && nextSpOff == 0 && !anyMustHome
            && maxLiveGprs <= cacheGprs.Length && maxLiveFps <= cacheFps.Length;

        if (!canElideFrame)
        {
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
        }

        int localAreaSize = nextSpOff > 0 ? (nextSpOff + 15) & ~15 : 0;

        var irLabels = fn.LabelCount == 0 ? Array.Empty<int>() : new int[fn.LabelCount];
        for (int l = 0; l < fn.LabelCount; l++) irLabels[l] = asm.CreateLabel();
        int lblEpilogue = asm.CreateLabel();

        var gprOwner = cacheGprs.Length == 0 ? Array.Empty<int>() : new int[cacheGprs.Length];
        var fpOwner = cacheFps.Length == 0 ? Array.Empty<int>() : new int[cacheFps.Length];
        if (gprOwner.Length > 0) Array.Fill(gprOwner, -1);
        if (fpOwner.Length > 0) Array.Fill(fpOwner, -1);

        List<(int TableLabel, int[] TargetIrLabels)>? pendingSwitchTables = null;

        // --- Ultra-Thin Prologue (ZERO X19..X28 saves, ZERO NativeExecContext!) ---
        if (hasLibmCalls)
        {
            asm.StpPre(Arm64Reg.Fp, Arm64Reg.Lr, Arm64Reg.Sp, -16);
            asm.Mov64(Arm64Reg.Fp, Arm64Reg.Sp);
        }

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

        if (!keepArgsInIncomingFps)
        {
            for (int a = 0; a < fn.Signature.Parameters.Length; a++)
            {
                if ((argUsedMask & (1u << a)) != 0)
                    StoreStackF64((Arm64FpReg)a, argStackOff[a]);
            }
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

        // --- Stack Helpers ---
        void LoadStack64(Arm64Reg dst, int spOff)
        {
            if (spOff <= 32760) { asm.Ldr64(dst, Arm64Reg.Sp, spOff); return; }
            asm.MovImm64(TmpAddr, spOff);
            asm.AddSp(TmpAddr, Arm64Reg.Sp, TmpAddr);
            asm.Ldr64(dst, TmpAddr, 0);
        }

        void LoadStack32(Arm64Reg dst, int spOff)
        {
            if (spOff <= 16380) { asm.Ldr32(dst, Arm64Reg.Sp, spOff); return; }
            asm.MovImm64(TmpAddr, spOff);
            asm.AddSp(TmpAddr, Arm64Reg.Sp, TmpAddr);
            asm.Ldr32(dst, TmpAddr, 0);
        }

        void LoadStackF64(Arm64FpReg dst, int spOff)
        {
            if (spOff <= 32760) { asm.LdrF64(dst, Arm64Reg.Sp, spOff); return; }
            asm.MovImm64(TmpAddr, spOff);
            asm.AddSp(TmpAddr, Arm64Reg.Sp, TmpAddr);
            asm.LdrF64(dst, TmpAddr, 0);
        }

        void StoreStack64(Arm64Reg src, int spOff)
        {
            if (spOff <= 32760) { asm.Str64(src, Arm64Reg.Sp, spOff); return; }
            asm.MovImm64(TmpAddr, spOff);
            asm.AddSp(TmpAddr, Arm64Reg.Sp, TmpAddr);
            asm.Str64(src, TmpAddr, 0);
        }

        void StoreStack32(Arm64Reg src, int spOff)
        {
            if (spOff <= 16380) { asm.Str32(src, Arm64Reg.Sp, spOff); return; }
            asm.MovImm64(TmpAddr, spOff);
            asm.AddSp(TmpAddr, Arm64Reg.Sp, TmpAddr);
            asm.Str32(src, TmpAddr, 0);
        }

        void StoreStackF64(Arm64FpReg src, int spOff)
        {
            if (spOff <= 32760) { asm.StrF64(src, Arm64Reg.Sp, spOff); return; }
            asm.MovImm64(TmpAddr, spOff);
            asm.AddSp(TmpAddr, Arm64Reg.Sp, TmpAddr);
            asm.StrF64(src, TmpAddr, 0);
        }

        // --- Register Cache Helpers ---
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
                if (bits == 0) asm.FmovFromGpr(fpTmp0, Arm64Reg.Xzr);
                else { asm.MovImm64(Tmp0, bits); asm.FmovFromGpr(fpTmp0, Tmp0); }
                DefineFpResult(dest, fpTmp0);
            }
            else
            {
                vals[dest].Kind = ValKind.ConstF64;
                vals[dest].ConstVal = bits;
            }
        }

        Arm64Reg LoadGprInto(int v, Arm64Reg target, bool is64)
        {
            ref var st = ref vals[v];
            switch (st.Kind)
            {
                case ValKind.ConstI32: asm.MovImm32(target, (int)st.ConstVal); break;
                case ValKind.ConstI64: asm.MovImm64(target, st.ConstVal); break;
                case ValKind.Gpr:
                    if (is64) asm.Mov64(target, (Arm64Reg)st.Reg);
                    else if ((Arm64Reg)st.Reg != target) asm.Mov32(target, (Arm64Reg)st.Reg);
                    break;
                case ValKind.Stack:
                    if (is64) LoadStack64(target, st.SpOffset);
                    else LoadStack32(target, st.SpOffset);
                    break;
                default:
                    throw new InvalidOperationException($"ARM64 DirectF64 value v{v} invalid kind {st.Kind}.");
            }
            FreeValueIfDead(v);
            return target;
        }

        Arm64Reg GetGprOrLoad(int v, Arm64Reg fallback, bool is64)
        {
            ref var st = ref vals[v];
            if (st.Kind == ValKind.Gpr)
            {
                var reg = (Arm64Reg)st.Reg;
                FreeValueIfDead(v);
                return reg;
            }
            return LoadGprInto(v, fallback, is64);
        }

        Arm64FpReg LoadFpInto(int v, Arm64FpReg target)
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
                    throw new InvalidOperationException($"ARM64 DirectF64 FP value v{v} invalid kind {st.Kind}.");
            }
            FreeValueIfDead(v);
            return target;
        }

        Arm64FpReg GetFpOrLoad(int v, Arm64FpReg fallback)
        {
            ref var st = ref vals[v];
            if (st.Kind is ValKind.Fp or ValKind.FixedFp)
            {
                var reg = (Arm64FpReg)st.Reg;
                FreeValueIfDead(v);
                return reg;
            }
            return LoadFpInto(v, fallback);
        }

        // Selects a 3-operand ARM64 FP destination register AFTER source operands have been loaded/released,
        // eliminating register-to-register fmov ping-ponging completely!
        Arm64FpReg SelectFpDest(int dest, int curIdx, out bool isDirectFixed, out int claimedSlot)
        {
            isDirectFixed = false;
            claimedSlot = -1;
            if (dest < 0 || vals[dest].RemainingUses == 0 || vals[dest].MustHome)
                return fpTmp0;

            if (vals[dest].RemainingUses == 1 && curIdx + 1 < instrs.Length)
            {
                ref readonly var next = ref instrs[curIdx + 1];
                if (next.Op == IrOp.Return && next.Src0 == dest)
                {
                    isDirectFixed = true;
                    return Arm64FpReg.D0;
                }
                if (next.Op == IrOp.StoreLocal && next.Src1 == dest)
                {
                    ref readonly var lh = ref localHomes[next.Src0];
                    if (lh.Kind == LocalHomeKind.PinnedFp)
                    {
                        isDirectFixed = true;
                        return (Arm64FpReg)lh.Reg;
                    }
                }
            }

            for (int s = 0; s < cacheFps.Length; s++)
            {
                if (fpOwner[s] == -1)
                {
                    claimedSlot = s;
                    return cacheFps[s];
                }
            }

            return fpTmp0;
        }

        void CommitFpDest(int dest, Arm64FpReg dstReg, bool isDirectFixed, int claimedSlot)
        {
            if (dest < 0 || vals[dest].RemainingUses == 0) return;

            if (isDirectFixed)
            {
                vals[dest].Kind = ValKind.FixedFp;
                vals[dest].Reg = (byte)dstReg;
                return;
            }

            if (claimedSlot >= 0)
            {
                fpOwner[claimedSlot] = dest;
                vals[dest].Kind = ValKind.Fp;
                vals[dest].Reg = (byte)dstReg;
                vals[dest].Slot = (sbyte)claimedSlot;
                return;
            }

            DefineFpResult(dest, dstReg);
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

        int[]? stackArgOffs = null;
        if (!keepArgsInIncomingFps)
        {
            stackArgOffs = new int[IrFunctionSignature.MaxParameters];
            argStackOff.CopyTo(stackArgOffs);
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
                        if (keepArgsInIncomingFps)
                        {
                            vals[ins.Dest].Kind = ValKind.FixedFp;
                            vals[ins.Dest].Reg = (byte)ins.Src0;
                        }
                        else
                        {
                            vals[ins.Dest].Kind = ValKind.Stack;
                            vals[ins.Dest].SpOffset = stackArgOffs![ins.Src0];
                        }
                    }
                    break;
                }

                case IrOp.LoadLocal:
                {
                    ref readonly var lh = ref localHomes[ins.Src0];
                    if (lh.Kind == LocalHomeKind.PinnedGpr) DefineGprResult(ins.Dest, (Arm64Reg)lh.Reg, ins.ResultType == IrType.I64);
                    else if (lh.Kind == LocalHomeKind.PinnedFp) DefineFpResult(ins.Dest, (Arm64FpReg)lh.Reg);
                    else if (ins.ResultType == IrType.F64)
                    {
                        var dst = SelectFpDest(ins.Dest, i, out bool df, out int slot);
                        LoadStackF64(dst, lh.SpOffset);
                        CommitFpDest(ins.Dest, dst, df, slot);
                    }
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
                    else if (t == IrType.F64) { var src = GetFpOrLoad(ins.Src1, fpTmp0); StoreStackF64(src, lh.SpOffset); }
                    else if (t == IrType.I64) { var src = GetGprOrLoad(ins.Src1, Tmp0, true); StoreStack64(src, lh.SpOffset); }
                    else { var src = GetGprOrLoad(ins.Src1, Tmp0, false); StoreStack32(src, lh.SpOffset); }
                    break;
                }

                // --- I32 ALU (non-trapping, constant folding + imm12) ---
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

                // --- I64 ALU (non-trapping, constant folding + imm12) ---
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

                // --- F64 ALU (direct 3-operand hardware instructions into final destination register!) ---
                case IrOp.AddF64:
                    if (IsConstF64(ins.Src0, out double fa0) && IsConstF64(ins.Src1, out double fb0)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstF64(ins.Dest, fa0 + fb0); }
                    else { var a = GetFpOrLoad(ins.Src0, fpTmp0); var b = GetFpOrLoad(ins.Src1, fpTmp1); var dst = SelectFpDest(ins.Dest, i, out bool df, out int slot); asm.Fadd(dst, a, b); CommitFpDest(ins.Dest, dst, df, slot); }
                    break;
                case IrOp.SubF64:
                    if (IsConstF64(ins.Src0, out double fa1) && IsConstF64(ins.Src1, out double fb1)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstF64(ins.Dest, fa1 - fb1); }
                    else { var a = GetFpOrLoad(ins.Src0, fpTmp0); var b = GetFpOrLoad(ins.Src1, fpTmp1); var dst = SelectFpDest(ins.Dest, i, out bool df, out int slot); asm.Fsub(dst, a, b); CommitFpDest(ins.Dest, dst, df, slot); }
                    break;
                case IrOp.MulF64:
                    if (IsConstF64(ins.Src0, out double fa2) && IsConstF64(ins.Src1, out double fb2)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstF64(ins.Dest, fa2 * fb2); }
                    else { var a = GetFpOrLoad(ins.Src0, fpTmp0); var b = GetFpOrLoad(ins.Src1, fpTmp1); var dst = SelectFpDest(ins.Dest, i, out bool df, out int slot); asm.Fmul(dst, a, b); CommitFpDest(ins.Dest, dst, df, slot); }
                    break;
                case IrOp.DivF64:
                    if (IsConstF64(ins.Src0, out double fa3) && IsConstF64(ins.Src1, out double fb3)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstF64(ins.Dest, fa3 / fb3); }
                    else { var a = GetFpOrLoad(ins.Src0, fpTmp0); var b = GetFpOrLoad(ins.Src1, fpTmp1); var dst = SelectFpDest(ins.Dest, i, out bool df, out int slot); asm.Fdiv(dst, a, b); CommitFpDest(ins.Dest, dst, df, slot); }
                    break;
                case IrOp.NegF64:
                    if (IsConstF64(ins.Src0, out double fn0)) { FreeValueIfDead(ins.Src0); DefineConstF64(ins.Dest, -fn0); }
                    else { var a = GetFpOrLoad(ins.Src0, fpTmp0); var dst = SelectFpDest(ins.Dest, i, out bool df, out int slot); asm.Fneg(dst, a); CommitFpDest(ins.Dest, dst, df, slot); }
                    break;
                case IrOp.AbsF64:
                    if (IsConstF64(ins.Src0, out double fabs0)) { FreeValueIfDead(ins.Src0); DefineConstF64(ins.Dest, Math.Abs(fabs0)); }
                    else { var a = GetFpOrLoad(ins.Src0, fpTmp0); var dst = SelectFpDest(ins.Dest, i, out bool df, out int slot); asm.Fabs(dst, a); CommitFpDest(ins.Dest, dst, df, slot); }
                    break;
                case IrOp.SqrtF64:  { var a = GetFpOrLoad(ins.Src0, fpTmp0); var dst = SelectFpDest(ins.Dest, i, out bool df, out int slot); asm.Fsqrt(dst, a); CommitFpDest(ins.Dest, dst, df, slot); break; }
                case IrOp.FloorF64: { var a = GetFpOrLoad(ins.Src0, fpTmp0); var dst = SelectFpDest(ins.Dest, i, out bool df, out int slot); asm.Frintm(dst, a); CommitFpDest(ins.Dest, dst, df, slot); break; }
                case IrOp.CeilF64:  { var a = GetFpOrLoad(ins.Src0, fpTmp0); var dst = SelectFpDest(ins.Dest, i, out bool df, out int slot); asm.Frintp(dst, a); CommitFpDest(ins.Dest, dst, df, slot); break; }
                case IrOp.MinF64:
                {
                    var a = GetFpOrLoad(ins.Src0, fpTmp0);
                    var b = GetFpOrLoad(ins.Src1, fpTmp1);
                    var dst = SelectFpDest(ins.Dest, i, out bool df, out int slot);
                    asm.Fcmp(a, b);
                    asm.Fcsel(dst, a, b, Arm64Cond.Mi);
                    CommitFpDest(ins.Dest, dst, df, slot);
                    break;
                }
                case IrOp.MaxF64:
                {
                    var a = GetFpOrLoad(ins.Src0, fpTmp0);
                    var b = GetFpOrLoad(ins.Src1, fpTmp1);
                    var dst = SelectFpDest(ins.Dest, i, out bool df, out int slot);
                    asm.Fcmp(a, b);
                    asm.Fcsel(dst, a, b, Arm64Cond.Gt);
                    CommitFpDest(ins.Dest, dst, df, slot);
                    break;
                }

                // --- Direct native libm transcendentals (D0[,D1] -> D0) ---
                case IrOp.SinF64: case IrOp.CosF64: case IrOp.TanF64:
                case IrOp.AsinF64: case IrOp.AcosF64: case IrOp.AtanF64:
                case IrOp.SinhF64: case IrOp.CoshF64: case IrOp.TanhF64:
                case IrOp.ExpF64: case IrOp.LogF64: case IrOp.Log10F64: case IrOp.Log2F64:
                    LoadFpInto(ins.Src0, Arm64FpReg.D0);
                    SpillAllLiveRegs();
                    asm.MovImm64(Arm64Reg.X16, NativeMathTable.GetFunctionPointer(ins.Op));
                    asm.Blr(Arm64Reg.X16);
                    if (ins.Dest >= 0 && vals[ins.Dest].RemainingUses == 1 && i + 1 < instrs.Length && instrs[i + 1].Op == IrOp.Return && instrs[i + 1].Src0 == ins.Dest)
                        CommitFpDest(ins.Dest, Arm64FpReg.D0, isDirectFixed: true, claimedSlot: -1);
                    else
                        DefineFpResult(ins.Dest, Arm64FpReg.D0);
                    break;
                case IrOp.PowF64:
                case IrOp.Atan2F64:
                    LoadFpInto(ins.Src0, Arm64FpReg.D0);
                    LoadFpInto(ins.Src1, Arm64FpReg.D1);
                    SpillAllLiveRegs();
                    asm.MovImm64(Arm64Reg.X16, NativeMathTable.GetFunctionPointer(ins.Op));
                    asm.Blr(Arm64Reg.X16);
                    if (ins.Dest >= 0 && vals[ins.Dest].RemainingUses == 1 && i + 1 < instrs.Length && instrs[i + 1].Op == IrOp.Return && instrs[i + 1].Src0 == ins.Dest)
                        CommitFpDest(ins.Dest, Arm64FpReg.D0, isDirectFixed: true, claimedSlot: -1);
                    else
                        DefineFpResult(ins.Dest, Arm64FpReg.D0);
                    break;

                // --- Conversions & Bitcasts ---
                case IrOp.I32ToI64:        { var s = GetGprOrLoad(ins.Src0, Tmp0, false); asm.Sxtw(Tmp0, s); DefineGprResult(ins.Dest, Tmp0, true); break; }
                case IrOp.I32ToI64U:       { var s = GetGprOrLoad(ins.Src0, Tmp0, false); asm.Mov32(Tmp0, s); DefineGprResult(ins.Dest, Tmp0, true); break; }
                case IrOp.I64ToI32:        { var s = GetGprOrLoad(ins.Src0, Tmp0, true); asm.Mov32(Tmp0, s); DefineGprResult(ins.Dest, Tmp0, false); break; }
                case IrOp.I32ToF64:        { var s = GetGprOrLoad(ins.Src0, Tmp0, false); var dst = SelectFpDest(ins.Dest, i, out bool df, out int slot); asm.Scvtf(false, dst, s); CommitFpDest(ins.Dest, dst, df, slot); break; }
                case IrOp.I64ToF64:        { var s = GetGprOrLoad(ins.Src0, Tmp0, true); var dst = SelectFpDest(ins.Dest, i, out bool df, out int slot); asm.Scvtf(true, dst, s); CommitFpDest(ins.Dest, dst, df, slot); break; }
                case IrOp.F64ToI32:        { var a = GetFpOrLoad(ins.Src0, fpTmp0); asm.Fcvtzs(false, Tmp0, a); DefineGprResult(ins.Dest, Tmp0, false); break; }
                case IrOp.F64ToI64:        { var a = GetFpOrLoad(ins.Src0, fpTmp0); asm.Fcvtzs(true, Tmp0, a); DefineGprResult(ins.Dest, Tmp0, true); break; }
                case IrOp.BitCastI64ToF64: { var s = GetGprOrLoad(ins.Src0, Tmp0, true); var dst = SelectFpDest(ins.Dest, i, out bool df, out int slot); asm.FmovFromGpr(dst, s); CommitFpDest(ins.Dest, dst, df, slot); break; }
                case IrOp.BitCastF64ToI64: { var a = GetFpOrLoad(ins.Src0, fpTmp0); asm.FmovToGpr(Tmp0, a); DefineGprResult(ins.Dest, Tmp0, true); break; }

                // --- Comparisons (with fused compare-and-branch + imm12) ---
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
                    var a = GetFpOrLoad(ins.Src0, fpTmp0);
                    var b = GetFpOrLoad(ins.Src1, fpTmp1);
                    bool fused = i + 1 < instrs.Length
                        && instrs[i + 1].Op is IrOp.BranchIfTrue or IrOp.BranchIfFalse
                        && instrs[i + 1].Src0 == ins.Dest
                        && vals[ins.Dest].RemainingUses == 1;

                    if (fused) SpillAllLiveRegs();

                    Arm64Cond cond;
                    if (ins.Op == IrOp.LeF64)
                    {
                        asm.Fcmp(b, a);
                        cond = Arm64Cond.Ge;
                    }
                    else
                    {
                        asm.Fcmp(a, b);
                        cond = ins.Op switch
                        {
                            IrOp.EqF64 => Arm64Cond.Eq,
                            IrOp.NeF64 => Arm64Cond.Ne,
                            IrOp.LtF64 => Arm64Cond.Mi,
                            IrOp.GtF64 => Arm64Cond.Gt,
                            _ => Arm64Cond.Ge,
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

                // --- Strictly-Forward Control Flow ---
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

                case IrOp.Return:
                    LoadFpInto(ins.Src0, Arm64FpReg.D0);
                    if (i != instrs.Length - 1)
                        asm.B(lblEpilogue);
                    break;

                default:
                    throw new NotSupportedException($"Opcode {ins.Op} is not supported in Arm64DirectF64Compiler.");
            }
        }

        // --- Ultra-Thin Epilogue ---
        asm.BindLabel(lblEpilogue);
        if (hasLibmCalls)
        {
            asm.Mov64(Arm64Reg.Sp, Arm64Reg.Fp);
            asm.LdpPost(Arm64Reg.Fp, Arm64Reg.Lr, Arm64Reg.Sp, 16);
        }
        else if (localAreaSize > 0)
        {
            if (localAreaSize <= 4095)
                asm.AddImm64(Arm64Reg.Sp, Arm64Reg.Sp, localAreaSize);
            else
            {
                asm.MovImm64(Tmp0, localAreaSize);
                asm.AddSp(Arm64Reg.Sp, Arm64Reg.Sp, Tmp0);
            }
        }
        asm.Ret();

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
