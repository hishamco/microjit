using MicroJit.Ir;
using MicroJit.Runtime;

namespace MicroJit.Backends.Arm64;

/// <summary>
/// Specialized ARM64 (AArch64) code generator for trap-free, strictly-acyclic, context-free <c>F64</c> functions
/// using the direct AAPCS64 floating-point ABI: <c>double (double a0, double a1, double a2, double a3)</c>.
/// <para>
/// Eliminates <c>NativeExecContext*</c>, callee-saved <c>X19..X28</c> saves/restores, recursion depth checks,
/// trap stubs, and GPR&lt;-&gt;FP <c>fmov</c> marshaling. Pure leaves require zero stack frame and zero
/// <c>FP/LR</c> saves; functions with transcendentals save only <c>FP/LR</c> and invoke <c>libm</c> directly.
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

    private const Arm64FpReg FpTmp0 = Arm64FpReg.D0;
    private const Arm64FpReg FpTmp1 = Arm64FpReg.D1;

    // Volatile allocatable pools (ZERO callee-saved registers!)
    private static readonly Arm64Reg[] VolatileGprs =
    [
        Arm64Reg.X0, Arm64Reg.X1, Arm64Reg.X2, Arm64Reg.X3,
        Arm64Reg.X4, Arm64Reg.X5, Arm64Reg.X6, Arm64Reg.X7,
    ];

    private static readonly Arm64FpReg[] VolatileCacheFps =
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
        public int SpOffset;
        public long ConstVal;
        public int RemainingUses;
        public bool MustHome;
    }

    public static void CompileFunction(Arm64Assembler asm, IrFunction fn, bool hasLibmCalls)
    {
        var instrs = fn.Instructions;
        int valCount = fn.ValueTypes.Length;
        var vals = new ValState[valCount];

        // --- Pass 0: Linear liveness, barrier detection, and arg usage ---
        var defIndex = new int[valCount];
        Array.Fill(defIndex, -1);
        var lastUseIndex = new int[valCount];
        Array.Fill(lastUseIndex, -1);

        var argUsed = new bool[IrFunctionSignature.MaxParameters];
        var barrierPrefix = new int[instrs.Length + 1];

        for (int i = 0; i < instrs.Length; i++)
        {
            ref readonly var ins = ref instrs[i];
            bool isCall = NativeMathTable.IsTranscendental(ins.Op);
            bool isBarrier = isCall || ins.Op is IrOp.Label or IrOp.Jump or IrOp.BranchIfTrue or IrOp.BranchIfFalse or IrOp.Switch;
            barrierPrefix[i + 1] = barrierPrefix[i] + (isBarrier ? 1 : 0);

            if (ins.Op == IrOp.Arg && (uint)ins.Src0 < (uint)argUsed.Length)
                argUsed[ins.Src0] = true;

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
                case IrOp.Arg: case IrOp.LoadLocal: case IrOp.Label: case IrOp.Jump:
                case IrOp.ConstI32: case IrOp.ConstI64: case IrOp.ConstF64:
                case IrOp.Nop:
                    break;
                case IrOp.BranchIfTrue: case IrOp.BranchIfFalse: case IrOp.Switch: case IrOp.Return:
                    MarkUse(ins.Src0);
                    break;
                default:
                    MarkUse(ins.Src0); MarkUse(ins.Src1); MarkUse(ins.Src2);
                    break;
            }
        }

        // Pure leaves keep incoming args in volatile D16..D19 and pin locals in D20..D23 / X0..X3 (zero stack!).
        bool keepArgsInHighFps = !hasLibmCalls;

        int nextSpOff = 0;
        var argStackOff = new int[IrFunctionSignature.MaxParameters];
        Array.Fill(argStackOff, -1);
        if (!keepArgsInHighFps)
        {
            for (int a = 0; a < fn.Signature.Parameters.Length; a++)
            {
                if (argUsed[a])
                {
                    argStackOff[a] = nextSpOff;
                    nextSpOff += 8;
                }
            }
        }

        var localHomes = new LocalHome[fn.Locals.Length];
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

        var cacheGprs = new Arm64Reg[VolatileGprs.Length - pinGprIdx];
        int cgIdx = 0;
        for (int r = 0; r < VolatileGprs.Length; r++)
        {
            if ((claimedGprMask & (1u << (int)VolatileGprs[r])) == 0)
                cacheGprs[cgIdx++] = VolatileGprs[r];
        }
        var cacheFps = VolatileCacheFps;

        bool anyMustHome = false;
        for (int v = 0; v < valCount; v++)
        {
            if (defIndex[v] >= 0 && lastUseIndex[v] > defIndex[v])
            {
                if (barrierPrefix[lastUseIndex[v] + 1] != barrierPrefix[defIndex[v] + 1])
                {
                    vals[v].MustHome = true;
                    vals[v].SpOffset = nextSpOff;
                    nextSpOff += 8;
                    anyMustHome = true;
                }
            }
        }

        int maxLiveGprs = 0, maxLiveFps = 0, curLiveGprs = 0, curLiveFps = 0;
        var isTrackedLive = new bool[valCount];

        for (int i = 0; i < instrs.Length; i++)
        {
            ref readonly var ins = ref instrs[i];
            if (ins.Dest >= 0 && vals[ins.Dest].RemainingUses > 0 && !vals[ins.Dest].MustHome)
            {
                bool needsRegSlot = ins.Op is not (IrOp.ConstI32 or IrOp.ConstI64 or IrOp.ConstF64)
                    && !(keepArgsInHighFps && ins.Op == IrOp.Arg);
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
                ReleaseTracking(ins.Src0, i);
            if (ins.Src1 >= 0 && ins.Op is not (IrOp.BranchIfTrue or IrOp.BranchIfFalse))
                ReleaseTracking(ins.Src1, i);
            if (ins.Src2 >= 0)
                ReleaseTracking(ins.Src2, i);
        }

        void ReleaseTracking(int v, int idx)
        {
            if (v >= 0 && v < valCount && isTrackedLive[v] && lastUseIndex[v] == idx)
            {
                isTrackedLive[v] = false;
                if (fn.ValueTypes[v] == IrType.F64) curLiveFps--;
                else curLiveGprs--;
            }
        }

        bool canElideFrame = !hasLibmCalls && nextSpOff == 0 && !anyMustHome
            && maxLiveGprs <= cacheGprs.Length && maxLiveFps <= cacheFps.Length;

        if (!canElideFrame)
        {
            for (int v = 0; v < valCount; v++)
            {
                if (!vals[v].MustHome && vals[v].RemainingUses > 0)
                {
                    vals[v].SpOffset = nextSpOff;
                    nextSpOff += 8;
                }
            }
        }

        int localAreaSize = nextSpOff > 0 ? (nextSpOff + 15) & ~15 : 0;

        var irLabels = new int[fn.LabelCount];
        for (int l = 0; l < fn.LabelCount; l++) irLabels[l] = asm.CreateLabel();
        int lblEpilogue = asm.CreateLabel();

        var gprOwner = new int[cacheGprs.Length];
        var fpOwner = new int[cacheFps.Length];
        Array.Fill(gprOwner, -1);
        Array.Fill(fpOwner, -1);

        var pendingSwitchTables = new List<(int TableLabel, int[] TargetIrLabels)>();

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

        if (keepArgsInHighFps)
        {
            for (int a = 0; a < fn.Signature.Parameters.Length; a++)
            {
                if (argUsed[a])
                    asm.Fmov((Arm64FpReg)((int)Arm64FpReg.D16 + a), (Arm64FpReg)a);
            }
        }
        else
        {
            for (int a = 0; a < fn.Signature.Parameters.Length; a++)
            {
                if (argUsed[a])
                    StoreStackF64((Arm64FpReg)a, argStackOff[a]);
            }
        }

        // Zero-initialize locals
        for (int loc = 0; loc < localHomes.Length; loc++)
        {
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
                    int slot = Array.IndexOf(cacheGprs, (Arm64Reg)vals[v].Reg);
                    if (slot >= 0 && gprOwner[slot] == v) gprOwner[slot] = -1;
                }
                else if (vals[v].Kind == ValKind.Fp)
                {
                    int slot = Array.IndexOf(cacheFps, (Arm64FpReg)vals[v].Reg);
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

        Arm64Reg LoadGprInto(int v, Arm64Reg target, bool is64)
        {
            ref var st = ref vals[v];
            switch (st.Kind)
            {
                case ValKind.ConstI32: asm.MovImm32(target, (int)st.ConstVal); break;
                case ValKind.ConstI64: asm.MovImm64(target, st.ConstVal); break;
                case ValKind.Gpr:
                    if (is64) asm.Mov64(target, (Arm64Reg)st.Reg);
                    else asm.Mov32(target, (Arm64Reg)st.Reg);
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
                    else asm.Mov32(cacheGprs[s], src);
                    vals[dest].Kind = ValKind.Gpr;
                    vals[dest].Reg = (byte)cacheGprs[s];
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
                    return;
                }
            }

            StoreStackF64(src, vals[dest].SpOffset);
            vals[dest].Kind = ValKind.Stack;
        }

        // --- Pass 1: Emit instructions ---
        for (int i = 0; i < instrs.Length; i++)
        {
            ref readonly var ins = ref instrs[i];
            switch (ins.Op)
            {
                case IrOp.Nop: break;

                case IrOp.ConstI32:
                    if (vals[ins.Dest].MustHome) { asm.MovImm32(Tmp0, (int)ins.Imm); DefineGprResult(ins.Dest, Tmp0, false); }
                    else { vals[ins.Dest].Kind = ValKind.ConstI32; vals[ins.Dest].ConstVal = (int)ins.Imm; }
                    break;
                case IrOp.ConstI64:
                    if (vals[ins.Dest].MustHome) { asm.MovImm64(Tmp0, ins.Imm); DefineGprResult(ins.Dest, Tmp0, true); }
                    else { vals[ins.Dest].Kind = ValKind.ConstI64; vals[ins.Dest].ConstVal = ins.Imm; }
                    break;
                case IrOp.ConstF64:
                    if (vals[ins.Dest].MustHome)
                    {
                        if (ins.Imm == 0) asm.FmovFromGpr(FpTmp0, Arm64Reg.Xzr);
                        else { asm.MovImm64(Tmp0, ins.Imm); asm.FmovFromGpr(FpTmp0, Tmp0); }
                        DefineFpResult(ins.Dest, FpTmp0);
                    }
                    else { vals[ins.Dest].Kind = ValKind.ConstF64; vals[ins.Dest].ConstVal = ins.Imm; }
                    break;

                case IrOp.Arg:
                {
                    if (keepArgsInHighFps)
                    {
                        var argReg = (Arm64FpReg)((int)Arm64FpReg.D16 + ins.Src0);
                        if (vals[ins.Dest].MustHome)
                            DefineFpResult(ins.Dest, argReg);
                        else if (ins.Dest >= 0 && vals[ins.Dest].RemainingUses > 0)
                        {
                            vals[ins.Dest].Kind = ValKind.FixedFp;
                            vals[ins.Dest].Reg = (byte)argReg;
                        }
                    }
                    else
                    {
                        LoadStackF64(FpTmp0, argStackOff[ins.Src0]);
                        DefineFpResult(ins.Dest, FpTmp0);
                    }
                    break;
                }

                case IrOp.LoadLocal:
                {
                    ref readonly var lh = ref localHomes[ins.Src0];
                    if (lh.Kind == LocalHomeKind.PinnedGpr) DefineGprResult(ins.Dest, (Arm64Reg)lh.Reg, ins.ResultType == IrType.I64);
                    else if (lh.Kind == LocalHomeKind.PinnedFp) DefineFpResult(ins.Dest, (Arm64FpReg)lh.Reg);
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
                    else if (t == IrType.I64) { LoadGprInto(ins.Src1, Tmp0, true); StoreStack64(Tmp0, lh.SpOffset); }
                    else { LoadGprInto(ins.Src1, Tmp0, false); StoreStack32(Tmp0, lh.SpOffset); }
                    break;
                }

                // --- I32 ALU (non-trapping) ---
                case IrOp.AddI32: LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, Tmp1, false); asm.Add(false, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.SubI32: LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, Tmp1, false); asm.Sub(false, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.MulI32: LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, Tmp1, false); asm.Mul(false, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.NegI32: LoadGprInto(ins.Src0, Tmp0, false); asm.Sub(false, Tmp0, Arm64Reg.Xzr, Tmp0); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.AndI32: LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, Tmp1, false); asm.And(false, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.OrI32:  LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, Tmp1, false); asm.Orr(false, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.XorI32: LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, Tmp1, false); asm.Eor(false, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.ShlI32: LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, Tmp1, false); asm.Lslv(false, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.ShrSI32: LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, Tmp1, false); asm.Asrv(false, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.ShrUI32: LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, Tmp1, false); asm.Lsrv(false, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, false); break;

                // --- I64 ALU (non-trapping) ---
                case IrOp.AddI64: LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true); asm.Add(true, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.SubI64: LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true); asm.Sub(true, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.MulI64: LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true); asm.Mul(true, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.NegI64: LoadGprInto(ins.Src0, Tmp0, true); asm.Sub(true, Tmp0, Arm64Reg.Xzr, Tmp0); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.AndI64: LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true); asm.And(true, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.OrI64:  LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true); asm.Orr(true, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.XorI64: LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true); asm.Eor(true, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.ShlI64: LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true); asm.Lslv(true, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.ShrSI64: LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true); asm.Asrv(true, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.ShrUI64: LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true); asm.Lsrv(true, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, true); break;

                // --- F64 ALU (direct 3-operand hardware instructions!) ---
                case IrOp.AddF64:   { var a = GetFpOrLoad(ins.Src0, FpTmp0); var b = GetFpOrLoad(ins.Src1, FpTmp1); asm.Fadd(FpTmp0, a, b); DefineFpResult(ins.Dest, FpTmp0); break; }
                case IrOp.SubF64:   { var a = GetFpOrLoad(ins.Src0, FpTmp0); var b = GetFpOrLoad(ins.Src1, FpTmp1); asm.Fsub(FpTmp0, a, b); DefineFpResult(ins.Dest, FpTmp0); break; }
                case IrOp.MulF64:   { var a = GetFpOrLoad(ins.Src0, FpTmp0); var b = GetFpOrLoad(ins.Src1, FpTmp1); asm.Fmul(FpTmp0, a, b); DefineFpResult(ins.Dest, FpTmp0); break; }
                case IrOp.DivF64:   { var a = GetFpOrLoad(ins.Src0, FpTmp0); var b = GetFpOrLoad(ins.Src1, FpTmp1); asm.Fdiv(FpTmp0, a, b); DefineFpResult(ins.Dest, FpTmp0); break; }
                case IrOp.NegF64:   { var a = GetFpOrLoad(ins.Src0, FpTmp0); asm.Fneg(FpTmp0, a); DefineFpResult(ins.Dest, FpTmp0); break; }
                case IrOp.AbsF64:   { var a = GetFpOrLoad(ins.Src0, FpTmp0); asm.Fabs(FpTmp0, a); DefineFpResult(ins.Dest, FpTmp0); break; }
                case IrOp.SqrtF64:  { var a = GetFpOrLoad(ins.Src0, FpTmp0); asm.Fsqrt(FpTmp0, a); DefineFpResult(ins.Dest, FpTmp0); break; }
                case IrOp.FloorF64: { var a = GetFpOrLoad(ins.Src0, FpTmp0); asm.Frintm(FpTmp0, a); DefineFpResult(ins.Dest, FpTmp0); break; }
                case IrOp.CeilF64:  { var a = GetFpOrLoad(ins.Src0, FpTmp0); asm.Frintp(FpTmp0, a); DefineFpResult(ins.Dest, FpTmp0); break; }
                case IrOp.MinF64:
                {
                    var a = GetFpOrLoad(ins.Src0, FpTmp0);
                    var b = GetFpOrLoad(ins.Src1, FpTmp1);
                    asm.Fcmp(a, b);
                    asm.Fcsel(FpTmp0, a, b, Arm64Cond.Mi);
                    DefineFpResult(ins.Dest, FpTmp0);
                    break;
                }
                case IrOp.MaxF64:
                {
                    var a = GetFpOrLoad(ins.Src0, FpTmp0);
                    var b = GetFpOrLoad(ins.Src1, FpTmp1);
                    asm.Fcmp(a, b);
                    asm.Fcsel(FpTmp0, a, b, Arm64Cond.Gt);
                    DefineFpResult(ins.Dest, FpTmp0);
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
                case IrOp.I32ToI64:        LoadGprInto(ins.Src0, Tmp0, false); asm.Sxtw(Tmp0, Tmp0); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.I32ToI64U:       LoadGprInto(ins.Src0, Tmp0, false); asm.Mov32(Tmp0, Tmp0); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.I64ToI32:        LoadGprInto(ins.Src0, Tmp0, true); asm.Mov32(Tmp0, Tmp0); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.I32ToF64:        LoadGprInto(ins.Src0, Tmp0, false); asm.Scvtf(false, FpTmp0, Tmp0); DefineFpResult(ins.Dest, FpTmp0); break;
                case IrOp.I64ToF64:        LoadGprInto(ins.Src0, Tmp0, true); asm.Scvtf(true, FpTmp0, Tmp0); DefineFpResult(ins.Dest, FpTmp0); break;
                case IrOp.F64ToI32:        { var a = GetFpOrLoad(ins.Src0, FpTmp0); asm.Fcvtzs(false, Tmp0, a); DefineGprResult(ins.Dest, Tmp0, false); break; }
                case IrOp.F64ToI64:        { var a = GetFpOrLoad(ins.Src0, FpTmp0); asm.Fcvtzs(true, Tmp0, a); DefineGprResult(ins.Dest, Tmp0, true); break; }
                case IrOp.BitCastI64ToF64: LoadGprInto(ins.Src0, Tmp0, true); asm.FmovFromGpr(FpTmp0, Tmp0); DefineFpResult(ins.Dest, FpTmp0); break;
                case IrOp.BitCastF64ToI64: { var a = GetFpOrLoad(ins.Src0, FpTmp0); asm.FmovToGpr(Tmp0, a); DefineGprResult(ins.Dest, Tmp0, true); break; }

                // --- Comparisons ---
                case IrOp.EqI32: case IrOp.NeI32: case IrOp.LtSI32: case IrOp.LeSI32:
                case IrOp.GtSI32: case IrOp.GeSI32: case IrOp.LtUI32: case IrOp.GtUI32:
                {
                    LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, Tmp1, false);
                    asm.Cmp(false, Tmp0, Tmp1);
                    var cond = ins.Op switch
                    {
                        IrOp.EqI32 => Arm64Cond.Eq, IrOp.NeI32 => Arm64Cond.Ne,
                        IrOp.LtSI32 => Arm64Cond.Lt, IrOp.LeSI32 => Arm64Cond.Le,
                        IrOp.GtSI32 => Arm64Cond.Gt, IrOp.GeSI32 => Arm64Cond.Ge,
                        IrOp.LtUI32 => Arm64Cond.Cc, _ => Arm64Cond.Hi,
                    };
                    asm.Cset(Tmp0, cond);
                    DefineGprResult(ins.Dest, Tmp0, false);
                    break;
                }
                case IrOp.EqI64: case IrOp.NeI64: case IrOp.LtSI64: case IrOp.LeSI64:
                case IrOp.GtSI64: case IrOp.GeSI64:
                {
                    LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true);
                    asm.Cmp(true, Tmp0, Tmp1);
                    var cond = ins.Op switch
                    {
                        IrOp.EqI64 => Arm64Cond.Eq, IrOp.NeI64 => Arm64Cond.Ne,
                        IrOp.LtSI64 => Arm64Cond.Lt, IrOp.LeSI64 => Arm64Cond.Le,
                        IrOp.GtSI64 => Arm64Cond.Gt, _ => Arm64Cond.Ge,
                    };
                    asm.Cset(Tmp0, cond);
                    DefineGprResult(ins.Dest, Tmp0, false);
                    break;
                }
                case IrOp.EqF64: case IrOp.NeF64: case IrOp.LtF64: case IrOp.LeF64: case IrOp.GtF64: case IrOp.GeF64:
                {
                    var a = GetFpOrLoad(ins.Src0, FpTmp0);
                    var b = GetFpOrLoad(ins.Src1, FpTmp1);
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
                case IrOp.Label:         SpillAllLiveRegs(); asm.BindLabel(irLabels[ins.Src0]); break;
                case IrOp.Jump:          SpillAllLiveRegs(); asm.B(irLabels[ins.Src0]); break;
                case IrOp.BranchIfTrue:  LoadGprInto(ins.Src0, Tmp0, false); SpillAllLiveRegs(); asm.Cbnz(false, Tmp0, irLabels[ins.Src1]); break;
                case IrOp.BranchIfFalse: LoadGprInto(ins.Src0, Tmp0, false); SpillAllLiveRegs(); asm.Cbz(false, Tmp0, irLabels[ins.Src1]); break;
                case IrOp.Switch:
                {
                    var tbl = fn.SwitchTables[ins.Aux];
                    LoadGprInto(ins.Src0, Tmp0, false);
                    SpillAllLiveRegs();
                    asm.MovImm32(Tmp1, tbl.TargetLabels.Length);
                    asm.Cmp(false, Tmp0, Tmp1);
                    asm.BCond(Arm64Cond.Cs, irLabels[tbl.DefaultLabel]);
                    int tableLabel = asm.CreateLabel();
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
        foreach (var (tableLabel, targets) in pendingSwitchTables)
        {
            asm.Align(4);
            asm.BindLabel(tableLabel);
            int tableBase = asm.Position;
            for (int t = 0; t < targets.Length; t++)
                asm.EmitI32(asm.GetLabelOffset(irLabels[targets[t]]) - tableBase);
        }
    }
}
