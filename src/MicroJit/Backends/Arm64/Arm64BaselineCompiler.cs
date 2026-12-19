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

    private enum ValKind : byte { None, ConstI32, ConstI64, ConstF64, Gpr, Fp, Stack }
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
        public int SpOffset; // Positive offset from SP (since SP is fixed throughout function body!)
        public long ConstVal;
        public int RemainingUses;
        public bool MustHome;
    }

    public static CompiledNativeImage CompileModule(IrModule module)
    {
        var asm = new Arm64Assembler();
        var funcOffsets = new int[module.Functions.Length];
        int[]? directF64Offsets = null;
        bool[]? callLocalTargets = null;

        for (int i = 0; i < module.Functions.Length; i++)
        {
            var fn = module.Functions[i];
            if (DirectF64AbiAnalyzer.CanUseDirectF64Abi(fn, hasHardwareFloorCeil: true, out bool hasLibmCalls))
            {
                if (directF64Offsets is null)
                {
                    directF64Offsets = new int[module.Functions.Length];
                    Array.Fill(directF64Offsets, -1);
                }

                // Only emit a standard (NativeExecContext*, long...) body if another function in the module CallLocals it.
                bool needsStandardEntry = false;
                if (module.Functions.Length > 1)
                {
                    callLocalTargets ??= DirectF64AbiAnalyzer.FindCallLocalTargets(module);
                    needsStandardEntry = callLocalTargets[i];
                }

                if (needsStandardEntry)
                {
                    asm.Align(16);
                    funcOffsets[i] = asm.Position;
                    CompileFunction(asm, module, fn);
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
                CompileFunction(asm, module, fn);
            }
        }

        asm.PatchAllLabels();
        return new CompiledNativeImage(asm.ToArray(), funcOffsets, directF64Offsets);
    }

    private static void CompileFunction(Arm64Assembler asm, IrModule module, IrFunction fn)
    {
        var instrs = fn.Instructions;
        int valCount = fn.ValueTypes.Length;
        var vals = new ValState[valCount];

        // --- Pass 0: Linear liveness / use-count / leaf detection ---
        var defIndex = new int[valCount];
        Array.Fill(defIndex, -1);
        var lastUseIndex = new int[valCount];
        Array.Fill(lastUseIndex, -1);

        bool isLeafFn = true;
        var barrierPrefix = new int[instrs.Length + 1];
        for (int i = 0; i < instrs.Length; i++)
        {
            ref readonly var ins = ref instrs[i];
            bool isCall = ins.Op is IrOp.CallLocal or IrOp.CallHelper
                or IrOp.MatchBytes or IrOp.CopyDataToBuf or IrOp.FindCharU16 or IrOp.FindCharRangeU16 or IrOp.FindCharBitmapU16
                or IrOp.SkipCharRangeU16 or IrOp.SkipCharBitmapU16 or IrOp.FindByteU8
                || NativeMathTable.IsTranscendental(ins.Op);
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

        // Pin up to 4 integer locals in callee-saved X22..X25 (survive calls + branches!)
        // and up to 2 F64 locals in D6..D7 for leaf functions.
        var localHomes = new LocalHome[fn.Locals.Length];
        ReadOnlySpan<Arm64Reg> pinGprPool = [Arm64Reg.X22, Arm64Reg.X23, Arm64Reg.X24, Arm64Reg.X25];
        ReadOnlySpan<Arm64FpReg> pinFpPool = isLeafFn ? [Arm64FpReg.D6, Arm64FpReg.D7] : [];
        int pinGprIdx = 0, pinFpIdx = 0;
        uint claimedGprMask = 0;
        uint claimedFpMask = 0;

        const int helperArgsOff = 0;
        const int argsBaseOff = 32;
        int nextSpOff = 64;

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
                claimedFpMask |= 1u << (int)r;
            }
            else
            {
                localHomes[loc] = new LocalHome { Kind = LocalHomeKind.Stack, SpOffset = nextSpOff };
                nextSpOff += 8;
            }
        }

        var CacheGprs = new Arm64Reg[AllAllocatableGprs.Length - pinGprIdx];
        int cgIdx = 0;
        for (int r = 0; r < AllAllocatableGprs.Length; r++)
        {
            if ((claimedGprMask & (1u << (int)AllAllocatableGprs[r])) == 0)
                CacheGprs[cgIdx++] = AllAllocatableGprs[r];
        }
        var CacheFps = new Arm64FpReg[AllAllocatableFps.Length - pinFpIdx];
        int cfIdx = 0;
        for (int r = 0; r < AllAllocatableFps.Length; r++)
        {
            if ((claimedFpMask & (1u << (int)AllAllocatableFps[r])) == 0)
                CacheFps[cfIdx++] = AllAllocatableFps[r];
        }

        for (int v = 0; v < valCount; v++)
        {
            if (defIndex[v] >= 0 && lastUseIndex[v] > defIndex[v])
            {
                if (barrierPrefix[lastUseIndex[v] + 1] != barrierPrefix[defIndex[v] + 1])
                    vals[v].MustHome = true;
            }
            if (vals[v].RemainingUses > 0)
            {
                vals[v].SpOffset = nextSpOff;
                nextSpOff += 8;
            }
        }

        int localAreaSize = (nextSpOff + 15) & ~15;
        const int savedRegsSize = 96; // 6 pairs: FP/LR, X19/X20, X21/X22, X23/X24, X25/X26, X27/X28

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

        var gprOwner = new int[CacheGprs.Length];
        var fpOwner = new int[CacheFps.Length];
        Array.Fill(gprOwner, -1);
        Array.Fill(fpOwner, -1);

        var pendingSwitchTables = new List<(int TableLabel, int[] TargetIrLabels)>();

        // --- Prologue ---
        asm.StpPre(Arm64Reg.Fp, Arm64Reg.Lr, Arm64Reg.Sp, -savedRegsSize);
        asm.Mov64(Arm64Reg.Fp, Arm64Reg.Sp);
        asm.Stp(Arm64Reg.X19, Arm64Reg.X20, Arm64Reg.Sp, 16);
        asm.Stp(Arm64Reg.X21, Arm64Reg.X22, Arm64Reg.Sp, 32);
        asm.Stp(Arm64Reg.X23, Arm64Reg.X24, Arm64Reg.Sp, 48);
        asm.Stp(Arm64Reg.X25, Arm64Reg.X26, Arm64Reg.Sp, 64);
        asm.Stp(Arm64Reg.X27, Arm64Reg.X28, Arm64Reg.Sp, 80);

        if (localAreaSize <= 4095)
            asm.SubImm64(Arm64Reg.Sp, Arm64Reg.Sp, localAreaSize);
        else
        {
            asm.MovImm64(Tmp0, localAreaSize);
            asm.SubSp(Arm64Reg.Sp, Arm64Reg.Sp, Tmp0);
        }

        // Save ctx & incoming args X1..X4
        asm.Mov64(RegCtx, Arm64Reg.X0);
        asm.Str64(Arm64Reg.X1, Arm64Reg.Sp, argsBaseOff);
        asm.Str64(Arm64Reg.X2, Arm64Reg.Sp, argsBaseOff + 8);
        asm.Str64(Arm64Reg.X3, Arm64Reg.Sp, argsBaseOff + 16);
        asm.Str64(Arm64Reg.X4, Arm64Reg.Sp, argsBaseOff + 24);

        // Pin runtime pointers
        asm.Ldr64(RegHelpers, RegCtx, NativeExecContext.OffsetBuiltInHelpers);
        asm.Ldr64(RegBuffers, RegCtx, NativeExecContext.OffsetBuffers);

        // Recursion depth guard
        asm.Ldr32(Tmp0, RegCtx, NativeExecContext.OffsetRecursionDepth);
        asm.Ldr32(Tmp1, RegCtx, NativeExecContext.OffsetMaxRecursionDepth);
        asm.Cmp(false, Tmp0, Tmp1);
        asm.BCond(Arm64Cond.Ge, lblTrapStackOverflow);
        asm.AddImm32(Tmp0, Tmp0, 1);
        asm.Str32(Tmp0, RegCtx, NativeExecContext.OffsetRecursionDepth);

        // Zero-initialize all locals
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
                    int slot = Array.IndexOf(CacheGprs, (Arm64Reg)vals[v].Reg);
                    if (slot >= 0 && gprOwner[slot] == v) gprOwner[slot] = -1;
                }
                else if (vals[v].Kind == ValKind.Fp)
                {
                    int slot = Array.IndexOf(CacheFps, (Arm64FpReg)vals[v].Reg);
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
                        StoreStack64(CacheGprs[s], vals[v].SpOffset);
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
                        StoreStackF64(CacheFps[s], vals[v].SpOffset);
                        vals[v].Kind = ValKind.Stack;
                    }
                    fpOwner[s] = -1;
                }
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
                    if (is64) asm.Mov64(target, (Arm64Reg)st.Reg);
                    else asm.Mov32(target, (Arm64Reg)st.Reg);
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

        void LoadFpInto(int v, Arm64FpReg target)
        {
            ref var st = ref vals[v];
            switch (st.Kind)
            {
                case ValKind.ConstF64:
                    asm.MovImm64(Tmp0, st.ConstVal);
                    asm.FmovFromGpr(target, Tmp0);
                    break;
                case ValKind.Fp:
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

            for (int s = 0; s < CacheGprs.Length; s++)
            {
                if (gprOwner[s] == -1)
                {
                    gprOwner[s] = dest;
                    if (is64) asm.Mov64(CacheGprs[s], src);
                    else asm.Mov32(CacheGprs[s], src);
                    vals[dest].Kind = ValKind.Gpr;
                    vals[dest].Reg = (byte)CacheGprs[s];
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

            for (int s = 0; s < CacheFps.Length; s++)
            {
                if (fpOwner[s] == -1)
                {
                    fpOwner[s] = dest;
                    asm.Fmov(CacheFps[s], src);
                    vals[dest].Kind = ValKind.Fp;
                    vals[dest].Reg = (byte)CacheFps[s];
                    return;
                }
            }

            StoreStackF64(src, vals[dest].SpOffset);
            vals[dest].Kind = ValKind.Stack;
        }

        void EmitCheckedBufferAddress(int bufId, int offsetValId, int width, bool isWrite)
        {
            LoadGprInto(offsetValId, Tmp1, false);
            asm.Ldr32(Tmp0, RegCtx, NativeExecContext.OffsetBufferCount);
            asm.MovImm32(Tmp2, bufId);
            asm.Cmp(false, Tmp0, Tmp2);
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

            // offset >= 0 && (long)offset + width <= ByteLength
            asm.CmpImm(false, Tmp1, 0);
            asm.BCond(Arm64Cond.Lt, lblTrapBufOob);
            asm.Sxtw(Tmp2, Tmp1);
            if (width <= 4095)
            {
                asm.AddImm64(Tmp0, Tmp2, width);
            }
            else
            {
                asm.MovImm64(Tmp0, width);
                asm.Add(true, Tmp0, Tmp2, Tmp0);
            }
            asm.LdrSw(Tmp3, descBase, descOff + NativeBufferDescriptor.OffsetByteLength);
            asm.Cmp(true, Tmp0, Tmp3);
            asm.BCond(Arm64Cond.Gt, lblTrapBufOob);

            asm.Ldr64(TmpAddr, descBase, descOff + NativeBufferDescriptor.OffsetPtr);
            asm.Add(true, TmpAddr, TmpAddr, Tmp2);
        }

        (Arm64Reg Base, int ScaledOff) PrepareWindowAddr(int winValId, int constOff, int align)
        {
            Arm64Reg baseReg;
            if (vals[winValId].Kind == ValKind.Gpr)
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

        void EmitCheckedDataAddress(int dataId, int offsetValId, int width)
        {
            LoadGprInto(offsetValId, Tmp1, false);
            asm.CmpImm(false, Tmp1, 0);
            asm.BCond(Arm64Cond.Lt, lblTrapDataOob);

            asm.Ldr64(Tmp4, RegCtx, NativeExecContext.OffsetData);
            long descOff64 = (long)dataId * NativeDataDescriptor.StructSize;
            int descOff;
            if (descOff64 + NativeDataDescriptor.StructSize <= 16380)
            {
                descOff = (int)descOff64;
            }
            else
            {
                asm.MovImm64(Tmp3, descOff64);
                asm.Add(true, Tmp4, Tmp4, Tmp3);
                descOff = 0;
            }

            asm.Sxtw(Tmp2, Tmp1);
            asm.AddImm64(Tmp0, Tmp2, width);
            asm.LdrSw(Tmp3, Tmp4, descOff + NativeDataDescriptor.OffsetByteLength);
            asm.Cmp(true, Tmp0, Tmp3);
            asm.BCond(Arm64Cond.Gt, lblTrapDataOob);

            asm.Ldr64(TmpAddr, Tmp4, descOff + NativeDataDescriptor.OffsetPtr);
            asm.Add(true, TmpAddr, TmpAddr, Tmp2);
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

                case IrOp.ConstI32:
                    if (vals[ins.Dest].MustHome) { asm.MovImm32(Tmp0, (int)ins.Imm); DefineGprResult(ins.Dest, Tmp0, false); }
                    else { vals[ins.Dest].Kind = ValKind.ConstI32; vals[ins.Dest].ConstVal = (int)ins.Imm; }
                    break;
                case IrOp.ConstI64:
                    if (vals[ins.Dest].MustHome) { asm.MovImm64(Tmp0, ins.Imm); DefineGprResult(ins.Dest, Tmp0, true); }
                    else { vals[ins.Dest].Kind = ValKind.ConstI64; vals[ins.Dest].ConstVal = ins.Imm; }
                    break;
                case IrOp.ConstF64:
                    if (vals[ins.Dest].MustHome) { asm.MovImm64(Tmp0, ins.Imm); asm.FmovFromGpr(FpTmp0, Tmp0); DefineFpResult(ins.Dest, FpTmp0); }
                    else { vals[ins.Dest].Kind = ValKind.ConstF64; vals[ins.Dest].ConstVal = ins.Imm; }
                    break;

                case IrOp.Arg:
                {
                    int off = argsBaseOff + ins.Src0 * 8;
                    if (ins.ResultType == IrType.F64) { LoadStackF64(FpTmp0, off); DefineFpResult(ins.Dest, FpTmp0); }
                    else if (ins.ResultType == IrType.I64) { LoadStack64(Tmp0, off); DefineGprResult(ins.Dest, Tmp0, true); }
                    else { LoadStack32(Tmp0, off); DefineGprResult(ins.Dest, Tmp0, false); }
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

                // --- I32 ALU ---
                case IrOp.AddI32: LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, Tmp1, false); asm.Add(false, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.SubI32: LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, Tmp1, false); asm.Sub(false, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.MulI32: LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, Tmp1, false); asm.Mul(false, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, false); break;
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
                case IrOp.NegI32:  LoadGprInto(ins.Src0, Tmp0, false); asm.Sub(false, Tmp0, Arm64Reg.Xzr, Tmp0); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.AndI32:  LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, Tmp1, false); asm.And(false, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.OrI32:   LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, Tmp1, false); asm.Orr(false, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.XorI32:  LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, Tmp1, false); asm.Eor(false, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.ShlI32:  LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, Tmp1, false); asm.Lslv(false, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.ShrSI32: LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, Tmp1, false); asm.Asrv(false, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.ShrUI32: LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, Tmp1, false); asm.Lsrv(false, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, false); break;

                // --- I64 ALU ---
                case IrOp.AddI64: LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true); asm.Add(true, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.SubI64: LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true); asm.Sub(true, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.MulI64: LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true); asm.Mul(true, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, true); break;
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
                case IrOp.NegI64:  LoadGprInto(ins.Src0, Tmp0, true); asm.Sub(true, Tmp0, Arm64Reg.Xzr, Tmp0); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.AndI64:  LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true); asm.And(true, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.OrI64:   LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true); asm.Orr(true, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.XorI64:  LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true); asm.Eor(true, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.ShlI64:  LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true); asm.Lslv(true, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.ShrSI64: LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true); asm.Asrv(true, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.ShrUI64: LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, Tmp1, true); asm.Lsrv(true, Tmp0, Tmp0, Tmp1); DefineGprResult(ins.Dest, Tmp0, true); break;

                // --- F64 ALU (baseline ARMv8.0 hardware instructions!) ---
                case IrOp.AddF64:   LoadFpInto(ins.Src0, FpTmp0); LoadFpInto(ins.Src1, FpTmp1); asm.Fadd(FpTmp0, FpTmp0, FpTmp1); DefineFpResult(ins.Dest, FpTmp0); break;
                case IrOp.SubF64:   LoadFpInto(ins.Src0, FpTmp0); LoadFpInto(ins.Src1, FpTmp1); asm.Fsub(FpTmp0, FpTmp0, FpTmp1); DefineFpResult(ins.Dest, FpTmp0); break;
                case IrOp.MulF64:   LoadFpInto(ins.Src0, FpTmp0); LoadFpInto(ins.Src1, FpTmp1); asm.Fmul(FpTmp0, FpTmp0, FpTmp1); DefineFpResult(ins.Dest, FpTmp0); break;
                case IrOp.DivF64:   LoadFpInto(ins.Src0, FpTmp0); LoadFpInto(ins.Src1, FpTmp1); asm.Fdiv(FpTmp0, FpTmp0, FpTmp1); DefineFpResult(ins.Dest, FpTmp0); break;
                case IrOp.NegF64:   LoadFpInto(ins.Src0, FpTmp0); asm.Fneg(FpTmp0, FpTmp0); DefineFpResult(ins.Dest, FpTmp0); break;
                case IrOp.AbsF64:   LoadFpInto(ins.Src0, FpTmp0); asm.Fabs(FpTmp0, FpTmp0); DefineFpResult(ins.Dest, FpTmp0); break;
                case IrOp.SqrtF64:  LoadFpInto(ins.Src0, FpTmp0); asm.Fsqrt(FpTmp0, FpTmp0); DefineFpResult(ins.Dest, FpTmp0); break;
                case IrOp.FloorF64: LoadFpInto(ins.Src0, FpTmp0); asm.Frintm(FpTmp0, FpTmp0); DefineFpResult(ins.Dest, FpTmp0); break;
                case IrOp.CeilF64:  LoadFpInto(ins.Src0, FpTmp0); asm.Frintp(FpTmp0, FpTmp0); DefineFpResult(ins.Dest, FpTmp0); break;
                case IrOp.MinF64:
                    LoadFpInto(ins.Src0, FpTmp0); LoadFpInto(ins.Src1, FpTmp1);
                    asm.Fcmp(FpTmp0, FpTmp1);
                    asm.Fcsel(FpTmp0, FpTmp0, FpTmp1, Arm64Cond.Mi); // a < b ? a : b
                    DefineFpResult(ins.Dest, FpTmp0);
                    break;
                case IrOp.MaxF64:
                    LoadFpInto(ins.Src0, FpTmp0); LoadFpInto(ins.Src1, FpTmp1);
                    asm.Fcmp(FpTmp0, FpTmp1);
                    asm.Fcsel(FpTmp0, FpTmp0, FpTmp1, Arm64Cond.Gt); // a > b ? a : b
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
                case IrOp.I32ToI64:        LoadGprInto(ins.Src0, Tmp0, false); asm.Sxtw(Tmp0, Tmp0); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.I32ToI64U:       LoadGprInto(ins.Src0, Tmp0, false); asm.Mov32(Tmp0, Tmp0); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.I64ToI32:        LoadGprInto(ins.Src0, Tmp0, true); asm.Mov32(Tmp0, Tmp0); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.I32ToF64:        LoadGprInto(ins.Src0, Tmp0, false); asm.Scvtf(false, FpTmp0, Tmp0); DefineFpResult(ins.Dest, FpTmp0); break;
                case IrOp.I64ToF64:        LoadGprInto(ins.Src0, Tmp0, true); asm.Scvtf(true, FpTmp0, Tmp0); DefineFpResult(ins.Dest, FpTmp0); break;
                case IrOp.F64ToI32:        LoadFpInto(ins.Src0, FpTmp0); asm.Fcvtzs(false, Tmp0, FpTmp0); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.F64ToI64:        LoadFpInto(ins.Src0, FpTmp0); asm.Fcvtzs(true, Tmp0, FpTmp0); DefineGprResult(ins.Dest, Tmp0, true); break;
                case IrOp.BitCastI64ToF64: LoadGprInto(ins.Src0, Tmp0, true); asm.FmovFromGpr(FpTmp0, Tmp0); DefineFpResult(ins.Dest, FpTmp0); break;
                case IrOp.BitCastF64ToI64: LoadFpInto(ins.Src0, FpTmp0); asm.FmovToGpr(Tmp0, FpTmp0); DefineGprResult(ins.Dest, Tmp0, true); break;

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
                    LoadFpInto(ins.Src0, FpTmp0); LoadFpInto(ins.Src1, FpTmp1);
                    if (ins.Op == IrOp.LeF64)
                    {
                        // FCMP b, a -> GE (ordered b >= a; NaN sets C=1,Z=0,N=0,V=1 so GE is false!)
                        asm.Fcmp(FpTmp1, FpTmp0);
                        asm.Cset(Tmp0, Arm64Cond.Ge);
                    }
                    else
                    {
                        asm.Fcmp(FpTmp0, FpTmp1);
                        var cond = ins.Op switch
                        {
                            IrOp.EqF64 => Arm64Cond.Eq, // Z=1 (NaN -> Z=0)
                            IrOp.NeF64 => Arm64Cond.Ne, // Z=0 (NaN -> Z=0 -> true!)
                            IrOp.LtF64 => Arm64Cond.Mi, // N=1 (NaN -> N=0)
                            IrOp.GtF64 => Arm64Cond.Gt, // Z=0 && N==V (NaN -> V=1, N=0 -> false)
                            _ => Arm64Cond.Ge,          // N==V (NaN -> false)
                        };
                        asm.Cset(Tmp0, cond);
                    }
                    DefineGprResult(ins.Dest, Tmp0, false);
                    break;
                }

                // --- Bounds-Checked Buffers ---
                case IrOp.BufLen:
                {
                    asm.Ldr32(Tmp0, RegCtx, NativeExecContext.OffsetBufferCount);
                    asm.MovImm32(Tmp1, ins.Aux);
                    asm.Cmp(false, Tmp0, Tmp1);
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

                case IrOp.BufStoreU8:  EmitCheckedBufferAddress(ins.Aux, ins.Src0, 1, true); LoadGprInto(ins.Src1, Tmp0, false); asm.Str8(Tmp0, TmpAddr, 0); break;
                case IrOp.BufStoreU16: EmitCheckedBufferAddress(ins.Aux, ins.Src0, 2, true); LoadGprInto(ins.Src1, Tmp0, false); asm.Str16(Tmp0, TmpAddr, 0); break;
                case IrOp.BufStoreI32: EmitCheckedBufferAddress(ins.Aux, ins.Src0, 4, true); LoadGprInto(ins.Src1, Tmp0, false); asm.Str32(Tmp0, TmpAddr, 0); break;
                case IrOp.BufStoreI64: EmitCheckedBufferAddress(ins.Aux, ins.Src0, 8, true); LoadGprInto(ins.Src1, Tmp0, true); asm.Str64(Tmp0, TmpAddr, 0); break;
                case IrOp.BufStoreF64: EmitCheckedBufferAddress(ins.Aux, ins.Src0, 8, true); LoadFpInto(ins.Src1, FpTmp0); asm.StrF64(FpTmp0, TmpAddr, 0); break;

                // --- Hoisted Bounds-Checked Buffer Windows ---
                case IrOp.CheckBufWindow:
                    EmitCheckedBufferAddress(ins.Aux, ins.Src0, (int)ins.Imm, ins.Src1 != 0);
                    asm.Mov64(Tmp0, TmpAddr);
                    DefineGprResult(ins.Dest, Tmp0, true);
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
                    LoadGprInto(ins.Src1, Tmp0, false);
                    var (b, off) = PrepareWindowAddr(ins.Src0, (int)ins.Imm, 1);
                    asm.Str8(Tmp0, b, off);
                    break;
                }
                case IrOp.WindowStoreU16:
                {
                    LoadGprInto(ins.Src1, Tmp0, false);
                    var (b, off) = PrepareWindowAddr(ins.Src0, (int)ins.Imm, 2);
                    asm.Str16(Tmp0, b, off);
                    break;
                }
                case IrOp.WindowStoreI32:
                {
                    LoadGprInto(ins.Src1, Tmp0, false);
                    var (b, off) = PrepareWindowAddr(ins.Src0, (int)ins.Imm, 4);
                    asm.Str32(Tmp0, b, off);
                    break;
                }
                case IrOp.WindowStoreI64:
                {
                    LoadGprInto(ins.Src1, Tmp0, true);
                    var (b, off) = PrepareWindowAddr(ins.Src0, (int)ins.Imm, 8);
                    asm.Str64(Tmp0, b, off);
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
                case IrOp.DataLen:     asm.MovImm32(Tmp0, module.ConstData[ins.Aux].Length); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.DataLoadU8:  EmitCheckedDataAddress(ins.Aux, ins.Src0, 1); asm.LdrU8(Tmp0, TmpAddr, 0); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.DataLoadU16: EmitCheckedDataAddress(ins.Aux, ins.Src0, 2); asm.LdrU16(Tmp0, TmpAddr, 0); DefineGprResult(ins.Dest, Tmp0, false); break;
                case IrOp.DataLoadI64: EmitCheckedDataAddress(ins.Aux, ins.Src0, 8); asm.Ldr64(Tmp0, TmpAddr, 0); DefineGprResult(ins.Dest, Tmp0, true); break;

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
                case IrOp.CheckFuel:
                    asm.Ldr64(Tmp0, RegCtx, NativeExecContext.OffsetFuel);
                    asm.MovImm64(Tmp1, ins.Imm);
                    asm.Sub(true, Tmp0, Tmp0, Tmp1);
                    asm.Str64(Tmp0, RegCtx, NativeExecContext.OffsetFuel);
                    asm.CmpImm(true, Tmp0, 0);
                    asm.BCond(Arm64Cond.Le, lblTrapFuel);
                    break;
                case IrOp.Trap:
                    asm.MovImm32(Tmp0, (int)ins.Imm);
                    asm.Str32(Tmp0, RegCtx, NativeExecContext.OffsetTrapCode);
                    asm.MovImm64(Arm64Reg.X0, 0);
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
                    asm.B(lblEpilogueDec);
                    break;

                // --- Calls ---
                case IrOp.CallLocal:
                {
                    var argIds = fn.CallArgs[ins.Src0].ArgValueIds;
                    for (int a = 0; a < argIds.Length; a++)
                    {
                        int v = argIds[a];
                        if (fn.ValueTypes[v] == IrType.F64) { LoadFpInto(v, FpTmp0); asm.StrF64(FpTmp0, Arm64Reg.Sp, helperArgsOff + a * 8); }
                        else if (fn.ValueTypes[v] == IrType.I64) { LoadGprInto(v, Tmp0, true); asm.Str64(Tmp0, Arm64Reg.Sp, helperArgsOff + a * 8); }
                        else { LoadGprInto(v, Tmp0, false); asm.Sxtw(Tmp0, Tmp0); asm.Str64(Tmp0, Arm64Reg.Sp, helperArgsOff + a * 8); }
                    }
                    SpillAllLiveRegs();
                    asm.Mov64(Arm64Reg.X0, RegCtx);
                    if (argIds.Length > 0) asm.Ldr64(Arm64Reg.X1, Arm64Reg.Sp, helperArgsOff); else asm.MovImm64(Arm64Reg.X1, 0);
                    if (argIds.Length > 1) asm.Ldr64(Arm64Reg.X2, Arm64Reg.Sp, helperArgsOff + 8); else asm.MovImm64(Arm64Reg.X2, 0);
                    if (argIds.Length > 2) asm.Ldr64(Arm64Reg.X3, Arm64Reg.Sp, helperArgsOff + 16); else asm.MovImm64(Arm64Reg.X3, 0);
                    if (argIds.Length > 3) asm.Ldr64(Arm64Reg.X4, Arm64Reg.Sp, helperArgsOff + 24); else asm.MovImm64(Arm64Reg.X4, 0);
                    asm.Ldr64(Tmp3, RegCtx, NativeExecContext.OffsetLocalFunctions);
                    long fnOff64 = (long)ins.Aux * 8;
                    if (fnOff64 <= 32760)
                    {
                        asm.Ldr64(Tmp4, Tmp3, (int)fnOff64);
                    }
                    else
                    {
                        asm.MovImm64(Tmp4, fnOff64);
                        asm.Add(true, Tmp3, Tmp3, Tmp4);
                        asm.Ldr64(Tmp4, Tmp3, 0);
                    }
                    asm.Blr(Tmp4);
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
                        else if (fn.ValueTypes[v] == IrType.I64) { LoadGprInto(v, Tmp0, true); asm.Str64(Tmp0, Arm64Reg.Sp, helperArgsOff + a * 8); }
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
        asm.Ldr32(Tmp0, RegCtx, NativeExecContext.OffsetRecursionDepth);
        asm.SubImm32(Tmp0, Tmp0, 1);
        asm.Str32(Tmp0, RegCtx, NativeExecContext.OffsetRecursionDepth);

        asm.BindLabel(lblEpilogueNoDec);
        asm.Mov64(Arm64Reg.Sp, Arm64Reg.Fp);
        asm.Ldp(Arm64Reg.X27, Arm64Reg.X28, Arm64Reg.Sp, 80);
        asm.Ldp(Arm64Reg.X25, Arm64Reg.X26, Arm64Reg.Sp, 64);
        asm.Ldp(Arm64Reg.X23, Arm64Reg.X24, Arm64Reg.Sp, 48);
        asm.Ldp(Arm64Reg.X21, Arm64Reg.X22, Arm64Reg.Sp, 32);
        asm.Ldp(Arm64Reg.X19, Arm64Reg.X20, Arm64Reg.Sp, 16);
        asm.LdpPost(Arm64Reg.Fp, Arm64Reg.Lr, Arm64Reg.Sp, savedRegsSize);
        asm.Ret();

        // --- Trap Stubs ---
        void EmitTrapStub(int lbl, TrapKind kind, bool decDepth)
        {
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
