using System.Runtime.InteropServices;
#if NET8_0_OR_GREATER
using System.Runtime.Intrinsics.X86;
#endif
using MicroJit.Ir;
using MicroJit.Runtime;

namespace MicroJit.Backends.X64;

internal sealed class CompiledNativeImage
{
    private readonly byte[] _buffer;
    private readonly int _length;
    private byte[]? _machineCode;

    public ReadOnlySpan<byte> CodeSpan => _buffer.AsSpan(0, _length);
    public byte[] MachineCode => _machineCode ??= (_length == _buffer.Length ? _buffer : CodeSpan.ToArray());
    public int[] FunctionOffsets { get; }
    public int[]? DirectF64Offsets { get; }

    public CompiledNativeImage(byte[] buffer, int length, int[] functionOffsets, int[]? directF64Offsets = null)
    {
        _buffer = buffer;
        _length = length;
        FunctionOffsets = functionOffsets;
        DirectF64Offsets = directF64Offsets;
    }

    public CompiledNativeImage(byte[] machineCode, int[] functionOffsets, int[]? directF64Offsets = null)
        : this(machineCode, machineCode.Length, functionOffsets, directF64Offsets)
    {
    }
}

/// <summary>
/// Single-pass Winch-style x86-64 baseline JIT compiler.
/// - Pins hot locals directly into callee-saved (and leaf-function) hardware registers across branches and loops.
/// - Performs compile-time constant folding, immediate ALU encoding, RIP-relative F64 constant pooling, and fused compare-and-branch.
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

    // Order volatile GPRs first so functions with low register pressure avoid pushing/popping callee-saved GPRs.
    private static readonly X64Reg[] AllAllocatableGprs = [X64Reg.R8, X64Reg.R9, X64Reg.Rsi, X64Reg.Rdi, X64Reg.Rbx, X64Reg.R15];
    private static readonly X64Xmm[] SysVAllocatableXmms = [X64Xmm.Xmm2, X64Xmm.Xmm3, X64Xmm.Xmm4, X64Xmm.Xmm5, X64Xmm.Xmm6, X64Xmm.Xmm7];
    private static readonly X64Xmm[] WinAllocatableXmms = [X64Xmm.Xmm2, X64Xmm.Xmm3, X64Xmm.Xmm4, X64Xmm.Xmm5];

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
        public sbyte Slot;
        public bool MustHome;
        public int StackDisp;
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

    public static CompiledNativeImage CompileModule(IrModule module, bool? forceWindowsAbi = null, bool? forceSse41 = null)
    {
#if NET8_0_OR_GREATER
        bool isWindows = forceWindowsAbi ?? OperatingSystem.IsWindows();
        bool hasSse41 = forceSse41 ?? Sse41.IsSupported;
#else
        bool isWindows = forceWindowsAbi ?? RuntimeInformation.IsOSPlatform(OSPlatform.Windows);
        bool hasSse41 = forceSse41 ?? false;
#endif

        int fnCount = module.Functions.Length;
        int totalInstrs = 0;
        for (int i = 0; i < fnCount; i++)
            totalInstrs += module.Functions[i].Instructions.Length;

        var asm = new X64Assembler(Math.Max(256, totalInstrs * 8));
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

            if (DirectF64AbiAnalyzer.CanUseDirectF64Abi(fn, hasHardwareFloorCeil: hasSse41, out bool hasLibmCalls))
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
                    CompileFunction(asm, module, fn, funcEntryLabels, isWindows, hasSse41, isCallLocalTarget: true);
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
                asm.BindLabel(funcEntryLabels[i]);
                CompileFunction(asm, module, fn, funcEntryLabels, isWindows, hasSse41, isCallLocalTarget);
            }
        }

        asm.PatchAllLabels();
        return new CompiledNativeImage(asm.Buffer, asm.Position, funcOffsets, directF64Offsets);
    }

    private static void CompileFunction(
        X64Assembler asm,
        IrModule module,
        IrFunction fn,
        int[] funcEntryLabels,
        bool isWindows,
        bool hasSse41,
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

        // --- Assign Register-Pinned Locals ---
        // In leaf functions, volatile R8/R9 (and Xmm8..Xmm15 on SysV, Xmm4..Xmm5 on Win64) are never clobbered!
        // Rbx & R15 are callee-saved and survive all calls and branches.
        var localHomes = fn.Locals.Length == 0 ? Array.Empty<LocalHome>() : new LocalHome[fn.Locals.Length];
        ReadOnlySpan<X64Reg> pinGprPool = isLeafFn
            ? [X64Reg.R8, X64Reg.R9, X64Reg.Rbx, X64Reg.R15]
            : [X64Reg.Rbx, X64Reg.R15];
        ReadOnlySpan<X64Xmm> pinXmmPool = isLeafFn
            ? (isWindows
                ? [X64Xmm.Xmm4, X64Xmm.Xmm5]
                : [X64Xmm.Xmm8, X64Xmm.Xmm9, X64Xmm.Xmm10, X64Xmm.Xmm11, X64Xmm.Xmm12, X64Xmm.Xmm13, X64Xmm.Xmm14, X64Xmm.Xmm15])
            : [];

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
                localHomes[loc] = new LocalHome { Kind = LocalHomeKind.Stack };
            }
        }

        // Determine MustHome values (strictly crossing an intermediate barrier between defIdx and lastUseIndex)
        for (int v = 0; v < valCount; v++)
        {
            int defIdx = defIndex[v];
            if (defIdx >= 0 && lastUseIndex[v] > defIdx)
            {
                var defOp = instrs[defIdx].Op;
                if (defOp is IrOp.Arg or IrOp.ConstI32 or IrOp.ConstI64 or IrOp.ConstF64)
                    continue;

                if (barrierPrefix[lastUseIndex[v]] != barrierPrefix[defIdx + 1])
                    vals[v].MustHome = true;
            }
        }

        // Bound peak live cache GPR pressure so we don't save/restore unused callee-saved GPRs!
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

        int availGprCount = Math.Min(AllAllocatableGprs.Length - pinnedGprUsed, maxLiveGprs);
        X64Reg[] cacheGprs;
        if (availGprCount == 0)
        {
            cacheGprs = Array.Empty<X64Reg>();
        }
        else if (pinnedGprUsed == 0 && availGprCount == AllAllocatableGprs.Length)
        {
            cacheGprs = AllAllocatableGprs;
        }
        else
        {
            cacheGprs = new X64Reg[availGprCount];
            int cgIdx = 0;
            for (int r = 0; r < AllAllocatableGprs.Length && cgIdx < availGprCount; r++)
            {
                if ((claimedGprMask & (1u << (int)AllAllocatableGprs[r])) == 0)
                    cacheGprs[cgIdx++] = AllAllocatableGprs[r];
            }
        }

        var allXmms = isWindows ? WinAllocatableXmms : SysVAllocatableXmms;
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

        // Determine exact callee-saved GPRs touched by this function
        uint usedGprMask = claimedGprMask;
        for (int r = 0; r < cacheGprs.Length; r++)
            usedGprMask |= 1u << (int)cacheGprs[r];

        bool saveRbx = (usedGprMask & (1u << (int)X64Reg.Rbx)) != 0;
        bool saveR13 = usesBuiltInHelpers;
        bool saveR14 = usesBuffers;
        bool saveR15 = (usedGprMask & (1u << (int)X64Reg.R15)) != 0;
        bool saveRsi = isWindows && (usedGprMask & (1u << (int)X64Reg.Rsi)) != 0;
        bool saveRdi = isWindows && (usedGprMask & (1u << (int)X64Reg.Rdi)) != 0;

        int savedCount = 1 // R12 (RegCtx)
            + (saveRbx ? 1 : 0)
            + (saveR13 ? 1 : 0)
            + (saveR14 ? 1 : 0)
            + (saveR15 ? 1 : 0)
            + (saveRsi ? 1 : 0)
            + (saveRdi ? 1 : 0);
        int savedRegsBytes = savedCount * 8;

        int paramCount = fn.Signature.Parameters.Length;
        int paramSlots = argUsedMask == 0 ? 0 : paramCount;
        int argsBaseDisp = -(savedRegsBytes + 8);
        int nextSlotDisp = argsBaseDisp - paramSlots * 8;

        for (int loc = 0; loc < localHomes.Length; loc++)
        {
            if (localHomes[loc].Kind == LocalHomeKind.Stack)
            {
                localHomes[loc].StackDisp = nextSlotDisp;
                nextSlotDisp -= 8;
            }
        }

        for (int v = 0; v < valCount; v++)
        {
            if (vals[v].MustHome)
            {
                vals[v].StackDisp = nextSlotDisp;
                nextSlotDisp -= 8;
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

        int usedSlotsBytes = argsBaseDisp - nextSlotDisp;
        int outgoingAreaBytes = isLeafFn ? 0 : 64;
        int subRsp;
        if (isLeafFn && usedSlotsBytes == 0)
        {
            subRsp = 0;
        }
        else
        {
            int totalFromRbp = (savedRegsBytes + usedSlotsBytes + outgoingAreaBytes + 15) & ~15;
            subRsp = totalFromRbp - savedRegsBytes;
        }

        // Labels & lazy constant/switch pools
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

        // --- Prologue ---
        asm.Push(X64Reg.Rbp);
        asm.Mov64(X64Reg.Rbp, X64Reg.Rsp);
        if (saveRbx) asm.Push(X64Reg.Rbx);
        asm.Push(X64Reg.R12);
        if (saveR13) asm.Push(X64Reg.R13);
        if (saveR14) asm.Push(X64Reg.R14);
        if (saveR15) asm.Push(X64Reg.R15);
        if (saveRsi) asm.Push(X64Reg.Rsi);
        if (saveRdi) asm.Push(X64Reg.Rdi);
        if (subRsp > 0)
            asm.SubImm64(X64Reg.Rsp, subRsp);

        if (isWindows)
        {
            asm.Mov64(RegCtx, X64Reg.Rcx);
            if ((argUsedMask & 1u) != 0) asm.MovStore64(X64Reg.Rbp, argsBaseDisp, X64Reg.Rdx);
            if ((argUsedMask & 2u) != 0) asm.MovStore64(X64Reg.Rbp, argsBaseDisp - 8, X64Reg.R8);
            if ((argUsedMask & 4u) != 0) asm.MovStore64(X64Reg.Rbp, argsBaseDisp - 16, X64Reg.R9);
            if ((argUsedMask & 8u) != 0) { asm.MovLoad64(Tmp0, X64Reg.Rbp, 48); asm.MovStore64(X64Reg.Rbp, argsBaseDisp - 24, Tmp0); }
        }
        else
        {
            asm.Mov64(RegCtx, X64Reg.Rdi);
            if ((argUsedMask & 1u) != 0) asm.MovStore64(X64Reg.Rbp, argsBaseDisp, X64Reg.Rsi);
            if ((argUsedMask & 2u) != 0) asm.MovStore64(X64Reg.Rbp, argsBaseDisp - 8, X64Reg.Rdx);
            if ((argUsedMask & 4u) != 0) asm.MovStore64(X64Reg.Rbp, argsBaseDisp - 16, X64Reg.Rcx);
            if ((argUsedMask & 8u) != 0) asm.MovStore64(X64Reg.Rbp, argsBaseDisp - 24, X64Reg.R8);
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
            if (vals[dest].MustHome) { EmitLoadF64Const(FpTmp0, bits); DefineXmmResult(dest, FpTmp0); }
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
                    EmitLoadF64Const(target, st.ConstVal);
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

        X64Xmm GetXmmOrLoad(int v, X64Xmm fallback)
        {
            ref var st = ref vals[v];
            if (st.Kind is ValKind.Xmm or ValKind.FixedXmm)
            {
                var reg = (X64Xmm)st.Reg;
                FreeValueIfDead(v);
                return reg;
            }
            return LoadXmmInto(v, fallback);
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
                for (int s = 0; s < cacheGprs.Length; s++)
                {
                    if (cacheGprs[s] == dstReg && gprOwner[s] == -1)
                    {
                        gprOwner[s] = dest;
                        vals[dest].Kind = ValKind.Gpr;
                        vals[dest].Reg = (byte)dstReg;
                        vals[dest].Slot = (sbyte)s;
                        return;
                    }
                }
            }

            DefineGprResult(dest, dstReg, is64);
        }

        X64Xmm PrepareXmmDest(int dest, int curIdx, int lhsVal, int rhsVal, out bool isDirectFixed)
        {
            isDirectFixed = false;
            if (dest < 0 || vals[dest].RemainingUses == 0 || vals[dest].MustHome)
                return FpTmp0;

            int avoidReg = -1;
            if (rhsVal >= 0 && rhsVal != lhsVal && vals[rhsVal].Kind is ValKind.Xmm or ValKind.FixedXmm)
                avoidReg = vals[rhsVal].Reg;

            // 1. Target Return (Xmm0 -> Rax) or pinned StoreLocal directly when next instruction consumes this single-use value.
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

            // 2. Reuse dying lhs cache XMM in place.
            if (lhsVal >= 0 && vals[lhsVal].Kind == ValKind.Xmm)
            {
                int lhsReg = vals[lhsVal].Reg;
                bool lhsDiesHere = (lhsVal != rhsVal && vals[lhsVal].RemainingUses == 1)
                    || (lhsVal == rhsVal && vals[lhsVal].RemainingUses == 2);
                if (lhsDiesHere && lhsReg != avoidReg)
                    return (X64Xmm)lhsReg;
            }

            // 3. Claim first free cache XMM that doesn't collide with rhs.
            for (int s = 0; s < cacheXmms.Length; s++)
            {
                if (xmmOwner[s] == -1 && (int)cacheXmms[s] != avoidReg)
                    return cacheXmms[s];
            }

            return FpTmp0;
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
                    vals[dest].Slot = (sbyte)s;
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
                    vals[dest].Slot = (sbyte)s;
                    return;
                }
            }

            asm.MovsdStore(X64Reg.Rbp, vals[dest].StackDisp, srcXmm);
            vals[dest].Kind = ValKind.Stack;
        }

        void EmitCheckedBufferAddress(int bufId, int offsetValId, int width, bool isWrite)
        {
            // LoadGprInto(..., Tmp1, is64: false) writes 32-bit ecx, zero-extending rcx to (ulong)(uint)offset32.
            LoadGprInto(offsetValId, Tmp1, is64: false);

            asm.CmpMem32Imm(RegCtx, NativeExecContext.OffsetBufferCount, bufId);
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
                asm.TestMem8Imm(descBase, descOff + NativeBufferDescriptor.OffsetFlags, (byte)BufferFlags.Writable);
                asm.Jcc(X64Cond.E, lblTrapReadOnlyBuf);
            }

            // Single-branch 64-bit unsigned check: (ulong)(uint)offset32 + (ulong)width > (ulong)ByteLength
            // Catches both negative offset32 (>= 0x8000_0000) and 32-bit signed overflow without wrapping!
            asm.Lea(Tmp0, Tmp1, width);
            asm.MovLoad32(Tmp3, descBase, descOff + NativeBufferDescriptor.OffsetByteLength);
            asm.Cmp64(Tmp0, Tmp3);
            asm.Jcc(X64Cond.A, lblTrapBufOob);

            asm.MovLoad64(Tmp3, descBase, descOff + NativeBufferDescriptor.OffsetPtr);
            asm.Add64(Tmp3, Tmp1);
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

        // Emits data pointer into Tmp3 (+ disp) using compile-time ConstData[dataId].Length!
        // Returns false if statically proven out-of-bounds (already emitted Jmp(lblTrapDataOob)).
        bool EmitCheckedDataAddress(int dataId, int offsetValId, int width, out int constDisp)
        {
            int dataLen = module.ConstData[dataId].Length;
            long descOff64 = (long)dataId * NativeDataDescriptor.StructSize;

            void LoadDataPtr()
            {
                asm.MovLoad64(Tmp4, RegCtx, NativeExecContext.OffsetData);
                if (descOff64 + NativeDataDescriptor.StructSize <= int.MaxValue)
                {
                    asm.MovLoad64(Tmp3, Tmp4, (int)descOff64 + NativeDataDescriptor.OffsetPtr);
                }
                else
                {
                    asm.MovImm64(Tmp3, descOff64);
                    asm.Add64(Tmp4, Tmp3);
                    asm.MovLoad64(Tmp3, Tmp4, NativeDataDescriptor.OffsetPtr);
                }
            }

            if (IsConstI32(offsetValId, out int constOff))
            {
                FreeValueIfDead(offsetValId);
                if (dataLen < width || (uint)constOff > (uint)(dataLen - width))
                {
                    asm.Jmp(lblTrapDataOob);
                    constDisp = 0;
                    return false;
                }
                LoadDataPtr();
                constDisp = constOff;
                return true;
            }

            LoadGprInto(offsetValId, Tmp1, is64: false);
            if (dataLen < width)
            {
                asm.Jmp(lblTrapDataOob);
                constDisp = 0;
                return false;
            }

            asm.CmpImm32(Tmp1, dataLen - width);
            asm.Jcc(X64Cond.A, lblTrapDataOob);
            LoadDataPtr();
            asm.Add64(Tmp3, Tmp1);
            constDisp = 0;
            return true;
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

        static X64Reg GetCallArgReg(bool win, int idx) => win
            ? idx switch { 0 => X64Reg.Rdx, 1 => X64Reg.R8, 2 => X64Reg.R9, _ => Tmp0 }
            : idx switch { 0 => X64Reg.Rsi, 1 => X64Reg.Rdx, 2 => X64Reg.Rcx, _ => X64Reg.R8 };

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
                    else if (ins.ResultType == IrType.F64)
                    {
                        var dst = PrepareXmmDest(ins.Dest, i, -1, -1, out bool df);
                        asm.MovsdLoad(dst, X64Reg.Rbp, lh.StackDisp);
                        CommitXmmDest(ins.Dest, dst, df);
                    }
                    else if (ins.ResultType == IrType.I64)
                    {
                        var dst = PrepareGprDest(ins.Dest, i, -1, -1, out bool df);
                        asm.MovLoad64(dst, X64Reg.Rbp, lh.StackDisp);
                        CommitGprDest(ins.Dest, dst, df, true);
                    }
                    else
                    {
                        var dst = PrepareGprDest(ins.Dest, i, -1, -1, out bool df);
                        asm.MovLoad32(dst, X64Reg.Rbp, lh.StackDisp);
                        CommitGprDest(ins.Dest, dst, df, false);
                    }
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
                    else if (locType == IrType.F64) { var src = GetXmmOrLoad(ins.Src1, FpTmp0); asm.MovsdStore(X64Reg.Rbp, lh.StackDisp, src); }
                    else if (locType == IrType.I64) { var src = GetGprOrLoad(ins.Src1, Tmp0, true); asm.MovStore64(X64Reg.Rbp, lh.StackDisp, src); }
                    else if (IsConstI32(ins.Src1, out int storeImm)) { FreeValueIfDead(ins.Src1); asm.MovStoreMemImm32(X64Reg.Rbp, lh.StackDisp, storeImm); }
                    else { var src = GetGprOrLoad(ins.Src1, Tmp0, false); asm.MovStore32(X64Reg.Rbp, lh.StackDisp, src); }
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
                    else if (IsConstI32(ins.Src1, out int mulImmR))
                    { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, -1, out bool df); var lhs = GetGprOrLoad(ins.Src0, dst, false); FreeValueIfDead(ins.Src1); asm.ImulImm32(dst, lhs, mulImmR); CommitGprDest(ins.Dest, dst, df, false); }
                    else if (IsConstI32(ins.Src0, out int mulImmL))
                    { var dst = PrepareGprDest(ins.Dest, i, ins.Src1, -1, out bool df); FreeValueIfDead(ins.Src0); var rhs = GetGprOrLoad(ins.Src1, dst, false); asm.ImulImm32(dst, rhs, mulImmL); CommitGprDest(ins.Dest, dst, df, false); }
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
                    else if (IsConstI32(ins.Src1, out int andImmR)) { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadGprInto(ins.Src0, dst, false); FreeValueIfDead(ins.Src1); asm.AndImm32(dst, andImmR); CommitGprDest(ins.Dest, dst, df, false); }
                    else if (IsConstI32(ins.Src0, out int andImmL)) { var dst = PrepareGprDest(ins.Dest, i, ins.Src1, -1, out bool df); FreeValueIfDead(ins.Src0); LoadGprInto(ins.Src1, dst, false); asm.AndImm32(dst, andImmL); CommitGprDest(ins.Dest, dst, df, false); }
                    else { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, ins.Src1, out bool df); LoadGprInto(ins.Src0, dst, false); var rhs = GetGprOrLoad(ins.Src1, Tmp1, false); asm.And32(dst, rhs); CommitGprDest(ins.Dest, dst, df, false); }
                    break;
                case IrOp.OrI32:
                    if (IsConstI32(ins.Src0, out int oa32) && IsConstI32(ins.Src1, out int ob32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, oa32 | ob32); }
                    else if (IsConstI32(ins.Src1, out int orImmR)) { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadGprInto(ins.Src0, dst, false); FreeValueIfDead(ins.Src1); asm.OrImm32(dst, orImmR); CommitGprDest(ins.Dest, dst, df, false); }
                    else if (IsConstI32(ins.Src0, out int orImmL)) { var dst = PrepareGprDest(ins.Dest, i, ins.Src1, -1, out bool df); FreeValueIfDead(ins.Src0); LoadGprInto(ins.Src1, dst, false); asm.OrImm32(dst, orImmL); CommitGprDest(ins.Dest, dst, df, false); }
                    else { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, ins.Src1, out bool df); LoadGprInto(ins.Src0, dst, false); var rhs = GetGprOrLoad(ins.Src1, Tmp1, false); asm.Or32(dst, rhs); CommitGprDest(ins.Dest, dst, df, false); }
                    break;
                case IrOp.XorI32:
                    if (IsConstI32(ins.Src0, out int xa32) && IsConstI32(ins.Src1, out int xb32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, xa32 ^ xb32); }
                    else if (IsConstI32(ins.Src1, out int xorImmR)) { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadGprInto(ins.Src0, dst, false); FreeValueIfDead(ins.Src1); asm.XorImm32(dst, xorImmR); CommitGprDest(ins.Dest, dst, df, false); }
                    else if (IsConstI32(ins.Src0, out int xorImmL)) { var dst = PrepareGprDest(ins.Dest, i, ins.Src1, -1, out bool df); FreeValueIfDead(ins.Src0); LoadGprInto(ins.Src1, dst, false); asm.XorImm32(dst, xorImmL); CommitGprDest(ins.Dest, dst, df, false); }
                    else { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, ins.Src1, out bool df); LoadGprInto(ins.Src0, dst, false); var rhs = GetGprOrLoad(ins.Src1, Tmp1, false); asm.Xor32(dst, rhs); CommitGprDest(ins.Dest, dst, df, false); }
                    break;
                case IrOp.ShlI32:
                    if (IsConstI32(ins.Src0, out int la32) && IsConstI32(ins.Src1, out int lb32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, la32 << (lb32 & 31)); }
                    else if (IsConstI32(ins.Src1, out int shlImm)) { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadGprInto(ins.Src0, dst, false); FreeValueIfDead(ins.Src1); asm.Shl32Imm(dst, (byte)(shlImm & 31)); CommitGprDest(ins.Dest, dst, df, false); }
                    else { LoadGprInto(ins.Src0, Tmp0, false); LoadGprInto(ins.Src1, X64Reg.Rcx, false); asm.Shl32Cl(Tmp0); DefineGprResult(ins.Dest, Tmp0, false); }
                    break;
                case IrOp.ShrSI32:
                    if (IsConstI32(ins.Src0, out int ra32) && IsConstI32(ins.Src1, out int rb32)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI32(ins.Dest, ra32 >> (rb32 & 31)); }
                    else if (IsConstI32(ins.Src1, out int sarImm)) { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadGprInto(ins.Src0, dst, false); FreeValueIfDead(ins.Src1); asm.Sar32Imm(dst, (byte)(sarImm & 31)); CommitGprDest(ins.Dest, dst, df, false); }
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
                    else if (IsConstI64(ins.Src1, out long m64ImmR) && m64ImmR >= int.MinValue && m64ImmR <= int.MaxValue)
                    { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, -1, out bool df); var lhs = GetGprOrLoad(ins.Src0, dst, true); FreeValueIfDead(ins.Src1); asm.ImulImm64(dst, lhs, (int)m64ImmR); CommitGprDest(ins.Dest, dst, df, true); }
                    else if (IsConstI64(ins.Src0, out long m64ImmL) && m64ImmL >= int.MinValue && m64ImmL <= int.MaxValue)
                    { var dst = PrepareGprDest(ins.Dest, i, ins.Src1, -1, out bool df); FreeValueIfDead(ins.Src0); var rhs = GetGprOrLoad(ins.Src1, dst, true); asm.ImulImm64(dst, rhs, (int)m64ImmL); CommitGprDest(ins.Dest, dst, df, true); }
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
                    else { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadGprInto(ins.Src0, dst, true); asm.Neg64(dst); CommitGprDest(ins.Dest, dst, df, true); }
                    break;
                case IrOp.AndI64:
                    if (IsConstI64(ins.Src0, out long aa64) && IsConstI64(ins.Src1, out long ab64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, aa64 & ab64); }
                    else if (IsConstI64(ins.Src1, out long and64R) && and64R >= int.MinValue && and64R <= int.MaxValue)
                    { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadGprInto(ins.Src0, dst, true); FreeValueIfDead(ins.Src1); asm.AndImm64(dst, (int)and64R); CommitGprDest(ins.Dest, dst, df, true); }
                    else if (IsConstI64(ins.Src0, out long and64L) && and64L >= int.MinValue && and64L <= int.MaxValue)
                    { var dst = PrepareGprDest(ins.Dest, i, ins.Src1, -1, out bool df); FreeValueIfDead(ins.Src0); LoadGprInto(ins.Src1, dst, true); asm.AndImm64(dst, (int)and64L); CommitGprDest(ins.Dest, dst, df, true); }
                    else { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, ins.Src1, out bool df); LoadGprInto(ins.Src0, dst, true); var rhs = GetGprOrLoad(ins.Src1, Tmp1, true); asm.And64(dst, rhs); CommitGprDest(ins.Dest, dst, df, true); }
                    break;
                case IrOp.OrI64:
                    if (IsConstI64(ins.Src0, out long oa64) && IsConstI64(ins.Src1, out long ob64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, oa64 | ob64); }
                    else if (IsConstI64(ins.Src1, out long or64R) && or64R >= int.MinValue && or64R <= int.MaxValue)
                    { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadGprInto(ins.Src0, dst, true); FreeValueIfDead(ins.Src1); asm.OrImm64(dst, (int)or64R); CommitGprDest(ins.Dest, dst, df, true); }
                    else if (IsConstI64(ins.Src0, out long or64L) && or64L >= int.MinValue && or64L <= int.MaxValue)
                    { var dst = PrepareGprDest(ins.Dest, i, ins.Src1, -1, out bool df); FreeValueIfDead(ins.Src0); LoadGprInto(ins.Src1, dst, true); asm.OrImm64(dst, (int)or64L); CommitGprDest(ins.Dest, dst, df, true); }
                    else { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, ins.Src1, out bool df); LoadGprInto(ins.Src0, dst, true); var rhs = GetGprOrLoad(ins.Src1, Tmp1, true); asm.Or64(dst, rhs); CommitGprDest(ins.Dest, dst, df, true); }
                    break;
                case IrOp.XorI64:
                    if (IsConstI64(ins.Src0, out long xa64) && IsConstI64(ins.Src1, out long xb64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, xa64 ^ xb64); }
                    else if (IsConstI64(ins.Src1, out long xor64R) && xor64R >= int.MinValue && xor64R <= int.MaxValue)
                    { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadGprInto(ins.Src0, dst, true); FreeValueIfDead(ins.Src1); asm.XorImm64(dst, (int)xor64R); CommitGprDest(ins.Dest, dst, df, true); }
                    else if (IsConstI64(ins.Src0, out long xor64L) && xor64L >= int.MinValue && xor64L <= int.MaxValue)
                    { var dst = PrepareGprDest(ins.Dest, i, ins.Src1, -1, out bool df); FreeValueIfDead(ins.Src0); LoadGprInto(ins.Src1, dst, true); asm.XorImm64(dst, (int)xor64L); CommitGprDest(ins.Dest, dst, df, true); }
                    else { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, ins.Src1, out bool df); LoadGprInto(ins.Src0, dst, true); var rhs = GetGprOrLoad(ins.Src1, Tmp1, true); asm.Xor64(dst, rhs); CommitGprDest(ins.Dest, dst, df, true); }
                    break;
                case IrOp.ShlI64:
                    if (IsConstI64(ins.Src0, out long la64) && IsConstI64(ins.Src1, out long lb64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, la64 << ((int)lb64 & 63)); }
                    else if (IsConstI64(ins.Src1, out long s64l)) { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadGprInto(ins.Src0, dst, true); FreeValueIfDead(ins.Src1); asm.Shl64Imm(dst, (byte)((int)s64l & 63)); CommitGprDest(ins.Dest, dst, df, true); }
                    else { LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, X64Reg.Rcx, true); asm.Shl64Cl(Tmp0); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.ShrSI64:
                    if (IsConstI64(ins.Src0, out long ra64) && IsConstI64(ins.Src1, out long rb64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, ra64 >> ((int)rb64 & 63)); }
                    else if (IsConstI64(ins.Src1, out long s64sar)) { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadGprInto(ins.Src0, dst, true); FreeValueIfDead(ins.Src1); asm.Sar64Imm(dst, (byte)((int)s64sar & 63)); CommitGprDest(ins.Dest, dst, df, true); }
                    else { LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, X64Reg.Rcx, true); asm.Sar64Cl(Tmp0); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;
                case IrOp.ShrUI64:
                    if (IsConstI64(ins.Src0, out long ua64) && IsConstI64(ins.Src1, out long ub64)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstI64(ins.Dest, (long)((ulong)ua64 >> ((int)ub64 & 63))); }
                    else if (IsConstI64(ins.Src1, out long s64u)) { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadGprInto(ins.Src0, dst, true); FreeValueIfDead(ins.Src1); asm.Shr64Imm(dst, (byte)((int)s64u & 63)); CommitGprDest(ins.Dest, dst, df, true); }
                    else { LoadGprInto(ins.Src0, Tmp0, true); LoadGprInto(ins.Src1, X64Reg.Rcx, true); asm.Shr64Cl(Tmp0); DefineGprResult(ins.Dest, Tmp0, true); }
                    break;

                // --- F64 ALU (compute-in-place dest + constant folding + RIP-relative memory operands) ---
                case IrOp.AddF64:
                    if (IsConstF64(ins.Src0, out double fa0) && IsConstF64(ins.Src1, out double fb0)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstF64(ins.Dest, fa0 + fb0); }
                    else if (IsConstF64Bits(ins.Src1, out long addBitsR)) { var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadXmmInto(ins.Src0, dst); FreeValueIfDead(ins.Src1); asm.AddsdRipLabel(dst, GetF64ConstLabel(addBitsR)); CommitXmmDest(ins.Dest, dst, df); }
                    else if (IsConstF64Bits(ins.Src0, out long addBitsL)) { var dst = PrepareXmmDest(ins.Dest, i, ins.Src1, -1, out bool df); FreeValueIfDead(ins.Src0); LoadXmmInto(ins.Src1, dst); asm.AddsdRipLabel(dst, GetF64ConstLabel(addBitsL)); CommitXmmDest(ins.Dest, dst, df); }
                    else { var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, ins.Src1, out bool df); LoadXmmInto(ins.Src0, dst); var rhs = GetXmmOrLoad(ins.Src1, FpTmp1); asm.Addsd(dst, rhs); CommitXmmDest(ins.Dest, dst, df); }
                    break;
                case IrOp.SubF64:
                    if (IsConstF64(ins.Src0, out double fa1) && IsConstF64(ins.Src1, out double fb1)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstF64(ins.Dest, fa1 - fb1); }
                    else if (IsConstF64Bits(ins.Src1, out long subBitsR)) { var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadXmmInto(ins.Src0, dst); FreeValueIfDead(ins.Src1); asm.SubsdRipLabel(dst, GetF64ConstLabel(subBitsR)); CommitXmmDest(ins.Dest, dst, df); }
                    else { var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, ins.Src1, out bool df); LoadXmmInto(ins.Src0, dst); var rhs = GetXmmOrLoad(ins.Src1, FpTmp1); asm.Subsd(dst, rhs); CommitXmmDest(ins.Dest, dst, df); }
                    break;
                case IrOp.MulF64:
                    if (IsConstF64(ins.Src0, out double fa2) && IsConstF64(ins.Src1, out double fb2)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstF64(ins.Dest, fa2 * fb2); }
                    else if (IsConstF64Bits(ins.Src1, out long mulBitsR)) { var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadXmmInto(ins.Src0, dst); FreeValueIfDead(ins.Src1); asm.MulsdRipLabel(dst, GetF64ConstLabel(mulBitsR)); CommitXmmDest(ins.Dest, dst, df); }
                    else if (IsConstF64Bits(ins.Src0, out long mulBitsL)) { var dst = PrepareXmmDest(ins.Dest, i, ins.Src1, -1, out bool df); FreeValueIfDead(ins.Src0); LoadXmmInto(ins.Src1, dst); asm.MulsdRipLabel(dst, GetF64ConstLabel(mulBitsL)); CommitXmmDest(ins.Dest, dst, df); }
                    else { var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, ins.Src1, out bool df); LoadXmmInto(ins.Src0, dst); var rhs = GetXmmOrLoad(ins.Src1, FpTmp1); asm.Mulsd(dst, rhs); CommitXmmDest(ins.Dest, dst, df); }
                    break;
                case IrOp.DivF64:
                    if (IsConstF64(ins.Src0, out double fa3) && IsConstF64(ins.Src1, out double fb3)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstF64(ins.Dest, fa3 / fb3); }
                    else if (IsConstF64Bits(ins.Src1, out long divBitsR)) { var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadXmmInto(ins.Src0, dst); FreeValueIfDead(ins.Src1); asm.DivsdRipLabel(dst, GetF64ConstLabel(divBitsR)); CommitXmmDest(ins.Dest, dst, df); }
                    else { var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, ins.Src1, out bool df); LoadXmmInto(ins.Src0, dst); var rhs = GetXmmOrLoad(ins.Src1, FpTmp1); asm.Divsd(dst, rhs); CommitXmmDest(ins.Dest, dst, df); }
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
                        LoadXmmInto(ins.Src0, FpTmp0); SpillAllLiveRegs();
                        asm.MovqGprFromXmm(Tmp0, FpTmp0); asm.Xor32(Tmp1, Tmp1); asm.Xor32(Tmp2, Tmp2);
                        EmitCallBuiltInHelper(BuiltInHelperIndex.FloorF64);
                        asm.MovqXmmFromGpr(FpTmp0, X64Reg.Rax); DefineXmmResult(ins.Dest, FpTmp0);
                    }
                    break;
                case IrOp.CeilF64:
                    if (hasSse41) { var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, -1, out bool df); var src = GetXmmOrLoad(ins.Src0, dst); asm.Roundsd(dst, src, 2); CommitXmmDest(ins.Dest, dst, df); }
                    else
                    {
                        LoadXmmInto(ins.Src0, FpTmp0); SpillAllLiveRegs();
                        asm.MovqGprFromXmm(Tmp0, FpTmp0); asm.Xor32(Tmp1, Tmp1); asm.Xor32(Tmp2, Tmp2);
                        EmitCallBuiltInHelper(BuiltInHelperIndex.CeilF64);
                        asm.MovqXmmFromGpr(FpTmp0, X64Reg.Rax); DefineXmmResult(ins.Dest, FpTmp0);
                    }
                    break;
                case IrOp.MinF64:
                    if (IsConstF64(ins.Src0, out double minL) && IsConstF64(ins.Src1, out double minR)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstF64(ins.Dest, minL < minR ? minL : minR); }
                    else if (IsConstF64Bits(ins.Src1, out long minBitsR)) { var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadXmmInto(ins.Src0, dst); FreeValueIfDead(ins.Src1); asm.MinsdRipLabel(dst, GetF64ConstLabel(minBitsR)); CommitXmmDest(ins.Dest, dst, df); }
                    else { var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, ins.Src1, out bool df); LoadXmmInto(ins.Src0, dst); var rhs = GetXmmOrLoad(ins.Src1, FpTmp1); asm.Minsd(dst, rhs); CommitXmmDest(ins.Dest, dst, df); }
                    break;
                case IrOp.MaxF64:
                    if (IsConstF64(ins.Src0, out double maxL) && IsConstF64(ins.Src1, out double maxR)) { FreeValueIfDead(ins.Src0); FreeValueIfDead(ins.Src1); DefineConstF64(ins.Dest, maxL > maxR ? maxL : maxR); }
                    else if (IsConstF64Bits(ins.Src1, out long maxBitsR)) { var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, -1, out bool df); LoadXmmInto(ins.Src0, dst); FreeValueIfDead(ins.Src1); asm.MaxsdRipLabel(dst, GetF64ConstLabel(maxBitsR)); CommitXmmDest(ins.Dest, dst, df); }
                    else { var dst = PrepareXmmDest(ins.Dest, i, ins.Src0, ins.Src1, out bool df); LoadXmmInto(ins.Src0, dst); var rhs = GetXmmOrLoad(ins.Src1, FpTmp1); asm.Maxsd(dst, rhs); CommitXmmDest(ins.Dest, dst, df); }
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
                case IrOp.I32ToI64:
                    if (IsConstI32(ins.Src0, out int c32to64)) { FreeValueIfDead(ins.Src0); DefineConstI64(ins.Dest, c32to64); }
                    else { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, -1, out bool df); var src = GetGprOrLoad(ins.Src0, dst, false); asm.Movsxd(dst, src); CommitGprDest(ins.Dest, dst, df, true); }
                    break;
                case IrOp.I32ToI64U:
                    if (IsConstI32(ins.Src0, out int c32to64u)) { FreeValueIfDead(ins.Src0); DefineConstI64(ins.Dest, (uint)c32to64u); }
                    else { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, -1, out bool df); var src = GetGprOrLoad(ins.Src0, dst, false); asm.Mov32(dst, src); CommitGprDest(ins.Dest, dst, df, true); }
                    break;
                case IrOp.I64ToI32:
                    if (IsConstI64(ins.Src0, out long c64to32)) { FreeValueIfDead(ins.Src0); DefineConstI32(ins.Dest, (int)c64to32); }
                    else { var dst = PrepareGprDest(ins.Dest, i, ins.Src0, -1, out bool df); var src = GetGprOrLoad(ins.Src0, dst, true); asm.Mov32(dst, src); CommitGprDest(ins.Dest, dst, df, false); }
                    break;
                case IrOp.I32ToF64:
                {
                    var dst = PrepareXmmDest(ins.Dest, i, -1, -1, out bool df);
                    var src = GetGprOrLoad(ins.Src0, Tmp0, false);
                    asm.Cvtsi2sd32(dst, src);
                    CommitXmmDest(ins.Dest, dst, df);
                    break;
                }
                case IrOp.I64ToF64:
                {
                    var dst = PrepareXmmDest(ins.Dest, i, -1, -1, out bool df);
                    var src = GetGprOrLoad(ins.Src0, Tmp0, true);
                    asm.Cvtsi2sd64(dst, src);
                    CommitXmmDest(ins.Dest, dst, df);
                    break;
                }
                case IrOp.F64ToI32:
                {
                    var dst = PrepareGprDest(ins.Dest, i, -1, -1, out bool df);
                    var src = GetXmmOrLoad(ins.Src0, FpTmp0);
                    asm.Cvttsd2si32(dst, src);
                    CommitGprDest(ins.Dest, dst, df, false);
                    break;
                }
                case IrOp.F64ToI64:
                {
                    var dst = PrepareGprDest(ins.Dest, i, -1, -1, out bool df);
                    var src = GetXmmOrLoad(ins.Src0, FpTmp0);
                    asm.Cvttsd2si64(dst, src);
                    CommitGprDest(ins.Dest, dst, df, true);
                    break;
                }
                case IrOp.BitCastI64ToF64:
                {
                    var dst = PrepareXmmDest(ins.Dest, i, -1, -1, out bool df);
                    var src = GetGprOrLoad(ins.Src0, Tmp0, true);
                    asm.MovqXmmFromGpr(dst, src);
                    CommitXmmDest(ins.Dest, dst, df);
                    break;
                }
                case IrOp.BitCastF64ToI64:
                {
                    var dst = PrepareGprDest(ins.Dest, i, -1, -1, out bool df);
                    var src = GetXmmOrLoad(ins.Src0, FpTmp0);
                    asm.MovqGprFromXmm(dst, src);
                    CommitGprDest(ins.Dest, dst, df, true);
                    break;
                }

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
                        var a = GetXmmOrLoad(ins.Src0, FpTmp0); FreeValueIfDead(ins.Src1);
                        if (fused) SpillAllLiveRegs();
                        asm.UcomisdRipLabel(a, GetF64ConstLabel(eqBitsR));
                    }
                    else if (IsConstF64Bits(ins.Src0, out long eqBitsL))
                    {
                        FreeValueIfDead(ins.Src0); var b = GetXmmOrLoad(ins.Src1, FpTmp0);
                        if (fused) SpillAllLiveRegs();
                        asm.UcomisdRipLabel(b, GetF64ConstLabel(eqBitsL));
                    }
                    else
                    {
                        var a = GetXmmOrLoad(ins.Src0, FpTmp0);
                        var b = GetXmmOrLoad(ins.Src1, FpTmp1);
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
                        var a = GetXmmOrLoad(ins.Src0, FpTmp0); FreeValueIfDead(ins.Src1);
                        if (fused) SpillAllLiveRegs();
                        asm.UcomisdRipLabel(a, GetF64ConstLabel(cmpBitsR));
                    }
                    else if (swap && IsConstF64Bits(ins.Src0, out long cmpBitsL))
                    {
                        FreeValueIfDead(ins.Src0);
                        var b = GetXmmOrLoad(ins.Src1, FpTmp0);
                        if (fused) SpillAllLiveRegs();
                        asm.UcomisdRipLabel(b, GetF64ConstLabel(cmpBitsL));
                    }
                    else
                    {
                        var a = GetXmmOrLoad(ins.Src0, FpTmp0);
                        var b = GetXmmOrLoad(ins.Src1, FpTmp1);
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

                // --- Bounds-Checked Buffers ---
                case IrOp.BufLen:
                {
                    asm.CmpMem32Imm(RegCtx, NativeExecContext.OffsetBufferCount, ins.Aux);
                    asm.Jcc(X64Cond.BE, lblTrapInvalidBuf);
                    var dst = PrepareGprDest(ins.Dest, i, -1, -1, out bool df);
                    long descOff64 = (long)ins.Aux * NativeBufferDescriptor.StructSize;
                    if (descOff64 + NativeBufferDescriptor.OffsetByteLength <= int.MaxValue)
                    {
                        asm.MovLoad32(dst, RegBuffers, (int)descOff64 + NativeBufferDescriptor.OffsetByteLength);
                    }
                    else
                    {
                        asm.MovImm64(Tmp4, descOff64);
                        asm.Add64(Tmp4, RegBuffers);
                        asm.MovLoad32(dst, Tmp4, NativeBufferDescriptor.OffsetByteLength);
                    }
                    CommitGprDest(ins.Dest, dst, df, false);
                    break;
                }
                case IrOp.BufLoadU8:
                {
                    EmitCheckedBufferAddress(ins.Aux, ins.Src0, 1, false);
                    var dst = PrepareGprDest(ins.Dest, i, -1, -1, out bool df);
                    asm.MovLoadU8(dst, Tmp3, 0);
                    CommitGprDest(ins.Dest, dst, df, false);
                    break;
                }
                case IrOp.BufLoadU16:
                {
                    EmitCheckedBufferAddress(ins.Aux, ins.Src0, 2, false);
                    var dst = PrepareGprDest(ins.Dest, i, -1, -1, out bool df);
                    asm.MovLoadU16(dst, Tmp3, 0);
                    CommitGprDest(ins.Dest, dst, df, false);
                    break;
                }
                case IrOp.BufLoadI32:
                {
                    EmitCheckedBufferAddress(ins.Aux, ins.Src0, 4, false);
                    var dst = PrepareGprDest(ins.Dest, i, -1, -1, out bool df);
                    asm.MovLoad32(dst, Tmp3, 0);
                    CommitGprDest(ins.Dest, dst, df, false);
                    break;
                }
                case IrOp.BufLoadI64:
                {
                    EmitCheckedBufferAddress(ins.Aux, ins.Src0, 8, false);
                    var dst = PrepareGprDest(ins.Dest, i, -1, -1, out bool df);
                    asm.MovLoad64(dst, Tmp3, 0);
                    CommitGprDest(ins.Dest, dst, df, true);
                    break;
                }
                case IrOp.BufLoadF64:
                {
                    EmitCheckedBufferAddress(ins.Aux, ins.Src0, 8, false);
                    var dst = PrepareXmmDest(ins.Dest, i, -1, -1, out bool df);
                    asm.MovsdLoad(dst, Tmp3, 0);
                    CommitXmmDest(ins.Dest, dst, df);
                    break;
                }

                case IrOp.BufStoreU8:  EmitCheckedBufferAddress(ins.Aux, ins.Src0, 1, true); { var src = GetGprOrLoad(ins.Src1, Tmp0, false); asm.MovStore8(Tmp3, 0, src); } break;
                case IrOp.BufStoreU16: EmitCheckedBufferAddress(ins.Aux, ins.Src0, 2, true); { var src = GetGprOrLoad(ins.Src1, Tmp0, false); asm.MovStore16(Tmp3, 0, src); } break;
                case IrOp.BufStoreI32: EmitCheckedBufferAddress(ins.Aux, ins.Src0, 4, true); { var src = GetGprOrLoad(ins.Src1, Tmp0, false); asm.MovStore32(Tmp3, 0, src); } break;
                case IrOp.BufStoreI64: EmitCheckedBufferAddress(ins.Aux, ins.Src0, 8, true); { var src = GetGprOrLoad(ins.Src1, Tmp0, true); asm.MovStore64(Tmp3, 0, src); } break;
                case IrOp.BufStoreF64: EmitCheckedBufferAddress(ins.Aux, ins.Src0, 8, true); { var src = GetXmmOrLoad(ins.Src1, FpTmp0); asm.MovsdStore(Tmp3, 0, src); } break;

                // --- Hoisted Bounds-Checked Buffer Windows (zero per-access bounds check!) ---
                case IrOp.CheckBufWindow:
                    EmitCheckedBufferAddress(ins.Aux, ins.Src0, (int)ins.Imm, ins.Src1 != 0);
                    DefineGprResult(ins.Dest, Tmp3, true);
                    break;
                case IrOp.WindowLoadU8:
                {
                    X64Reg baseReg = LoadWindowBase(ins.Src0);
                    var dst = PrepareGprDest(ins.Dest, i, -1, -1, out bool df);
                    asm.MovLoadU8(dst, baseReg, (int)ins.Imm);
                    CommitGprDest(ins.Dest, dst, df, false);
                    break;
                }
                case IrOp.WindowLoadU16:
                {
                    X64Reg baseReg = LoadWindowBase(ins.Src0);
                    var dst = PrepareGprDest(ins.Dest, i, -1, -1, out bool df);
                    asm.MovLoadU16(dst, baseReg, (int)ins.Imm);
                    CommitGprDest(ins.Dest, dst, df, false);
                    break;
                }
                case IrOp.WindowLoadI32:
                {
                    X64Reg baseReg = LoadWindowBase(ins.Src0);
                    var dst = PrepareGprDest(ins.Dest, i, -1, -1, out bool df);
                    asm.MovLoad32(dst, baseReg, (int)ins.Imm);
                    CommitGprDest(ins.Dest, dst, df, false);
                    break;
                }
                case IrOp.WindowLoadI64:
                {
                    X64Reg baseReg = LoadWindowBase(ins.Src0);
                    var dst = PrepareGprDest(ins.Dest, i, -1, -1, out bool df);
                    asm.MovLoad64(dst, baseReg, (int)ins.Imm);
                    CommitGprDest(ins.Dest, dst, df, true);
                    break;
                }
                case IrOp.WindowLoadF64:
                {
                    X64Reg baseReg = LoadWindowBase(ins.Src0);
                    var dst = PrepareXmmDest(ins.Dest, i, -1, -1, out bool df);
                    asm.MovsdLoad(dst, baseReg, (int)ins.Imm);
                    CommitXmmDest(ins.Dest, dst, df);
                    break;
                }
                case IrOp.WindowStoreU8:
                {
                    var src = GetGprOrLoad(ins.Src1, Tmp0, false);
                    X64Reg baseReg = LoadWindowBase(ins.Src0);
                    asm.MovStore8(baseReg, (int)ins.Imm, src);
                    break;
                }
                case IrOp.WindowStoreU16:
                {
                    var src = GetGprOrLoad(ins.Src1, Tmp0, false);
                    X64Reg baseReg = LoadWindowBase(ins.Src0);
                    asm.MovStore16(baseReg, (int)ins.Imm, src);
                    break;
                }
                case IrOp.WindowStoreI32:
                {
                    var src = GetGprOrLoad(ins.Src1, Tmp0, false);
                    X64Reg baseReg = LoadWindowBase(ins.Src0);
                    asm.MovStore32(baseReg, (int)ins.Imm, src);
                    break;
                }
                case IrOp.WindowStoreI64:
                {
                    var src = GetGprOrLoad(ins.Src1, Tmp0, true);
                    X64Reg baseReg = LoadWindowBase(ins.Src0);
                    asm.MovStore64(baseReg, (int)ins.Imm, src);
                    break;
                }
                case IrOp.WindowStoreF64:
                {
                    var src = GetXmmOrLoad(ins.Src1, FpTmp0);
                    X64Reg baseReg = LoadWindowBase(ins.Src0);
                    asm.MovsdStore(baseReg, (int)ins.Imm, src);
                    break;
                }

                // --- Read-Only Constant Data ---
                case IrOp.DataLen:
                    DefineConstI32(ins.Dest, module.ConstData[ins.Aux].Length);
                    break;
                case IrOp.DataLoadU8:
                    if (EmitCheckedDataAddress(ins.Aux, ins.Src0, 1, out int dDisp8))
                    {
                        var dst = PrepareGprDest(ins.Dest, i, -1, -1, out bool df);
                        asm.MovLoadU8(dst, Tmp3, dDisp8);
                        CommitGprDest(ins.Dest, dst, df, false);
                    }
                    else DefineConstI32(ins.Dest, 0);
                    break;
                case IrOp.DataLoadU16:
                    if (EmitCheckedDataAddress(ins.Aux, ins.Src0, 2, out int dDisp16))
                    {
                        var dst = PrepareGprDest(ins.Dest, i, -1, -1, out bool df);
                        asm.MovLoadU16(dst, Tmp3, dDisp16);
                        CommitGprDest(ins.Dest, dst, df, false);
                    }
                    else DefineConstI32(ins.Dest, 0);
                    break;
                case IrOp.DataLoadI64:
                    if (EmitCheckedDataAddress(ins.Aux, ins.Src0, 8, out int dDisp64))
                    {
                        var dst = PrepareGprDest(ins.Dest, i, -1, -1, out bool df);
                        asm.MovLoad64(dst, Tmp3, dDisp64);
                        CommitGprDest(ins.Dest, dst, df, true);
                    }
                    else DefineConstI64(ins.Dest, 0);
                    break;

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
                    pendingSwitchTables ??= new List<(int, int[])>(2);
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
                        if (fn.Signature.ReturnType == IrType.F64)
                        {
                            var xmm = GetXmmOrLoad(ins.Src0, FpTmp0);
                            asm.MovqGprFromXmm(X64Reg.Rax, xmm);
                        }
                        else if (fn.Signature.ReturnType == IrType.I64)
                        {
                            LoadGprInto(ins.Src0, X64Reg.Rax, true);
                        }
                        else
                        {
                            LoadGprInto(ins.Src0, X64Reg.Rax, false);
                            asm.Movsxd(X64Reg.Rax, X64Reg.Rax);
                        }
                    }
                    else asm.Xor32(X64Reg.Rax, X64Reg.Rax);
                    if (i != instrs.Length - 1)
                        asm.Jmp(lblEpilogueDec);
                    break;

                // --- Calls ---
                case IrOp.CallLocal:
                {
                    var argIds = fn.CallArgs[ins.Src0].ArgValueIds;
                    bool canLoadDirect = true;
                    for (int a = 0; a < argIds.Length && canLoadDirect; a++)
                    {
                        if (isWindows && a == 3) continue;
                        var target = GetCallArgReg(isWindows, a);
                        for (int b = a + 1; b < argIds.Length; b++)
                        {
                            int bv = argIds[b];
                            if (bv != argIds[a] && vals[bv].Kind is ValKind.Gpr or ValKind.FixedGpr && (X64Reg)vals[bv].Reg == target)
                            {
                                canLoadDirect = false;
                                break;
                            }
                        }
                    }

                    if (canLoadDirect)
                    {
                        for (int a = 0; a < argIds.Length; a++)
                        {
                            int argVal = argIds[a];
                            var vt = fn.ValueTypes[argVal];
                            if (isWindows && a == 3)
                            {
                                if (vt == IrType.F64) { var xmm = GetXmmOrLoad(argVal, FpTmp0); asm.MovsdStore(X64Reg.Rsp, 32, xmm); }
                                else if (vt == IrType.I64) { var gpr = GetGprOrLoad(argVal, Tmp0, true); asm.MovStore64(X64Reg.Rsp, 32, gpr); }
                                else { LoadGprInto(argVal, Tmp0, false); asm.Movsxd(Tmp0, Tmp0); asm.MovStore64(X64Reg.Rsp, 32, Tmp0); }
                            }
                            else
                            {
                                var target = GetCallArgReg(isWindows, a);
                                if (vt == IrType.F64) { var xmm = GetXmmOrLoad(argVal, FpTmp0); asm.MovqGprFromXmm(target, xmm); }
                                else if (vt == IrType.I64) { LoadGprInto(argVal, target, true); }
                                else if (IsConstI32(argVal, out int cArg)) { FreeValueIfDead(argVal); asm.MovImm64(target, cArg); }
                                else { LoadGprInto(argVal, target, false); asm.Movsxd(target, target); }
                            }
                        }
                        SpillAllLiveRegs();
                        asm.Mov64(isWindows ? X64Reg.Rcx : X64Reg.Rdi, RegCtx);
                    }
                    else
                    {
                        for (int a = 0; a < argIds.Length; a++)
                        {
                            int argVal = argIds[a];
                            if (fn.ValueTypes[argVal] == IrType.F64) { var xmm = GetXmmOrLoad(argVal, FpTmp0); asm.MovsdStore(X64Reg.Rsp, 32 + a * 8, xmm); }
                            else if (fn.ValueTypes[argVal] == IrType.I64) { var gpr = GetGprOrLoad(argVal, Tmp0, true); asm.MovStore64(X64Reg.Rsp, 32 + a * 8, gpr); }
                            else { LoadGprInto(argVal, Tmp0, false); asm.Movsxd(Tmp0, Tmp0); asm.MovStore64(X64Reg.Rsp, 32 + a * 8, Tmp0); }
                        }
                        SpillAllLiveRegs();

                        if (isWindows)
                        {
                            asm.Mov64(X64Reg.Rcx, RegCtx);
                            if (argIds.Length > 0) asm.MovLoad64(X64Reg.Rdx, X64Reg.Rsp, 32);
                            if (argIds.Length > 1) asm.MovLoad64(X64Reg.R8, X64Reg.Rsp, 40);
                            if (argIds.Length > 2) asm.MovLoad64(X64Reg.R9, X64Reg.Rsp, 48);
                            if (argIds.Length > 3) { asm.MovLoad64(Tmp0, X64Reg.Rsp, 56); asm.MovStore64(X64Reg.Rsp, 32, Tmp0); }
                        }
                        else
                        {
                            asm.Mov64(X64Reg.Rdi, RegCtx);
                            if (argIds.Length > 0) asm.MovLoad64(X64Reg.Rsi, X64Reg.Rsp, 32);
                            if (argIds.Length > 1) asm.MovLoad64(X64Reg.Rdx, X64Reg.Rsp, 40);
                            if (argIds.Length > 2) asm.MovLoad64(X64Reg.Rcx, X64Reg.Rsp, 48);
                            if (argIds.Length > 3) asm.MovLoad64(X64Reg.R8, X64Reg.Rsp, 56);
                        }
                    }

                    asm.CallLabel(funcEntryLabels[ins.Aux]);
                    asm.CmpMem32Imm(RegCtx, NativeExecContext.OffsetTrapCode, 0);
                    asm.Jcc(X64Cond.NE, lblEpilogueDec);

                    if (ins.Dest >= 0)
                    {
                        if (ins.ResultType == IrType.F64)
                        {
                            var dst = PrepareXmmDest(ins.Dest, i, -1, -1, out bool df);
                            asm.MovqXmmFromGpr(dst, X64Reg.Rax);
                            CommitXmmDest(ins.Dest, dst, df);
                        }
                        else
                        {
                            DefineGprResult(ins.Dest, X64Reg.Rax, ins.ResultType == IrType.I64);
                        }
                    }
                    break;
                }

                case IrOp.CallHelper:
                {
                    var argIds = fn.CallArgs[ins.Src0].ArgValueIds;
                    for (int a = 0; a < argIds.Length; a++)
                    {
                        int argVal = argIds[a];
                        if (fn.ValueTypes[argVal] == IrType.F64) { var xmm = GetXmmOrLoad(argVal, FpTmp0); asm.MovsdStore(X64Reg.Rsp, 32 + a * 8, xmm); }
                        else if (fn.ValueTypes[argVal] == IrType.I64) { var gpr = GetGprOrLoad(argVal, Tmp0, true); asm.MovStore64(X64Reg.Rsp, 32 + a * 8, gpr); }
                        else { LoadGprInto(argVal, Tmp0, false); asm.Movsxd(Tmp0, Tmp0); asm.MovStore64(X64Reg.Rsp, 32 + a * 8, Tmp0); }
                    }
                    SpillAllLiveRegs();

                    asm.MovImm32(Tmp0, ins.Aux);
                    asm.Lea(Tmp1, X64Reg.Rsp, 32);
                    asm.MovImm32(Tmp2, argIds.Length);
                    EmitCallBuiltInHelper(BuiltInHelperIndex.DispatchUserHelper);

                    if (ins.Dest >= 0)
                    {
                        if (ins.ResultType == IrType.F64)
                        {
                            var dst = PrepareXmmDest(ins.Dest, i, -1, -1, out bool df);
                            asm.MovqXmmFromGpr(dst, X64Reg.Rax);
                            CommitXmmDest(ins.Dest, dst, df);
                        }
                        else
                        {
                            DefineGprResult(ins.Dest, X64Reg.Rax, ins.ResultType == IrType.I64);
                        }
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
        if (subRsp > 0)
            asm.Lea(X64Reg.Rsp, X64Reg.Rbp, -savedRegsBytes);
        if (saveRdi) asm.Pop(X64Reg.Rdi);
        if (saveRsi) asm.Pop(X64Reg.Rsi);
        if (saveR15) asm.Pop(X64Reg.R15);
        if (saveR14) asm.Pop(X64Reg.R14);
        if (saveR13) asm.Pop(X64Reg.R13);
        asm.Pop(X64Reg.R12);
        if (saveRbx) asm.Pop(X64Reg.Rbx);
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
