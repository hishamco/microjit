using System.Runtime.CompilerServices;
using MicroJit.Ir;
using MicroJit.Runtime;

namespace MicroJit.Backends;

/// <summary>
/// Identifies the specialized context-free, trap-free native/Wasm calling convention emitted for an <see cref="IrFunction"/>.
/// </summary>
internal enum DirectAbiKind : byte
{
    /// <summary>Requires the standard <c>(NativeExecContext*, long, long, long, long) -&gt; long</c> calling convention.</summary>
    None = 0,

    /// <summary><c>double (double a0, double a1, double a2, double a3)</c> — zero bit-cast, zero context.</summary>
    F64 = 1,

    /// <summary><c>int (double a0, double a1, double a2, double a3)</c> — direct FP-to-bool/int predicate ABI.</summary>
    F64Predicate = 2,

    /// <summary><c>float (float a0, float a1, float a2, float a3)</c> — direct single-precision FP ABI.</summary>
    F32 = 3,

    /// <summary><c>long (long a0, long a1, long a2, long a3)</c> — direct 64-bit register ABI for arbitrary &lt;=4-arg trap-free scalar functions.</summary>
    Scalar64 = 4,
}

/// <summary>
/// Analyzes verified <see cref="IrFunction"/> instances for strictly-forward (acyclic), trap-free execution
/// properties used to enable <c>[SuppressGCTransition]</c> and the direct trap-free scalar ABIs.
/// </summary>
internal static class DirectF64AbiAnalyzer
{
    /// <summary>
    /// Classifies whether <paramref name="fn"/> can be compiled with one of the trap-free, context-free <see cref="DirectAbiKind"/>
    /// calling conventions with <c>[SuppressGCTransition]</c>.
    /// </summary>
    public static DirectAbiKind Analyze(
        IrFunction fn,
        bool hasHardwareFloorCeil,
        out bool hasLibmCalls,
        bool allowAllTranscendentals = false,
        bool hasHardwareFma = true)
    {
        hasLibmCalls = false;

        var parms = fn.Signature.Parameters;
        if (parms.Length > 4)
            return DirectAbiKind.None;

        var instrs = fn.Instructions;
        int labelCount = fn.LabelCount;
        Span<ulong> seen = labelCount > 0 && labelCount <= 256 ? stackalloc ulong[4] : default;

        // Track constant definitions so constant-divisor integer divisions (d != 0 and d != -1) are recognized as provably trap-free.
        int valCount = fn.ValueTypes.Length;
        Span<int> constDefIdx = valCount <= 256 ? stackalloc int[valCount] : new int[valCount];
        constDefIdx.Fill(-1);

        for (int i = 0; i < instrs.Length; i++)
        {
            ref readonly var ins = ref instrs[i];
            if (ins.Dest >= 0 && ins.Op is IrOp.ConstI32 or IrOp.ConstI64)
                constDefIdx[ins.Dest] = i;

            switch (ins.Op)
            {
                case IrOp.DivSI32:
                case IrOp.RemSI32:
                {
                    int cIdx = ins.Src1 >= 0 ? constDefIdx[ins.Src1] : -1;
                    if (cIdx < 0) return DirectAbiKind.None;
                    int d = (int)instrs[cIdx].Imm;
                    if (d == 0 || d == -1) return DirectAbiKind.None;
                    break;
                }
                case IrOp.DivUI32:
                case IrOp.RemUI32:
                {
                    int cIdx = ins.Src1 >= 0 ? constDefIdx[ins.Src1] : -1;
                    if (cIdx < 0 || (uint)(int)instrs[cIdx].Imm == 0u) return DirectAbiKind.None;
                    break;
                }
                case IrOp.DivSI64:
                case IrOp.RemSI64:
                {
                    int cIdx = ins.Src1 >= 0 ? constDefIdx[ins.Src1] : -1;
                    if (cIdx < 0) return DirectAbiKind.None;
                    long d = instrs[cIdx].Imm;
                    if (d == 0L || d == -1L) return DirectAbiKind.None;
                    break;
                }
                case IrOp.DivUI64:
                case IrOp.RemUI64:
                {
                    int cIdx = ins.Src1 >= 0 ? constDefIdx[ins.Src1] : -1;
                    if (cIdx < 0 || (ulong)instrs[cIdx].Imm == 0UL) return DirectAbiKind.None;
                    break;
                }

                // Disallowed: any instruction that can trap, access buffers/data, call helpers/locals, or check fuel
                case IrOp.BufLen:
                case IrOp.BufLoadU8:
                case IrOp.BufLoadU16:
                case IrOp.BufLoadI32:
                case IrOp.BufLoadI64:
                case IrOp.BufLoadF32:
                case IrOp.BufLoadF64:
                case IrOp.BufStoreU8:
                case IrOp.BufStoreU16:
                case IrOp.BufStoreI32:
                case IrOp.BufStoreI64:
                case IrOp.BufStoreF32:
                case IrOp.BufStoreF64:
                case IrOp.CheckBufWindow:
                case IrOp.WindowLoadU8:
                case IrOp.WindowLoadU16:
                case IrOp.WindowLoadI32:
                case IrOp.WindowLoadI64:
                case IrOp.WindowLoadF32:
                case IrOp.WindowLoadF64:
                case IrOp.WindowStoreU8:
                case IrOp.WindowStoreU16:
                case IrOp.WindowStoreI32:
                case IrOp.WindowStoreI64:
                case IrOp.WindowStoreF32:
                case IrOp.WindowStoreF64:
                case IrOp.DataLen:
                case IrOp.DataLoadU8:
                case IrOp.DataLoadU16:
                case IrOp.DataLoadI64:
                case IrOp.MatchBytes:
                case IrOp.CopyDataToBuf:
                case IrOp.FindCharU16:
                case IrOp.FindCharRangeU16:
                case IrOp.FindCharBitmapU16:
                case IrOp.SkipCharRangeU16:
                case IrOp.SkipCharBitmapU16:
                case IrOp.FindByteU8:
                case IrOp.CheckFuel:
                case IrOp.Trap:
                case IrOp.CallLocal:
                case IrOp.TailCallLocal:
                case IrOp.CallHelper:
                    return DirectAbiKind.None;

                case IrOp.Label:
                    MarkLabelSeen(ref seen, ins.Src0, labelCount);
                    break;

                // Control flow: only strictly-forward DAG edges allowed (provably finite execution!)
                case IrOp.Jump:
                    if (IsBackwardOrInvalid(seen, ins.Src0, labelCount))
                        return DirectAbiKind.None;
                    break;

                case IrOp.BranchIfTrue:
                case IrOp.BranchIfFalse:
                    if (IsBackwardOrInvalid(seen, ins.Src1, labelCount))
                        return DirectAbiKind.None;
                    break;

                case IrOp.Switch:
                {
                    var tbl = fn.SwitchTables[ins.Aux];
                    if (IsBackwardOrInvalid(seen, tbl.DefaultLabel, labelCount))
                        return DirectAbiKind.None;
                    foreach (int target in tbl.TargetLabels)
                    {
                        if (IsBackwardOrInvalid(seen, target, labelCount))
                            return DirectAbiKind.None;
                    }
                    break;
                }

                case IrOp.FloorF64:
                case IrOp.CeilF64:
                case IrOp.FloorF32:
                case IrOp.CeilF32:
                    if (!hasHardwareFloorCeil)
                    {
                        var checkOp = ins.Op is IrOp.FloorF32 ? IrOp.FloorF64 : (ins.Op is IrOp.CeilF32 ? IrOp.CeilF64 : ins.Op);
                        if (!allowAllTranscendentals && !NativeMathTable.IsNativeLibm(checkOp))
                            return DirectAbiKind.None;
                        hasLibmCalls = true;
                    }
                    break;

                case IrOp.FmaF64:
                case IrOp.FmaF32:
                    if (!hasHardwareFma)
                    {
                        if (!allowAllTranscendentals)
                            return DirectAbiKind.None;
                        hasLibmCalls = true;
                    }
                    break;

                case IrOp.SinF64:
                case IrOp.CosF64:
                case IrOp.TanF64:
                case IrOp.AsinF64:
                case IrOp.AcosF64:
                case IrOp.AtanF64:
                case IrOp.SinhF64:
                case IrOp.CoshF64:
                case IrOp.TanhF64:
                case IrOp.ExpF64:
                case IrOp.LogF64:
                case IrOp.Log10F64:
                case IrOp.Log2F64:
                case IrOp.PowF64:
                case IrOp.Atan2F64:
                    if (!allowAllTranscendentals && !NativeMathTable.IsNativeLibm(ins.Op))
                        return DirectAbiKind.None;
                    hasLibmCalls = true;
                    break;
            }
        }

        bool allF64 = true;
        bool allF32 = true;
        for (int i = 0; i < parms.Length; i++)
        {
            if (parms[i] != IrType.F64) allF64 = false;
            if (parms[i] != IrType.F32) allF32 = false;
        }

        var ret = fn.Signature.ReturnType;
        if (ret == IrType.F64 && allF64)
            return DirectAbiKind.F64;
        if (ret == IrType.I32 && parms.Length > 0 && allF64)
            return DirectAbiKind.F64Predicate;
        if (ret == IrType.F32 && allF32)
            return DirectAbiKind.F32;

        return DirectAbiKind.Scalar64;
    }

    /// <summary>
    /// Determines whether <paramref name="fn"/> specifically uses <see cref="DirectAbiKind.F64"/>.
    /// </summary>
    public static bool CanUseDirectF64Abi(
        IrFunction fn,
        bool hasHardwareFloorCeil,
        out bool hasLibmCalls,
        bool allowAllTranscendentals = false,
        bool hasHardwareFma = true)
        => Analyze(fn, hasHardwareFloorCeil, out hasLibmCalls, allowAllTranscendentals, hasHardwareFma) == DirectAbiKind.F64;

    /// <summary>
    /// Determines whether <paramref name="fn"/> is a short, provably-acyclic leaf suitable for
    /// <c>[SuppressGCTransition]</c> on the standard <c>(NativeExecContext*, long, long, long, long) -&gt; long</c> ABI.
    /// </summary>
    public static bool IsPureAcyclicLeaf(IrFunction fn, bool hasHardwareFloorCeil, bool hasHardwareFma = true)
    {
        var instrs = fn.Instructions;
        int labelCount = fn.LabelCount;
        Span<ulong> seen = labelCount > 0 && labelCount <= 256 ? stackalloc ulong[4] : default;

        for (int i = 0; i < instrs.Length; i++)
        {
            ref readonly var ins = ref instrs[i];
            switch (ins.Op)
            {
                case IrOp.CallHelper:
                case IrOp.CallLocal:
                case IrOp.TailCallLocal:
                case IrOp.MatchBytes:
                case IrOp.CopyDataToBuf:
                case IrOp.FindCharU16:
                case IrOp.FindCharRangeU16:
                case IrOp.FindCharBitmapU16:
                case IrOp.SkipCharRangeU16:
                case IrOp.SkipCharBitmapU16:
                case IrOp.FindByteU8:
                    return false;

                case IrOp.Label:
                    MarkLabelSeen(ref seen, ins.Src0, labelCount);
                    break;

                case IrOp.Jump:
                    if (IsBackwardOrInvalid(seen, ins.Src0, labelCount))
                        return false;
                    break;

                case IrOp.BranchIfTrue:
                case IrOp.BranchIfFalse:
                    if (IsBackwardOrInvalid(seen, ins.Src1, labelCount))
                        return false;
                    break;

                case IrOp.Switch:
                {
                    var tbl = fn.SwitchTables[ins.Aux];
                    if (IsBackwardOrInvalid(seen, tbl.DefaultLabel, labelCount))
                        return false;
                    foreach (int target in tbl.TargetLabels)
                    {
                        if (IsBackwardOrInvalid(seen, target, labelCount))
                            return false;
                    }
                    break;
                }

                case IrOp.FloorF64:
                case IrOp.CeilF64:
                case IrOp.FloorF32:
                case IrOp.CeilF32:
                    if (!hasHardwareFloorCeil)
                        return false;
                    break;

                case IrOp.FmaF64:
                case IrOp.FmaF32:
                    if (!hasHardwareFma)
                        return false;
                    break;

                case IrOp.SinF64:
                case IrOp.CosF64:
                case IrOp.TanF64:
                case IrOp.AsinF64:
                case IrOp.AcosF64:
                case IrOp.AtanF64:
                case IrOp.SinhF64:
                case IrOp.CoshF64:
                case IrOp.TanhF64:
                case IrOp.ExpF64:
                case IrOp.LogF64:
                case IrOp.Log10F64:
                case IrOp.Log2F64:
                case IrOp.PowF64:
                case IrOp.Atan2F64:
                    if (!NativeMathTable.IsNativeLibm(ins.Op))
                        return false;
                    break;
            }
        }

        return true;
    }

    /// <summary>
    /// Computes which functions in <paramref name="module"/> are targeted by at least one
    /// <see cref="IrOp.CallLocal"/> or <see cref="IrOp.TailCallLocal"/> instruction across the module.
    /// </summary>
    public static bool[] FindCallLocalTargets(IrModule module)
    {
        var targets = new bool[module.Functions.Length];
        for (int f = 0; f < module.Functions.Length; f++)
        {
            var instrs = module.Functions[f].Instructions;
            for (int i = 0; i < instrs.Length; i++)
            {
                if (instrs[i].Op is IrOp.CallLocal or IrOp.TailCallLocal)
                    targets[instrs[i].Aux] = true;
            }
        }
        return targets;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void MarkLabelSeen(ref Span<ulong> seen, int labelId, int labelCount)
    {
        if (!seen.IsEmpty && (uint)labelId < (uint)labelCount)
            seen[labelId >> 6] |= 1UL << (labelId & 63);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsBackwardOrInvalid(ReadOnlySpan<ulong> seen, int labelId, int labelCount)
    {
        if ((uint)labelId >= (uint)labelCount)
            return true;
        if (seen.IsEmpty)
            return true; // >256 labels fallback: conservatively disallow
        return (seen[labelId >> 6] & (1UL << (labelId & 63))) != 0;
    }
}
