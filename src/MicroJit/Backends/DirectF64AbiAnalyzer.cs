using System.Runtime.CompilerServices;
using MicroJit.Ir;
using MicroJit.Runtime;

namespace MicroJit.Backends;

/// <summary>
/// Analyzes verified <see cref="IrFunction"/> instances for strictly-forward (acyclic), trap-free execution
/// properties used to enable <c>[SuppressGCTransition]</c> and the direct-XMM/FP-register <c>F64</c> ABI.
/// </summary>
internal static class DirectF64AbiAnalyzer
{
    /// <summary>
    /// Determines whether <paramref name="fn"/> can be compiled with the trap-free, context-free direct floating-point ABI:
    /// <c>double (double a0, double a1, double a2, double a3)</c> with <c>[SuppressGCTransition]</c>.
    /// </summary>
    public static bool CanUseDirectF64Abi(IrFunction fn, bool hasHardwareFloorCeil, out bool hasLibmCalls, bool allowAllTranscendentals = false)
    {
        hasLibmCalls = false;

        if (fn.Signature.ReturnType != IrType.F64)
            return false;

        var parms = fn.Signature.Parameters;
        for (int i = 0; i < parms.Length; i++)
        {
            if (parms[i] != IrType.F64)
                return false;
        }

        // IrVerifier guarantees every label in [0, LabelCount) is defined exactly once, so a branch target
        // is strictly forward (labelPos[target] > i) iff we have not yet encountered IrOp.Label for it.
        var instrs = fn.Instructions;
        int labelCount = fn.LabelCount;
        Span<ulong> seen = labelCount > 0 && labelCount <= 256 ? stackalloc ulong[4] : default;

        for (int i = 0; i < instrs.Length; i++)
        {
            ref readonly var ins = ref instrs[i];
            switch (ins.Op)
            {
                // Disallowed: any instruction that can trap, access buffers/data, call helpers/locals, or check fuel
                case IrOp.DivSI32:
                case IrOp.RemSI32:
                case IrOp.DivSI64:
                case IrOp.RemSI64:
                case IrOp.BufLen:
                case IrOp.BufLoadU8:
                case IrOp.BufLoadU16:
                case IrOp.BufLoadI32:
                case IrOp.BufLoadI64:
                case IrOp.BufLoadF64:
                case IrOp.BufStoreU8:
                case IrOp.BufStoreU16:
                case IrOp.BufStoreI32:
                case IrOp.BufStoreI64:
                case IrOp.BufStoreF64:
                case IrOp.CheckBufWindow:
                case IrOp.WindowLoadU8:
                case IrOp.WindowLoadU16:
                case IrOp.WindowLoadI32:
                case IrOp.WindowLoadI64:
                case IrOp.WindowLoadF64:
                case IrOp.WindowStoreU8:
                case IrOp.WindowStoreU16:
                case IrOp.WindowStoreI32:
                case IrOp.WindowStoreI64:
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
                case IrOp.CallHelper:
                    return false;

                case IrOp.Label:
                    MarkLabelSeen(ref seen, ins.Src0, labelCount);
                    break;

                // Control flow: only strictly-forward DAG edges allowed (provably finite execution!)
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
                    var tbl = fn.SwitchTables[ins.Aux];
                    if (IsBackwardOrInvalid(seen, tbl.DefaultLabel, labelCount))
                        return false;
                    foreach (int target in tbl.TargetLabels)
                    {
                        if (IsBackwardOrInvalid(seen, target, labelCount))
                            return false;
                    }
                    break;

                case IrOp.FloorF64:
                case IrOp.CeilF64:
                    if (!hasHardwareFloorCeil)
                    {
                        if (!allowAllTranscendentals && !NativeMathTable.IsNativeLibm(ins.Op))
                            return false;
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
                        return false;
                    hasLibmCalls = true;
                    break;
            }
        }

        return true;
    }

    /// <summary>
    /// Determines whether <paramref name="fn"/> is a short, provably-acyclic leaf suitable for
    /// <c>[SuppressGCTransition]</c> on the standard <c>(NativeExecContext*, long, long, long, long) -&gt; long</c> ABI.
    /// </summary>
    public static bool IsPureAcyclicLeaf(IrFunction fn, bool hasHardwareFloorCeil)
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
                    var tbl = fn.SwitchTables[ins.Aux];
                    if (IsBackwardOrInvalid(seen, tbl.DefaultLabel, labelCount))
                        return false;
                    foreach (int target in tbl.TargetLabels)
                    {
                        if (IsBackwardOrInvalid(seen, target, labelCount))
                            return false;
                    }
                    break;

                case IrOp.FloorF64:
                case IrOp.CeilF64:
                    if (!hasHardwareFloorCeil && !NativeMathTable.IsNativeLibm(ins.Op))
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
    /// Computes which functions in <paramref name="module"/> are targeted by at least one <see cref="IrOp.CallLocal"/>
    /// instruction across the module. Only called for multi-function modules containing a Direct-F64 function.
    /// </summary>
    public static bool[] FindCallLocalTargets(IrModule module)
    {
        var targets = new bool[module.Functions.Length];
        for (int f = 0; f < module.Functions.Length; f++)
        {
            var instrs = module.Functions[f].Instructions;
            for (int i = 0; i < instrs.Length; i++)
            {
                if (instrs[i].Op == IrOp.CallLocal)
                    targets[instrs[i].Aux] = true;
            }
        }
        return targets;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void MarkLabelSeen(scoped ref Span<ulong> seen, int labelId, int labelCount)
    {
        if ((uint)labelId >= (uint)labelCount)
            return;
        if (seen.IsEmpty)
            seen = new ulong[(labelCount + 63) >> 6];
        seen[labelId >> 6] |= 1UL << (labelId & 63);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsBackwardOrInvalid(ReadOnlySpan<ulong> seen, int targetLabel, int labelCount)
    {
        if ((uint)targetLabel >= (uint)labelCount)
            return true;
        if (seen.IsEmpty)
            return false;
        return (seen[targetLabel >> 6] & (1UL << (targetLabel & 63))) != 0;
    }
}
