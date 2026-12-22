using MicroJit.Ir;

namespace MicroJit.Backends;

/// <summary>
/// Determines whether a verified <see cref="IrFunction"/> is a straight-line, trap-free homogeneous
/// <see cref="IrType.F64"/> or <see cref="IrType.F32"/> kernel eligible for automatic SIMD batch vectorization.
/// </summary>
internal static class BatchSimdAnalyzer
{
    public static bool CanVectorize(
        IrFunction fn,
        bool hasHardwareFloorCeil,
        bool hasHardwareFma,
        out IrType elementType)
    {
        elementType = IrType.Void;

        var parms = fn.Signature.Parameters;
        if (parms.Length is < 1 or > 4)
            return false;

        var ret = fn.Signature.ReturnType;
        if (ret is not (IrType.F64 or IrType.F32))
            return false;

        for (int i = 0; i < parms.Length; i++)
        {
            if (parms[i] != ret)
                return false;
        }

        if (fn.LabelCount != 0)
            return false;

        for (int loc = 0; loc < fn.Locals.Length; loc++)
        {
            if (fn.Locals[loc] != ret)
                return false;
        }

        var instrs = fn.Instructions;
        if (instrs.Length == 0 || instrs[^1].Op != IrOp.Return)
            return false;

        int valCount = fn.ValueTypes.Length;
        // Track whether I32 SSA values are strict {0, 1} boolean masks (1) vs arbitrary ConstI32 != 0/1 (2).
        Span<byte> i32Kind = valCount <= 256 ? stackalloc byte[valCount] : new byte[valCount];
        i32Kind.Clear();

        bool isF64 = ret == IrType.F64;

        for (int i = 0; i < instrs.Length; i++)
        {
            ref readonly var ins = ref instrs[i];
            switch (ins.Op)
            {
                case IrOp.Nop:
                case IrOp.Arg:
                case IrOp.LoadLocal:
                case IrOp.StoreLocal:
                    break;

                case IrOp.ConstF64:
                    if (!isF64) return false;
                    break;

                case IrOp.ConstF32:
                    if (isF64) return false;
                    break;

                case IrOp.ConstI32:
                    if (ins.Dest >= 0)
                        i32Kind[ins.Dest] = ((int)ins.Imm is 0 or 1) ? (byte)1 : (byte)2;
                    break;

                case IrOp.AddF64:
                case IrOp.SubF64:
                case IrOp.MulF64:
                case IrOp.DivF64:
                case IrOp.NegF64:
                case IrOp.AbsF64:
                case IrOp.SqrtF64:
                case IrOp.MinF64:
                case IrOp.MaxF64:
                    if (!isF64) return false;
                    break;

                case IrOp.FloorF64:
                case IrOp.CeilF64:
                    if (!isF64 || !hasHardwareFloorCeil) return false;
                    break;

                case IrOp.FmaF64:
                    if (!isF64 || !hasHardwareFma) return false;
                    break;

                case IrOp.EqF64:
                case IrOp.NeF64:
                case IrOp.LtF64:
                case IrOp.LeF64:
                case IrOp.GtF64:
                case IrOp.GeF64:
                    if (!isF64) return false;
                    if (ins.Dest >= 0) i32Kind[ins.Dest] = 1;
                    break;

                case IrOp.SelectF64:
                    if (!isF64 || ins.Src0 < 0 || i32Kind[ins.Src0] == 0) return false;
                    break;

                case IrOp.AddF32:
                case IrOp.SubF32:
                case IrOp.MulF32:
                case IrOp.DivF32:
                case IrOp.NegF32:
                case IrOp.AbsF32:
                case IrOp.SqrtF32:
                case IrOp.MinF32:
                case IrOp.MaxF32:
                    if (isF64) return false;
                    break;

                case IrOp.FloorF32:
                case IrOp.CeilF32:
                    if (isF64 || !hasHardwareFloorCeil) return false;
                    break;

                case IrOp.FmaF32:
                    if (isF64 || !hasHardwareFma) return false;
                    break;

                case IrOp.EqF32:
                case IrOp.NeF32:
                case IrOp.LtF32:
                case IrOp.LeF32:
                case IrOp.GtF32:
                case IrOp.GeF32:
                    if (isF64) return false;
                    if (ins.Dest >= 0) i32Kind[ins.Dest] = 1;
                    break;

                case IrOp.SelectF32:
                    if (isF64 || ins.Src0 < 0 || i32Kind[ins.Src0] == 0) return false;
                    break;

                // Boolean mask combinators over {0, 1} comparison results (e.g., x > 0 && x < 1, !cond)
                case IrOp.AndI32:
                case IrOp.OrI32:
                case IrOp.XorI32:
                case IrOp.EqI32:
                case IrOp.NeI32:
                    if (ins.Src0 < 0 || ins.Src1 < 0 || i32Kind[ins.Src0] != 1 || i32Kind[ins.Src1] != 1)
                        return false;
                    if (ins.Dest >= 0) i32Kind[ins.Dest] = 1;
                    break;

                case IrOp.SelectI32:
                    if (ins.Src0 < 0 || ins.Src1 < 0 || ins.Src2 < 0
                        || i32Kind[ins.Src0] == 0 || i32Kind[ins.Src1] != 1 || i32Kind[ins.Src2] != 1)
                        return false;
                    if (ins.Dest >= 0) i32Kind[ins.Dest] = 1;
                    break;

                case IrOp.Return:
                    if (i != instrs.Length - 1 || ins.Src0 < 0)
                        return false;
                    break;

                default:
                    return false;
            }
        }

        elementType = ret;
        return true;
    }
}
