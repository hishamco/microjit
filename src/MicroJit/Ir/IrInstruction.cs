using System.Collections.Immutable;

namespace MicroJit.Ir;

public enum IrOp : byte
{
    Nop = 0,

    // Constants & Arguments
    ConstI32,
    ConstI64,
    ConstF64,
    Arg,

    // Locals
    LoadLocal,
    StoreLocal,

    // I32 Arithmetic & Bitwise
    AddI32,
    SubI32,
    MulI32,
    DivSI32,
    RemSI32,
    NegI32,
    AndI32,
    OrI32,
    XorI32,
    ShlI32,
    ShrSI32,
    ShrUI32,

    // I64 Arithmetic & Bitwise
    AddI64,
    SubI64,
    MulI64,
    DivSI64,
    RemSI64,
    NegI64,
    AndI64,
    OrI64,
    XorI64,
    ShlI64,
    ShrSI64,
    ShrUI64,

    // F64 Arithmetic & Math
    AddF64,
    SubF64,
    MulF64,
    DivF64,
    NegF64,
    SqrtF64,
    AbsF64,
    FloorF64,
    CeilF64,
    MinF64,
    MaxF64,

    // Conversions & Bitcasts
    I32ToI64,
    I32ToI64U,
    I64ToI32,
    I32ToF64,
    I64ToF64,
    F64ToI32,
    F64ToI64,
    BitCastI64ToF64,
    BitCastF64ToI64,

    // Comparisons (produce I32: 0 or 1)
    EqI32,
    NeI32,
    LtSI32,
    LeSI32,
    GtSI32,
    GeSI32,
    LtUI32,
    GtUI32,

    EqI64,
    NeI64,
    LtSI64,
    LeSI64,
    GtSI64,
    GeSI64,

    EqF64,
    NeF64,
    LtF64,
    LeF64,
    GtF64,
    GeF64,

    // Bounds-Checked Buffer Operations
    BufLen,       // (BufferId) -> byte length (I32)
    BufLoadU8,    // (BufferId, byteOffset:I32) -> I32 (zero-extended)
    BufLoadU16,   // (BufferId, byteOffset:I32) -> I32 (zero-extended)
    BufLoadI32,   // (BufferId, byteOffset:I32) -> I32
    BufLoadI64,   // (BufferId, byteOffset:I32) -> I64
    BufLoadF64,   // (BufferId, byteOffset:I32) -> F64
    BufStoreU8,   // (BufferId, byteOffset:I32, val:I32) -> Void
    BufStoreU16,  // (BufferId, byteOffset:I32, val:I32) -> Void
    BufStoreI32,  // (BufferId, byteOffset:I32, val:I32) -> Void
    BufStoreI64,  // (BufferId, byteOffset:I32, val:I64) -> Void
    BufStoreF64,  // (BufferId, byteOffset:I32, val:F64) -> Void

    // Hoisted Bounds-Checked Buffer Windows (verified once; constant-offset accesses verified statically)
    CheckBufWindow, // (Aux=BufferId, Src0=byteOffset:I32, Src1=isWritable(0/1), Imm=constByteLen) -> Ptr
    WindowLoadU8,   // (Src0=win:Ptr, Imm=constByteOffset) -> I32 (zero-extended)
    WindowLoadU16,  // (Src0=win:Ptr, Imm=constByteOffset) -> I32 (zero-extended)
    WindowLoadI32,  // (Src0=win:Ptr, Imm=constByteOffset) -> I32
    WindowLoadI64,  // (Src0=win:Ptr, Imm=constByteOffset) -> I64
    WindowLoadF64,  // (Src0=win:Ptr, Imm=constByteOffset) -> F64
    WindowStoreU8,  // (Src0=win:Ptr, Src1=val:I32, Imm=constByteOffset) -> Void
    WindowStoreU16, // (Src0=win:Ptr, Src1=val:I32, Imm=constByteOffset) -> Void
    WindowStoreI32, // (Src0=win:Ptr, Src1=val:I32, Imm=constByteOffset) -> Void
    WindowStoreI64, // (Src0=win:Ptr, Src1=val:I64, Imm=constByteOffset) -> Void
    WindowStoreF64, // (Src0=win:Ptr, Src1=val:F64, Imm=constByteOffset) -> Void

    // Read-only Constant Data Operations
    DataLen,      // (DataId) -> byte length (I32)
    DataLoadU8,   // (DataId, byteOffset:I32) -> I32
    DataLoadU16,  // (DataId, byteOffset:I32) -> I32
    DataLoadI64,  // (DataId, byteOffset:I32) -> I64

    // High-Level Regex / String Scan Intrinsics (SIMD-accelerated)
    MatchBytes,        // (bufId, bufByteOffset:I32, dataId, dataByteOffset:I32, byteLen:I32) -> I32 (0/1)
    FindCharU16,       // (bufId, startCharIdx:I32, targetChar:I32) -> I32 (char index or -1)
    FindCharRangeU16,  // (bufId, startCharIdx:I32, loChar:I32, hiChar:I32) -> I32
    FindCharBitmapU16, // (bufId, startCharIdx:I32, bitmapDataId) -> I32
    SkipCharRangeU16,  // (bufId, startCharIdx:I32, loChar:I32, hiChar:I32) -> I32
    SkipCharBitmapU16, // (bufId, startCharIdx:I32, bitmapDataId) -> I32
    FindByteU8,        // (bufId, startByteIdx:I32, targetByte:I32) -> I32

    // Control Flow
    Label,
    Jump,
    BranchIfTrue,
    BranchIfFalse,
    Switch,
    CheckFuel,
    Trap,
    Return,

    // Calls
    CallLocal,
    CallHelper,
}

/// <summary>
/// Compact, flat representation of a single IR instruction (32 bytes, zero heap allocations per instruction).
/// </summary>
public readonly struct IrInstruction
{
    public IrOp Op { get; init; }
    public IrType ResultType { get; init; }
    public int Dest { get; init; }        // Value ID produced, or -1 if void
    public int Src0 { get; init; }        // First operand value ID, or index (local/arg/label/buf/data)
    public int Src1 { get; init; }        // Second operand value ID, or aux index
    public int Src2 { get; init; }        // Third operand value ID, or aux index
    public int Aux { get; init; }         // Extra index (BufferId, DataId, FuncId, HelperId, SwitchTableIndex, etc.)
    public long Imm { get; init; }        // 64-bit immediate (or BitConverter.DoubleToInt64Bits for F64, or extra packed args)
}

public sealed class IrFunctionSignature
{
    public const int MaxParameters = 4;

    public IrType ReturnType { get; }
    public ImmutableArray<IrType> Parameters { get; }

    public IrFunctionSignature(IrType returnType, params IrType[] parameters)
    {
        if (returnType == IrType.Ptr)
            throw new ArgumentException("Return type cannot be Ptr.", nameof(returnType));

        if (parameters.Length > MaxParameters)
            throw new ArgumentException($"Functions support at most {MaxParameters} scalar parameters.", nameof(parameters));

        for (int i = 0; i < parameters.Length; i++)
        {
            if (parameters[i] is IrType.Void or IrType.Ptr)
                throw new ArgumentException($"Parameter {i} cannot be {parameters[i]}.", nameof(parameters));
        }

        ReturnType = returnType;
        Parameters = [.. parameters];
    }

    public override string ToString()
    {
        var args = string.Join(", ", Parameters.Select(p => p.ToString().ToLowerInvariant()));
        return $"({args}) -> {ReturnType.ToString().ToLowerInvariant()}";
    }
}

public sealed class IrSwitchTable
{
    public int DefaultLabel { get; }
    public int[] TargetLabels { get; }

    public IrSwitchTable(int defaultLabel, int[] targetLabels)
    {
        DefaultLabel = defaultLabel;
        TargetLabels = targetLabels;
    }
}

public sealed class IrCallArgs
{
    public int[] ArgValueIds { get; }

    public IrCallArgs(int[] argValueIds)
    {
        ArgValueIds = argValueIds;
    }
}

public sealed class IrFunction
{
    public int Id { get; }
    public string Name { get; }
    public IrFunctionSignature Signature { get; }
    public IrType[] Locals { get; }
    public IrInstruction[] Instructions { get; }
    public IrType[] ValueTypes { get; }
    public int LabelCount { get; }
    public IrSwitchTable[] SwitchTables { get; }
    public IrCallArgs[] CallArgs { get; }

    internal IrFunction(
        int id,
        string name,
        IrFunctionSignature signature,
        IrType[] locals,
        IrInstruction[] instructions,
        IrType[] valueTypes,
        int labelCount,
        IrSwitchTable[] switchTables,
        IrCallArgs[] callArgs)
    {
        Id = id;
        Name = name;
        Signature = signature;
        Locals = locals;
        Instructions = instructions;
        ValueTypes = valueTypes;
        LabelCount = labelCount;
        SwitchTables = switchTables;
        CallArgs = callArgs;
    }
}

public sealed class IrModule
{
    public ImmutableArray<IrFunction> Functions { get; }
    public ImmutableArray<byte[]> ConstData { get; }
    public ImmutableArray<IrFunctionSignature> ExpectedHelpers { get; }

    internal IrModule(
        ImmutableArray<IrFunction> functions,
        ImmutableArray<byte[]> constData,
        ImmutableArray<IrFunctionSignature> expectedHelpers)
    {
        Functions = functions;
        ConstData = constData;
        ExpectedHelpers = expectedHelpers;
    }

    public IrFunction GetFunction(FuncId id) => Functions[id.Index];
}
