namespace MicroJit.Ir;

/// <summary>
/// Strongly-typed Intermediate Representation (IR), builder APIs, hoisted buffer window handles,
/// and static SSA/type/dominance verification for MicroJit modules.
/// </summary>
internal static class NamespaceDoc { }

/// <summary>
/// Scalar value types supported by the MicroJit IR.
/// </summary>
public enum IrType : byte
{
    Void = 0,
    I32 = 1,
    I64 = 2,
    F64 = 3,
    /// <summary>
    /// Internal opaque handle for a statically verified bounds-checked buffer slice (ValWindow).
    /// Cannot appear in function signatures, locals, or arithmetic instructions.
    /// </summary>
    Ptr = 4,
}

/// <summary>
/// Runtime trap codes raised cleanly by JIT'd or interpreted code without crashing the host process.
/// </summary>
public enum TrapKind : int
{
    None = 0,
    ExplicitTrap = 1,
    DivideByZero = 2,
    IntegerOverflow = 3,
    BufferOutOfBounds = 4,
    InvalidBufferId = 5,
    ReadOnlyBuffer = 6,
    DataOutOfBounds = 7,
    FuelExhausted = 8,
    StackOverflow = 9,
    HostException = 10,
    InvalidHelperId = 11,
    Unreachable = 12,
}

/// <summary>
/// Flags describing buffer permissions inside an execution context.
/// </summary>
[Flags]
public enum BufferFlags : uint
{
    None = 0,
    Readable = 1,
    Writable = 2,
    ReadWrite = Readable | Writable,
}

/// <summary>
/// Strongly-typed handle to an I32 SSA-like IR value within a function.
/// </summary>
public readonly record struct ValI32(int Id, int FunctionId)
{
    public IrValue AsValue() => new(Id, FunctionId, IrType.I32);
    public override string ToString() => $"v{Id}:i32";
}

/// <summary>
/// Strongly-typed handle to an I64 SSA-like IR value within a function.
/// </summary>
public readonly record struct ValI64(int Id, int FunctionId)
{
    public IrValue AsValue() => new(Id, FunctionId, IrType.I64);
    public override string ToString() => $"v{Id}:i64";
}

/// <summary>
/// Strongly-typed handle to an F64 SSA-like IR value within a function.
/// </summary>
public readonly record struct ValF64(int Id, int FunctionId)
{
    public IrValue AsValue() => new(Id, FunctionId, IrType.F64);
    public override string ToString() => $"v{Id}:f64";
}

/// <summary>
/// Strongly-typed handle to a bounds-checked buffer slice whose base address and byte length
/// were verified once at creation time. Cannot be forged, mutated, or returned from a function.
/// </summary>
public readonly record struct ValWindow(int Id, int FunctionId, int ByteLength, bool IsWritable)
{
    public override string ToString() => $"w{Id}:win[{(IsWritable ? "rw" : "r")},{ByteLength}]";
}

/// <summary>
/// Tagged union handle for generic APIs (calls, verifier, dumps).
/// </summary>
public readonly record struct IrValue(int Id, int FunctionId, IrType Type)
{
    public static readonly IrValue None = new(-1, -1, IrType.Void);
    public bool IsValid => Id >= 0 && Type != IrType.Void;
    public override string ToString() => IsValid ? $"v{Id}:{Type.ToString().ToLowerInvariant()}" : "void";
}

public readonly record struct LocalI32(int Index, int FunctionId)
{
    public override string ToString() => $"loc{Index}:i32";
}

public readonly record struct LocalI64(int Index, int FunctionId)
{
    public override string ToString() => $"loc{Index}:i64";
}

public readonly record struct LocalF64(int Index, int FunctionId)
{
    public override string ToString() => $"loc{Index}:f64";
}

public readonly record struct IrLabel(int Id, int FunctionId)
{
    public override string ToString() => $"L{Id}";
}

/// <summary>
/// Identifies a bounds-checked memory buffer slot supplied in ExecutionContext.
/// </summary>
public readonly record struct BufferId(int Index)
{
    public override string ToString() => $"buf{Index}";
}

/// <summary>
/// Identifies an immutable read-only byte blob embedded in a module's constant data section.
/// </summary>
public readonly record struct DataId(int Index)
{
    public override string ToString() => $"data{Index}";
}

/// <summary>
/// Identifies a registered host helper function in a HostHelperRegistry.
/// </summary>
public readonly record struct HelperId(int Index)
{
    public override string ToString() => $"helper{Index}";
}

/// <summary>
/// Identifies a function compiled within the same IrModule.
/// </summary>
public readonly record struct FuncId(int Index)
{
    public override string ToString() => $"fn{Index}";
}
