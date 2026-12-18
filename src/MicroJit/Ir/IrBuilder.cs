using System.Collections.Immutable;

namespace MicroJit.Ir;

/// <summary>
/// Imperative builder for an immutable, verifiable MicroJit IR module.
/// </summary>
public sealed class IrModuleBuilder
{
    private readonly List<IrFunctionBuilder> _functions = new();
    private readonly List<byte[]> _constData = new();
    private readonly List<IrFunctionSignature> _declaredHelpers = new();
    private bool _built;

    public FuncId DeclareFunction(string name, IrType returnType, params IrType[] parameterTypes)
    {
        EnsureNotBuilt();
        var id = _functions.Count;
        var sig = new IrFunctionSignature(returnType, parameterTypes);
        _functions.Add(new IrFunctionBuilder(this, id, name, sig));
        return new FuncId(id);
    }

    public IrFunctionBuilder GetBuilder(FuncId funcId)
    {
        EnsureNotBuilt();
        return _functions[funcId.Index];
    }

    public IrFunctionBuilder DefineFunction(string name, IrType returnType, params IrType[] parameterTypes)
    {
        var id = DeclareFunction(name, returnType, parameterTypes);
        return _functions[id.Index];
    }

    /// <summary>
    /// Declares a host helper signature that this module expects at index HelperId.
    /// Verified against the HostHelperRegistry at compile time.
    /// </summary>
    public HelperId DeclareHelper(IrType returnType, params IrType[] parameterTypes)
    {
        EnsureNotBuilt();
        var id = _declaredHelpers.Count;
        _declaredHelpers.Add(new IrFunctionSignature(returnType, parameterTypes));
        return new HelperId(id);
    }

    /// <summary>
    /// Embeds an immutable read-only byte blob in the module's constant data section.
    /// </summary>
    public DataId AddConstData(ReadOnlySpan<byte> bytes)
    {
        EnsureNotBuilt();
        var id = _constData.Count;
        _constData.Add(bytes.ToArray());
        return new DataId(id);
    }

    /// <summary>
    /// Helper to embed a 128-bit (16-byte) ASCII character bitmap for regex character classes.
    /// </summary>
    public DataId AddAsciiBitmap(ReadOnlySpan<char> chars)
    {
        Span<byte> bitmap = stackalloc byte[16];
        foreach (char c in chars)
        {
            if (c < 128)
                bitmap[c >> 3] |= (byte)(1 << (c & 7));
        }
        return AddConstData(bitmap);
    }

    /// <summary>
    /// Helper to embed a 128-bit ASCII bitmap for an inclusive character range [lo..hi].
    /// </summary>
    public DataId AddAsciiBitmapRanges(params (char Lo, char Hi)[] ranges)
    {
        Span<byte> bitmap = stackalloc byte[16];
        foreach (var (lo, hi) in ranges)
        {
            int start = Math.Max(0, (int)lo);
            int end = Math.Min(127, (int)hi);
            for (int c = start; c <= end; c++)
                bitmap[c >> 3] |= (byte)(1 << (c & 7));
        }
        return AddConstData(bitmap);
    }

    /// <summary>
    /// Builds and statically verifies the module. Throws IrVerificationException on any invalid IR.
    /// </summary>
    public IrModule Build(bool verify = true)
    {
        EnsureNotBuilt();
        _built = true;

        var builtFuncs = ImmutableArray.CreateBuilder<IrFunction>(_functions.Count);
        foreach (var fb in _functions)
            builtFuncs.Add(fb.BuildInternal());

        var module = new IrModule(
            builtFuncs.MoveToImmutable(),
            [.. _constData],
            [.. _declaredHelpers]);

        if (verify)
            IrVerifier.Verify(module);

        return module;
    }

    private void EnsureNotBuilt()
    {
        if (_built)
            throw new InvalidOperationException("IrModuleBuilder has already been built.");
    }

    internal IrFunctionSignature GetFunctionSignature(FuncId funcId) => _functions[funcId.Index].Signature;
    internal IrFunctionSignature GetHelperSignature(HelperId helperId) => _declaredHelpers[helperId.Index];
    internal int DataCount => _constData.Count;
}

/// <summary>
/// Zero-AST imperative builder emitting flat IR instructions for a single function.
/// Uses strongly-typed value handles (ValI32, ValI64, ValF64) to catch type errors at C# compile time.
/// </summary>
public sealed class IrFunctionBuilder
{
    private readonly IrModuleBuilder _module;
    private readonly List<IrType> _locals = new();
    private readonly List<IrInstruction> _instructions = new();
    private readonly List<IrType> _valueTypes = new();
    private readonly List<IrSwitchTable> _switchTables = new();
    private readonly List<IrCallArgs> _callArgs = new();
    private int _labelCount;

    public int Id { get; }
    public FuncId FuncId => new(Id);
    public string Name { get; }
    public IrFunctionSignature Signature { get; }

    internal IrFunctionBuilder(IrModuleBuilder module, int id, string name, IrFunctionSignature signature)
    {
        _module = module;
        Id = id;
        Name = name;
        Signature = signature;
    }

    private int AllocValue(IrType type)
    {
        int id = _valueTypes.Count;
        _valueTypes.Add(type);
        return id;
    }

    private void CheckFn(int functionId)
    {
        if (functionId != Id)
            throw new InvalidOperationException($"Handle belongs to function {functionId}, not current function {Id} ('{Name}').");
    }

    private ValI32 EmitI32(IrOp op, int src0 = -1, int src1 = -1, int src2 = -1, int aux = 0, long imm = 0)
    {
        int dest = AllocValue(IrType.I32);
        _instructions.Add(new IrInstruction { Op = op, ResultType = IrType.I32, Dest = dest, Src0 = src0, Src1 = src1, Src2 = src2, Aux = aux, Imm = imm });
        return new ValI32(dest, Id);
    }

    private ValI64 EmitI64(IrOp op, int src0 = -1, int src1 = -1, int src2 = -1, int aux = 0, long imm = 0)
    {
        int dest = AllocValue(IrType.I64);
        _instructions.Add(new IrInstruction { Op = op, ResultType = IrType.I64, Dest = dest, Src0 = src0, Src1 = src1, Src2 = src2, Aux = aux, Imm = imm });
        return new ValI64(dest, Id);
    }

    private ValF64 EmitF64(IrOp op, int src0 = -1, int src1 = -1, int src2 = -1, int aux = 0, long imm = 0)
    {
        int dest = AllocValue(IrType.F64);
        _instructions.Add(new IrInstruction { Op = op, ResultType = IrType.F64, Dest = dest, Src0 = src0, Src1 = src1, Src2 = src2, Aux = aux, Imm = imm });
        return new ValF64(dest, Id);
    }

    private void EmitVoid(IrOp op, int src0 = -1, int src1 = -1, int src2 = -1, int aux = 0, long imm = 0)
    {
        _instructions.Add(new IrInstruction { Op = op, ResultType = IrType.Void, Dest = -1, Src0 = src0, Src1 = src1, Src2 = src2, Aux = aux, Imm = imm });
    }

    // --- Arguments & Constants ---

    public ValI32 ArgI32(int index)
    {
        ValidateArg(index, IrType.I32);
        return EmitI32(IrOp.Arg, src0: index);
    }

    public ValI64 ArgI64(int index)
    {
        ValidateArg(index, IrType.I64);
        return EmitI64(IrOp.Arg, src0: index);
    }

    public ValF64 ArgF64(int index)
    {
        ValidateArg(index, IrType.F64);
        return EmitF64(IrOp.Arg, src0: index);
    }

    private void ValidateArg(int index, IrType expected)
    {
        if ((uint)index >= (uint)Signature.Parameters.Length)
            throw new ArgumentOutOfRangeException(nameof(index), $"Function '{Name}' has {Signature.Parameters.Length} parameters.");
        if (Signature.Parameters[index] != expected)
            throw new InvalidOperationException($"Parameter {index} of '{Name}' is {Signature.Parameters[index]}, not {expected}.");
    }

    public ValI32 ConstI32(int value) => EmitI32(IrOp.ConstI32, imm: value);
    public ValI64 ConstI64(long value) => EmitI64(IrOp.ConstI64, imm: value);
    public ValF64 ConstF64(double value) => EmitF64(IrOp.ConstF64, imm: BitConverter.DoubleToInt64Bits(value));

    // --- Locals ---

    public LocalI32 DeclareLocalI32() { int idx = _locals.Count; _locals.Add(IrType.I32); return new LocalI32(idx, Id); }
    public LocalI64 DeclareLocalI64() { int idx = _locals.Count; _locals.Add(IrType.I64); return new LocalI64(idx, Id); }
    public LocalF64 DeclareLocalF64() { int idx = _locals.Count; _locals.Add(IrType.F64); return new LocalF64(idx, Id); }

    public ValI32 LoadLocal(LocalI32 local) { CheckFn(local.FunctionId); return EmitI32(IrOp.LoadLocal, src0: local.Index); }
    public ValI64 LoadLocal(LocalI64 local) { CheckFn(local.FunctionId); return EmitI64(IrOp.LoadLocal, src0: local.Index); }
    public ValF64 LoadLocal(LocalF64 local) { CheckFn(local.FunctionId); return EmitF64(IrOp.LoadLocal, src0: local.Index); }

    public void StoreLocal(LocalI32 local, ValI32 value) { CheckFn(local.FunctionId); CheckFn(value.FunctionId); EmitVoid(IrOp.StoreLocal, src0: local.Index, src1: value.Id); }
    public void StoreLocal(LocalI64 local, ValI64 value) { CheckFn(local.FunctionId); CheckFn(value.FunctionId); EmitVoid(IrOp.StoreLocal, src0: local.Index, src1: value.Id); }
    public void StoreLocal(LocalF64 local, ValF64 value) { CheckFn(local.FunctionId); CheckFn(value.FunctionId); EmitVoid(IrOp.StoreLocal, src0: local.Index, src1: value.Id); }

    // --- I32 Arithmetic & Bitwise ---

    public ValI32 Add(ValI32 a, ValI32 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.AddI32, a.Id, b.Id); }
    public ValI32 Sub(ValI32 a, ValI32 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.SubI32, a.Id, b.Id); }
    public ValI32 Mul(ValI32 a, ValI32 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.MulI32, a.Id, b.Id); }
    public ValI32 DivS(ValI32 a, ValI32 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.DivSI32, a.Id, b.Id); }
    public ValI32 RemS(ValI32 a, ValI32 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.RemSI32, a.Id, b.Id); }
    public ValI32 Neg(ValI32 a) { CheckFn(a.FunctionId); return EmitI32(IrOp.NegI32, a.Id); }
    public ValI32 And(ValI32 a, ValI32 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.AndI32, a.Id, b.Id); }
    public ValI32 Or(ValI32 a, ValI32 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.OrI32, a.Id, b.Id); }
    public ValI32 Xor(ValI32 a, ValI32 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.XorI32, a.Id, b.Id); }
    public ValI32 Shl(ValI32 a, ValI32 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.ShlI32, a.Id, b.Id); }
    public ValI32 ShrS(ValI32 a, ValI32 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.ShrSI32, a.Id, b.Id); }
    public ValI32 ShrU(ValI32 a, ValI32 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.ShrUI32, a.Id, b.Id); }

    // --- I64 Arithmetic & Bitwise ---

    public ValI64 Add(ValI64 a, ValI64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI64(IrOp.AddI64, a.Id, b.Id); }
    public ValI64 Sub(ValI64 a, ValI64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI64(IrOp.SubI64, a.Id, b.Id); }
    public ValI64 Mul(ValI64 a, ValI64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI64(IrOp.MulI64, a.Id, b.Id); }
    public ValI64 DivS(ValI64 a, ValI64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI64(IrOp.DivSI64, a.Id, b.Id); }
    public ValI64 RemS(ValI64 a, ValI64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI64(IrOp.RemSI64, a.Id, b.Id); }
    public ValI64 Neg(ValI64 a) { CheckFn(a.FunctionId); return EmitI64(IrOp.NegI64, a.Id); }
    public ValI64 And(ValI64 a, ValI64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI64(IrOp.AndI64, a.Id, b.Id); }
    public ValI64 Or(ValI64 a, ValI64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI64(IrOp.OrI64, a.Id, b.Id); }
    public ValI64 Xor(ValI64 a, ValI64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI64(IrOp.XorI64, a.Id, b.Id); }
    public ValI64 Shl(ValI64 a, ValI64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI64(IrOp.ShlI64, a.Id, b.Id); }
    public ValI64 ShrS(ValI64 a, ValI64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI64(IrOp.ShrSI64, a.Id, b.Id); }
    public ValI64 ShrU(ValI64 a, ValI64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI64(IrOp.ShrUI64, a.Id, b.Id); }

    // --- F64 Arithmetic & Math ---

    public ValF64 Add(ValF64 a, ValF64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitF64(IrOp.AddF64, a.Id, b.Id); }
    public ValF64 Sub(ValF64 a, ValF64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitF64(IrOp.SubF64, a.Id, b.Id); }
    public ValF64 Mul(ValF64 a, ValF64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitF64(IrOp.MulF64, a.Id, b.Id); }
    public ValF64 Div(ValF64 a, ValF64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitF64(IrOp.DivF64, a.Id, b.Id); }
    public ValF64 Neg(ValF64 a) { CheckFn(a.FunctionId); return EmitF64(IrOp.NegF64, a.Id); }
    public ValF64 Sqrt(ValF64 a) { CheckFn(a.FunctionId); return EmitF64(IrOp.SqrtF64, a.Id); }
    public ValF64 Abs(ValF64 a) { CheckFn(a.FunctionId); return EmitF64(IrOp.AbsF64, a.Id); }
    public ValF64 Floor(ValF64 a) { CheckFn(a.FunctionId); return EmitF64(IrOp.FloorF64, a.Id); }
    public ValF64 Ceil(ValF64 a) { CheckFn(a.FunctionId); return EmitF64(IrOp.CeilF64, a.Id); }
    public ValF64 Min(ValF64 a, ValF64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitF64(IrOp.MinF64, a.Id, b.Id); }
    public ValF64 Max(ValF64 a, ValF64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitF64(IrOp.MaxF64, a.Id, b.Id); }

    // --- Conversions & Bitcasts ---

    public ValI64 ToI64(ValI32 a) { CheckFn(a.FunctionId); return EmitI64(IrOp.I32ToI64, a.Id); }
    public ValI64 ToI64Unsigned(ValI32 a) { CheckFn(a.FunctionId); return EmitI64(IrOp.I32ToI64U, a.Id); }
    public ValI32 ToI32(ValI64 a) { CheckFn(a.FunctionId); return EmitI32(IrOp.I64ToI32, a.Id); }
    public ValF64 ToF64(ValI32 a) { CheckFn(a.FunctionId); return EmitF64(IrOp.I32ToF64, a.Id); }
    public ValF64 ToF64(ValI64 a) { CheckFn(a.FunctionId); return EmitF64(IrOp.I64ToF64, a.Id); }
    public ValI32 ToI32(ValF64 a) { CheckFn(a.FunctionId); return EmitI32(IrOp.F64ToI32, a.Id); }
    public ValI64 ToI64(ValF64 a) { CheckFn(a.FunctionId); return EmitI64(IrOp.F64ToI64, a.Id); }
    public ValF64 BitCastToF64(ValI64 a) { CheckFn(a.FunctionId); return EmitF64(IrOp.BitCastI64ToF64, a.Id); }
    public ValI64 BitCastToI64(ValF64 a) { CheckFn(a.FunctionId); return EmitI64(IrOp.BitCastF64ToI64, a.Id); }

    // --- Comparisons ---

    public ValI32 Eq(ValI32 a, ValI32 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.EqI32, a.Id, b.Id); }
    public ValI32 Ne(ValI32 a, ValI32 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.NeI32, a.Id, b.Id); }
    public ValI32 LtS(ValI32 a, ValI32 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.LtSI32, a.Id, b.Id); }
    public ValI32 LeS(ValI32 a, ValI32 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.LeSI32, a.Id, b.Id); }
    public ValI32 GtS(ValI32 a, ValI32 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.GtSI32, a.Id, b.Id); }
    public ValI32 GeS(ValI32 a, ValI32 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.GeSI32, a.Id, b.Id); }
    public ValI32 LtU(ValI32 a, ValI32 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.LtUI32, a.Id, b.Id); }
    public ValI32 GtU(ValI32 a, ValI32 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.GtUI32, a.Id, b.Id); }

    public ValI32 Eq(ValI64 a, ValI64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.EqI64, a.Id, b.Id); }
    public ValI32 Ne(ValI64 a, ValI64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.NeI64, a.Id, b.Id); }
    public ValI32 LtS(ValI64 a, ValI64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.LtSI64, a.Id, b.Id); }
    public ValI32 LeS(ValI64 a, ValI64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.LeSI64, a.Id, b.Id); }
    public ValI32 GtS(ValI64 a, ValI64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.GtSI64, a.Id, b.Id); }
    public ValI32 GeS(ValI64 a, ValI64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.GeSI64, a.Id, b.Id); }

    public ValI32 Eq(ValF64 a, ValF64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.EqF64, a.Id, b.Id); }
    public ValI32 Ne(ValF64 a, ValF64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.NeF64, a.Id, b.Id); }
    public ValI32 Lt(ValF64 a, ValF64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.LtF64, a.Id, b.Id); }
    public ValI32 Le(ValF64 a, ValF64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.LeF64, a.Id, b.Id); }
    public ValI32 Gt(ValF64 a, ValF64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.GtF64, a.Id, b.Id); }
    public ValI32 Ge(ValF64 a, ValF64 b) { CheckFn(a.FunctionId); CheckFn(b.FunctionId); return EmitI32(IrOp.GeF64, a.Id, b.Id); }

    // --- Bounds-Checked Buffer Operations ---

    public ValI32 BufLen(BufferId buf) => EmitI32(IrOp.BufLen, aux: buf.Index);
    public ValI32 BufLoadU8(BufferId buf, ValI32 byteOffset) { CheckFn(byteOffset.FunctionId); return EmitI32(IrOp.BufLoadU8, byteOffset.Id, aux: buf.Index); }
    public ValI32 BufLoadU16(BufferId buf, ValI32 byteOffset) { CheckFn(byteOffset.FunctionId); return EmitI32(IrOp.BufLoadU16, byteOffset.Id, aux: buf.Index); }
    public ValI32 BufLoadI32(BufferId buf, ValI32 byteOffset) { CheckFn(byteOffset.FunctionId); return EmitI32(IrOp.BufLoadI32, byteOffset.Id, aux: buf.Index); }
    public ValI64 BufLoadI64(BufferId buf, ValI32 byteOffset) { CheckFn(byteOffset.FunctionId); return EmitI64(IrOp.BufLoadI64, byteOffset.Id, aux: buf.Index); }
    public ValF64 BufLoadF64(BufferId buf, ValI32 byteOffset) { CheckFn(byteOffset.FunctionId); return EmitF64(IrOp.BufLoadF64, byteOffset.Id, aux: buf.Index); }

    public void BufStoreU8(BufferId buf, ValI32 byteOffset, ValI32 value) { CheckFn(byteOffset.FunctionId); CheckFn(value.FunctionId); EmitVoid(IrOp.BufStoreU8, byteOffset.Id, value.Id, aux: buf.Index); }
    public void BufStoreU16(BufferId buf, ValI32 byteOffset, ValI32 value) { CheckFn(byteOffset.FunctionId); CheckFn(value.FunctionId); EmitVoid(IrOp.BufStoreU16, byteOffset.Id, value.Id, aux: buf.Index); }
    public void BufStoreI32(BufferId buf, ValI32 byteOffset, ValI32 value) { CheckFn(byteOffset.FunctionId); CheckFn(value.FunctionId); EmitVoid(IrOp.BufStoreI32, byteOffset.Id, value.Id, aux: buf.Index); }
    public void BufStoreI64(BufferId buf, ValI32 byteOffset, ValI64 value) { CheckFn(byteOffset.FunctionId); CheckFn(value.FunctionId); EmitVoid(IrOp.BufStoreI64, byteOffset.Id, value.Id, aux: buf.Index); }
    public void BufStoreF64(BufferId buf, ValI32 byteOffset, ValF64 value) { CheckFn(byteOffset.FunctionId); CheckFn(value.FunctionId); EmitVoid(IrOp.BufStoreF64, byteOffset.Id, value.Id, aux: buf.Index); }

    // --- Hoisted Bounds-Checked Buffer Windows ---

    /// <summary>
    /// Validates once at runtime that buf[byteOffset .. byteOffset + constByteLen] is in bounds
    /// (and writable if requested), returning a statically-bounded ValWindow handle.
    /// Subsequent WindowLoad*/WindowStore* calls use constant offsets verified at compile time
    /// by IrVerifier, emitting zero runtime bounds checks.
    /// </summary>
    public ValWindow CheckBufWindow(BufferId buf, ValI32 byteOffset, int constByteLen, bool writable = false)
    {
        CheckFn(byteOffset.FunctionId);
        if (constByteLen <= 0)
            throw new ArgumentOutOfRangeException(nameof(constByteLen), "Window byte length must be > 0.");
        int dest = AllocValue(IrType.Ptr);
        _instructions.Add(new IrInstruction
        {
            Op = IrOp.CheckBufWindow,
            ResultType = IrType.Ptr,
            Dest = dest,
            Src0 = byteOffset.Id,
            Src1 = writable ? 1 : 0,
            Src2 = -1,
            Aux = buf.Index,
            Imm = constByteLen,
        });
        return new ValWindow(dest, Id, constByteLen, writable);
    }

    public ValI32 WindowLoadU8(ValWindow window, int constByteOffset) { CheckFn(window.FunctionId); return EmitI32(IrOp.WindowLoadU8, window.Id, imm: constByteOffset); }
    public ValI32 WindowLoadU16(ValWindow window, int constByteOffset) { CheckFn(window.FunctionId); return EmitI32(IrOp.WindowLoadU16, window.Id, imm: constByteOffset); }
    public ValI32 WindowLoadI32(ValWindow window, int constByteOffset) { CheckFn(window.FunctionId); return EmitI32(IrOp.WindowLoadI32, window.Id, imm: constByteOffset); }
    public ValI64 WindowLoadI64(ValWindow window, int constByteOffset) { CheckFn(window.FunctionId); return EmitI64(IrOp.WindowLoadI64, window.Id, imm: constByteOffset); }
    public ValF64 WindowLoadF64(ValWindow window, int constByteOffset) { CheckFn(window.FunctionId); return EmitF64(IrOp.WindowLoadF64, window.Id, imm: constByteOffset); }

    public void WindowStoreU8(ValWindow window, int constByteOffset, ValI32 value) { CheckFn(window.FunctionId); CheckFn(value.FunctionId); EmitVoid(IrOp.WindowStoreU8, window.Id, value.Id, imm: constByteOffset); }
    public void WindowStoreU16(ValWindow window, int constByteOffset, ValI32 value) { CheckFn(window.FunctionId); CheckFn(value.FunctionId); EmitVoid(IrOp.WindowStoreU16, window.Id, value.Id, imm: constByteOffset); }
    public void WindowStoreI32(ValWindow window, int constByteOffset, ValI32 value) { CheckFn(window.FunctionId); CheckFn(value.FunctionId); EmitVoid(IrOp.WindowStoreI32, window.Id, value.Id, imm: constByteOffset); }
    public void WindowStoreI64(ValWindow window, int constByteOffset, ValI64 value) { CheckFn(window.FunctionId); CheckFn(value.FunctionId); EmitVoid(IrOp.WindowStoreI64, window.Id, value.Id, imm: constByteOffset); }
    public void WindowStoreF64(ValWindow window, int constByteOffset, ValF64 value) { CheckFn(window.FunctionId); CheckFn(value.FunctionId); EmitVoid(IrOp.WindowStoreF64, window.Id, value.Id, imm: constByteOffset); }

    // --- Read-Only Constant Data Operations ---

    public ValI32 DataLen(DataId data) => EmitI32(IrOp.DataLen, aux: data.Index);
    public ValI32 DataLoadU8(DataId data, ValI32 byteOffset) { CheckFn(byteOffset.FunctionId); return EmitI32(IrOp.DataLoadU8, byteOffset.Id, aux: data.Index); }
    public ValI32 DataLoadU16(DataId data, ValI32 byteOffset) { CheckFn(byteOffset.FunctionId); return EmitI32(IrOp.DataLoadU16, byteOffset.Id, aux: data.Index); }
    public ValI64 DataLoadI64(DataId data, ValI32 byteOffset) { CheckFn(byteOffset.FunctionId); return EmitI64(IrOp.DataLoadI64, byteOffset.Id, aux: data.Index); }

    // --- High-Level Regex / String Scan Intrinsics (SIMD-backed) ---

    /// <summary>
    /// Compares byteLen bytes between buf[bufByteOffset..] and constData[dataByteOffset..]. Returns 1 if equal, 0 otherwise.
    /// </summary>
    public ValI32 MatchBytes(BufferId buf, ValI32 bufByteOffset, DataId data, ValI32 dataByteOffset, ValI32 byteLen)
    {
        CheckFn(bufByteOffset.FunctionId);
        CheckFn(dataByteOffset.FunctionId);
        CheckFn(byteLen.FunctionId);
        long packedIds = ((long)data.Index << 32) | (uint)buf.Index;
        return EmitI32(IrOp.MatchBytes, bufByteOffset.Id, dataByteOffset.Id, byteLen.Id, aux: buf.Index, imm: packedIds);
    }

    public ValI32 FindCharU16(BufferId buf, ValI32 startCharIndex, ValI32 targetChar)
    {
        CheckFn(startCharIndex.FunctionId);
        CheckFn(targetChar.FunctionId);
        return EmitI32(IrOp.FindCharU16, startCharIndex.Id, targetChar.Id, aux: buf.Index);
    }

    public ValI32 FindCharRangeU16(BufferId buf, ValI32 startCharIndex, ValI32 loChar, ValI32 hiChar)
    {
        CheckFn(startCharIndex.FunctionId);
        CheckFn(loChar.FunctionId);
        CheckFn(hiChar.FunctionId);
        return EmitI32(IrOp.FindCharRangeU16, startCharIndex.Id, loChar.Id, hiChar.Id, aux: buf.Index);
    }

    public ValI32 FindCharBitmapU16(BufferId buf, ValI32 startCharIndex, DataId asciiBitmap16Bytes)
    {
        CheckFn(startCharIndex.FunctionId);
        return EmitI32(IrOp.FindCharBitmapU16, startCharIndex.Id, aux: buf.Index, imm: asciiBitmap16Bytes.Index);
    }

    public ValI32 SkipCharRangeU16(BufferId buf, ValI32 startCharIndex, ValI32 loChar, ValI32 hiChar)
    {
        CheckFn(startCharIndex.FunctionId);
        CheckFn(loChar.FunctionId);
        CheckFn(hiChar.FunctionId);
        return EmitI32(IrOp.SkipCharRangeU16, startCharIndex.Id, loChar.Id, hiChar.Id, aux: buf.Index);
    }

    public ValI32 SkipCharBitmapU16(BufferId buf, ValI32 startCharIndex, DataId asciiBitmap16Bytes)
    {
        CheckFn(startCharIndex.FunctionId);
        return EmitI32(IrOp.SkipCharBitmapU16, startCharIndex.Id, aux: buf.Index, imm: asciiBitmap16Bytes.Index);
    }

    public ValI32 FindByteU8(BufferId buf, ValI32 startByteIndex, ValI32 targetByte)
    {
        CheckFn(startByteIndex.FunctionId);
        CheckFn(targetByte.FunctionId);
        return EmitI32(IrOp.FindByteU8, startByteIndex.Id, targetByte.Id, aux: buf.Index);
    }

    // --- Control Flow ---

    public IrLabel DefineLabel() => new(_labelCount++, Id);

    public void MarkLabel(IrLabel label)
    {
        CheckFn(label.FunctionId);
        EmitVoid(IrOp.Label, src0: label.Id);
    }

    public void Jump(IrLabel label)
    {
        CheckFn(label.FunctionId);
        EmitVoid(IrOp.Jump, src0: label.Id);
    }

    public void BranchIfTrue(ValI32 condition, IrLabel target)
    {
        CheckFn(condition.FunctionId);
        CheckFn(target.FunctionId);
        EmitVoid(IrOp.BranchIfTrue, src0: condition.Id, src1: target.Id);
    }

    public void BranchIfFalse(ValI32 condition, IrLabel target)
    {
        CheckFn(condition.FunctionId);
        CheckFn(target.FunctionId);
        EmitVoid(IrOp.BranchIfFalse, src0: condition.Id, src1: target.Id);
    }

    public void Switch(ValI32 index, IrLabel defaultLabel, params IrLabel[] targetLabels)
    {
        CheckFn(index.FunctionId);
        CheckFn(defaultLabel.FunctionId);
        var ids = new int[targetLabels.Length];
        for (int i = 0; i < targetLabels.Length; i++)
        {
            CheckFn(targetLabels[i].FunctionId);
            ids[i] = targetLabels[i].Id;
        }
        int tableIdx = _switchTables.Count;
        _switchTables.Add(new IrSwitchTable(defaultLabel.Id, ids));
        EmitVoid(IrOp.Switch, src0: index.Id, aux: tableIdx);
    }

    /// <summary>
    /// Decrements execution fuel by cost; traps cleanly with TrapKind.FuelExhausted when exhausted.
    /// </summary>
    public void CheckFuel(int cost = 1)
    {
        if (cost <= 0) throw new ArgumentOutOfRangeException(nameof(cost));
        EmitVoid(IrOp.CheckFuel, imm: cost);
    }

    public void Trap(TrapKind kind = TrapKind.ExplicitTrap)
    {
        EmitVoid(IrOp.Trap, imm: (int)kind);
    }

    public void Return()
    {
        if (Signature.ReturnType != IrType.Void)
            throw new InvalidOperationException($"Function '{Name}' must return {Signature.ReturnType}.");
        EmitVoid(IrOp.Return);
    }

    public void Return(ValI32 value)
    {
        CheckFn(value.FunctionId);
        if (Signature.ReturnType != IrType.I32)
            throw new InvalidOperationException($"Function '{Name}' returns {Signature.ReturnType}, not I32.");
        EmitVoid(IrOp.Return, src0: value.Id);
    }

    public void Return(ValI64 value)
    {
        CheckFn(value.FunctionId);
        if (Signature.ReturnType != IrType.I64)
            throw new InvalidOperationException($"Function '{Name}' returns {Signature.ReturnType}, not I64.");
        EmitVoid(IrOp.Return, src0: value.Id);
    }

    public void Return(ValF64 value)
    {
        CheckFn(value.FunctionId);
        if (Signature.ReturnType != IrType.F64)
            throw new InvalidOperationException($"Function '{Name}' returns {Signature.ReturnType}, not F64.");
        EmitVoid(IrOp.Return, src0: value.Id);
    }

    // --- Structured Control-Flow Convenience Helpers (zero AST allocation) ---

    public void If(ValI32 condition, Action thenBody)
    {
        var end = DefineLabel();
        BranchIfFalse(condition, end);
        thenBody();
        MarkLabel(end);
    }

    public void IfElse(ValI32 condition, Action thenBody, Action elseBody)
    {
        var elseLbl = DefineLabel();
        var endLbl = DefineLabel();
        BranchIfFalse(condition, elseLbl);
        thenBody();
        Jump(endLbl);
        MarkLabel(elseLbl);
        elseBody();
        MarkLabel(endLbl);
    }

    public void While(Func<ValI32> condition, Action body, int fuelPerIteration = 1)
    {
        var loopStart = DefineLabel();
        var loopEnd = DefineLabel();
        MarkLabel(loopStart);
        if (fuelPerIteration > 0)
            CheckFuel(fuelPerIteration);
        var cond = condition();
        BranchIfFalse(cond, loopEnd);
        body();
        Jump(loopStart);
        MarkLabel(loopEnd);
    }

    // --- Local & Host Helper Calls ---

    public IrValue CallLocal(FuncId callee, params IrValue[] args)
    {
        var sig = _module.GetFunctionSignature(callee);
        return EmitCall(IrOp.CallLocal, callee.Index, sig, args);
    }

    public ValI32 CallLocalI32(FuncId callee, params IrValue[] args)
    {
        var v = CallLocal(callee, args);
        if (v.Type != IrType.I32) throw new InvalidOperationException($"Expected I32 return, got {v.Type}.");
        return new ValI32(v.Id, Id);
    }

    public ValI64 CallLocalI64(FuncId callee, params IrValue[] args)
    {
        var v = CallLocal(callee, args);
        if (v.Type != IrType.I64) throw new InvalidOperationException($"Expected I64 return, got {v.Type}.");
        return new ValI64(v.Id, Id);
    }

    public ValF64 CallLocalF64(FuncId callee, params IrValue[] args)
    {
        var v = CallLocal(callee, args);
        if (v.Type != IrType.F64) throw new InvalidOperationException($"Expected F64 return, got {v.Type}.");
        return new ValF64(v.Id, Id);
    }

    public IrValue CallHelper(HelperId helper, params IrValue[] args)
    {
        var sig = _module.GetHelperSignature(helper);
        return EmitCall(IrOp.CallHelper, helper.Index, sig, args);
    }

    public ValI32 CallHelperI32(HelperId helper, params IrValue[] args)
    {
        var v = CallHelper(helper, args);
        if (v.Type != IrType.I32) throw new InvalidOperationException($"Expected I32 return, got {v.Type}.");
        return new ValI32(v.Id, Id);
    }

    public ValI64 CallHelperI64(HelperId helper, params IrValue[] args)
    {
        var v = CallHelper(helper, args);
        if (v.Type != IrType.I64) throw new InvalidOperationException($"Expected I64 return, got {v.Type}.");
        return new ValI64(v.Id, Id);
    }

    public ValF64 CallHelperF64(HelperId helper, params IrValue[] args)
    {
        var v = CallHelper(helper, args);
        if (v.Type != IrType.F64) throw new InvalidOperationException($"Expected F64 return, got {v.Type}.");
        return new ValF64(v.Id, Id);
    }

    private IrValue EmitCall(IrOp op, int targetId, IrFunctionSignature sig, IrValue[] args)
    {
        if (args.Length != sig.Parameters.Length)
            throw new ArgumentException($"Expected {sig.Parameters.Length} arguments, got {args.Length}.");

        var argIds = new int[args.Length];
        for (int i = 0; i < args.Length; i++)
        {
            CheckFn(args[i].FunctionId);
            if (args[i].Type != sig.Parameters[i])
                throw new InvalidOperationException($"Argument {i} expected {sig.Parameters[i]}, got {args[i].Type}.");
            argIds[i] = args[i].Id;
        }

        int callArgsIdx = _callArgs.Count;
        _callArgs.Add(new IrCallArgs(argIds));

        if (sig.ReturnType == IrType.Void)
        {
            EmitVoid(op, src0: callArgsIdx, aux: targetId);
            return IrValue.None;
        }

        int dest = AllocValue(sig.ReturnType);
        _instructions.Add(new IrInstruction
        {
            Op = op,
            ResultType = sig.ReturnType,
            Dest = dest,
            Src0 = callArgsIdx,
            Src1 = -1,
            Src2 = -1,
            Aux = targetId,
        });
        return new IrValue(dest, Id, sig.ReturnType);
    }

    internal IrFunction BuildInternal()
    {
        return new IrFunction(
            Id,
            Name,
            Signature,
            _locals.ToArray(),
            _instructions.ToArray(),
            _valueTypes.ToArray(),
            _labelCount,
            _switchTables.ToArray(),
            _callArgs.ToArray());
    }
}
