using MicroJit.Ir;
using MicroJit.Runtime;

namespace MicroJit.Backends.Wasm;

internal sealed class CompiledWasmImage
{
    public byte[] WasmBytes { get; }
    public string?[] StandardExportNames { get; }
    public string?[]? DirectF64ExportNames { get; }
    public bool ImportsMemory { get; }
    public bool ImportsCallHelper { get; }

    public CompiledWasmImage(
        byte[] wasmBytes,
        string?[] standardExportNames,
        string?[]? directF64ExportNames,
        bool importsMemory,
        bool importsCallHelper)
    {
        WasmBytes = wasmBytes;
        StandardExportNames = standardExportNames;
        DirectF64ExportNames = directF64ExportNames;
        ImportsMemory = importsMemory;
        ImportsCallHelper = importsCallHelper;
    }
}

/// <summary>
/// Pure C# WebAssembly 2.0 compiler lowering verified <see cref="IrModule"/> instances to
/// spec-compliant <c>.wasm</c> binary modules with full memory safety, trap parity,
/// direct-F64 exports, inline <c>memory.copy</c>/scan intrinsics, and JS <c>Math.*</c> transcendentals.
/// </summary>
internal static class WasmBaselineCompiler
{
    // Exact LayoutKind.Sequential offsets on wasm32 (4-byte pointers)
    private const uint CtxOffsetFuel = 0;               // i64
    private const uint CtxOffsetTrapCode = 8;           // i32
    private const uint CtxOffsetRecursionDepth = 12;    // i32
    private const uint CtxOffsetMaxRecursionDepth = 16; // i32
    private const uint CtxOffsetBufferCount = 20;       // i32
    private const uint CtxOffsetBuffers = 24;           // i32 (NativeBufferDescriptor*)
    private const uint CtxOffsetDataCount = 28;         // i32
    private const uint CtxOffsetHelperCount = 32;       // i32
    private const uint CtxOffsetData = 36;              // i32 (NativeDataDescriptor*)

    private const int BufDescSize = 12;                 // { ptr:i32, len:i32, flags:i32 }
    private const uint BufOffsetPtr = 0;
    private const uint BufOffsetByteLength = 4;
    private const uint BufOffsetFlags = 8;

    private const int DataDescSize = 12;                // { ptr:i32, len:i32, reserved:i32 }
    private const uint DataOffsetPtr = 0;
    private const uint DataOffsetByteLength = 4;

    private static readonly WasmFuncType StandardFuncType = new(
        [WasmValType.I32, WasmValType.I64, WasmValType.I64, WasmValType.I64, WasmValType.I64],
        [WasmValType.I64]);

    private static readonly WasmFuncType DirectF64FuncType = new(
        [WasmValType.F64, WasmValType.F64, WasmValType.F64, WasmValType.F64],
        [WasmValType.F64]);

    private static readonly WasmFuncType UnaryF64Type = new([WasmValType.F64], [WasmValType.F64]);
    private static readonly WasmFuncType BinaryF64Type = new([WasmValType.F64, WasmValType.F64], [WasmValType.F64]);

    // env.call_helper(ctx: i32, helperId: i32, argCount: i32, a0: i64, a1: i64, a2: i64, a3: i64) -> i64
    private static readonly WasmFuncType CallHelperImportType = new(
        [WasmValType.I32, WasmValType.I32, WasmValType.I32, WasmValType.I64, WasmValType.I64, WasmValType.I64, WasmValType.I64],
        [WasmValType.I64]);

    private static readonly WasmFuncType CopyDataHelperType = new(
        [WasmValType.I32, WasmValType.I32, WasmValType.I32, WasmValType.I32, WasmValType.I32, WasmValType.I32],
        []);

    private static readonly WasmFuncType MatchBytesHelperType = new(
        [WasmValType.I32, WasmValType.I32, WasmValType.I32, WasmValType.I32, WasmValType.I32, WasmValType.I32],
        [WasmValType.I32]);

    private static readonly WasmFuncType Scan4HelperType = new(
        [WasmValType.I32, WasmValType.I32, WasmValType.I32, WasmValType.I32],
        [WasmValType.I32]);

    private static readonly WasmFuncType Scan5HelperType = new(
        [WasmValType.I32, WasmValType.I32, WasmValType.I32, WasmValType.I32, WasmValType.I32],
        [WasmValType.I32]);

    public static CompiledWasmImage CompileModule(IrModule module)
    {
        int fnCount = module.Functions.Length;
        bool[]? callLocalTargets = fnCount > 1 ? DirectF64AbiAnalyzer.FindCallLocalTargets(module) : null;

        var isDirectF64 = new bool[fnCount];
        var emitStandard = new bool[fnCount];
        bool anyDirectF64 = false;
        bool anyStandard = false;
        bool needsCallHelper = false;

        var usedMathOps = new HashSet<IrOp>();
        bool needsCopyData = false, needsMatchBytes = false;
        bool needsFindChar = false, needsFindCharRange = false, needsFindCharBitmap = false;
        bool needsSkipCharRange = false, needsSkipCharBitmap = false, needsFindByte = false;

        for (int i = 0; i < fnCount; i++)
        {
            var fn = module.Functions[i];
            bool direct = DirectF64AbiAnalyzer.CanUseDirectF64Abi(fn, hasHardwareFloorCeil: true, out _, allowAllTranscendentals: true);
            isDirectF64[i] = direct;
            if (direct) anyDirectF64 = true;

            bool isCallTarget = callLocalTargets is not null && callLocalTargets[i];
            emitStandard[i] = !direct || isCallTarget;
            if (emitStandard[i]) anyStandard = true;

            foreach (ref readonly var ins in fn.Instructions.AsSpan())
            {
                if (NativeMathTable.IsTranscendental(ins.Op))
                    usedMathOps.Add(ins.Op);
                else if (ins.Op == IrOp.CallHelper) needsCallHelper = true;
                else if (ins.Op == IrOp.CopyDataToBuf) needsCopyData = true;
                else if (ins.Op == IrOp.MatchBytes) needsMatchBytes = true;
                else if (ins.Op == IrOp.FindCharU16) needsFindChar = true;
                else if (ins.Op == IrOp.FindCharRangeU16) needsFindCharRange = true;
                else if (ins.Op == IrOp.FindCharBitmapU16) needsFindCharBitmap = true;
                else if (ins.Op == IrOp.SkipCharRangeU16) needsSkipCharRange = true;
                else if (ins.Op == IrOp.SkipCharBitmapU16) needsSkipCharBitmap = true;
                else if (ins.Op == IrOp.FindByteU8) needsFindByte = true;
            }
        }

        var wasm = new WasmModuleWriter();

        // --- Imports (must precede all defined function reservations) ---
        bool importsMemory = anyStandard;
        if (importsMemory)
            wasm.AddMemoryImport("env", "memory", minPages: 0);

        uint callHelperImportIdx = uint.MaxValue;
        if (needsCallHelper)
            callHelperImportIdx = wasm.AddFuncImport("env", "call_helper", CallHelperImportType);

        var mathImportIndices = new Dictionary<IrOp, uint>();
        foreach (var op in usedMathOps)
        {
            string jsName = GetJsMathName(op);
            var sig = NativeMathTable.IsBinaryTranscendental(op) ? BinaryF64Type : UnaryF64Type;
            mathImportIndices[op] = wasm.AddFuncImport("math", jsName, sig);
        }

        // --- Reserve internal Wasm helper functions ---
        uint fnCopyData = needsCopyData ? wasm.ReserveDefinedFunc(CopyDataHelperType) : uint.MaxValue;
        uint fnMatchBytes = needsMatchBytes ? wasm.ReserveDefinedFunc(MatchBytesHelperType) : uint.MaxValue;
        uint fnFindChar = needsFindChar ? wasm.ReserveDefinedFunc(Scan4HelperType) : uint.MaxValue;
        uint fnFindCharRange = needsFindCharRange ? wasm.ReserveDefinedFunc(Scan5HelperType) : uint.MaxValue;
        uint fnFindCharBitmap = needsFindCharBitmap ? wasm.ReserveDefinedFunc(Scan4HelperType) : uint.MaxValue;
        uint fnSkipCharRange = needsSkipCharRange ? wasm.ReserveDefinedFunc(Scan5HelperType) : uint.MaxValue;
        uint fnSkipCharBitmap = needsSkipCharBitmap ? wasm.ReserveDefinedFunc(Scan4HelperType) : uint.MaxValue;
        uint fnFindByte = needsFindByte ? wasm.ReserveDefinedFunc(Scan4HelperType) : uint.MaxValue;

        // --- Reserve user IR functions & exports ---
        var stdFuncIndices = new uint[fnCount];
        var stdExports = new string?[fnCount];
        string?[]? directExports = anyDirectF64 ? new string?[fnCount] : null;
        var directFuncIndices = anyDirectF64 ? new uint[fnCount] : null;

        for (int i = 0; i < fnCount; i++)
        {
            if (emitStandard[i])
            {
                stdFuncIndices[i] = wasm.ReserveDefinedFunc(StandardFuncType);
                stdExports[i] = $"f{i}";
                wasm.AddFuncExport(stdExports[i]!, stdFuncIndices[i]);
            }
            else
            {
                stdFuncIndices[i] = uint.MaxValue;
            }

            if (isDirectF64[i])
            {
                directFuncIndices![i] = wasm.ReserveDefinedFunc(DirectF64FuncType);
                directExports![i] = $"d{i}";
                wasm.AddFuncExport(directExports[i]!, directFuncIndices[i]);
            }
        }

        // --- Emit internal helper bodies ---
        if (needsCopyData) wasm.SetDefinedFuncBody(fnCopyData, EmitCopyDataHelper());
        if (needsMatchBytes) wasm.SetDefinedFuncBody(fnMatchBytes, EmitMatchBytesHelper());
        if (needsFindChar) wasm.SetDefinedFuncBody(fnFindChar, EmitFindCharU16Helper());
        if (needsFindCharRange) wasm.SetDefinedFuncBody(fnFindCharRange, EmitFindCharRangeU16Helper());
        if (needsFindCharBitmap) wasm.SetDefinedFuncBody(fnFindCharBitmap, EmitFindCharBitmapU16Helper());
        if (needsSkipCharRange) wasm.SetDefinedFuncBody(fnSkipCharRange, EmitSkipCharRangeU16Helper());
        if (needsSkipCharBitmap) wasm.SetDefinedFuncBody(fnSkipCharBitmap, EmitSkipCharBitmapU16Helper());
        if (needsFindByte) wasm.SetDefinedFuncBody(fnFindByte, EmitFindByteU8Helper());

        var helpers = new WasmHelperIndices(
            callHelperImportIdx,
            mathImportIndices,
            stdFuncIndices,
            fnCopyData,
            fnMatchBytes,
            fnFindChar,
            fnFindCharRange,
            fnFindCharBitmap,
            fnSkipCharRange,
            fnSkipCharBitmap,
            fnFindByte);

        // --- Emit user function bodies ---
        for (int i = 0; i < fnCount; i++)
        {
            var fn = module.Functions[i];
            if (emitStandard[i])
            {
                bool isCallTarget = callLocalTargets is not null && callLocalTargets[i];
                wasm.SetDefinedFuncBody(stdFuncIndices[i], CompileFunction(fn, isDirectF64: false, isCallTarget, helpers));
            }
            if (isDirectF64[i])
            {
                wasm.SetDefinedFuncBody(directFuncIndices![i], CompileFunction(fn, isDirectF64: true, isCallLocalTarget: false, helpers));
            }
        }

        return new CompiledWasmImage(wasm.ToArray(), stdExports, directExports, importsMemory, needsCallHelper);
    }

    private readonly record struct WasmHelperIndices(
        uint CallHelperImport,
        Dictionary<IrOp, uint> MathImports,
        uint[] StdFuncIndices,
        uint CopyData,
        uint MatchBytes,
        uint FindCharU16,
        uint FindCharRangeU16,
        uint FindCharBitmapU16,
        uint SkipCharRangeU16,
        uint SkipCharBitmapU16,
        uint FindByteU8);

    private static string GetJsMathName(IrOp op) => op switch
    {
        IrOp.SinF64 => "sin",
        IrOp.CosF64 => "cos",
        IrOp.TanF64 => "tan",
        IrOp.AsinF64 => "asin",
        IrOp.AcosF64 => "acos",
        IrOp.AtanF64 => "atan",
        IrOp.SinhF64 => "sinh",
        IrOp.CoshF64 => "cosh",
        IrOp.TanhF64 => "tanh",
        IrOp.ExpF64 => "exp",
        IrOp.LogF64 => "log",
        IrOp.Log10F64 => "log10",
        IrOp.Log2F64 => "log2",
        IrOp.PowF64 => "pow",
        IrOp.Atan2F64 => "atan2",
        _ => throw new NotSupportedException($"Not a transcendental op: {op}"),
    };

    private static WasmValType ToWasmType(IrType t) => t switch
    {
        IrType.I32 => WasmValType.I32,
        IrType.I64 => WasmValType.I64,
        IrType.F64 => WasmValType.F64,
        IrType.Ptr => WasmValType.I32, // wasm32 linear-memory address
        _ => throw new NotSupportedException($"Unsupported Wasm value type: {t}"),
    };

    private static byte[] CompileFunction(
        IrFunction fn,
        bool isDirectF64,
        bool isCallLocalTarget,
        WasmHelperIndices helpers)
    {
        var instrs = fn.Instructions;
        int paramCount = isDirectF64 ? 4 : 5; // DirectF64: (f64 x4), Standard: (ctx:i32, i64 x4)
        var w = new WasmFuncBodyWriter(paramCount);

        const int paramCtx = 0; // Only used when !isDirectF64

        // Analyze control flow: map each IrLabel to its block index in order of appearance
        // Block 0 = entry before first Label; Block b (1..labelCount) = code starting at b-th Label encountered
        var labelToBlock = new int[fn.LabelCount];
        Array.Fill(labelToBlock, -1);
        var labelOrder = new List<int>(fn.LabelCount);
        bool hasCallLocal = false;

        for (int i = 0; i < instrs.Length; i++)
        {
            var op = instrs[i].Op;
            if (op == IrOp.Label)
            {
                int lbl = instrs[i].Src0;
                labelToBlock[lbl] = labelOrder.Count + 1;
                labelOrder.Add(lbl);
            }
            else if (op == IrOp.CallLocal)
            {
                hasCallLocal = true;
            }
        }

        int blockCount = labelOrder.Count + 1;
        bool hasBackwardEdge = false;
        {
            int curBlock = 0;
            for (int i = 0; i < instrs.Length; i++)
            {
                ref readonly var ins = ref instrs[i];
                if (ins.Op == IrOp.Label)
                {
                    curBlock = labelToBlock[ins.Src0];
                }
                else if (ins.Op == IrOp.Jump && labelToBlock[ins.Src0] <= curBlock)
                {
                    hasBackwardEdge = true;
                    break;
                }
                else if (ins.Op is IrOp.BranchIfTrue or IrOp.BranchIfFalse && labelToBlock[ins.Src1] <= curBlock)
                {
                    hasBackwardEdge = true;
                    break;
                }
                else if (ins.Op == IrOp.Switch)
                {
                    var tbl = fn.SwitchTables[ins.Aux];
                    if (labelToBlock[tbl.DefaultLabel] <= curBlock) { hasBackwardEdge = true; break; }
                    foreach (int t in tbl.TargetLabels)
                    {
                        if (labelToBlock[t] <= curBlock) { hasBackwardEdge = true; break; }
                    }
                    if (hasBackwardEdge) break;
                }
            }
        }

        bool needsRecursionGuard = !isDirectF64 && (hasCallLocal || isCallLocalTarget);

        // Allocate Wasm locals for IR locals
        var irLocalIdx = new int[fn.Locals.Length];
        for (int l = 0; l < fn.Locals.Length; l++)
            irLocalIdx[l] = w.DeclareLocal(ToWasmType(fn.Locals[l]));

        // Allocate Wasm locals for non-constant SSA values
        var valIsConst = new bool[fn.ValueTypes.Length];
        var valConstImm = new long[fn.ValueTypes.Length];
        var valLocalIdx = new int[fn.ValueTypes.Length];
        Array.Fill(valLocalIdx, -1);

        for (int i = 0; i < instrs.Length; i++)
        {
            ref readonly var ins = ref instrs[i];
            if (ins.Dest < 0) continue;

            if (ins.Op is IrOp.ConstI32 or IrOp.ConstI64 or IrOp.ConstF64)
            {
                valIsConst[ins.Dest] = true;
                valConstImm[ins.Dest] = ins.Imm;
            }
            else
            {
                valLocalIdx[ins.Dest] = w.DeclareLocal(ToWasmType(fn.ValueTypes[ins.Dest]));
            }
        }

        // Scratch locals (declared lazily only when needed)
        int pcLocal = hasBackwardEdge ? w.DeclareLocal(WasmValType.I32) : -1;
        int tmpI32A = -1, tmpI32B = -1, tmpI32C = -1;
        int tmpI64A = -1, tmpI64B = -1;
        int tmpF64A = -1, tmpF64B = -1;

        int GetTmpI32A() => tmpI32A >= 0 ? tmpI32A : (tmpI32A = w.DeclareLocal(WasmValType.I32));
        int GetTmpI32B() => tmpI32B >= 0 ? tmpI32B : (tmpI32B = w.DeclareLocal(WasmValType.I32));
        int GetTmpI32C() => tmpI32C >= 0 ? tmpI32C : (tmpI32C = w.DeclareLocal(WasmValType.I32));
        int GetTmpI64A() => tmpI64A >= 0 ? tmpI64A : (tmpI64A = w.DeclareLocal(WasmValType.I64));
        int GetTmpI64B() => tmpI64B >= 0 ? tmpI64B : (tmpI64B = w.DeclareLocal(WasmValType.I64));
        int GetTmpF64A() => tmpF64A >= 0 ? tmpF64A : (tmpF64A = w.DeclareLocal(WasmValType.F64));
        int GetTmpF64B() => tmpF64B >= 0 ? tmpF64B : (tmpF64B = w.DeclareLocal(WasmValType.F64));

        // --- Helpers ---
        void EmitGetVal(int v)
        {
            if (valIsConst[v])
            {
                switch (fn.ValueTypes[v])
                {
                    case IrType.I32: w.I32Const((int)valConstImm[v]); break;
                    case IrType.I64: w.I64Const(valConstImm[v]); break;
                    case IrType.F64: w.F64ConstBits(valConstImm[v]); break;
                    default: throw new InvalidOperationException();
                }
            }
            else
            {
                w.LocalGet(valLocalIdx[v]);
            }
        }

        void EmitGetValAsI64(int v)
        {
            EmitGetVal(v);
            switch (fn.ValueTypes[v])
            {
                case IrType.I32: w.I64ExtendI32S(); break;
                case IrType.I64: break;
                case IrType.F64: w.I64ReinterpretF64(); break;
                default: throw new InvalidOperationException();
            }
        }

        void EmitSetDest(int dest)
        {
            if (dest >= 0 && !valIsConst[dest])
                w.LocalSet(valLocalIdx[dest]);
            else
                w.Drop();
        }

        void EmitDecRecursionDepth()
        {
            if (!needsRecursionGuard) return;
            w.LocalGet(paramCtx);
            w.LocalGet(paramCtx);
            w.I32Load(CtxOffsetRecursionDepth);
            w.I32Const(1);
            w.I32Sub();
            w.I32Store(CtxOffsetRecursionDepth);
        }

        void EmitTrapAndReturn(TrapKind kind)
        {
            w.LocalGet(paramCtx);
            w.I32Const((int)kind);
            w.I32Store(CtxOffsetTrapCode);
            EmitDecRecursionDepth();
            w.I64Const(0);
            w.Return();
        }

        void EmitCheckTrapAfterHelperCall()
        {
            w.LocalGet(paramCtx);
            w.I32Load(CtxOffsetTrapCode);
            w.If();
            EmitDecRecursionDepth();
            w.I64Const(0);
            w.Return();
            w.End();
        }

        // Validates buffer access and leaves effective wasm32 address (i32) in destAddrLocal.
        void EmitCheckedBufferAddress(int bufId, int offsetValId, int width, bool isWrite, int destAddrLocal)
        {
            int offLoc = GetTmpI32A();
            int descLoc = GetTmpI32B();

            EmitGetVal(offsetValId);
            w.LocalSet(offLoc);

            // (uint)bufId >= (uint)ctx->BufferCount -> InvalidBufferId
            w.I32Const(bufId);
            w.LocalGet(paramCtx);
            w.I32Load(CtxOffsetBufferCount);
            w.I32GeU();
            w.If();
            EmitTrapAndReturn(TrapKind.InvalidBufferId);
            w.End();

            // desc = ctx->Buffers + bufId * 12
            w.LocalGet(paramCtx);
            w.I32Load(CtxOffsetBuffers);
            if (bufId != 0)
            {
                w.I32Const(bufId * BufDescSize);
                w.I32Add();
            }
            w.LocalSet(descLoc);

            if (isWrite)
            {
                w.LocalGet(descLoc);
                w.I32Load(BufOffsetFlags);
                w.I32Const((int)BufferFlags.Writable);
                w.I32And();
                w.I32Eqz();
                w.If();
                EmitTrapAndReturn(TrapKind.ReadOnlyBuffer);
                w.End();
            }

            // off < 0 || (i64)off + width > (i64)desc.ByteLength -> BufferOutOfBounds
            w.LocalGet(offLoc);
            w.I32Const(0);
            w.I32LtS();
            w.LocalGet(offLoc);
            w.I64ExtendI32S();
            w.I64Const(width);
            w.I64Add();
            w.LocalGet(descLoc);
            w.I32Load(BufOffsetByteLength);
            w.I64ExtendI32S();
            w.I64GtS();
            w.I32Or();
            w.If();
            EmitTrapAndReturn(TrapKind.BufferOutOfBounds);
            w.End();

            // addr = desc.Ptr + off
            w.LocalGet(descLoc);
            w.I32Load(BufOffsetPtr);
            w.LocalGet(offLoc);
            w.I32Add();
            w.LocalSet(destAddrLocal);
        }

        // Validates const data access and leaves effective wasm32 address (i32) in destAddrLocal.
        void EmitCheckedDataAddress(int dataId, int offsetValId, int width, int destAddrLocal)
        {
            int offLoc = GetTmpI32A();
            int descLoc = GetTmpI32B();

            EmitGetVal(offsetValId);
            w.LocalSet(offLoc);

            // (uint)dataId >= (uint)ctx->DataCount -> DataOutOfBounds
            w.I32Const(dataId);
            w.LocalGet(paramCtx);
            w.I32Load(CtxOffsetDataCount);
            w.I32GeU();
            w.If();
            EmitTrapAndReturn(TrapKind.DataOutOfBounds);
            w.End();

            // desc = ctx->Data + dataId * 12
            w.LocalGet(paramCtx);
            w.I32Load(CtxOffsetData);
            if (dataId != 0)
            {
                w.I32Const(dataId * DataDescSize);
                w.I32Add();
            }
            w.LocalSet(descLoc);

            // off < 0 || (i64)off + width > (i64)desc.ByteLength -> DataOutOfBounds
            w.LocalGet(offLoc);
            w.I32Const(0);
            w.I32LtS();
            w.LocalGet(offLoc);
            w.I64ExtendI32S();
            w.I64Const(width);
            w.I64Add();
            w.LocalGet(descLoc);
            w.I32Load(DataOffsetByteLength);
            w.I64ExtendI32S();
            w.I64GtS();
            w.I32Or();
            w.If();
            EmitTrapAndReturn(TrapKind.DataOutOfBounds);
            w.End();

            w.LocalGet(descLoc);
            w.I32Load(DataOffsetPtr);
            w.LocalGet(offLoc);
            w.I32Add();
            w.LocalSet(destAddrLocal);
        }

        // --- Prologue: Recursion guard ---
        if (needsRecursionGuard)
        {
            w.LocalGet(paramCtx);
            w.I32Load(CtxOffsetRecursionDepth);
            w.LocalGet(paramCtx);
            w.I32Load(CtxOffsetMaxRecursionDepth);
            w.I32GeS();
            w.If();
            w.LocalGet(paramCtx);
            w.I32Const((int)TrapKind.StackOverflow);
            w.I32Store(CtxOffsetTrapCode);
            w.I64Const(0);
            w.Return();
            w.End();

            w.LocalGet(paramCtx);
            w.LocalGet(paramCtx);
            w.I32Load(CtxOffsetRecursionDepth);
            w.I32Const(1);
            w.I32Add();
            w.I32Store(CtxOffsetRecursionDepth);
        }

        // --- Control-Flow Framing ---
        // Note: Wasm locals are automatically zero-initialized by the WebAssembly spec!
        if (hasBackwardEdge)
        {
            // Loop-dispatch frame with direct forward br/br_if and backward pc dispatch:
            //   loop $dispatch
            //     block $B_{N-1} ... block $B_0
            //       local.get $pc; br_table 0 1 ... N-1 (N-1)
            //     end ;; B_0 code ...
            //   end ;; end of $dispatch
            w.Loop();
            for (int b = 0; b < blockCount; b++)
                w.Block();
            w.LocalGet(pcLocal);
            var dispatchTargets = new uint[blockCount];
            for (uint b = 0; b < (uint)blockCount; b++)
                dispatchTargets[b] = b;
            w.BrTable(dispatchTargets, (uint)(blockCount - 1));
            w.End(); // closes $B_0 -> enters Block 0 code
        }
        else if (blockCount > 1)
        {
            // Forward-only DAG: open (blockCount - 1) nested blocks ($B_{N-1} .. $B_1).
            // Inside Block k, forward target t > k is simply `br (t - k - 1)`.
            for (int b = 1; b < blockCount; b++)
                w.Block();
        }

        int currentBlock = 0;

        void EmitJumpToBlock(int targetBlock)
        {
            if (targetBlock > currentBlock)
            {
                w.Br((uint)(targetBlock - currentBlock - 1));
            }
            else
            {
                // Backward or self-edge -> set $pc and branch to $dispatch loop
                uint dispatchDepth = (uint)(blockCount - 1 - currentBlock);
                w.I32Const(targetBlock);
                w.LocalSet(pcLocal);
                w.Br(dispatchDepth);
            }
        }

        void EmitCondBranchToBlock(int condValId, bool branchIfTrue, int targetBlock)
        {
            EmitGetVal(condValId);
            if (!branchIfTrue) w.I32Eqz();

            if (targetBlock > currentBlock)
            {
                w.BrIf((uint)(targetBlock - currentBlock - 1));
            }
            else
            {
                // Inside `if`, depth to $dispatch increases by 1
                uint dispatchDepth = (uint)(blockCount - currentBlock);
                w.If();
                w.I32Const(targetBlock);
                w.LocalSet(pcLocal);
                w.Br(dispatchDepth);
                w.End();
            }
        }

        // --- Emit IR Instructions ---
        for (int i = 0; i < instrs.Length; i++)
        {
            ref readonly var ins = ref instrs[i];
            switch (ins.Op)
            {
                case IrOp.Nop:
                case IrOp.ConstI32:
                case IrOp.ConstI64:
                case IrOp.ConstF64:
                    break;

                case IrOp.Label:
                    // Close the block whose end marks this label's entry point
                    w.End();
                    currentBlock = labelToBlock[ins.Src0];
                    break;

                case IrOp.Arg:
                {
                    if (isDirectF64)
                    {
                        w.LocalGet(ins.Src0); // f64 param 0..3
                        EmitSetDest(ins.Dest);
                    }
                    else
                    {
                        w.LocalGet(1 + ins.Src0); // i64 param 1..4 (param 0 is ctx)
                        switch (ins.ResultType)
                        {
                            case IrType.I32: w.I32WrapI64(); break;
                            case IrType.I64: break;
                            case IrType.F64: w.F64ReinterpretI64(); break;
                            default: throw new InvalidOperationException();
                        }
                        EmitSetDest(ins.Dest);
                    }
                    break;
                }

                case IrOp.LoadLocal:
                    w.LocalGet(irLocalIdx[ins.Src0]);
                    EmitSetDest(ins.Dest);
                    break;

                case IrOp.StoreLocal:
                    EmitGetVal(ins.Src1);
                    w.LocalSet(irLocalIdx[ins.Src0]);
                    break;

                // --- I32 ALU ---
                case IrOp.AddI32: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I32Add(); EmitSetDest(ins.Dest); break;
                case IrOp.SubI32: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I32Sub(); EmitSetDest(ins.Dest); break;
                case IrOp.MulI32: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I32Mul(); EmitSetDest(ins.Dest); break;
                case IrOp.NegI32: w.I32Const(0); EmitGetVal(ins.Src0); w.I32Sub(); EmitSetDest(ins.Dest); break;
                case IrOp.AndI32: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I32And(); EmitSetDest(ins.Dest); break;
                case IrOp.OrI32:  EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I32Or();  EmitSetDest(ins.Dest); break;
                case IrOp.XorI32: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I32Xor(); EmitSetDest(ins.Dest); break;
                case IrOp.ShlI32: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I32Shl(); EmitSetDest(ins.Dest); break;
                case IrOp.ShrSI32: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I32ShrS(); EmitSetDest(ins.Dest); break;
                case IrOp.ShrUI32: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I32ShrU(); EmitSetDest(ins.Dest); break;

                case IrOp.DivSI32:
                case IrOp.RemSI32:
                {
                    int a = GetTmpI32A();
                    int b = GetTmpI32B();
                    EmitGetVal(ins.Src0); w.LocalSet(a);
                    EmitGetVal(ins.Src1); w.LocalSet(b);

                    w.LocalGet(b); w.I32Eqz();
                    w.If(); EmitTrapAndReturn(TrapKind.DivideByZero); w.End();

                    w.LocalGet(a); w.I32Const(int.MinValue); w.I32Eq();
                    w.LocalGet(b); w.I32Const(-1); w.I32Eq();
                    w.I32And();
                    w.If(); EmitTrapAndReturn(TrapKind.IntegerOverflow); w.End();

                    w.LocalGet(a); w.LocalGet(b);
                    if (ins.Op == IrOp.DivSI32) w.I32DivS(); else w.I32RemS();
                    EmitSetDest(ins.Dest);
                    break;
                }

                // --- I64 ALU ---
                case IrOp.AddI64: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I64Add(); EmitSetDest(ins.Dest); break;
                case IrOp.SubI64: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I64Sub(); EmitSetDest(ins.Dest); break;
                case IrOp.MulI64: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I64Mul(); EmitSetDest(ins.Dest); break;
                case IrOp.NegI64: w.I64Const(0); EmitGetVal(ins.Src0); w.I64Sub(); EmitSetDest(ins.Dest); break;
                case IrOp.AndI64: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I64And(); EmitSetDest(ins.Dest); break;
                case IrOp.OrI64:  EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I64Or();  EmitSetDest(ins.Dest); break;
                case IrOp.XorI64: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I64Xor(); EmitSetDest(ins.Dest); break;
                case IrOp.ShlI64: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I64Shl(); EmitSetDest(ins.Dest); break;
                case IrOp.ShrSI64: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I64ShrS(); EmitSetDest(ins.Dest); break;
                case IrOp.ShrUI64: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I64ShrU(); EmitSetDest(ins.Dest); break;

                case IrOp.DivSI64:
                case IrOp.RemSI64:
                {
                    int a = GetTmpI64A();
                    int b = GetTmpI64B();
                    EmitGetVal(ins.Src0); w.LocalSet(a);
                    EmitGetVal(ins.Src1); w.LocalSet(b);

                    w.LocalGet(b); w.I64Eqz();
                    w.If(); EmitTrapAndReturn(TrapKind.DivideByZero); w.End();

                    w.LocalGet(a); w.I64Const(long.MinValue); w.I64Eq();
                    w.LocalGet(b); w.I64Const(-1); w.I64Eq();
                    w.I32And();
                    w.If(); EmitTrapAndReturn(TrapKind.IntegerOverflow); w.End();

                    w.LocalGet(a); w.LocalGet(b);
                    if (ins.Op == IrOp.DivSI64) w.I64DivS(); else w.I64RemS();
                    EmitSetDest(ins.Dest);
                    break;
                }

                // --- F64 ALU & Math ---
                case IrOp.AddF64: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.F64Add(); EmitSetDest(ins.Dest); break;
                case IrOp.SubF64: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.F64Sub(); EmitSetDest(ins.Dest); break;
                case IrOp.MulF64: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.F64Mul(); EmitSetDest(ins.Dest); break;
                case IrOp.DivF64: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.F64Div(); EmitSetDest(ins.Dest); break;
                case IrOp.NegF64: EmitGetVal(ins.Src0); w.F64Neg(); EmitSetDest(ins.Dest); break;
                case IrOp.SqrtF64: EmitGetVal(ins.Src0); w.F64Sqrt(); EmitSetDest(ins.Dest); break;
                case IrOp.AbsF64: EmitGetVal(ins.Src0); w.F64Abs(); EmitSetDest(ins.Dest); break;
                case IrOp.FloorF64: EmitGetVal(ins.Src0); w.F64Floor(); EmitSetDest(ins.Dest); break;
                case IrOp.CeilF64: EmitGetVal(ins.Src0); w.F64Ceil(); EmitSetDest(ins.Dest); break;

                case IrOp.MinF64:
                {
                    // Exact parity with IrInterpreter / x64 minsd: a < b ? a : b
                    int a = GetTmpF64A(), b = GetTmpF64B();
                    EmitGetVal(ins.Src0); w.LocalTee(a);
                    EmitGetVal(ins.Src1); w.LocalTee(b);
                    w.LocalGet(a); w.LocalGet(b); w.F64Lt();
                    w.Select();
                    EmitSetDest(ins.Dest);
                    break;
                }
                case IrOp.MaxF64:
                {
                    // Exact parity with IrInterpreter / x64 maxsd: a > b ? a : b
                    int a = GetTmpF64A(), b = GetTmpF64B();
                    EmitGetVal(ins.Src0); w.LocalTee(a);
                    EmitGetVal(ins.Src1); w.LocalTee(b);
                    w.LocalGet(a); w.LocalGet(b); w.F64Gt();
                    w.Select();
                    EmitSetDest(ins.Dest);
                    break;
                }

                // --- Transcendentals (JS Math.* imports) ---
                case IrOp.SinF64: case IrOp.CosF64: case IrOp.TanF64:
                case IrOp.AsinF64: case IrOp.AcosF64: case IrOp.AtanF64:
                case IrOp.SinhF64: case IrOp.CoshF64: case IrOp.TanhF64:
                case IrOp.ExpF64: case IrOp.LogF64: case IrOp.Log10F64: case IrOp.Log2F64:
                    EmitGetVal(ins.Src0);
                    w.Call(helpers.MathImports[ins.Op]);
                    EmitSetDest(ins.Dest);
                    break;

                case IrOp.PowF64:
                case IrOp.Atan2F64:
                    EmitGetVal(ins.Src0);
                    EmitGetVal(ins.Src1);
                    w.Call(helpers.MathImports[ins.Op]);
                    EmitSetDest(ins.Dest);
                    break;

                // --- Conversions & Bitcasts ---
                case IrOp.I32ToI64: EmitGetVal(ins.Src0); w.I64ExtendI32S(); EmitSetDest(ins.Dest); break;
                case IrOp.I32ToI64U: EmitGetVal(ins.Src0); w.I64ExtendI32U(); EmitSetDest(ins.Dest); break;
                case IrOp.I64ToI32: EmitGetVal(ins.Src0); w.I32WrapI64(); EmitSetDest(ins.Dest); break;
                case IrOp.I32ToF64: EmitGetVal(ins.Src0); w.F64ConvertI32S(); EmitSetDest(ins.Dest); break;
                case IrOp.I64ToF64: EmitGetVal(ins.Src0); w.F64ConvertI64S(); EmitSetDest(ins.Dest); break;
                case IrOp.F64ToI32: EmitGetVal(ins.Src0); w.I32TruncSatF64S(); EmitSetDest(ins.Dest); break;
                case IrOp.F64ToI64: EmitGetVal(ins.Src0); w.I64TruncSatF64S(); EmitSetDest(ins.Dest); break;
                case IrOp.BitCastI64ToF64: EmitGetVal(ins.Src0); w.F64ReinterpretI64(); EmitSetDest(ins.Dest); break;
                case IrOp.BitCastF64ToI64: EmitGetVal(ins.Src0); w.I64ReinterpretF64(); EmitSetDest(ins.Dest); break;

                // --- Comparisons ---
                case IrOp.EqI32: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I32Eq(); EmitSetDest(ins.Dest); break;
                case IrOp.NeI32: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I32Ne(); EmitSetDest(ins.Dest); break;
                case IrOp.LtSI32: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I32LtS(); EmitSetDest(ins.Dest); break;
                case IrOp.LeSI32: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I32LeS(); EmitSetDest(ins.Dest); break;
                case IrOp.GtSI32: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I32GtS(); EmitSetDest(ins.Dest); break;
                case IrOp.GeSI32: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I32GeS(); EmitSetDest(ins.Dest); break;
                case IrOp.LtUI32: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I32LtU(); EmitSetDest(ins.Dest); break;
                case IrOp.GtUI32: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I32GtU(); EmitSetDest(ins.Dest); break;

                case IrOp.EqI64: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I64Eq(); EmitSetDest(ins.Dest); break;
                case IrOp.NeI64: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I64Ne(); EmitSetDest(ins.Dest); break;
                case IrOp.LtSI64: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I64LtS(); EmitSetDest(ins.Dest); break;
                case IrOp.LeSI64: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I64LeS(); EmitSetDest(ins.Dest); break;
                case IrOp.GtSI64: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I64GtS(); EmitSetDest(ins.Dest); break;
                case IrOp.GeSI64: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I64GeS(); EmitSetDest(ins.Dest); break;

                case IrOp.EqF64: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.F64Eq(); EmitSetDest(ins.Dest); break;
                case IrOp.NeF64: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.F64Ne(); EmitSetDest(ins.Dest); break;
                case IrOp.LtF64: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.F64Lt(); EmitSetDest(ins.Dest); break;
                case IrOp.LeF64: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.F64Le(); EmitSetDest(ins.Dest); break;
                case IrOp.GtF64: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.F64Gt(); EmitSetDest(ins.Dest); break;
                case IrOp.GeF64: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.F64Ge(); EmitSetDest(ins.Dest); break;

                // --- Bounds-Checked Buffers ---
                case IrOp.BufLen:
                {
                    w.I32Const(ins.Aux);
                    w.LocalGet(paramCtx);
                    w.I32Load(CtxOffsetBufferCount);
                    w.I32GeU();
                    w.If(); EmitTrapAndReturn(TrapKind.InvalidBufferId); w.End();

                    w.LocalGet(paramCtx);
                    w.I32Load(CtxOffsetBuffers);
                    w.I32Load((uint)(ins.Aux * BufDescSize) + BufOffsetByteLength);
                    EmitSetDest(ins.Dest);
                    break;
                }
                case IrOp.BufLoadU8:
                {
                    int addr = GetTmpI32C();
                    EmitCheckedBufferAddress(ins.Aux, ins.Src0, 1, false, addr);
                    w.LocalGet(addr); w.I32Load8U(); EmitSetDest(ins.Dest);
                    break;
                }
                case IrOp.BufLoadU16:
                {
                    int addr = GetTmpI32C();
                    EmitCheckedBufferAddress(ins.Aux, ins.Src0, 2, false, addr);
                    w.LocalGet(addr); w.I32Load16U(); EmitSetDest(ins.Dest);
                    break;
                }
                case IrOp.BufLoadI32:
                {
                    int addr = GetTmpI32C();
                    EmitCheckedBufferAddress(ins.Aux, ins.Src0, 4, false, addr);
                    w.LocalGet(addr); w.I32Load(); EmitSetDest(ins.Dest);
                    break;
                }
                case IrOp.BufLoadI64:
                {
                    int addr = GetTmpI32C();
                    EmitCheckedBufferAddress(ins.Aux, ins.Src0, 8, false, addr);
                    w.LocalGet(addr); w.I64Load(); EmitSetDest(ins.Dest);
                    break;
                }
                case IrOp.BufLoadF64:
                {
                    int addr = GetTmpI32C();
                    EmitCheckedBufferAddress(ins.Aux, ins.Src0, 8, false, addr);
                    w.LocalGet(addr); w.F64Load(); EmitSetDest(ins.Dest);
                    break;
                }
                case IrOp.BufStoreU8:
                {
                    int addr = GetTmpI32C();
                    EmitCheckedBufferAddress(ins.Aux, ins.Src0, 1, true, addr);
                    w.LocalGet(addr); EmitGetVal(ins.Src1); w.I32Store8();
                    break;
                }
                case IrOp.BufStoreU16:
                {
                    int addr = GetTmpI32C();
                    EmitCheckedBufferAddress(ins.Aux, ins.Src0, 2, true, addr);
                    w.LocalGet(addr); EmitGetVal(ins.Src1); w.I32Store16();
                    break;
                }
                case IrOp.BufStoreI32:
                {
                    int addr = GetTmpI32C();
                    EmitCheckedBufferAddress(ins.Aux, ins.Src0, 4, true, addr);
                    w.LocalGet(addr); EmitGetVal(ins.Src1); w.I32Store();
                    break;
                }
                case IrOp.BufStoreI64:
                {
                    int addr = GetTmpI32C();
                    EmitCheckedBufferAddress(ins.Aux, ins.Src0, 8, true, addr);
                    w.LocalGet(addr); EmitGetVal(ins.Src1); w.I64Store();
                    break;
                }
                case IrOp.BufStoreF64:
                {
                    int addr = GetTmpI32C();
                    EmitCheckedBufferAddress(ins.Aux, ins.Src0, 8, true, addr);
                    w.LocalGet(addr); EmitGetVal(ins.Src1); w.F64Store();
                    break;
                }

                // --- Hoisted Buffer Windows (verified once; zero bounds checks on WindowLoad/WindowStore!) ---
                case IrOp.CheckBufWindow:
                {
                    int addr = GetTmpI32C();
                    EmitCheckedBufferAddress(ins.Aux, ins.Src0, (int)ins.Imm, ins.Src1 != 0, addr);
                    w.LocalGet(addr);
                    EmitSetDest(ins.Dest);
                    break;
                }
                case IrOp.WindowLoadU8:  EmitGetVal(ins.Src0); w.I32Load8U((uint)ins.Imm);  EmitSetDest(ins.Dest); break;
                case IrOp.WindowLoadU16: EmitGetVal(ins.Src0); w.I32Load16U((uint)ins.Imm); EmitSetDest(ins.Dest); break;
                case IrOp.WindowLoadI32: EmitGetVal(ins.Src0); w.I32Load((uint)ins.Imm);    EmitSetDest(ins.Dest); break;
                case IrOp.WindowLoadI64: EmitGetVal(ins.Src0); w.I64Load((uint)ins.Imm);    EmitSetDest(ins.Dest); break;
                case IrOp.WindowLoadF64: EmitGetVal(ins.Src0); w.F64Load((uint)ins.Imm);    EmitSetDest(ins.Dest); break;
                case IrOp.WindowStoreU8:  EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I32Store8((uint)ins.Imm);  break;
                case IrOp.WindowStoreU16: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I32Store16((uint)ins.Imm); break;
                case IrOp.WindowStoreI32: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I32Store((uint)ins.Imm);   break;
                case IrOp.WindowStoreI64: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.I64Store((uint)ins.Imm);   break;
                case IrOp.WindowStoreF64: EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); w.F64Store((uint)ins.Imm);   break;

                // --- Read-Only Constant Data ---
                case IrOp.DataLen:
                {
                    w.I32Const(ins.Aux);
                    w.LocalGet(paramCtx);
                    w.I32Load(CtxOffsetDataCount);
                    w.I32GeU();
                    w.If(); EmitTrapAndReturn(TrapKind.DataOutOfBounds); w.End();

                    w.LocalGet(paramCtx);
                    w.I32Load(CtxOffsetData);
                    w.I32Load((uint)(ins.Aux * DataDescSize) + DataOffsetByteLength);
                    EmitSetDest(ins.Dest);
                    break;
                }
                case IrOp.DataLoadU8:
                {
                    int addr = GetTmpI32C();
                    EmitCheckedDataAddress(ins.Aux, ins.Src0, 1, addr);
                    w.LocalGet(addr); w.I32Load8U(); EmitSetDest(ins.Dest);
                    break;
                }
                case IrOp.DataLoadU16:
                {
                    int addr = GetTmpI32C();
                    EmitCheckedDataAddress(ins.Aux, ins.Src0, 2, addr);
                    w.LocalGet(addr); w.I32Load16U(); EmitSetDest(ins.Dest);
                    break;
                }
                case IrOp.DataLoadI64:
                {
                    int addr = GetTmpI32C();
                    EmitCheckedDataAddress(ins.Aux, ins.Src0, 8, addr);
                    w.LocalGet(addr); w.I64Load(); EmitSetDest(ins.Dest);
                    break;
                }

                // --- High-Level Bulk Copy & Scan Intrinsics (pure Wasm internal functions!) ---
                case IrOp.CopyDataToBuf:
                {
                    int bufId = (int)(ins.Imm & 0xFFFFFFFF);
                    int dataId = (int)((ulong)ins.Imm >> 32);
                    w.LocalGet(paramCtx);
                    w.I32Const(bufId);
                    w.I32Const(dataId);
                    EmitGetVal(ins.Src0);
                    EmitGetVal(ins.Src1);
                    EmitGetVal(ins.Src2);
                    w.Call(helpers.CopyData);
                    EmitCheckTrapAfterHelperCall();
                    break;
                }
                case IrOp.MatchBytes:
                {
                    int bufId = (int)(ins.Imm & 0xFFFFFFFF);
                    int dataId = (int)((ulong)ins.Imm >> 32);
                    w.LocalGet(paramCtx);
                    w.I32Const(bufId);
                    w.I32Const(dataId);
                    EmitGetVal(ins.Src0);
                    EmitGetVal(ins.Src1);
                    EmitGetVal(ins.Src2);
                    w.Call(helpers.MatchBytes);
                    EmitSetDest(ins.Dest);
                    EmitCheckTrapAfterHelperCall();
                    break;
                }
                case IrOp.FindCharU16:
                    w.LocalGet(paramCtx); w.I32Const(ins.Aux); EmitGetVal(ins.Src0); EmitGetVal(ins.Src1);
                    w.Call(helpers.FindCharU16); EmitSetDest(ins.Dest); EmitCheckTrapAfterHelperCall();
                    break;
                case IrOp.FindCharRangeU16:
                    w.LocalGet(paramCtx); w.I32Const(ins.Aux); EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); EmitGetVal(ins.Src2);
                    w.Call(helpers.FindCharRangeU16); EmitSetDest(ins.Dest); EmitCheckTrapAfterHelperCall();
                    break;
                case IrOp.FindCharBitmapU16:
                    w.LocalGet(paramCtx); w.I32Const(ins.Aux); EmitGetVal(ins.Src0); w.I32Const((int)ins.Imm);
                    w.Call(helpers.FindCharBitmapU16); EmitSetDest(ins.Dest); EmitCheckTrapAfterHelperCall();
                    break;
                case IrOp.SkipCharRangeU16:
                    w.LocalGet(paramCtx); w.I32Const(ins.Aux); EmitGetVal(ins.Src0); EmitGetVal(ins.Src1); EmitGetVal(ins.Src2);
                    w.Call(helpers.SkipCharRangeU16); EmitSetDest(ins.Dest); EmitCheckTrapAfterHelperCall();
                    break;
                case IrOp.SkipCharBitmapU16:
                    w.LocalGet(paramCtx); w.I32Const(ins.Aux); EmitGetVal(ins.Src0); w.I32Const((int)ins.Imm);
                    w.Call(helpers.SkipCharBitmapU16); EmitSetDest(ins.Dest); EmitCheckTrapAfterHelperCall();
                    break;
                case IrOp.FindByteU8:
                    w.LocalGet(paramCtx); w.I32Const(ins.Aux); EmitGetVal(ins.Src0); EmitGetVal(ins.Src1);
                    w.Call(helpers.FindByteU8); EmitSetDest(ins.Dest); EmitCheckTrapAfterHelperCall();
                    break;

                // --- Control Flow ---
                case IrOp.Jump:
                    EmitJumpToBlock(labelToBlock[ins.Src0]);
                    break;

                case IrOp.BranchIfTrue:
                    EmitCondBranchToBlock(ins.Src0, branchIfTrue: true, labelToBlock[ins.Src1]);
                    break;

                case IrOp.BranchIfFalse:
                    EmitCondBranchToBlock(ins.Src0, branchIfTrue: false, labelToBlock[ins.Src1]);
                    break;

                case IrOp.Switch:
                {
                    var tbl = fn.SwitchTables[ins.Aux];
                    int defBlock = labelToBlock[tbl.DefaultLabel];
                    bool allForward = defBlock > currentBlock;
                    if (allForward)
                    {
                        foreach (int t in tbl.TargetLabels)
                        {
                            if (labelToBlock[t] <= currentBlock) { allForward = false; break; }
                        }
                    }

                    if (allForward)
                    {
                        var depths = new uint[tbl.TargetLabels.Length];
                        for (int k = 0; k < tbl.TargetLabels.Length; k++)
                            depths[k] = (uint)(labelToBlock[tbl.TargetLabels[k]] - currentBlock - 1);
                        EmitGetVal(ins.Src0);
                        w.BrTable(depths, (uint)(defBlock - currentBlock - 1));
                    }
                    else
                    {
                        int m = tbl.TargetLabels.Length;
                        uint dispatchDepth = (uint)(blockCount - 1 - currentBlock);
                        w.Block(); // $sw_done
                        w.Block(); // $sw_def
                        for (int k = 0; k < m; k++) w.Block();
                        var caseDepths = new uint[m];
                        for (uint k = 0; k < (uint)m; k++) caseDepths[k] = k;
                        EmitGetVal(ins.Src0);
                        w.BrTable(caseDepths, (uint)m);
                        for (int k = 0; k < m; k++)
                        {
                            w.End(); // closes $sw_k
                            w.I32Const(labelToBlock[tbl.TargetLabels[k]]);
                            w.LocalSet(pcLocal);
                            w.Br((uint)(m - k)); // exits $sw_done
                        }
                        w.End(); // closes $sw_def
                        w.I32Const(defBlock);
                        w.LocalSet(pcLocal);
                        w.End(); // closes $sw_done
                        w.Br(dispatchDepth);
                    }
                    break;
                }

                case IrOp.CheckFuel:
                {
                    int fuelLoc = GetTmpI64A();
                    w.LocalGet(paramCtx);
                    w.I64Load(CtxOffsetFuel);
                    w.I64Const(ins.Imm);
                    w.I64Sub();
                    w.LocalTee(fuelLoc);
                    w.LocalGet(paramCtx);
                    w.LocalGet(fuelLoc);
                    w.I64Store(CtxOffsetFuel);
                    w.I64Const(0);
                    w.I64LeS();
                    w.If();
                    EmitTrapAndReturn(TrapKind.FuelExhausted);
                    w.End();
                    break;
                }

                case IrOp.Trap:
                    EmitTrapAndReturn((TrapKind)ins.Imm);
                    break;

                case IrOp.Return:
                {
                    if (isDirectF64)
                    {
                        EmitGetVal(ins.Src0);
                        w.Return();
                    }
                    else
                    {
                        EmitDecRecursionDepth();
                        if (ins.Src0 >= 0) EmitGetValAsI64(ins.Src0);
                        else w.I64Const(0);
                        w.Return();
                    }
                    break;
                }

                // --- Calls ---
                case IrOp.CallLocal:
                {
                    var argIds = fn.CallArgs[ins.Src0].ArgValueIds;
                    w.LocalGet(paramCtx);
                    for (int a = 0; a < 4; a++)
                    {
                        if (a < argIds.Length) EmitGetValAsI64(argIds[a]);
                        else w.I64Const(0);
                    }
                    w.Call(helpers.StdFuncIndices[ins.Aux]);

                    if (ins.Dest >= 0)
                    {
                        switch (ins.ResultType)
                        {
                            case IrType.I32: w.I32WrapI64(); break;
                            case IrType.I64: break;
                            case IrType.F64: w.F64ReinterpretI64(); break;
                        }
                        EmitSetDest(ins.Dest);
                    }
                    else
                    {
                        w.Drop();
                    }

                    EmitCheckTrapAfterHelperCall();
                    break;
                }

                case IrOp.CallHelper:
                {
                    var argIds = fn.CallArgs[ins.Src0].ArgValueIds;
                    w.LocalGet(paramCtx);
                    w.I32Const(ins.Aux);
                    w.I32Const(argIds.Length);
                    for (int a = 0; a < 4; a++)
                    {
                        if (a < argIds.Length) EmitGetValAsI64(argIds[a]);
                        else w.I64Const(0);
                    }
                    w.Call(helpers.CallHelperImport);

                    if (ins.Dest >= 0)
                    {
                        switch (ins.ResultType)
                        {
                            case IrType.I32: w.I32WrapI64(); break;
                            case IrType.I64: break;
                            case IrType.F64: w.F64ReinterpretI64(); break;
                        }
                        EmitSetDest(ins.Dest);
                    }
                    else
                    {
                        w.Drop();
                    }

                    EmitCheckTrapAfterHelperCall();
                    break;
                }

                default:
                    throw new NotSupportedException($"Opcode {ins.Op} is not supported in WasmBaselineCompiler.");
            }
        }

        if (hasBackwardEdge)
            w.End(); // closes $dispatch loop

        // IrVerifier guarantees all paths terminate cleanly; unreachable satisfies Wasm's result stack typing.
        w.Unreachable();
        return w.FinishBody();
    }

    // --- Pure Native Wasm Internal Intrinsics ---

    // (ctx:0, bufId:1, dataId:2, dstOff:3, srcOff:4, byteLen:5) -> ()
    private static byte[] EmitCopyDataHelper()
    {
        var w = new WasmFuncBodyWriter(6);
        int bufDesc = w.DeclareLocal(WasmValType.I32);
        int dataDesc = w.DeclareLocal(WasmValType.I32);

        void Trap(TrapKind k) { w.LocalGet(0); w.I32Const((int)k); w.I32Store(CtxOffsetTrapCode); w.Return(); }

        // 1. bufId >= ctx->BufferCount -> InvalidBufferId
        w.LocalGet(1); w.LocalGet(0); w.I32Load(CtxOffsetBufferCount); w.I32GeU();
        w.If(); Trap(TrapKind.InvalidBufferId); w.End();

        // 2. dataId >= ctx->DataCount -> DataOutOfBounds
        w.LocalGet(2); w.LocalGet(0); w.I32Load(CtxOffsetDataCount); w.I32GeU();
        w.If(); Trap(TrapKind.DataOutOfBounds); w.End();

        // bufDesc = ctx->Buffers + bufId * 12; dataDesc = ctx->Data + dataId * 12
        w.LocalGet(0); w.I32Load(CtxOffsetBuffers); w.LocalGet(1); w.I32Const(BufDescSize); w.I32Mul(); w.I32Add(); w.LocalSet(bufDesc);
        w.LocalGet(0); w.I32Load(CtxOffsetData); w.LocalGet(2); w.I32Const(DataDescSize); w.I32Mul(); w.I32Add(); w.LocalSet(dataDesc);

        // 3. Writable check -> ReadOnlyBuffer
        w.LocalGet(bufDesc); w.I32Load(BufOffsetFlags); w.I32Const((int)BufferFlags.Writable); w.I32And(); w.I32Eqz();
        w.If(); Trap(TrapKind.ReadOnlyBuffer); w.End();

        // 4. byteLen < 0 || dstOff < 0 || (i64)dstOff + byteLen > buf.ByteLength -> BufferOutOfBounds
        w.LocalGet(5); w.I32Const(0); w.I32LtS();
        w.LocalGet(3); w.I32Const(0); w.I32LtS(); w.I32Or();
        w.LocalGet(3); w.I64ExtendI32S(); w.LocalGet(5); w.I64ExtendI32S(); w.I64Add();
        w.LocalGet(bufDesc); w.I32Load(BufOffsetByteLength); w.I64ExtendI32S(); w.I64GtS(); w.I32Or();
        w.If(); Trap(TrapKind.BufferOutOfBounds); w.End();

        // 5. srcOff < 0 || (i64)srcOff + byteLen > data.ByteLength -> DataOutOfBounds
        w.LocalGet(4); w.I32Const(0); w.I32LtS();
        w.LocalGet(4); w.I64ExtendI32S(); w.LocalGet(5); w.I64ExtendI32S(); w.I64Add();
        w.LocalGet(dataDesc); w.I32Load(DataOffsetByteLength); w.I64ExtendI32S(); w.I64GtS(); w.I32Or();
        w.If(); Trap(TrapKind.DataOutOfBounds); w.End();

        // 6. if (byteLen == 0) return;
        w.LocalGet(5); w.I32Eqz();
        w.If(); w.Return(); w.End();

        // 7. memory.copy(buf.Ptr + dstOff, data.Ptr + srcOff, byteLen)
        w.LocalGet(bufDesc); w.I32Load(BufOffsetPtr); w.LocalGet(3); w.I32Add();
        w.LocalGet(dataDesc); w.I32Load(DataOffsetPtr); w.LocalGet(4); w.I32Add();
        w.LocalGet(5);
        w.MemoryCopy();
        return w.FinishBody();
    }

    // (ctx:0, bufId:1, dataId:2, bufOff:3, dataOff:4, byteLen:5) -> i32 (0 or 1)
    private static byte[] EmitMatchBytesHelper()
    {
        var w = new WasmFuncBodyWriter(6);
        int bufDesc = w.DeclareLocal(WasmValType.I32);
        int dataDesc = w.DeclareLocal(WasmValType.I32);
        int pA = w.DeclareLocal(WasmValType.I32);
        int pB = w.DeclareLocal(WasmValType.I32);
        int rem = w.DeclareLocal(WasmValType.I32);

        void Trap(TrapKind k) { w.LocalGet(0); w.I32Const((int)k); w.I32Store(CtxOffsetTrapCode); w.I32Const(0); w.Return(); }

        w.LocalGet(1); w.LocalGet(0); w.I32Load(CtxOffsetBufferCount); w.I32GeU();
        w.If(); Trap(TrapKind.InvalidBufferId); w.End();

        w.LocalGet(2); w.LocalGet(0); w.I32Load(CtxOffsetDataCount); w.I32GeU();
        w.If(); Trap(TrapKind.DataOutOfBounds); w.End();

        w.LocalGet(0); w.I32Load(CtxOffsetBuffers); w.LocalGet(1); w.I32Const(BufDescSize); w.I32Mul(); w.I32Add(); w.LocalSet(bufDesc);
        w.LocalGet(0); w.I32Load(CtxOffsetData); w.LocalGet(2); w.I32Const(DataDescSize); w.I32Mul(); w.I32Add(); w.LocalSet(dataDesc);

        // Non-trapping negative or buffer-length mismatch -> return 0
        w.LocalGet(5); w.I32Const(0); w.I32LtS();
        w.LocalGet(3); w.I32Const(0); w.I32LtS(); w.I32Or();
        w.LocalGet(4); w.I32Const(0); w.I32LtS(); w.I32Or();
        w.LocalGet(3); w.I64ExtendI32S(); w.LocalGet(5); w.I64ExtendI32S(); w.I64Add();
        w.LocalGet(bufDesc); w.I32Load(BufOffsetByteLength); w.I64ExtendI32S(); w.I64GtS(); w.I32Or();
        w.If(); w.I32Const(0); w.Return(); w.End();

        // Data out of bounds -> trap
        w.LocalGet(4); w.I64ExtendI32S(); w.LocalGet(5); w.I64ExtendI32S(); w.I64Add();
        w.LocalGet(dataDesc); w.I32Load(DataOffsetByteLength); w.I64ExtendI32S(); w.I64GtS();
        w.If(); Trap(TrapKind.DataOutOfBounds); w.End();

        w.LocalGet(bufDesc); w.I32Load(BufOffsetPtr); w.LocalGet(3); w.I32Add(); w.LocalSet(pA);
        w.LocalGet(dataDesc); w.I32Load(DataOffsetPtr); w.LocalGet(4); w.I32Add(); w.LocalSet(pB);
        w.LocalGet(5); w.LocalSet(rem);

        // 8-byte fast loop
        w.Block();
        w.Loop();
        w.LocalGet(rem); w.I32Const(8); w.I32LtS(); w.BrIf(1);
        w.LocalGet(pA); w.I64Load(); w.LocalGet(pB); w.I64Load(); w.I64Ne();
        w.If(); w.I32Const(0); w.Return(); w.End();
        w.LocalGet(pA); w.I32Const(8); w.I32Add(); w.LocalSet(pA);
        w.LocalGet(pB); w.I32Const(8); w.I32Add(); w.LocalSet(pB);
        w.LocalGet(rem); w.I32Const(8); w.I32Sub(); w.LocalSet(rem);
        w.Br(0);
        w.End();
        w.End();

        // 1-byte tail loop
        w.Block();
        w.Loop();
        w.LocalGet(rem); w.I32Eqz(); w.BrIf(1);
        w.LocalGet(pA); w.I32Load8U(); w.LocalGet(pB); w.I32Load8U(); w.I32Ne();
        w.If(); w.I32Const(0); w.Return(); w.End();
        w.LocalGet(pA); w.I32Const(1); w.I32Add(); w.LocalSet(pA);
        w.LocalGet(pB); w.I32Const(1); w.I32Add(); w.LocalSet(pB);
        w.LocalGet(rem); w.I32Const(1); w.I32Sub(); w.LocalSet(rem);
        w.Br(0);
        w.End();
        w.End();

        w.I32Const(1);
        return w.FinishBody();
    }

    // (ctx:0, bufId:1, startCharIdx:2, targetChar:3) -> i32 (charIdx or -1)
    private static byte[] EmitFindCharU16Helper()
    {
        var w = new WasmFuncBodyWriter(4);
        int bufDesc = w.DeclareLocal(WasmValType.I32);
        int charLen = w.DeclareLocal(WasmValType.I32);
        int ptr = w.DeclareLocal(WasmValType.I32);
        int idx = w.DeclareLocal(WasmValType.I32);
        int needle = w.DeclareLocal(WasmValType.I32);

        w.LocalGet(1); w.LocalGet(0); w.I32Load(CtxOffsetBufferCount); w.I32GeU();
        w.If(); w.LocalGet(0); w.I32Const((int)TrapKind.InvalidBufferId); w.I32Store(CtxOffsetTrapCode); w.I32Const(-1); w.Return(); w.End();

        w.LocalGet(0); w.I32Load(CtxOffsetBuffers); w.LocalGet(1); w.I32Const(BufDescSize); w.I32Mul(); w.I32Add(); w.LocalSet(bufDesc);
        w.LocalGet(bufDesc); w.I32Load(BufOffsetByteLength); w.I32Const(1); w.I32ShrS(); w.LocalSet(charLen);

        w.LocalGet(2); w.I32Const(0); w.I32LtS();
        w.LocalGet(2); w.LocalGet(charLen); w.I32GeS(); w.I32Or();
        w.If(); w.I32Const(-1); w.Return(); w.End();

        w.LocalGet(bufDesc); w.I32Load(BufOffsetPtr); w.LocalSet(ptr);
        w.LocalGet(2); w.LocalSet(idx);
        w.LocalGet(3); w.I32Const(0xFFFF); w.I32And(); w.LocalSet(needle);

        w.Block();
        w.Loop();
        w.LocalGet(idx); w.LocalGet(charLen); w.I32GeS(); w.BrIf(1);
        w.LocalGet(ptr); w.LocalGet(idx); w.I32Const(1); w.I32Shl(); w.I32Add(); w.I32Load16U();
        w.LocalGet(needle); w.I32Eq();
        w.If(); w.LocalGet(idx); w.Return(); w.End();
        w.LocalGet(idx); w.I32Const(1); w.I32Add(); w.LocalSet(idx);
        w.Br(0);
        w.End();
        w.End();

        w.I32Const(-1);
        return w.FinishBody();
    }

    // (ctx:0, bufId:1, startCharIdx:2, lo:3, hi:4) -> i32 (charIdx or -1)
    private static byte[] EmitFindCharRangeU16Helper()
    {
        var w = new WasmFuncBodyWriter(5);
        int bufDesc = w.DeclareLocal(WasmValType.I32);
        int charLen = w.DeclareLocal(WasmValType.I32);
        int ptr = w.DeclareLocal(WasmValType.I32);
        int idx = w.DeclareLocal(WasmValType.I32);
        int lo = w.DeclareLocal(WasmValType.I32);
        int span = w.DeclareLocal(WasmValType.I32);

        w.LocalGet(1); w.LocalGet(0); w.I32Load(CtxOffsetBufferCount); w.I32GeU();
        w.If(); w.LocalGet(0); w.I32Const((int)TrapKind.InvalidBufferId); w.I32Store(CtxOffsetTrapCode); w.I32Const(-1); w.Return(); w.End();

        w.LocalGet(0); w.I32Load(CtxOffsetBuffers); w.LocalGet(1); w.I32Const(BufDescSize); w.I32Mul(); w.I32Add(); w.LocalSet(bufDesc);
        w.LocalGet(bufDesc); w.I32Load(BufOffsetByteLength); w.I32Const(1); w.I32ShrS(); w.LocalSet(charLen);

        w.LocalGet(2); w.I32Const(0); w.I32LtS();
        w.LocalGet(2); w.LocalGet(charLen); w.I32GeS(); w.I32Or();
        w.If(); w.I32Const(-1); w.Return(); w.End();

        w.LocalGet(3); w.I32Const(0xFFFF); w.I32And(); w.LocalSet(lo);
        w.LocalGet(4); w.I32Const(0xFFFF); w.I32And(); w.LocalGet(lo); w.I32Sub(); w.LocalTee(span);
        w.I32Const(0); w.I32LtS();
        w.If(); w.I32Const(-1); w.Return(); w.End();

        w.LocalGet(bufDesc); w.I32Load(BufOffsetPtr); w.LocalSet(ptr);
        w.LocalGet(2); w.LocalSet(idx);

        w.Block();
        w.Loop();
        w.LocalGet(idx); w.LocalGet(charLen); w.I32GeS(); w.BrIf(1);
        w.LocalGet(ptr); w.LocalGet(idx); w.I32Const(1); w.I32Shl(); w.I32Add(); w.I32Load16U();
        w.LocalGet(lo); w.I32Sub(); w.LocalGet(span); w.I32LeU();
        w.If(); w.LocalGet(idx); w.Return(); w.End();
        w.LocalGet(idx); w.I32Const(1); w.I32Add(); w.LocalSet(idx);
        w.Br(0);
        w.End();
        w.End();

        w.I32Const(-1);
        return w.FinishBody();
    }

    // (ctx:0, bufId:1, startCharIdx:2, dataId:3) -> i32 (charIdx or -1)
    private static byte[] EmitFindCharBitmapU16Helper()
    {
        var w = new WasmFuncBodyWriter(4);
        int bufDesc = w.DeclareLocal(WasmValType.I32);
        int dataDesc = w.DeclareLocal(WasmValType.I32);
        int charLen = w.DeclareLocal(WasmValType.I32);
        int ptr = w.DeclareLocal(WasmValType.I32);
        int bmp = w.DeclareLocal(WasmValType.I32);
        int idx = w.DeclareLocal(WasmValType.I32);
        int ch = w.DeclareLocal(WasmValType.I32);

        w.LocalGet(1); w.LocalGet(0); w.I32Load(CtxOffsetBufferCount); w.I32GeU();
        w.If(); w.LocalGet(0); w.I32Const((int)TrapKind.InvalidBufferId); w.I32Store(CtxOffsetTrapCode); w.I32Const(-1); w.Return(); w.End();

        w.LocalGet(0); w.I32Load(CtxOffsetBuffers); w.LocalGet(1); w.I32Const(BufDescSize); w.I32Mul(); w.I32Add(); w.LocalSet(bufDesc);
        w.LocalGet(bufDesc); w.I32Load(BufOffsetByteLength); w.I32Const(1); w.I32ShrS(); w.LocalSet(charLen);

        w.LocalGet(2); w.I32Const(0); w.I32LtS();
        w.LocalGet(2); w.LocalGet(charLen); w.I32GeS(); w.I32Or();
        w.If(); w.I32Const(-1); w.Return(); w.End();

        w.LocalGet(3); w.LocalGet(0); w.I32Load(CtxOffsetDataCount); w.I32GeU();
        w.If(); w.LocalGet(0); w.I32Const((int)TrapKind.DataOutOfBounds); w.I32Store(CtxOffsetTrapCode); w.I32Const(-1); w.Return(); w.End();

        w.LocalGet(0); w.I32Load(CtxOffsetData); w.LocalGet(3); w.I32Const(DataDescSize); w.I32Mul(); w.I32Add(); w.LocalSet(dataDesc);
        w.LocalGet(dataDesc); w.I32Load(DataOffsetByteLength); w.I32Const(16); w.I32LtS();
        w.If(); w.LocalGet(0); w.I32Const((int)TrapKind.DataOutOfBounds); w.I32Store(CtxOffsetTrapCode); w.I32Const(-1); w.Return(); w.End();

        w.LocalGet(bufDesc); w.I32Load(BufOffsetPtr); w.LocalSet(ptr);
        w.LocalGet(dataDesc); w.I32Load(DataOffsetPtr); w.LocalSet(bmp);
        w.LocalGet(2); w.LocalSet(idx);

        w.Block();
        w.Loop();
        w.LocalGet(idx); w.LocalGet(charLen); w.I32GeS(); w.BrIf(1);
        w.LocalGet(ptr); w.LocalGet(idx); w.I32Const(1); w.I32Shl(); w.I32Add(); w.I32Load16U(); w.LocalTee(ch);
        w.I32Const(128); w.I32LtU();
        w.If();
        w.LocalGet(bmp); w.LocalGet(ch); w.I32Const(3); w.I32ShrU(); w.I32Add(); w.I32Load8U();
        w.I32Const(1); w.LocalGet(ch); w.I32Const(7); w.I32And(); w.I32Shl(); w.I32And();
        w.If(); w.LocalGet(idx); w.Return(); w.End();
        w.End();
        w.LocalGet(idx); w.I32Const(1); w.I32Add(); w.LocalSet(idx);
        w.Br(0);
        w.End();
        w.End();

        w.I32Const(-1);
        return w.FinishBody();
    }

    // (ctx:0, bufId:1, startCharIdx:2, lo:3, hi:4) -> i32 (first non-matching charIdx)
    private static byte[] EmitSkipCharRangeU16Helper()
    {
        var w = new WasmFuncBodyWriter(5);
        int bufDesc = w.DeclareLocal(WasmValType.I32);
        int charLen = w.DeclareLocal(WasmValType.I32);
        int ptr = w.DeclareLocal(WasmValType.I32);
        int idx = w.DeclareLocal(WasmValType.I32);
        int lo = w.DeclareLocal(WasmValType.I32);
        int span = w.DeclareLocal(WasmValType.I32);

        w.LocalGet(1); w.LocalGet(0); w.I32Load(CtxOffsetBufferCount); w.I32GeU();
        w.If(); w.LocalGet(0); w.I32Const((int)TrapKind.InvalidBufferId); w.I32Store(CtxOffsetTrapCode); w.I32Const(0); w.Return(); w.End();

        w.LocalGet(0); w.I32Load(CtxOffsetBuffers); w.LocalGet(1); w.I32Const(BufDescSize); w.I32Mul(); w.I32Add(); w.LocalSet(bufDesc);
        w.LocalGet(bufDesc); w.I32Load(BufOffsetByteLength); w.I32Const(1); w.I32ShrS(); w.LocalSet(charLen);

        w.LocalGet(2); w.I32Const(0); w.I32LtS();
        w.If(); w.I32Const(0); w.Return(); w.End();
        w.LocalGet(2); w.LocalGet(charLen); w.I32GeS();
        w.If(); w.LocalGet(2); w.Return(); w.End();

        w.LocalGet(3); w.I32Const(0xFFFF); w.I32And(); w.LocalSet(lo);
        w.LocalGet(4); w.I32Const(0xFFFF); w.I32And(); w.LocalGet(lo); w.I32Sub(); w.LocalTee(span);
        w.I32Const(0); w.I32LtS();
        w.If(); w.LocalGet(2); w.Return(); w.End();

        w.LocalGet(bufDesc); w.I32Load(BufOffsetPtr); w.LocalSet(ptr);
        w.LocalGet(2); w.LocalSet(idx);

        w.Block();
        w.Loop();
        w.LocalGet(idx); w.LocalGet(charLen); w.I32GeS(); w.BrIf(1);
        w.LocalGet(ptr); w.LocalGet(idx); w.I32Const(1); w.I32Shl(); w.I32Add(); w.I32Load16U();
        w.LocalGet(lo); w.I32Sub(); w.LocalGet(span); w.I32GtU(); w.BrIf(1);
        w.LocalGet(idx); w.I32Const(1); w.I32Add(); w.LocalSet(idx);
        w.Br(0);
        w.End();
        w.End();

        w.LocalGet(idx);
        return w.FinishBody();
    }

    // (ctx:0, bufId:1, startCharIdx:2, dataId:3) -> i32 (first non-matching charIdx)
    private static byte[] EmitSkipCharBitmapU16Helper()
    {
        var w = new WasmFuncBodyWriter(4);
        int bufDesc = w.DeclareLocal(WasmValType.I32);
        int dataDesc = w.DeclareLocal(WasmValType.I32);
        int charLen = w.DeclareLocal(WasmValType.I32);
        int ptr = w.DeclareLocal(WasmValType.I32);
        int bmp = w.DeclareLocal(WasmValType.I32);
        int idx = w.DeclareLocal(WasmValType.I32);
        int ch = w.DeclareLocal(WasmValType.I32);

        w.LocalGet(1); w.LocalGet(0); w.I32Load(CtxOffsetBufferCount); w.I32GeU();
        w.If(); w.LocalGet(0); w.I32Const((int)TrapKind.InvalidBufferId); w.I32Store(CtxOffsetTrapCode); w.I32Const(0); w.Return(); w.End();

        w.LocalGet(0); w.I32Load(CtxOffsetBuffers); w.LocalGet(1); w.I32Const(BufDescSize); w.I32Mul(); w.I32Add(); w.LocalSet(bufDesc);
        w.LocalGet(bufDesc); w.I32Load(BufOffsetByteLength); w.I32Const(1); w.I32ShrS(); w.LocalSet(charLen);

        w.LocalGet(2); w.I32Const(0); w.I32LtS();
        w.If(); w.I32Const(0); w.Return(); w.End();
        w.LocalGet(2); w.LocalGet(charLen); w.I32GeS();
        w.If(); w.LocalGet(2); w.Return(); w.End();

        w.LocalGet(3); w.LocalGet(0); w.I32Load(CtxOffsetDataCount); w.I32GeU();
        w.If(); w.LocalGet(0); w.I32Const((int)TrapKind.DataOutOfBounds); w.I32Store(CtxOffsetTrapCode); w.LocalGet(2); w.Return(); w.End();

        w.LocalGet(0); w.I32Load(CtxOffsetData); w.LocalGet(3); w.I32Const(DataDescSize); w.I32Mul(); w.I32Add(); w.LocalSet(dataDesc);
        w.LocalGet(dataDesc); w.I32Load(DataOffsetByteLength); w.I32Const(16); w.I32LtS();
        w.If(); w.LocalGet(0); w.I32Const((int)TrapKind.DataOutOfBounds); w.I32Store(CtxOffsetTrapCode); w.LocalGet(2); w.Return(); w.End();

        w.LocalGet(bufDesc); w.I32Load(BufOffsetPtr); w.LocalSet(ptr);
        w.LocalGet(dataDesc); w.I32Load(DataOffsetPtr); w.LocalSet(bmp);
        w.LocalGet(2); w.LocalSet(idx);

        w.Block();
        w.Loop();
        w.LocalGet(idx); w.LocalGet(charLen); w.I32GeS(); w.BrIf(1);
        w.LocalGet(ptr); w.LocalGet(idx); w.I32Const(1); w.I32Shl(); w.I32Add(); w.I32Load16U(); w.LocalTee(ch);
        w.I32Const(128); w.I32GeU(); w.BrIf(1);
        w.LocalGet(bmp); w.LocalGet(ch); w.I32Const(3); w.I32ShrU(); w.I32Add(); w.I32Load8U();
        w.I32Const(1); w.LocalGet(ch); w.I32Const(7); w.I32And(); w.I32Shl(); w.I32And();
        w.I32Eqz(); w.BrIf(1);
        w.LocalGet(idx); w.I32Const(1); w.I32Add(); w.LocalSet(idx);
        w.Br(0);
        w.End();
        w.End();

        w.LocalGet(idx);
        return w.FinishBody();
    }

    // (ctx:0, bufId:1, startByteIdx:2, targetByte:3) -> i32 (byteIdx or -1)
    private static byte[] EmitFindByteU8Helper()
    {
        var w = new WasmFuncBodyWriter(4);
        int bufDesc = w.DeclareLocal(WasmValType.I32);
        int byteLen = w.DeclareLocal(WasmValType.I32);
        int ptr = w.DeclareLocal(WasmValType.I32);
        int idx = w.DeclareLocal(WasmValType.I32);
        int needle = w.DeclareLocal(WasmValType.I32);

        w.LocalGet(1); w.LocalGet(0); w.I32Load(CtxOffsetBufferCount); w.I32GeU();
        w.If(); w.LocalGet(0); w.I32Const((int)TrapKind.InvalidBufferId); w.I32Store(CtxOffsetTrapCode); w.I32Const(-1); w.Return(); w.End();

        w.LocalGet(0); w.I32Load(CtxOffsetBuffers); w.LocalGet(1); w.I32Const(BufDescSize); w.I32Mul(); w.I32Add(); w.LocalSet(bufDesc);
        w.LocalGet(bufDesc); w.I32Load(BufOffsetByteLength); w.LocalSet(byteLen);

        w.LocalGet(2); w.I32Const(0); w.I32LtS();
        w.LocalGet(2); w.LocalGet(byteLen); w.I32GeS(); w.I32Or();
        w.If(); w.I32Const(-1); w.Return(); w.End();

        w.LocalGet(bufDesc); w.I32Load(BufOffsetPtr); w.LocalSet(ptr);
        w.LocalGet(2); w.LocalSet(idx);
        w.LocalGet(3); w.I32Const(0xFF); w.I32And(); w.LocalSet(needle);

        w.Block();
        w.Loop();
        w.LocalGet(idx); w.LocalGet(byteLen); w.I32GeS(); w.BrIf(1);
        w.LocalGet(ptr); w.LocalGet(idx); w.I32Add(); w.I32Load8U();
        w.LocalGet(needle); w.I32Eq();
        w.If(); w.LocalGet(idx); w.Return(); w.End();
        w.LocalGet(idx); w.I32Const(1); w.I32Add(); w.LocalSet(idx);
        w.Br(0);
        w.End();
        w.End();

        w.I32Const(-1);
        return w.FinishBody();
    }
}
