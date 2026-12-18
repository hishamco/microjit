using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using System.Runtime.InteropServices;
using MicroJit.Backends;
using MicroJit.Backends.Arm64;
using MicroJit.Backends.X64;
using MicroJit.Ir;

namespace MicroJit.Runtime;

/// <summary>
/// Safe execution runtime, JIT compiler entry points, ref-counted compiled modules,
/// borrow-checked execution sessions, host helper registries, and generational object handle tables.
/// </summary>
internal static class NamespaceDoc { }

public enum JitBackendKind
{
    /// <summary>
    /// Uses native x64 or ARM64 Winch-style baseline JIT when supported, otherwise falls back to Interpreter.
    /// </summary>
    Auto = 0,
    NativeJit = 1,
    Interpreter = 2,
}

/// <summary>
/// Entry point for compiling verified IrModules into memory-safe executable modules.
/// </summary>
public static class JitCompiler
{
    public static bool IsNativeJitSupported =>
        (RuntimeInformation.ProcessArchitecture is Architecture.X64 or Architecture.Arm64) &&
        (OperatingSystem.IsWindows() || OperatingSystem.IsLinux() || OperatingSystem.IsMacOS() || OperatingSystem.IsFreeBSD());

    public static CompiledModule Compile(
        IrModule module,
        HostHelperRegistry? helpers = null,
        JitBackendKind backend = JitBackendKind.Auto)
    {
        ArgumentNullException.ThrowIfNull(module);
        IrVerifier.Verify(module);

        if (module.ExpectedHelpers.Length > 0)
        {
            if (helpers is null)
                throw new InvalidOperationException($"Module expects {module.ExpectedHelpers.Length} host helpers, but no HostHelperRegistry was provided.");
            helpers.ValidateAgainst(module);
        }

        bool useNative = backend switch
        {
            JitBackendKind.Interpreter => false,
            JitBackendKind.NativeJit => IsNativeJitSupported
                ? true
                : throw new PlatformNotSupportedException($"Native JIT is not supported on {RuntimeInformation.OSDescription} ({RuntimeInformation.ProcessArchitecture})."),
            JitBackendKind.Auto => IsNativeJitSupported,
            _ => throw new ArgumentOutOfRangeException(nameof(backend)),
        };

        if (!useNative)
            return CompiledModule.CreateInterpreted(module, helpers);

        CompiledNativeImage image = RuntimeInformation.ProcessArchitecture switch
        {
            Architecture.X64 => X64BaselineCompiler.CompileModule(module),
            Architecture.Arm64 => Arm64BaselineCompiler.CompileModule(module),
            _ => throw new PlatformNotSupportedException($"Unsupported architecture {RuntimeInformation.ProcessArchitecture}."),
        };

        return CompiledModule.CreateNative(module, helpers, image);
    }

    /// <summary>
    /// Compiles a module to raw x86-64 machine code bytes (useful for cross-platform inspection/testing).
    /// </summary>
    public static byte[] EmitX64MachineCode(IrModule module, bool? windowsAbi = null)
    {
        IrVerifier.Verify(module);
        return X64BaselineCompiler.CompileModule(module, forceWindowsAbi: windowsAbi).MachineCode;
    }

    /// <summary>
    /// Compiles a module to raw ARM64 (AArch64) machine code bytes (useful for cross-platform inspection/testing).
    /// </summary>
    public static byte[] EmitArm64MachineCode(IrModule module)
    {
        IrVerifier.Verify(module);
        return Arm64BaselineCompiler.CompileModule(module).MachineCode;
    }
}

/// <summary>
/// Thread-safe, atomically ref-counted compiled module owning executable native memory and constant data.
/// Safe against concurrent Invoke + Dispose (Use-After-Free is prevented by construction).
/// </summary>
public sealed unsafe class CompiledModule : IDisposable
{
    private const int DisposedFlag = unchecked((int)0x8000_0000);
    private const int RefCountMask = 0x7FFF_FFFF;

    private readonly IrModule _irModule;
    private readonly HostHelperRegistry? _helpers;
    private readonly ExecutableCodeBlock? _codeBlock;
    private readonly int[]? _funcOffsets;
    private readonly bool[] _isPureAcyclicLeaf;

    // Unmanaged pinned storage for constant data & function pointer table (freed ONLY when refcount hits 0!)
    private NativeDataDescriptor* _nativeDataDescriptors;
    private byte* _nativeDataArena;
    private nint* _nativeFuncPointers;

    private int _state = 1; // Bit 31 = disposed, Bits 0..30 = ref count (1 for module owner)

    public JitBackendKind ActiveBackend => _codeBlock is not null ? JitBackendKind.NativeJit : JitBackendKind.Interpreter;
    public int MachineCodeBytes => _codeBlock?.CodeLength ?? 0;
    public bool IsDisposed => (Volatile.Read(ref _state) & DisposedFlag) != 0;
    public int ActiveExecutionCount => Math.Max(0, (Volatile.Read(ref _state) & RefCountMask) - (IsDisposed ? 0 : 1));
    public IrModule IrModule => _irModule;

    private CompiledModule(
        IrModule irModule,
        HostHelperRegistry? helpers,
        ExecutableCodeBlock? codeBlock,
        int[]? funcOffsets)
    {
        _irModule = irModule;
        _helpers = helpers;
        _codeBlock = codeBlock;
        _funcOffsets = funcOffsets;
        _isPureAcyclicLeaf = ComputePureAcyclicLeafFlags(irModule);

        AllocateUnmanagedTables();
    }

    private static bool[] ComputePureAcyclicLeafFlags(IrModule module)
    {
        bool needsFloorCeilHelper = RuntimeInformation.ProcessArchitecture == Architecture.X64 && !System.Runtime.Intrinsics.X86.Sse41.IsSupported;
        var flags = new bool[module.Functions.Length];
        for (int f = 0; f < module.Functions.Length; f++)
        {
            var instrs = module.Functions[f].Instructions;
            bool pureLeaf = true;
            for (int i = 0; i < instrs.Length; i++)
            {
                var op = instrs[i].Op;
                // SuppressGCTransition is only safe for short, bounded, pure native code
                // that NEVER calls back into managed helpers and NEVER loops indefinitely.
                if (op is IrOp.CallHelper or IrOp.CallLocal
                    or IrOp.Jump or IrOp.BranchIfTrue or IrOp.BranchIfFalse or IrOp.Switch
                    or IrOp.MatchBytes or IrOp.FindCharU16 or IrOp.FindCharRangeU16 or IrOp.FindCharBitmapU16
                    or IrOp.SkipCharRangeU16 or IrOp.SkipCharBitmapU16 or IrOp.FindByteU8
                    || (needsFloorCeilHelper && op is IrOp.FloorF64 or IrOp.CeilF64))
                {
                    pureLeaf = false;
                    break;
                }
            }
            flags[f] = pureLeaf;
        }
        return flags;
    }

    internal static CompiledModule CreateInterpreted(IrModule module, HostHelperRegistry? helpers)
        => new(module, helpers, null, null);

    internal static CompiledModule CreateNative(IrModule module, HostHelperRegistry? helpers, CompiledNativeImage image)
    {
        var block = ExecutableCodeBlock.AllocateAndSeal(image.MachineCode);
        try
        {
            return new CompiledModule(module, helpers, block, image.FunctionOffsets);
        }
        catch
        {
            block.Dispose();
            throw;
        }
    }

    private void AllocateUnmanagedTables()
    {
        int dataCount = _irModule.ConstData.Length;
        if (dataCount > 0)
        {
            nuint totalBytes = 0;
            for (int i = 0; i < dataCount; i++)
                totalBytes += (nuint)((_irModule.ConstData[i].Length + 15) & ~15);
            if (totalBytes == 0) totalBytes = 16;

            _nativeDataArena = (byte*)NativeMemory.AllocZeroed(totalBytes);
            _nativeDataDescriptors = (NativeDataDescriptor*)NativeMemory.AllocZeroed((nuint)dataCount, (nuint)sizeof(NativeDataDescriptor));

            nuint cursor = 0;
            for (int i = 0; i < dataCount; i++)
            {
                var blob = _irModule.ConstData[i];
                byte* dst = _nativeDataArena + cursor;
                if (blob.Length > 0)
                    blob.AsSpan().CopyTo(new Span<byte>(dst, blob.Length));
                _nativeDataDescriptors[i] = new NativeDataDescriptor { Ptr = dst, ByteLength = blob.Length };
                cursor += (nuint)((blob.Length + 15) & ~15);
            }
        }

        if (_codeBlock is not null && _funcOffsets is not null && _funcOffsets.Length > 0)
        {
            _nativeFuncPointers = (nint*)NativeMemory.Alloc((nuint)_funcOffsets.Length, (nuint)sizeof(nint));
            nint baseAddr = _codeBlock.BaseAddress;
            for (int i = 0; i < _funcOffsets.Length; i++)
                _nativeFuncPointers[i] = baseAddr + _funcOffsets[i];
        }
    }

    public CompiledFunction GetFunction(FuncId funcId)
    {
        if (IsDisposed) throw new ObjectDisposedException(nameof(CompiledModule));
        if ((uint)funcId.Index >= (uint)_irModule.Functions.Length)
            throw new ArgumentOutOfRangeException(nameof(funcId));
        return new CompiledFunction(this, funcId.Index, _irModule.Functions[funcId.Index].Signature);
    }

    public CompiledFunction GetFunction(string name)
    {
        if (IsDisposed) throw new ObjectDisposedException(nameof(CompiledModule));
        for (int i = 0; i < _irModule.Functions.Length; i++)
        {
            if (_irModule.Functions[i].Name == name)
                return new CompiledFunction(this, i, _irModule.Functions[i].Signature);
        }
        throw new KeyNotFoundException($"Function '{name}' not found in compiled module.");
    }

    internal ModuleExecutionLease EnterExecution()
    {
        while (true)
        {
            int cur = Volatile.Read(ref _state);
            if ((cur & DisposedFlag) != 0 || (cur & RefCountMask) == 0)
                throw new ObjectDisposedException(nameof(CompiledModule), "Cannot invoke a function on a disposed CompiledModule.");
            if (Interlocked.CompareExchange(ref _state, cur + 1, cur) == cur)
                return new ModuleExecutionLease(this);
        }
    }

    private void ReleaseExecution()
    {
        while (true)
        {
            int cur = Volatile.Read(ref _state);
            int refs = cur & RefCountMask;
            if (refs <= 0) return;
            int next = (cur & DisposedFlag) | (refs - 1);
            if (Interlocked.CompareExchange(ref _state, next, cur) == cur)
            {
                if (refs - 1 == 0)
                    FreeAllNativeResources();
                return;
            }
        }
    }

    public void Dispose()
    {
        while (true)
        {
            int cur = Volatile.Read(ref _state);
            if ((cur & DisposedFlag) != 0) return;
            int nextRefs = (cur & RefCountMask) - 1;
            int next = DisposedFlag | nextRefs;
            if (Interlocked.CompareExchange(ref _state, next, cur) == cur)
            {
                if (nextRefs == 0)
                    FreeAllNativeResources();
                GC.SuppressFinalize(this);
                return;
            }
        }
    }

    private void FreeAllNativeResources()
    {
        _codeBlock?.Dispose();

        if (_nativeDataDescriptors is not null)
        {
            NativeMemory.Free(_nativeDataDescriptors);
            _nativeDataDescriptors = null;
        }
        if (_nativeDataArena is not null)
        {
            NativeMemory.Free(_nativeDataArena);
            _nativeDataArena = null;
        }
        if (_nativeFuncPointers is not null)
        {
            NativeMemory.Free(_nativeFuncPointers);
            _nativeFuncPointers = null;
        }
    }

    ~CompiledModule()
    {
        FreeAllNativeResources();
    }

    internal long ExecuteRaw(
        int funcIndex,
        NativeBufferDescriptor* buffers,
        int bufferCount,
        long arg0,
        long arg1,
        long arg2,
        long arg3,
        ExecutionOptions options,
        HandleTable? handleTable)
    {
        using var lease = EnterExecution();

        bool hasUserHelpers = _helpers is not null && _helpers.Count > 0;
        ExecutionHost? host = null;
        GCHandle hostHandle = default;

        if (hasUserHelpers || _codeBlock is null)
        {
            host = new ExecutionHost(handleTable, _helpers);
            if (hasUserHelpers)
                hostHandle = GCHandle.Alloc(host, GCHandleType.Normal);
        }

        try
        {
            var ctx = new NativeExecContext
            {
                Fuel = options.Fuel > 0 ? options.Fuel : 1_000_000,
                TrapCode = 0,
                RecursionDepth = 0,
                MaxRecursionDepth = options.MaxRecursionDepth > 0 ? options.MaxRecursionDepth : 256,
                BufferCount = bufferCount,
                Buffers = buffers,
                DataCount = _irModule.ConstData.Length,
                HelperCount = _helpers?.Count ?? 0,
                Data = _nativeDataDescriptors,
                BuiltInHelpers = _codeBlock is not null ? BuiltInRuntimeHelpers.NativeTablePtr : BuiltInRuntimeHelpers.ManagedTablePtr,
                LocalFunctions = _nativeFuncPointers,
                ManagedStateHandle = hostHandle.IsAllocated ? GCHandle.ToIntPtr(hostHandle) : 0,
            };

            long result;
            if (_codeBlock is not null && _nativeFuncPointers is not null)
            {
                if (_isPureAcyclicLeaf[funcIndex])
                {
                    var fnPtr = (delegate* unmanaged[SuppressGCTransition]<NativeExecContext*, long, long, long, long, long>)_nativeFuncPointers[funcIndex];
                    result = fnPtr(&ctx, arg0, arg1, arg2, arg3);
                }
                else
                {
                    var fnPtr = (delegate* unmanaged<NativeExecContext*, long, long, long, long, long>)_nativeFuncPointers[funcIndex];
                    result = fnPtr(&ctx, arg0, arg1, arg2, arg3);
                }
            }
            else
            {
                result = IrInterpreter.Execute(_irModule, funcIndex, &ctx, host!, arg0, arg1, arg2, arg3);
            }

            if (ctx.TrapCode != 0)
            {
                var trap = (TrapKind)ctx.TrapCode;
                if (trap == TrapKind.HostException && host?.CapturedException is not null)
                    ExceptionDispatchInfo.Capture(host.CapturedException).Throw();
                throw new JitTrapException(trap);
            }

            return result;
        }
        finally
        {
            if (hostHandle.IsAllocated)
                hostHandle.Free();
        }
    }

    public ExecutionSession CreateSession(FuncId funcId, ExecutionOptions? options = null, HandleTable? handles = null)
    {
        if ((uint)funcId.Index >= (uint)_irModule.Functions.Length)
            throw new ArgumentOutOfRangeException(nameof(funcId));
        return CreateSessionCore(funcId.Index, options ?? ExecutionOptions.Default, handles);
    }

    public ExecutionSession CreateSession(string functionName, ExecutionOptions? options = null, HandleTable? handles = null)
    {
        for (int i = 0; i < _irModule.Functions.Length; i++)
        {
            if (_irModule.Functions[i].Name == functionName)
                return CreateSessionCore(i, options ?? ExecutionOptions.Default, handles);
        }
        throw new KeyNotFoundException($"Function '{functionName}' not found in compiled module.");
    }

    internal ExecutionSession CreateSessionCore(int funcIndex, ExecutionOptions options, HandleTable? handles)
    {
        var lease = EnterExecution();
        try
        {
            bool hasUserHelpers = _helpers is not null && _helpers.Count > 0;
            ExecutionHost? host = null;
            GCHandle hostHandle = default;

            if (hasUserHelpers || _codeBlock is null)
            {
                host = new ExecutionHost(handles, _helpers);
                if (hasUserHelpers)
                    hostHandle = GCHandle.Alloc(host, GCHandleType.Normal);
            }

            nint fnPtr = (_codeBlock is not null && _nativeFuncPointers is not null) ? _nativeFuncPointers[funcIndex] : 0;
            long defaultFuel = options.Fuel > 0 ? options.Fuel : 1_000_000;
            int maxDepth = options.MaxRecursionDepth > 0 ? options.MaxRecursionDepth : 256;

            var ctx = new NativeExecContext
            {
                Fuel = defaultFuel,
                TrapCode = 0,
                RecursionDepth = 0,
                MaxRecursionDepth = maxDepth,
                BufferCount = 0,
                Buffers = null,
                DataCount = _irModule.ConstData.Length,
                HelperCount = _helpers?.Count ?? 0,
                Data = _nativeDataDescriptors,
                BuiltInHelpers = _codeBlock is not null ? BuiltInRuntimeHelpers.NativeTablePtr : BuiltInRuntimeHelpers.ManagedTablePtr,
                LocalFunctions = _nativeFuncPointers,
                ManagedStateHandle = hostHandle.IsAllocated ? GCHandle.ToIntPtr(hostHandle) : 0,
            };

            return new ExecutionSession(
                this,
                lease,
                funcIndex,
                fnPtr,
                _isPureAcyclicLeaf[funcIndex],
                defaultFuel,
                ctx,
                host,
                hostHandle);
        }
        catch
        {
            lease.Dispose();
            throw;
        }
    }

    internal readonly ref struct ModuleExecutionLease
    {
        private readonly CompiledModule _owner;
        internal ModuleExecutionLease(CompiledModule owner) => _owner = owner;
        public void Dispose() => _owner?.ReleaseExecution();
    }
}

/// <summary>
/// Stack-only (ref struct) execution session holding a single module ref-count lease across many invocations.
/// Eliminates per-call atomic CAS overhead and context setup while remaining 100% Use-After-Free safe.
/// </summary>
public unsafe ref struct ExecutionSession
{
    private readonly CompiledModule _module;
    private readonly CompiledModule.ModuleExecutionLease _lease;
    private readonly int _funcIndex;
    private readonly nint _fnPtr;
    private readonly bool _isPureLeaf;
    private readonly long _defaultFuel;
    private NativeExecContext _ctx;
    private readonly ExecutionHost? _host;
    private GCHandle _hostHandle;
    private bool _disposed;

    internal ExecutionSession(
        CompiledModule module,
        CompiledModule.ModuleExecutionLease lease,
        int funcIndex,
        nint fnPtr,
        bool isPureLeaf,
        long defaultFuel,
        NativeExecContext ctx,
        ExecutionHost? host,
        GCHandle hostHandle)
    {
        _module = module;
        _lease = lease;
        _funcIndex = funcIndex;
        _fnPtr = fnPtr;
        _isPureLeaf = isPureLeaf;
        _defaultFuel = defaultFuel;
        _ctx = ctx;
        _host = host;
        _hostHandle = hostHandle;
        _disposed = false;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private long InvokeCore(NativeBufferDescriptor* buffers, int bufferCount, long arg0, long arg1, long arg2, long arg3)
    {
        if (_disposed) ThrowDisposed();

        _ctx.Fuel = _defaultFuel;
        _ctx.TrapCode = 0;
        _ctx.RecursionDepth = 0;
        _ctx.BufferCount = bufferCount;
        _ctx.Buffers = buffers;

        var pCtx = (NativeExecContext*)Unsafe.AsPointer(ref _ctx);
        long result;
        if (_fnPtr != 0)
        {
            if (_isPureLeaf)
                result = ((delegate* unmanaged[SuppressGCTransition]<NativeExecContext*, long, long, long, long, long>)_fnPtr)(pCtx, arg0, arg1, arg2, arg3);
            else
                result = ((delegate* unmanaged<NativeExecContext*, long, long, long, long, long>)_fnPtr)(pCtx, arg0, arg1, arg2, arg3);
        }
        else
        {
            result = IrInterpreter.Execute(_module.IrModule, _funcIndex, pCtx, _host!, arg0, arg1, arg2, arg3);
        }

        if (_ctx.TrapCode != 0)
            ThrowTrap();

        return result;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void ThrowDisposed() => throw new ObjectDisposedException(nameof(ExecutionSession));

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void ThrowTrap()
    {
        var trap = (TrapKind)_ctx.TrapCode;
        if (trap == TrapKind.HostException && _host?.CapturedException is not null)
        {
            var ex = _host.CapturedException;
            _host.CapturedException = null;
            ExceptionDispatchInfo.Capture(ex).Throw();
        }
        throw new JitTrapException(trap);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public int InvokeI32(long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0)
        => (int)InvokeCore(null, 0, arg0, arg1, arg2, arg3);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public long InvokeI64(long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0)
        => InvokeCore(null, 0, arg0, arg1, arg2, arg3);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double InvokeF64(double arg0 = 0, double arg1 = 0, double arg2 = 0, double arg3 = 0)
    {
        long bits = InvokeCore(
            null, 0,
            BitConverter.DoubleToInt64Bits(arg0),
            BitConverter.DoubleToInt64Bits(arg1),
            BitConverter.DoubleToInt64Bits(arg2),
            BitConverter.DoubleToInt64Bits(arg3));
        return BitConverter.Int64BitsToDouble(bits);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public long InvokeRaw(long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0)
        => InvokeCore(null, 0, arg0, arg1, arg2, arg3);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public long InvokeWithReadOnlyChars(scoped ReadOnlySpan<char> buf0, long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0)
    {
        fixed (char* p0 = buf0)
        {
            var desc = new NativeBufferDescriptor { Ptr = (byte*)p0, ByteLength = buf0.Length * sizeof(char), Flags = (uint)BufferFlags.Readable };
            return InvokeCore(&desc, 1, arg0, arg1, arg2, arg3);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public long InvokeWithReadOnlyBytes(scoped ReadOnlySpan<byte> buf0, long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0)
    {
        fixed (byte* p0 = buf0)
        {
            var desc = new NativeBufferDescriptor { Ptr = p0, ByteLength = buf0.Length, Flags = (uint)BufferFlags.Readable };
            return InvokeCore(&desc, 1, arg0, arg1, arg2, arg3);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public long InvokeWithBytes(scoped Span<byte> buf0, long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0)
    {
        fixed (byte* p0 = buf0)
        {
            var desc = new NativeBufferDescriptor { Ptr = p0, ByteLength = buf0.Length, Flags = (uint)BufferFlags.ReadWrite };
            return InvokeCore(&desc, 1, arg0, arg1, arg2, arg3);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double InvokeF64WithDoubles(scoped ReadOnlySpan<double> buf0)
    {
        fixed (double* p0 = buf0)
        {
            var desc = new NativeBufferDescriptor { Ptr = (byte*)p0, ByteLength = buf0.Length * sizeof(double), Flags = (uint)BufferFlags.Readable };
            return BitConverter.Int64BitsToDouble(InvokeCore(&desc, 1, 0, 0, 0, 0));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public long InvokeWithCharsReadAndWrite(scoped ReadOnlySpan<char> readBuf0, scoped Span<char> writeBuf1, long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0)
    {
        fixed (char* p0 = readBuf0)
        fixed (char* p1 = writeBuf1)
        {
            var descs = stackalloc NativeBufferDescriptor[2];
            descs[0] = new NativeBufferDescriptor { Ptr = (byte*)p0, ByteLength = readBuf0.Length * sizeof(char), Flags = (uint)BufferFlags.Readable };
            descs[1] = new NativeBufferDescriptor { Ptr = (byte*)p1, ByteLength = writeBuf1.Length * sizeof(char), Flags = (uint)BufferFlags.ReadWrite };
            return InvokeCore(descs, 2, arg0, arg1, arg2, arg3);
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_hostHandle.IsAllocated)
            _hostHandle.Free();
        _lease.Dispose();
    }
}

/// <summary>
/// Memory-safe handle to a single compiled function inside a CompiledModule.
/// All Span/Memory buffers passed to Invoke are pinned strictly for the duration of the call.
/// </summary>
public readonly struct CompiledFunction
{
    private readonly CompiledModule _module;
    private readonly int _funcIndex;
    public IrFunctionSignature Signature { get; }

    internal CompiledFunction(CompiledModule module, int funcIndex, IrFunctionSignature signature)
    {
        _module = module;
        _funcIndex = funcIndex;
        Signature = signature;
    }

    /// <summary>
    /// Creates a stack-scoped ExecutionSession for zero-CAS repeated invocations of this function.
    /// </summary>
    public ExecutionSession CreateSession(ExecutionOptions? options = null, HandleTable? handles = null)
        => _module.CreateSessionCore(_funcIndex, options ?? ExecutionOptions.Default, handles);

    public unsafe int InvokeI32(long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0, ExecutionOptions? options = null, HandleTable? handles = null)
        => (int)_module.ExecuteRaw(_funcIndex, null, 0, arg0, arg1, arg2, arg3, options ?? ExecutionOptions.Default, handles);

    public unsafe long InvokeI64(long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0, ExecutionOptions? options = null, HandleTable? handles = null)
        => _module.ExecuteRaw(_funcIndex, null, 0, arg0, arg1, arg2, arg3, options ?? ExecutionOptions.Default, handles);

    public unsafe double InvokeF64(double arg0 = 0, double arg1 = 0, double arg2 = 0, double arg3 = 0, ExecutionOptions? options = null, HandleTable? handles = null)
    {
        long bits = _module.ExecuteRaw(
            _funcIndex, null, 0,
            BitConverter.DoubleToInt64Bits(arg0),
            BitConverter.DoubleToInt64Bits(arg1),
            BitConverter.DoubleToInt64Bits(arg2),
            BitConverter.DoubleToInt64Bits(arg3),
            options ?? ExecutionOptions.Default, handles);
        return BitConverter.Int64BitsToDouble(bits);
    }

    public unsafe long InvokeRaw(long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0, ExecutionOptions? options = null, HandleTable? handles = null)
        => _module.ExecuteRaw(_funcIndex, null, 0, arg0, arg1, arg2, arg3, options ?? ExecutionOptions.Default, handles);

    // --- Scoped, Memory-Safe Buffer Invocation Overloads (zero unsafe in caller!) ---

    public unsafe long InvokeWithReadOnlyChars(
        ReadOnlySpan<char> buf0,
        long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0,
        ExecutionOptions? options = null, HandleTable? handles = null)
    {
        fixed (char* p0 = buf0)
        {
            var desc = new NativeBufferDescriptor
            {
                Ptr = (byte*)p0,
                ByteLength = buf0.Length * sizeof(char),
                Flags = (uint)BufferFlags.Readable,
            };
            return _module.ExecuteRaw(_funcIndex, &desc, 1, arg0, arg1, arg2, arg3, options ?? ExecutionOptions.Default, handles);
        }
    }

    public unsafe long InvokeWithReadOnlyBytes(
        ReadOnlySpan<byte> buf0,
        long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0,
        ExecutionOptions? options = null, HandleTable? handles = null)
    {
        fixed (byte* p0 = buf0)
        {
            var desc = new NativeBufferDescriptor
            {
                Ptr = p0,
                ByteLength = buf0.Length,
                Flags = (uint)BufferFlags.Readable,
            };
            return _module.ExecuteRaw(_funcIndex, &desc, 1, arg0, arg1, arg2, arg3, options ?? ExecutionOptions.Default, handles);
        }
    }

    public unsafe long InvokeWithBytes(
        Span<byte> buf0,
        long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0,
        ExecutionOptions? options = null, HandleTable? handles = null)
    {
        fixed (byte* p0 = buf0)
        {
            var desc = new NativeBufferDescriptor
            {
                Ptr = p0,
                ByteLength = buf0.Length,
                Flags = (uint)BufferFlags.ReadWrite,
            };
            return _module.ExecuteRaw(_funcIndex, &desc, 1, arg0, arg1, arg2, arg3, options ?? ExecutionOptions.Default, handles);
        }
    }

    public unsafe long InvokeWithDoubles(
        ReadOnlySpan<double> buf0,
        long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0,
        ExecutionOptions? options = null, HandleTable? handles = null)
    {
        fixed (double* p0 = buf0)
        {
            var desc = new NativeBufferDescriptor
            {
                Ptr = (byte*)p0,
                ByteLength = buf0.Length * sizeof(double),
                Flags = (uint)BufferFlags.Readable,
            };
            return _module.ExecuteRaw(_funcIndex, &desc, 1, arg0, arg1, arg2, arg3, options ?? ExecutionOptions.Default, handles);
        }
    }

    public unsafe double InvokeF64WithDoubles(
        ReadOnlySpan<double> buf0,
        ExecutionOptions? options = null, HandleTable? handles = null)
    {
        long bits = InvokeWithDoubles(buf0, options: options, handles: handles);
        return BitConverter.Int64BitsToDouble(bits);
    }

    /// <summary>
    /// Scoped two-buffer invocation (e.g. Fluid template rendering: ReadOnly input buffer 0 + Writable char output buffer 1).
    /// </summary>
    public unsafe long InvokeWithCharsReadAndWrite(
        ReadOnlySpan<char> readBuf0,
        Span<char> writeBuf1,
        long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0,
        ExecutionOptions? options = null, HandleTable? handles = null)
    {
        fixed (char* p0 = readBuf0)
        fixed (char* p1 = writeBuf1)
        {
            var descs = stackalloc NativeBufferDescriptor[2];
            descs[0] = new NativeBufferDescriptor
            {
                Ptr = (byte*)p0,
                ByteLength = readBuf0.Length * sizeof(char),
                Flags = (uint)BufferFlags.Readable,
            };
            descs[1] = new NativeBufferDescriptor
            {
                Ptr = (byte*)p1,
                ByteLength = writeBuf1.Length * sizeof(char),
                Flags = (uint)BufferFlags.ReadWrite,
            };
            return _module.ExecuteRaw(_funcIndex, descs, 2, arg0, arg1, arg2, arg3, options ?? ExecutionOptions.Default, handles);
        }
    }
}
