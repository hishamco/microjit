using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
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

/// <summary>
/// Selects which execution backend <see cref="JitCompiler.Compile"/> targets.
/// </summary>
public enum JitBackendKind
{
    /// <summary>
    /// Uses native x86-64 or ARM64 single-pass code generation when supported by the current host OS and CPU,
    /// otherwise falls back transparently to <see cref="Interpreter"/>.
    /// </summary>
    Auto = 0,

    /// <summary>
    /// Requires native x86-64 or ARM64 machine-code generation, throwing <see cref="PlatformNotSupportedException"/>
    /// if the current host cannot allocate executable memory or is on an unsupported architecture.
    /// </summary>
    NativeJit = 1,

    /// <summary>
    /// Executes the verified IR through the bit-identical managed reference interpreter without emitting native code.
    /// </summary>
    Interpreter = 2,
}

/// <summary>
/// Entry point for verifying and compiling <see cref="IrModule"/> instances into executable <see cref="CompiledModule"/>s.
/// </summary>
/// <example>
/// <code language="csharp">
/// var mb = new IrModuleBuilder();
/// var fn = mb.DefineFunction("add", IrType.I32, IrType.I32, IrType.I32);
/// fn.Return(fn.Add(fn.ArgI32(0), fn.ArgI32(1)));
///
/// using var module = JitCompiler.Compile(mb.Build());
/// using var session = module.CreateSession("add");
/// int sum = session.InvokeI32(19, 23); // 42
/// </code>
/// </example>
public static class JitCompiler
{
    /// <summary>
    /// Gets a value indicating whether native x86-64 or ARM64 code generation is supported on the current OS and CPU.
    /// </summary>
    public static bool IsNativeJitSupported =>
        (X86Base.X64.IsSupported || ArmBase.Arm64.IsSupported) &&
        (OperatingSystem.IsWindows() || OperatingSystem.IsLinux() || OperatingSystem.IsMacOS() || OperatingSystem.IsFreeBSD());

    /// <summary>
    /// Returns a point-in-time snapshot of MicroJit's process-wide executable memory, unmanaged data,
    /// and compiled module counters.
    /// </summary>
    /// <returns>A <see cref="JitMemoryStats"/> snapshot.</returns>
    public static JitMemoryStats GetMemoryStats() => JitMetrics.GetMemoryStats();

    /// <summary>
    /// Verifies <paramref name="module"/>, validates any registered <paramref name="helpers"/>, and compiles it
    /// into a memory-safe, ref-counted <see cref="CompiledModule"/>.
    /// </summary>
    /// <param name="module">The immutable IR module produced by <see cref="IrModuleBuilder.Build"/>.</param>
    /// <param name="helpers">
    /// Optional <see cref="HostHelperRegistry"/> supplying managed callbacks for helpers declared via
    /// <see cref="IrModuleBuilder.DeclareHelper"/>.
    /// </param>
    /// <param name="backend">The target execution backend (<see cref="JitBackendKind.Auto"/> by default).</param>
    /// <returns>A disposable <see cref="CompiledModule"/> owning the generated machine code and constant data.</returns>
    /// <exception cref="IrVerificationException">Thrown if <paramref name="module"/> fails static IR verification.</exception>
    /// <exception cref="PlatformNotSupportedException">
    /// Thrown when <paramref name="backend"/> is <see cref="JitBackendKind.NativeJit"/> on an unsupported host.
    /// </exception>
    public static CompiledModule Compile(
        IrModule module,
        HostHelperRegistry? helpers = null,
        JitBackendKind backend = JitBackendKind.Auto)
    {
        ArgumentNullException.ThrowIfNull(module);
        JitMetrics.Initialize();
        long startTimestamp = JitMetrics.IsCompileDurationEnabled ? Stopwatch.GetTimestamp() : 0;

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
        {
            if (!MicroJitFeatureSwitches.IsInterpreterEnabled)
                throw MicroJitFeatureSwitches.CreateInterpreterDisabledException();
            var interpreted = CompiledModule.CreateInterpreted(module, helpers);
            if (startTimestamp != 0)
                JitMetrics.RecordCompileDuration(Stopwatch.GetElapsedTime(startTimestamp).TotalMilliseconds, isNative: false);
            return interpreted;
        }

        CompiledNativeImage image;
        if (X86Base.X64.IsSupported)
            image = X64BaselineCompiler.CompileModule(module);
        else if (ArmBase.Arm64.IsSupported)
            image = Arm64BaselineCompiler.CompileModule(module);
        else
            throw new PlatformNotSupportedException($"Unsupported architecture {RuntimeInformation.ProcessArchitecture}.");

        var compiled = CompiledModule.CreateNative(module, helpers, image);
        if (startTimestamp != 0)
            JitMetrics.RecordCompileDuration(Stopwatch.GetElapsedTime(startTimestamp).TotalMilliseconds, isNative: true);
        return compiled;
    }

    /// <summary>
    /// Verifies and compiles <paramref name="module"/> to raw x86-64 machine code bytes without mapping executable memory.
    /// </summary>
    /// <param name="module">The IR module to compile.</param>
    /// <param name="windowsAbi">
    /// Optional ABI override (<see langword="true"/> for Windows x64, <see langword="false"/> for System V AMD64,
    /// or <see langword="null"/> to match the current OS).
    /// </param>
    /// <returns>The emitted x86-64 machine code bytes for inspection, disassembly, or cross-platform testing.</returns>
    public static byte[] EmitX64MachineCode(IrModule module, bool? windowsAbi = null)
    {
        IrVerifier.Verify(module);
        return X64BaselineCompiler.CompileModule(module, forceWindowsAbi: windowsAbi).MachineCode;
    }

    /// <summary>
    /// Verifies and compiles <paramref name="module"/> to raw ARM64 (AArch64) machine code bytes without mapping executable memory.
    /// </summary>
    /// <param name="module">The IR module to compile.</param>
    /// <returns>The emitted AArch64 machine code bytes for inspection, disassembly, or cross-platform testing.</returns>
    public static byte[] EmitArm64MachineCode(IrModule module)
    {
        IrVerifier.Verify(module);
        return Arm64BaselineCompiler.CompileModule(module).MachineCode;
    }
}

/// <summary>
/// Thread-safe, atomically ref-counted compiled module owning executable native memory and constant data.
/// </summary>
/// <remarks>
/// <see cref="Dispose"/> marks the module as disposed for new calls but defers unmapping executable memory until all
/// in-flight invocations and active <see cref="ExecutionSession"/> leases complete, preventing use-after-free crashes
/// under concurrent execution.
/// </remarks>
/// <example>
/// <code language="csharp">
/// using var module = JitCompiler.Compile(irModule);
/// using var session = module.CreateSession("evaluate");
/// double value = session.InvokeF64(3.0, 4.0);
/// </code>
/// </example>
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
    private long _unmanagedBytesAllocated;

    private int _state = 1; // Bit 31 = disposed, Bits 0..30 = ref count (1 for module owner)
    private int _statsTracked;

    /// <summary>
    /// Gets the backend actually executing functions in this module (<see cref="JitBackendKind.NativeJit"/> or <see cref="JitBackendKind.Interpreter"/>).
    /// </summary>
    public JitBackendKind ActiveBackend => _codeBlock is not null ? JitBackendKind.NativeJit : JitBackendKind.Interpreter;

    /// <summary>
    /// Gets the total size of the emitted native machine code in bytes, or <c>0</c> when running in interpreter mode.
    /// </summary>
    public int MachineCodeBytes => _codeBlock?.CodeLength ?? 0;

    /// <summary>
    /// Gets a value indicating whether <see cref="Dispose"/> has been called on this module.
    /// </summary>
    public bool IsDisposed => (Volatile.Read(ref _state) & DisposedFlag) != 0;

    /// <summary>
    /// Gets the number of currently active execution leases (in-flight calls and open <see cref="ExecutionSession"/> instances).
    /// </summary>
    public int ActiveExecutionCount => Math.Max(0, (Volatile.Read(ref _state) & RefCountMask) - (IsDisposed ? 0 : 1));

    /// <summary>
    /// Gets the verified <see cref="Ir.IrModule"/> from which this compiled module was produced.
    /// </summary>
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
        JitMemoryTracker.OnModuleCreated(MachineCodeBytes, _unmanagedBytesAllocated);
        _statsTracked = 1;
    }

    private static bool[] ComputePureAcyclicLeafFlags(IrModule module)
    {
        bool needsFloorCeilHelper = X86Base.X64.IsSupported && !Sse41.IsSupported;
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
        long allocated = 0;
        int dataCount = _irModule.ConstData.Length;
        if (dataCount > 0)
        {
            nuint totalBytes = 0;
            for (int i = 0; i < dataCount; i++)
                totalBytes += (nuint)((_irModule.ConstData[i].Length + 15) & ~15);
            if (totalBytes == 0) totalBytes = 16;

            _nativeDataArena = (byte*)NativeMemory.AllocZeroed(totalBytes);
            _nativeDataDescriptors = (NativeDataDescriptor*)NativeMemory.AllocZeroed((nuint)dataCount, (nuint)sizeof(NativeDataDescriptor));
            allocated += (long)totalBytes + ((long)dataCount * sizeof(NativeDataDescriptor));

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
            allocated += (long)_funcOffsets.Length * sizeof(nint);
            nint baseAddr = _codeBlock.BaseAddress;
            for (int i = 0; i < _funcOffsets.Length; i++)
                _nativeFuncPointers[i] = baseAddr + _funcOffsets[i];
        }

        _unmanagedBytesAllocated = allocated;
    }

    /// <summary>
    /// Gets a lightweight <see cref="CompiledFunction"/> handle for the function identified by <paramref name="funcId"/>.
    /// </summary>
    /// <param name="funcId">The function identifier returned by <see cref="IrModuleBuilder.DefineFunction"/>.</param>
    /// <returns>A <see cref="CompiledFunction"/> handle bound to this module.</returns>
    /// <exception cref="ObjectDisposedException">Thrown if this module has been disposed.</exception>
    /// <exception cref="ArgumentOutOfRangeException">Thrown if <paramref name="funcId"/> is out of range.</exception>
    public CompiledFunction GetFunction(FuncId funcId)
    {
        if (IsDisposed) throw new ObjectDisposedException(nameof(CompiledModule));
        if ((uint)funcId.Index >= (uint)_irModule.Functions.Length)
            throw new ArgumentOutOfRangeException(nameof(funcId));
        return new CompiledFunction(this, funcId.Index, _irModule.Functions[funcId.Index].Signature);
    }

    /// <summary>
    /// Gets a lightweight <see cref="CompiledFunction"/> handle for the function named <paramref name="name"/>.
    /// </summary>
    /// <param name="name">The function name passed to <see cref="IrModuleBuilder.DefineFunction"/>.</param>
    /// <returns>A <see cref="CompiledFunction"/> handle bound to this module.</returns>
    /// <exception cref="ObjectDisposedException">Thrown if this module has been disposed.</exception>
    /// <exception cref="KeyNotFoundException">Thrown if no function with the specified name exists in this module.</exception>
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

    /// <summary>
    /// Marks this module as disposed and releases executable memory once all active execution leases finish.
    /// </summary>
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

        if (Interlocked.Exchange(ref _statsTracked, 0) == 1)
            JitMemoryTracker.OnModuleFreed(MachineCodeBytes, _unmanagedBytesAllocated);
    }

    /// <summary>
    /// Releases unmanaged executable code and constant data resources if <see cref="Dispose"/> was not called.
    /// </summary>
    ~CompiledModule()
    {
        FreeAllNativeResources();
    }

    internal long ExecuteScalar(long arg0, long arg1, long arg2, long arg3, ExecutionOptions options)
        => ExecuteRaw(0, null, 0, arg0, arg1, arg2, arg3, options, null);

    internal long ExecuteWithHandles(HandleTable handles, long arg0, long arg1, long arg2, long arg3, ExecutionOptions options)
        => ExecuteRaw(0, null, 0, arg0, arg1, arg2, arg3, options, handles);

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
            else if (MicroJitFeatureSwitches.IsInterpreterEnabled)
            {
                result = IrInterpreter.Execute(_irModule, funcIndex, &ctx, host!, arg0, arg1, arg2, arg3);
            }
            else
            {
                throw MicroJitFeatureSwitches.CreateInterpreterDisabledException();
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

    /// <summary>
    /// Creates a stack-scoped <see cref="ExecutionSession"/> holding a single ref-count lease for repeated
    /// low-overhead invocations of <paramref name="funcId"/>.
    /// </summary>
    /// <param name="funcId">The function identifier to bind.</param>
    /// <param name="options">Optional fuel and recursion limits; defaults to <see cref="ExecutionOptions.Default"/>.</param>
    /// <param name="handles">Optional <see cref="HandleTable"/> exposed to registered host helpers.</param>
    /// <returns>A disposable <see cref="ExecutionSession"/> bound to the target function.</returns>
    public ExecutionSession CreateSession(FuncId funcId, ExecutionOptions? options = null, HandleTable? handles = null)
    {
        if ((uint)funcId.Index >= (uint)_irModule.Functions.Length)
            throw new ArgumentOutOfRangeException(nameof(funcId));
        return CreateSessionCore(funcId.Index, options ?? ExecutionOptions.Default, handles);
    }

    /// <summary>
    /// Creates a stack-scoped <see cref="ExecutionSession"/> holding a single ref-count lease for repeated
    /// low-overhead invocations of the function named <paramref name="functionName"/>.
    /// </summary>
    /// <param name="functionName">The function name to bind.</param>
    /// <param name="options">Optional fuel and recursion limits; defaults to <see cref="ExecutionOptions.Default"/>.</param>
    /// <param name="handles">Optional <see cref="HandleTable"/> exposed to registered host helpers.</param>
    /// <returns>A disposable <see cref="ExecutionSession"/> bound to the target function.</returns>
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
/// Stack-only (<c>ref struct</c>) execution session holding a single <see cref="CompiledModule"/> ref-count lease across many invocations.
/// </summary>
/// <remarks>
/// Reusing an <see cref="ExecutionSession"/> inside a hot loop eliminates per-call atomic ref-count operations and
/// context initialization while guaranteeing via C# <c>ref struct</c> and <c>scoped</c> span rules that passed buffers
/// cannot outlive a single invocation.
/// </remarks>
/// <example>
/// <code language="csharp">
/// using var session = module.CreateSession("eval");
/// for (int i = 0; i &lt; 100; i++)
/// {
///     double y = session.InvokeF64(i, 2.5);
/// }
/// </code>
/// </example>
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
        else if (MicroJitFeatureSwitches.IsInterpreterEnabled)
        {
            result = IrInterpreter.Execute(_module.IrModule, _funcIndex, pCtx, _host!, arg0, arg1, arg2, arg3);
        }
        else
        {
            throw MicroJitFeatureSwitches.CreateInterpreterDisabledException();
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

    /// <summary>
    /// Invokes the bound function with up to four integer arguments and returns its <see cref="int"/> (<see cref="IrType.I32"/>) result.
    /// </summary>
    /// <param name="arg0">First scalar argument (raw 64-bit register value).</param>
    /// <param name="arg1">Second scalar argument.</param>
    /// <param name="arg2">Third scalar argument.</param>
    /// <param name="arg3">Fourth scalar argument.</param>
    /// <returns>The 32-bit signed integer returned by the function.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public int InvokeI32(long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0)
        => (int)InvokeCore(null, 0, arg0, arg1, arg2, arg3);

    /// <summary>
    /// Invokes the bound function with up to four integer arguments and returns its <see cref="long"/> (<see cref="IrType.I64"/>) result.
    /// </summary>
    /// <param name="arg0">First scalar argument.</param>
    /// <param name="arg1">Second scalar argument.</param>
    /// <param name="arg2">Third scalar argument.</param>
    /// <param name="arg3">Fourth scalar argument.</param>
    /// <returns>The 64-bit signed integer returned by the function.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public long InvokeI64(long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0)
        => InvokeCore(null, 0, arg0, arg1, arg2, arg3);

    /// <summary>
    /// Invokes the bound function with up to four <see cref="double"/> (<see cref="IrType.F64"/>) arguments and returns its <see cref="double"/> result.
    /// </summary>
    /// <param name="arg0">First floating-point argument.</param>
    /// <param name="arg1">Second floating-point argument.</param>
    /// <param name="arg2">Third floating-point argument.</param>
    /// <param name="arg3">Fourth floating-point argument.</param>
    /// <returns>The IEEE-754 double-precision value returned by the function.</returns>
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

    /// <summary>
    /// Invokes the bound function with up to four raw 64-bit register values and returns the raw 64-bit return register value.
    /// </summary>
    /// <param name="arg0">First raw 64-bit argument (use <see cref="BitConverter.DoubleToInt64Bits"/> for <see cref="IrType.F64"/> parameters).</param>
    /// <param name="arg1">Second raw 64-bit argument.</param>
    /// <param name="arg2">Third raw 64-bit argument.</param>
    /// <param name="arg3">Fourth raw 64-bit argument.</param>
    /// <returns>The raw 64-bit value returned by the function.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public long InvokeRaw(long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0)
        => InvokeCore(null, 0, arg0, arg1, arg2, arg3);

    /// <summary>
    /// Invokes the bound function with a read-only UTF-16 character buffer bound to <c>BufferId(0)</c> for the duration of the call.
    /// </summary>
    /// <param name="buf0">Read-only character span exposed as <c>BufferId(0)</c>.</param>
    /// <param name="arg0">First scalar argument.</param>
    /// <param name="arg1">Second scalar argument.</param>
    /// <param name="arg2">Third scalar argument.</param>
    /// <param name="arg3">Fourth scalar argument.</param>
    /// <returns>The raw 64-bit value returned by the function.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public long InvokeWithReadOnlyChars(scoped ReadOnlySpan<char> buf0, long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0)
    {
        fixed (char* p0 = buf0)
        {
            var desc = new NativeBufferDescriptor { Ptr = (byte*)p0, ByteLength = buf0.Length * sizeof(char), Flags = (uint)BufferFlags.Readable };
            return InvokeCore(&desc, 1, arg0, arg1, arg2, arg3);
        }
    }

    /// <summary>
    /// Invokes the bound function with a read-only byte buffer bound to <c>BufferId(0)</c> for the duration of the call.
    /// </summary>
    /// <param name="buf0">Read-only byte span exposed as <c>BufferId(0)</c>.</param>
    /// <param name="arg0">First scalar argument.</param>
    /// <param name="arg1">Second scalar argument.</param>
    /// <param name="arg2">Third scalar argument.</param>
    /// <param name="arg3">Fourth scalar argument.</param>
    /// <returns>The raw 64-bit value returned by the function.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public long InvokeWithReadOnlyBytes(scoped ReadOnlySpan<byte> buf0, long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0)
    {
        fixed (byte* p0 = buf0)
        {
            var desc = new NativeBufferDescriptor { Ptr = p0, ByteLength = buf0.Length, Flags = (uint)BufferFlags.Readable };
            return InvokeCore(&desc, 1, arg0, arg1, arg2, arg3);
        }
    }

    /// <summary>
    /// Invokes the bound function with a readable and writable byte buffer bound to <c>BufferId(0)</c> for the duration of the call.
    /// </summary>
    /// <param name="buf0">Readable/writable byte span exposed as <c>BufferId(0)</c>.</param>
    /// <param name="arg0">First scalar argument.</param>
    /// <param name="arg1">Second scalar argument.</param>
    /// <param name="arg2">Third scalar argument.</param>
    /// <param name="arg3">Fourth scalar argument.</param>
    /// <returns>The raw 64-bit value returned by the function.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public long InvokeWithBytes(scoped Span<byte> buf0, long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0)
    {
        fixed (byte* p0 = buf0)
        {
            var desc = new NativeBufferDescriptor { Ptr = p0, ByteLength = buf0.Length, Flags = (uint)BufferFlags.ReadWrite };
            return InvokeCore(&desc, 1, arg0, arg1, arg2, arg3);
        }
    }

    /// <summary>
    /// Invokes a function returning <see cref="IrType.F64"/> with a read-only <see cref="double"/> buffer bound to <c>BufferId(0)</c>.
    /// </summary>
    /// <param name="buf0">Read-only double span exposed as <c>BufferId(0)</c> (e.g., expression parameter vector).</param>
    /// <returns>The IEEE-754 double-precision result returned by the function.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double InvokeF64WithDoubles(scoped ReadOnlySpan<double> buf0)
    {
        fixed (double* p0 = buf0)
        {
            var desc = new NativeBufferDescriptor { Ptr = (byte*)p0, ByteLength = buf0.Length * sizeof(double), Flags = (uint)BufferFlags.Readable };
            return BitConverter.Int64BitsToDouble(InvokeCore(&desc, 1, 0, 0, 0, 0));
        }
    }

    /// <summary>
    /// Invokes the bound function with a read-only character input buffer (<c>BufferId(0)</c>) and a writable character output buffer (<c>BufferId(1)</c>).
    /// </summary>
    /// <param name="readBuf0">Read-only character span exposed as <c>BufferId(0)</c>.</param>
    /// <param name="writeBuf1">Readable/writable character span exposed as <c>BufferId(1)</c>.</param>
    /// <param name="arg0">First scalar argument.</param>
    /// <param name="arg1">Second scalar argument.</param>
    /// <param name="arg2">Third scalar argument.</param>
    /// <param name="arg3">Fourth scalar argument.</param>
    /// <returns>The raw 64-bit value returned by the function (commonly the number of characters written).</returns>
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

    /// <summary>
    /// Releases the module ref-count lease and any allocated host helper <see cref="GCHandle"/>.
    /// </summary>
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
/// Memory-safe handle to a single compiled function inside a <see cref="CompiledModule"/>.
/// </summary>
/// <remarks>
/// Every invocation acquires a ref-count lease on the owning <see cref="CompiledModule"/> and pins passed
/// spans strictly for the duration of the call. For tight loops calling the same function repeatedly,
/// prefer <see cref="CreateSession"/> to amortize lease acquisition.
/// </remarks>
/// <example>
/// <code language="csharp">
/// var fn = module.GetFunction("hypot_floor");
/// double oneOff = fn.InvokeF64(3.0, 4.0);
///
/// using var session = fn.CreateSession();
/// double fast = session.InvokeF64(5.0, 12.0);
/// </code>
/// </example>
public readonly struct CompiledFunction
{
    private readonly CompiledModule _module;
    private readonly int _funcIndex;

    /// <summary>
    /// Gets the IR parameter and return type signature of this function.
    /// </summary>
    public IrFunctionSignature Signature { get; }

    internal CompiledFunction(CompiledModule module, int funcIndex, IrFunctionSignature signature)
    {
        _module = module;
        _funcIndex = funcIndex;
        Signature = signature;
    }

    /// <summary>
    /// Creates a stack-scoped <see cref="ExecutionSession"/> for zero-CAS repeated invocations of this function.
    /// </summary>
    /// <param name="options">Optional fuel and recursion limits; defaults to <see cref="ExecutionOptions.Default"/>.</param>
    /// <param name="handles">Optional <see cref="HandleTable"/> exposed to registered host helpers.</param>
    /// <returns>A disposable <see cref="ExecutionSession"/> bound to this function.</returns>
    public ExecutionSession CreateSession(ExecutionOptions? options = null, HandleTable? handles = null)
        => _module.CreateSessionCore(_funcIndex, options ?? ExecutionOptions.Default, handles);

    /// <summary>
    /// Invokes this function with up to four integer arguments and returns its <see cref="int"/> (<see cref="IrType.I32"/>) result.
    /// </summary>
    /// <param name="arg0">First scalar argument.</param>
    /// <param name="arg1">Second scalar argument.</param>
    /// <param name="arg2">Third scalar argument.</param>
    /// <param name="arg3">Fourth scalar argument.</param>
    /// <param name="options">Optional fuel and recursion limits.</param>
    /// <param name="handles">Optional <see cref="HandleTable"/> for host helpers.</param>
    /// <returns>The 32-bit signed integer returned by the function.</returns>
    public unsafe int InvokeI32(long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0, ExecutionOptions? options = null, HandleTable? handles = null)
        => (int)_module.ExecuteRaw(_funcIndex, null, 0, arg0, arg1, arg2, arg3, options ?? ExecutionOptions.Default, handles);

    /// <summary>
    /// Invokes this function with up to four integer arguments and returns its <see cref="long"/> (<see cref="IrType.I64"/>) result.
    /// </summary>
    /// <param name="arg0">First scalar argument.</param>
    /// <param name="arg1">Second scalar argument.</param>
    /// <param name="arg2">Third scalar argument.</param>
    /// <param name="arg3">Fourth scalar argument.</param>
    /// <param name="options">Optional fuel and recursion limits.</param>
    /// <param name="handles">Optional <see cref="HandleTable"/> for host helpers.</param>
    /// <returns>The 64-bit signed integer returned by the function.</returns>
    public unsafe long InvokeI64(long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0, ExecutionOptions? options = null, HandleTable? handles = null)
        => _module.ExecuteRaw(_funcIndex, null, 0, arg0, arg1, arg2, arg3, options ?? ExecutionOptions.Default, handles);

    /// <summary>
    /// Invokes this function with up to four <see cref="double"/> (<see cref="IrType.F64"/>) arguments and returns its <see cref="double"/> result.
    /// </summary>
    /// <param name="arg0">First floating-point argument.</param>
    /// <param name="arg1">Second floating-point argument.</param>
    /// <param name="arg2">Third floating-point argument.</param>
    /// <param name="arg3">Fourth floating-point argument.</param>
    /// <param name="options">Optional fuel and recursion limits.</param>
    /// <param name="handles">Optional <see cref="HandleTable"/> for host helpers.</param>
    /// <returns>The IEEE-754 double-precision result returned by the function.</returns>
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

    /// <summary>
    /// Invokes this function with up to four raw 64-bit register arguments and returns the raw 64-bit return register value.
    /// </summary>
    /// <param name="arg0">First raw 64-bit argument.</param>
    /// <param name="arg1">Second raw 64-bit argument.</param>
    /// <param name="arg2">Third raw 64-bit argument.</param>
    /// <param name="arg3">Fourth raw 64-bit argument.</param>
    /// <param name="options">Optional fuel and recursion limits.</param>
    /// <param name="handles">Optional <see cref="HandleTable"/> for host helpers.</param>
    /// <returns>The raw 64-bit value returned by the function.</returns>
    public unsafe long InvokeRaw(long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0, ExecutionOptions? options = null, HandleTable? handles = null)
        => _module.ExecuteRaw(_funcIndex, null, 0, arg0, arg1, arg2, arg3, options ?? ExecutionOptions.Default, handles);

    // --- Scoped, Memory-Safe Buffer Invocation Overloads (zero unsafe in caller!) ---

    /// <summary>
    /// Invokes this function with a read-only UTF-16 character span bound to <c>BufferId(0)</c> for the duration of the call.
    /// </summary>
    /// <param name="buf0">Read-only character span exposed as <c>BufferId(0)</c>.</param>
    /// <param name="arg0">First scalar argument.</param>
    /// <param name="arg1">Second scalar argument.</param>
    /// <param name="arg2">Third scalar argument.</param>
    /// <param name="arg3">Fourth scalar argument.</param>
    /// <param name="options">Optional fuel and recursion limits.</param>
    /// <param name="handles">Optional <see cref="HandleTable"/> for host helpers.</param>
    /// <returns>The raw 64-bit value returned by the function.</returns>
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

    /// <summary>
    /// Invokes this function with a read-only byte span bound to <c>BufferId(0)</c> for the duration of the call.
    /// </summary>
    /// <param name="buf0">Read-only byte span exposed as <c>BufferId(0)</c>.</param>
    /// <param name="arg0">First scalar argument.</param>
    /// <param name="arg1">Second scalar argument.</param>
    /// <param name="arg2">Third scalar argument.</param>
    /// <param name="arg3">Fourth scalar argument.</param>
    /// <param name="options">Optional fuel and recursion limits.</param>
    /// <param name="handles">Optional <see cref="HandleTable"/> for host helpers.</param>
    /// <returns>The raw 64-bit value returned by the function.</returns>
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

    /// <summary>
    /// Invokes this function with a readable and writable byte span bound to <c>BufferId(0)</c> for the duration of the call.
    /// </summary>
    /// <param name="buf0">Readable/writable byte span exposed as <c>BufferId(0)</c>.</param>
    /// <param name="arg0">First scalar argument.</param>
    /// <param name="arg1">Second scalar argument.</param>
    /// <param name="arg2">Third scalar argument.</param>
    /// <param name="arg3">Fourth scalar argument.</param>
    /// <param name="options">Optional fuel and recursion limits.</param>
    /// <param name="handles">Optional <see cref="HandleTable"/> for host helpers.</param>
    /// <returns>The raw 64-bit value returned by the function.</returns>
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

    /// <summary>
    /// Invokes this function with a read-only <see cref="double"/> span bound to <c>BufferId(0)</c> and returns the raw 64-bit result.
    /// </summary>
    /// <param name="buf0">Read-only double span exposed as <c>BufferId(0)</c>.</param>
    /// <param name="arg0">First scalar argument.</param>
    /// <param name="arg1">Second scalar argument.</param>
    /// <param name="arg2">Third scalar argument.</param>
    /// <param name="arg3">Fourth scalar argument.</param>
    /// <param name="options">Optional fuel and recursion limits.</param>
    /// <param name="handles">Optional <see cref="HandleTable"/> for host helpers.</param>
    /// <returns>The raw 64-bit value returned by the function.</returns>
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

    /// <summary>
    /// Invokes a function returning <see cref="IrType.F64"/> with a read-only <see cref="double"/> span bound to <c>BufferId(0)</c>.
    /// </summary>
    /// <param name="buf0">Read-only double span exposed as <c>BufferId(0)</c>.</param>
    /// <param name="options">Optional fuel and recursion limits.</param>
    /// <param name="handles">Optional <see cref="HandleTable"/> for host helpers.</param>
    /// <returns>The IEEE-754 double-precision result returned by the function.</returns>
    public unsafe double InvokeF64WithDoubles(
        ReadOnlySpan<double> buf0,
        ExecutionOptions? options = null, HandleTable? handles = null)
    {
        long bits = InvokeWithDoubles(buf0, options: options, handles: handles);
        return BitConverter.Int64BitsToDouble(bits);
    }

    /// <summary>
    /// Invokes this function with a read-only character input buffer (<c>BufferId(0)</c>) and a writable character output buffer (<c>BufferId(1)</c>).
    /// </summary>
    /// <param name="readBuf0">Read-only character span exposed as <c>BufferId(0)</c>.</param>
    /// <param name="writeBuf1">Readable/writable character span exposed as <c>BufferId(1)</c>.</param>
    /// <param name="arg0">First scalar argument.</param>
    /// <param name="arg1">Second scalar argument.</param>
    /// <param name="arg2">Third scalar argument.</param>
    /// <param name="arg3">Fourth scalar argument.</param>
    /// <param name="options">Optional fuel and recursion limits.</param>
    /// <param name="handles">Optional <see cref="HandleTable"/> for host helpers.</param>
    /// <returns>The raw 64-bit value returned by the function.</returns>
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
