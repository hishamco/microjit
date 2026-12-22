using System.Diagnostics;
using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using System.Runtime.InteropServices;
#if NET8_0_OR_GREATER
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
#endif
using MicroJit.Backends;
using MicroJit.Backends.Arm64;
using MicroJit.Backends.Wasm;
using MicroJit.Backends.X64;
using MicroJit.Ir;

namespace MicroJit.Runtime;

/// <summary>
/// Safe execution runtime, JIT compiler entry points, ref-counted compiled modules,
/// stack-scoped execution sessions, host helper registries, and generational object handle tables.
/// </summary>
internal static class NamespaceDoc { }

/// <summary>
/// Selects which execution backend <see cref="JitCompiler.Compile(IrModule, HostHelperRegistry?, JitBackendKind)"/> targets.
/// </summary>
public enum JitBackendKind
{
    /// <summary>
    /// Uses native x86-64, ARM64, or browser-wasm code generation when supported and ready on the current host,
    /// otherwise falls back transparently to <see cref="Interpreter"/>.
    /// </summary>
    Auto = 0,

    /// <summary>
    /// Requires native x86-64, ARM64, or browser-wasm code generation, throwing <see cref="PlatformNotSupportedException"/>
    /// if the current host cannot execute dynamically generated code or is on an unsupported architecture.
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
    /// Gets a value indicating whether native code generation (x86-64, ARM64, or initialized browser WebAssembly)
    /// is currently ready on this host. Always <see langword="false"/> on <c>netstandard2.0</c>, where
    /// <see cref="JitBackendKind.Auto"/> executes via the bit-identical <see cref="JitBackendKind.Interpreter"/>.
    /// </summary>
    public static bool IsNativeJitSupported =>
#if NET8_0_OR_GREATER
        ((X86Base.X64.IsSupported || ArmBase.Arm64.IsSupported) &&
         (OperatingSystem.IsWindows() || OperatingSystem.IsLinux() || OperatingSystem.IsMacOS() || OperatingSystem.IsFreeBSD())) ||
        (OperatingSystem.IsBrowser() && WasmBrowserRuntime.IsReady);
#else
        false;
#endif

    /// <summary>
    /// Gets a value indicating whether the browser WebAssembly JIT runtime bridge has been initialized via
    /// <see cref="InitializeBrowserWasmAsync"/> and is ready for synchronous and asynchronous Wasm compilation.
    /// Always <see langword="false"/> on non-browser platforms.
    /// </summary>
    public static bool IsBrowserWasmJitReady =>
#if NET8_0_OR_GREATER
        OperatingSystem.IsBrowser() && WasmBrowserRuntime.IsReady;
#else
        false;
#endif

    /// <summary>
    /// Initializes MicroJit's embedded JavaScript WebAssembly bridge when running on <c>browser-wasm</c>
    /// (such as Blazor WebAssembly). Call once at application startup to enable synchronous
    /// <see cref="Compile(IrModule, HostHelperRegistry?, JitBackendKind)"/> to emit and instantiate live
    /// WebAssembly modules instead of falling back to <see cref="JitBackendKind.Interpreter"/>.
    /// </summary>
    /// <returns>
    /// <see langword="true"/> if running in a browser WebAssembly host that exposes shared linear memory
    /// and the indirect function table; otherwise <see langword="false"/>.
    /// </returns>
    public static Task<bool> InitializeBrowserWasmAsync()
    {
#if NET8_0_OR_GREATER
        if (OperatingSystem.IsBrowser())
            return WasmBrowserRuntime.InitializeAsync();
#endif
        return Task.FromResult(false);
    }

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
        => Compile(module, helpers, new CompilationOptions { Backend = backend });

    /// <summary>
    /// Verifies <paramref name="module"/> and compiles it with the given <paramref name="options"/>.
    /// </summary>
    /// <param name="module">The immutable IR module produced by <see cref="IrModuleBuilder.Build"/>.</param>
    /// <param name="options">Compilation options controlling backend selection, IR retention, module state, and code arena.</param>
    /// <returns>A disposable <see cref="CompiledModule"/> owning the generated machine code and constant data.</returns>
    /// <exception cref="IrVerificationException">Thrown if <paramref name="module"/> fails static IR verification.</exception>
    /// <exception cref="PlatformNotSupportedException">
    /// Thrown when <see cref="CompilationOptions.Backend"/> is <see cref="JitBackendKind.NativeJit"/> on an unsupported host.
    /// </exception>
    /// <exception cref="ObjectDisposedException">Thrown if <see cref="CompilationOptions.CodeArena"/> has already been disposed.</exception>
    public static CompiledModule Compile(IrModule module, CompilationOptions options)
        => Compile(module, helpers: null, options);

    /// <summary>
    /// Verifies <paramref name="module"/>, validates any registered <paramref name="helpers"/>, and compiles it
    /// into a memory-safe, ref-counted <see cref="CompiledModule"/> with the given <paramref name="options"/>.
    /// </summary>
    /// <param name="module">The immutable IR module produced by <see cref="IrModuleBuilder.Build"/>.</param>
    /// <param name="helpers">
    /// Optional (and safely shareable) <see cref="HostHelperRegistry"/> supplying managed callbacks for helpers
    /// declared via <see cref="IrModuleBuilder.DeclareHelper"/>.
    /// </param>
    /// <param name="options">Compilation options controlling backend selection, IR retention, module state, and code arena.</param>
    /// <returns>A disposable <see cref="CompiledModule"/> owning the generated machine code and constant data.</returns>
    /// <exception cref="IrVerificationException">Thrown if <paramref name="module"/> fails static IR verification.</exception>
    /// <exception cref="PlatformNotSupportedException">
    /// Thrown when <see cref="CompilationOptions.Backend"/> is <see cref="JitBackendKind.NativeJit"/> on an unsupported host.
    /// </exception>
    /// <exception cref="ObjectDisposedException">Thrown if <see cref="CompilationOptions.CodeArena"/> has already been disposed.</exception>
    public static CompiledModule Compile(
        IrModule module,
        HostHelperRegistry? helpers,
        CompilationOptions options)
    {
#if NET8_0_OR_GREATER
        ArgumentNullException.ThrowIfNull(module);
#else
        NetStandardPolyfills.ThrowIfNull(module, nameof(module));
#endif
        JitMetrics.Initialize();
#if NET8_0_OR_GREATER
        long startTimestamp = JitMetrics.IsCompileDurationEnabled ? Stopwatch.GetTimestamp() : 0;
#endif

        IrVerifier.Verify(module);

        if (module.ExpectedHelpers.Length > 0)
        {
            if (helpers is null)
                throw new InvalidOperationException($"Module expects {module.ExpectedHelpers.Length} host helpers, but no HostHelperRegistry was provided.");
            helpers.ValidateAgainst(module);
        }

        bool useNative = options.Backend switch
        {
            JitBackendKind.Interpreter => false,
            JitBackendKind.NativeJit => IsNativeJitSupported
                ? true
                : throw new PlatformNotSupportedException($"Native JIT is not supported on {RuntimeInformation.OSDescription} ({RuntimeInformation.ProcessArchitecture})."),
            JitBackendKind.Auto => IsNativeJitSupported,
            _ => throw new ArgumentOutOfRangeException(nameof(options), $"Unknown backend: {options.Backend}"),
        };

        if (!useNative)
        {
            if (!MicroJitFeatureSwitches.IsInterpreterEnabled)
                throw MicroJitFeatureSwitches.CreateInterpreterDisabledException();
            var interpreted = CompiledModule.CreateInterpreted(module, helpers, options.ModuleState);
#if NET8_0_OR_GREATER
            if (startTimestamp != 0)
                JitMetrics.RecordCompileDuration(Stopwatch.GetElapsedTime(startTimestamp).TotalMilliseconds, isNative: false);
#endif
            return interpreted;
        }

#if NET8_0_OR_GREATER
        if (OperatingSystem.IsBrowser())
        {
            var wasmImage = WasmBaselineCompiler.CompileModule(module);
            var instantiated = WasmBrowserRuntime.InstantiateSync(wasmImage);
            var wasmCompiled = CompiledModule.CreateWasm(
                module,
                helpers,
                instantiated,
                retainIr: options.RetainIr,
                moduleState: options.ModuleState);
            if (startTimestamp != 0)
                JitMetrics.RecordCompileDuration(Stopwatch.GetElapsedTime(startTimestamp).TotalMilliseconds, isNative: true);
            return wasmCompiled;
        }

        if (options.CodeArena?.IsDisposed == true)
            throw new ObjectDisposedException(nameof(CodeArena));

        CompiledNativeImage image;
        if (X86Base.X64.IsSupported)
            image = X64BaselineCompiler.CompileModule(module);
        else if (ArmBase.Arm64.IsSupported)
            image = Arm64BaselineCompiler.CompileModule(module);
        else
            throw new PlatformNotSupportedException($"Unsupported architecture {RuntimeInformation.ProcessArchitecture}.");

        var compiled = CompiledModule.CreateNative(
            module,
            helpers,
            image,
            retainIr: options.RetainIr,
            moduleState: options.ModuleState,
            arena: options.CodeArena?.Inner);
        if (startTimestamp != 0)
            JitMetrics.RecordCompileDuration(Stopwatch.GetElapsedTime(startTimestamp).TotalMilliseconds, isNative: true);
        return compiled;
#else
        throw new PlatformNotSupportedException("Native JIT is not supported on netstandard2.0.");
#endif
    }

    /// <summary>
    /// Asynchronously verifies and compiles <paramref name="module"/> into a <see cref="CompiledModule"/>.
    /// On <c>browser-wasm</c>, automatically initializes the Wasm bridge if needed and uses asynchronous
    /// <c>WebAssembly.instantiate</c> to bypass browser main-thread synchronous module size limits (such as Chrome's 4 KB cap).
    /// On desktop and server platforms (x64/ARM64/Interpreter), completes synchronously without allocating a <see cref="Task"/>.
    /// </summary>
    /// <param name="module">The immutable IR module produced by <see cref="IrModuleBuilder.Build"/>.</param>
    /// <param name="helpers">Optional <see cref="HostHelperRegistry"/> supplying managed callbacks.</param>
    /// <param name="backend">The target execution backend (<see cref="JitBackendKind.Auto"/> by default).</param>
    /// <returns>A <see cref="ValueTask{TResult}"/> yielding the compiled <see cref="CompiledModule"/>.</returns>
    public static ValueTask<CompiledModule> CompileAsync(
        IrModule module,
        HostHelperRegistry? helpers = null,
        JitBackendKind backend = JitBackendKind.Auto)
        => CompileAsync(module, helpers, new CompilationOptions { Backend = backend });

    /// <summary>
    /// Asynchronously verifies and compiles <paramref name="module"/> with the given <paramref name="options"/>.
    /// </summary>
    /// <param name="module">The immutable IR module produced by <see cref="IrModuleBuilder.Build"/>.</param>
    /// <param name="options">Compilation options controlling backend selection, IR retention, module state, and code arena.</param>
    /// <returns>A <see cref="ValueTask{TResult}"/> yielding the compiled <see cref="CompiledModule"/>.</returns>
    public static ValueTask<CompiledModule> CompileAsync(IrModule module, CompilationOptions options)
        => CompileAsync(module, helpers: null, options);

    /// <summary>
    /// Asynchronously verifies and compiles <paramref name="module"/> with the given <paramref name="helpers"/> and <paramref name="options"/>.
    /// On <c>browser-wasm</c>, uses asynchronous <c>WebAssembly.instantiate</c> with no module size cap;
    /// on all other platforms, delegates synchronously to <see cref="Compile(IrModule, HostHelperRegistry?, CompilationOptions)"/>.
    /// </summary>
    /// <param name="module">The immutable IR module produced by <see cref="IrModuleBuilder.Build"/>.</param>
    /// <param name="helpers">Optional <see cref="HostHelperRegistry"/> supplying managed callbacks.</param>
    /// <param name="options">Compilation options controlling backend selection, IR retention, module state, and code arena.</param>
    /// <returns>A <see cref="ValueTask{TResult}"/> yielding the compiled <see cref="CompiledModule"/>.</returns>
    public static ValueTask<CompiledModule> CompileAsync(
        IrModule module,
        HostHelperRegistry? helpers,
        CompilationOptions options)
    {
#if NET8_0_OR_GREATER
        if (!OperatingSystem.IsBrowser() || options.Backend == JitBackendKind.Interpreter)
            return new ValueTask<CompiledModule>(Compile(module, helpers, options));

        return CompileBrowserWasmAsync(module, helpers, options);
#else
        return new ValueTask<CompiledModule>(Compile(module, helpers, options));
#endif
    }

#if NET8_0_OR_GREATER
    [System.Runtime.Versioning.SupportedOSPlatform("browser")]
    private static async ValueTask<CompiledModule> CompileBrowserWasmAsync(
        IrModule module,
        HostHelperRegistry? helpers,
        CompilationOptions options)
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

        if (options.Backend is not (JitBackendKind.Auto or JitBackendKind.NativeJit))
            throw new ArgumentOutOfRangeException(nameof(options), $"Unknown backend: {options.Backend}");

        bool ready = WasmBrowserRuntime.IsReady || await WasmBrowserRuntime.InitializeAsync().ConfigureAwait(false);
        if (!ready)
        {
            if (options.Backend == JitBackendKind.NativeJit)
                throw new PlatformNotSupportedException($"Native WebAssembly JIT is not supported in this browser runtime ({RuntimeInformation.OSDescription}).");

            if (!MicroJitFeatureSwitches.IsInterpreterEnabled)
                throw MicroJitFeatureSwitches.CreateInterpreterDisabledException();
            var interpreted = CompiledModule.CreateInterpreted(module, helpers, options.ModuleState);
            if (startTimestamp != 0)
                JitMetrics.RecordCompileDuration(Stopwatch.GetElapsedTime(startTimestamp).TotalMilliseconds, isNative: false);
            return interpreted;
        }

        var wasmImage = WasmBaselineCompiler.CompileModule(module);
        var instantiated = await WasmBrowserRuntime.InstantiateAsync(wasmImage).ConfigureAwait(false);
        var compiled = CompiledModule.CreateWasm(
            module,
            helpers,
            instantiated,
            retainIr: options.RetainIr,
            moduleState: options.ModuleState);
        if (startTimestamp != 0)
            JitMetrics.RecordCompileDuration(Stopwatch.GetElapsedTime(startTimestamp).TotalMilliseconds, isNative: true);
        return compiled;
    }
#endif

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
#if NET8_0_OR_GREATER
        ArgumentNullException.ThrowIfNull(module);
#else
        NetStandardPolyfills.ThrowIfNull(module, nameof(module));
#endif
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
#if NET8_0_OR_GREATER
        ArgumentNullException.ThrowIfNull(module);
#else
        NetStandardPolyfills.ThrowIfNull(module, nameof(module));
#endif
        IrVerifier.Verify(module);
        return Arm64BaselineCompiler.CompileModule(module).MachineCode;
    }

    /// <summary>
    /// Verifies and compiles <paramref name="module"/> to a spec-compliant WebAssembly 2.0 binary module (<c>.wasm</c>)
    /// without instantiating it. Usable on any platform for inspection, ahead-of-time serialization, or execution
    /// in any WebAssembly host (browsers, Node.js, Wasmtime).
    /// </summary>
    /// <param name="module">The IR module to compile.</param>
    /// <returns>The emitted WebAssembly 2.0 binary module bytes starting with <c>\0asm\x01\0\0\0</c>.</returns>
    public static byte[] EmitWasmModule(IrModule module)
    {
#if NET8_0_OR_GREATER
        ArgumentNullException.ThrowIfNull(module);
#else
        NetStandardPolyfills.ThrowIfNull(module, nameof(module));
#endif
        IrVerifier.Verify(module);
        return WasmBaselineCompiler.CompileModule(module).WasmBytes;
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

    private readonly IrModule? _irModule;
    private readonly string[] _functionNames;
    private readonly IrFunctionSignature[] _functionSignatures;
    private readonly int _dataCount;
    private readonly HostHelperRegistry? _helpers;
    private readonly object? _moduleState;
#if NET8_0_OR_GREATER
    private readonly ExecutableCodeBlock? _codeBlock;
    private readonly WasmModuleHandle? _wasmHandle;
    private readonly int[]? _funcOffsets;
    private readonly nint[]? _directF64Pointers;
    private readonly bool[] _isPureAcyclicLeaf;
#endif

    // Unmanaged pinned storage for constant data & function pointer table (freed ONLY when refcount hits 0!)
    private void* _unmanagedAllocation;
    private NativeDataDescriptor* _nativeDataDescriptors;
    private byte* _nativeDataArena;
#if NET8_0_OR_GREATER
    private nint* _nativeFuncPointers;
#endif
    private long _unmanagedBytesAllocated;

    private int _state = 1; // Bit 31 = disposed, Bits 0..30 = ref count (1 for module owner)
    private int _statsTracked;

#if NET8_0_OR_GREATER
    private bool IsNativeBacked => _codeBlock is not null || _wasmHandle is not null;
#else
    private bool IsNativeBacked => false;
#endif

    /// <summary>
    /// Gets the backend actually executing functions in this module (<see cref="JitBackendKind.NativeJit"/> or <see cref="JitBackendKind.Interpreter"/>).
    /// </summary>
    public JitBackendKind ActiveBackend => IsNativeBacked ? JitBackendKind.NativeJit : JitBackendKind.Interpreter;

    /// <summary>
    /// Gets the total size of the emitted native machine code (or WebAssembly module) in bytes, or <c>0</c> when running in interpreter mode.
    /// </summary>
    public int MachineCodeBytes =>
#if NET8_0_OR_GREATER
        _codeBlock?.CodeLength ?? _wasmHandle?.WasmByteLength ?? 0;
#else
        0;
#endif

    /// <summary>
    /// Gets a value indicating whether <see cref="Dispose"/> has been called on this module.
    /// </summary>
    public bool IsDisposed => (Volatile.Read(ref _state) & DisposedFlag) != 0;

    /// <summary>
    /// Gets the number of currently active execution leases (in-flight calls and open <see cref="ExecutionSession"/> instances).
    /// </summary>
    public int ActiveExecutionCount => Math.Max(0, (Volatile.Read(ref _state) & RefCountMask) - (IsDisposed ? 0 : 1));

    /// <summary>
    /// Gets a value indicating whether the verified <see cref="Ir.IrModule"/> was retained on this module.
    /// Always <see langword="true"/> when <see cref="ActiveBackend"/> is <see cref="JitBackendKind.Interpreter"/>,
    /// and <see langword="false"/> when compiled natively with <see cref="CompilationOptions.RetainIr"/> set to <see langword="false"/>.
    /// </summary>
    public bool HasRetainedIr => _irModule is not null;

    /// <summary>
    /// Gets the verified <see cref="Ir.IrModule"/> from which this compiled module was produced.
    /// </summary>
    /// <exception cref="InvalidOperationException">
    /// Thrown if this module was compiled natively with <see cref="CompilationOptions.RetainIr"/> set to <see langword="false"/>.
    /// Use <see cref="HasRetainedIr"/> or <see cref="TryGetIrModule"/> to check safely.
    /// </exception>
    public IrModule IrModule => _irModule ?? throw new InvalidOperationException(
        "The IR module was released after native compilation because CompilationOptions.RetainIr was set to false.");

    /// <summary>
    /// Attempts to retrieve the verified <see cref="Ir.IrModule"/> if it was retained after compilation.
    /// </summary>
    /// <param name="module">When this method returns <see langword="true"/>, contains the retained <see cref="Ir.IrModule"/>.</param>
    /// <returns><see langword="true"/> if the IR was retained; otherwise <see langword="false"/>.</returns>
    public bool TryGetIrModule([NotNullWhen(true)] out IrModule? module)
    {
        module = _irModule;
        return module is not null;
    }

    /// <summary>
    /// Gets the optional immutable per-module state supplied via <see cref="CompilationOptions.ModuleState"/>.
    /// </summary>
    public object? ModuleState => _moduleState;

#if NET8_0_OR_GREATER
    private CompiledModule(
        IrModule irModule,
        HostHelperRegistry? helpers,
        ExecutableCodeBlock? codeBlock,
        WasmModuleHandle? wasmHandle,
        int[]? funcOffsets,
        int[]? directF64Offsets,
        nint[]? wasmStandardPtrs,
        nint[]? wasmDirectF64Ptrs,
        bool retainIr,
        object? moduleState)
    {
        int fnCount = irModule.Functions.Length;
        _functionNames = new string[fnCount];
        _functionSignatures = new IrFunctionSignature[fnCount];
        for (int i = 0; i < fnCount; i++)
        {
            _functionNames[i] = irModule.Functions[i].Name;
            _functionSignatures[i] = irModule.Functions[i].Signature;
        }
        _dataCount = irModule.ConstData.Length;

        _helpers = helpers;
        _moduleState = moduleState;
        _codeBlock = codeBlock;
        _wasmHandle = wasmHandle;
        _funcOffsets = funcOffsets;
        _isPureAcyclicLeaf = ComputePureAcyclicLeafFlags(irModule, directF64Offsets, wasmDirectF64Ptrs);

        if (codeBlock is not null && directF64Offsets is not null)
        {
            nint baseAddr = codeBlock.BaseAddress;
            _directF64Pointers = new nint[directF64Offsets.Length];
            for (int i = 0; i < directF64Offsets.Length; i++)
            {
                if (directF64Offsets[i] >= 0)
                    _directF64Pointers[i] = baseAddr + directF64Offsets[i];
            }
        }
        else if (wasmDirectF64Ptrs is not null)
        {
            _directF64Pointers = wasmDirectF64Ptrs;
        }

        AllocateUnmanagedTables(irModule, wasmStandardPtrs);

        // Interpreter always needs the IR at runtime; native/Wasm modules can drop the IR graph to save GC heap.
        _irModule = (!IsNativeBacked || retainIr) ? irModule : null;

        JitMemoryTracker.OnModuleCreated(MachineCodeBytes, _unmanagedBytesAllocated);
        _statsTracked = 1;
    }

    internal bool HasDirectF64FastPath(int funcIndex)
        => _directF64Pointers is not null && _directF64Pointers[funcIndex] != 0;

    private static bool[] ComputePureAcyclicLeafFlags(IrModule module, int[]? directF64Offsets, nint[]? wasmDirectF64Ptrs)
    {
        bool hasHardwareFloorCeil = !X86Base.X64.IsSupported || Sse41.IsSupported;
        var flags = new bool[module.Functions.Length];
        for (int f = 0; f < module.Functions.Length; f++)
        {
            flags[f] = (directF64Offsets is not null && directF64Offsets[f] >= 0)
                || (wasmDirectF64Ptrs is not null && wasmDirectF64Ptrs[f] != 0)
                || DirectF64AbiAnalyzer.IsPureAcyclicLeaf(module.Functions[f], hasHardwareFloorCeil);
        }
        return flags;
    }

    internal static CompiledModule CreateInterpreted(IrModule module, HostHelperRegistry? helpers, object? moduleState = null)
        => new(module, helpers, null, null, null, null, null, null, retainIr: true, moduleState);

    internal static CompiledModule CreateNative(
        IrModule module,
        HostHelperRegistry? helpers,
        CompiledNativeImage image,
        bool retainIr = true,
        object? moduleState = null,
        ExecutableCodeArena? arena = null)
    {
        var block = ExecutableCodeBlock.AllocateAndSeal(image.CodeSpan, arena);
        try
        {
            return new CompiledModule(module, helpers, block, null, image.FunctionOffsets, image.DirectF64Offsets, null, null, retainIr, moduleState);
        }
        catch
        {
            block.Dispose();
            throw;
        }
    }

    internal static CompiledModule CreateWasm(
        IrModule module,
        HostHelperRegistry? helpers,
        WasmInstantiatedModule instantiated,
        bool retainIr = true,
        object? moduleState = null)
    {
        try
        {
            return new CompiledModule(
                module,
                helpers,
                codeBlock: null,
                wasmHandle: instantiated.Handle,
                funcOffsets: null,
                directF64Offsets: null,
                wasmStandardPtrs: instantiated.StandardPointers,
                wasmDirectF64Ptrs: instantiated.DirectF64Pointers,
                retainIr: retainIr,
                moduleState: moduleState);
        }
        catch
        {
            instantiated.Handle.Dispose();
            throw;
        }
    }

    private void AllocateUnmanagedTables(IrModule irModule, nint[]? wasmStandardPtrs)
    {
        nuint arenaBytes = 0;
        nuint descBytes = 0;
        int dataCount = irModule.ConstData.Length;
        if (dataCount > 0)
        {
            for (int i = 0; i < dataCount; i++)
                arenaBytes += (nuint)((irModule.ConstData[i].Length + 15) & ~15);
            if (arenaBytes == 0) arenaBytes = 16;
            descBytes = (nuint)(((dataCount * sizeof(NativeDataDescriptor)) + 15) & ~15);
        }

        int funcPtrCount = 0;
        if (_codeBlock is not null && _funcOffsets is not null && _funcOffsets.Length > 0)
        {
            for (int i = 0; i < _funcOffsets.Length; i++)
            {
                if (_funcOffsets[i] >= 0)
                {
                    funcPtrCount = _funcOffsets.Length;
                    break;
                }
            }
        }
        else if (_wasmHandle is not null && wasmStandardPtrs is not null && wasmStandardPtrs.Length > 0)
        {
            for (int i = 0; i < wasmStandardPtrs.Length; i++)
            {
                if (wasmStandardPtrs[i] != 0)
                {
                    funcPtrCount = wasmStandardPtrs.Length;
                    break;
                }
            }
        }

        nuint funcPtrBytes = (nuint)(funcPtrCount * sizeof(nint));
        nuint logicalBytes = arenaBytes + descBytes + funcPtrBytes;
        if (logicalBytes == 0)
        {
            _unmanagedBytesAllocated = 0;
            return;
        }

        nuint alignPad = arenaBytes > 0 ? (nuint)15 : 0;
        void* raw = NativeMemory.Alloc(logicalBytes + alignPad);
        _unmanagedAllocation = raw;
        _unmanagedBytesAllocated = (long)logicalBytes;

        byte* ptr = arenaBytes > 0
            ? (byte*)(((nuint)raw + 15) & ~(nuint)15)
            : (byte*)raw;

        if (dataCount > 0)
        {
            _nativeDataArena = ptr;
            _nativeDataDescriptors = (NativeDataDescriptor*)(ptr + arenaBytes);

            nuint cursor = 0;
            for (int i = 0; i < dataCount; i++)
            {
                var blob = irModule.ConstData[i];
                byte* dst = _nativeDataArena + cursor;
                int alignedLen = (blob.Length + 15) & ~15;
                if (blob.Length > 0)
                    blob.AsSpan().CopyTo(new Span<byte>(dst, blob.Length));
                if (alignedLen > blob.Length)
                    new Span<byte>(dst + blob.Length, alignedLen - blob.Length).Clear();
                _nativeDataDescriptors[i] = new NativeDataDescriptor { Ptr = dst, ByteLength = blob.Length };
                cursor += (nuint)alignedLen;
            }
            if (cursor == 0)
                new Span<byte>(_nativeDataArena, 16).Clear();

            ptr += arenaBytes + descBytes;
        }

        if (funcPtrCount > 0)
        {
            _nativeFuncPointers = (nint*)ptr;
            if (_codeBlock is not null && _funcOffsets is not null)
            {
                nint baseAddr = _codeBlock.BaseAddress;
                for (int i = 0; i < funcPtrCount; i++)
                    _nativeFuncPointers[i] = _funcOffsets[i] >= 0 ? (baseAddr + _funcOffsets[i]) : 0;
            }
            else if (wasmStandardPtrs is not null)
            {
                for (int i = 0; i < funcPtrCount; i++)
                    _nativeFuncPointers[i] = wasmStandardPtrs[i];
            }
        }
    }
#else
    private CompiledModule(IrModule irModule, HostHelperRegistry? helpers, object? moduleState)
    {
        int fnCount = irModule.Functions.Length;
        _functionNames = new string[fnCount];
        _functionSignatures = new IrFunctionSignature[fnCount];
        for (int i = 0; i < fnCount; i++)
        {
            _functionNames[i] = irModule.Functions[i].Name;
            _functionSignatures[i] = irModule.Functions[i].Signature;
        }
        _dataCount = irModule.ConstData.Length;
        _helpers = helpers;
        _moduleState = moduleState;
        _irModule = irModule;

        AllocateUnmanagedDataNetStandard(irModule);

        JitMemoryTracker.OnModuleCreated(0, _unmanagedBytesAllocated);
        _statsTracked = 1;
    }

    internal bool HasDirectF64FastPath(int funcIndex) => false;

    internal static CompiledModule CreateInterpreted(IrModule module, HostHelperRegistry? helpers, object? moduleState = null)
        => new(module, helpers, moduleState);

    private void AllocateUnmanagedDataNetStandard(IrModule irModule)
    {
        int dataCount = irModule.ConstData.Length;
        if (dataCount == 0)
        {
            _unmanagedBytesAllocated = 0;
            return;
        }

        nuint arenaBytes = 0;
        for (int i = 0; i < dataCount; i++)
            arenaBytes += (nuint)((irModule.ConstData[i].Length + 15) & ~15);
        if (arenaBytes == 0) arenaBytes = 16;

        nuint descBytes = (nuint)(((dataCount * sizeof(NativeDataDescriptor)) + 15) & ~15);
        nuint logicalBytes = arenaBytes + descBytes;

        void* raw = NetStandardPolyfills.Alloc(logicalBytes + 15);
        _unmanagedAllocation = raw;
        _unmanagedBytesAllocated = (long)logicalBytes;

        byte* ptr = (byte*)(((nuint)raw + 15) & ~(nuint)15);
        _nativeDataArena = ptr;
        _nativeDataDescriptors = (NativeDataDescriptor*)(ptr + arenaBytes);

        nuint cursor = 0;
        for (int i = 0; i < dataCount; i++)
        {
            var blob = irModule.ConstData[i];
            byte* dst = _nativeDataArena + cursor;
            int alignedLen = (blob.Length + 15) & ~15;
            if (blob.Length > 0)
                blob.AsSpan().CopyTo(new Span<byte>(dst, blob.Length));
            if (alignedLen > blob.Length)
                new Span<byte>(dst + blob.Length, alignedLen - blob.Length).Clear();
            _nativeDataDescriptors[i] = new NativeDataDescriptor { Ptr = dst, ByteLength = blob.Length };
            cursor += (nuint)alignedLen;
        }
        if (cursor == 0)
            new Span<byte>(_nativeDataArena, 16).Clear();
    }
#endif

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
        if ((uint)funcId.Index >= (uint)_functionSignatures.Length)
            throw new ArgumentOutOfRangeException(nameof(funcId));
        return new CompiledFunction(this, funcId.Index, _functionSignatures[funcId.Index]);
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
        for (int i = 0; i < _functionNames.Length; i++)
        {
            if (_functionNames[i] == name)
                return new CompiledFunction(this, i, _functionSignatures[i]);
        }
        throw new KeyNotFoundException($"Function '{name}' not found in compiled module.");
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal ModuleExecutionLease EnterExecution()
    {
        EnterExecutionCore();
        return new ModuleExecutionLease(this);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void EnterExecutionCore()
    {
        int cur = Volatile.Read(ref _state);
        if (cur > 0 && Interlocked.CompareExchange(ref _state, cur + 1, cur) == cur)
            return;
        EnterExecutionSlow();
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void EnterExecutionSlow()
    {
        while (true)
        {
            int cur = Volatile.Read(ref _state);
            if ((cur & DisposedFlag) != 0 || (cur & RefCountMask) == 0)
                throw new ObjectDisposedException(nameof(CompiledModule), "Cannot invoke a function on a disposed CompiledModule.");
            if (Interlocked.CompareExchange(ref _state, cur + 1, cur) == cur)
                return;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void ReleaseExecution()
    {
        int cur = Volatile.Read(ref _state);
        if (cur > 1 && Interlocked.CompareExchange(ref _state, cur - 1, cur) == cur)
            return;
        ReleaseExecutionSlow();
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void ReleaseExecutionSlow()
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
#if NET8_0_OR_GREATER
        _codeBlock?.Dispose();
        _wasmHandle?.Dispose();

        if (_unmanagedAllocation is not null)
        {
            _nativeDataDescriptors = null;
            _nativeDataArena = null;
            _nativeFuncPointers = null;
            NativeMemory.Free(_unmanagedAllocation);
            _unmanagedAllocation = null;
        }
#else
        if (_unmanagedAllocation is not null)
        {
            _nativeDataDescriptors = null;
            _nativeDataArena = null;
            NetStandardPolyfills.Free(_unmanagedAllocation);
            _unmanagedAllocation = null;
        }
#endif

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

    internal long ExecuteScalar(long arg0, long arg1, long arg2, long arg3, ExecutionOptions options, object? callState = null)
        => ExecuteRaw(0, null, 0, arg0, arg1, arg2, arg3, options, null, callState);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal double ExecuteF64(
        int funcIndex,
        double arg0,
        double arg1,
        double arg2,
        double arg3,
        ExecutionOptions? options,
        HandleTable? handleTable = null,
        object? callState = null)
    {
#if NET8_0_OR_GREATER
        if (_directF64Pointers is not null)
        {
            nint directPtr = _directF64Pointers[funcIndex];
            if (directPtr != 0)
            {
                // Direct-F64 native code is provably trap-free and cannot throw managed exceptions.
                EnterExecutionCore();
                double res = ((delegate* unmanaged[SuppressGCTransition]<double, double, double, double, double>)directPtr)(arg0, arg1, arg2, arg3);
                ReleaseExecution();
                return res;
            }
        }
#endif

        return ExecuteF64Fallback(funcIndex, arg0, arg1, arg2, arg3, options, handleTable, callState);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private double ExecuteF64Fallback(
        int funcIndex,
        double arg0,
        double arg1,
        double arg2,
        double arg3,
        ExecutionOptions? options,
        HandleTable? handleTable,
        object? callState)
    {
        long bits = ExecuteRaw(
            funcIndex, null, 0,
            BitConverter.DoubleToInt64Bits(arg0),
            BitConverter.DoubleToInt64Bits(arg1),
            BitConverter.DoubleToInt64Bits(arg2),
            BitConverter.DoubleToInt64Bits(arg3),
            options ?? ExecutionOptions.Default, handleTable, callState);
        return BitConverter.Int64BitsToDouble(bits);
    }

    internal long ExecuteWithHandles(HandleTable handles, long arg0, long arg1, long arg2, long arg3, ExecutionOptions options, object? callState = null)
        => ExecuteRaw(0, null, 0, arg0, arg1, arg2, arg3, options, handles, callState);

    internal long ExecuteRaw(
        int funcIndex,
        NativeBufferDescriptor* buffers,
        int bufferCount,
        long arg0,
        long arg1,
        long arg2,
        long arg3,
        ExecutionOptions options,
        HandleTable? handleTable,
        object? callState = null)
    {
#if NET8_0_OR_GREATER
        if (_directF64Pointers is not null)
        {
            nint directPtr = _directF64Pointers[funcIndex];
            if (directPtr != 0 && _codeBlock is not null)
            {
                EnterExecutionCore();
                double directRes = ((delegate* unmanaged[SuppressGCTransition]<double, double, double, double, double>)directPtr)(
                    BitConverter.Int64BitsToDouble(arg0),
                    BitConverter.Int64BitsToDouble(arg1),
                    BitConverter.Int64BitsToDouble(arg2),
                    BitConverter.Int64BitsToDouble(arg3));
                ReleaseExecution();
                return BitConverter.DoubleToInt64Bits(directRes);
            }
        }

        if (_codeBlock is not null && _nativeFuncPointers is not null && (_helpers is null || _helpers.Count == 0))
        {
            var ctx = new NativeExecContext
            {
                Fuel = options.Fuel > 0 ? options.Fuel : 1_000_000,
                TrapCode = 0,
                RecursionDepth = 0,
                MaxRecursionDepth = options.MaxRecursionDepth > 0 ? options.MaxRecursionDepth : 256,
                BufferCount = bufferCount,
                Buffers = buffers,
                DataCount = _dataCount,
                HelperCount = 0,
                Data = _nativeDataDescriptors,
                BuiltInHelpers = BuiltInRuntimeHelpers.NativeTablePtr,
                LocalFunctions = _nativeFuncPointers,
                ManagedStateHandle = 0,
            };

            EnterExecutionCore();
            nint fnPtr = _nativeFuncPointers[funcIndex];
            long fastResult = _isPureAcyclicLeaf[funcIndex]
                ? ((delegate* unmanaged[SuppressGCTransition]<NativeExecContext*, long, long, long, long, long>)fnPtr)(&ctx, arg0, arg1, arg2, arg3)
                : InvokeStandardWithGcTransition(fnPtr, &ctx, arg0, arg1, arg2, arg3);
            ReleaseExecution();

            if (ctx.TrapCode != 0)
                ThrowTrapCode(ctx.TrapCode);

            return fastResult;
        }
#endif

        return ExecuteRawSlow(funcIndex, buffers, bufferCount, arg0, arg1, arg2, arg3, options, handleTable, callState);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void ThrowTrapCode(int trapCode) => throw new JitTrapException((TrapKind)trapCode);

    [MethodImpl(MethodImplOptions.NoInlining)]
    private long ExecuteRawSlow(
        int funcIndex,
        NativeBufferDescriptor* buffers,
        int bufferCount,
        long arg0,
        long arg1,
        long arg2,
        long arg3,
        ExecutionOptions options,
        HandleTable? handleTable,
        object? callState)
    {
#if NET8_0_OR_GREATER
        if (_directF64Pointers is not null)
        {
            nint directPtr = _directF64Pointers[funcIndex];
            if (directPtr != 0)
            {
                using var directLease = EnterExecution();
                double directRes = ((delegate* unmanaged[SuppressGCTransition]<double, double, double, double, double>)directPtr)(
                    BitConverter.Int64BitsToDouble(arg0),
                    BitConverter.Int64BitsToDouble(arg1),
                    BitConverter.Int64BitsToDouble(arg2),
                    BitConverter.Int64BitsToDouble(arg3));
                return BitConverter.DoubleToInt64Bits(directRes);
            }
        }
#endif

        using var lease = EnterExecution();

        bool hasUserHelpers = _helpers is not null && _helpers.Count > 0;
        bool needsHost = hasUserHelpers || !IsNativeBacked;
        ExecutionHost? host = null;
        bool wasReused = false;
        if (needsHost)
            host = ExecutionHost.Acquire(handleTable, _helpers, _moduleState, callState, out wasReused);

        TrapKind trap = TrapKind.None;
        Exception? hostException = null;
        long result;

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
                DataCount = _dataCount,
                HelperCount = _helpers?.Count ?? 0,
                Data = _nativeDataDescriptors,
#if NET8_0_OR_GREATER
                BuiltInHelpers = _codeBlock is not null
                    ? BuiltInRuntimeHelpers.NativeTablePtr
                    : (_wasmHandle is not null ? null : BuiltInRuntimeHelpers.ManagedTablePtr),
                LocalFunctions = _nativeFuncPointers,
#else
                BuiltInHelpers = null,
                LocalFunctions = null,
#endif
                ManagedStateHandle = 0,
            };

#if NET8_0_OR_GREATER
            if (IsNativeBacked && _nativeFuncPointers is not null)
            {
                nint fnPtr = _nativeFuncPointers[funcIndex];
                result = _isPureAcyclicLeaf[funcIndex]
                    ? ((delegate* unmanaged[SuppressGCTransition]<NativeExecContext*, long, long, long, long, long>)fnPtr)(&ctx, arg0, arg1, arg2, arg3)
                    : InvokeStandardWithGcTransition(fnPtr, &ctx, arg0, arg1, arg2, arg3);
            }
            else if (MicroJitFeatureSwitches.IsInterpreterEnabled)
            {
                result = IrInterpreter.Execute(_irModule!, funcIndex, &ctx, host!, arg0, arg1, arg2, arg3);
            }
            else
            {
                throw MicroJitFeatureSwitches.CreateInterpreterDisabledException();
            }
#else
            result = IrInterpreter.Execute(_irModule!, funcIndex, &ctx, host!, arg0, arg1, arg2, arg3);
#endif

            if (ctx.TrapCode != 0)
            {
                trap = (TrapKind)ctx.TrapCode;
                if (trap == TrapKind.HostException)
                    hostException = host?.CapturedException;
            }
        }
        finally
        {
            host?.Release(wasReused);
        }

        if (trap != TrapKind.None)
        {
            if (hostException is not null)
                ExceptionDispatchInfo.Capture(hostException).Throw();
            throw new JitTrapException(trap);
        }

        return result;
    }

    /// <summary>
    /// Creates a stack-scoped <see cref="ExecutionSession"/> holding a single ref-count lease for repeated
    /// low-overhead invocations of <paramref name="funcId"/>.
    /// </summary>
    /// <param name="funcId">The function identifier to bind.</param>
    /// <param name="options">Optional fuel and recursion limits; defaults to <see cref="ExecutionOptions.Default"/>.</param>
    /// <param name="handles">Optional <see cref="HandleTable"/> exposed to registered host helpers.</param>
    /// <param name="callState">Optional per-session state exposed to host helpers via <see cref="ExecutionHost.CallState"/>.</param>
    /// <returns>A disposable <see cref="ExecutionSession"/> bound to the target function.</returns>
    public ExecutionSession CreateSession(FuncId funcId, ExecutionOptions? options = null, HandleTable? handles = null, object? callState = null)
    {
        if ((uint)funcId.Index >= (uint)_functionSignatures.Length)
            throw new ArgumentOutOfRangeException(nameof(funcId));
        return CreateSessionCore(funcId.Index, options ?? ExecutionOptions.Default, handles, callState);
    }

    /// <summary>
    /// Creates a stack-scoped <see cref="ExecutionSession"/> holding a single ref-count lease for repeated
    /// low-overhead invocations of the function named <paramref name="functionName"/>.
    /// </summary>
    /// <param name="functionName">The function name to bind.</param>
    /// <param name="options">Optional fuel and recursion limits; defaults to <see cref="ExecutionOptions.Default"/>.</param>
    /// <param name="handles">Optional <see cref="HandleTable"/> exposed to registered host helpers.</param>
    /// <param name="callState">Optional per-session state exposed to host helpers via <see cref="ExecutionHost.CallState"/>.</param>
    /// <returns>A disposable <see cref="ExecutionSession"/> bound to the target function.</returns>
    public ExecutionSession CreateSession(string functionName, ExecutionOptions? options = null, HandleTable? handles = null, object? callState = null)
    {
        for (int i = 0; i < _functionNames.Length; i++)
        {
            if (_functionNames[i] == functionName)
                return CreateSessionCore(i, options ?? ExecutionOptions.Default, handles, callState);
        }
        throw new KeyNotFoundException($"Function '{functionName}' not found in compiled module.");
    }

    internal ExecutionSession CreateSessionCore(int funcIndex, ExecutionOptions options, HandleTable? handles, object? callState = null)
    {
        var lease = EnterExecution();
        try
        {
#if NET8_0_OR_GREATER
            nint fnPtr = (IsNativeBacked && _nativeFuncPointers is not null) ? _nativeFuncPointers[funcIndex] : 0;
#else
            nint fnPtr = 0;
#endif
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
                DataCount = _dataCount,
                HelperCount = _helpers?.Count ?? 0,
                Data = _nativeDataDescriptors,
#if NET8_0_OR_GREATER
                BuiltInHelpers = _codeBlock is not null
                    ? BuiltInRuntimeHelpers.NativeTablePtr
                    : (_wasmHandle is not null ? null : BuiltInRuntimeHelpers.ManagedTablePtr),
                LocalFunctions = _nativeFuncPointers,
#else
                BuiltInHelpers = null,
                LocalFunctions = null,
#endif
                ManagedStateHandle = 0,
            };

#if NET8_0_OR_GREATER
            nint directF64Ptr = _directF64Pointers is not null ? _directF64Pointers[funcIndex] : 0;
            bool isPureLeaf = _isPureAcyclicLeaf[funcIndex];
#else
            nint directF64Ptr = 0;
            bool isPureLeaf = false;
#endif
            bool needsHost = (_helpers is not null && _helpers.Count > 0) || (fnPtr == 0 && directF64Ptr == 0);

            return new ExecutionSession(
                this,
                lease,
                funcIndex,
                fnPtr,
                directF64Ptr,
                isPureLeaf,
                needsHost,
                defaultFuel,
                ctx,
                _helpers,
                handles,
                _moduleState,
                callState);
        }
        catch
        {
            lease.Dispose();
            throw;
        }
    }

#if NET8_0_OR_GREATER
    [MethodImpl(MethodImplOptions.NoInlining)]
    internal static long InvokeStandardWithGcTransition(nint fnPtr, NativeExecContext* ctx, long arg0, long arg1, long arg2, long arg3)
        => ((delegate* unmanaged<NativeExecContext*, long, long, long, long, long>)fnPtr)(ctx, arg0, arg1, arg2, arg3);
#endif

    internal readonly ref struct ModuleExecutionLease
    {
        private readonly CompiledModule _owner;
        internal ModuleExecutionLease(CompiledModule owner) => _owner = owner;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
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
    private nint _directF64Ptr;
    private readonly bool _isPureLeaf;
    private readonly bool _needsHost;
    private readonly long _defaultFuel;
    private NativeExecContext _ctx;
    private readonly HostHelperRegistry? _helpers;
    private HandleTable? _handles;
    private readonly object? _moduleState;
    private object? _callState;
    private bool _disposed;

    internal ExecutionSession(
        CompiledModule module,
        CompiledModule.ModuleExecutionLease lease,
        int funcIndex,
        nint fnPtr,
        nint directF64Ptr,
        bool isPureLeaf,
        bool needsHost,
        long defaultFuel,
        NativeExecContext ctx,
        HostHelperRegistry? helpers,
        HandleTable? handles,
        object? moduleState,
        object? callState)
    {
        _module = module;
        _lease = lease;
        _funcIndex = funcIndex;
        _fnPtr = fnPtr;
        _directF64Ptr = directF64Ptr;
        _isPureLeaf = isPureLeaf;
        _needsHost = needsHost;
        _defaultFuel = defaultFuel;
        _ctx = ctx;
        _helpers = helpers;
        _handles = handles;
        _moduleState = moduleState;
        _callState = callState;
        _disposed = false;
    }

    /// <summary>
    /// Updates the per-call state exposed to host helpers via <see cref="ExecutionHost.CallState"/> for subsequent invocations
    /// on this session.
    /// </summary>
    /// <param name="callState">The new per-call state object, or <see langword="null"/> to clear it.</param>
    public void SetCallState(object? callState) => _callState = callState;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private long InvokeCore(NativeBufferDescriptor* buffers, int bufferCount, long arg0, long arg1, long arg2, long arg3)
    {
        if (_disposed) ThrowDisposed();

#if NET8_0_OR_GREATER
        if (_directF64Ptr != 0)
        {
            double directRes = ((delegate* unmanaged[SuppressGCTransition]<double, double, double, double, double>)_directF64Ptr)(
                BitConverter.Int64BitsToDouble(arg0),
                BitConverter.Int64BitsToDouble(arg1),
                BitConverter.Int64BitsToDouble(arg2),
                BitConverter.Int64BitsToDouble(arg3));
            return BitConverter.DoubleToInt64Bits(directRes);
        }
#endif

        _ctx.Fuel = _defaultFuel;
        _ctx.TrapCode = 0;
        _ctx.RecursionDepth = 0;
        _ctx.BufferCount = bufferCount;
        _ctx.Buffers = buffers;

        var pCtx = (NativeExecContext*)Unsafe.AsPointer(ref _ctx);
#if NET8_0_OR_GREATER
        if (!_needsHost)
        {
            long fastResult = _isPureLeaf
                ? ((delegate* unmanaged[SuppressGCTransition]<NativeExecContext*, long, long, long, long, long>)_fnPtr)(pCtx, arg0, arg1, arg2, arg3)
                : CompiledModule.InvokeStandardWithGcTransition(_fnPtr, pCtx, arg0, arg1, arg2, arg3);

            if (_ctx.TrapCode != 0)
                ThrowTrap(hostException: null);

            return fastResult;
        }
#endif

        return InvokeWithHost(pCtx, arg0, arg1, arg2, arg3);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private long InvokeWithHost(NativeExecContext* pCtx, long arg0, long arg1, long arg2, long arg3)
    {
        var host = ExecutionHost.Acquire(_handles, _helpers, _moduleState, _callState, out bool wasReused);
        Exception? hostException = null;
        long result;

        try
        {
#if NET8_0_OR_GREATER
            if (_fnPtr != 0)
            {
                result = _isPureLeaf
                    ? ((delegate* unmanaged[SuppressGCTransition]<NativeExecContext*, long, long, long, long, long>)_fnPtr)(pCtx, arg0, arg1, arg2, arg3)
                    : CompiledModule.InvokeStandardWithGcTransition(_fnPtr, pCtx, arg0, arg1, arg2, arg3);
            }
            else if (MicroJitFeatureSwitches.IsInterpreterEnabled)
            {
                result = IrInterpreter.Execute(_module.IrModule, _funcIndex, pCtx, host, arg0, arg1, arg2, arg3);
            }
            else
            {
                throw MicroJitFeatureSwitches.CreateInterpreterDisabledException();
            }
#else
            result = IrInterpreter.Execute(_module.IrModule, _funcIndex, pCtx, host, arg0, arg1, arg2, arg3);
#endif

            if (_ctx.TrapCode != 0 && (TrapKind)_ctx.TrapCode == TrapKind.HostException)
                hostException = host.CapturedException;
        }
        finally
        {
            if (_handles is null)
                _handles = host.RawHandles;
            host.Release(wasReused);
        }

        if (_ctx.TrapCode != 0)
            ThrowTrap(hostException);

        return result;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void ThrowDisposed() => throw new ObjectDisposedException(nameof(ExecutionSession));

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void ThrowTrap(Exception? hostException)
    {
        var trap = (TrapKind)_ctx.TrapCode;
        if (trap == TrapKind.HostException && hostException is not null)
            ExceptionDispatchInfo.Capture(hostException).Throw();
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
#if NET8_0_OR_GREATER
        if (_directF64Ptr != 0)
            return ((delegate* unmanaged[SuppressGCTransition]<double, double, double, double, double>)_directF64Ptr)(arg0, arg1, arg2, arg3);
#endif

        return InvokeF64Fallback(arg0, arg1, arg2, arg3);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private double InvokeF64Fallback(double arg0, double arg1, double arg2, double arg3)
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
    /// Releases the module ref-count lease held by this session.
    /// </summary>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _directF64Ptr = 0;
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

    /// <summary>
    /// Gets a value indicating whether this function was compiled with a trap-free, zero-context direct
    /// floating-point register ABI (<c>double(double, double, double, double)</c>) for <see cref="InvokeF64"/>
    /// and <see cref="ExecutionSession.InvokeF64"/>.
    /// </summary>
    public bool UsesDirectF64Abi => _module.HasDirectF64FastPath(_funcIndex);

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
    /// <param name="callState">Optional per-session state exposed to host helpers via <see cref="ExecutionHost.CallState"/>.</param>
    /// <returns>A disposable <see cref="ExecutionSession"/> bound to this function.</returns>
    public ExecutionSession CreateSession(ExecutionOptions? options = null, HandleTable? handles = null, object? callState = null)
        => _module.CreateSessionCore(_funcIndex, options ?? ExecutionOptions.Default, handles, callState);

    /// <summary>
    /// Invokes this function with up to four integer arguments and returns its <see cref="int"/> (<see cref="IrType.I32"/>) result.
    /// </summary>
    /// <param name="arg0">First scalar argument.</param>
    /// <param name="arg1">Second scalar argument.</param>
    /// <param name="arg2">Third scalar argument.</param>
    /// <param name="arg3">Fourth scalar argument.</param>
    /// <param name="options">Optional fuel and recursion limits.</param>
    /// <param name="handles">Optional <see cref="HandleTable"/> for host helpers.</param>
    /// <param name="callState">Optional per-invocation state exposed via <see cref="ExecutionHost.CallState"/>.</param>
    /// <returns>The 32-bit signed integer returned by the function.</returns>
    public unsafe int InvokeI32(long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0, ExecutionOptions? options = null, HandleTable? handles = null, object? callState = null)
        => (int)_module.ExecuteRaw(_funcIndex, null, 0, arg0, arg1, arg2, arg3, options ?? ExecutionOptions.Default, handles, callState);

    /// <summary>
    /// Invokes this function with up to four integer arguments and returns its <see cref="long"/> (<see cref="IrType.I64"/>) result.
    /// </summary>
    /// <param name="arg0">First scalar argument.</param>
    /// <param name="arg1">Second scalar argument.</param>
    /// <param name="arg2">Third scalar argument.</param>
    /// <param name="arg3">Fourth scalar argument.</param>
    /// <param name="options">Optional fuel and recursion limits.</param>
    /// <param name="handles">Optional <see cref="HandleTable"/> for host helpers.</param>
    /// <param name="callState">Optional per-invocation state exposed via <see cref="ExecutionHost.CallState"/>.</param>
    /// <returns>The 64-bit signed integer returned by the function.</returns>
    public unsafe long InvokeI64(long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0, ExecutionOptions? options = null, HandleTable? handles = null, object? callState = null)
        => _module.ExecuteRaw(_funcIndex, null, 0, arg0, arg1, arg2, arg3, options ?? ExecutionOptions.Default, handles, callState);

    /// <summary>
    /// Invokes this function with up to four <see cref="double"/> (<see cref="IrType.F64"/>) arguments and returns its <see cref="double"/> result.
    /// </summary>
    /// <param name="arg0">First floating-point argument.</param>
    /// <param name="arg1">Second floating-point argument.</param>
    /// <param name="arg2">Third floating-point argument.</param>
    /// <param name="arg3">Fourth floating-point argument.</param>
    /// <param name="options">Optional fuel and recursion limits.</param>
    /// <param name="handles">Optional <see cref="HandleTable"/> for host helpers.</param>
    /// <param name="callState">Optional per-invocation state exposed via <see cref="ExecutionHost.CallState"/>.</param>
    /// <returns>The IEEE-754 double-precision result returned by the function.</returns>
    public unsafe double InvokeF64(double arg0 = 0, double arg1 = 0, double arg2 = 0, double arg3 = 0, ExecutionOptions? options = null, HandleTable? handles = null, object? callState = null)
        => _module.ExecuteF64(_funcIndex, arg0, arg1, arg2, arg3, options, handles, callState);

    /// <summary>
    /// Invokes this function with up to four raw 64-bit register arguments and returns the raw 64-bit return register value.
    /// </summary>
    /// <param name="arg0">First raw 64-bit argument.</param>
    /// <param name="arg1">Second raw 64-bit argument.</param>
    /// <param name="arg2">Third raw 64-bit argument.</param>
    /// <param name="arg3">Fourth raw 64-bit argument.</param>
    /// <param name="options">Optional fuel and recursion limits.</param>
    /// <param name="handles">Optional <see cref="HandleTable"/> for host helpers.</param>
    /// <param name="callState">Optional per-invocation state exposed via <see cref="ExecutionHost.CallState"/>.</param>
    /// <returns>The raw 64-bit value returned by the function.</returns>
    public unsafe long InvokeRaw(long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0, ExecutionOptions? options = null, HandleTable? handles = null, object? callState = null)
        => _module.ExecuteRaw(_funcIndex, null, 0, arg0, arg1, arg2, arg3, options ?? ExecutionOptions.Default, handles, callState);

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
    /// <param name="callState">Optional per-invocation state exposed via <see cref="ExecutionHost.CallState"/>.</param>
    /// <returns>The raw 64-bit value returned by the function.</returns>
    public unsafe long InvokeWithReadOnlyChars(
        ReadOnlySpan<char> buf0,
        long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0,
        ExecutionOptions? options = null, HandleTable? handles = null, object? callState = null)
    {
        fixed (char* p0 = buf0)
        {
            var desc = new NativeBufferDescriptor
            {
                Ptr = (byte*)p0,
                ByteLength = buf0.Length * sizeof(char),
                Flags = (uint)BufferFlags.Readable,
            };
            return _module.ExecuteRaw(_funcIndex, &desc, 1, arg0, arg1, arg2, arg3, options ?? ExecutionOptions.Default, handles, callState);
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
    /// <param name="callState">Optional per-invocation state exposed via <see cref="ExecutionHost.CallState"/>.</param>
    /// <returns>The raw 64-bit value returned by the function.</returns>
    public unsafe long InvokeWithReadOnlyBytes(
        ReadOnlySpan<byte> buf0,
        long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0,
        ExecutionOptions? options = null, HandleTable? handles = null, object? callState = null)
    {
        fixed (byte* p0 = buf0)
        {
            var desc = new NativeBufferDescriptor
            {
                Ptr = p0,
                ByteLength = buf0.Length,
                Flags = (uint)BufferFlags.Readable,
            };
            return _module.ExecuteRaw(_funcIndex, &desc, 1, arg0, arg1, arg2, arg3, options ?? ExecutionOptions.Default, handles, callState);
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
    /// <param name="callState">Optional per-invocation state exposed via <see cref="ExecutionHost.CallState"/>.</param>
    /// <returns>The raw 64-bit value returned by the function.</returns>
    public unsafe long InvokeWithBytes(
        Span<byte> buf0,
        long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0,
        ExecutionOptions? options = null, HandleTable? handles = null, object? callState = null)
    {
        fixed (byte* p0 = buf0)
        {
            var desc = new NativeBufferDescriptor
            {
                Ptr = p0,
                ByteLength = buf0.Length,
                Flags = (uint)BufferFlags.ReadWrite,
            };
            return _module.ExecuteRaw(_funcIndex, &desc, 1, arg0, arg1, arg2, arg3, options ?? ExecutionOptions.Default, handles, callState);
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
    /// <param name="callState">Optional per-invocation state exposed via <see cref="ExecutionHost.CallState"/>.</param>
    /// <returns>The raw 64-bit value returned by the function.</returns>
    public unsafe long InvokeWithDoubles(
        ReadOnlySpan<double> buf0,
        long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0,
        ExecutionOptions? options = null, HandleTable? handles = null, object? callState = null)
    {
        fixed (double* p0 = buf0)
        {
            var desc = new NativeBufferDescriptor
            {
                Ptr = (byte*)p0,
                ByteLength = buf0.Length * sizeof(double),
                Flags = (uint)BufferFlags.Readable,
            };
            return _module.ExecuteRaw(_funcIndex, &desc, 1, arg0, arg1, arg2, arg3, options ?? ExecutionOptions.Default, handles, callState);
        }
    }

    /// <summary>
    /// Invokes a function returning <see cref="IrType.F64"/> with a read-only <see cref="double"/> span bound to <c>BufferId(0)</c>.
    /// </summary>
    /// <param name="buf0">Read-only double span exposed as <c>BufferId(0)</c>.</param>
    /// <param name="options">Optional fuel and recursion limits.</param>
    /// <param name="handles">Optional <see cref="HandleTable"/> for host helpers.</param>
    /// <param name="callState">Optional per-invocation state exposed via <see cref="ExecutionHost.CallState"/>.</param>
    /// <returns>The IEEE-754 double-precision result returned by the function.</returns>
    public unsafe double InvokeF64WithDoubles(
        ReadOnlySpan<double> buf0,
        ExecutionOptions? options = null, HandleTable? handles = null, object? callState = null)
    {
        long bits = InvokeWithDoubles(buf0, options: options, handles: handles, callState: callState);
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
    /// <param name="callState">Optional per-invocation state exposed via <see cref="ExecutionHost.CallState"/>.</param>
    /// <returns>The raw 64-bit value returned by the function.</returns>
    public unsafe long InvokeWithCharsReadAndWrite(
        ReadOnlySpan<char> readBuf0,
        Span<char> writeBuf1,
        long arg0 = 0, long arg1 = 0, long arg2 = 0, long arg3 = 0,
        ExecutionOptions? options = null, HandleTable? handles = null, object? callState = null)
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
            return _module.ExecuteRaw(_funcIndex, descs, 2, arg0, arg1, arg2, arg3, options ?? ExecutionOptions.Default, handles, callState);
        }
    }
}
