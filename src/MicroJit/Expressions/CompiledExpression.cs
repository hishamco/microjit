using System.Collections.Immutable;
using System.Diagnostics.CodeAnalysis;
using MicroJit.Ir;
using MicroJit.Runtime;

namespace MicroJit.Expressions;

/// <summary>
/// Disposable handle owning the compiled native code (or IR interpreter state) for a compiled <see cref="JitLambdaExpression"/>.
/// </summary>
/// <remarks>
/// Dispose this instance when the compiled expression is no longer needed to promptly reclaim executable memory slabs.
/// For tight hot loops, call <see cref="CreateSession"/> to amortize ref-count lease acquisition across calls.
/// </remarks>
public class CompiledExpression : IDisposable
{
    private readonly CompiledModule _module;
    private readonly CompiledFunction _function;
    private readonly ExecutionOptions _defaultOptions;

    /// <summary>Gets the underlying <see cref="CompiledModule"/> owning executable code and constant data.</summary>
    public CompiledModule Module => _module;

    /// <summary>Gets the underlying <see cref="CompiledFunction"/> handle for buffer-bound invocations.</summary>
    public CompiledFunction Function => _function;

    /// <summary>Gets the active execution backend (<see cref="JitBackendKind.NativeJit"/> or <see cref="JitBackendKind.Interpreter"/>).</summary>
    public JitBackendKind ActiveBackend => _module.ActiveBackend;

    /// <summary>Gets the emitted native machine code size in bytes, or <c>0</c> in interpreter mode.</summary>
    public int MachineCodeBytes => _module.MachineCodeBytes;

    /// <summary>Gets a value indicating whether the lowered <see cref="Ir.IrModule"/> was retained after compilation.</summary>
    public bool HasRetainedIr => _module.HasRetainedIr;

    /// <summary>Gets the verified <see cref="Ir.IrModule"/> lowered from the expression tree.</summary>
    /// <exception cref="InvalidOperationException">Thrown if compiled natively with <see cref="JitCompileOptions.RetainIr"/> set to <see langword="false"/>.</exception>
    public IrModule IrModule => _module.IrModule;

    /// <summary>Attempts to retrieve the verified <see cref="Ir.IrModule"/> if it was retained after compilation.</summary>
    public bool TryGetIrModule([NotNullWhen(true)] out IrModule? module) => _module.TryGetIrModule(out module);

    /// <summary>Gets the high-level return type of the compiled expression.</summary>
    public JitType ReturnType { get; }

    /// <summary>Gets the ordered high-level parameter types of the compiled expression.</summary>
    public ImmutableArray<JitType> ParameterTypes { get; }

    /// <summary>Gets a value indicating whether this compiled expression has been disposed.</summary>
    public bool IsDisposed => _module.IsDisposed;

    internal CompiledExpression(
        CompiledModule module,
        ExecutionOptions defaultOptions,
        JitType returnType,
        ImmutableArray<JitParameterExpression> parameters)
    {
        _module = module;
        _function = module.GetFunction(new FuncId(0));
        _defaultOptions = defaultOptions;
        ReturnType = returnType;
        if (parameters.IsEmpty)
        {
            ParameterTypes = ImmutableArray<JitType>.Empty;
        }
        else
        {
            var paramTypes = new JitType[parameters.Length];
            for (int i = 0; i < paramTypes.Length; i++)
                paramTypes[i] = parameters[i].Type;
#if NET8_0_OR_GREATER
            ParameterTypes = System.Runtime.InteropServices.ImmutableCollectionsMarshal.AsImmutableArray(paramTypes);
#else
            ParameterTypes = [.. paramTypes];
#endif
        }
    }

    /// <summary>
    /// Creates a stack-scoped <see cref="ExecutionSession"/> holding a single ref-count lease for repeated low-overhead invocations.
    /// </summary>
    /// <param name="options">Optional per-session fuel and recursion limits; defaults to the compile-time <see cref="JitCompileOptions.ExecutionOptions"/>.</param>
    /// <param name="handles">Optional <see cref="HandleTable"/> exposed to host helpers.</param>
    /// <param name="callState">Optional per-session state exposed to host helpers via <see cref="ExecutionHost.CallState"/>.</param>
    /// <returns>A disposable <see cref="ExecutionSession"/>.</returns>
    public ExecutionSession CreateSession(ExecutionOptions? options = null, HandleTable? handles = null, object? callState = null)
        => _module.CreateSession(new FuncId(0), options ?? _defaultOptions, handles, callState);

    /// <summary>Invokes a <see cref="JitType.Void"/> expression with up to 4 raw 64-bit scalar arguments.</summary>
    public void InvokeVoid(long a0 = 0, long a1 = 0, long a2 = 0, long a3 = 0, ExecutionOptions? options = null)
        => _module.ExecuteScalar(a0, a1, a2, a3, options ?? _defaultOptions);

    /// <summary>Invokes a <see cref="JitType.Bool"/> expression with up to 4 raw 64-bit scalar arguments.</summary>
    public bool InvokeBool(long a0 = 0, long a1 = 0, long a2 = 0, long a3 = 0, ExecutionOptions? options = null)
        => _module.ExecuteScalar(a0, a1, a2, a3, options ?? _defaultOptions) != 0;

    /// <summary>Invokes an <see cref="JitType.Int32"/> expression with up to 4 integer arguments.</summary>
    public int InvokeInt32(int a0 = 0, int a1 = 0, int a2 = 0, int a3 = 0, ExecutionOptions? options = null)
        => (int)_module.ExecuteScalar(a0, a1, a2, a3, options ?? _defaultOptions);

    /// <summary>Invokes an <see cref="JitType.Int64"/> expression with up to 4 64-bit integer arguments.</summary>
    public long InvokeInt64(long a0 = 0, long a1 = 0, long a2 = 0, long a3 = 0, ExecutionOptions? options = null)
        => _module.ExecuteScalar(a0, a1, a2, a3, options ?? _defaultOptions);

    /// <summary>Invokes a <see cref="JitType.Double"/> expression with up to 4 double-precision arguments.</summary>
    public double InvokeDouble(double a0 = 0, double a1 = 0, double a2 = 0, double a3 = 0, ExecutionOptions? options = null)
        => _module.ExecuteF64(0, a0, a1, a2, a3, options ?? _defaultOptions);

    /// <summary>Invokes an expression bound to a read-only byte buffer (<see cref="BufferId"/> <c>0</c>), returning <see cref="int"/>.</summary>
    public int InvokeInt32(ReadOnlySpan<byte> buffer0, int a0 = 0, int a1 = 0, int a2 = 0, int a3 = 0, ExecutionOptions? options = null)
    {
        using var session = CreateSession(options);
        return (int)session.InvokeWithReadOnlyBytes(buffer0, a0, a1, a2, a3);
    }

    /// <summary>Invokes an expression bound to a writable byte buffer (<see cref="BufferId"/> <c>0</c>), returning <see cref="int"/>.</summary>
    public int InvokeInt32(Span<byte> buffer0, int a0 = 0, int a1 = 0, int a2 = 0, int a3 = 0, ExecutionOptions? options = null)
    {
        using var session = CreateSession(options);
        return (int)session.InvokeWithBytes(buffer0, a0, a1, a2, a3);
    }

    /// <summary>Invokes an expression bound to a read-only UTF-16 char buffer (<see cref="BufferId"/> <c>0</c>), returning <see cref="int"/>.</summary>
    public int InvokeInt32(ReadOnlySpan<char> buffer0, int a0 = 0, int a1 = 0, int a2 = 0, int a3 = 0, ExecutionOptions? options = null)
    {
        using var session = CreateSession(options);
        return (int)session.InvokeWithReadOnlyChars(buffer0, a0, a1, a2, a3);
    }

    /// <summary>Invokes an expression bound to a read-only UTF-16 char buffer (<see cref="BufferId"/> <c>0</c>), returning <see cref="bool"/>.</summary>
    public bool InvokeBool(ReadOnlySpan<char> buffer0, int a0 = 0, int a1 = 0, int a2 = 0, int a3 = 0, ExecutionOptions? options = null)
    {
        using var session = CreateSession(options);
        return session.InvokeWithReadOnlyChars(buffer0, a0, a1, a2, a3) != 0;
    }

    /// <summary>Marks the underlying <see cref="CompiledModule"/> as disposed and frees native memory once in-flight calls complete.</summary>
    public void Dispose()
    {
        _module.Dispose();
        GC.SuppressFinalize(this);
    }
}

/// <summary>
/// Strongly-typed disposable handle owning compiled native code for a <see cref="JitLambdaExpression{TDelegate}"/>
/// and exposing a cached, zero-reflection <typeparamref name="TDelegate"/> via <see cref="Delegate"/>.
/// </summary>
/// <typeparam name="TDelegate">The compiled CLR delegate type (<c>Action</c> or <c>Func</c>).</typeparam>
public sealed class CompiledExpression<TDelegate> : CompiledExpression
    where TDelegate : Delegate
{
    /// <summary>
    /// Gets the strongly-typed compiled .NET delegate invoking this expression's native machine code (or IR interpreter).
    /// </summary>
    public TDelegate Delegate { get; }

    internal CompiledExpression(
        CompiledModule module,
        ExecutionOptions defaultOptions,
        JitType returnType,
        ImmutableArray<JitParameterExpression> parameters,
        TDelegate compiledDelegate)
        : base(module, defaultOptions, returnType, parameters)
    {
        Delegate = compiledDelegate;
    }
}
