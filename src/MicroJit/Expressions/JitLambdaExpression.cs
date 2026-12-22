using System.Collections.Immutable;
using MicroJit.Ir;
using MicroJit.Runtime;

namespace MicroJit.Expressions;

/// <summary>
/// Represents a parameterized MicroJit expression lambda that can be lowered to <see cref="IrModule"/>
/// or compiled directly into a disposable <see cref="CompiledExpression"/>.
/// </summary>
public class JitLambdaExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType => JitExpressionType.Lambda;

    /// <inheritdoc />
    public override JitType Type => Body.Type;

    /// <summary>Gets the function name emitted into the lowered <see cref="IrModule"/>.</summary>
    public string Name { get; }

    /// <summary>Gets the body expression evaluated when this lambda is invoked.</summary>
    public JitExpression Body { get; }

    /// <summary>Gets the ordered parameters accepted by this lambda (at most 8).</summary>
    public ImmutableArray<JitParameterExpression> Parameters { get; }

    /// <summary>Gets the return <see cref="JitType"/> of this lambda (same as <see cref="Body"/>'s type).</summary>
    public JitType ReturnType => Body.Type;

    internal JitLambdaExpression(string name, JitExpression body, ImmutableArray<JitParameterExpression> parameters)
    {
        Name = name;
        Body = body;
        Parameters = parameters;
    }

    /// <summary>
    /// Creates a new <see cref="JitLambdaExpression"/> if <paramref name="body"/> or <paramref name="parameters"/> changed; otherwise returns this instance.
    /// </summary>
    public virtual JitLambdaExpression Update(JitExpression body, ImmutableArray<JitParameterExpression> parameters)
    {
        if (ReferenceEquals(body, Body) && parameters.Length == Parameters.Length)
        {
            bool same = true;
            for (int i = 0; i < parameters.Length && same; i++)
                same = ReferenceEquals(parameters[i], Parameters[i]);
            if (same) return this;
        }
        return Lambda(Name, body, parameters);
    }

    /// <summary>
    /// Lowers this lambda into a verified, target-independent <see cref="IrModule"/> without compiling to machine code.
    /// </summary>
    /// <param name="options">Optional compile options supplying constant data blobs or host helper signatures.</param>
    /// <returns>The verified <see cref="IrModule"/>.</returns>
    public IrModule ToIrModule(JitCompileOptions? options = null)
        => JitExpressionCompiler.LowerSingleLambda(this, options);

    /// <summary>
    /// Lowers, verifies, and compiles this lambda into a disposable <see cref="CompiledExpression"/>.
    /// </summary>
    /// <param name="options">Optional compilation and execution settings (backend, helpers, const data, fuel/recursion limits).</param>
    /// <returns>A disposable <see cref="CompiledExpression"/> owning the compiled native code.</returns>
    public CompiledExpression Compile(JitCompileOptions? options = null)
    {
        var opts = options ?? new JitCompileOptions();
        var (irModule, helpers) = JitExpressionCompiler.LowerSingleLambdaWithHelpers(this, opts, verify: false);
        var compiled = JitCompiler.Compile(irModule, helpers, opts.ToCompilationOptions());
        return new CompiledExpression(compiled, opts.ExecutionOptions, ReturnType, Parameters);
    }

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitLambda(this);

    /// <inheritdoc />
    public override string ToString() => $"({string.Join(", ", Parameters)}) => {Body}";
}

/// <summary>
/// Represents a strongly-typed <see cref="JitLambdaExpression"/> bound to a specific .NET delegate type <typeparamref name="TDelegate"/>
/// without reflection (100% NativeAOT-compatible).
/// </summary>
/// <typeparam name="TDelegate">The CLR <c>Action</c> or <c>Func</c> delegate type matching this lambda's parameters and return type.</typeparam>
public sealed class JitLambdaExpression<TDelegate> : JitLambdaExpression
    where TDelegate : Delegate
{
    private readonly Func<CompiledModule, ExecutionOptions, TDelegate> _delegateFactory;

    internal JitLambdaExpression(
        string name,
        JitExpression body,
        ImmutableArray<JitParameterExpression> parameters,
        Func<CompiledModule, ExecutionOptions, TDelegate> delegateFactory)
        : base(name, body, parameters)
    {
        _delegateFactory = delegateFactory;
    }

    /// <inheritdoc />
    public override JitLambdaExpression Update(JitExpression body, ImmutableArray<JitParameterExpression> parameters)
    {
        if (ReferenceEquals(body, Body) && parameters.Length == Parameters.Length)
        {
            bool same = true;
            for (int i = 0; i < parameters.Length && same; i++)
                same = ReferenceEquals(parameters[i], Parameters[i]);
            if (same) return this;
        }
        var validated = ValidateLambdaParams(body, parameters);
        if (body.Type != ReturnType || validated.Length != Parameters.Length)
            return new JitLambdaExpression(Name, body, validated);
        for (int i = 0; i < validated.Length; i++)
        {
            if (validated[i].Type != Parameters[i].Type)
                return new JitLambdaExpression(Name, body, validated);
        }
        return new JitLambdaExpression<TDelegate>(Name, body, validated, _delegateFactory);
    }

    /// <summary>
    /// Compiles this lambda into a disposable <see cref="CompiledExpression{TDelegate}"/> exposing both explicit lifetime management
    /// (<see cref="IDisposable"/>), a cached <typeparamref name="TDelegate"/>, and <see cref="CompiledExpression.CreateSession"/>.
    /// </summary>
    /// <param name="options">Optional compilation and execution settings.</param>
    /// <returns>A disposable <see cref="CompiledExpression{TDelegate}"/>.</returns>
    public new CompiledExpression<TDelegate> Compile(JitCompileOptions? options = null)
    {
        var opts = options ?? new JitCompileOptions();
        var (irModule, helpers) = JitExpressionCompiler.LowerSingleLambdaWithHelpers(this, opts, verify: false);
        var compiled = JitCompiler.Compile(irModule, helpers, opts.ToCompilationOptions());
        var del = _delegateFactory(compiled, opts.ExecutionOptions);
        return new CompiledExpression<TDelegate>(compiled, opts.ExecutionOptions, ReturnType, Parameters, del);
    }

    /// <summary>
    /// Compiles this lambda directly into a standard .NET <typeparamref name="TDelegate"/>.
    /// The returned delegate keeps the underlying <see cref="CompiledModule"/> alive until the delegate is garbage-collected.
    /// </summary>
    /// <param name="options">Optional compilation and execution settings.</param>
    /// <returns>A compiled <typeparamref name="TDelegate"/> invoking native x64/ARM64 code (or the IR interpreter).</returns>
    public TDelegate CompileDelegate(JitCompileOptions? options = null)
    {
        var opts = options ?? new JitCompileOptions();
        var (irModule, helpers) = JitExpressionCompiler.LowerSingleLambdaWithHelpers(this, opts, verify: false);
        var compiled = JitCompiler.Compile(irModule, helpers, opts.ToCompilationOptions());
        return _delegateFactory(compiled, opts.ExecutionOptions);
    }
}

/// <summary>
/// Zero-reflection delegate binder supporting common <c>Action</c> and <c>Func</c> delegate types for
/// <see cref="JitExpression.Lambda{TDelegate}(JitExpression, JitParameterExpression[])"/>.
/// </summary>
internal static class JitDelegateBinder
{
    public static Func<CompiledModule, ExecutionOptions, TDelegate> Resolve<TDelegate>(
        JitType returnType,
        ImmutableArray<JitParameterExpression> parameters)
        where TDelegate : Delegate
    {
        // 0 arguments
        if (TryMatch0<TDelegate, bool>(returnType, parameters, out var f0b)) return f0b;
        if (TryMatch0<TDelegate, int>(returnType, parameters, out var f0i)) return f0i;
        if (TryMatch0<TDelegate, long>(returnType, parameters, out var f0l)) return f0l;
        if (TryMatch0<TDelegate, float>(returnType, parameters, out var f0f)) return f0f;
        if (TryMatch0<TDelegate, double>(returnType, parameters, out var f0d)) return f0d;
        if (typeof(TDelegate) == typeof(Action))
        {
            ValidateSignature(returnType, JitType.Void, parameters);
            return static (m, o) => (TDelegate)(Delegate)(Action)(() => m.ExecuteScalar(0, 0, 0, 0, o));
        }

        // 1 argument (homogeneous + common predicates/actions)
        if (TryMatchAction1<TDelegate, bool>(returnType, parameters, out var a1b)) return a1b;
        if (TryMatchAction1<TDelegate, int>(returnType, parameters, out var a1i)) return a1i;
        if (TryMatchAction1<TDelegate, long>(returnType, parameters, out var a1l)) return a1l;
        if (TryMatchAction1<TDelegate, float>(returnType, parameters, out var a1f)) return a1f;
        if (TryMatchAction1<TDelegate, double>(returnType, parameters, out var a1d)) return a1d;

        if (TryMatch1<TDelegate, bool, bool>(returnType, parameters, out var f1bb)) return f1bb;
        if (TryMatch1<TDelegate, int, int>(returnType, parameters, out var f1ii)) return f1ii;
        if (TryMatch1<TDelegate, int, long>(returnType, parameters, out var f1il)) return f1il;
        if (TryMatch1<TDelegate, int, float>(returnType, parameters, out var f1if)) return f1if;
        if (TryMatch1<TDelegate, int, double>(returnType, parameters, out var f1id)) return f1id;
        if (TryMatch1<TDelegate, int, bool>(returnType, parameters, out var f1ib)) return f1ib;
        if (TryMatch1<TDelegate, long, long>(returnType, parameters, out var f1ll)) return f1ll;
        if (TryMatch1<TDelegate, long, int>(returnType, parameters, out var f1li)) return f1li;
        if (TryMatch1<TDelegate, long, float>(returnType, parameters, out var f1lf)) return f1lf;
        if (TryMatch1<TDelegate, long, double>(returnType, parameters, out var f1ld)) return f1ld;
        if (TryMatch1<TDelegate, long, bool>(returnType, parameters, out var f1lb)) return f1lb;
        if (TryMatch1<TDelegate, float, float>(returnType, parameters, out var f1ff)) return f1ff;
        if (TryMatch1<TDelegate, float, int>(returnType, parameters, out var f1fi)) return f1fi;
        if (TryMatch1<TDelegate, float, double>(returnType, parameters, out var f1fd)) return f1fd;
        if (TryMatch1<TDelegate, float, bool>(returnType, parameters, out var f1fb)) return f1fb;
        if (TryMatch1<TDelegate, double, double>(returnType, parameters, out var f1dd)) return f1dd;
        if (TryMatch1<TDelegate, double, float>(returnType, parameters, out var f1df)) return f1df;
        if (TryMatch1<TDelegate, double, int>(returnType, parameters, out var f1di)) return f1di;
        if (TryMatch1<TDelegate, double, long>(returnType, parameters, out var f1dl)) return f1dl;
        if (TryMatch1<TDelegate, double, bool>(returnType, parameters, out var f1db)) return f1db;

        // 2 arguments (homogeneous + common predicates/mixed)
        if (TryMatchAction2<TDelegate, int, int>(returnType, parameters, out var a2ii)) return a2ii;
        if (TryMatchAction2<TDelegate, long, long>(returnType, parameters, out var a2ll)) return a2ll;
        if (TryMatchAction2<TDelegate, float, float>(returnType, parameters, out var a2ff)) return a2ff;
        if (TryMatchAction2<TDelegate, double, double>(returnType, parameters, out var a2dd)) return a2dd;

        if (TryMatch2<TDelegate, bool, bool, bool>(returnType, parameters, out var f2bbb)) return f2bbb;
        if (TryMatch2<TDelegate, int, int, int>(returnType, parameters, out var f2iii)) return f2iii;
        if (TryMatch2<TDelegate, int, int, long>(returnType, parameters, out var f2iil)) return f2iil;
        if (TryMatch2<TDelegate, int, int, double>(returnType, parameters, out var f2iid)) return f2iid;
        if (TryMatch2<TDelegate, int, int, bool>(returnType, parameters, out var f2iib)) return f2iib;
        if (TryMatch2<TDelegate, long, long, long>(returnType, parameters, out var f2lll)) return f2lll;
        if (TryMatch2<TDelegate, long, long, bool>(returnType, parameters, out var f2llb)) return f2llb;
        if (TryMatch2<TDelegate, float, float, float>(returnType, parameters, out var f2fff)) return f2fff;
        if (TryMatch2<TDelegate, float, float, bool>(returnType, parameters, out var f2ffb)) return f2ffb;
        if (TryMatch2<TDelegate, double, double, double>(returnType, parameters, out var f2ddd)) return f2ddd;
        if (TryMatch2<TDelegate, double, double, bool>(returnType, parameters, out var f2ddb)) return f2ddb;
        if (TryMatch2<TDelegate, double, int, double>(returnType, parameters, out var f2did)) return f2did;
        if (TryMatch2<TDelegate, int, long, long>(returnType, parameters, out var f2ill)) return f2ill;

        // 3 arguments (homogeneous + common)
        if (TryMatch3<TDelegate, int, int, int, int>(returnType, parameters, out var f3iiii)) return f3iiii;
        if (TryMatch3<TDelegate, int, int, int, bool>(returnType, parameters, out var f3iiib)) return f3iiib;
        if (TryMatch3<TDelegate, long, long, long, long>(returnType, parameters, out var f3llll)) return f3llll;
        if (TryMatch3<TDelegate, float, float, float, float>(returnType, parameters, out var f3ffff)) return f3ffff;
        if (TryMatch3<TDelegate, float, float, float, bool>(returnType, parameters, out var f3fffb)) return f3fffb;
        if (TryMatch3<TDelegate, double, double, double, double>(returnType, parameters, out var f3dddd)) return f3dddd;
        if (TryMatch3<TDelegate, double, double, double, bool>(returnType, parameters, out var f3dddb)) return f3dddb;

        // 4 arguments (homogeneous)
        if (TryMatch4<TDelegate, int, int, int, int, int>(returnType, parameters, out var f4iiiii)) return f4iiiii;
        if (TryMatch4<TDelegate, long, long, long, long, long>(returnType, parameters, out var f4lllll)) return f4lllll;
        if (TryMatch4<TDelegate, float, float, float, float, float>(returnType, parameters, out var f4fffff)) return f4fffff;
        if (TryMatch4<TDelegate, double, double, double, double, double>(returnType, parameters, out var f4ddddd)) return f4ddddd;
        if (TryMatch4<TDelegate, double, double, double, double, bool>(returnType, parameters, out var f4ddddb)) return f4ddddb;

        throw new NotSupportedException(
            $"Delegate type '{typeof(TDelegate)}' is not in the built-in zero-reflection Lambda<TDelegate> table. " +
            "Use JitExpression.Func<T1, ..., TResult>(body, ...) or JitExpression.Action<T1, ...>(body, ...) to support up to 8 parameters of any combination of bool, int, long, float, double, .NET reference types, and delegates with zero reflection.");
    }

    private static bool TryMatch0<TDelegate, TR>(JitType ret, ImmutableArray<JitParameterExpression> ps, out Func<CompiledModule, ExecutionOptions, TDelegate> factory)
        where TDelegate : Delegate
    {
        if (typeof(TDelegate) == typeof(Func<TR>))
        {
            ValidateSignature(ret, JitTypeHelpers.FromClrType<TR>(), ps);
            if (typeof(TR) == typeof(double))
                factory = static (m, o) => (TDelegate)(Delegate)(Func<double>)(() => m.ExecuteF64(0, 0, 0, 0, 0, o));
            else if (typeof(TR) == typeof(float))
                factory = static (m, o) => (TDelegate)(Delegate)(Func<float>)(() => m.ExecuteF32(0, 0, 0, 0, 0, o));
            else
                factory = static (m, o) => (TDelegate)(Delegate)(Func<TR>)(() => JitTypeHelpers.FromRaw<TR>(m.ExecuteScalar(0, 0, 0, 0, o)));
            return true;
        }
        factory = null!;
        return false;
    }

    private static bool TryMatchAction1<TDelegate, T1>(JitType ret, ImmutableArray<JitParameterExpression> ps, out Func<CompiledModule, ExecutionOptions, TDelegate> factory)
        where TDelegate : Delegate
    {
        if (typeof(TDelegate) == typeof(Action<T1>))
        {
            ValidateSignature(ret, JitType.Void, ps, JitTypeHelpers.FromClrType<T1>());
            factory = static (m, o) => (TDelegate)(Delegate)(Action<T1>)(a0 => m.ExecuteScalar(JitTypeHelpers.ToRaw(a0), 0, 0, 0, o));
            return true;
        }
        factory = null!;
        return false;
    }

    private static bool TryMatchAction2<TDelegate, T1, T2>(JitType ret, ImmutableArray<JitParameterExpression> ps, out Func<CompiledModule, ExecutionOptions, TDelegate> factory)
        where TDelegate : Delegate
    {
        if (typeof(TDelegate) == typeof(Action<T1, T2>))
        {
            ValidateSignature(ret, JitType.Void, ps, JitTypeHelpers.FromClrType<T1>(), JitTypeHelpers.FromClrType<T2>());
            factory = static (m, o) => (TDelegate)(Delegate)(Action<T1, T2>)((a0, a1) => m.ExecuteScalar(JitTypeHelpers.ToRaw(a0), JitTypeHelpers.ToRaw(a1), 0, 0, o));
            return true;
        }
        factory = null!;
        return false;
    }

    private static bool TryMatch1<TDelegate, T1, TR>(JitType ret, ImmutableArray<JitParameterExpression> ps, out Func<CompiledModule, ExecutionOptions, TDelegate> factory)
        where TDelegate : Delegate
    {
        if (typeof(TDelegate) == typeof(Func<T1, TR>))
        {
            ValidateSignature(ret, JitTypeHelpers.FromClrType<TR>(), ps, JitTypeHelpers.FromClrType<T1>());
            if (typeof(T1) == typeof(double) && typeof(TR) == typeof(double))
                factory = static (m, o) => (TDelegate)(Delegate)(Func<double, double>)(a0 => m.ExecuteF64(0, a0, 0, 0, 0, o));
            else if (typeof(T1) == typeof(double) && typeof(TR) == typeof(bool))
                factory = static (m, o) => (TDelegate)(Delegate)(Func<double, bool>)(a0 => m.ExecuteF64Predicate(0, a0, 0, 0, 0, o) != 0);
            else if (typeof(T1) == typeof(float) && typeof(TR) == typeof(float))
                factory = static (m, o) => (TDelegate)(Delegate)(Func<float, float>)(a0 => m.ExecuteF32(0, a0, 0, 0, 0, o));
            else
                factory = static (m, o) => (TDelegate)(Delegate)(Func<T1, TR>)(a0 => JitTypeHelpers.FromRaw<TR>(m.ExecuteScalar(JitTypeHelpers.ToRaw(a0), 0, 0, 0, o)));
            return true;
        }
        factory = null!;
        return false;
    }

    private static bool TryMatch2<TDelegate, T1, T2, TR>(JitType ret, ImmutableArray<JitParameterExpression> ps, out Func<CompiledModule, ExecutionOptions, TDelegate> factory)
        where TDelegate : Delegate
    {
        if (typeof(TDelegate) == typeof(Func<T1, T2, TR>))
        {
            ValidateSignature(ret, JitTypeHelpers.FromClrType<TR>(), ps, JitTypeHelpers.FromClrType<T1>(), JitTypeHelpers.FromClrType<T2>());
            if (typeof(T1) == typeof(double) && typeof(T2) == typeof(double) && typeof(TR) == typeof(double))
                factory = static (m, o) => (TDelegate)(Delegate)(Func<double, double, double>)((a0, a1) => m.ExecuteF64(0, a0, a1, 0, 0, o));
            else if (typeof(T1) == typeof(double) && typeof(T2) == typeof(double) && typeof(TR) == typeof(bool))
                factory = static (m, o) => (TDelegate)(Delegate)(Func<double, double, bool>)((a0, a1) => m.ExecuteF64Predicate(0, a0, a1, 0, 0, o) != 0);
            else if (typeof(T1) == typeof(float) && typeof(T2) == typeof(float) && typeof(TR) == typeof(float))
                factory = static (m, o) => (TDelegate)(Delegate)(Func<float, float, float>)((a0, a1) => m.ExecuteF32(0, a0, a1, 0, 0, o));
            else
                factory = static (m, o) => (TDelegate)(Delegate)(Func<T1, T2, TR>)((a0, a1) => JitTypeHelpers.FromRaw<TR>(m.ExecuteScalar(JitTypeHelpers.ToRaw(a0), JitTypeHelpers.ToRaw(a1), 0, 0, o)));
            return true;
        }
        factory = null!;
        return false;
    }

    private static bool TryMatch3<TDelegate, T1, T2, T3, TR>(JitType ret, ImmutableArray<JitParameterExpression> ps, out Func<CompiledModule, ExecutionOptions, TDelegate> factory)
        where TDelegate : Delegate
    {
        if (typeof(TDelegate) == typeof(Func<T1, T2, T3, TR>))
        {
            ValidateSignature(ret, JitTypeHelpers.FromClrType<TR>(), ps, JitTypeHelpers.FromClrType<T1>(), JitTypeHelpers.FromClrType<T2>(), JitTypeHelpers.FromClrType<T3>());
            if (typeof(T1) == typeof(double) && typeof(T2) == typeof(double) && typeof(T3) == typeof(double) && typeof(TR) == typeof(double))
                factory = static (m, o) => (TDelegate)(Delegate)(Func<double, double, double, double>)((a0, a1, a2) => m.ExecuteF64(0, a0, a1, a2, 0, o));
            else if (typeof(T1) == typeof(double) && typeof(T2) == typeof(double) && typeof(T3) == typeof(double) && typeof(TR) == typeof(bool))
                factory = static (m, o) => (TDelegate)(Delegate)(Func<double, double, double, bool>)((a0, a1, a2) => m.ExecuteF64Predicate(0, a0, a1, a2, 0, o) != 0);
            else if (typeof(T1) == typeof(float) && typeof(T2) == typeof(float) && typeof(T3) == typeof(float) && typeof(TR) == typeof(float))
                factory = static (m, o) => (TDelegate)(Delegate)(Func<float, float, float, float>)((a0, a1, a2) => m.ExecuteF32(0, a0, a1, a2, 0, o));
            else
                factory = static (m, o) => (TDelegate)(Delegate)(Func<T1, T2, T3, TR>)((a0, a1, a2) => JitTypeHelpers.FromRaw<TR>(m.ExecuteScalar(JitTypeHelpers.ToRaw(a0), JitTypeHelpers.ToRaw(a1), JitTypeHelpers.ToRaw(a2), 0, o)));
            return true;
        }
        factory = null!;
        return false;
    }

    private static bool TryMatch4<TDelegate, T1, T2, T3, T4, TR>(JitType ret, ImmutableArray<JitParameterExpression> ps, out Func<CompiledModule, ExecutionOptions, TDelegate> factory)
        where TDelegate : Delegate
    {
        if (typeof(TDelegate) == typeof(Func<T1, T2, T3, T4, TR>))
        {
            ValidateSignature(ret, JitTypeHelpers.FromClrType<TR>(), ps, JitTypeHelpers.FromClrType<T1>(), JitTypeHelpers.FromClrType<T2>(), JitTypeHelpers.FromClrType<T3>(), JitTypeHelpers.FromClrType<T4>());
            if (typeof(T1) == typeof(double) && typeof(T2) == typeof(double) && typeof(T3) == typeof(double) && typeof(T4) == typeof(double) && typeof(TR) == typeof(double))
                factory = static (m, o) => (TDelegate)(Delegate)(Func<double, double, double, double, double>)((a0, a1, a2, a3) => m.ExecuteF64(0, a0, a1, a2, a3, o));
            else if (typeof(T1) == typeof(double) && typeof(T2) == typeof(double) && typeof(T3) == typeof(double) && typeof(T4) == typeof(double) && typeof(TR) == typeof(bool))
                factory = static (m, o) => (TDelegate)(Delegate)(Func<double, double, double, double, bool>)((a0, a1, a2, a3) => m.ExecuteF64Predicate(0, a0, a1, a2, a3, o) != 0);
            else if (typeof(T1) == typeof(float) && typeof(T2) == typeof(float) && typeof(T3) == typeof(float) && typeof(T4) == typeof(float) && typeof(TR) == typeof(float))
                factory = static (m, o) => (TDelegate)(Delegate)(Func<float, float, float, float, float>)((a0, a1, a2, a3) => m.ExecuteF32(0, a0, a1, a2, a3, o));
            else
                factory = static (m, o) => (TDelegate)(Delegate)(Func<T1, T2, T3, T4, TR>)((a0, a1, a2, a3) => JitTypeHelpers.FromRaw<TR>(m.ExecuteScalar(JitTypeHelpers.ToRaw(a0), JitTypeHelpers.ToRaw(a1), JitTypeHelpers.ToRaw(a2), JitTypeHelpers.ToRaw(a3), o)));
            return true;
        }
        factory = null!;
        return false;
    }

    private static void ValidateSignature(JitType actualRet, JitType expectedRet, ImmutableArray<JitParameterExpression> ps, params JitType[] expectedParams)
    {
        if (actualRet != expectedRet)
            throw new ArgumentException($"Lambda body type {actualRet} does not match delegate return type {expectedRet}.");
        if (ps.Length != expectedParams.Length)
            throw new ArgumentException($"Delegate expects {expectedParams.Length} parameter(s), but lambda defines {ps.Length}.");
        for (int i = 0; i < expectedParams.Length; i++)
        {
            if (ps[i].Type != expectedParams[i])
                throw new ArgumentException($"Parameter {i} has type {ps[i].Type}, expected {expectedParams[i]}.");
        }
    }
}
