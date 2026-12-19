using System.Collections.Immutable;
using MicroJit.Ir;
using MicroJit.Runtime;

namespace MicroJit.Expressions;

public abstract partial class JitExpression
{
    // =========================================================================
    // Dynamic Per-Call Delegate Invocation (Callback Passed as a JitType.Object Expression)
    // =========================================================================

    /// <summary>
    /// Creates an expression that invokes a per-call <see cref="Func{TResult}"/> delegate supplied by <paramref name="callback"/>
    /// (<see cref="JitType.Object"/>), marshaling scalar or .NET object return values automatically without reflection.
    /// </summary>
    /// <typeparam name="TResult">The CLR return type (<c>bool</c>, <c>int</c>, <c>long</c>, <c>double</c>, or any .NET reference type/delegate).</typeparam>
    /// <param name="callback">A <see cref="JitType.Object"/> expression evaluating to a <see cref="Func{TResult}"/> delegate.</param>
    public static JitInvokeExpression Invoke<TResult>(JitExpression callback)
    {
        var retType = JitTypeHelpers.FromClrType<TResult>();
        ValidateDynamicCallback(callback, typeof(Func<TResult>));
        var sig = new IrFunctionSignature(retType.ToIrType(), IrType.I64);
        HostHelperDelegate invoker = static (host, args) =>
        {
            var del = JitTypeHelpers.ResolveDelegate<Func<TResult>>(host.Handles, args[0]);
            return JitTypeHelpers.MarshalOut(host.Handles, del());
        };
        return new JitInvokeExpression(callback, null, typeof(Func<TResult>), retType, typeof(TResult), [], [], sig, invoker);
    }

    /// <summary>
    /// Creates an expression that invokes a per-call <see cref="Func{T1, TResult}"/> delegate supplied by <paramref name="callback"/>.
    /// </summary>
    /// <typeparam name="T1">The CLR type of the first argument.</typeparam>
    /// <typeparam name="TResult">The CLR return type.</typeparam>
    /// <param name="callback">A <see cref="JitType.Object"/> expression evaluating to a <see cref="Func{T1, TResult}"/> delegate.</param>
    /// <param name="arg0">The first argument expression.</param>
    public static JitInvokeExpression Invoke<T1, TResult>(JitExpression callback, JitExpression arg0)
    {
        var t1 = JitTypeHelpers.FromClrType<T1>();
        var retType = JitTypeHelpers.FromClrType<TResult>();
        ValidateDynamicCallback(callback, typeof(Func<T1, TResult>));
        ValidateInvokeArg(arg0, t1, typeof(T1), 0);
        var sig = new IrFunctionSignature(retType.ToIrType(), IrType.I64, t1.ToIrType());
        HostHelperDelegate invoker = static (host, args) =>
        {
            var del = JitTypeHelpers.ResolveDelegate<Func<T1, TResult>>(host.Handles, args[0]);
            var v0 = JitTypeHelpers.MarshalIn<T1>(host.Handles, args[1]);
            return JitTypeHelpers.MarshalOut(host.Handles, del(v0));
        };
        return new JitInvokeExpression(callback, null, typeof(Func<T1, TResult>), retType, typeof(TResult), [arg0], [t1], sig, invoker);
    }

    /// <summary>
    /// Creates an expression that invokes a per-call <see cref="Func{T1, T2, TResult}"/> delegate supplied by <paramref name="callback"/>.
    /// </summary>
    /// <typeparam name="T1">The CLR type of the first argument.</typeparam>
    /// <typeparam name="T2">The CLR type of the second argument.</typeparam>
    /// <typeparam name="TResult">The CLR return type.</typeparam>
    /// <param name="callback">A <see cref="JitType.Object"/> expression evaluating to a <see cref="Func{T1, T2, TResult}"/> delegate.</param>
    /// <param name="arg0">The first argument expression.</param>
    /// <param name="arg1">The second argument expression.</param>
    public static JitInvokeExpression Invoke<T1, T2, TResult>(JitExpression callback, JitExpression arg0, JitExpression arg1)
    {
        var t1 = JitTypeHelpers.FromClrType<T1>();
        var t2 = JitTypeHelpers.FromClrType<T2>();
        var retType = JitTypeHelpers.FromClrType<TResult>();
        ValidateDynamicCallback(callback, typeof(Func<T1, T2, TResult>));
        ValidateInvokeArg(arg0, t1, typeof(T1), 0);
        ValidateInvokeArg(arg1, t2, typeof(T2), 1);
        var sig = new IrFunctionSignature(retType.ToIrType(), IrType.I64, t1.ToIrType(), t2.ToIrType());
        HostHelperDelegate invoker = static (host, args) =>
        {
            var del = JitTypeHelpers.ResolveDelegate<Func<T1, T2, TResult>>(host.Handles, args[0]);
            var v0 = JitTypeHelpers.MarshalIn<T1>(host.Handles, args[1]);
            var v1 = JitTypeHelpers.MarshalIn<T2>(host.Handles, args[2]);
            return JitTypeHelpers.MarshalOut(host.Handles, del(v0, v1));
        };
        return new JitInvokeExpression(callback, null, typeof(Func<T1, T2, TResult>), retType, typeof(TResult), [arg0, arg1], [t1, t2], sig, invoker);
    }

    /// <summary>
    /// Creates an expression that invokes a per-call <see cref="Func{T1, T2, T3, TResult}"/> delegate supplied by <paramref name="callback"/>.
    /// </summary>
    /// <typeparam name="T1">The CLR type of the first argument.</typeparam>
    /// <typeparam name="T2">The CLR type of the second argument.</typeparam>
    /// <typeparam name="T3">The CLR type of the third argument.</typeparam>
    /// <typeparam name="TResult">The CLR return type.</typeparam>
    /// <param name="callback">A <see cref="JitType.Object"/> expression evaluating to a <see cref="Func{T1, T2, T3, TResult}"/> delegate.</param>
    /// <param name="arg0">The first argument expression.</param>
    /// <param name="arg1">The second argument expression.</param>
    /// <param name="arg2">The third argument expression.</param>
    public static JitInvokeExpression Invoke<T1, T2, T3, TResult>(JitExpression callback, JitExpression arg0, JitExpression arg1, JitExpression arg2)
    {
        var t1 = JitTypeHelpers.FromClrType<T1>();
        var t2 = JitTypeHelpers.FromClrType<T2>();
        var t3 = JitTypeHelpers.FromClrType<T3>();
        var retType = JitTypeHelpers.FromClrType<TResult>();
        ValidateDynamicCallback(callback, typeof(Func<T1, T2, T3, TResult>));
        ValidateInvokeArg(arg0, t1, typeof(T1), 0);
        ValidateInvokeArg(arg1, t2, typeof(T2), 1);
        ValidateInvokeArg(arg2, t3, typeof(T3), 2);
        var sig = new IrFunctionSignature(retType.ToIrType(), IrType.I64, t1.ToIrType(), t2.ToIrType(), t3.ToIrType());
        HostHelperDelegate invoker = static (host, args) =>
        {
            var del = JitTypeHelpers.ResolveDelegate<Func<T1, T2, T3, TResult>>(host.Handles, args[0]);
            var v0 = JitTypeHelpers.MarshalIn<T1>(host.Handles, args[1]);
            var v1 = JitTypeHelpers.MarshalIn<T2>(host.Handles, args[2]);
            var v2 = JitTypeHelpers.MarshalIn<T3>(host.Handles, args[3]);
            return JitTypeHelpers.MarshalOut(host.Handles, del(v0, v1, v2));
        };
        return new JitInvokeExpression(callback, null, typeof(Func<T1, T2, T3, TResult>), retType, typeof(TResult), [arg0, arg1, arg2], [t1, t2, t3], sig, invoker);
    }

    /// <summary>
    /// Creates a <see cref="JitType.Void"/> expression that invokes a per-call <see cref="System.Action"/> delegate supplied by <paramref name="callback"/>.
    /// </summary>
    /// <param name="callback">A <see cref="JitType.Object"/> expression evaluating to an <see cref="System.Action"/> delegate.</param>
    public static JitInvokeExpression InvokeAction(JitExpression callback)
    {
        ValidateDynamicCallback(callback, typeof(Action));
        var sig = new IrFunctionSignature(IrType.Void, IrType.I64);
        HostHelperDelegate invoker = static (host, args) =>
        {
            var del = JitTypeHelpers.ResolveDelegate<Action>(host.Handles, args[0]);
            del();
            return 0;
        };
        return new JitInvokeExpression(callback, null, typeof(Action), JitType.Void, null, [], [], sig, invoker);
    }

    /// <summary>
    /// Creates a <see cref="JitType.Void"/> expression that invokes a per-call <see cref="Action{T1}"/> delegate supplied by <paramref name="callback"/>.
    /// </summary>
    /// <typeparam name="T1">The CLR type of the first argument.</typeparam>
    /// <param name="callback">A <see cref="JitType.Object"/> expression evaluating to an <see cref="Action{T1}"/> delegate.</param>
    /// <param name="arg0">The first argument expression.</param>
    public static JitInvokeExpression InvokeAction<T1>(JitExpression callback, JitExpression arg0)
    {
        var t1 = JitTypeHelpers.FromClrType<T1>();
        ValidateDynamicCallback(callback, typeof(Action<T1>));
        ValidateInvokeArg(arg0, t1, typeof(T1), 0);
        var sig = new IrFunctionSignature(IrType.Void, IrType.I64, t1.ToIrType());
        HostHelperDelegate invoker = static (host, args) =>
        {
            var del = JitTypeHelpers.ResolveDelegate<Action<T1>>(host.Handles, args[0]);
            var v0 = JitTypeHelpers.MarshalIn<T1>(host.Handles, args[1]);
            del(v0);
            return 0;
        };
        return new JitInvokeExpression(callback, null, typeof(Action<T1>), JitType.Void, null, [arg0], [t1], sig, invoker);
    }

    /// <summary>
    /// Creates a <see cref="JitType.Void"/> expression that invokes a per-call <see cref="Action{T1, T2}"/> delegate supplied by <paramref name="callback"/>.
    /// </summary>
    /// <typeparam name="T1">The CLR type of the first argument.</typeparam>
    /// <typeparam name="T2">The CLR type of the second argument.</typeparam>
    /// <param name="callback">A <see cref="JitType.Object"/> expression evaluating to an <see cref="Action{T1, T2}"/> delegate.</param>
    /// <param name="arg0">The first argument expression.</param>
    /// <param name="arg1">The second argument expression.</param>
    public static JitInvokeExpression InvokeAction<T1, T2>(JitExpression callback, JitExpression arg0, JitExpression arg1)
    {
        var t1 = JitTypeHelpers.FromClrType<T1>();
        var t2 = JitTypeHelpers.FromClrType<T2>();
        ValidateDynamicCallback(callback, typeof(Action<T1, T2>));
        ValidateInvokeArg(arg0, t1, typeof(T1), 0);
        ValidateInvokeArg(arg1, t2, typeof(T2), 1);
        var sig = new IrFunctionSignature(IrType.Void, IrType.I64, t1.ToIrType(), t2.ToIrType());
        HostHelperDelegate invoker = static (host, args) =>
        {
            var del = JitTypeHelpers.ResolveDelegate<Action<T1, T2>>(host.Handles, args[0]);
            var v0 = JitTypeHelpers.MarshalIn<T1>(host.Handles, args[1]);
            var v1 = JitTypeHelpers.MarshalIn<T2>(host.Handles, args[2]);
            del(v0, v1);
            return 0;
        };
        return new JitInvokeExpression(callback, null, typeof(Action<T1, T2>), JitType.Void, null, [arg0, arg1], [t1, t2], sig, invoker);
    }

    /// <summary>
    /// Creates a <see cref="JitType.Void"/> expression that invokes a per-call <see cref="Action{T1, T2, T3}"/> delegate supplied by <paramref name="callback"/>.
    /// </summary>
    /// <typeparam name="T1">The CLR type of the first argument.</typeparam>
    /// <typeparam name="T2">The CLR type of the second argument.</typeparam>
    /// <typeparam name="T3">The CLR type of the third argument.</typeparam>
    /// <param name="callback">A <see cref="JitType.Object"/> expression evaluating to an <see cref="Action{T1, T2, T3}"/> delegate.</param>
    /// <param name="arg0">The first argument expression.</param>
    /// <param name="arg1">The second argument expression.</param>
    /// <param name="arg2">The third argument expression.</param>
    public static JitInvokeExpression InvokeAction<T1, T2, T3>(JitExpression callback, JitExpression arg0, JitExpression arg1, JitExpression arg2)
    {
        var t1 = JitTypeHelpers.FromClrType<T1>();
        var t2 = JitTypeHelpers.FromClrType<T2>();
        var t3 = JitTypeHelpers.FromClrType<T3>();
        ValidateDynamicCallback(callback, typeof(Action<T1, T2, T3>));
        ValidateInvokeArg(arg0, t1, typeof(T1), 0);
        ValidateInvokeArg(arg1, t2, typeof(T2), 1);
        ValidateInvokeArg(arg2, t3, typeof(T3), 2);
        var sig = new IrFunctionSignature(IrType.Void, IrType.I64, t1.ToIrType(), t2.ToIrType(), t3.ToIrType());
        HostHelperDelegate invoker = static (host, args) =>
        {
            var del = JitTypeHelpers.ResolveDelegate<Action<T1, T2, T3>>(host.Handles, args[0]);
            var v0 = JitTypeHelpers.MarshalIn<T1>(host.Handles, args[1]);
            var v1 = JitTypeHelpers.MarshalIn<T2>(host.Handles, args[2]);
            var v2 = JitTypeHelpers.MarshalIn<T3>(host.Handles, args[3]);
            del(v0, v1, v2);
            return 0;
        };
        return new JitInvokeExpression(callback, null, typeof(Action<T1, T2, T3>), JitType.Void, null, [arg0, arg1, arg2], [t1, t2, t3], sig, invoker);
    }

    // =========================================================================
    // Compile-Time Bound .NET Delegate Invocation (Zero Boilerplate, Up to 4 Args)
    // =========================================================================

    /// <summary>
    /// Creates an expression that invokes a compile-time bound <see cref="Func{TResult}"/> delegate directly from generated code
    /// without manual <see cref="HostHelperRegistry"/> registration.
    /// </summary>
    /// <typeparam name="TResult">The CLR return type.</typeparam>
    /// <param name="callback">The non-null managed delegate to invoke.</param>
    public static JitInvokeExpression Invoke<TResult>(Func<TResult> callback)
    {
        ArgumentNullException.ThrowIfNull(callback);
        var retType = JitTypeHelpers.FromClrType<TResult>();
        var sig = new IrFunctionSignature(retType.ToIrType());
        HostHelperDelegate invoker = (host, _) => JitTypeHelpers.MarshalOut(host.Handles, callback());
        return new JitInvokeExpression(null, callback, typeof(Func<TResult>), retType, typeof(TResult), [], [], sig, invoker);
    }

    /// <summary>
    /// Creates an expression that invokes a compile-time bound <see cref="Func{T1, TResult}"/> delegate directly from generated code.
    /// </summary>
    /// <typeparam name="T1">The CLR type of the first argument.</typeparam>
    /// <typeparam name="TResult">The CLR return type.</typeparam>
    /// <param name="callback">The non-null managed delegate to invoke.</param>
    /// <param name="arg0">The first argument expression.</param>
    public static JitInvokeExpression Invoke<T1, TResult>(Func<T1, TResult> callback, JitExpression arg0)
    {
        ArgumentNullException.ThrowIfNull(callback);
        var t1 = JitTypeHelpers.FromClrType<T1>();
        var retType = JitTypeHelpers.FromClrType<TResult>();
        ValidateInvokeArg(arg0, t1, typeof(T1), 0);
        var sig = new IrFunctionSignature(retType.ToIrType(), t1.ToIrType());
        HostHelperDelegate invoker = (host, args) =>
        {
            var v0 = JitTypeHelpers.MarshalIn<T1>(host.Handles, args[0]);
            return JitTypeHelpers.MarshalOut(host.Handles, callback(v0));
        };
        return new JitInvokeExpression(null, callback, typeof(Func<T1, TResult>), retType, typeof(TResult), [arg0], [t1], sig, invoker);
    }

    /// <summary>
    /// Creates an expression that invokes a compile-time bound <see cref="Func{T1, T2, TResult}"/> delegate directly from generated code.
    /// </summary>
    /// <typeparam name="T1">The CLR type of the first argument.</typeparam>
    /// <typeparam name="T2">The CLR type of the second argument.</typeparam>
    /// <typeparam name="TResult">The CLR return type.</typeparam>
    /// <param name="callback">The non-null managed delegate to invoke.</param>
    /// <param name="arg0">The first argument expression.</param>
    /// <param name="arg1">The second argument expression.</param>
    public static JitInvokeExpression Invoke<T1, T2, TResult>(Func<T1, T2, TResult> callback, JitExpression arg0, JitExpression arg1)
    {
        ArgumentNullException.ThrowIfNull(callback);
        var t1 = JitTypeHelpers.FromClrType<T1>();
        var t2 = JitTypeHelpers.FromClrType<T2>();
        var retType = JitTypeHelpers.FromClrType<TResult>();
        ValidateInvokeArg(arg0, t1, typeof(T1), 0);
        ValidateInvokeArg(arg1, t2, typeof(T2), 1);
        var sig = new IrFunctionSignature(retType.ToIrType(), t1.ToIrType(), t2.ToIrType());
        HostHelperDelegate invoker = (host, args) =>
        {
            var v0 = JitTypeHelpers.MarshalIn<T1>(host.Handles, args[0]);
            var v1 = JitTypeHelpers.MarshalIn<T2>(host.Handles, args[1]);
            return JitTypeHelpers.MarshalOut(host.Handles, callback(v0, v1));
        };
        return new JitInvokeExpression(null, callback, typeof(Func<T1, T2, TResult>), retType, typeof(TResult), [arg0, arg1], [t1, t2], sig, invoker);
    }

    /// <summary>
    /// Creates an expression that invokes a compile-time bound <see cref="Func{T1, T2, T3, TResult}"/> delegate directly from generated code.
    /// </summary>
    /// <typeparam name="T1">The CLR type of the first argument.</typeparam>
    /// <typeparam name="T2">The CLR type of the second argument.</typeparam>
    /// <typeparam name="T3">The CLR type of the third argument.</typeparam>
    /// <typeparam name="TResult">The CLR return type.</typeparam>
    /// <param name="callback">The non-null managed delegate to invoke.</param>
    /// <param name="arg0">The first argument expression.</param>
    /// <param name="arg1">The second argument expression.</param>
    /// <param name="arg2">The third argument expression.</param>
    public static JitInvokeExpression Invoke<T1, T2, T3, TResult>(Func<T1, T2, T3, TResult> callback, JitExpression arg0, JitExpression arg1, JitExpression arg2)
    {
        ArgumentNullException.ThrowIfNull(callback);
        var t1 = JitTypeHelpers.FromClrType<T1>();
        var t2 = JitTypeHelpers.FromClrType<T2>();
        var t3 = JitTypeHelpers.FromClrType<T3>();
        var retType = JitTypeHelpers.FromClrType<TResult>();
        ValidateInvokeArg(arg0, t1, typeof(T1), 0);
        ValidateInvokeArg(arg1, t2, typeof(T2), 1);
        ValidateInvokeArg(arg2, t3, typeof(T3), 2);
        var sig = new IrFunctionSignature(retType.ToIrType(), t1.ToIrType(), t2.ToIrType(), t3.ToIrType());
        HostHelperDelegate invoker = (host, args) =>
        {
            var v0 = JitTypeHelpers.MarshalIn<T1>(host.Handles, args[0]);
            var v1 = JitTypeHelpers.MarshalIn<T2>(host.Handles, args[1]);
            var v2 = JitTypeHelpers.MarshalIn<T3>(host.Handles, args[2]);
            return JitTypeHelpers.MarshalOut(host.Handles, callback(v0, v1, v2));
        };
        return new JitInvokeExpression(null, callback, typeof(Func<T1, T2, T3, TResult>), retType, typeof(TResult), [arg0, arg1, arg2], [t1, t2, t3], sig, invoker);
    }

    /// <summary>
    /// Creates an expression that invokes a compile-time bound <see cref="Func{T1, T2, T3, T4, TResult}"/> delegate directly from generated code.
    /// </summary>
    /// <typeparam name="T1">The CLR type of the first argument.</typeparam>
    /// <typeparam name="T2">The CLR type of the second argument.</typeparam>
    /// <typeparam name="T3">The CLR type of the third argument.</typeparam>
    /// <typeparam name="T4">The CLR type of the fourth argument.</typeparam>
    /// <typeparam name="TResult">The CLR return type.</typeparam>
    /// <param name="callback">The non-null managed delegate to invoke.</param>
    /// <param name="arg0">The first argument expression.</param>
    /// <param name="arg1">The second argument expression.</param>
    /// <param name="arg2">The third argument expression.</param>
    /// <param name="arg3">The fourth argument expression.</param>
    public static JitInvokeExpression Invoke<T1, T2, T3, T4, TResult>(Func<T1, T2, T3, T4, TResult> callback, JitExpression arg0, JitExpression arg1, JitExpression arg2, JitExpression arg3)
    {
        ArgumentNullException.ThrowIfNull(callback);
        var t1 = JitTypeHelpers.FromClrType<T1>();
        var t2 = JitTypeHelpers.FromClrType<T2>();
        var t3 = JitTypeHelpers.FromClrType<T3>();
        var t4 = JitTypeHelpers.FromClrType<T4>();
        var retType = JitTypeHelpers.FromClrType<TResult>();
        ValidateInvokeArg(arg0, t1, typeof(T1), 0);
        ValidateInvokeArg(arg1, t2, typeof(T2), 1);
        ValidateInvokeArg(arg2, t3, typeof(T3), 2);
        ValidateInvokeArg(arg3, t4, typeof(T4), 3);
        var sig = new IrFunctionSignature(retType.ToIrType(), t1.ToIrType(), t2.ToIrType(), t3.ToIrType(), t4.ToIrType());
        HostHelperDelegate invoker = (host, args) =>
        {
            var v0 = JitTypeHelpers.MarshalIn<T1>(host.Handles, args[0]);
            var v1 = JitTypeHelpers.MarshalIn<T2>(host.Handles, args[1]);
            var v2 = JitTypeHelpers.MarshalIn<T3>(host.Handles, args[2]);
            var v3 = JitTypeHelpers.MarshalIn<T4>(host.Handles, args[3]);
            return JitTypeHelpers.MarshalOut(host.Handles, callback(v0, v1, v2, v3));
        };
        return new JitInvokeExpression(null, callback, typeof(Func<T1, T2, T3, T4, TResult>), retType, typeof(TResult), [arg0, arg1, arg2, arg3], [t1, t2, t3, t4], sig, invoker);
    }

    /// <summary>
    /// Creates a <see cref="JitType.Void"/> expression that invokes a compile-time bound <see cref="System.Action"/> delegate directly from generated code.
    /// </summary>
    /// <param name="callback">The non-null managed delegate to invoke.</param>
    public static JitInvokeExpression Invoke(Action callback)
    {
        ArgumentNullException.ThrowIfNull(callback);
        var sig = new IrFunctionSignature(IrType.Void);
        HostHelperDelegate invoker = (_, _) =>
        {
            callback();
            return 0;
        };
        return new JitInvokeExpression(null, callback, typeof(Action), JitType.Void, null, [], [], sig, invoker);
    }

    /// <summary>
    /// Creates a <see cref="JitType.Void"/> expression that invokes a compile-time bound <see cref="Action{T1}"/> delegate directly from generated code.
    /// </summary>
    /// <typeparam name="T1">The CLR type of the first argument.</typeparam>
    /// <param name="callback">The non-null managed delegate to invoke.</param>
    /// <param name="arg0">The first argument expression.</param>
    public static JitInvokeExpression Invoke<T1>(Action<T1> callback, JitExpression arg0)
    {
        ArgumentNullException.ThrowIfNull(callback);
        var t1 = JitTypeHelpers.FromClrType<T1>();
        ValidateInvokeArg(arg0, t1, typeof(T1), 0);
        var sig = new IrFunctionSignature(IrType.Void, t1.ToIrType());
        HostHelperDelegate invoker = (host, args) =>
        {
            var v0 = JitTypeHelpers.MarshalIn<T1>(host.Handles, args[0]);
            callback(v0);
            return 0;
        };
        return new JitInvokeExpression(null, callback, typeof(Action<T1>), JitType.Void, null, [arg0], [t1], sig, invoker);
    }

    /// <summary>
    /// Creates a <see cref="JitType.Void"/> expression that invokes a compile-time bound <see cref="Action{T1, T2}"/> delegate directly from generated code.
    /// </summary>
    /// <typeparam name="T1">The CLR type of the first argument.</typeparam>
    /// <typeparam name="T2">The CLR type of the second argument.</typeparam>
    /// <param name="callback">The non-null managed delegate to invoke.</param>
    /// <param name="arg0">The first argument expression.</param>
    /// <param name="arg1">The second argument expression.</param>
    public static JitInvokeExpression Invoke<T1, T2>(Action<T1, T2> callback, JitExpression arg0, JitExpression arg1)
    {
        ArgumentNullException.ThrowIfNull(callback);
        var t1 = JitTypeHelpers.FromClrType<T1>();
        var t2 = JitTypeHelpers.FromClrType<T2>();
        ValidateInvokeArg(arg0, t1, typeof(T1), 0);
        ValidateInvokeArg(arg1, t2, typeof(T2), 1);
        var sig = new IrFunctionSignature(IrType.Void, t1.ToIrType(), t2.ToIrType());
        HostHelperDelegate invoker = (host, args) =>
        {
            var v0 = JitTypeHelpers.MarshalIn<T1>(host.Handles, args[0]);
            var v1 = JitTypeHelpers.MarshalIn<T2>(host.Handles, args[1]);
            callback(v0, v1);
            return 0;
        };
        return new JitInvokeExpression(null, callback, typeof(Action<T1, T2>), JitType.Void, null, [arg0, arg1], [t1, t2], sig, invoker);
    }

    /// <summary>
    /// Creates a <see cref="JitType.Void"/> expression that invokes a compile-time bound <see cref="Action{T1, T2, T3}"/> delegate directly from generated code.
    /// </summary>
    /// <typeparam name="T1">The CLR type of the first argument.</typeparam>
    /// <typeparam name="T2">The CLR type of the second argument.</typeparam>
    /// <typeparam name="T3">The CLR type of the third argument.</typeparam>
    /// <param name="callback">The non-null managed delegate to invoke.</param>
    /// <param name="arg0">The first argument expression.</param>
    /// <param name="arg1">The second argument expression.</param>
    /// <param name="arg2">The third argument expression.</param>
    public static JitInvokeExpression Invoke<T1, T2, T3>(Action<T1, T2, T3> callback, JitExpression arg0, JitExpression arg1, JitExpression arg2)
    {
        ArgumentNullException.ThrowIfNull(callback);
        var t1 = JitTypeHelpers.FromClrType<T1>();
        var t2 = JitTypeHelpers.FromClrType<T2>();
        var t3 = JitTypeHelpers.FromClrType<T3>();
        ValidateInvokeArg(arg0, t1, typeof(T1), 0);
        ValidateInvokeArg(arg1, t2, typeof(T2), 1);
        ValidateInvokeArg(arg2, t3, typeof(T3), 2);
        var sig = new IrFunctionSignature(IrType.Void, t1.ToIrType(), t2.ToIrType(), t3.ToIrType());
        HostHelperDelegate invoker = (host, args) =>
        {
            var v0 = JitTypeHelpers.MarshalIn<T1>(host.Handles, args[0]);
            var v1 = JitTypeHelpers.MarshalIn<T2>(host.Handles, args[1]);
            var v2 = JitTypeHelpers.MarshalIn<T3>(host.Handles, args[2]);
            callback(v0, v1, v2);
            return 0;
        };
        return new JitInvokeExpression(null, callback, typeof(Action<T1, T2, T3>), JitType.Void, null, [arg0, arg1, arg2], [t1, t2, t3], sig, invoker);
    }

    /// <summary>
    /// Creates a <see cref="JitType.Void"/> expression that invokes a compile-time bound <see cref="Action{T1, T2, T3, T4}"/> delegate directly from generated code.
    /// </summary>
    /// <typeparam name="T1">The CLR type of the first argument.</typeparam>
    /// <typeparam name="T2">The CLR type of the second argument.</typeparam>
    /// <typeparam name="T3">The CLR type of the third argument.</typeparam>
    /// <typeparam name="T4">The CLR type of the fourth argument.</typeparam>
    /// <param name="callback">The non-null managed delegate to invoke.</param>
    /// <param name="arg0">The first argument expression.</param>
    /// <param name="arg1">The second argument expression.</param>
    /// <param name="arg2">The third argument expression.</param>
    /// <param name="arg3">The fourth argument expression.</param>
    public static JitInvokeExpression Invoke<T1, T2, T3, T4>(Action<T1, T2, T3, T4> callback, JitExpression arg0, JitExpression arg1, JitExpression arg2, JitExpression arg3)
    {
        ArgumentNullException.ThrowIfNull(callback);
        var t1 = JitTypeHelpers.FromClrType<T1>();
        var t2 = JitTypeHelpers.FromClrType<T2>();
        var t3 = JitTypeHelpers.FromClrType<T3>();
        var t4 = JitTypeHelpers.FromClrType<T4>();
        ValidateInvokeArg(arg0, t1, typeof(T1), 0);
        ValidateInvokeArg(arg1, t2, typeof(T2), 1);
        ValidateInvokeArg(arg2, t3, typeof(T3), 2);
        ValidateInvokeArg(arg3, t4, typeof(T4), 3);
        var sig = new IrFunctionSignature(IrType.Void, t1.ToIrType(), t2.ToIrType(), t3.ToIrType(), t4.ToIrType());
        HostHelperDelegate invoker = (host, args) =>
        {
            var v0 = JitTypeHelpers.MarshalIn<T1>(host.Handles, args[0]);
            var v1 = JitTypeHelpers.MarshalIn<T2>(host.Handles, args[1]);
            var v2 = JitTypeHelpers.MarshalIn<T3>(host.Handles, args[2]);
            var v3 = JitTypeHelpers.MarshalIn<T4>(host.Handles, args[3]);
            callback(v0, v1, v2, v3);
            return 0;
        };
        return new JitInvokeExpression(null, callback, typeof(Action<T1, T2, T3, T4>), JitType.Void, null, [arg0, arg1, arg2, arg3], [t1, t2, t3, t4], sig, invoker);
    }

    private static void ValidateDynamicCallback(JitExpression callback, Type expectedDelegateType)
    {
        ArgumentNullException.ThrowIfNull(callback);
        if (callback.Type != JitType.Object)
            throw new ArgumentException($"Invoke callback expression must have type JitType.Object (got {callback.Type}).", nameof(callback));
        ValidateClrCompatibility(GetExpressionClrType(callback), expectedDelegateType, "Invoke callback");
    }

    private static void ValidateInvokeArg(JitExpression arg, JitType expectedJitType, Type expectedClrType, int index)
    {
        ArgumentNullException.ThrowIfNull(arg, $"arg{index}");
        if (arg.Type != expectedJitType)
            throw new ArgumentException($"Invoke argument {index} has type {arg.Type}, expected {expectedJitType}.", $"arg{index}");
        ValidateClrCompatibility(GetExpressionClrType(arg), expectedClrType, $"Invoke argument {index}");
    }
}
