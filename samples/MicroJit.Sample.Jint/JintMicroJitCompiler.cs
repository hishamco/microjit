using Acornima;
using Acornima.Ast;
using MicroJit.Ir;
using MicroJit.Runtime;

namespace MicroJit.Sample.Jint;

/// <summary>
/// Prototype NativeAOT-compatible baseline JIT tier for JavaScript numeric hot functions,
/// parsing real JavaScript via Jint's Acornima parser and lowering ASTs directly into
/// MicroJit IR -> native x64/ARM64 machine code with fuel-budget sandboxing.
/// Zero unsafe code, zero reflection, zero System.Reflection.Emit!
/// </summary>
public static class JintMicroJitCompiler
{
    public sealed class CompiledJsScript : IDisposable
    {
        public CompiledModule Module { get; }

        internal CompiledJsScript(CompiledModule module) => Module = module;

        public CompiledFunction GetFunction(string name) => Module.GetFunction(name);

        public double Invoke(string name, double a0 = 0, double a1 = 0, double a2 = 0, double a3 = 0, ExecutionOptions? options = null)
            => Module.GetFunction(name).InvokeF64(a0, a1, a2, a3, options: options);

        public ExecutionSession CreateSession(string name, ExecutionOptions? options = null)
            => Module.CreateSession(name, options);

        public void Dispose() => Module.Dispose();
    }

    public static CompiledJsScript CompileScript(string jsSource, JitBackendKind backend = JitBackendKind.NativeJit)
    {
        var parser = new Parser();
        var script = parser.ParseScript(jsSource);

        var mb = new IrModuleBuilder();
        var helpers = new HostHelperRegistry();
        var helperCache = new Dictionary<string, HelperId>(StringComparer.Ordinal);

        // Pass 1: collect all top-level FunctionDeclarations so mutually/self-recursive calls resolve cleanly
        var fnDecls = new List<FunctionDeclaration>();
        var fnBuilders = new Dictionary<string, (IrFunctionBuilder Builder, FuncId Id, int ParamCount)>(StringComparer.Ordinal);

        foreach (var node in script.Body)
        {
            if (node is FunctionDeclaration decl && decl.Id is not null)
            {
                if (decl.Params.Count > IrFunctionSignature.MaxParameters)
                    throw new NotSupportedException($"Function '{decl.Id.Name}' has {decl.Params.Count} params (max {IrFunctionSignature.MaxParameters}).");
                var pTypes = Enumerable.Repeat(IrType.F64, decl.Params.Count).ToArray();
                var fb = mb.DefineFunction(decl.Id.Name, IrType.F64, pTypes);
                fnBuilders[decl.Id.Name] = (fb, fb.FuncId, decl.Params.Count);
                fnDecls.Add(decl);
            }
        }

        if (fnDecls.Count == 0)
            throw new ArgumentException("Script must contain at least one top-level function declaration.");

        // Pass 2: lower each function body to MicroJit IR
        foreach (var decl in fnDecls)
        {
            var (fb, _, _) = fnBuilders[decl.Id!.Name];
            var vars = new Dictionary<string, LocalF64>(StringComparer.Ordinal);

            for (int i = 0; i < decl.Params.Count; i++)
            {
                if (decl.Params[i] is not Identifier paramId)
                    throw new NotSupportedException("Only simple identifier parameters are supported in this sample.");
                var loc = fb.DeclareLocalF64();
                fb.StoreLocal(loc, fb.ArgF64(i));
                vars[paramId.Name] = loc;
            }

            var ctx = new LoweringContext(mb, fb, helpers, helperCache, fnBuilders, vars);
            EmitStatementList(ctx, decl.Body.Body);

            // Implicit JS `return undefined` -> NaN fallback if control reaches end of function
            fb.Return(fb.ConstF64(double.NaN));
        }

        var module = mb.Build(verify: true);
        var compiled = JitCompiler.Compile(module, helpers.Count > 0 ? helpers : null, backend);
        return new CompiledJsScript(compiled);
    }

    private sealed class LoweringContext
    {
        public IrModuleBuilder Mb { get; }
        public IrFunctionBuilder Fn { get; }
        public HostHelperRegistry Helpers { get; }
        public Dictionary<string, HelperId> HelperCache { get; }
        public Dictionary<string, (IrFunctionBuilder Builder, FuncId Id, int ParamCount)> Functions { get; }
        public Dictionary<string, LocalF64> Vars { get; }

        public LoweringContext(
            IrModuleBuilder mb,
            IrFunctionBuilder fn,
            HostHelperRegistry helpers,
            Dictionary<string, HelperId> helperCache,
            Dictionary<string, (IrFunctionBuilder Builder, FuncId Id, int ParamCount)> functions,
            Dictionary<string, LocalF64> vars)
        {
            Mb = mb;
            Fn = fn;
            Helpers = helpers;
            HelperCache = helperCache;
            Functions = functions;
            Vars = vars;
        }

        public HelperId GetOrRegisterMath1(string name, Func<double, double> impl)
        {
            if (HelperCache.TryGetValue(name, out var id)) return id;
            id = Mb.DeclareHelper(IrType.F64, IrType.F64);
            Helpers.RegisterF64(impl);
            HelperCache[name] = id;
            return id;
        }

        public HelperId GetOrRegisterMath2(string name, Func<double, double, double> impl)
        {
            if (HelperCache.TryGetValue(name, out var id)) return id;
            id = Mb.DeclareHelper(IrType.F64, IrType.F64, IrType.F64);
            Helpers.RegisterF64(impl);
            HelperCache[name] = id;
            return id;
        }
    }

    private static void EmitStatementList(LoweringContext ctx, in NodeList<Statement> stmts)
    {
        for (int i = 0; i < stmts.Count; i++)
            EmitStatement(ctx, stmts[i]);
    }

    private static void EmitStatement(LoweringContext ctx, Statement stmt)
    {
        var fn = ctx.Fn;
        switch (stmt)
        {
            case BlockStatement block:
                EmitStatementList(ctx, block.Body);
                break;

            case VariableDeclaration varDecl:
                foreach (var d in varDecl.Declarations)
                {
                    if (d.Id is not Identifier id)
                        throw new NotSupportedException("Destructuring declarations are not supported in this sample.");
                    if (!ctx.Vars.TryGetValue(id.Name, out var loc))
                    {
                        loc = fn.DeclareLocalF64();
                        ctx.Vars[id.Name] = loc;
                    }
                    var initVal = d.Init is not null ? EmitExpr(ctx, d.Init) : fn.ConstF64(double.NaN);
                    fn.StoreLocal(loc, initVal);
                }
                break;

            case ExpressionStatement exprStmt:
                _ = EmitExpr(ctx, exprStmt.Expression);
                break;

            case ReturnStatement retStmt:
                fn.Return(retStmt.Argument is not null ? EmitExpr(ctx, retStmt.Argument) : fn.ConstF64(double.NaN));
                break;

            case IfStatement ifStmt:
                if (ifStmt.Alternate is not null)
                {
                    fn.IfElse(
                        EmitTruthy(ctx, ifStmt.Test),
                        () => EmitStatement(ctx, ifStmt.Consequent),
                        () => EmitStatement(ctx, ifStmt.Alternate));
                }
                else
                {
                    fn.If(
                        EmitTruthy(ctx, ifStmt.Test),
                        () => EmitStatement(ctx, ifStmt.Consequent));
                }
                break;

            case WhileStatement whileStmt:
                fn.While(
                    () => EmitTruthy(ctx, whileStmt.Test),
                    () => EmitStatement(ctx, whileStmt.Body),
                    fuelPerIteration: 1);
                break;

            case ForStatement forStmt:
                if (forStmt.Init is Statement initStmt)
                    EmitStatement(ctx, initStmt);
                else if (forStmt.Init is Expression initExpr)
                    _ = EmitExpr(ctx, initExpr);

                fn.While(
                    () => forStmt.Test is not null ? EmitTruthy(ctx, forStmt.Test) : fn.ConstI32(1),
                    () =>
                    {
                        EmitStatement(ctx, forStmt.Body);
                        if (forStmt.Update is not null)
                            _ = EmitExpr(ctx, forStmt.Update);
                    },
                    fuelPerIteration: 1);
                break;

            case EmptyStatement:
                break;

            default:
                throw new NotSupportedException($"JS statement {stmt.GetType().Name} is not supported in this sample.");
        }
    }

    private static ValI32 EmitTruthy(LoweringContext ctx, Expression expr)
    {
        var fn = ctx.Fn;
        if (expr is NonLogicalBinaryExpression bin && bin.Operator is Operator.Equality or Operator.StrictEquality
            or Operator.Inequality or Operator.StrictInequality
            or Operator.LessThan or Operator.LessThanOrEqual
            or Operator.GreaterThan or Operator.GreaterThanOrEqual)
        {
            var l = EmitExpr(ctx, bin.Left);
            var r = EmitExpr(ctx, bin.Right);
            return bin.Operator switch
            {
                Operator.Equality or Operator.StrictEquality => fn.Eq(l, r),
                Operator.Inequality or Operator.StrictInequality => fn.Ne(l, r),
                Operator.LessThan => fn.Lt(l, r),
                Operator.LessThanOrEqual => fn.Le(l, r),
                Operator.GreaterThan => fn.Gt(l, r),
                Operator.GreaterThanOrEqual => fn.Ge(l, r),
                _ => throw new NotSupportedException(),
            };
        }

        if (expr is BooleanLiteral bl)
            return fn.ConstI32(bl.Value ? 1 : 0);

        var val = EmitExpr(ctx, expr);
        // JS truthiness for numbers: val != 0 && !isNaN(val) -> (val != 0) & (val == val)
        return fn.And(fn.Ne(val, fn.ConstF64(0.0)), fn.Eq(val, val));
    }

    private static ValF64 EmitExpr(LoweringContext ctx, Expression expr)
    {
        var fn = ctx.Fn;
        switch (expr)
        {
            case NumericLiteral num:
                return fn.ConstF64(num.Value);

            case BooleanLiteral bl:
                return fn.ConstF64(bl.Value ? 1.0 : 0.0);

            case Identifier id:
                if (id.Name == "NaN") return fn.ConstF64(double.NaN);
                if (id.Name == "Infinity") return fn.ConstF64(double.PositiveInfinity);
                if (!ctx.Vars.TryGetValue(id.Name, out var loc))
                    throw new KeyNotFoundException($"Unknown JS variable '{id.Name}'.");
                return fn.LoadLocal(loc);

            case NonUpdateUnaryExpression unary:
            {
                var operand = EmitExpr(ctx, unary.Argument);
                return unary.Operator switch
                {
                    Operator.UnaryNegation => fn.Neg(operand),
                    Operator.UnaryPlus => operand,
                    Operator.LogicalNot => fn.ToF64(fn.Eq(EmitTruthy(ctx, unary.Argument), fn.ConstI32(0))),
                    Operator.BitwiseNot => fn.ToF64(fn.Xor(fn.ToI32(operand), fn.ConstI32(-1))),
                    _ => throw new NotSupportedException($"Unary operator {unary.Operator} not supported."),
                };
            }

            case UpdateExpression upd:
            {
                if (upd.Argument is not Identifier updId || !ctx.Vars.TryGetValue(updId.Name, out var updLoc))
                    throw new NotSupportedException("UpdateExpression target must be a local variable.");
                var oldVal = fn.LoadLocal(updLoc);
                var delta = upd.Operator == Operator.Increment ? fn.ConstF64(1.0) : fn.ConstF64(-1.0);
                var newVal = fn.Add(oldVal, delta);
                fn.StoreLocal(updLoc, newVal);
                return upd.Prefix ? newVal : oldVal;
            }

            case AssignmentExpression assign:
            {
                if (assign.Left is not Identifier assignId || !ctx.Vars.TryGetValue(assignId.Name, out var assignLoc))
                    throw new NotSupportedException("Assignment target must be a declared local variable.");
                var rhs = EmitExpr(ctx, assign.Right);
                ValF64 res = assign.Operator switch
                {
                    Operator.Assignment => rhs,
                    Operator.AdditionAssignment => fn.Add(fn.LoadLocal(assignLoc), rhs),
                    Operator.SubtractionAssignment => fn.Sub(fn.LoadLocal(assignLoc), rhs),
                    Operator.MultiplicationAssignment => fn.Mul(fn.LoadLocal(assignLoc), rhs),
                    Operator.DivisionAssignment => fn.Div(fn.LoadLocal(assignLoc), rhs),
                    _ => throw new NotSupportedException($"Assignment operator {assign.Operator} not supported."),
                };
                fn.StoreLocal(assignLoc, res);
                return res;
            }

            case LogicalExpression logical:
            {
                var res = fn.DeclareLocalF64();
                var lhs = EmitExpr(ctx, logical.Left);
                var isTruthy = fn.And(fn.Ne(lhs, fn.ConstF64(0.0)), fn.Eq(lhs, lhs));
                if (logical.Operator == Operator.LogicalAnd)
                {
                    fn.IfElse(isTruthy,
                        () => fn.StoreLocal(res, EmitExpr(ctx, logical.Right)),
                        () => fn.StoreLocal(res, lhs));
                }
                else if (logical.Operator == Operator.LogicalOr)
                {
                    fn.IfElse(isTruthy,
                        () => fn.StoreLocal(res, lhs),
                        () => fn.StoreLocal(res, EmitExpr(ctx, logical.Right)));
                }
                else
                {
                    throw new NotSupportedException($"Logical operator {logical.Operator} not supported.");
                }
                return fn.LoadLocal(res);
            }

            case ConditionalExpression cond:
            {
                var res = fn.DeclareLocalF64();
                fn.IfElse(
                    EmitTruthy(ctx, cond.Test),
                    () => fn.StoreLocal(res, EmitExpr(ctx, cond.Consequent)),
                    () => fn.StoreLocal(res, EmitExpr(ctx, cond.Alternate)));
                return fn.LoadLocal(res);
            }

            case NonLogicalBinaryExpression bin:
            {
                var l = EmitExpr(ctx, bin.Left);
                var r = EmitExpr(ctx, bin.Right);
                return bin.Operator switch
                {
                    Operator.Addition => fn.Add(l, r),
                    Operator.Subtraction => fn.Sub(l, r),
                    Operator.Multiplication => fn.Mul(l, r),
                    Operator.Division => fn.Div(l, r),
                    // IEEE-754 truncated remainder: l - trunc(l / r) * r
                    Operator.Remainder => EmitJsRemainder(fn, l, r),
                    Operator.Exponentiation => fn.CallHelperF64(ctx.GetOrRegisterMath2("pow", Math.Pow), l.AsValue(), r.AsValue()),
                    Operator.Equality or Operator.StrictEquality => fn.ToF64(fn.Eq(l, r)),
                    Operator.Inequality or Operator.StrictInequality => fn.ToF64(fn.Ne(l, r)),
                    Operator.LessThan => fn.ToF64(fn.Lt(l, r)),
                    Operator.LessThanOrEqual => fn.ToF64(fn.Le(l, r)),
                    Operator.GreaterThan => fn.ToF64(fn.Gt(l, r)),
                    Operator.GreaterThanOrEqual => fn.ToF64(fn.Ge(l, r)),
                    Operator.BitwiseOr => fn.ToF64(fn.Or(fn.ToI32(l), fn.ToI32(r))),
                    Operator.BitwiseAnd => fn.ToF64(fn.And(fn.ToI32(l), fn.ToI32(r))),
                    Operator.BitwiseXor => fn.ToF64(fn.Xor(fn.ToI32(l), fn.ToI32(r))),
                    Operator.LeftShift => fn.ToF64(fn.Shl(fn.ToI32(l), fn.ToI32(r))),
                    Operator.RightShift => fn.ToF64(fn.ShrS(fn.ToI32(l), fn.ToI32(r))),
                    Operator.UnsignedRightShift => fn.ToF64(fn.ToI64Unsigned(fn.ShrU(fn.ToI32(l), fn.ToI32(r)))),
                    _ => throw new NotSupportedException($"Binary operator {bin.Operator} not supported."),
                };
            }

            case CallExpression call:
                return EmitCall(ctx, call);

            default:
                throw new NotSupportedException($"JS expression {expr.GetType().Name} is not supported in this sample.");
        }
    }

    private static ValF64 EmitJsRemainder(IrFunctionBuilder fn, ValF64 l, ValF64 r)
    {
        var q = fn.Div(l, r);
        var truncQ = fn.ToF64(fn.ToI64(q));
        return fn.Sub(l, fn.Mul(truncQ, r));
    }

    private static ValF64 EmitCall(LoweringContext ctx, CallExpression call)
    {
        var fn = ctx.Fn;

        // Math.* built-ins -> native hardware instructions (Sqrt/Abs/Floor/Ceil/Min/Max) or host helper!
        if (call.Callee is MemberExpression { Computed: false, Object: Identifier { Name: "Math" }, Property: Identifier prop })
        {
            if (call.Arguments.Count == 1)
            {
                var a0 = EmitExpr(ctx, (Expression)call.Arguments[0]);
                return prop.Name switch
                {
                    "sqrt" => fn.Sqrt(a0),
                    "abs" => fn.Abs(a0),
                    "floor" => fn.Floor(a0),
                    "ceil" => fn.Ceil(a0),
                    "sin" => fn.CallHelperF64(ctx.GetOrRegisterMath1("sin", Math.Sin), a0.AsValue()),
                    "cos" => fn.CallHelperF64(ctx.GetOrRegisterMath1("cos", Math.Cos), a0.AsValue()),
                    _ => throw new NotSupportedException($"Math.{prop.Name} not supported."),
                };
            }
            if (call.Arguments.Count == 2)
            {
                var a0 = EmitExpr(ctx, (Expression)call.Arguments[0]);
                var a1 = EmitExpr(ctx, (Expression)call.Arguments[1]);
                return prop.Name switch
                {
                    "min" => fn.Min(a0, a1),
                    "max" => fn.Max(a0, a1),
                    "pow" => fn.CallHelperF64(ctx.GetOrRegisterMath2("pow", Math.Pow), a0.AsValue(), a1.AsValue()),
                    _ => throw new NotSupportedException($"Math.{prop.Name} not supported."),
                };
            }
        }

        // Local JS function calls (including recursion!)
        if (call.Callee is Identifier fnId && ctx.Functions.TryGetValue(fnId.Name, out var target))
        {
            if (call.Arguments.Count != target.ParamCount)
                throw new InvalidOperationException($"Function '{fnId.Name}' expects {target.ParamCount} args, got {call.Arguments.Count}.");
            var args = new IrValue[target.ParamCount];
            for (int i = 0; i < target.ParamCount; i++)
                args[i] = EmitExpr(ctx, (Expression)call.Arguments[i]).AsValue();
            return fn.CallLocalF64(target.Id, args);
        }

        throw new NotSupportedException($"Unsupported call target {call.Callee.GetType().Name}.");
    }
}
