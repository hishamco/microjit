using MicroJit.Ir;
using MicroJit.Runtime;
using NCalc;
using NCalc.Visitors;

namespace MicroJit.Sample.NCalc;

/// <summary>
/// Compiles NCalc LogicalExpression ASTs directly into MicroJit IR -> native x64/ARM64 machine code.
/// Works identically in NativeAOT and CoreCLR with zero unsafe code and zero reflection!
/// </summary>
public static class NCalcMicroJitCompiler
{
    public sealed class CompiledNCalcExpression : IDisposable
    {
        public CompiledModule Module { get; }
        public CompiledFunction EvalFn { get; }
        public IReadOnlyList<string> ParameterNames { get; }
        public bool UsesBufferParams { get; }

        internal CompiledNCalcExpression(
            CompiledModule module,
            CompiledFunction evalFn,
            string[] parameterNames,
            bool usesBufferParams)
        {
            Module = module;
            EvalFn = evalFn;
            ParameterNames = parameterNames;
            UsesBufferParams = usesBufferParams;
        }

        public double Evaluate(double a0 = 0, double a1 = 0, double a2 = 0, double a3 = 0)
            => EvalFn.InvokeF64(a0, a1, a2, a3);

        public double Evaluate(ReadOnlySpan<double> parameters)
            => EvalFn.InvokeF64WithDoubles(parameters);

        public ExecutionSession CreateSession() => EvalFn.CreateSession();

        public void Dispose() => Module.Dispose();
    }

    public static CompiledNCalcExpression Compile(
        LogicalExpression ast,
        string[] parameterNames,
        JitBackendKind backend = JitBackendKind.NativeJit)
    {
        bool useBuffer = parameterNames.Length > IrFunctionSignature.MaxParameters;
        var mb = new IrModuleBuilder();
        var helpers = new HostHelperRegistry();

        var paramTypes = useBuffer
            ? Array.Empty<IrType>()
            : Enumerable.Repeat(IrType.F64, parameterNames.Length).ToArray();

        var fn = mb.DefineFunction("eval", IrType.F64, paramTypes);
        var paramMap = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        for (int i = 0; i < parameterNames.Length; i++)
            paramMap[parameterNames[i]] = i;

        var visitor = new IrLoweringVisitor(mb, fn, helpers, paramMap, useBuffer);
        var result = ast.Accept(visitor);
        fn.Return(result);

        var module = mb.Build(verify: true);
        var compiled = JitCompiler.Compile(module, helpers.Count > 0 ? helpers : null, backend);
        return new CompiledNCalcExpression(compiled, compiled.GetFunction("eval"), parameterNames, useBuffer);
    }

    private sealed class IrLoweringVisitor : ILogicalExpressionVisitor<ValF64>
    {
        private readonly IrModuleBuilder _mb;
        private readonly IrFunctionBuilder _fn;
        private readonly HostHelperRegistry _helpers;
        private readonly Dictionary<string, int> _paramMap;
        private readonly bool _useBuffer;
        private readonly Dictionary<string, HelperId> _helperCache = new(StringComparer.OrdinalIgnoreCase);

        public IrLoweringVisitor(
            IrModuleBuilder mb,
            IrFunctionBuilder fn,
            HostHelperRegistry helpers,
            Dictionary<string, int> paramMap,
            bool useBuffer)
        {
            _mb = mb;
            _fn = fn;
            _helpers = helpers;
            _paramMap = paramMap;
            _useBuffer = useBuffer;
        }

        private HelperId GetOrRegister1(string name, Func<double, double> impl)
        {
            if (_helperCache.TryGetValue(name, out var id)) return id;
            id = _mb.DeclareHelper(IrType.F64, IrType.F64);
            _helpers.RegisterF64(impl);
            _helperCache[name] = id;
            return id;
        }

        private HelperId GetOrRegister2(string name, Func<double, double, double> impl)
        {
            if (_helperCache.TryGetValue(name, out var id)) return id;
            id = _mb.DeclareHelper(IrType.F64, IrType.F64, IrType.F64);
            _helpers.RegisterF64(impl);
            _helperCache[name] = id;
            return id;
        }

        public ValF64 Visit(ValueExpression expression)
        {
            double val = expression.Value switch
            {
                double d => d,
                float f => f,
                int i => i,
                long l => l,
                decimal m => (double)m,
                bool b => b ? 1.0 : 0.0,
                _ => throw new NotSupportedException($"Unsupported literal value type {expression.Value?.GetType().Name}."),
            };
            return _fn.ConstF64(val);
        }

        public ValF64 Visit(Identifier identifier)
        {
            if (!_paramMap.TryGetValue(identifier.Name, out int idx))
                throw new KeyNotFoundException($"Parameter '{identifier.Name}' not declared.");

            if (_useBuffer)
                return _fn.BufLoadF64(new BufferId(0), _fn.ConstI32(idx * sizeof(double)));

            return _fn.ArgF64(idx);
        }

        public ValF64 Visit(UnaryExpression expression)
        {
            var operand = expression.Expression.Accept(this);
            return expression.Type switch
            {
                UnaryExpressionType.Negate => _fn.Neg(operand),
                UnaryExpressionType.Positive => operand,
                UnaryExpressionType.Not => _fn.ToF64(_fn.Eq(operand, _fn.ConstF64(0.0))),
                _ => throw new NotSupportedException($"Unary operator {expression.Type} not supported."),
            };
        }

        public ValF64 Visit(BinaryExpression expression)
        {
            // Short-circuiting logical And / Or
            if (expression.Type == BinaryExpressionType.And)
            {
                var res = _fn.DeclareLocalF64();
                var lhs = expression.LeftExpression.Accept(this);
                _fn.IfElse(
                    _fn.Ne(lhs, _fn.ConstF64(0.0)),
                    () =>
                    {
                        var rhs = expression.RightExpression.Accept(this);
                        _fn.StoreLocal(res, _fn.ToF64(_fn.Ne(rhs, _fn.ConstF64(0.0))));
                    },
                    () => _fn.StoreLocal(res, _fn.ConstF64(0.0)));
                return _fn.LoadLocal(res);
            }

            if (expression.Type == BinaryExpressionType.Or)
            {
                var res = _fn.DeclareLocalF64();
                var lhs = expression.LeftExpression.Accept(this);
                _fn.IfElse(
                    _fn.Ne(lhs, _fn.ConstF64(0.0)),
                    () => _fn.StoreLocal(res, _fn.ConstF64(1.0)),
                    () =>
                    {
                        var rhs = expression.RightExpression.Accept(this);
                        _fn.StoreLocal(res, _fn.ToF64(_fn.Ne(rhs, _fn.ConstF64(0.0))));
                    });
                return _fn.LoadLocal(res);
            }

            var left = expression.LeftExpression.Accept(this);
            var right = expression.RightExpression.Accept(this);

            return expression.Type switch
            {
                BinaryExpressionType.Plus => _fn.Add(left, right),
                BinaryExpressionType.Minus => _fn.Sub(left, right),
                BinaryExpressionType.Times => _fn.Mul(left, right),
                BinaryExpressionType.Div => _fn.Div(left, right),
                BinaryExpressionType.Modulo => _fn.Sub(left, _fn.Mul(_fn.Floor(_fn.Div(left, right)), right)),
                BinaryExpressionType.Exponentiation => _fn.Pow(left, right),
                BinaryExpressionType.Equal => _fn.ToF64(_fn.Eq(left, right)),
                BinaryExpressionType.NotEqual => _fn.ToF64(_fn.Ne(left, right)),
                BinaryExpressionType.Lesser => _fn.ToF64(_fn.Lt(left, right)),
                BinaryExpressionType.LesserOrEqual => _fn.ToF64(_fn.Le(left, right)),
                BinaryExpressionType.Greater => _fn.ToF64(_fn.Gt(left, right)),
                BinaryExpressionType.GreaterOrEqual => _fn.ToF64(_fn.Ge(left, right)),
                _ => throw new NotSupportedException($"Binary operator {expression.Type} not supported."),
            };
        }

        private ValI32 VisitCondition(LogicalExpression expression)
        {
            if (expression is BinaryExpression bin)
            {
                switch (bin.Type)
                {
                    case BinaryExpressionType.Equal:
                        return _fn.Eq(bin.LeftExpression.Accept(this), bin.RightExpression.Accept(this));
                    case BinaryExpressionType.NotEqual:
                        return _fn.Ne(bin.LeftExpression.Accept(this), bin.RightExpression.Accept(this));
                    case BinaryExpressionType.Lesser:
                        return _fn.Lt(bin.LeftExpression.Accept(this), bin.RightExpression.Accept(this));
                    case BinaryExpressionType.LesserOrEqual:
                        return _fn.Le(bin.LeftExpression.Accept(this), bin.RightExpression.Accept(this));
                    case BinaryExpressionType.Greater:
                        return _fn.Gt(bin.LeftExpression.Accept(this), bin.RightExpression.Accept(this));
                    case BinaryExpressionType.GreaterOrEqual:
                        return _fn.Ge(bin.LeftExpression.Accept(this), bin.RightExpression.Accept(this));
                }
            }
            return _fn.Ne(expression.Accept(this), _fn.ConstF64(0.0));
        }

        public ValF64 Visit(TernaryExpression expression)
        {
            var res = _fn.DeclareLocalF64();
            _fn.IfElse(
                VisitCondition(expression.LeftExpression),
                () => _fn.StoreLocal(res, expression.MiddleExpression.Accept(this)),
                () => _fn.StoreLocal(res, expression.RightExpression.Accept(this)));
            return _fn.LoadLocal(res);
        }

        public ValF64 Visit(Function function)
        {
            string name = function.Identifier.Name;
            var args = function.Parameters;

            if (name.Equals("if", StringComparison.OrdinalIgnoreCase) && args.Count == 3)
            {
                var res = _fn.DeclareLocalF64();
                _fn.IfElse(
                    VisitCondition(args[0]),
                    () => _fn.StoreLocal(res, args[1].Accept(this)),
                    () => _fn.StoreLocal(res, args[2].Accept(this)));
                return _fn.LoadLocal(res);
            }

            if (args.Count == 1)
            {
                var a0 = args[0].Accept(this);
                return name.ToLowerInvariant() switch
                {
                    "sqrt" => _fn.Sqrt(a0),
                    "abs" => _fn.Abs(a0),
                    "floor" => _fn.Floor(a0),
                    "ceiling" => _fn.Ceil(a0),
                    "sin" => _fn.Sin(a0),
                    "cos" => _fn.Cos(a0),
                    "tan" => _fn.Tan(a0),
                    "asin" => _fn.Asin(a0),
                    "acos" => _fn.Acos(a0),
                    "atan" => _fn.Atan(a0),
                    "sinh" => _fn.Sinh(a0),
                    "cosh" => _fn.Cosh(a0),
                    "tanh" => _fn.Tanh(a0),
                    "exp" => _fn.Exp(a0),
                    "log" => _fn.Log(a0),
                    "log10" => _fn.Log10(a0),
                    "log2" => _fn.Log2(a0),
                    _ => throw new NotSupportedException($"1-arg function '{name}' not supported."),
                };
            }

            if (args.Count == 2)
            {
                var a0 = args[0].Accept(this);
                var a1 = args[1].Accept(this);
                return name.ToLowerInvariant() switch
                {
                    "min" => _fn.Min(a0, a1),
                    "max" => _fn.Max(a0, a1),
                    "pow" => _fn.Pow(a0, a1),
                    "atan2" => _fn.Atan2(a0, a1),
                    "log" => _fn.Div(_fn.Log(a0), _fn.Log(a1)),
                    _ => throw new NotSupportedException($"2-arg function '{name}' not supported."),
                };
            }

            throw new NotSupportedException($"Function '{name}' with {args.Count} args not supported.");
        }

        public ValF64 Visit(LogicalExpressionList list)
            => throw new NotSupportedException("LogicalExpressionList not supported.");
    }
}
