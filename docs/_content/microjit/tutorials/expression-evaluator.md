---
title: Expression Evaluator (NCalc)
description: Tutorial on lowering NCalc expression ASTs to MicroJit IR for 170x faster NativeAOT-compatible evaluation and 12x faster cold compilation.
---

This tutorial walks through `samples/MicroJit.Sample.NCalc`, which implements NCalc's `ILogicalExpressionVisitor<ValF64>` to compile dynamic formulas directly into native x86-64/ARM64 machine code.

## Architecture Overview

1. **Parse with NCalc**: `new Expression(formula).GetLogicalExpression()` produces an immutable AST.
2. **Lower AST → MicroJit IR**: Walk the AST with `ILogicalExpressionVisitor<ValF64>`:
   - Up to 4 parameters pass directly in CPU registers (`fn.ArgF64(0..3)`).
   - More than 4 parameters load from a caller-supplied `ReadOnlySpan<double>` buffer (`BufferId(0)`).
   - Built-in hardware ops (`Sqrt`, `Abs`, `Floor`, `Ceil`, `Min`, `Max`) emit single SSE2/SSE4.1/ARM64 instructions.
   - Transcendental functions (`Sin`, `Cos`, `Tan`, `Pow`, `Exp`, `Log10`) register lazily on `HostHelperRegistry`.
3. **Compile & Execute**: Pure acyclic formulas automatically qualify for `[SuppressGCTransition]`, running in **~14 ns/call**.

## Lowering Binary & Short-Circuit Expressions

```csharp
public ValF64 Visit(BinaryExpression expression)
{
    if (expression.Type == BinaryExpressionType.And)
    {
        var res = _fn.DeclareLocalF64();
        var lhs = expression.LeftExpression.Accept(this);
        _fn.IfElse(
            _fn.Ne(lhs, _fn.ConstF64(0.0)),
            () => _fn.StoreLocal(res, _fn.ToF64(_fn.Ne(expression.RightExpression.Accept(this), _fn.ConstF64(0.0)))),
            () => _fn.StoreLocal(res, _fn.ConstF64(0.0)));
        return _fn.LoadLocal(res);
    }

    var left = expression.LeftExpression.Accept(this);
    var right = expression.RightExpression.Accept(this);

    return expression.Type switch
    {
        BinaryExpressionType.Plus  => _fn.Add(left, right),
        BinaryExpressionType.Minus => _fn.Sub(left, right),
        BinaryExpressionType.Times => _fn.Mul(left, right),
        BinaryExpressionType.Div   => _fn.Div(left, right),
        BinaryExpressionType.Greater => _fn.ToF64(_fn.Gt(left, right)),
        BinaryExpressionType.Exponentiation =>
            _fn.CallHelperF64(GetOrRegister2("Pow", Math.Pow), left.AsValue(), right.AsValue()),
        _ => throw new NotSupportedException($"Operator {expression.Type} not supported."),
    };
}
```

## Mapping Functions to Hardware vs Host Helpers

```csharp
if (args.Count == 1)
{
    var a0 = args[0].Accept(this);
    return name.ToLowerInvariant() switch
    {
        "sqrt"    => _fn.Sqrt(a0),     // sqrtsd / fsqrt (0 transitions)
        "abs"     => _fn.Abs(a0),      // bitmask / fabs
        "floor"   => _fn.Floor(a0),    // roundsd / frintm
        "ceiling" => _fn.Ceil(a0),     // roundsd / frintp
        "sin"     => _fn.CallHelperF64(GetOrRegister1("Sin", Math.Sin), a0.AsValue()),
        "cos"     => _fn.CallHelperF64(GetOrRegister1("Cos", Math.Cos), a0.AsValue()),
        _         => throw new NotSupportedException($"Unsupported function '{name}'."),
    };
}
```

## Compiling and Running with `ExecutionSession`

```csharp
var expr = new Expression("if(x > 100, x * y * 0.85, x * y) + Min(z, 25.0) - Abs(w)");
using var compiled = NCalcMicroJitCompiler.Compile(expr.GetLogicalExpression()!, ["x", "y", "z", "w"]);

using var session = compiled.CreateSession();
double result = session.InvokeF64(120.5, 4.75, 16.0, -3.25);
```

## Results

On `PricingRule`, MicroJit evaluates in **17.7 ns** (**93.4× faster** than NCalc's interpreter at 1649.9 ns) and compiles + executes the first call in **59.2 µs** vs **487.4 µs** for `FastExpressionCompiler` (**8.2× faster cold start**).

See the full runnable source in [`samples/MicroJit.Sample.NCalc`](https://github.com/sebastienros/microjit/tree/main/samples/MicroJit.Sample.NCalc) and full numbers on [Benchmarks](../benchmarks/index.md).
