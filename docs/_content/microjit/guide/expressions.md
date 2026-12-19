---
title: Expression Trees API
description: Build and compile NativeAOT-safe C# expression trees with MicroJit.Expressions — a high-level AST inspired by System.Linq.Expressions that lowers to verified MicroJit IR.
---

Alongside the low-level `MicroJit.Ir` builder, MicroJit includes **`MicroJit.Expressions`** — a high-level, reflection-free expression tree AST modeled after `System.Linq.Expressions`.

Every node lives in its own `Jit`-prefixed hierarchy (`JitExpression`, `JitParameterExpression`, `JitBinaryExpression`, `JitLambdaExpression`, `JitType`, `JitExpressionVisitor`) so it can coexist in the same file as `System.Linq.Expressions` without `CS0104` ambiguities, while staying **100% NativeAOT-compatible** (zero `System.Reflection`, zero `MakeGenericType`, zero `Reflection.Emit`).

## Quick Start

```csharp
using MicroJit.Expressions;

var x = JitExpression.Parameter(JitType.Double, "x");
var y = JitExpression.Parameter(JitType.Double, "y");

// Supports both C# operator overloads and System.Linq.Expressions-style factories
var expr = JitExpression.Func<double, double, double>(
    JitExpression.Sqrt(x * x + y * y),
    x, y);

// Option 1: Explicit lifetime management + ExecutionSession for hot loops
using var compiled = expr.Compile();
double h1 = compiled.Delegate(3.0, 4.0); // 5.0

// Option 2: Standard .NET delegate directly (GC reclaims executable memory when collected)
Func<double, double, double> hypot = expr.CompileDelegate();
double h2 = hypot(5.0, 12.0); // 13.0
```

## Type System (`JitType`)

`MicroJit.Expressions` defines its own compact, reflection-free value type enum:

| `JitType` | C# Type | Lowered `IrType` | Notes |
| --- | --- | --- | --- |
| `JitType.Void` | `void` | `IrType.Void` | Statements, void blocks, `Action` lambdas |
| `JitType.Bool` | `bool` | `IrType.I32` (`0` / `1`) | First-class boolean type for comparisons, `AndAlso`, `OrElse`, `Not`, `Condition` |
| `JitType.Int32` | `int` | `IrType.I32` | Signed 32-bit integer (plus unsigned compare/shift helpers) |
| `JitType.Int64` | `long` | `IrType.I64` | Signed 64-bit integer |
| `JitType.Double` | `double` | `IrType.F64` | IEEE-754 double with hardware `Sqrt`, `Abs`, `Floor`, `Ceiling`, `Min`, `Max` |
| `JitType.BufferWindow` | *(scoped handle)* | `IrType.Ptr` | Lexically scoped hoisted buffer slice created by `UsingWindow` |

Implicit conversions from `bool`, `int`, `long`, and `double` literals let you write `x * 2 + 1` or `JitExpression.LessThan(i, 10)` without repetitive `Constant(...)` calls. Equality operators (`==`, `!=`) are intentionally **not** overloaded so reference identity on `JitParameterExpression` and `JitLabelTarget` works just like `System.Linq.Expressions`.

## Blocks, Variables, Assignments & Short-Circuit Logic

```csharp
var n = JitExpression.Parameter(JitType.Int32, "n");
var sum = JitExpression.Variable(JitType.Int32, "sum");
var i = JitExpression.Variable(JitType.Int32, "i");

var sumEven = JitExpression.Func<int, int>(
    JitExpression.Block(
        [sum],
        JitExpression.For(
            i, 1,
            JitExpression.LessThanOrEqual(i, n),
            JitExpression.PreIncrementAssign(i),
            JitExpression.IfThen(
                JitExpression.AndAlso(
                    JitExpression.GreaterThan(i, 0),
                    JitExpression.Equal(i % 2, 0)),
                JitExpression.AddAssign(sum, i)),
            fuelPerIteration: 1),
        sum),
    n).CompileDelegate();

int total = sumEven(10); // 30
```

- **Lexical scoping & shadowing**: `Block` variables are zero-initialized on every entry (safe inside loops) and restore shadowed outer bindings on exit.
- **Short-circuiting**: `AndAlso` (`&&`) and `OrElse` (`||`) skip evaluating the right-hand side whenever the left-hand side decides the result.
- **Compound assignments & inc/dec**: `Assign`, `AddAssign`, `SubtractAssign`, `MultiplyAssign`, `DivideAssign`, `ModuloAssign`, `AndAssign`, `OrAssign`, `ExclusiveOrAssign`, `LeftShiftAssign`, `RightShiftAssign`, `PreIncrementAssign`, `PreDecrementAssign`, `PostIncrementAssign`, and `PostDecrementAssign` all work on block variables and lambda parameters.

## Loops, Switch, Goto/Label & Early Return

- **`Loop(body, breakLabel, continueLabel, fuelPerIteration)`**: Supports valued `breakLabel` targets (e.g. `JitExpression.Label(JitType.Int32, "result")` + `JitExpression.Break(breakLabel, value)`).
- **`While` / `For`**: Structured loops with optional `breakLabel`, `continueLabel`, and automatic `fuelPerIteration` sandboxing.
- **`Switch`**: Supports both statements and valued expressions, multiple keys per `SwitchCase(body, 1, 2, 3)`, and non-zero-based ranges. Dense ranges (span ≤ 256) automatically lower to an O(1) native jump table.
- **`Return(value)` & `Trap(kind, type)`**: Direct early return from the enclosing lambda or clean sandboxed runtime traps (`JitTrapException`).

## Multi-Function Programs, Recursion & Host Helpers

Use `JitProgramBuilder` when you need multiple functions, recursion, constant data / ASCII bitmaps, or managed C# host callbacks:

```csharp
var program = new JitProgramBuilder();
var hSin = program.AddHelper(Math.Sin, "sin");

var fib = program.DeclareFunction("fib", JitType.Int64, JitType.Int32);
var n = JitExpression.Parameter(JitType.Int32, "n");
program.DefineFunction(fib, JitExpression.Lambda(
    JitExpression.Condition(
        JitExpression.LessThanOrEqual(n, 1),
        JitExpression.Convert(n, JitType.Int64),
        JitExpression.Call(fib, n - 1) + JitExpression.Call(fib, n - 2)),
    n));

var x = JitExpression.Parameter(JitType.Double, "x");
program.DefineFunction("sin_plus_one", JitExpression.Lambda(
    JitExpression.Call(hSin, x) + 1.0,
    x));

using var module = program.Compile();
long f10 = module.GetFunction("fib").InvokeI64(10);                // 55
double s = module.GetFunction("sin_plus_one").InvokeF64(Math.PI / 2); // 2.0
```

## Memory-Safe Buffers, Hoisted Windows & SIMD Scans

`MicroJit.Expressions` exposes MicroJit's bounds-checked buffers, lexically scoped `UsingWindow` slices, and AVX2/SSE2 scan intrinsics directly:

```csharp
var buf = new BufferId(0);
var off = JitExpression.Parameter(JitType.Int32, "off");

// Validate an 8-byte writable slice once, then read & write with zero per-element bounds checks
var scaleInPlace = JitExpression.Lambda(
    "scale_in_place",
    JitExpression.UsingWindow(buf, off, byteLength: 8, writable: true, w =>
        JitExpression.Block(
            JitExpression.WindowStoreInt32(w, 4, JitExpression.WindowLoadInt32(w, 0) * 3),
            JitExpression.WindowLoadInt32(w, 4))),
    [off]);

using var compiled = scaleInPlace.Compile();
int result = compiled.InvokeInt32(myByteSpan, 4);
```

Because `UsingWindow` binds the `BufferWindow` parameter strictly within its callback scope, leaking a window handle out of scope is rejected statically during lowering and IR verification.

## AST Rewriting with `JitExpressionVisitor`

Subclass `JitExpressionVisitor` to inspect, optimize, constant-fold, or substitute parameters before lowering to IR:

```csharp
sealed class DoubleConstantsVisitor : JitExpressionVisitor
{
    protected internal override JitExpression VisitConstant(JitConstantExpression node)
        => node.Type == JitType.Int32
            ? JitExpression.Constant(node.Int32Value * 2)
            : node;
}
```

Every node implements an allocation-free `Update(...)` fast path that returns `this` unchanged when no child was rewritten.

## Choosing Between `MicroJit.Expressions` and `MicroJit.Ir`

- Use **`MicroJit.Expressions`** when you want familiar C# expression-tree ergonomics, `JitType.Bool`, short-circuiting `AndAlso`/`OrElse`, lexical `Block` scoping, `JitExpressionVisitor` transforms, or direct `Func<...>` / `Action<...>` delegates.
- Use **`MicroJit.Ir`** directly when you want zero-AST-allocation streaming emission straight from your own bytecode/AST compiler (e.g., a regex compiler or template engine). Both compile through the exact same `IrVerifier` and native x64/ARM64 backends with identical runtime performance.
