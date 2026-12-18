---
title: JavaScript Numeric JIT Tier (Jint)
description: Tutorial on compiling JavaScript hot functions parsed by Jint/Acornima into sandboxed native x64/ARM64 machine code with up to 32x speedup.
---

This tutorial walks through `samples/MicroJit.Sample.Jint`, demonstrating how a scripting runtime like [Jint](https://github.com/sebastienros/jint) can add a NativeAOT-compatible baseline JIT tier for hot numeric functions using MicroJit.

## Two-Pass Function Compilation

1. **Parse JavaScript with Acornima** (`new Acornima.Parser().ParseScript(jsSource)` — shipped with Jint).
2. **Pass 1 (Declarations)**: Register every top-level `FunctionDeclaration` with `mb.DefineFunction(name, IrType.F64, ...)` so self-recursive and mutually-recursive calls (`fib(n - 1) + fib(n - 2)`) resolve cleanly via `FuncId`.
3. **Pass 2 (Lowering)**: Walk each function's statements and expressions:
   - `let`/`var`/`const` → `DeclareLocalF64`
   - `while` and `for` → `fn.While(..., fuelPerIteration: 1)` (automatic infinite-loop protection!)
   - `if`/`else`, `?:`, `&&`, `||` → `fn.If` / `fn.IfElse` with IEEE-754 JS truthiness (`val != 0 && val == val`)
   - `Math.sqrt`, `Math.abs`, `Math.floor`, `Math.ceil`, `Math.min`, `Math.max` → single native CPU instructions
   - `Math.sin`, `Math.cos`, `Math.pow` → `HostHelperRegistry` callbacks
   - Local JS function calls → `fn.CallLocalF64(targetId, args)` (protected by `MaxRecursionDepth`)

```csharp
// Lowering JavaScript if/else, while, and for statements with MicroJit structured helpers:
case IfStatement ifStmt:
    if (ifStmt.Alternate is not null)
        fn.IfElse(EmitTruthy(ifStmt.Test), () => EmitStmt(ifStmt.Consequent), () => EmitStmt(ifStmt.Alternate));
    else
        fn.If(EmitTruthy(ifStmt.Test), () => EmitStmt(ifStmt.Consequent));
    break;

case WhileStatement whileStmt:
    fn.While(() => EmitTruthy(whileStmt.Test), () => EmitStmt(whileStmt.Body), fuelPerIteration: 1);
    break;

case ForStatement forStmt:
    if (forStmt.Init is not null) EmitForInit(forStmt.Init);
    fn.While(
        () => forStmt.Test is not null ? EmitTruthy(forStmt.Test) : fn.ConstI32(1),
        () =>
        {
            EmitStmt(forStmt.Body);
            if (forStmt.Update is not null) EmitExpr(forStmt.Update);
        },
        fuelPerIteration: 1);
    break;
```

## Sandboxed Fuel Termination

Because every lowered JS loop consumes fuel via `CheckFuel`, untrusted scripts like:

```javascript
function infiniteLoop() {
    let x = 0;
    while (true) {
        x++;
    }
    return x;
}
```

terminate deterministically with zero OS thread aborts:

```csharp
try
{
    compiled.Invoke("infiniteLoop", options: new ExecutionOptions { Fuel = 1_000 });
}
catch (JitTrapException ex) when (ex.Trap == TrapKind.FuelExhausted)
{
    Console.WriteLine("Script exceeded fuel budget and was stopped cleanly.");
}
```

## Results vs `Jint.Engine`

| Function | Result | Jint Engine | MicroJit x64 | Speedup |
|---|---:|---:|---:|---:|
| `mandelbrot` | 127 | 181.94 µs | **6.41 µs** | **28.4×** |
| `countPrimes` | 95 | 694.20 µs | **71.90 µs** | **9.7×** |
| `pricingBatch` | 27603.32 | 197.81 µs | **13.18 µs** | **15.0×** |
| `fib(20)` | 6765 | 10512.05 µs | **325.07 µs** | **32.3×** |

See the complete source in [`samples/MicroJit.Sample.Jint`](https://github.com/sebastienros/microjit/tree/main/samples/MicroJit.Sample.Jint).
