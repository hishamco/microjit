---
title: Host Helpers & Sandboxing
description: Call managed C# functions safely from JIT'd code via a single NativeAOT-compatible [UnmanagedCallersOnly] trampoline, and enforce fuel and recursion limits.
---

Real dynamic workloads frequently need to call back into managed C# code — for transcendental math (`Math.Sin`, `Math.Pow`), string formatting, dictionary lookups, or host API calls — while keeping untrusted code safely sandboxed.

## Calling Managed C# via `HostHelperRegistry`

Traditional JITs create dynamic delegates (`Marshal.GetFunctionPointerForDelegate`), which require runtime thunk generation and break in NativeAOT. MicroJit instead routes **all** managed helper calls through a **single static `[UnmanagedCallersOnly]` trampoline**, making it 100% NativeAOT and trimming compatible.

```csharp
// 1. Register managed implementations on the host
var helpers = new HostHelperRegistry();
HelperId hPow = helpers.RegisterF64(Math.Pow);
HelperId hLog = helpers.RegisterF64(Math.Log10);

// 2. Declare matching helper signatures on the IR module
var mb = new IrModuleBuilder();
HelperId mPow = mb.DeclareHelper(IrType.F64, IrType.F64, IrType.F64);
HelperId mLog = mb.DeclareHelper(IrType.F64, IrType.F64);

var fn = mb.DefineFunction("compute", IrType.F64, IrType.F64, IrType.F64);
var p = fn.CallHelperF64(mPow, fn.ArgF64(0).AsValue(), fn.ArgF64(1).AsValue());
fn.Return(fn.CallHelperF64(mLog, p.AsValue()));

// 3. Compile — JitCompiler validates every helper signature against HostHelperRegistry
using var mod = JitCompiler.Compile(mb.Build(), helpers);
double r = mod.GetFunction("compute").InvokeF64(10.0, 3.0); // 3.0
```

### Managed Exception Propagation

If a managed host helper throws any .NET exception (such as `ArgumentOutOfRangeException` or a domain-specific exception), the `[UnmanagedCallersOnly]` trampoline catches it safely before unwinding across native frames, stores it on `ExecutionHost`, sets `TrapKind.HostException`, and re-throws the **exact original exception with its preserved stack trace** via `ExceptionDispatchInfo` once control returns to C#.

### Zero-Allocation Dispatch, Shared Registries, `ModuleState`, and `CallState`

MicroJit routes host helper invocations through a reusable `[ThreadStatic]` `ExecutionHost` stack — requiring **zero heap allocations and zero `GCHandle` allocations** in steady-state calls while supporting arbitrary nested re-entrancy (for example, a compiled template partial invoking another compiled template).

When compiling hundreds or thousands of modules against the same set of runtime helpers, allocate and `Seal()` a single `static readonly HostHelperRegistry` once and pass per-module tables via `CompilationOptions.ModuleState` and per-request context via `callState`:

```csharp
// Allocated once for the entire process (0 bytes per compiled module)
private static readonly HostHelperRegistry s_helpers = CreateHelpers();

private static HostHelperRegistry CreateHelpers()
{
    var reg = new HostHelperRegistry();
    reg.RegisterWithHost(new IrFunctionSignature(IrType.I32, IrType.I32), static (host, args) =>
    {
        var templateTables = (MyTemplateTables)host.ModuleState!;
        var renderContext  = (MyRenderContext)host.CallState!;
        return renderContext.WriteExpression(templateTables.Expressions[(int)args[0]]);
    });
    reg.Seal();
    return reg;
}

// Per-module compile attaches immutable ModuleState and drops IR after native codegen
using var mod = JitCompiler.Compile(ir, s_helpers, new CompilationOptions
{
    RetainIr = false,
    ModuleState = myTemplateTables,
});

// Per-request invocation passes CallState with zero allocations
mod.GetFunction("render").InvokeWithBytes(outputSpan, callState: myRenderContext);
```

When reusing an `ExecutionSession` across calls with different per-request state, call `session.SetCallState(nextContext)` between invocations.

## Passing Managed Objects via `HandleTable`

For helpers that operate on managed objects (strings, JS objects, template models), allocate a generational `ObjectHandle` on a `HandleTable` and pass `handle.Raw` as an `I32`:

```csharp
var handles = new HandleTable();
ObjectHandle h = handles.Alloc("MicroJit");

var helpers = new HostHelperRegistry();
helpers.RegisterWithHost(new IrFunctionSignature(IrType.I32, IrType.I32), (host, args) =>
{
    var text = host.Handles.Get<string>(new ObjectHandle((uint)args[0]));
    return text.Length;
});
```

## Sandboxing with `ExecutionOptions`

Control execution budgets per call or per `ExecutionSession`:

```csharp
var options = new ExecutionOptions
{
    Fuel = 100_000,          // Max fuel units consumed by CheckFuel instructions
    MaxRecursionDepth = 128, // Max nested CallLocal depth
};
```

- **Infinite loop protection**: Emit `fn.CheckFuel(cost)` on loop back-edges (automatically emitted by `fn.While(..., fuelPerIteration: 1)`). When `Fuel` hits zero, native code immediately unwinds and throws `JitTrapException` with `TrapKind.FuelExhausted`.
- **Stack overflow protection**: Every `CallLocal` increments `RecursionDepth` and checks `MaxRecursionDepth`, throwing `JitTrapException(TrapKind.StackOverflow)` cleanly before risking an unrecoverable OS stack overflow.
- **Session recovery**: After any trap, an `ExecutionSession` resets its trap state cleanly and remains immediately reusable for subsequent invocations.
