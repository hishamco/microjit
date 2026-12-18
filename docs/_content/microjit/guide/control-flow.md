---
title: Control Flow
description: Structured conditionals (If, IfElse), fuel-budgeted loops (While), break/continue, O(1) Switch jump tables, and local recursion in MicroJit IR.
---

MicroJit lets you build branching and looping logic either with **zero-allocation structured helpers** (`If`, `IfElse`, `While`) or with explicit **labels and jump tables** (`DefineLabel`, `BranchIfTrue`, `BranchIfFalse`, `Jump`, `Switch`).

## Conditionals (`If` and `IfElse`)

All comparisons in MicroJit (`Eq`, `Ne`, `LtS`, `LeS`, `GtS`, `GeS`, `LtU`, `GtU`, and `F64` `Lt`/`Le`/`Gt`/`Ge`) return a `ValI32` equal to `1` (true) or `0` (false).

### Guard Clauses & Single-Branch `If`

Use `fn.If(condition, thenBody)` for guard checks, early returns, or conditional side effects:

```csharp
var mb = new IrModuleBuilder();
var fn = mb.DefineFunction("clamp_non_negative", IrType.F64, IrType.F64, IrType.F64);
var x  = fn.ArgF64(0);
var hi = fn.ArgF64(1);

// Early-return guard
fn.If(fn.Lt(x, fn.ConstF64(0.0)), () =>
{
    fn.Return(fn.ConstF64(0.0));
});

// Mutate a local conditionally
var res = fn.DeclareLocalF64();
fn.StoreLocal(res, x);
fn.If(fn.Gt(x, hi), () => fn.StoreLocal(res, hi));

fn.Return(fn.LoadLocal(res));
```

### Branching & Ternary Values with `IfElse`

Because SSA values defined inside one branch do not dominate instructions after the merge point, write branch results to a typed local (`DeclareLocalI32` / `DeclareLocalI64` / `DeclareLocalF64`) and read it after `IfElse`:

```csharp
var price = fn.ArgF64(0);
var qty   = fn.ArgF64(1);
var sub   = fn.Mul(price, qty);

var total = fn.DeclareLocalF64();
fn.IfElse(
    fn.Ge(qty, fn.ConstF64(10.0)),
    () => fn.StoreLocal(total, fn.Mul(sub, fn.ConstF64(0.9))),  // 10% bulk discount
    () => fn.StoreLocal(total, sub));

fn.Return(fn.LoadLocal(total));
```

### Short-Circuiting `&&` and `||`

Nest `IfElse` so the right-hand side is only evaluated when needed (matching C# / JavaScript / NCalc semantics):

```csharp
// a != 0 && b != 0
var res = fn.DeclareLocalI32();
fn.IfElse(
    fn.Ne(a, fn.ConstI32(0)),
    () => fn.StoreLocal(res, fn.Ne(EmitRightSide(), fn.ConstI32(0))),
    () => fn.StoreLocal(res, fn.ConstI32(0)));
var andResult = fn.LoadLocal(res);
```

## Loops (`While`)

`fn.While(condition, body, fuelPerIteration: 1)` emits a pre-tested loop with an automatic `CheckFuel` guard on every iteration. Pass a `Func<ValI32>` so the condition is re-evaluated at the top of each iteration:

```csharp
var mb = new IrModuleBuilder();
var fn = mb.DefineFunction("sum_to_n", IrType.I32, IrType.I32);
var n   = fn.ArgI32(0);

// Declare the hottest loop variables first so x64/ARM64 pin them in registers!
var acc = fn.DeclareLocalI32();
var i   = fn.DeclareLocalI32();
fn.StoreLocal(acc, fn.ConstI32(0));
fn.StoreLocal(i, fn.ConstI32(1));

fn.While(
    () => fn.LeS(fn.LoadLocal(i), n),
    () =>
    {
        fn.StoreLocal(acc, fn.Add(fn.LoadLocal(acc), fn.LoadLocal(i)));
        fn.StoreLocal(i, fn.Add(fn.LoadLocal(i), fn.ConstI32(1)));
    },
    fuelPerIteration: 1);

fn.Return(fn.LoadLocal(acc));
```

### Nested Loops

`fn.While` composes cleanly — each call allocates its own private start/end labels:

```csharp
// Count prime numbers up to limit
var count = fn.DeclareLocalI32();
var n     = fn.DeclareLocalI32();
var d     = fn.DeclareLocalI32();
var prime = fn.DeclareLocalI32();

fn.StoreLocal(count, fn.ConstI32(0));
fn.StoreLocal(n, fn.ConstI32(2));

fn.While(() => fn.LeS(fn.LoadLocal(n), limit), () =>
{
    fn.StoreLocal(prime, fn.ConstI32(1));
    fn.StoreLocal(d, fn.ConstI32(2));

    fn.While(() => fn.LeS(fn.Mul(fn.LoadLocal(d), fn.LoadLocal(d)), fn.LoadLocal(n)), () =>
    {
        fn.If(fn.Eq(fn.RemS(fn.LoadLocal(n), fn.LoadLocal(d)), fn.ConstI32(0)), () =>
        {
            fn.StoreLocal(prime, fn.ConstI32(0));
            // Force inner loop exit by advancing d past sqrt(n)
            fn.StoreLocal(d, fn.LoadLocal(n));
        });
        fn.StoreLocal(d, fn.Add(fn.LoadLocal(d), fn.ConstI32(1)));
    });

    fn.If(fn.LoadLocal(prime), () =>
        fn.StoreLocal(count, fn.Add(fn.LoadLocal(count), fn.ConstI32(1))));
    fn.StoreLocal(n, fn.Add(fn.LoadLocal(n), fn.ConstI32(1)));
});
```

### Fuel Budgeting vs. Trusted Bounded Loops

- **`fuelPerIteration: 1` (default)** — every iteration decrements `ExecutionOptions.Fuel` and throws `JitTrapException(TrapKind.FuelExhausted)` if exhausted. Always keep this enabled for user-authored scripts, templates, or regexes.
- **`fuelPerIteration: 0`** — omits the `CheckFuel` instruction for trusted, provably bounded internal loops (such as formatting fixed-width digits).

## `break` and `continue` with Explicit Labels

When lowering languages with `break` / `continue` statements (like JavaScript or Liquid), define explicit loop labels and jump directly:

```csharp
var lblContinue = fn.DefineLabel();
var lblBreak    = fn.DefineLabel();

var i   = fn.DeclareLocalI32();
var sum = fn.DeclareLocalI32();
fn.StoreLocal(i, fn.ConstI32(0));
fn.StoreLocal(sum, fn.ConstI32(0));

fn.MarkLabel(lblContinue);
fn.CheckFuel(1);
fn.BranchIfFalse(fn.LtS(fn.LoadLocal(i), limit), lblBreak);

var cur = fn.LoadLocal(i);
fn.StoreLocal(i, fn.Add(cur, fn.ConstI32(1)));

// continue if even
fn.If(fn.Eq(fn.And(cur, fn.ConstI32(1)), fn.ConstI32(0)), () => fn.Jump(lblContinue));

// break if sum >= 100
fn.StoreLocal(sum, fn.Add(fn.LoadLocal(sum), cur));
fn.If(fn.GeS(fn.LoadLocal(sum), fn.ConstI32(100)), () => fn.Jump(lblBreak));

fn.Jump(lblContinue);
fn.MarkLabel(lblBreak);
fn.Return(fn.LoadLocal(sum));
```

## Multi-Way Dispatch (`Switch`)

`fn.Switch(index, defaultLabel, targetLabels...)` lowers to an **O(1) PC-relative jump table** on both x86-64 (`LEA` + indexed `JMP`) and ARM64 (`ADR` + `LDRSW` + `BR`). If `index < 0` or `index >= targetLabels.Length`, execution jumps safely to `defaultLabel`:

```csharp
var op = fn.ArgI32(0);
var a  = fn.ArgI32(1);
var b  = fn.ArgI32(2);

var lblAdd     = fn.DefineLabel();
var lblSub     = fn.DefineLabel();
var lblMul     = fn.DefineLabel();
var lblDefault = fn.DefineLabel();

fn.Switch(op, lblDefault, lblAdd, lblSub, lblMul);

fn.MarkLabel(lblAdd);     fn.Return(fn.Add(a, b));
fn.MarkLabel(lblSub);     fn.Return(fn.Sub(a, b));
fn.MarkLabel(lblMul);     fn.Return(fn.Mul(a, b));
fn.MarkLabel(lblDefault); fn.Return(fn.ConstI32(0));
```

## Local Calls & Recursion

Use `IrModuleBuilder.DeclareFunction` to forward-declare functions for self-recursion or mutual recursion. Every `CallLocal*` automatically tracks `ExecutionOptions.MaxRecursionDepth` and traps with `TrapKind.StackOverflow` instead of crashing the host stack:

```csharp
var mb = new IrModuleBuilder();
var fibId = mb.DeclareFunction("fib", IrType.I32, IrType.I32);
var fn = mb.GetBuilder(fibId);

var n = fn.ArgI32(0);
fn.If(fn.LeS(n, fn.ConstI32(1)), () => fn.Return(n));

var a = fn.CallLocalI32(fibId, fn.Sub(n, fn.ConstI32(1)).AsValue());
var b = fn.CallLocalI32(fibId, fn.Sub(n, fn.ConstI32(2)).AsValue());
fn.Return(fn.Add(a, b));
```

## Performance Tips

1. **Declare hot loop locals first**: `X64BaselineCompiler` pins the first 2 integer locals in `RBX`/`R15` (4 in leaf functions); `Arm64BaselineCompiler` pins the first 4 in `X22..X25`.
2. **Every `MarkLabel` is a register-cache barrier**: Avoid emitting unused labels between sequential instructions.
3. **Straight-line leaf fast-path**: Functions without branches, loops, or helper calls automatically invoke via `[SuppressGCTransition]` (~14 ns/call). If a short expression can be expressed with `Min`/`Max` instead of `IfElse`, it stays on the branchless leaf fast-path.
