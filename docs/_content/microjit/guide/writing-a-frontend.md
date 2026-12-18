---
title: Writing a Frontend (Lowering to MicroJit IR)
description: How to translate (lower) your domain AST, template, or bytecode into MicroJit IR cleanly and fast.
---

MicroJit follows the classic compiler split between a **frontend** (your library) and a **backend** (MicroJit):

```text
Your AST / Bytecode ──(lowering: your library)──► MicroJit IR ──(verification + codegen: MicroJit)──► x64 / ARM64
```

**Lowering** is the process of translating a high-level domain representation — an expression tree, Liquid template, JavaScript function, or regex bytecode — into MicroJit's explicit, strongly-typed IR using `IrModuleBuilder` and `IrFunctionBuilder`. Once lowered, MicroJit owns static verification (`IrVerifier`), register pinning, inline safety checks, W^X executable memory, and x64/ARM64 emission.

## Core Lowering Patterns

### 1. Short-Circuiting & Conditionals

High-level boolean operators (`&&`, `||`) and ternary expressions (`cond ? a : b`) lower cleanly to a typed local variable plus `fn.IfElse(...)`:

```csharp
var res = fn.DeclareLocalF64();
var lhs = EmitExpr(bin.Left);
fn.IfElse(
    fn.Ne(lhs, fn.ConstF64(0.0)),
    () => fn.StoreLocal(res, fn.ToF64(fn.Ne(EmitExpr(bin.Right), fn.ConstF64(0.0)))),
    () => fn.StoreLocal(res, fn.ConstF64(0.0)));
return fn.LoadLocal(res);
```

### 2. Loops with Fuel Budgeting

Use `fn.While(condition, body, fuelPerIteration: 1)` for user-authored `while` or `for` loops so untrusted inputs cannot hang the host thread:

```csharp
var locI = fn.DeclareLocalI32();
fn.StoreLocal(locI, fn.ConstI32(1));
fn.While(
    () => fn.LeS(fn.LoadLocal(locI), limit),
    () =>
    {
        EmitLoopBody();
        fn.StoreLocal(locI, fn.Add(fn.LoadLocal(locI), fn.ConstI32(1)));
    },
    fuelPerIteration: 1);
```

### 3. Hoisted `BufWindow` Fusion

Whenever your frontend knows a fixed number of contiguous bytes will be read or written (such as a fixed-width regex sequence or static template text), fuse the entire sequence under **one** `CheckBufWindow` and use packed `WindowLoadI64`/`WindowStoreI64` (4 UTF-16 chars at a time!):

```csharp
// Emit 1 runtime check instead of 4 separate bounds-checked stores
var win = fn.CheckBufWindow(bufOut, fn.Shl(pos, fn.ConstI32(1)), text.Length * 2, writable: true);
// Pack 4 chars per 64-bit store -> WindowStoreI64(win, i * 2, ConstI64(packed))
```

### 4. Minimize Artificial Labels

In MicroJit's single-pass baseline compiler, every `IrOp.Label` acts as a register-caching barrier. When lowering bytecode (such as a regex VM), only emit `fn.MarkLabel(...)` for instructions that are **actual branch targets** — never unconditionally before every bytecode opcode.

### 5. Keep Hot Locals First

`X64BaselineCompiler` pins the first 2 integer locals in `RBX`/`R15` (and up to 4 in leaf functions); `Arm64BaselineCompiler` pins the first 4 integer locals in `X22..X25`. Declare your hottest loop cursors and accumulators first!

### 6. Offload Rare Operations to `HostHelperRegistry`

You do not need to lower every feature of your language to IR on day one. Lower the hot paths (arithmetic, branches, loops, buffer scans, memory reads/writes) to MicroJit IR and delegate rare operations (`Math.Sin`, culture-aware formatting, dynamic property dispatch) to `HostHelperRegistry` — or return `null` from your `TryCompile` entry point and fall back to your existing interpreter.

## Next Steps

See these patterns applied end-to-end across four real .NET libraries in the Tutorials:

- [Expression Evaluator (NCalc)](../tutorials/expression-evaluator.md)
- [Regex Engine (Regine)](../tutorials/regex-engine.md)
- [Liquid Template Engine (Fluid)](../tutorials/template-engine.md)
- [JavaScript Numeric JIT Tier (Jint)](../tutorials/scripting-jit-tier.md)
