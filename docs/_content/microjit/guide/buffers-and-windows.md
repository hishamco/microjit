---
title: Buffers & Hoisted Windows
description: Safe buffer loads/stores, immutable module constant data, and statically verified hoisted BufWindow slices for zero-check inner loops.
---

MicroJit separates memory into two safe, bounds-checked spaces: **caller-supplied runtime buffers** (`BufferId`) and **module-embedded constant data** (`DataId`). For performance-critical code such as regex matching or template rendering, **hoisted buffer windows (`ValWindow`)** eliminate per-element bounds checks without sacrificing memory safety.

## Scoped Runtime Buffers (`BufferId`)

Callers supply read-only or writable spans per invocation (`InvokeWithReadOnlyChars`, `InvokeWithReadOnlyBytes`, `InvokeWithBytes`, `InvokeWithDoubles`, `InvokeWithCharsReadAndWrite`). Inside IR, each buffer is identified by a zero-based `BufferId`:

```csharp
var buf = new BufferId(0);
var byteLen = fn.BufLen(buf);
var ch = fn.BufLoadU16(buf, fn.Shl(charIndex, fn.ConstI32(1)));
fn.BufStoreI32(buf, fn.ConstI32(0), fn.ConstI32(42));
```

Every `BufLoad*` and `BufStore*` performs inline runtime validation:
1. `bufId < ctx.BufferCount` (else traps `InvalidBufferId`)
2. For stores: `(flags & BufferFlags.Writable) != 0` (else traps `ReadOnlyBuffer`)
3. `offset >= 0 && (long)offset + width <= ByteLength` (else traps `BufferOutOfBounds`)

## Hoisted Bounds-Checked Windows (`ValWindow`)

When matching a fixed-length sequence (like `\d{4}-\d{2}-\d{2}` = 10 UTF-16 chars = 20 bytes) or copying a static HTML tag into an output buffer, repeating a 3-branch bounds check on every character adds substantial overhead.

`CheckBufWindow` hoists that runtime check **once** and returns a strongly-typed `ValWindow` handle:

```csharp
// Validate buf[byteOff .. byteOff + 20) ONCE at runtime
var win = fn.CheckBufWindow(bufText, fn.Shl(candPos, fn.ConstI32(1)), constByteLen: 20);

// Each WindowLoadU16 emits a SINGLE load instruction with ZERO runtime bounds checks!
var y0   = fn.WindowLoadU16(win, 0);
var y1   = fn.WindowLoadU16(win, 2);
var dash = fn.WindowLoadU16(win, 8);
```

For writing into a writable buffer (e.g., copying static Liquid template text 4 UTF-16 chars at a time), pass `writable: true`:

```csharp
var outWin = fn.CheckBufWindow(bufOut, fn.Shl(pos, fn.ConstI32(1)), constByteLen: 16, writable: true);
fn.WindowStoreI64(outWin, 0, fn.ConstI64(packedFirst4Chars));
fn.WindowStoreI64(outWin, 8, fn.ConstI64(packedNext4Chars));
```

### How `IrVerifier` Guarantees Window Safety Statically

`ValWindow` is **100% memory-safe** — you can never forge, mutate, leak, or over-index a window:

- **No escaping**: `IrType.Ptr` is rejected in `IrFunctionSignature` parameters, return types, locals, and arithmetic instructions.
- **Static offset bounds**: Every `WindowLoad*` / `WindowStore*` uses a compile-time constant byte offset. `IrVerifier` checks `constByteOffset >= 0 && constByteOffset + width <= win.ByteLength` before codegen.
- **Static writability**: `WindowStore*` on a read-only `ValWindow` fails verification immediately with `IrVerificationException`.
- **Exact CFG dominance**: `IrVerifier` verifies that `CheckBufWindow` strictly dominates every use of the resulting `ValWindow`. Defining a window inside a conditional branch and using it after the merge label is statically rejected:

```csharp
// REJECTED by IrVerifier with IrVerificationException:
fn.BranchIfTrue(cond, lblSkip);
var win = fn.CheckBufWindow(buf, fn.ConstI32(0), 8);
fn.MarkLabel(lblSkip);
fn.Return(fn.WindowLoadI32(win, 0)); // win does not dominate this use!
```

## Immutable Constant Data (`DataId`)

Embed static lookup tables, literal byte sequences, or 16-byte ASCII bitmaps into the module with `IrModuleBuilder.AddConstData(...)` or `AddAsciiBitmapRanges(...)`:

```csharp
var digitsBitmap = mb.AddAsciiBitmapRanges(('0', '9'));
var literalBytes = mb.AddConstData(Encoding.Unicode.GetBytes("https://"));
```

Constant data is copied into an unmanaged arena owned by `CompiledModule` (freed when its ref-count reaches zero) and read via `DataLen`, `DataLoadU8`, `DataLoadU16`, `DataLoadI64`, or SIMD scan intrinsics.

## Bulk Copying Constant Data (`CopyDataToBuf`)

When emitting large static text or binary segments (such as HTML chunks in a template engine or constant protocol headers) into a writable output buffer, emitting inline `WindowStoreI64` immediates bloats native code size, while scalar `DataLoad` + `BufStore` loops pay repeated bounds checks.

`CopyDataToBuf` performs a single upfront writability + bounds check and copies the slice via a slab-resident **AVX2 / SSE2 / GPR** native stub (with zero GC transition):

```csharp
var htmlBlob = mb.AddConstData(Encoding.UTF8.GetBytes("<header><h1>MicroJit</h1></header>"));
var fn = mb.DefineFunction("emit_header", IrType.I32, IrType.I32);
var dstOff = fn.ArgI32(0);

// Copies the constant blob into writable BufferId(0) at dstOff
fn.CopyDataToBuf(new BufferId(0), dstOff, htmlBlob, fn.ConstI32(0), fn.DataLen(htmlBlob));
fn.Return(fn.Add(dstOff, fn.DataLen(htmlBlob)));
```

It is also available in the high-level expression API as `JitExpression.CopyDataToBuf(buf, dstByteOffset, dataId, srcByteOffset, byteLen)` and enforces identical trap semantics (`InvalidBufferId`, `DataOutOfBounds`, `ReadOnlyBuffer`, `BufferOutOfBounds`) across x86-64, ARM64, and the IR interpreter.

