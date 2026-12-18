---
title: Regex Engine (Regine)
description: Tutorial on lowering Regine bytecode and SIMD prefilters to MicroJit IR with AVX2 VPSHUFB scanning and fused hoisted BufWindow checks.
---

This tutorial walks through `samples/MicroJit.Sample.Regine`, which compiles [Regine](https://github.com/sebastienros/regine) `BytecodeProgram` regexes into native x86-64/ARM64 machine code that works in NativeAOT — reaching up to **5.6× faster** than Regine's AOT Tier-0 interpreter and beating Regine's `DynamicMethod` `IlCompiler` on `LookbehindPrice`.

## Key Techniques

### 1. Lowering Prefilters Directly into the Native Search Loop

Instead of alternating between managed C# prefilters and native match calls, the entire global search loop lives inside the compiled MicroJit function:

- **Fixed-distance literal** (e.g., `'-'` at offset 4 in `\d{4}-\d{2}-\d{2}`): calls `fn.FindCharU16(bufText, pos + 4, '-')`, subtracts 4, and jumps straight into the match checks.
- **Leading char class** (e.g., `\b\w+\b`): calls `fn.FindCharBitmapU16(bufText, pos, wordBitmapId)` (AVX2 `VPSHUFB` + 4-char scalar `BT` peel).
- **Inner literal with prefix walk-back** (e.g., `'@'` in Email, `"://"` in URL): finds the inner anchor with `FindCharU16`, checks multi-char literals via a hoisted `CheckBufWindow`, and walks back across the prefix character class.

### 2. Fusing Straight-Line Fixed Runs into One `CheckBufWindow`

In patterns like `\d{4}-\d{2}-\d{2}`, the bytecode contains consecutive fixed-width ops (`AtomicLoopCharClass(\d, 4, 4)`, `MatchChar('-')`, `AtomicLoopCharClass(\d, 2, 2)`, ...). Rather than emitting 10 separate bounds-checked `BufLoadU16` instructions, `TryEmitFusedFixedRun`:

1. Scans consecutive fixed-width opcodes (stopping before any jump target label).
2. Emits **one** end-of-input check (`pos + totalChars > textLen`) and **one** `CheckBufWindow(bufText, pos << 1, totalChars * 2)`.
3. Emits zero-bounds-check `WindowLoadU16` (or packed `WindowLoadI32` / `WindowLoadI64` for 2–4 char literals like `"://"` or `"http"`) and updates `locPos` once at the end.

```csharp
var p = fn.LoadLocal(locPos);
fn.BranchIfTrue(fn.GtS(fn.Add(p, fn.ConstI32(totalChars)), textLen), failLbl);
var win = fn.CheckBufWindow(bufText, fn.Shl(p, fn.ConstI32(1)), totalChars * 2);

// 4-char literal check in a single 64-bit load + compare!
long packed = (long)lit[0] | ((long)lit[1] << 16) | ((long)lit[2] << 32) | ((long)lit[3] << 48);
fn.BranchIfTrue(fn.Ne(fn.WindowLoadI64(win, offset), fn.ConstI64(packed)), failLbl);
```

### 3. AVX2 `SkipCharBitmapU16` Inside `DisjointAltLoop`

For JSON strings (`"([^"\\]|\\.)*"`), the primary branch `[^"\\]` is lowered to an ASCII subset 16-byte bitmap so `fn.SkipCharBitmapU16(bufText, p, cc0BmpId)` skips 16 ASCII characters per AVX2 iteration until it hits `"`, `\`, or a non-ASCII char. Only the 2-char escape pair falls through to a hoisted 4-byte `CheckBufWindow`.

### 4. Backtracking via `BufferId(1)` + PC-Relative `Switch`

Backtracking patterns push `[resumeTargetId, pos, floorPos]` entries into a caller-owned `stackalloc char[512]` passed as `BufferId(1)` (using a single writable 12-byte `CheckBufWindow`) and dispatch pop targets via MicroJit's PC-relative `fn.Switch(...)` jump table.

### 5. Lazy Jump-Target Labels

Labels are only emitted for bytecode offsets that are actually targeted by a `Jump`, `PushBacktrack`, or `GreedyLoop*`, avoiding unnecessary register-cache flushes in `X64BaselineCompiler`.

See the complete source in [`samples/MicroJit.Sample.Regine`](https://github.com/sebastienros/microjit/tree/main/samples/MicroJit.Sample.Regine).
