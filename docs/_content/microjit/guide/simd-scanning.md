---
title: SIMD Scanning (AVX2 & SSE2)
description: High-throughput native scan intrinsics powered by slab-resident 256-bit AVX2 VPSHUFB nibble-LUT and 128-bit SSE2 stubs with zero GC transition.
---

Regex engines, lexers, and text parsers spend most of their time scanning UTF-16 or UTF-8 buffers for target characters, character ranges, ASCII character-class bitmaps, or literal substrings.

MicroJit provides **seven built-in SIMD scan intrinsics** directly in the IR. On x86-64, they call slab-resident native machine-code stubs emitted once per process (`X64ScanStubs`) with **zero managed transition overhead (~1 ns call cost)**.

## Built-In Scan Intrinsics

| IR Method | Signature | Description |
|---|---|---|
| `FindCharU16` | `(buf, startCharIdx, targetChar) -> i32` | Finds the first UTF-16 occurrence of `targetChar`, or `-1`. |
| `FindCharRangeU16` | `(buf, startCharIdx, loChar, hiChar) -> i32` | Finds the first UTF-16 char in `[loChar..hiChar]`, or `-1`. |
| `SkipCharRangeU16` | `(buf, startCharIdx, loChar, hiChar) -> i32` | Advances past contiguous UTF-16 chars in `[loChar..hiChar]`. |
| `FindCharBitmapU16` | `(buf, startCharIdx, bitmapDataId) -> i32` | Finds the first ASCII char whose bit is set in a 16-byte (128-bit) bitmap, or `-1`. |
| `SkipCharBitmapU16` | `(buf, startCharIdx, bitmapDataId) -> i32` | Advances past contiguous ASCII chars matching a 16-byte bitmap. |
| `FindByteU8` | `(buf, startByteIdx, targetByte) -> i32` | Finds the first UTF-8 / raw byte matching `targetByte`, or `-1`. |
| `MatchBytes` | `(buf, bufOff, dataId, dataOff, byteLen) -> i32` | Compares `byteLen` bytes between a runtime buffer and `ConstData` (`1` = equal, `0` = mismatch/OOB). |

## How the AVX2 `VPSHUFB` Nibble-LUT Bitmap Scanner Works

When `Avx2.IsSupported` is true, `FindCharBitmapU16` and `SkipCharBitmapU16` evaluate **16 UTF-16 characters per loop iteration** (256 bits) without a single branch:

1. **4-char scalar hardware-`BT` peel**: Before paying AVX2 vector table setup and `VZEROUPPER` latency, the stub checks up to 4 characters with x86 `BT [r9], eax`. Short runs (like 1–4 character word gaps in `\b\w+\b`) return in ~3 ns with zero AVX2 transition penalty.
2. **256-bit `VPSHUFB` table lookup**: For longer runs (`>= 16` remaining chars), the stub broadcasts the 16-byte ASCII bitmap into `YMM0` and an 8-bit power-of-two mask LUT `[1, 2, 4, 8, 16, 32, 64, 128]` into `YMM2`:
   - `c & 0xFF80 == 0` identifies ASCII lanes (`< 128`), masking out non-ASCII characters (including `\u0080` or `\u0100` whose low bits collide with ASCII!).
   - `VPSHUFB(YMM0, c >> 3)` selects the bitmap byte for each character.
   - `VPSHUFB(YMM2, c & 7)` produces `1 << (c & 7)`.
   - `VPAND` + `VPCMPEQW` + `VPMOVMSKB` produces a 32-bit match mask, resolved in 1 cycle with `BSF`.
3. **Clean tail & SSE2 fallback**: Remaining `< 16` chars finish in the hardware `BT` loop; CPUs without AVX2 use 128-bit SSE2 (`PCMPEQW` / `PCMPGTW` / `PMOVMSKB`) and hardware `BT`.

## Example: Counting ASCII Words with `FindCharBitmapU16` + `SkipCharBitmapU16`

```csharp
var mb = new IrModuleBuilder();
var wordBmp = mb.AddAsciiBitmapRanges(('a', 'z'), ('A', 'Z'), ('0', '9'), ('_', '_'));

var fn = mb.DefineFunction("count_words", IrType.I32);
var buf = new BufferId(0);
var locPos = fn.DeclareLocalI32();
var locCount = fn.DeclareLocalI32();

var lblLoop = fn.DefineLabel();
var lblDone = fn.DefineLabel();

fn.MarkLabel(lblLoop);
var start = fn.FindCharBitmapU16(buf, fn.LoadLocal(locPos), wordBmp);
fn.BranchIfTrue(fn.LtS(start, fn.ConstI32(0)), lblDone);

var end = fn.SkipCharBitmapU16(buf, start, wordBmp);
fn.StoreLocal(locCount, fn.Add(fn.LoadLocal(locCount), fn.ConstI32(1)));
fn.StoreLocal(locPos, end);
fn.Jump(lblLoop);

fn.MarkLabel(lblDone);
fn.Return(fn.LoadLocal(locCount));

using var mod = JitCompiler.Compile(mb.Build());
int count = (int)mod.GetFunction("count_words").InvokeWithReadOnlyChars("hello_world 123 foo-bar"); // 4
```
