---
title: Performance & Benchmarks
description: Real measured execution speed, cold compile times, and NativeAOT metrics across Regine, NCalc, Fluid, and Jint on Linux x64 (.NET 10).
---

All benchmarks below are reproducible directly from the standalone NuGet-backed sample projects in `samples/` on **Ubuntu 24.04 x64 (AVX2, .NET 10)** with `AllowUnsafeBlocks=false`. Every workload verifies exact result parity before timing.

## 1. Regex Execution — `Regine 0.1.1`

`samples/MicroJit.Sample.Regine` lowers Regine's bytecode + SIMD prefilters to MicroJit IR using 256-bit AVX2 `VPSHUFB` scan stubs and fused hoisted `BufWindow` slices on a 51,950-character log/prose corpus:

| Workload | Matches | Regine Tier-0 Interp (AOT) | MicroJit x64 (AOT) | Regine `IlCompiler` (JIT) | .NET `Compiled` | Speedup vs AOT Tier-0 |
|---|---:|---:|---:|---:|---:|---:|
| `IsoDate` (`\d{4}-\d{2}-\d{2}`) | 301 | 214.2 µs | **38.3 µs** | 18.8 µs | 35.3 µs | **5.60×** |
| `Email` | 121 | 142.8 µs | **37.8 µs** | 26.5 µs | 1067.1 µs | **3.78×** |
| `Url` | 120 | 88.3 µs | **46.6 µs** | 30.1 µs | 38.7 µs | **1.89×** |
| `WordRun` (`\b\w+\b`) | 9,441 | 868.9 µs | **661.0 µs** | 213.8 µs | 789.1 µs | **1.31×** |
| `JsonString` | 120 | 37.5 µs | **11.9 µs** | 8.8 µs | 31.5 µs | **3.15×** |
| `LookbehindPrice` (`(?<=\$)\d+`) | 61 | 19.0 µs | **7.4 µs** | 8.7 µs | 135.3 µs | **2.57×** |

- MicroJit runs **1.31×–5.60× faster** than Regine's AOT Tier-0 interpreter and **beats Regine's `DynamicMethod` `IlCompiler`** on `LookbehindPrice` (**7.4 µs vs 8.7 µs**) while remaining 100% NativeAOT-compatible.

## 2. Expression Evaluation — `NCalcSync 7.7.0`

`samples/MicroJit.Sample.NCalc` compares MicroJit (`ExecutionSession.InvokeF64` via the trap-free Direct-F64 ABI + direct `libm` transcendentals + `[SuppressGCTransition]`) against NCalc's interpreter and `NCalc.LambdaCompilation` (`FastExpressionCompiler` + RyuJIT):

| Expression | NCalc Interp (AOT) | MicroJit Session (AOT) | NCalc `ToLambda` (JIT) | Speedup vs AOT Interp | Cold Compile + 1st Run (MJ vs FEC) |
|---|---:|---:|---:|---:|---:|
| `Polynomial` | 2478.7 ns | **8.7 ns** | 3.8 ns | **283.9×** | **40.7 µs** vs 268.1 µs (**6.6× faster**) |
| `MathFormula` | 1504.6 ns | **9.9 ns** | 9.0 ns | **152.3×** | **33.4 µs** vs 413.3 µs (**12.4× faster**) |
| `PricingRule` | 1651.5 ns | **8.8 ns** | 3.9 ns | **187.6×** | **54.3 µs** vs 470.3 µs (**8.7× faster**) |
| `Transcendental` | 1344.0 ns | **36.2 ns** | 29.4 ns | **37.1×** | **27.5 µs** vs 323.4 µs (**11.8× faster**) |

- **37.1×–283.9× faster** execution than NCalc's interpreter (and within **~7 ns** of RyuJIT `ToLambda` on `Transcendental`, while remaining 100% NativeAOT-compatible).
- **6.6×–12.4× faster** cold compile + first evaluation than `FastExpressionCompiler` (`ToLambda`), because MicroJit emits direct-register machine code in a single pass without IL verification or RyuJIT tiering.

## 3. Liquid Templates — `Fluid.Core 3.0.1`

`samples/MicroJit.Sample.Fluid` lowers Fluid Liquid templates to native code writing UTF-16 directly into a caller-owned `Span<char>` via hoisted `CheckBufWindow` + packed 64-bit `WindowStoreI64` and a pure-native `write_i32` formatter:

| Template | Output Chars | Fluid Render | MicroJit (`Span<char>`) | Speedup |
|---|---:|---:|---:|---:|
| `OrderCard` | 89 | 12.87 µs | **0.54 µs** | **23.8×** |
| `HtmlTable50` | 1,651 | 46.29 µs | **4.95 µs** | **9.3×** |
| `StatusBanner` | 36 | 1.77 µs | **0.62 µs** | **2.8×** |

## 4. JavaScript Numeric JIT Tier — `Jint 4.18.2`

`samples/MicroJit.Sample.Jint` parses JavaScript functions with Jint's Acornima parser and compiles numeric loops, branches, `Math.*`, and recursive calls into MicroJit IR with `CheckFuel` sandboxing:

| Function | Result | Jint Engine | MicroJit x64 | Speedup |
|---|---:|---:|---:|---:|
| `mandelbrot` | 127 | 181.94 µs | **6.41 µs** | **28.4×** |
| `countPrimes` | 95 | 694.20 µs | **71.90 µs** | **9.7×** |
| `pricingBatch` | 27603.32 | 197.81 µs | **13.18 µs** | **15.0×** |
| `fib(20)` | 6765 | 10512.05 µs | **325.07 µs** | **32.3×** |

## 5. End-to-End NativeAOT Binary Metrics

Publishing `samples/MicroJit.NativeAotSmoke` with `dotnet publish -c Release -r linux-x64` (`PublishAot=true`, `AllowUnsafeBlocks=false`, `TreatWarningsAsErrors=true`):

- **Binary size**: `1.8 MB` standalone native ELF binary (zero AOT/trim warnings)
- **`RuntimeFeature.IsDynamicCodeCompiled`**: `False`
- **`RuntimeFeature.IsDynamicCodeSupported`**: `False`
- **Dynamic F64 formula JIT**: `373 bytes` emitted native code, `eval(3, 4) = 6`
- **Dynamic AVX2 + `BufWindow` ISO-date regex**: 500 matches in `37.0 µs/run`
- **Verified inside NativeAOT**: `BufferOutOfBounds`, `ReadOnlyBuffer`, `DivideByZero`, `FuelExhausted`, `[UnmanagedCallersOnly]` host callbacks + managed exception propagation, generational `HandleTable` ABA protection, and concurrent `Invoke` + `Dispose`.

## Running the Benchmarks Yourself

```bash
dotnet run -c Release --project samples/MicroJit.Sample.Regine/MicroJit.Sample.Regine.csproj
dotnet run -c Release --project samples/MicroJit.Sample.NCalc/MicroJit.Sample.NCalc.csproj
dotnet run -c Release --project samples/MicroJit.Sample.Fluid/MicroJit.Sample.Fluid.csproj
dotnet run -c Release --project samples/MicroJit.Sample.Jint/MicroJit.Sample.Jint.csproj
```
