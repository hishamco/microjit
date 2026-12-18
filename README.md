![MicroJit](https://raw.githubusercontent.com/sebastienros/microjit/main/assets/banner.png)

# MicroJit

[![NuGet](https://img.shields.io/nuget/v/MicroJit.svg)](https://www.nuget.org/packages/MicroJit)
[![Feedz preview version](https://img.shields.io/endpoint?url=https%3A%2F%2Ff.feedz.io%2Fsebastienros%2Fmicrojit%2Fshield%2FMicroJit%2Flatest)](https://feedz.io/org/sebastienros/repository/microjit/packages/MicroJit)
[![MIT License](https://img.shields.io/github/license/sebastienros/microjit)](https://github.com/sebastienros/microjit/blob/main/LICENSE)
[![Build](https://github.com/sebastienros/microjit/actions/workflows/build.yml/badge.svg)](https://github.com/sebastienros/microjit/actions/workflows/build.yml)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-059669)](https://sebastienros.github.io/microjit/)

A pure C#, zero-dependency, memory-safe dynamic baseline JIT compiler for **.NET** that works identically in **NativeAOT** (`RuntimeFeature.IsDynamicCodeCompiled == false`) and **CoreCLR**, targeting **x86-64** (System V & Windows x64) and **ARM64** (AAPCS64) with a bit-identical reference **IR Interpreter** fallback.

Documentation, tutorials, benchmarks, and `.NET` API reference: **https://sebastienros.github.io/microjit/** (built with [Douze](https://sebastienros.github.io/douze/) from [`docs/`](docs/README.md)).

Designed as a reusable dynamic compilation engine for .NET libraries such as expression evaluators (e.g., NCalc), regex engines (e.g., Regine), template engines (e.g., Fluid), and scripting runtimes (e.g., Jint) — without relying on `System.Reflection.Emit`, `DynamicMethod`, `Expression.Compile()`, or external native dependencies.

## Highlights

- **100% NativeAOT & Trimming Compatible**: `IsAotCompatible=true`, zero reflection, zero IL emit, single static `[UnmanagedCallersOnly]` host helper trampoline. Verified end-to-end with `dotnet publish -p:PublishAot=true` (zero AOT/trim warnings).
- **100% Memory-Safe Public API**: Consumer code requires zero `unsafe` blocks (`AllowUnsafeBlocks=false`).
  - **C# borrow-checker lifetime safety**: `ref struct ExecutionSession` binds `scoped ReadOnlySpan<T>` / `scoped Span<T>` buffers strictly to the duration of a single call.
  - **Lock-free ref-counted executable memory**: `CompiledModule.Dispose()` never unmaps executable slabs while another thread is executing native code.
  - **Dual-mapped W^X 64 KB code arenas**: Uses Linux `memfd_create`, Windows `CreateFileMapping`, and macOS ARM64 `MAP_JIT` so pages are never simultaneously writable and executable.
  - **Statically verified hoisted buffer windows (`BufWindow`)**: `CheckBufWindow` validates a slice once at runtime; `IrVerifier` proves constant offsets, writability, and exact CFG dominance at compile time so `WindowLoad*`/`WindowStore*` emit single-instruction loads/stores with zero per-access bounds checks.
  - **Sandboxed execution**: Inline bounds checks, read-only buffer enforcement, division-by-zero / `INT_MIN / -1` traps, fuel-budget enforcement, recursion depth limits, and generational GC-safe `HandleTable` (20-bit index + 12-bit generation ABA protection).
- **Winch/Sparkplug-Style Single-Pass Baseline JIT**:
  - **x86-64** (Linux/macOS SysV + Windows x64): register-pinned hot locals, compile-time constant folding, immediate ALU, fused compare-and-branch, PC-relative `Switch` jump tables, and automatic `[SuppressGCTransition]` fast-path for statically verified pure acyclic leaf functions.
  - **ARM64** (AAPCS64): register-pinned locals (`X22..X25`, `D6..D7`), hardware `FSQRT`/`FRINTM`/`FRINTP`/`FCSEL`, PC-relative `ADR` jump tables.
  - **Slab-resident AVX2 & SSE2 scan stubs**: 256-bit AVX2 `VPSHUFB` nibble-LUT ASCII bitmap scanning (16 UTF-16 chars / 32 UTF-8 bytes per iteration, with a 4-char scalar hardware-`BT` peel for short runs) + 128-bit SSE2 fallback.

## Quick Example

```csharp
using MicroJit.Ir;
using MicroJit.Runtime;

// Compile a dynamic expression at runtime — works identically in NativeAOT!
var mb = new IrModuleBuilder();
var fn = mb.DefineFunction("hypot_floor", IrType.F64, IrType.F64, IrType.F64);
var x = fn.ArgF64(0);
var y = fn.ArgF64(1);
fn.Return(fn.Floor(fn.Sqrt(fn.Add(fn.Mul(x, x), fn.Mul(y, y)))));

using var module = JitCompiler.Compile(mb.Build());
using var session = module.CreateSession("hypot_floor");

double result = session.InvokeF64(3.0, 4.0); // 5.0
```

### Hoisted Bounds-Checked Buffer Windows (`BufWindow`)

```csharp
// Validate a 20-byte slice (10 UTF-16 chars) ONCE, then read with zero per-char bounds checks.
// IrVerifier statically verifies every offset, writability, and CFG dominance before machine-code emission.
var win = fn.CheckBufWindow(bufText, fn.Shl(candPos, fn.ConstI32(1)), 20);
var y0 = fn.WindowLoadU16(win, 0);
var dash = fn.WindowLoadU16(win, 8);
```

## Writing a Frontend (Lowering to MicroJit IR)

MicroJit follows the standard compiler split between a **frontend** (your library) and a **backend** (MicroJit):

```text
Your AST / Bytecode ──(lowering: your library)──► MicroJit IR ──(verification + codegen: MicroJit)──► x64 / ARM64
```

**Lowering** is the process of translating a high-level domain representation (an expression AST, Liquid template, JavaScript function, or regex bytecode) into MicroJit's simpler, explicit IR primitives using `IrModuleBuilder` and `IrFunctionBuilder`. Once lowered, MicroJit owns static verification (`IrVerifier`), register pinning, inline safety checks, W^X executable memory management, and native x64/ARM64 machine-code emission.

Typical lowering patterns demonstrated in `samples/`:

- **Short-circuiting & conditionals** (`samples/MicroJit.Sample.NCalc`): Lower `&&`, `||`, and ternary `if(c, a, b)` into `fn.IfElse(...)` writing to a typed local (`DeclareLocalF64`).
- **Loops & sandboxing** (`samples/MicroJit.Sample.Jint`): Lower `for`/`while` loops into `fn.While(..., fuelPerIteration: 1)` so untrusted code traps cleanly with `TrapKind.FuelExhausted` instead of hanging.
- **Buffer reads/writes & hoisted bounds checks** (`samples/MicroJit.Sample.Fluid`, `samples/MicroJit.Sample.Regine`): Lower fixed-length string copies or regex character sequences into a single `CheckBufWindow` followed by zero-check `WindowLoad*`/`WindowStore*` instructions.
- **SIMD prefilters & scanning** (`samples/MicroJit.Sample.Regine`): Lower character searches and character-class runs into `FindCharU16`, `FindCharRangeU16`, `FindCharBitmapU16`, and `SkipCharBitmapU16` (backed by AVX2 `VPSHUFB` / SSE2 stubs).
- **Managed host calls** (`samples/MicroJit.Sample.NCalc`, `samples/MicroJit.Sample.Fluid`): Lower domain operations that stay in C# (e.g., `Math.Sin`, string filters, object lookups via `HandleTable`) into `DeclareHelper` + `CallHelper*` registered on `HostHelperRegistry`.

## Benchmarks & Included Samples (Linux x64, .NET 10)

All five standalone samples in `samples/` use `AllowUnsafeBlocks=false` and build/run directly via NuGet (no external repo checkouts required).

### 1. Regex Execution — `samples/MicroJit.Sample.Regine` (`Regine 0.1.1`, 51,950-char corpus)

| Workload | Matches | Regine Tier-0 Interp (AOT) | MicroJit x64 (AOT) | Regine ILCompiler (JIT) | .NET `RegexOptions.Compiled` | Speedup vs AOT Tier-0 |
|---|---:|---:|---:|---:|---:|---:|
| `IsoDate` (`\d{4}-\d{2}-\d{2}`) | 301 | 214.2 µs | **38.3 µs** | 18.8 µs | 35.3 µs | **5.60×** |
| `Email` | 121 | 142.8 µs | **37.8 µs** | 26.5 µs | 1067.1 µs | **3.78×** |
| `Url` | 120 | 88.3 µs | **46.6 µs** | 30.1 µs | 38.7 µs | **1.89×** |
| `WordRun` (`\b\w+\b`) | 9,441 | 868.9 µs | **661.0 µs** | 213.8 µs | 789.1 µs | **1.31×** |
| `JsonString` | 120 | 37.5 µs | **11.9 µs** | 8.8 µs | 31.5 µs | **3.15×** |
| `LookbehindPrice` (`(?<=\$)\d+`) | 61 | 19.0 µs | **7.4 µs** | 8.7 µs | 135.3 µs | **2.57×** |

### 2. Expression Evaluation — `samples/MicroJit.Sample.NCalc` (`NCalcSync 7.7.0`)

| Expression | NCalc Interp (AOT) | MicroJit Session (AOT) | NCalc `ToLambda` (JIT) | Speedup vs AOT Interp | Cold Compile + 1st Run (MJ vs FEC) |
|---|---:|---:|---:|---:|---:|
| `Polynomial` | 2408.7 ns | **14.1 ns** | 3.7 ns | **170.3×** | **45.1 µs** vs 271.5 µs |
| `MathFormula` | 1510.0 ns | **14.5 ns** | 5.1 ns | **104.1×** | **31.8 µs** vs 400.1 µs |
| `PricingRule` | 1649.9 ns | **17.7 ns** | 4.1 ns | **93.4×** | **59.2 µs** vs 487.4 µs |
| `Transcendental` | 1363.4 ns | **87.8 ns** | 29.5 ns | **15.5×** | **44.4 µs** vs 320.6 µs |

### 3. Liquid Templates — `samples/MicroJit.Sample.Fluid` (`Fluid.Core 3.0.1`)

| Template | Output Chars | Fluid Render | MicroJit (`Span<char>`) | Speedup |
|---|---:|---:|---:|---:|
| `OrderCard` | 89 | 12.87 µs | **0.54 µs** | **23.8×** |
| `HtmlTable50` | 1,651 | 46.29 µs | **4.95 µs** | **9.3×** |
| `StatusBanner` | 36 | 1.77 µs | **0.62 µs** | **2.8×** |

### 4. JavaScript Numeric JIT Tier — `samples/MicroJit.Sample.Jint` (`Jint 4.18.2` + `Acornima`)

| Function | Result | Jint Engine | MicroJit x64 | Speedup |
|---|---:|---:|---:|---:|
| `mandelbrot` | 127 | 181.94 µs | **6.41 µs** | **28.4×** |
| `countPrimes` | 95 | 694.20 µs | **71.90 µs** | **9.7×** |
| `pricingBatch` | 27603.32 | 197.81 µs | **13.18 µs** | **15.0×** |
| `fib(20)` | 6765 | 10512.05 µs | **325.07 µs** | **32.3×** |

Also demonstrates sandboxed fuel-budget termination on an infinite JavaScript loop (`while (true) {}` cleanly traps with `TrapKind.FuelExhausted`).

## Building, Testing & Running Samples

Requires .NET 10 SDK (multi-targets `net10.0;net11.0` automatically when .NET 11 SDK is installed). Uses Central Package Management (`Directory.Packages.props`) and xUnit 4 on Microsoft.Testing.Platform v2.

```bash
# Run the full test suite (70 tests: Interpreter/NativeJit parity, differential fuzzer, verifier, cross-arch)
dotnet test -c Release --solution MicroJit.slnx

# Run the standalone ecosystem samples
dotnet run -c Release --project samples/MicroJit.Sample.NCalc/MicroJit.Sample.NCalc.csproj
dotnet run -c Release --project samples/MicroJit.Sample.Regine/MicroJit.Sample.Regine.csproj
dotnet run -c Release --project samples/MicroJit.Sample.Fluid/MicroJit.Sample.Fluid.csproj
dotnet run -c Release --project samples/MicroJit.Sample.Jint/MicroJit.Sample.Jint.csproj

# Publish & run the standalone NativeAOT smoke test binary
dotnet publish -c Release -r linux-x64 samples/MicroJit.NativeAotSmoke/MicroJit.NativeAotSmoke.csproj
./samples/MicroJit.NativeAotSmoke/bin/Release/net10.0/linux-x64/publish/MicroJit.NativeAotSmoke
```

## Architecture

```
src/MicroJit/
├── Ir/
│   ├── IrTypes.cs               # Strongly-typed handles (ValI32/64/F64, ValWindow, BufferId, DataId, ...)
│   ├── IrInstruction.cs         # Compact 32-byte flat IR instruction stream
│   ├── IrBuilder.cs             # Ergonomic IR builder + structured control flow (If/IfElse/While)
│   └── IrVerifier.cs            # Static type, SSA, window bounds, and exact CFG dominance verifier
├── Runtime/
│   ├── ExecutableMemory.cs      # Dual-mapped W^X 64 KB ref-counted slab arena
│   ├── HandleTable.cs           # Generational GC-safe object handles (ABA protection)
│   ├── HostHelperRegistry.cs    # NativeAOT static [UnmanagedCallersOnly] helper trampoline
│   ├── NativeExecutionContext.cs# Fixed-layout cross-ABI context & trap codes
│   └── CompiledModule.cs        # JitCompiler, ref-counted CompiledModule, ref struct ExecutionSession
└── Backends/
    ├── IrInterpreter.cs         # Reference interpreter (exact trap & semantics parity)
    ├── X64/
    │   ├── X64Assembler.cs      # x86-64 + SSE2/SSE4.1/AVX2 VEX machine-code encoder
    │   ├── X64ScanStubs.cs      # Slab-resident AVX2 VPSHUFB & SSE2 string/byte scan stubs
    │   └── X64BaselineCompiler.cs
    └── Arm64/
        ├── Arm64Assembler.cs    # ARMv8-A AArch64 32-bit machine-code encoder
        └── Arm64BaselineCompiler.cs
```

## License

MIT
