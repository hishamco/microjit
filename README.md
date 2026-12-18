# MicroJit

A pure C#, zero-dependency, memory-safe dynamic baseline JIT compiler for **.NET** that works identically in **NativeAOT** (`RuntimeFeature.IsDynamicCodeCompiled == false`) and **CoreCLR**, targeting **x86-64** (System V & Windows x64) and **ARM64** (AAPCS64) with a bit-identical reference **IR Interpreter** fallback.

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

## Benchmarks (Linux x64, .NET 10)

### Regex Execution (`Regine` Bytecode Lowered to MicroJit IR, 51,950-char corpus)

| Workload | Matches | Regine Tier-0 Interp (AOT) | MicroJit x64 (AOT) | Regine ILCompiler (JIT) | .NET `RegexOptions.Compiled` | Speedup vs AOT Tier-0 |
|---|---:|---:|---:|---:|---:|---:|
| `IsoDate` (`\d{4}-\d{2}-\d{2}`) | 301 | 219.4 µs | **36.8 µs** | 18.6 µs | 35.0 µs | **5.96×** |
| `Email` | 121 | 146.2 µs | **37.0 µs** | 26.4 µs | 1064.2 µs | **3.95×** |
| `Url` | 120 | 83.1 µs | **47.1 µs** | 28.4 µs | 38.7 µs | **1.76×** |
| `WordRun` (`\b\w+\b`) | 9,441 | 796.6 µs | **610.7 µs** | 209.6 µs | 760.6 µs | **1.30×** |
| `JsonString` | 120 | 37.2 µs | **11.3 µs** | 9.0 µs | 30.8 µs | **3.31×** |
| `LookbehindPrice` (`(?<=\$)\d+`) | 61 | 19.6 µs | **7.7 µs** | 8.7 µs | 134.0 µs | **2.53×** |

### Expression Evaluation (`NCalc` AST Lowered to MicroJit IR)

- **12×–180× faster** evaluation than the NCalc interpreter.
- **3.8×–18× faster** cold compile + first evaluation than `FastExpressionCompiler`, while remaining 100% NativeAOT-compatible.

## Building & Testing

Requires .NET 10 SDK (multi-targets `net10.0;net11.0` automatically when .NET 11 SDK is installed). Uses Central Package Management (`Directory.Packages.props`) and xUnit 4 on Microsoft.Testing.Platform v2.

```bash
# Run the full test suite (Interpreter + NativeJit parity, differential fuzzer, verifier, cross-arch)
dotnet test -c Release --solution MicroJit.slnx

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
