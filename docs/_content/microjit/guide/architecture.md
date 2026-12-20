---
title: Architecture
description: How MicroJit lowers IR through static verification, single-pass Winch-style baseline codegen, register pinning, and W^X executable slabs.
---

MicroJit is an **embeddable compiler backend** inspired by **Cranelift** (*Wasmtime*'s verified, target-independent IR-to-machine-code backend), **SLJIT** (*PCRE2*'s portable runtime code generator), and **Wasmtime Winch** / **V8 Sparkplug**-style single-pass baseline compilation. Rather than running an expensive multi-pass SSA optimization pipeline, MicroJit compiles verified flat IR directly to native machine code in a single linear pass — achieving compile times of **30–60 µs** for expressions and **~350 µs** for complex regexes while still delivering 10×–170× speedups over interpreters.

## Compilation Pipeline

```text
Your AST / Bytecode
   │  (lowering: host library via IrModuleBuilder / IrFunctionBuilder)
   ▼
IrModule (compact 32-byte flat IrInstruction[] stream)
   │
   ▼
IrVerifier (static type, SSA, label, window bounds & exact CFG dominance)
   │
   ├──► X64BaselineCompiler   (SysV Linux/macOS + Windows x64, SSE2/SSE4.1/AVX2)
   ├──► Arm64BaselineCompiler (AAPCS64 Linux/macOS/Windows ARM64)
   ├──► WasmBaselineCompiler  (WebAssembly 2.0 `.wasm` for browser-wasm & standalone hosts)
   └──► IrInterpreter         (bit-identical reference fallback)
   │
   ▼
ExecutableCodeArena (dual-mapped W^X 64 KB ref-counted slabs) / Browser Wasm Table
   │
   ▼
CompiledModule / ExecutionSession ([SuppressGCTransition] leaf fast-path)
```

## Flat Strongly-Typed IR

Every instruction in `MicroJit.Ir` is a 32-byte value-type struct (`IrInstruction`) stored in a contiguous array — zero per-instruction heap allocations.

The public builder API (`IrFunctionBuilder`) prevents type mismatches and cross-function value mixing at C# compile time via distinct handle structs:

| Handle | IR Type | Role |
|---|---|---|
| `ValI32`, `ValI64`, `ValF64` | `I32`, `I64`, `F64` | SSA scalar values |
| `ValWindow` | `Ptr` (internal) | Statically bounded memory window — cannot escape functions or be forged from integers |
| `LocalI32`, `LocalI64`, `LocalF64` | `I32`, `I64`, `F64` | Mutable function-scoped local variables |
| `BufferId`, `DataId` | — | Scoped runtime spans and module-embedded immutable byte blobs |
| `FuncId`, `HelperId`, `IrLabel` | — | Local functions, registered managed helpers, and branch targets |

## Static Verification (`IrVerifier`)

Before a single byte of machine code is emitted (or interpreted), `IrVerifier.Verify(module)` guarantees:

1. Every label is defined and marked **exactly once**, and every jump/branch/switch targets a valid label.
2. Every SSA value is defined before use, never redefined, and matches the exact operand type required by each instruction.
3. Every `CallLocal` and `CallHelper` matches its declared signature.
4. Every `WindowLoad*` and `WindowStore*` has constant offset `[off .. off + width)` within the window's verified byte length, writes only to writable windows, and is **strictly dominated** by its `CheckBufWindow` definition across all paths in the control-flow graph.
5. Every function terminates cleanly (`Return`, `Trap`, `Jump`, or `Switch`).

## Single-Pass Baseline Code Generation

Both `X64BaselineCompiler` and `Arm64BaselineCompiler` perform a tiny linear pre-pass (Pass 0) followed by single-pass emission (Pass 1):

- **Register-pinned hot locals**:
  - **x86-64**: Pins up to 2 integer locals in callee-saved `RBX` and `R15` across all calls and branches; in leaf functions, also pins `R8`, `R9`, `XMM4`, and `XMM5`.
  - **ARM64**: Pins up to 4 integer locals in callee-saved `X22..X25` across all calls and branches, plus `D6..D7` in leaf functions.
- **Compile-time constant folding & immediate ALU**: Constant arithmetic folds at compile time; right-hand constants encode directly into x64 immediate ALU (`add`, `sub`, `and`, `or`, `xor`, `shl`, `shr`, `cmp`) without materializing registers.
- **Fused compare-and-branch**: Adjacent comparison + `BranchIfTrue`/`BranchIfFalse` pairs fuse into a single `cmp` + `jcc` instruction (skipping `setcc` + `movzx` + `test`).
- **PC-relative jump tables**: `Switch` emits compact RIP-relative (x64) or `ADR`-relative (ARM64) 32-bit offset tables with bounds checks to the default label.
- **Leaf `[SuppressGCTransition]` fast-path**: `CompiledModule` statically flags pure acyclic leaf functions (no host helpers, no loops, no trapping calls) so `ExecutionSession` invokes them without a P/Invoke GC transition.
- **Trap-free Direct-F64 ABI**: Functions whose signature is all-`F64` (`F64(F64, ...)` up to 4 parameters) with provably trap-free, strictly-forward control flow automatically emit a direct-register entry point (`XMM0..XMM3 → XMM0` on x64, `D0..D3 → D0` on ARM64, `(f64,f64,f64,f64) -> f64` on Wasm) — skipping the standard `NativeExecContext` body entirely unless another function in the module targets it via `CallLocal`. It eliminates `NativeExecContext`, callee-saved register pushes, frame pointers, and trap stubs — running pure leaves with a **0-byte stack frame** directly via `[SuppressGCTransition]` `delegate* unmanaged<double, double, double, double, double>`. Check `CompiledFunction.UsesDirectF64Abi` to inspect eligibility.
- **Direct `libm` transcendental intrinsics**: All 15 transcendental IR ops (`SinF64`, `CosF64`, `TanF64`, `AsinF64`, `AcosF64`, `AtanF64`, `SinhF64`, `CoshF64`, `TanhF64`, `ExpF64`, `LogF64`, `Log10F64`, `Log2F64`, `PowF64`, `Atan2F64`) resolve native OS `libm` exports once at startup via NativeAOT-safe `NativeLibrary.TryLoad` / `TryGetExport` (`libm.so.6`, `libSystem.B.dylib`, `ucrtbase.dll`), emitting direct native `call`/`blr` instructions with zero managed transitions and falling back to `[UnmanagedCallersOnly]` `Math.*` shims if an export is unavailable.

## WebAssembly 2.0 Backend (`browser-wasm` & Standalone `.wasm`)

WebAssembly is a Harvard architecture: code cannot be written into linear memory and executed via `mmap`/`VirtualAlloc`. Instead, MicroJit includes a zero-dependency **WebAssembly 2.0 binary compiler** (`WasmBaselineCompiler`) with two ways to use it:

- **Browser WebAssembly (`browser-wasm` / Blazor WebAssembly)**:
  - Call `await JitCompiler.InitializeBrowserWasmAsync()` once at startup (loads an embedded ES module via `JSHost.ImportAsync` with zero external asset files) to enable synchronous `JitCompiler.Compile(...)`, or call `await JitCompiler.CompileAsync(...)` directly (which also bypasses Chrome's 4 KB main-thread synchronous `WebAssembly.Module` cap via asynchronous `WebAssembly.instantiate`).
  - MicroJit instantiates each `.wasm` module against Mono-WASM's shared linear `WebAssembly.Memory`, binds `env.call_helper` directly to `[UnmanagedCallersOnly] DispatchUserHelperWasm`, and registers exported functions into `__indirect_function_table` (with slot recycling on `CompiledModule.Dispose()`). Both C# → Wasm and Wasm → C# calls stay inside WebAssembly (`call_indirect`) with **zero JS interop per invocation**.
  - Direct-F64 functions omit `env.memory` altogether, `CopyDataToBuf` lowers to bulk-memory `memory.copy`, non-trapping `trunc_sat` matches C# float-to-int conversions, and all 15 transcendentals bind lazily to JS `Math.*`.
  - On non-browser Wasm runtimes (such as WASI) or before initialization, `JitBackendKind.Auto` falls back transparently to `IrInterpreter`.
  - All `[JSImport]` bridge code is guarded by `OperatingSystem.IsBrowser()` and `[SupportedOSPlatform("browser")]`, so it trims completely away with zero AOT/trim warnings on desktop and server NativeAOT builds.
- **Standalone `.wasm` Emission (any platform)**:
  - `JitCompiler.EmitWasmModule(irModule)` verifies and compiles any `IrModule` into raw WebAssembly 2.0 binary bytes on Linux, Windows, macOS, or browser hosts for inspection, ahead-of-time serialization, or execution in V8, Node.js, or Wasmtime.

## Cross-Platform ABI Support

`NativeExecContext` is a fixed-layout sequential struct (72 bytes on 64-bit hosts, 52 bytes on `wasm32`) passed in `Arg0` and pinned in a dedicated callee-saved register (`R12` on x64, `X19` on ARM64, local `0` on Wasm). Every built-in runtime helper takes at most 4 register arguments so argument passing is uniform across **System V x64**, **Windows x64**, and **AAPCS64 ARM64**. Eligible all-`F64` DAG functions bypass `NativeExecContext` entirely via the Direct-F64 ABI above.
