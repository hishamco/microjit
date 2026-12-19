# MicroJit.Fuzzer

Reproducible differential fuzzer, adversarial verifier tester, memory/slab/FD leak detector, and multi-threaded concurrency stress harness for MicroJit (`AllowUnsafeBlocks=false`).

## Usage

```bash
# Run all 8 suites at default scale (1x)
dotnet run -c Release --project tools/MicroJit.Fuzzer/MicroJit.Fuzzer.csproj

# Run a heavier campaign with a custom seed
dotnet run -c Release --project tools/MicroJit.Fuzzer/MicroJit.Fuzzer.csproj -- --scale 5 --seed 42

# Run a single suite and stop on the first finding
dotnet run -c Release --project tools/MicroJit.Fuzzer/MicroJit.Fuzzer.csproj -- --suite verifier --stop-on-first
```

### CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `--seed <int>` | `20261218` | Base RNG seed for reproducible fuzz generation. |
| `--scale <int>` | `1` | Iteration multiplier (`1` = fast sanity check, `5` = ~80M+ checks / 34k modules). |
| `--suite <name>` | `all` | Target suite: `all`, `scalar`, `buffer`, `simd`, `controlflow`, `crossarch`, `verifier`, `leaks`, `concurrency`. |
| `--stop-on-first` | `false` | Abort a suite immediately on its first finding. |

## Suites

1. **`MixedScalar` (`scalar`)**: Differential `Interpreter` vs `NativeJit` execution of random mixed `I32`/`I64`/`F64` expression graphs with edge-case constants (`MinValue`, `-1`, `0`, `NaN`, `±Infinity`, `-0.0`), branches, loops, and register pressure.
2. **`BufferWindow` (`buffer`)**: Differential execution of bounds-checked buffer loads/stores (`U8`–`F64`), hoisted `CheckBufWindow` slices, read-only vs writable traps, OOB traps, and `InvalidBufferId` traps.
3. **`SimdScan` (`simd`)**: Differential execution of `FindCharU16`, `FindCharRangeU16`, `FindCharBitmapU16`, `SkipCharRangeU16`, `SkipCharBitmapU16`, and `FindByteU8` across SSE2/AVX2/tail boundary lengths, high-byte ASCII aliases (`0x0161`, `0xFF61`), `lo > hi` ranges, and odd-byte-length buffers.
4. **`ControlFlowCallsHelpers` (`controlflow`)**: Differential execution of dense `Switch` jump tables, nested `While` loops with fuel exhaustion, recursive `CallLocal` stack-overflow traps, and `HostHelperRegistry` callbacks including managed exception propagation and `HandleTable` lifecycle.
5. **`CrossArchEmitter` (`crossarch`)**: Cross-architecture emission stress targeting System V x64, Windows x64, and ARM64 — including >32 KB functions, large `BufferId`/`DataId` offsets, Windows x64 callee-saved `RSI`/`RDI` ABI checks, and ARM64 large-frame extended `SUB SP` checks.
6. **`AdversarialVerifier` (`verifier`)**: Constructs deliberately malformed IR modules via `Build(verify: false)` (window OOB/overflow, read-only stores, unmarked/duplicate labels, missing terminators, non-dominating windows and scalar SSA values across `If`/`While`/`Switch`) and asserts `IrVerifier.Verify` always rejects them with `IrVerificationException`.
7. **`LeakAndHandleTable` (`leaks`)**: Compiles and disposes thousands of small slab-backed and large standalone (>32 KB) native modules across multiple GC rounds while asserting zero growth in live executable slabs, open file descriptors (`/proc/self/fd`), and bounded `VmRSS`, plus `HandleTable` ABA/generation/use-after-free stress.
8. **`ConcurrencyStress` (`concurrency`)**: Multi-threaded concurrent `Invoke`, `Dispose`, and compile/discard stress verifying ref-counted executable memory lifetime without races or crashes.
