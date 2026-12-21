---
title: Memory Safety & Lifetimes
description: How MicroJit enforces W^X executable memory, lock-free ref-counted lifetimes, scoped Span<T> lifetimes (C# ref-safety), and sandboxed runtime traps with zero unsafe consumer code.
---

Dynamically generating machine code is notoriously easy to get wrong: writable+executable pages, dangling pointers into freed JIT buffers, unpinned GC references, or out-of-bounds reads can crash or compromise the host process. MicroJit eliminates these failure modes by design while keeping the entire public API **100% safe C#** (`AllowUnsafeBlocks=false`).

## 1. Dual-Mapped W^X Executable Arenas

MicroJit never allocates `RWX` memory pages. Instead, `ExecutableCodeArena` allocates 64 KB slabs using platform-native **W^X (Write XOR Execute)** primitives:

- **Linux**: `memfd_create` + two separate `mmap` views of the same backing descriptor — one `PROT_READ | PROT_WRITE` (for emission) and one `PROT_READ | PROT_EXEC` (for execution).
- **Windows**: `CreateFileMapping` + dual `MapViewOfFile` views (`FILE_MAP_WRITE` and `FILE_MAP_EXECUTE | FILE_MAP_READ`).
- **macOS (Apple Silicon / ARM64)**: `MAP_JIT` with `pthread_jit_write_protect_np` + `sys_icache_invalidate`.

Multiple small compiled functions share a 64 KB slab via lock-free bump allocation, avoiding OS page-table bloat and keeping cold compile latency in the tens of microseconds.

### Scoped `CodeArena` & Slab Lifecycle Control

For multi-tenant hosts, plugin boundaries, or LRU caches where long-lived hot modules could otherwise pin old 64 KB slabs in `CodeArena.Shared`, allocate an isolated `CodeArena` with a configurable slab size and inspect its live utilization in `O(1)` via `GetStats()`:

```csharp
using var tenantArena = new CodeArena(slabSizeBytes: 32 * 1024);
using var mod = JitCompiler.Compile(ir, sharedHelpers, new CompilationOptions
{
    RetainIr = false,          // Drop managed IrModule arrays after native codegen
    CodeArena = tenantArena,   // Isolate executable slabs to this tenant / cache epoch
});

CodeArenaStats stats = tenantArena.GetStats();
double utilization = stats.MappedBytes > 0 ? (double)stats.LiveCodeBytes / stats.MappedBytes : 1.0;
```

Disposing a `CodeArena` releases the arena's owner reference to its active slab and rejects new compilations into it, while any surviving `CompiledModule` instances remain safely executable via atomic reference counting until they are disposed. Setting `CompilationOptions.RetainIr = false` (or `JitCompileOptions.RetainIr = false`) also drops the managed `IrModule` graph immediately after native codegen, saving 10–22 KB of managed GC heap per cached module (ignored when running on the `Interpreter` backend).

## 2. Lock-Free Ref-Counted Module Lifetimes

What happens if Thread A is executing native JIT code inside a `CompiledModule` while Thread B calls `module.Dispose()`?

`CompiledModule` maintains an atomic 32-bit state word combining a `Disposed` bit (bit 31) and an active execution reference count (bits 0..30):

- Entering `Invoke*` or constructing an `ExecutionSession` atomically increments the active count — or throws `ObjectDisposedException` if `Disposed` is already set.
- `CompiledModule.Dispose()` atomically sets the `Disposed` bit and decrements the owner's reference.
- The underlying executable slab slice and unmanaged constant data tables are released **only when the reference count reaches zero** — after every in-flight thread has exited native code.

Use-after-free of JIT'd code is structurally impossible.

## 3. Scoped `Span<T>` Lifetimes (C# Ref-Safety)

`ExecutionSession` is a stack-only `ref struct` whose buffer-passing methods take `scoped ReadOnlySpan<T>` and `scoped Span<T>`.

```csharp
Span<char> scratch = stackalloc char[256];
using var session = module.CreateSession("render");

// Pinned strictly for the duration of this single call; cannot escape or outlive the stack frame.
int written = (int)session.InvokeWithCharsReadAndWrite(inputText, scratch);
```

Because `scoped` prevents the span from escaping into fields, lambdas, or heap objects, and `ExecutionSession` pins the span inside a `fixed` block only for the duration of the native call, JIT'd code can safely read/write stack-allocated or pooled spans with zero heap allocations.

## 4. Generational GC-Safe `HandleTable`

JIT'd code never holds raw managed object pointers (which the GC could move or collect). When compiled code needs to pass managed objects to host helpers, `HandleTable` issues 32-bit generational `ObjectHandle` tokens (**20-bit slot index + 12-bit generation counter**):

```csharp
var handles = new HandleTable();
ObjectHandle h = handles.Alloc(myUserObject);

// Pass h.Raw as a regular I32/I64 into JIT'd code -> host helper resolves handles.Get<T>(h)
handles.Free(h);

// Reusing the slot increments the generation counter; stale handles are rejected (ABA protection)
ObjectHandle h2 = handles.Alloc(otherObject);
Debug.Assert(!handles.TryGet(h, out _)); // true
```

## 5. Clean Runtime Traps (Zero Process Crashes)

All dynamic safety checks unwind cleanly back to managed C# as `JitTrapException` with an explicit `TrapKind`:

| `TrapKind` | Trigger |
|---|---|
| `BufferOutOfBounds` | Negative offset, `offset + width > ByteLength`, or 32-bit overflow |
| `InvalidBufferId` | Accessing a `BufferId` not supplied by the caller |
| `ReadOnlyBuffer` | Writing (or requesting a writable `BufWindow`) on a read-only buffer |
| `DataOutOfBounds` | Out-of-range read from module `ConstData` |
| `DivideByZero` | Integer division or remainder by `0` |
| `IntegerOverflow` | Signed `int.MinValue / -1` or `long.MinValue / -1` (which would otherwise `SIGFPE` on x86-64!) |
| `FuelExhausted` | `CheckFuel` counter reached zero (prevents infinite loops / ReDoS) |
| `StackOverflow` | Local call depth exceeded `ExecutionOptions.MaxRecursionDepth` |
| `HostException` | Managed exception thrown by a host helper (re-thrown with original stack trace via `ExceptionDispatchInfo`) |
| `ExplicitTrap` | Explicit `fn.Trap(...)` emitted by the frontend |

## 6. Memory Telemetry & Metrics (`JitMemoryStats` & `Meter`)

Inspect process-wide executable memory and compiled-module lifecycles at any time with `JitCompiler.GetMemoryStats()` (or `JitMetrics.GetMemoryStats()`):

```csharp
JitMemoryStats stats = JitCompiler.GetMemoryStats();
Console.WriteLine(
    $"Live modules: {stats.LiveModules}, " +
    $"Code: {stats.LiveMachineCodeBytes} B, " +
    $"Mapped exec: {stats.MappedExecutableBytes} B ({stats.ActiveSlabs} slabs, {stats.ActiveStandaloneBlocks} blocks), " +
    $"Unmanaged data: {stats.UnmanagedDataBytes} B");
```

MicroJit also publishes a built-in `System.Diagnostics.Metrics.Meter` named **`"MicroJit"`** (`JitMetrics.MeterName`) with zero overhead when no listener is attached:

```csharp
// OpenTelemetry / .NET Aspire:
builder.Services.AddOpenTelemetry()
    .WithMetrics(metrics => metrics.AddMeter(JitMetrics.MeterName));
```

Or monitor live from the command line:

```bash
dotnet-counters monitor --counters MicroJit --process-id <PID>
```

| Instrument | Type | Unit | Description |
|---|---|---|---|
| `microjit.modules.live` | `ObservableUpDownCounter<int>` | `{module}` | Currently live compiled modules |
| `microjit.code.live_bytes` | `ObservableUpDownCounter<long>` | `By` | Live emitted native machine code bytes |
| `microjit.memory.executable.mapped_bytes` | `ObservableUpDownCounter<long>` | `By` | Currently OS-mapped executable bytes (slabs + standalone blocks) |
| `microjit.memory.executable.slabs` | `ObservableUpDownCounter<int>` | `{slab}` | Currently mapped shared executable arena slabs |
| `microjit.memory.executable.standalone_blocks` | `ObservableUpDownCounter<int>` | `{block}` | Currently mapped standalone executable code blocks |
| `microjit.memory.unmanaged_data.bytes` | `ObservableUpDownCounter<long>` | `By` | Off-heap `NativeMemory` bytes for constant data, descriptors, and function tables |
| `microjit.modules.compiled` | `ObservableCounter<long>` | `{module}` | Cumulative modules compiled since process start |
| `microjit.modules.freed` | `ObservableCounter<long>` | `{module}` | Cumulative modules freed since process start |
| `microjit.code.emitted_bytes` | `ObservableCounter<long>` | `By` | Cumulative native machine code bytes emitted |
| `microjit.memory.executable.total_mapped_bytes` | `ObservableCounter<long>` | `By` | Cumulative OS executable bytes mapped |
| `microjit.memory.executable.total_unmapped_bytes` | `ObservableCounter<long>` | `By` | Cumulative OS executable bytes unmapped |
| `microjit.compile.duration` | `Histogram<double>` | `ms` | Verification & compilation duration (tagged with `microjit.backend`: `native` / `interpreter`) |

