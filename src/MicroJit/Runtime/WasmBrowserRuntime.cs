#if NET8_0_OR_GREATER
using System.Runtime.InteropServices.JavaScript;
using System.Runtime.Versioning;
using System.Text;
using MicroJit.Backends;
using MicroJit.Backends.Wasm;

namespace MicroJit.Runtime;

/// <summary>
/// Tracks WebAssembly indirect function table slots allocated for a browser-wasm <see cref="CompiledModule"/>
/// and recycles them cleanly when the module is disposed.
/// </summary>
internal sealed class WasmModuleHandle : IDisposable
{
    private int[]? _allocatedSlots;

    public int WasmByteLength { get; }

    public WasmModuleHandle(int[] allocatedSlots, int wasmByteLength)
    {
        _allocatedSlots = allocatedSlots;
        WasmByteLength = wasmByteLength;
    }

    public void Dispose()
    {
        int[]? slots = Interlocked.Exchange(ref _allocatedSlots, null);
        if (slots is not null && slots.Length > 0 && OperatingSystem.IsBrowser())
            WasmBrowserRuntime.ReleaseSlots(slots);
    }
}

internal readonly struct WasmInstantiatedModule
{
    public WasmModuleHandle Handle { get; }
    public nint[] StandardPointers { get; }
    public nint[]? DirectF64Pointers { get; }
    public DirectAbiKind[]? DirectAbiKinds { get; }

    public WasmInstantiatedModule(
        WasmModuleHandle handle,
        nint[] standardPointers,
        nint[]? directF64Pointers,
        DirectAbiKind[]? directAbiKinds)
    {
        Handle = handle;
        StandardPointers = standardPointers;
        DirectF64Pointers = directF64Pointers;
        DirectAbiKinds = directAbiKinds;
    }
}

/// <summary>
/// Zero-external-file browser-wasm bridge using <see cref="JSHost"/> and <c>[JSImport]</c>.
/// Instantiates dynamically emitted WebAssembly 2.0 modules against Mono-WASM's shared linear
/// <c>WebAssembly.Memory</c> and registers exports directly in <c>__indirect_function_table</c>
/// so <see cref="CompiledModule"/> and <see cref="ExecutionSession"/> invoke them via direct
/// <c>call_indirect</c> function pointers with zero JS overhead per call.
/// </summary>
[SupportedOSPlatform("browser")]
internal static partial class WasmBrowserRuntime
{
    private const string ModuleName = "microjit-wasm-bridge";

    // Self-contained ES module loaded via data: URI (zero external asset files required by Blazor/WASM apps).
    private const string JsBridgeSource = """
        let cachedMemory = null;
        let cachedTable = null;
        const freeSlots = [];

        const _f64 = new Float64Array(1);
        const _u64 = new BigUint64Array(_f64.buffer);
        function f64ToU64(x) { _f64[0] = x; return _u64[0]; }
        function u64ToF64(u) { _u64[0] = u; return _f64[0]; }

        function exactFma64(a, b, c) {
            if (Number.isNaN(a) || Number.isNaN(b) || Number.isNaN(c)) return NaN;
            if (!Number.isFinite(a) || !Number.isFinite(b)) return (a * b) + c;
            if (!Number.isFinite(c)) return c;
            if (a === 0 || b === 0) return a * b + c;
            if (c === 0) return a * b;

            function unpack(x) {
                const bits = f64ToU64(x);
                const sign = Number(bits >> 63n);
                let exp = Number((bits >> 52n) & 0x7FFn);
                let sig = bits & 0xFFFFFFFFFFFFFn;
                if (exp === 0) {
                    exp = 1;
                    while ((sig & 0x10000000000000n) === 0n) { sig <<= 1n; exp--; }
                } else {
                    sig |= 0x10000000000000n;
                }
                return { sign, exp: exp - 1023 - 52, sig };
            }

            const ua = unpack(a), ub = unpack(b), uc = unpack(c);
            const pSign = ua.sign ^ ub.sign;
            let pSig = (ua.sig * ub.sig) << 3n;
            let pExp = ua.exp + ub.exp - 3;
            let cSign = uc.sign;
            let cSig = uc.sig << 3n;
            let cExp = uc.exp - 3;

            if (pExp > cExp) {
                const diff = pExp - cExp;
                if (diff >= 120) cSig = cSig !== 0n ? 1n : 0n;
                else { const s = BigInt(diff); cSig = (cSig >> s) | ((cSig & ((1n << s) - 1n)) !== 0n ? 1n : 0n); }
                cExp = pExp;
            } else if (cExp > pExp) {
                const diff = cExp - pExp;
                if (diff >= 120) pSig = pSig !== 0n ? 1n : 0n;
                else { const s = BigInt(diff); pSig = (pSig >> s) | ((pSig & ((1n << s) - 1n)) !== 0n ? 1n : 0n); }
                pExp = cExp;
            }

            let rSign, rSig, rExp = pExp;
            if (pSign === cSign) { rSign = pSign; rSig = pSig + cSig; }
            else if (pSig > cSig) { rSign = pSign; rSig = pSig - cSig; }
            else if (cSig > pSig) { rSign = cSign; rSig = cSig - pSig; }
            else return 0.0;

            const bitLen = rSig.toString(2).length;
            let msbExp = rExp + bitLen - 1;
            if (msbExp > 1023) return rSign ? -Infinity : Infinity;

            const targetLsbExp = Math.max(msbExp - 52, -1074);
            const shift = targetLsbExp - rExp;
            let outSig;
            if (shift > 0) {
                if (shift > bitLen + 2) outSig = 0n;
                else {
                    const s = BigInt(shift), half = 1n << (s - 1n), rem = rSig & ((1n << s) - 1n);
                    outSig = rSig >> s;
                    if (rem > half || (rem === half && (outSig & 1n) === 1n)) outSig += 1n;
                }
            } else if (shift < 0) outSig = rSig << BigInt(-shift);
            else outSig = rSig;

            if (outSig === 0n) return rSign ? -0.0 : 0.0;
            if (targetLsbExp === -1074) {
                if (outSig >= (1n << 52n)) return u64ToF64((BigInt(rSign) << 63n) | (1n << 52n) | (outSig & 0xFFFFFFFFFFFFFn));
                return u64ToF64((BigInt(rSign) << 63n) | outSig);
            }
            if (outSig >= (1n << 53n)) {
                outSig >>= 1n;
                msbExp += 1;
                if (msbExp > 1023) return rSign ? -Infinity : Infinity;
            }
            return u64ToF64((BigInt(rSign) << 63n) | (BigInt(msbExp + 1023) << 52n) | (outSig & 0xFFFFFFFFFFFFFn));
        }

        function resolveRuntime() {
            if (cachedMemory && cachedTable) return true;
            const getRt = globalThis.getDotnetRuntime;
            if (typeof getRt !== 'function') return false;
            const rt = getRt(0);
            if (!rt) return false;
            const mod = rt.Module;
            const internal = rt.INTERNAL;
            cachedMemory =
                mod?.wasmMemory ||
                mod?.wasmExports?.memory ||
                mod?.asm?.memory ||
                internal?.mono_wasm_memory ||
                null;
            cachedTable =
                mod?.wasmTable ||
                mod?.wasmExports?.__indirect_function_table ||
                mod?.asm?.__indirect_function_table ||
                internal?.mono_wasm_table ||
                null;
            return !!(cachedMemory && cachedTable);
        }

        function buildImports(needsMemory, dispatchHelperFnIdx) {
            const env = {};
            if (needsMemory) {
                env.memory = cachedMemory;
            }
            if (dispatchHelperFnIdx > 0) {
                env.call_helper = cachedTable.get(dispatchHelperFnIdx);
            }
            return {
                env,
                math: {
                    sin: Math.sin,
                    cos: Math.cos,
                    tan: Math.tan,
                    asin: Math.asin,
                    acos: Math.acos,
                    atan: Math.atan,
                    sinh: Math.sinh,
                    cosh: Math.cosh,
                    tanh: Math.tanh,
                    exp: Math.exp,
                    log: Math.log,
                    log10: Math.log10,
                    log2: Math.log2,
                    pow: Math.pow,
                    atan2: Math.atan2,
                    fma: exactFma64,
                },
            };
        }

        function registerExports(exportsObj, exportNamesCsv) {
            const names = exportNamesCsv.length > 0 ? exportNamesCsv.split(',') : [];
            const slots = new Int32Array(names.length);
            for (let i = 0; i < names.length; i++) {
                const name = names[i];
                if (!name) {
                    slots[i] = 0;
                    continue;
                }
                const fn = exportsObj[name];
                if (typeof fn !== 'function') {
                    throw new Error(`MicroJit Wasm export '${name}' not found.`);
                }
                let idx = freeSlots.length > 0 ? freeSlots.pop() : cachedTable.grow(1);
                cachedTable.set(idx, fn);
                slots[i] = idx;
            }
            return slots;
        }

        export function initBridge() {
            return resolveRuntime();
        }

        export function instantiateSync(wasmBytes, exportNamesCsv, needsMemory, dispatchHelperFnIdx) {
            if (!resolveRuntime()) {
                throw new Error('MicroJit browser-wasm runtime bridge could not access WebAssembly.Memory or __indirect_function_table.');
            }
            const mod = new WebAssembly.Module(wasmBytes);
            const inst = new WebAssembly.Instance(mod, buildImports(needsMemory, dispatchHelperFnIdx));
            return registerExports(inst.exports, exportNamesCsv);
        }

        export async function instantiateAsync(wasmBytes, exportNamesCsv, needsMemory, dispatchHelperFnIdx) {
            if (!resolveRuntime()) {
                throw new Error('MicroJit browser-wasm runtime bridge could not access WebAssembly.Memory or __indirect_function_table.');
            }
            const res = await WebAssembly.instantiate(wasmBytes, buildImports(needsMemory, dispatchHelperFnIdx));
            return Array.from(registerExports(res.instance.exports, exportNamesCsv)).join(',');
        }

        export function releaseSlots(slots) {
            if (!cachedTable || !slots) return;
            for (let i = 0; i < slots.length; i++) {
                const idx = slots[i];
                if (idx > 0) {
                    try {
                        cachedTable.set(idx, null);
                        freeSlots.push(idx);
                    } catch {
                        // Ignore cleanup errors during runtime teardown
                    }
                }
            }
        }
        """;

    private static volatile bool s_ready;
    private static Task<bool>? s_initTask;

    public static bool IsReady => s_ready;

    public static Task<bool> InitializeAsync()
    {
        if (s_ready)
            return Task.FromResult(true);

        return s_initTask ??= InitializeCoreAsync();
    }

    private static async Task<bool> InitializeCoreAsync()
    {
        try
        {
            string base64 = Convert.ToBase64String(Encoding.UTF8.GetBytes(JsBridgeSource));
            string dataUri = "data:text/javascript;base64," + base64;
            await JSHost.ImportAsync(ModuleName, dataUri).ConfigureAwait(false);
            bool ok = InitBridgeJs();
            s_ready = ok;
            return ok;
        }
        catch
        {
            s_ready = false;
            return false;
        }
    }

    public static WasmInstantiatedModule InstantiateSync(CompiledWasmImage image)
    {
        if (!s_ready)
            throw new InvalidOperationException(
                "MicroJit browser-wasm JIT is not initialized. Call 'await JitCompiler.InitializeBrowserWasmAsync()' once at application startup.");

        BuildExportSpec(image, out string exportNamesCsv, out int fnCount, out bool hasDirect);
        int dispatchPtr = image.ImportsCallHelper ? checked((int)BuiltInRuntimeHelpers.DispatchUserHelperWasmPtr) : 0;
        int[] rawSlots = InstantiateSyncJs(image.WasmBytes, exportNamesCsv, image.ImportsMemory, dispatchPtr);
        return UnpackSlots(rawSlots, fnCount, hasDirect, image.DirectAbiKinds, image.WasmBytes.Length);
    }

    public static async ValueTask<WasmInstantiatedModule> InstantiateAsync(CompiledWasmImage image)
    {
        if (!s_ready)
        {
            bool ok = await InitializeAsync().ConfigureAwait(false);
            if (!ok)
                throw new PlatformNotSupportedException(
                    "MicroJit browser-wasm JIT could not initialize WebAssembly.Memory or __indirect_function_table access.");
        }

        BuildExportSpec(image, out string exportNamesCsv, out int fnCount, out bool hasDirect);
        int dispatchPtr = image.ImportsCallHelper ? checked((int)BuiltInRuntimeHelpers.DispatchUserHelperWasmPtr) : 0;
        string rawSlotsCsv = await InstantiateAsyncJs(image.WasmBytes, exportNamesCsv, image.ImportsMemory, dispatchPtr).ConfigureAwait(false);
        int[] rawSlots = ParseSlotsCsv(rawSlotsCsv, hasDirect ? fnCount * 2 : fnCount);
        return UnpackSlots(rawSlots, fnCount, hasDirect, image.DirectAbiKinds, image.WasmBytes.Length);
    }

    public static void ReleaseSlots(int[] slots)
    {
        if (s_ready && slots.Length > 0)
            ReleaseSlotsJs(slots);
    }

    private static int[] ParseSlotsCsv(string csv, int expectedCount)
    {
        var result = new int[expectedCount];
        if (string.IsNullOrEmpty(csv) || expectedCount == 0)
            return result;

        int index = 0;
        int start = 0;
        for (int i = 0; i <= csv.Length && index < expectedCount; i++)
        {
            if (i == csv.Length || csv[i] == ',')
            {
                result[index++] = int.Parse(csv.AsSpan(start, i - start), System.Globalization.CultureInfo.InvariantCulture);
                start = i + 1;
            }
        }
        return result;
    }

    private static void BuildExportSpec(CompiledWasmImage image, out string exportNamesCsv, out int fnCount, out bool hasDirect)
    {
        fnCount = image.StandardExportNames.Length;
        hasDirect = image.DirectF64ExportNames is not null;
        int totalEntries = hasDirect ? fnCount * 2 : fnCount;

        var sb = new StringBuilder(totalEntries * 4);
        for (int i = 0; i < fnCount; i++)
        {
            if (i > 0) sb.Append(',');
            string? std = image.StandardExportNames[i];
            if (std is not null) sb.Append(std);
        }

        if (hasDirect)
        {
            var directNames = image.DirectF64ExportNames!;
            for (int i = 0; i < fnCount; i++)
            {
                sb.Append(',');
                string? dir = directNames[i];
                if (dir is not null) sb.Append(dir);
            }
        }

        exportNamesCsv = sb.ToString();
    }

    private static WasmInstantiatedModule UnpackSlots(
        int[] rawSlots,
        int fnCount,
        bool hasDirect,
        DirectAbiKind[]? directKinds,
        int wasmByteLength)
    {
        var stdPtrs = new nint[fnCount];
        nint[]? directPtrs = hasDirect ? new nint[fnCount] : null;
        var allocated = new List<int>(rawSlots.Length);

        for (int i = 0; i < fnCount; i++)
        {
            int slot = rawSlots[i];
            stdPtrs[i] = slot;
            if (slot > 0) allocated.Add(slot);
        }

        if (hasDirect)
        {
            for (int i = 0; i < fnCount; i++)
            {
                int slot = rawSlots[fnCount + i];
                directPtrs![i] = slot;
                if (slot > 0) allocated.Add(slot);
            }
        }

        return new WasmInstantiatedModule(
            new WasmModuleHandle(allocated.ToArray(), wasmByteLength),
            stdPtrs,
            directPtrs,
            directKinds);
    }

    [JSImport("initBridge", ModuleName)]
    private static partial bool InitBridgeJs();

    [JSImport("instantiateSync", ModuleName)]
    private static partial int[] InstantiateSyncJs(
        byte[] wasmBytes,
        string exportNamesCsv,
        bool needsMemory,
        int dispatchHelperFnIdx);

    [JSImport("instantiateAsync", ModuleName)]
    private static partial Task<string> InstantiateAsyncJs(
        byte[] wasmBytes,
        string exportNamesCsv,
        bool needsMemory,
        int dispatchHelperFnIdx);

    [JSImport("releaseSlots", ModuleName)]
    private static partial void ReleaseSlotsJs(int[] slots);
}
#endif
