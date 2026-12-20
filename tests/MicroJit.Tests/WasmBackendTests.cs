using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using MicroJit.Backends.Wasm;
using MicroJit.Expressions;
using MicroJit.Ir;
using MicroJit.Runtime;
using Xunit;

namespace MicroJit.Tests;

/// <summary>
/// Persistent Node.js (V8 WebAssembly) test worker executing MicroJit-emitted .wasm modules
/// against real WebAssembly.Memory with exact wasm32 NativeExecContext / descriptor layouts.
/// </summary>
public sealed class WasmNodeFixture : IDisposable
{
    private const string WorkerScript = """
        const readline = require('readline');

        const f64View = new Float64Array(1);
        const i64View = new BigInt64Array(f64View.buffer);
        function f64ToBits(v) {
            f64View[0] = v;
            return i64View[0];
        }
        function bitsToF64(b) {
            i64View[0] = BigInt(b);
            return f64View[0];
        }

        const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
        rl.on('line', (line) => {
            if (!line.trim()) return;
            try {
                const req = JSON.parse(line);
                const wasmBytes = Buffer.from(req.wasmBase64, 'base64');
                const mod = new WebAssembly.Module(wasmBytes);
                const mem = new WebAssembly.Memory({ initial: 16 });
                const u8 = new Uint8Array(mem.buffer);
                const dv = new DataView(mem.buffer);

                const helperCalls = [];
                const helperBehavior = req.helperBehavior || 'sum';

                const imports = {
                    env: {
                        memory: mem,
                        call_helper: (ctxPtr, helperId, argCount, a0, a1, a2, a3) => {
                            const args = [a0, a1, a2, a3].slice(0, argCount);
                            helperCalls.push({ helperId, args: args.map(x => x.toString()) });
                            if (helperBehavior === 'throw') {
                                dv.setInt32(ctxPtr + 8, 10, true); // TrapKind.HostException
                                return 0n;
                            }
                            if (helperBehavior === 'mul_add') {
                                return BigInt.asIntN(64, (a0 * a1) + a2 + BigInt(helperId));
                            }
                            if (helperBehavior === 'f64_scale') {
                                const d0 = bitsToF64(a0);
                                const d1 = bitsToF64(a1);
                                return f64ToBits(d0 * d1 + 1.5);
                            }
                            let sum = 0n;
                            for (const v of args) sum = BigInt.asIntN(64, sum + v);
                            return sum;
                        },
                    },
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
                    },
                };

                const inst = new WebAssembly.Instance(mod, imports);
                const expFn = inst.exports[req.exportName];
                if (typeof expFn !== 'function') {
                    throw new Error(`Export '${req.exportName}' not found (exports: ${Object.keys(inst.exports).join(',')})`);
                }

                const args = (req.args || ['0', '0', '0', '0']).map(s => BigInt(s));
                while (args.length < 4) args.push(0n);

                if (req.isDirectF64) {
                    const res = expFn(bitsToF64(args[0]), bitsToF64(args[1]), bitsToF64(args[2]), bitsToF64(args[3]));
                    process.stdout.write(JSON.stringify({
                        ok: true,
                        resultBits: f64ToBits(res).toString(),
                        trapCode: 0,
                        outBuffers: [],
                        helperCalls,
                    }) + '\n');
                    return;
                }

                // Lay out wasm32 NativeExecContext + NativeBufferDescriptor[] + NativeDataDescriptor[] + payloads
                let cursor = 16;
                const ctxPtr = cursor;
                cursor += 64; // 52 bytes rounded up to 64

                const buffers = req.buffers || [];
                const bufDescPtr = buffers.length > 0 ? cursor : 0;
                cursor += ((buffers.length * 12 + 15) & ~15);
                const bufPtrs = [];
                for (let i = 0; i < buffers.length; i++) {
                    const raw = Buffer.from(buffers[i].base64, 'base64');
                    const ptr = cursor;
                    u8.set(raw, ptr);
                    cursor += ((Math.max(1, raw.length) + 15) & ~15);
                    bufPtrs.push({ ptr, len: raw.length, writable: !!buffers[i].writable });
                    dv.setUint32(bufDescPtr + i * 12 + 0, ptr, true);
                    dv.setInt32(bufDescPtr + i * 12 + 4, raw.length, true);
                    dv.setUint32(bufDescPtr + i * 12 + 8, buffers[i].writable ? 3 : 1, true);
                }

                const dataBlobs = req.constData || [];
                const dataDescPtr = dataBlobs.length > 0 ? cursor : 0;
                cursor += ((dataBlobs.length * 12 + 15) & ~15);
                for (let i = 0; i < dataBlobs.length; i++) {
                    const raw = Buffer.from(dataBlobs[i], 'base64');
                    const ptr = cursor;
                    u8.set(raw, ptr);
                    cursor += ((Math.max(1, raw.length) + 15) & ~15);
                    dv.setUint32(dataDescPtr + i * 12 + 0, ptr, true);
                    dv.setInt32(dataDescPtr + i * 12 + 4, raw.length, true);
                    dv.setInt32(dataDescPtr + i * 12 + 8, 0, true);
                }

                // NativeExecContext wasm32 offsets:
                // Fuel=0(i64), TrapCode=8(i32), RecursionDepth=12(i32), MaxRecursionDepth=16(i32),
                // BufferCount=20(i32), Buffers=24(u32), DataCount=28(i32), HelperCount=32(i32), Data=36(u32)
                dv.setBigInt64(ctxPtr + 0, BigInt(req.fuel ?? 1000000), true);
                dv.setInt32(ctxPtr + 8, 0, true);
                dv.setInt32(ctxPtr + 12, 0, true);
                dv.setInt32(ctxPtr + 16, req.maxRecursionDepth ?? 256, true);
                dv.setInt32(ctxPtr + 20, buffers.length, true);
                dv.setUint32(ctxPtr + 24, bufDescPtr, true);
                dv.setInt32(ctxPtr + 28, dataBlobs.length, true);
                dv.setInt32(ctxPtr + 32, req.helperCount ?? 0, true);
                dv.setUint32(ctxPtr + 36, dataDescPtr, true);

                const result = expFn(ctxPtr, args[0], args[1], args[2], args[3]);
                const trapCode = dv.getInt32(ctxPtr + 8, true);
                const outBuffers = bufPtrs.map(b => Buffer.from(u8.subarray(b.ptr, b.ptr + b.len)).toString('base64'));

                process.stdout.write(JSON.stringify({
                    ok: true,
                    resultBits: BigInt.asIntN(64, result).toString(),
                    trapCode,
                    outBuffers,
                    helperCalls,
                }) + '\n');
            } catch (err) {
                process.stdout.write(JSON.stringify({
                    ok: false,
                    error: err && err.stack ? err.stack : String(err),
                }) + '\n');
            }
        });
        """;

    private readonly object _gate = new();
    private Process? _process;
    private string? _scriptPath;

    public bool IsAvailable { get; }

    public WasmNodeFixture()
    {
        try
        {
            _scriptPath = Path.Combine(Path.GetTempPath(), $"microjit_wasm_test_worker_{Guid.NewGuid():N}.cjs");
            File.WriteAllText(_scriptPath, WorkerScript, Encoding.UTF8);

            var psi = new ProcessStartInfo("node", $"\"{_scriptPath}\"")
            {
                RedirectStandardInput = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true,
            };

            _process = Process.Start(psi);
            IsAvailable = _process is not null && !_process.HasExited;
        }
        catch
        {
            IsAvailable = false;
        }
    }

    internal WasmExecResult Execute(
        IrModule ir,
        int funcIndex = 0,
        long arg0 = 0,
        long arg1 = 0,
        long arg2 = 0,
        long arg3 = 0,
        (byte[] Data, bool Writable)[]? buffers = null,
        long fuel = 1_000_000,
        int maxRecursionDepth = 256,
        int helperCount = 0,
        string helperBehavior = "sum",
        bool preferDirectF64 = true)
    {
        Assert.True(IsAvailable, "Node.js is required to execute WebAssembly parity tests.");

        var image = WasmBaselineCompiler.CompileModule(ir);
        bool useDirect = preferDirectF64
            && image.DirectF64ExportNames is not null
            && image.DirectF64ExportNames[funcIndex] is not null;
        string exportName = useDirect
            ? image.DirectF64ExportNames![funcIndex]!
            : image.StandardExportNames[funcIndex]!;

        var payload = new
        {
            wasmBase64 = Convert.ToBase64String(image.WasmBytes),
            exportName,
            isDirectF64 = useDirect,
            args = new[]
            {
                arg0.ToString(CultureInfo.InvariantCulture),
                arg1.ToString(CultureInfo.InvariantCulture),
                arg2.ToString(CultureInfo.InvariantCulture),
                arg3.ToString(CultureInfo.InvariantCulture),
            },
            buffers = (buffers ?? []).Select(b => new
            {
                base64 = Convert.ToBase64String(b.Data),
                writable = b.Writable,
            }).ToArray(),
            constData = ir.ConstData.Select(Convert.ToBase64String).ToArray(),
            fuel,
            maxRecursionDepth,
            helperCount = helperCount > 0 ? helperCount : ir.ExpectedHelpers.Length,
            helperBehavior,
        };

        string requestJson = JsonSerializer.Serialize(payload);
        string? responseLine;
        lock (_gate)
        {
            _process!.StandardInput.WriteLine(requestJson);
            _process.StandardInput.Flush();
            responseLine = _process.StandardOutput.ReadLine();
        }

        Assert.False(string.IsNullOrEmpty(responseLine), "Node.js WebAssembly worker closed unexpectedly.");

        using var doc = JsonDocument.Parse(responseLine!);
        var root = doc.RootElement;
        if (!root.GetProperty("ok").GetBoolean())
        {
            Assert.Fail($"WebAssembly execution failed in V8: {root.GetProperty("error").GetString()}");
        }

        long resultBits = long.Parse(root.GetProperty("resultBits").GetString()!, CultureInfo.InvariantCulture);
        var trap = (TrapKind)root.GetProperty("trapCode").GetInt32();
        byte[][] outBuffers = root.GetProperty("outBuffers").EnumerateArray()
            .Select(e => Convert.FromBase64String(e.GetString()!))
            .ToArray();
        int helperCallCount = root.GetProperty("helperCalls").GetArrayLength();

        return new WasmExecResult(resultBits, trap, outBuffers, helperCallCount, useDirect, image);
    }

    public void Dispose()
    {
        try
        {
            if (_process is not null)
            {
                if (!_process.HasExited)
                {
                    _process.StandardInput.Close();
                    if (!_process.WaitForExit(1000))
                        _process.Kill(entireProcessTree: true);
                }
                _process.Dispose();
            }
        }
        catch { }

        try
        {
            if (_scriptPath is not null && File.Exists(_scriptPath))
                File.Delete(_scriptPath);
        }
        catch { }
    }
}

internal sealed record WasmExecResult(
    long ResultBits,
    TrapKind Trap,
    byte[][] OutBuffers,
    int HelperCallCount,
    bool UsedDirectF64,
    CompiledWasmImage Image);

public sealed class WasmBackendTests : IClassFixture<WasmNodeFixture>
{
    private readonly WasmNodeFixture _node;

    public WasmBackendTests(WasmNodeFixture node)
    {
        _node = node;
    }

    private static void AssertCloseOrBitEqual(double expected, double actual, double relTol = 1e-12)
    {
        if (double.IsNaN(expected))
        {
            Assert.True(double.IsNaN(actual), $"Expected NaN, got {actual}");
            return;
        }
        if (double.IsInfinity(expected) || expected == 0.0)
        {
            Assert.Equal(expected, actual);
            return;
        }
        double diff = Math.Abs(expected - actual);
        double scale = Math.Max(1.0, Math.Abs(expected));
        Assert.True(diff <= relTol * scale, $"Expected {expected:G17}, got {actual:G17} (diff={diff:G6})");
    }

    // =========================================================================
    // 1. Public API & Binary Validation Tests (always run, no Node required)
    // =========================================================================

    [Fact]
    public async Task PublicWasmApis_BehaveCorrectlyOnNonBrowserHosts()
    {
        Assert.False(JitCompiler.IsBrowserWasmJitReady);
        Assert.False(await JitCompiler.InitializeBrowserWasmAsync());

        var mb = new IrModuleBuilder();
        var fn = mb.DefineFunction("add", IrType.I32, IrType.I32, IrType.I32);
        fn.Return(fn.Add(fn.ArgI32(0), fn.ArgI32(1)));
        var ir = mb.Build();

        byte[] wasm = JitCompiler.EmitWasmModule(ir);
        Assert.True(wasm.Length >= 8);
        Assert.Equal([0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00], wasm[..8]);

        // CompileAsync completes synchronously on desktop/server hosts
        ValueTask<CompiledModule> task = JitCompiler.CompileAsync(ir);
        Assert.True(task.IsCompletedSuccessfully);
        using var compiled = await task;
        Assert.Equal(42, compiled.GetFunction("add").InvokeI32(19, 23));
    }

    // =========================================================================
    // 2. Direct-F64 Pure Math & Edge Cases (V8 vs IrInterpreter)
    // =========================================================================

    [Fact]
    public void Wasm_DirectF64_PureMath_SkipsMemoryImportAndMatchesInterpreter()
    {
        var mb = new IrModuleBuilder();
        var fn = mb.DefineFunction("poly", IrType.F64, IrType.F64, IrType.F64, IrType.F64, IrType.F64);
        var x = fn.ArgF64(0);
        var a = fn.ArgF64(1);
        var b = fn.ArgF64(2);
        var c = fn.ArgF64(3);
        var term = fn.Add(fn.Mul(a, fn.Mul(x, x)), fn.Add(fn.Mul(b, x), c));
        var res = fn.Sub(fn.Add(fn.Sqrt(fn.Abs(term)), fn.Floor(x)), fn.Ceil(fn.Neg(a)));
        fn.Return(res);
        var ir = mb.Build();

        using var interp = JitCompiler.Compile(ir, backend: JitBackendKind.Interpreter);
        var interpFn = interp.GetFunction("poly");

        double[][] inputs =
        [
            [2.5, 1.25, -3.5, 10.0],
            [-4.75, 0.0, 2.0, 1.0],
            [0.0, -0.0, 0.0, 0.0],
            [1e6, 0.5, -0.25, 42.125],
            [double.NaN, 1.0, 2.0, 3.0],
        ];

        foreach (var args in inputs)
        {
            double expected = interpFn.InvokeF64(args[0], args[1], args[2], args[3]);
            var wasmRes = _node.Execute(
                ir,
                arg0: BitConverter.DoubleToInt64Bits(args[0]),
                arg1: BitConverter.DoubleToInt64Bits(args[1]),
                arg2: BitConverter.DoubleToInt64Bits(args[2]),
                arg3: BitConverter.DoubleToInt64Bits(args[3]));

            Assert.True(wasmRes.UsedDirectF64);
            Assert.False(wasmRes.Image.ImportsMemory);
            Assert.False(wasmRes.Image.ImportsCallHelper);
            Assert.Equal(TrapKind.None, wasmRes.Trap);
            AssertCloseOrBitEqual(expected, BitConverter.Int64BitsToDouble(wasmRes.ResultBits));
        }
    }

    [Fact]
    public void Wasm_MinMaxF64_MatchesX64AndInterpreterNaNSemantics()
    {
        var mb = new IrModuleBuilder();
        var fMin = mb.DefineFunction("fmin", IrType.F64, IrType.F64, IrType.F64);
        fMin.Return(fMin.Min(fMin.ArgF64(0), fMin.ArgF64(1)));
        var fMax = mb.DefineFunction("fmax", IrType.F64, IrType.F64, IrType.F64);
        fMax.Return(fMax.Max(fMax.ArgF64(0), fMax.ArgF64(1)));
        var ir = mb.Build();

        using var interp = JitCompiler.Compile(ir, backend: JitBackendKind.Interpreter);

        (double A, double B)[] pairs =
        [
            (3.5, 7.25),
            (7.25, 3.5),
            (-2.0, 2.0),
            (double.NaN, 5.0),
            (5.0, double.NaN),
            (double.PositiveInfinity, 1.0),
            (double.NegativeInfinity, -1.0),
        ];

        foreach (var (a, b) in pairs)
        {
            long ba = BitConverter.DoubleToInt64Bits(a);
            long bb = BitConverter.DoubleToInt64Bits(b);

            double expMin = interp.GetFunction("fmin").InvokeF64(a, b);
            var actMin = _node.Execute(ir, funcIndex: 0, arg0: ba, arg1: bb);
            AssertCloseOrBitEqual(expMin, BitConverter.Int64BitsToDouble(actMin.ResultBits), 0.0);

            double expMax = interp.GetFunction("fmax").InvokeF64(a, b);
            var actMax = _node.Execute(ir, funcIndex: 1, arg0: ba, arg1: bb);
            AssertCloseOrBitEqual(expMax, BitConverter.Int64BitsToDouble(actMax.ResultBits), 0.0);
        }
    }

    // =========================================================================
    // 3. All 15 Transcendentals (JS Math.* Imports in V8 vs IrInterpreter)
    // =========================================================================

    [Fact]
    public void Wasm_All15Transcendentals_MatchInterpreterInV8()
    {
        (string Name, Func<IrFunctionBuilder, ValF64, ValF64> Emit, double[] Inputs)[] unary =
        [
            ("sin",   (f, x) => f.Sin(x),   [0.0, 0.5, -1.25, Math.PI / 2, double.NaN]),
            ("cos",   (f, x) => f.Cos(x),   [0.0, 0.5, -1.25, Math.PI, double.NaN]),
            ("tan",   (f, x) => f.Tan(x),   [0.0, 0.25, -0.75, 1.0]),
            ("asin",  (f, x) => f.Asin(x),  [0.0, 0.5, -0.5, 1.0, 2.0]),
            ("acos",  (f, x) => f.Acos(x),  [0.0, 0.5, -0.5, 1.0, -2.0]),
            ("atan",  (f, x) => f.Atan(x),  [0.0, 1.0, -1.0, 100.0, double.PositiveInfinity]),
            ("sinh",  (f, x) => f.Sinh(x),  [0.0, 1.0, -1.0, 3.5]),
            ("cosh",  (f, x) => f.Cosh(x),  [0.0, 1.0, -1.0, 3.5]),
            ("tanh",  (f, x) => f.Tanh(x),  [0.0, 1.0, -1.0, 50.0]),
            ("exp",   (f, x) => f.Exp(x),   [0.0, 1.0, -1.0, 5.0, double.NegativeInfinity]),
            ("log",   (f, x) => f.Log(x),   [1.0, Math.E, 10.0, 0.0, -1.0]),
            ("log10", (f, x) => f.Log10(x), [1.0, 10.0, 1000.0, 0.01]),
            ("log2",  (f, x) => f.Log2(x),  [1.0, 2.0, 8.0, 0.25]),
        ];

        foreach (var (name, emit, inputs) in unary)
        {
            var mb = new IrModuleBuilder();
            var fn = mb.DefineFunction(name, IrType.F64, IrType.F64);
            fn.Return(emit(fn, fn.ArgF64(0)));
            var ir = mb.Build();

            using var interp = JitCompiler.Compile(ir, backend: JitBackendKind.Interpreter);
            var interpFn = interp.GetFunction(name);

            foreach (double x in inputs)
            {
                double expected = interpFn.InvokeF64(x);
                var wasmRes = _node.Execute(ir, arg0: BitConverter.DoubleToInt64Bits(x));
                Assert.True(wasmRes.UsedDirectF64, $"{name} should use Direct-F64 ABI on Wasm");
                AssertCloseOrBitEqual(expected, BitConverter.Int64BitsToDouble(wasmRes.ResultBits));
            }
        }

        // Binary transcendentals: Pow & Atan2
        {
            var mb = new IrModuleBuilder();
            var fPow = mb.DefineFunction("pow", IrType.F64, IrType.F64, IrType.F64);
            fPow.Return(fPow.Pow(fPow.ArgF64(0), fPow.ArgF64(1)));
            var fAtan2 = mb.DefineFunction("atan2", IrType.F64, IrType.F64, IrType.F64);
            fAtan2.Return(fAtan2.Atan2(fAtan2.ArgF64(0), fAtan2.ArgF64(1)));
            var ir = mb.Build();

            using var interp = JitCompiler.Compile(ir, backend: JitBackendKind.Interpreter);
            (double X, double Y)[] pairs = [(2.0, 10.0), (9.0, 0.5), (-3.0, 3.0), (1.0, -1.0), (-1.0, -1.0)];
            foreach (var (x, y) in pairs)
            {
                long bx = BitConverter.DoubleToInt64Bits(x);
                long by = BitConverter.DoubleToInt64Bits(y);

                AssertCloseOrBitEqual(
                    interp.GetFunction("pow").InvokeF64(x, y),
                    BitConverter.Int64BitsToDouble(_node.Execute(ir, funcIndex: 0, arg0: bx, arg1: by).ResultBits));

                AssertCloseOrBitEqual(
                    interp.GetFunction("atan2").InvokeF64(x, y),
                    BitConverter.Int64BitsToDouble(_node.Execute(ir, funcIndex: 1, arg0: bx, arg1: by).ResultBits));
            }
        }
    }

    // =========================================================================
    // 4. I32/I64 ALU, Shifts, Comparisons, Conversions & Division Traps
    // =========================================================================

    [Fact]
    public void Wasm_IntAluAndConversions_MatchInterpreter()
    {
        var mb = new IrModuleBuilder();
        var fn = mb.DefineFunction("alu", IrType.I64, IrType.I32, IrType.I32, IrType.I64, IrType.F64);
        var a = fn.ArgI32(0);
        var b = fn.ArgI32(1);
        var c = fn.ArgI64(2);
        var d = fn.ArgF64(3);

        var s32 = fn.Add(fn.Sub(fn.Mul(a, b), fn.And(a, b)), fn.Xor(fn.Or(a, b), fn.Neg(a)));
        var sh32 = fn.Add(fn.Shl(s32, fn.ConstI32(3)), fn.Add(fn.ShrS(s32, fn.ConstI32(2)), fn.ShrU(s32, fn.ConstI32(1))));
        var cmp32 = fn.Add(
            fn.Add(fn.Eq(a, b), fn.Ne(a, b)),
            fn.Add(fn.Add(fn.LtS(a, b), fn.LeS(a, b)), fn.Add(fn.GtS(a, b), fn.GeS(a, b))));
        var ucmp32 = fn.Add(fn.LtU(a, b), fn.GtU(a, b));

        var v64 = fn.Add(fn.ToI64(fn.Add(sh32, fn.Add(cmp32, ucmp32))), fn.ToI64Unsigned(a));
        var v64b = fn.Xor(fn.Add(fn.Mul(c, fn.ConstI64(7)), fn.ShrU(c, fn.ConstI64(5))), fn.ShrS(c, fn.ConstI64(3)));
        var fromF64 = fn.Add(fn.ToI64(fn.ToI32(d)), fn.ToI64(fn.Add(fn.ToF64(a), fn.ToF64(c))));
        var bits = fn.BitCastToI64(fn.BitCastToF64(v64b));
        fn.Return(fn.Add(fn.Add(v64, fromF64), bits));
        var ir = mb.Build();

        using var interp = JitCompiler.Compile(ir, backend: JitBackendKind.Interpreter);
        var interpFn = interp.GetFunction("alu");

        (int A, int B, long C, double D)[] cases =
        [
            (17, -5, 1234567890123L, 42.75),
            (-1, 1, -9999999999L, -123.5),
            (0, 0, 0L, 0.0),
            (int.MaxValue, -100, 1L << 40, 1e20), // tests saturating F64ToI32
            (10, 20, -42L, double.NaN),           // tests saturating F64ToI32/F64ToI64 on NaN
        ];

        foreach (var (aVal, bVal, cVal, dVal) in cases)
        {
            long expected = interpFn.InvokeI64(aVal, bVal, cVal, BitConverter.DoubleToInt64Bits(dVal));
            var actual = _node.Execute(ir, arg0: aVal, arg1: bVal, arg2: cVal, arg3: BitConverter.DoubleToInt64Bits(dVal));
            Assert.Equal(TrapKind.None, actual.Trap);
            Assert.Equal(expected, actual.ResultBits);
        }
    }

    [Fact]
    public void Wasm_DivisionAndRemainder_MatchNormalAndTrapSemantics()
    {
        var mb = new IrModuleBuilder();
        var fDiv32 = mb.DefineFunction("div32", IrType.I32, IrType.I32, IrType.I32);
        fDiv32.Return(fDiv32.DivS(fDiv32.ArgI32(0), fDiv32.ArgI32(1)));
        var fRem32 = mb.DefineFunction("rem32", IrType.I32, IrType.I32, IrType.I32);
        fRem32.Return(fRem32.RemS(fRem32.ArgI32(0), fRem32.ArgI32(1)));
        var fDiv64 = mb.DefineFunction("div64", IrType.I64, IrType.I64, IrType.I64);
        fDiv64.Return(fDiv64.DivS(fDiv64.ArgI64(0), fDiv64.ArgI64(1)));
        var fRem64 = mb.DefineFunction("rem64", IrType.I64, IrType.I64, IrType.I64);
        fRem64.Return(fRem64.RemS(fRem64.ArgI64(0), fRem64.ArgI64(1)));
        var ir = mb.Build();

        // Normal results
        Assert.Equal(-3, (int)_node.Execute(ir, 0, -10, 3).ResultBits);
        Assert.Equal(-1, (int)_node.Execute(ir, 1, -10, 3).ResultBits);
        Assert.Equal(-333333333333L, _node.Execute(ir, 2, -1_000_000_000_000L, 3).ResultBits);
        Assert.Equal(-1L, _node.Execute(ir, 3, -1_000_000_000_000L, 3).ResultBits);

        // DivideByZero traps
        Assert.Equal(TrapKind.DivideByZero, _node.Execute(ir, 0, 10, 0).Trap);
        Assert.Equal(TrapKind.DivideByZero, _node.Execute(ir, 1, 10, 0).Trap);
        Assert.Equal(TrapKind.DivideByZero, _node.Execute(ir, 2, 10, 0).Trap);
        Assert.Equal(TrapKind.DivideByZero, _node.Execute(ir, 3, 10, 0).Trap);

        // IntegerOverflow traps (MinValue / -1 and MinValue % -1)
        Assert.Equal(TrapKind.IntegerOverflow, _node.Execute(ir, 0, int.MinValue, -1).Trap);
        Assert.Equal(TrapKind.IntegerOverflow, _node.Execute(ir, 1, int.MinValue, -1).Trap);
        Assert.Equal(TrapKind.IntegerOverflow, _node.Execute(ir, 2, long.MinValue, -1).Trap);
        Assert.Equal(TrapKind.IntegerOverflow, _node.Execute(ir, 3, long.MinValue, -1).Trap);
    }

    // =========================================================================
    // 5. Control Flow: Forward DAG, Loops, Fuel, Switch (Forward & Backward), CallLocal Recursion
    // =========================================================================

    [Fact]
    public void Wasm_ControlFlow_ForwardDag_Loops_Fuel_Switch_AndRecursion()
    {
        // (a) Forward-only DAG with Switch
        {
            var mb = new IrModuleBuilder();
            var fn = mb.DefineFunction("classify", IrType.I32, IrType.I32);
            var x = fn.ArgI32(0);
            var outLocal = fn.DeclareLocalI32();
            fn.StoreLocal(outLocal, fn.ConstI32(-1));

            var l0 = fn.DefineLabel();
            var l1 = fn.DefineLabel();
            var l2 = fn.DefineLabel();
            var lDef = fn.DefineLabel();
            var lEnd = fn.DefineLabel();

            fn.Switch(x, lDef, l0, l1, l2);
            fn.MarkLabel(l0); fn.StoreLocal(outLocal, fn.ConstI32(100)); fn.Jump(lEnd);
            fn.MarkLabel(l1); fn.StoreLocal(outLocal, fn.ConstI32(200)); fn.Jump(lEnd);
            fn.MarkLabel(l2); fn.StoreLocal(outLocal, fn.ConstI32(300)); fn.Jump(lEnd);
            fn.MarkLabel(lDef); fn.StoreLocal(outLocal, fn.Add(x, fn.ConstI32(1000))); fn.Jump(lEnd);
            fn.MarkLabel(lEnd);
            fn.Return(fn.LoadLocal(outLocal));

            var ir = mb.Build();
            Assert.Equal(100, (int)_node.Execute(ir, 0, 0).ResultBits);
            Assert.Equal(200, (int)_node.Execute(ir, 0, 1).ResultBits);
            Assert.Equal(300, (int)_node.Execute(ir, 0, 2).ResultBits);
            Assert.Equal(1007, (int)_node.Execute(ir, 0, 7).ResultBits);
            Assert.Equal(995, (int)_node.Execute(ir, 0, -5).ResultBits);
        }

        // (b) Backward loop with While + FuelExhausted trap
        {
            var mb = new IrModuleBuilder();
            var fn = mb.DefineFunction("sum_to_n", IrType.I64, IrType.I32);
            var n = fn.ArgI32(0);
            var i = fn.DeclareLocalI32();
            var acc = fn.DeclareLocalI64();
            fn.StoreLocal(i, fn.ConstI32(0));
            fn.StoreLocal(acc, fn.ConstI64(0));

            fn.While(
                () => fn.LtS(fn.LoadLocal(i), n),
                () =>
                {
                    fn.StoreLocal(acc, fn.Add(fn.LoadLocal(acc), fn.ToI64(fn.LoadLocal(i))));
                    fn.StoreLocal(i, fn.Add(fn.LoadLocal(i), fn.ConstI32(1)));
                });
            fn.Return(fn.LoadLocal(acc));
            var ir = mb.Build();

            Assert.Equal(4950L, _node.Execute(ir, 0, 100, fuel: 1000).ResultBits);
            Assert.Equal(TrapKind.FuelExhausted, _node.Execute(ir, 0, 100, fuel: 10).Trap);
        }

        // (c) State machine with backward Switch edge!
        {
            var mb = new IrModuleBuilder();
            var fn = mb.DefineFunction("fsm", IrType.I32, IrType.I32);
            var state = fn.DeclareLocalI32();
            var acc = fn.DeclareLocalI32();
            fn.StoreLocal(state, fn.ConstI32(0));
            fn.StoreLocal(acc, fn.ArgI32(0));

            var lState0 = fn.DefineLabel();
            var lState1 = fn.DefineLabel();
            var lDispatch = fn.DefineLabel();
            var lDone = fn.DefineLabel();

            fn.Jump(lDispatch);
            fn.MarkLabel(lState0);
            fn.StoreLocal(acc, fn.Add(fn.LoadLocal(acc), fn.ConstI32(10)));
            fn.StoreLocal(state, fn.ConstI32(1));
            fn.Jump(lDispatch);

            fn.MarkLabel(lState1);
            fn.StoreLocal(acc, fn.Mul(fn.LoadLocal(acc), fn.ConstI32(2)));
            fn.StoreLocal(state, fn.ConstI32(2));
            fn.Jump(lDispatch);

            fn.MarkLabel(lDispatch);
            fn.CheckFuel(1);
            fn.Switch(fn.LoadLocal(state), lDone, lState0, lState1);

            fn.MarkLabel(lDone);
            fn.Return(fn.LoadLocal(acc));

            var ir = mb.Build();
            // (5 + 10) * 2 = 30
            Assert.Equal(30, (int)_node.Execute(ir, 0, 5).ResultBits);
        }

        // (d) Recursive CallLocal (Fibonacci) + StackOverflow trap
        {
            var mb = new IrModuleBuilder();
            var fFib = mb.DefineFunction("fib", IrType.I64, IrType.I32);
            var n = fFib.ArgI32(0);
            var lBase = fFib.DefineLabel();
            fFib.BranchIfTrue(fFib.LeS(n, fFib.ConstI32(1)), lBase);
            var a = fFib.CallLocalI64(fFib.FuncId, fFib.Sub(n, fFib.ConstI32(1)).AsValue());
            var b = fFib.CallLocalI64(fFib.FuncId, fFib.Sub(n, fFib.ConstI32(2)).AsValue());
            fFib.Return(fFib.Add(a, b));
            fFib.MarkLabel(lBase);
            fFib.Return(fFib.ToI64(n));

            var ir = mb.Build();
            Assert.Equal(55L, _node.Execute(ir, 0, 10, maxRecursionDepth: 32).ResultBits);
            Assert.Equal(TrapKind.StackOverflow, _node.Execute(ir, 0, 20, maxRecursionDepth: 5).Trap);
        }
    }

    // =========================================================================
    // 6. Buffers, Windows, ConstData, CopyDataToBuf & All Scan Intrinsics
    // =========================================================================

    [Fact]
    public void Wasm_Buffers_Windows_ConstData_AndCopyDataToBuf_MatchInterpreter()
    {
        var mb = new IrModuleBuilder();
        byte[] staticPayload = Encoding.UTF8.GetBytes("Hello, WebAssembly 2.0 bulk memory.copy from MicroJit!");
        var dataId = mb.AddConstData(staticPayload);

        var fn = mb.DefineFunction("rw_and_copy", IrType.I32, IrType.I32);
        var buf0 = new BufferId(0);
        var copyLen = fn.ArgI32(0);

        // Copy staticPayload[0..copyLen] into buf0[16..]
        fn.CopyDataToBuf(buf0, fn.ConstI32(16), dataId, fn.ConstI32(0), copyLen);

        // Test unaligned WindowStore / WindowLoad across U8, U16, I32, I64
        var win = fn.CheckBufWindow(buf0, fn.ConstI32(0), 16, writable: true);
        fn.WindowStoreU8(win, 0, fn.ConstI32(0xAB));
        fn.WindowStoreU16(win, 1, fn.ConstI32(0x1234));
        fn.WindowStoreI32(win, 3, fn.ConstI32(0x11223344));
        fn.WindowStoreI64(win, 7, fn.ConstI64(0x0102030405060708L));

        var check = fn.Add(
            fn.Add(fn.WindowLoadU8(win, 0), fn.WindowLoadU16(win, 1)),
            fn.Add(fn.WindowLoadI32(win, 3), fn.ToI32(fn.WindowLoadI64(win, 7))));

        // Also check MatchBytes on the copied range + DataLen + BufLen
        var matched = fn.MatchBytes(buf0, fn.ConstI32(16), dataId, fn.ConstI32(0), copyLen);
        fn.Return(fn.Add(fn.Add(check, matched), fn.Add(fn.DataLen(dataId), fn.BufLen(buf0))));

        var ir = mb.Build();

        using var interp = JitCompiler.Compile(ir, backend: JitBackendKind.Interpreter);
        var interpBuf = new byte[128];
        int expected = (int)interp.GetFunction("rw_and_copy").InvokeWithBytes(interpBuf, staticPayload.Length);

        var wasmRes = _node.Execute(
            ir,
            arg0: staticPayload.Length,
            buffers: [(new byte[128], true)]);

        Assert.Equal(TrapKind.None, wasmRes.Trap);
        Assert.Equal(expected, (int)wasmRes.ResultBits);
        Assert.Equal(interpBuf, wasmRes.OutBuffers[0]);

        // Verify read-only buffer trap & out-of-bounds traps
        Assert.Equal(TrapKind.ReadOnlyBuffer, _node.Execute(ir, arg0: 10, buffers: [(new byte[128], false)]).Trap);
        Assert.Equal(TrapKind.BufferOutOfBounds, _node.Execute(ir, arg0: 10, buffers: [(new byte[20], true)]).Trap);
        Assert.Equal(TrapKind.DataOutOfBounds, _node.Execute(ir, arg0: staticPayload.Length + 1, buffers: [(new byte[128], true)]).Trap);
        Assert.Equal(TrapKind.InvalidBufferId, _node.Execute(ir, arg0: 10, buffers: []).Trap);
    }

    [Fact]
    public void Wasm_AllScanIntrinsics_MatchInterpreter()
    {
        var mb = new IrModuleBuilder();
        // ASCII bitmap marking digits '0'..'9'
        var bitmap = new byte[32];
        for (int c = '0'; c <= '9'; c++)
            bitmap[c >> 3] |= (byte)(1 << (c & 7));
        var bmpId = mb.AddConstData(bitmap);

        var fFindChar = mb.DefineFunction("find_char", IrType.I32, IrType.I32, IrType.I32);
        fFindChar.Return(fFindChar.FindCharU16(new BufferId(0), fFindChar.ArgI32(0), fFindChar.ArgI32(1)));

        var fFindRange = mb.DefineFunction("find_range", IrType.I32, IrType.I32);
        fFindRange.Return(fFindRange.FindCharRangeU16(new BufferId(0), fFindRange.ArgI32(0), fFindRange.ConstI32('0'), fFindRange.ConstI32('9')));

        var fSkipRange = mb.DefineFunction("skip_range", IrType.I32, IrType.I32);
        fSkipRange.Return(fSkipRange.SkipCharRangeU16(new BufferId(0), fSkipRange.ArgI32(0), fSkipRange.ConstI32('a'), fSkipRange.ConstI32('z')));

        var fFindBmp = mb.DefineFunction("find_bmp", IrType.I32, IrType.I32);
        fFindBmp.Return(fFindBmp.FindCharBitmapU16(new BufferId(0), fFindBmp.ArgI32(0), bmpId));

        var fSkipBmp = mb.DefineFunction("skip_bmp", IrType.I32, IrType.I32);
        fSkipBmp.Return(fSkipBmp.SkipCharBitmapU16(new BufferId(0), fSkipBmp.ArgI32(0), bmpId));

        var fFindByte = mb.DefineFunction("find_byte", IrType.I32, IrType.I32, IrType.I32);
        fFindByte.Return(fFindByte.FindByteU8(new BufferId(0), fFindByte.ArgI32(0), fFindByte.ArgI32(1)));

        var ir = mb.Build();
        byte[] u16Bytes = Encoding.Unicode.GetBytes("abcdef12345xyz");
        byte[] u8Bytes = Encoding.UTF8.GetBytes("hello:world");

        Assert.Equal(6, (int)_node.Execute(ir, 0, arg0: 0, arg1: '1', buffers: [(u16Bytes, false)]).ResultBits);
        Assert.Equal(-1, (int)_node.Execute(ir, 0, arg0: 0, arg1: 'Z', buffers: [(u16Bytes, false)]).ResultBits);
        Assert.Equal(6, (int)_node.Execute(ir, 1, arg0: 0, buffers: [(u16Bytes, false)]).ResultBits);
        Assert.Equal(6, (int)_node.Execute(ir, 2, arg0: 0, buffers: [(u16Bytes, false)]).ResultBits);
        Assert.Equal(6, (int)_node.Execute(ir, 3, arg0: 0, buffers: [(u16Bytes, false)]).ResultBits);
        Assert.Equal(11, (int)_node.Execute(ir, 4, arg0: 6, buffers: [(u16Bytes, false)]).ResultBits);
        Assert.Equal(5, (int)_node.Execute(ir, 5, arg0: 0, arg1: ':', buffers: [(u8Bytes, false)]).ResultBits);
        Assert.Equal(-1, (int)_node.Execute(ir, 5, arg0: 6, arg1: ':', buffers: [(u8Bytes, false)]).ResultBits);
    }

    // =========================================================================
    // 7. Host Helpers (env.call_helper) & HostException Trap Propagation
    // =========================================================================

    [Fact]
    public void Wasm_CallHelper_DispatchesAndPropagatesHostExceptionTrap()
    {
        var mb = new IrModuleBuilder();
        var h0 = mb.DeclareHelper(IrType.I64, IrType.I64, IrType.I64, IrType.I64);
        var h1 = mb.DeclareHelper(IrType.F64, IrType.F64, IrType.F64);

        var fn = mb.DefineFunction("use_helpers", IrType.I64, IrType.I64, IrType.I64, IrType.I64);
        var r0 = fn.CallHelperI64(h0, fn.ArgI64(0).AsValue(), fn.ArgI64(1).AsValue(), fn.ArgI64(2).AsValue());
        fn.Return(fn.Add(r0, fn.ConstI64(10)));

        var fnF64 = mb.DefineFunction("use_f64_helper", IrType.F64, IrType.F64, IrType.F64);
        fnF64.Return(fnF64.CallHelperF64(h1, fnF64.ArgF64(0).AsValue(), fnF64.ArgF64(1).AsValue()));

        var ir = mb.Build();

        // mul_add: (a0 * a1) + a2 + helperId(0) + 10 => (6 * 7) + 3 + 0 + 10 = 55
        var res0 = _node.Execute(ir, funcIndex: 0, arg0: 6, arg1: 7, arg2: 3, helperBehavior: "mul_add");
        Assert.Equal(TrapKind.None, res0.Trap);
        Assert.True(res0.Image.ImportsCallHelper);
        Assert.Equal(1, res0.HelperCallCount);
        Assert.Equal(55L, res0.ResultBits);

        // f64_scale: d0 * d1 + 1.5 => 4.0 * 2.5 + 1.5 = 11.5
        var res1 = _node.Execute(
            ir,
            funcIndex: 1,
            arg0: BitConverter.DoubleToInt64Bits(4.0),
            arg1: BitConverter.DoubleToInt64Bits(2.5),
            helperBehavior: "f64_scale");
        Assert.Equal(TrapKind.None, res1.Trap);
        Assert.Equal(11.5, BitConverter.Int64BitsToDouble(res1.ResultBits));

        // HostException trap propagation
        var resThrow = _node.Execute(ir, funcIndex: 0, arg0: 1, arg1: 2, arg2: 3, helperBehavior: "throw");
        Assert.Equal(TrapKind.HostException, resThrow.Trap);
    }

    // =========================================================================
    // 8. High-Level MicroJit.Expressions Lowered to WebAssembly 2.0
    // =========================================================================

    [Fact]
    public void Wasm_HighLevelExpressions_MatchCompiledExpressionInV8()
    {
        var x = JitExpression.Parameter<double>("x");
        var y = JitExpression.Parameter<double>("y");
        // if (x > 0) sqrt(x * x + y * y) + sin(x) else abs(x) + cos(y)
        var body = JitExpression.Condition(
            JitExpression.GreaterThan(x, JitExpression.Constant(0.0)),
            JitExpression.Add(
                JitExpression.Sqrt(JitExpression.Add(JitExpression.Multiply(x, x), JitExpression.Multiply(y, y))),
                JitExpression.Sin(x)),
            JitExpression.Add(JitExpression.Abs(x), JitExpression.Cos(y)));

        var lambda = JitExpression.Lambda("expr", body, x, y);
        var ir = lambda.ToIrModule();

        using var compiled = lambda.Compile();
        (double X, double Y)[] cases = [(3.0, 4.0), (-2.5, 1.0), (0.0, 0.5), (1.25, -3.75)];
        foreach (var (vx, vy) in cases)
        {
            double expected = compiled.InvokeDouble(vx, vy);
            var actual = _node.Execute(
                ir,
                arg0: BitConverter.DoubleToInt64Bits(vx),
                arg1: BitConverter.DoubleToInt64Bits(vy));
            Assert.Equal(TrapKind.None, actual.Trap);
            AssertCloseOrBitEqual(expected, BitConverter.Int64BitsToDouble(actual.ResultBits));
        }
    }

    // =========================================================================
    // 9. Randomized Differential Fuzzing (V8 WebAssembly vs IrInterpreter)
    // =========================================================================

    [Fact]
    public void Wasm_RandomizedPrograms_MatchInterpreterBitForBitInV8()
    {
        var rng = new Random(0x5741534D); // "WASM"
        for (int trial = 0; trial < 30; trial++)
        {
            var mb = new IrModuleBuilder();
            var fn = mb.DefineFunction("fuzz", IrType.I64, IrType.I32, IrType.I64, IrType.I32, IrType.I64);
            var acc = fn.DeclareLocalI64();
            var cnt = fn.DeclareLocalI32();
            fn.StoreLocal(acc, fn.ArgI64(1));
            fn.StoreLocal(cnt, fn.ConstI32(0));

            int loopBound = rng.Next(2, 12);
            fn.While(
                () => fn.LtS(fn.LoadLocal(cnt), fn.ConstI32(loopBound)),
                () =>
                {
                    var cur = fn.LoadLocal(acc);
                    var i = fn.LoadLocal(cnt);
                    int op = rng.Next(0, 6);
                    ValI64 next = op switch
                    {
                        0 => fn.Add(cur, fn.Mul(fn.ToI64(i), fn.ConstI64(rng.Next(-50, 50)))),
                        1 => fn.Xor(cur, fn.Shl(fn.ToI64(fn.Add(i, fn.ArgI32(0))), fn.ConstI64(rng.Next(1, 15)))),
                        2 => fn.Sub(cur, fn.ShrS(cur, fn.ConstI64(rng.Next(1, 5)))),
                        3 => fn.Or(cur, fn.ToI64Unsigned(fn.Add(i, fn.ArgI32(2)))),
                        4 => fn.Add(cur, fn.ArgI64(3)),
                        _ => fn.Add(cur, fn.ToI64(fn.LtS(i, fn.ConstI32(loopBound / 2)))),
                    };

                    // Add a conditional branch inside the loop
                    fn.IfElse(
                        fn.Eq(fn.And(i, fn.ConstI32(1)), fn.ConstI32(0)),
                        () => fn.StoreLocal(acc, fn.Add(next, fn.ConstI64(3))),
                        () => fn.StoreLocal(acc, fn.Sub(next, fn.ConstI64(5))));

                    fn.StoreLocal(cnt, fn.Add(i, fn.ConstI32(1)));
                });

            fn.Return(fn.LoadLocal(acc));
            var ir = mb.Build();

            using var interp = JitCompiler.Compile(ir, backend: JitBackendKind.Interpreter);
            long a0 = rng.Next(-1000, 1000);
            long a1 = ((long)rng.Next() << 32) | (uint)rng.Next();
            long a2 = rng.Next(-1000, 1000);
            long a3 = ((long)rng.Next() << 32) | (uint)rng.Next();

            long expected = interp.GetFunction("fuzz").InvokeI64(a0, a1, a2, a3);
            var actual = _node.Execute(ir, arg0: a0, arg1: a1, arg2: a2, arg3: a3);
            Assert.Equal(TrapKind.None, actual.Trap);
            Assert.Equal(expected, actual.ResultBits);
        }
    }
}
