using MicroJit.Ir;
using MicroJit.Runtime;
using Xunit;

namespace MicroJit.Tests;

public sealed class DifferentialFuzzerTests
{
    [Fact]
    public void DifferentialFuzz_300RandomIntegerAndControlFlowPrograms_BitExactParity()
    {
        if (!JitCompiler.IsNativeJitSupported) return;

        var rng = new Random(20261218);
        for (int iter = 0; iter < 300; iter++)
        {
            var mb = new IrModuleBuilder();
            var fn = mb.DefineFunction($"fuzz_int_{iter}", IrType.I64, IrType.I64, IrType.I64);
            var vals = new List<ValI64>
            {
                fn.ArgI64(0),
                fn.ArgI64(1),
                fn.ConstI64(rng.Next(-100, 100)),
                fn.ConstI64(rng.NextInt64(-10_000_000_000L, 10_000_000_000L)),
            };
            var locA = fn.DeclareLocalI64();
            var locB = fn.DeclareLocalI64();
            var locCnt = fn.DeclareLocalI32();
            fn.StoreLocal(locA, vals[0]);
            fn.StoreLocal(locB, vals[1]);

            int steps = rng.Next(10, 28);
            for (int s = 0; s < steps; s++)
            {
                var lhs = vals[rng.Next(vals.Count)];
                var rhs = vals[rng.Next(vals.Count)];
                ValI64 next = rng.Next(13) switch
                {
                    0 => fn.Add(lhs, rhs),
                    1 => fn.Sub(lhs, rhs),
                    2 => fn.Mul(lhs, rhs),
                    3 => fn.And(lhs, rhs),
                    4 => fn.Or(lhs, rhs),
                    5 => fn.Xor(lhs, rhs),
                    6 => fn.Shl(lhs, fn.ConstI64(rng.Next(0, 63))),
                    7 => fn.ShrS(lhs, fn.ConstI64(rng.Next(0, 63))),
                    8 => fn.ShrU(lhs, fn.ConstI64(rng.Next(0, 63))),
                    9 => fn.Neg(lhs),
                    10 => fn.DivS(lhs, fn.Or(rhs, fn.ConstI64(1))),
                    11 => fn.RemS(lhs, fn.Or(rhs, fn.ConstI64(1))),
                    _ => fn.Add(fn.LoadLocal(locA), fn.LoadLocal(locB)),
                };
                vals.Add(next);

                if (rng.Next(4) == 0)
                {
                    fn.IfElse(fn.LtS(next, fn.ConstI64(500)),
                        () => fn.StoreLocal(locA, fn.Xor(fn.LoadLocal(locA), next)),
                        () => fn.StoreLocal(locB, fn.Add(fn.LoadLocal(locB), fn.ConstI64(3))));
                }
            }

            // Small bounded loop to exercise backward edges + register-pinned loop counters
            fn.While(() => fn.LtS(fn.LoadLocal(locCnt), fn.ConstI32(5)), () =>
            {
                fn.StoreLocal(locA, fn.Add(fn.LoadLocal(locA), fn.ToI64(fn.LoadLocal(locCnt))));
                fn.StoreLocal(locCnt, fn.Add(fn.LoadLocal(locCnt), fn.ConstI32(1)));
            });

            fn.Return(fn.Xor(vals[^1], fn.Add(fn.LoadLocal(locA), fn.LoadLocal(locB))));
            var mod = mb.Build();

            long a0 = rng.NextInt64(-100_000, 100_000);
            long a1 = rng.NextInt64(-100_000, 100_000);

            using var interp = JitCompiler.Compile(mod, null, JitBackendKind.Interpreter);
            using var native = JitCompiler.Compile(mod, null, JitBackendKind.NativeJit);

            long rInterp = interp.GetFunction(new FuncId(0)).InvokeI64(a0, a1);
            long rNative = native.GetFunction(new FuncId(0)).InvokeI64(a0, a1);
            Assert.Equal(rInterp, rNative);
        }
    }

    [Fact]
    public void DifferentialFuzz_150RandomFloatAndBufferPrograms_BitExactParity()
    {
        if (!JitCompiler.IsNativeJitSupported) return;

        var rng = new Random(99887766);
        for (int iter = 0; iter < 150; iter++)
        {
            var mb = new IrModuleBuilder();
            var fn = mb.DefineFunction($"fuzz_fp_{iter}", IrType.F64, IrType.F64, IrType.F64);
            var vals = new List<ValF64>
            {
                fn.ArgF64(0),
                fn.ArgF64(1),
                fn.ConstF64(rng.NextDouble() * 50.0 - 25.0),
                fn.BufLoadF64(new BufferId(0), fn.ConstI32(0)),
                fn.BufLoadF64(new BufferId(0), fn.ConstI32(8)),
            };

            int steps = rng.Next(8, 20);
            for (int s = 0; s < steps; s++)
            {
                var a = vals[rng.Next(vals.Count)];
                var b = vals[rng.Next(vals.Count)];
                ValF64 next = rng.Next(11) switch
                {
                    0 => fn.Add(a, b),
                    1 => fn.Sub(a, b),
                    2 => fn.Mul(a, b),
                    3 => fn.Div(a, fn.Add(fn.Abs(b), fn.ConstF64(1.0))),
                    4 => fn.Sqrt(fn.Abs(a)),
                    5 => fn.Abs(a),
                    6 => fn.Neg(a),
                    7 => fn.Floor(a),
                    8 => fn.Ceil(a),
                    9 => fn.Min(a, b),
                    _ => fn.Max(a, b),
                };
                vals.Add(next);
            }
            fn.Return(vals[^1]);
            var mod = mb.Build();

            double[] buf = [rng.NextDouble() * 10.0 - 5.0, rng.NextDouble() * 10.0 - 5.0];
            double x = rng.NextDouble() * 20.0 - 10.0;
            double y = rng.NextDouble() * 20.0 - 10.0;

            using var interp = JitCompiler.Compile(mod, null, JitBackendKind.Interpreter);
            using var native = JitCompiler.Compile(mod, null, JitBackendKind.NativeJit);

            long bitsI = interp.GetFunction(new FuncId(0)).InvokeWithDoubles(buf, BitConverter.DoubleToInt64Bits(x), BitConverter.DoubleToInt64Bits(y));
            long bitsN = native.GetFunction(new FuncId(0)).InvokeWithDoubles(buf, BitConverter.DoubleToInt64Bits(x), BitConverter.DoubleToInt64Bits(y));

            Assert.Equal(bitsI, bitsN);
        }
    }
}
