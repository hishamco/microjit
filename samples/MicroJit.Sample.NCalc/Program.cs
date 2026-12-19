using System.Diagnostics;
using MicroJit.Sample.NCalc;
using MicroJit.Runtime;
using NCalc;
using NCalc.LambdaCompilation;

// Typed context for NCalc ToLambda<TContext, double>
public sealed class FormulaContext
{
    public double x { get; set; }
    public double y { get; set; }
    public double z { get; set; }
    public double w { get; set; }
}

internal static class Program
{
    static void Main()
    {
        (string Name, string Expr, string[] Params)[] cases =
        [
            ("Polynomial", "x * x * 3.5 + y * 2.25 - z * 0.5 + 1.0", ["x", "y", "z"]),
            ("MathFormula", "(x * y + Sqrt(z)) / (Max(x, 1.0) + Floor(y))", ["x", "y", "z"]),
            ("PricingRule", "if(x > 100, x * y * 0.85, x * y) + Min(z, 25.0) - Abs(w)", ["x", "y", "z", "w"]),
            ("Transcendental", "Sin(x) * Cos(y) + Sqrt(Abs(z))", ["x", "y", "z"]),
        ];

        Console.WriteLine("=== NCalc + MicroJit Benchmark (100% NativeAOT-compatible vs NCalc Interpreter & FastExpressionCompiler) ===");
        Console.WriteLine($"{"Expression",-16} | {"NCalc Interp (AOT)",18} | {"MicroJit Sess (AOT)",19} | {"NCalc ToLambda (JIT)",20} | {"vs AOT Interp",13} | {"Compile: MJ vs FEC",22}");
        Console.WriteLine(new string('-', 122));

        var ctx = new FormulaContext { x = 120.5, y = 4.75, z = 16.0, w = -3.25 };

        foreach (var (name, exprText, paramNames) in cases)
        {
            var ncalcExpr = new Expression(exprText, ExpressionOptions.NoCache);
            ncalcExpr.Parameters["x"] = ctx.x;
            ncalcExpr.Parameters["y"] = ctx.y;
            ncalcExpr.Parameters["z"] = ctx.z;
            ncalcExpr.Parameters["w"] = ctx.w;

            var ast = ncalcExpr.GetLogicalExpression()!;
            using var mj = NCalcMicroJitCompiler.Compile(ast, paramNames, JitBackendKind.NativeJit);
            var fecLambda = ncalcExpr.ToLambda<FormulaContext, double>();

            // Correctness parity check
            double rInterp = Convert.ToDouble(ncalcExpr.Evaluate());
            double rMj = mj.Evaluate(ctx.x, ctx.y, ctx.z, ctx.w);
            double rFec = fecLambda(ctx);
            if (Math.Abs(rMj - rInterp) > 1e-9 || Math.Abs(rMj - rFec) > 1e-9)
                throw new Exception($"Mismatch on {name}: Interp={rInterp}, MJ={rMj}, FEC={rFec}");

            // Warmup (including ExecutionSession so Tier-1 compilation settles fairly on the first case)
            using (var warmSession = mj.CreateSession())
            {
                for (int i = 0; i < 2000; i++)
                {
                    if (i < 50) _ = ncalcExpr.Evaluate();
                    _ = mj.Evaluate(ctx.x, ctx.y, ctx.z, ctx.w);
                    _ = warmSession.InvokeF64(ctx.x, ctx.y, ctx.z, ctx.w);
                    _ = fecLambda(ctx);
                }
            }

            // Execution benchmarks
            const int interpIters = 100_000;
            double accI = 0;
            var swI = Stopwatch.StartNew();
            for (int i = 0; i < interpIters; i++)
                accI += Convert.ToDouble(ncalcExpr.Evaluate());
            swI.Stop();

            const int jitIters = 1_000_000;
            double accMj = 0;
            var swMj = Stopwatch.StartNew();
            using (var session = mj.CreateSession())
            {
                for (int i = 0; i < jitIters; i++)
                    accMj += session.InvokeF64(ctx.x, ctx.y, ctx.z, ctx.w);
            }
            swMj.Stop();

            double accFec = 0;
            var swFec = Stopwatch.StartNew();
            for (int i = 0; i < jitIters; i++)
                accFec += fecLambda(ctx);
            swFec.Stop();

            // Cold compile benchmark (including first execution so RyuJIT actually compiles FEC's DynamicMethod!)
            const int compIters = 300;
            var swCompMj = Stopwatch.StartNew();
            for (int i = 0; i < compIters; i++)
            {
                using var c = NCalcMicroJitCompiler.Compile(ast, paramNames, JitBackendKind.NativeJit);
                _ = c.Evaluate(ctx.x, ctx.y, ctx.z, ctx.w);
            }
            swCompMj.Stop();

            var swCompFec = Stopwatch.StartNew();
            for (int i = 0; i < compIters; i++)
            {
                var e = new Expression(exprText, ExpressionOptions.NoCache);
                var del = e.ToLambda<FormulaContext, double>();
                _ = del(ctx);
            }
            swCompFec.Stop();

            double nsInterp = swI.Elapsed.TotalNanoseconds / interpIters;
            double nsMj = swMj.Elapsed.TotalNanoseconds / jitIters;
            double nsFec = swFec.Elapsed.TotalNanoseconds / jitIters;
            double usCompMj = swCompMj.Elapsed.TotalMicroseconds / compIters;
            double usCompFec = swCompFec.Elapsed.TotalMicroseconds / compIters;

            Console.WriteLine(
                $"{name,-16} | {nsInterp,15:F1} ns | {nsMj,16:F1} ns | {nsFec,17:F1} ns | {nsInterp / nsMj,11:F1}x | {usCompMj,6:F1} us vs {usCompFec,6:F1} us");

            if (double.IsNaN(accI + accMj + accFec)) throw new Exception("Unexpected NaN");
        }
    }
}
