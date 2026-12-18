using System.Diagnostics;
using Jint;
using MicroJit.Ir;
using MicroJit.Runtime;
using MicroJit.Sample.Jint;

const string scriptSource = """
function mandelbrot(cx, cy, maxIter) {
    let x = 0.0;
    let y = 0.0;
    let iter = 0;
    while (x * x + y * y <= 4.0 && iter < maxIter) {
        let xt = x * x - y * y + cx;
        y = 2.0 * x * y + cy;
        x = xt;
        iter++;
    }
    return iter;
}

function countPrimes(limit) {
    let count = 0;
    for (let n = 2; n <= limit; n++) {
        let isPrime = 1;
        let maxD = Math.floor(Math.sqrt(n));
        for (let d = 2; d <= maxD; d++) {
            if (n % d === 0) {
                isPrime = 0;
                d = maxD + 1;
            }
        }
        count += isPrime;
    }
    return count;
}

function pricingBatch(basePrice, qty, discountRate, steps) {
    let total = 0.0;
    for (let i = 1; i <= steps; i++) {
        let unit = basePrice + (i % 7) * 1.25;
        let sub = unit * qty;
        let discounted = sub > 100.0 ? sub * (1.0 - discountRate) : sub;
        total += Math.floor(Math.min(discounted, 500.0) * 100.0) / 100.0;
    }
    return total;
}

function fib(n) {
    if (n <= 1) return n;
    return fib(n - 1) + fib(n - 2);
}

function infiniteLoop() {
    let x = 0;
    while (true) {
        x++;
    }
    return x;
}
""";

var jintEngine = new Engine();
jintEngine.Execute(scriptSource);

using var compiled = JintMicroJitCompiler.CompileScript(scriptSource, JitBackendKind.NativeJit);

(string Name, double[] Args, int Iters)[] benchmarks =
[
    ("mandelbrot", [-0.745, 0.113, 1000.0], 5_000),
    ("countPrimes", [500.0], 2_000),
    ("pricingBatch", [12.5, 10.0, 0.15, 200.0], 5_000),
    ("fib", [20.0], 200),
];

Console.WriteLine("=== Jint + MicroJit Sample (100% NativeAOT-compatible JavaScript Numeric JIT Tier) ===");
Console.WriteLine($"{"Function",-16} | {"Result",14} | {"Jint Engine",14} | {"MicroJit x64",14} | {"Speedup",9}");
Console.WriteLine(new string('-', 80));

var fuelOpts = new ExecutionOptions { Fuel = 10_000_000, MaxRecursionDepth = 256 };

foreach (var (name, callArgs, iters) in benchmarks)
{
    double a0 = callArgs.Length > 0 ? callArgs[0] : 0;
    double a1 = callArgs.Length > 1 ? callArgs[1] : 0;
    double a2 = callArgs.Length > 2 ? callArgs[2] : 0;
    double a3 = callArgs.Length > 3 ? callArgs[3] : 0;
    object[] boxedArgs = callArgs.Select(d => (object)d).ToArray();

    // Exact numeric parity check against Jint
    double rJint = jintEngine.Invoke(name, boxedArgs).AsNumber();
    double rMj = compiled.Invoke(name, a0, a1, a2, a3, fuelOpts);
    if (Math.Abs(rJint - rMj) > 1e-9)
        throw new InvalidOperationException($"Mismatch on {name}: Jint={rJint}, MicroJit={rMj}");

    // Warmup
    for (int i = 0; i < 20; i++)
    {
        _ = jintEngine.Invoke(name, boxedArgs).AsNumber();
        _ = compiled.Invoke(name, a0, a1, a2, a3, fuelOpts);
    }

    var swJint = Stopwatch.StartNew();
    double accJ = 0;
    for (int i = 0; i < iters; i++)
        accJ += jintEngine.Invoke(name, boxedArgs).AsNumber();
    swJint.Stop();

    var swMj = Stopwatch.StartNew();
    double accM = 0;
    using (var session = compiled.CreateSession(name, fuelOpts))
    {
        for (int i = 0; i < iters; i++)
            accM += session.InvokeF64(a0, a1, a2, a3);
    }
    swMj.Stop();

    if (double.IsNaN(accJ + accM)) throw new InvalidOperationException("Unexpected NaN");

    double usJint = swJint.Elapsed.TotalMicroseconds / iters;
    double usMj = swMj.Elapsed.TotalMicroseconds / iters;
    Console.WriteLine($"{name,-16} | {rMj,14:G10} | {usJint,11:F2} us | {usMj,11:F2} us | {usJint / usMj,8:F1}x");
}

// Demonstrate sandboxed fuel-budget termination on infinite JS loop
Console.WriteLine();
try
{
    compiled.Invoke("infiniteLoop", options: new ExecutionOptions { Fuel = 1_000 });
    throw new InvalidOperationException("Expected FuelExhausted trap!");
}
catch (JitTrapException ex) when (ex.Trap == TrapKind.FuelExhausted)
{
    Console.WriteLine($"[PASS] Sandboxed JS infiniteLoop() cleanly trapped with {ex.Trap} (zero hang, zero crash!).");
}
