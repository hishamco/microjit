using System.Diagnostics;
using Fluid;
using MicroJit.Runtime;
using MicroJit.Sample.Fluid;

var parser = new FluidParser();

(string Name, string Template, string[] IntParams, int[] IntArgs, string[] StrParams, string[] StrArgs)[] cases =
[
    (
        "OrderCard",
        """<div class="order"><h2>Hello {{ name | upcase }}</h2>{% assign total = qty | times: price %}{% if total > 100 %}{% assign final = total | minus: 15 %}<span class="vip">VIP Total: ${{ final }}</span>{% else %}<span>Total: ${{ total }}</span>{% endif %}</div>""",
        ["qty", "price"],
        [5, 29],
        ["name"],
        ["Sebastien"]
    ),
    (
        "HtmlTable50",
        """<table>{% for i in (1..50) %}<tr><td>#{{ i }}</td><td>{{ i | times: price }}</td></tr>{% endfor %}</table>""",
        ["price"],
        [17],
        [],
        []
    ),
    (
        "StatusBanner",
        """{% if score >= 90 %}[GOLD]{% elsif score >= 70 %}[SILVER]{% else %}[BRONZE]{% endif %} User={{ user | downcase }} Points={{ score | plus: bonus }}""",
        ["score", "bonus"],
        [82, 18],
        ["user"],
        ["Alice_Smith"]
    ),
];

Console.WriteLine("=== Fluid + MicroJit Sample (100% NativeAOT-compatible Liquid Template JIT) ===");
Console.WriteLine($"{"Template",-16} | {"Out Chars",9} | {"Fluid Render",14} | {"MicroJit (Span)",16} | {"Speedup",9}");
Console.WriteLine(new string('-', 78));

Span<char> outBuf = stackalloc char[4096];

foreach (var (name, source, intParams, intArgs, strParams, strArgs) in cases)
{
    if (!parser.TryParse(source, out var fluidTemplate, out var error))
        throw new InvalidOperationException($"Fluid parse failed for {name}: {error}");

    using var mj = FluidMicroJitCompiler.Compile(fluidTemplate, intParams, strParams, JitBackendKind.NativeJit);

    var ctx = new TemplateContext();
    for (int i = 0; i < intParams.Length; i++) ctx.SetValue(intParams[i], intArgs[i]);
    for (int i = 0; i < strParams.Length; i++) ctx.SetValue(strParams[i], strArgs[i]);

    // Verify character-for-character parity!
    string fluidOut = fluidTemplate.Render(ctx);
    string mjOut = mj.Render(intArgs, strArgs);
    if (!string.Equals(fluidOut, mjOut, StringComparison.Ordinal))
        throw new InvalidOperationException($"Output mismatch on {name}!\nFluid:    '{fluidOut}'\nMicroJit: '{mjOut}'");

    // Warmup
    for (int i = 0; i < 100; i++)
    {
        _ = fluidTemplate.Render(ctx);
        _ = mj.RenderToSpan(outBuf, intArgs, strArgs);
    }

    const int iters = 20_000;
    var swFluid = Stopwatch.StartNew();
    int lenF = 0;
    for (int i = 0; i < iters; i++)
        lenF = fluidTemplate.Render(ctx).Length;
    swFluid.Stop();

    mj.SetStringArgs(strArgs);
    int a0 = intArgs.Length > 0 ? intArgs[0] : 0;
    int a1 = intArgs.Length > 1 ? intArgs[1] : 0;
    int a2 = intArgs.Length > 2 ? intArgs[2] : 0;
    int a3 = intArgs.Length > 3 ? intArgs[3] : 0;

    var swMj = Stopwatch.StartNew();
    int lenM = 0;
    using (var session = mj.CreateSession())
    {
        for (int i = 0; i < iters; i++)
            lenM = (int)session.InvokeWithBytes(System.Runtime.InteropServices.MemoryMarshal.AsBytes(outBuf), a0, a1, a2, a3);
    }
    swMj.Stop();

    if (lenF != lenM) throw new InvalidOperationException($"Length mismatch: {lenF} vs {lenM}");

    double usFluid = swFluid.Elapsed.TotalMicroseconds / iters;
    double usMj = swMj.Elapsed.TotalMicroseconds / iters;
    Console.WriteLine($"{name,-16} | {lenM,9} | {usFluid,11:F2} us | {usMj,13:F2} us | {usFluid / usMj,8:F1}x");
}
