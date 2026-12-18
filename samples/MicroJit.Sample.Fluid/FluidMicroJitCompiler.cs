using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using Fluid;
using Fluid.Ast;
using Fluid.Ast.BinaryExpressions;
using Fluid.Parser;
using Fluid.Values;
using MicroJit.Ir;
using MicroJit.Runtime;

namespace MicroJit.Sample.Fluid;

/// <summary>
/// Prototype NativeAOT-compatible compiler lowering Fluid Liquid template ASTs directly into
/// MicroJit IR -> native x64/ARM64 machine code.
///
/// Static template text chunks are embedded in MicroJit ConstData and copied into the caller's
/// Span&lt;char&gt; output buffer via hoisted CheckBufWindow + WindowStoreI64/I32/U16 (zero per-char
/// bounds checks!). Numeric loops, conditionals, assignments, and integer formatting run 100%
/// natively with zero managed allocations and zero unsafe code.
/// </summary>
public static class FluidMicroJitCompiler
{
    private static readonly TemplateContext s_literalEvalCtx = new();

    public sealed class CompiledFluidTemplate : IDisposable
    {
        public CompiledModule Module { get; }
        public CompiledFunction RenderFn { get; }
        public IReadOnlyList<string> IntParamNames { get; }
        public IReadOnlyList<string> StringParamNames { get; }
        private readonly string?[] _currentStrings;

        internal CompiledFluidTemplate(
            CompiledModule module,
            CompiledFunction renderFn,
            string[] intParamNames,
            string[] stringParamNames,
            string?[] currentStrings)
        {
            Module = module;
            RenderFn = renderFn;
            IntParamNames = intParamNames;
            StringParamNames = stringParamNames;
            _currentStrings = currentStrings;
        }

        public string Render(
            ReadOnlySpan<int> intArgs,
            ReadOnlySpan<string> stringArgs = default,
            int initialCharCapacity = 4096)
        {
            char[] buf = new char[initialCharCapacity];
            int charsWritten = RenderToSpan(buf, intArgs, stringArgs);
            return new string(buf, 0, charsWritten);
        }

        public int RenderToSpan(
            Span<char> output,
            ReadOnlySpan<int> intArgs,
            ReadOnlySpan<string> stringArgs = default)
        {
            for (int i = 0; i < _currentStrings.Length; i++)
                _currentStrings[i] = i < stringArgs.Length ? stringArgs[i] : string.Empty;

            int a0 = intArgs.Length > 0 ? intArgs[0] : 0;
            int a1 = intArgs.Length > 1 ? intArgs[1] : 0;
            int a2 = intArgs.Length > 2 ? intArgs[2] : 0;
            int a3 = intArgs.Length > 3 ? intArgs[3] : 0;
            return (int)RenderFn.InvokeWithBytes(MemoryMarshal.AsBytes(output), a0, a1, a2, a3,
                options: new ExecutionOptions { Fuel = 10_000_000 });
        }

        public ExecutionSession CreateSession()
            => RenderFn.CreateSession(new ExecutionOptions { Fuel = 10_000_000 });

        public void SetStringArgs(ReadOnlySpan<string> stringArgs)
        {
            for (int i = 0; i < _currentStrings.Length; i++)
                _currentStrings[i] = i < stringArgs.Length ? stringArgs[i] : string.Empty;
        }

        public void Dispose() => Module.Dispose();
    }

    public static CompiledFluidTemplate Compile(
        IFluidTemplate template,
        string[] intParamNames,
        string[]? stringParamNames = null,
        JitBackendKind backend = JitBackendKind.NativeJit)
    {
        if (template is not FluidTemplate fluidTemplate)
            throw new NotSupportedException($"Expected FluidTemplate, got {template.GetType().Name}.");
        if (intParamNames.Length > IrFunctionSignature.MaxParameters)
            throw new ArgumentException($"At most {IrFunctionSignature.MaxParameters} integer parameters are supported in this sample.");

        stringParamNames ??= [];
        var currentStrings = new string?[stringParamNames.Length];

        var mb = new IrModuleBuilder();
        var helpers = new HostHelperRegistry();

        // Buffer 0 = writable UTF-16 output Span<char>
        var bufOut = new BufferId(0);

        // Helper 0: write a dynamic string parameter (with optional transform: 0=raw, 1=upcase, 2=downcase)
        // Writes directly into a temp managed char[]? Better: returns chars written?
        // Actually, keep 100% pure-safe MicroJit: helper returns length or copies via char-by-char?
        // Even cleaner: register a helper (strIdx, charPos, transform) -> char or use a helper that
        // fetches string length and char, OR store a small UTF-16 scratch?
        // Wait: in MicroJit, BufStoreU16 writes into Buffer 0 (the caller's Span<char>)!
        // Let's make Helper 0 return string length (strIdx) and Helper 1 return char at index (strIdx, i, mode),
        // OR pack 4 UTF-16 chars per I64 call! Packing 4 chars per I64 cuts host helper calls by 4x!
        HelperId hGetStrLen = mb.DeclareHelper(IrType.I32, IrType.I32);
        helpers.RegisterI32(strIdx => (currentStrings[strIdx] ?? string.Empty).Length);

        HelperId hGetStrChunk4 = mb.DeclareHelper(IrType.I64, IrType.I32, IrType.I32, IrType.I32);
        helpers.RegisterWithHost(new IrFunctionSignature(IrType.I64, IrType.I32, IrType.I32, IrType.I32), (_, args) =>
        {
            string s = currentStrings[(int)args[0]] ?? string.Empty;
            int start = (int)args[1];
            int mode = (int)args[2]; // 0=raw, 1=upcase, 2=downcase
            long packed = 0;
            for (int k = 0; k < 4 && start + k < s.Length; k++)
            {
                char ch = s[start + k];
                if (mode == 1) ch = char.ToUpperInvariant(ch);
                else if (mode == 2) ch = char.ToLowerInvariant(ch);
                packed |= (long)ch << (k * 16);
            }
            return packed;
        });

        // Local compiled function: write_i32(pos: i32, value: i32) -> newPos: i32
        // Formats any signed 32-bit integer into UTF-16 Buffer 0 in 100% NATIVE machine code (zero GC, zero managed calls!)
        FuncId fnWriteI32 = EmitWriteI32Helper(mb, bufOut);

        // Local compiled function: write_str(pos: i32, strIdx: i32, mode: i32) -> newPos: i32
        FuncId fnWriteStr = EmitWriteStringHelper(mb, bufOut, hGetStrLen, hGetStrChunk4);

        // Main render function: (intArg0, ..., intArgN) -> charsWritten: i32
        var paramTypes = Enumerable.Repeat(IrType.I32, intParamNames.Length).ToArray();
        var fn = mb.DefineFunction("render", IrType.I32, paramTypes);
        var locPos = fn.DeclareLocalI32(); // current char index into bufOut
        fn.StoreLocal(locPos, fn.ConstI32(0));

        var intVars = new Dictionary<string, LocalI32>(StringComparer.Ordinal);
        for (int i = 0; i < intParamNames.Length; i++)
        {
            var loc = fn.DeclareLocalI32();
            fn.StoreLocal(loc, fn.ArgI32(i));
            intVars[intParamNames[i]] = loc;
        }

        var strVars = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int i = 0; i < stringParamNames.Length; i++)
            strVars[stringParamNames[i]] = i;

        var ctx = new LoweringContext(mb, fn, bufOut, locPos, fnWriteI32, fnWriteStr, intVars, strVars);
        EmitStatements(ctx, fluidTemplate.Statements);

        fn.Return(fn.LoadLocal(locPos));

        var module = mb.Build(verify: true);
        var compiled = JitCompiler.Compile(module, helpers, backend);
        return new CompiledFluidTemplate(compiled, compiled.GetFunction("render"), intParamNames, stringParamNames, currentStrings);
    }

    private sealed record LoweringContext(
        IrModuleBuilder Mb,
        IrFunctionBuilder Fn,
        BufferId BufOut,
        LocalI32 LocPos,
        FuncId FnWriteI32,
        FuncId FnWriteStr,
        Dictionary<string, LocalI32> IntVars,
        Dictionary<string, int> StrVars);

    private static void EmitStatements(LoweringContext ctx, IReadOnlyList<Statement> statements)
    {
        foreach (var stmt in statements)
        {
            switch (stmt)
            {
                case TextSpanStatement textStmt:
                {
                    string text = textStmt.Text.ToString();
                    if (text.Length > 0)
                        EmitCopyLiteralText(ctx, text);
                    break;
                }

                case OutputStatement outStmt:
                    EmitOutputExpression(ctx, outStmt.Expression);
                    break;

                case AssignStatement assignStmt:
                {
                    var val = EmitIntExpr(ctx, assignStmt.Value);
                    if (!ctx.IntVars.TryGetValue(assignStmt.Identifier, out var loc))
                    {
                        loc = ctx.Fn.DeclareLocalI32();
                        ctx.IntVars[assignStmt.Identifier] = loc;
                    }
                    ctx.Fn.StoreLocal(loc, val);
                    break;
                }

                case IfStatement ifStmt:
                {
                    var fn = ctx.Fn;
                    var lblEnd = fn.DefineLabel();
                    var lblNext = fn.DefineLabel();

                    fn.BranchIfFalse(EmitBoolExpr(ctx, ifStmt.Condition), lblNext);
                    EmitStatements(ctx, ifStmt.Statements);
                    fn.Jump(lblEnd);
                    fn.MarkLabel(lblNext);

                    foreach (var elseIf in ifStmt.ElseIfs)
                    {
                        var lblAfterElseIf = fn.DefineLabel();
                        fn.BranchIfFalse(EmitBoolExpr(ctx, elseIf.Condition), lblAfterElseIf);
                        EmitStatements(ctx, elseIf.Statements);
                        fn.Jump(lblEnd);
                        fn.MarkLabel(lblAfterElseIf);
                    }

                    if (ifStmt.Else is not null)
                        EmitStatements(ctx, ifStmt.Else.Statements);

                    fn.MarkLabel(lblEnd);
                    break;
                }

                case ForStatement forStmt:
                {
                    if (forStmt.Source is not RangeExpression range)
                        throw new NotSupportedException($"ForStatement source {forStmt.Source.GetType().Name} is not supported in this sample (numeric ranges '(a..b)' are supported).");

                    var fn = ctx.Fn;
                    var startVal = EmitIntExpr(ctx, range.From);
                    var endVal = EmitIntExpr(ctx, range.To);

                    var locEnd = fn.DeclareLocalI32();
                    fn.StoreLocal(locEnd, endVal);

                    bool existed = ctx.IntVars.TryGetValue(forStmt.Identifier, out var prevLoc);
                    var locIter = fn.DeclareLocalI32();
                    fn.StoreLocal(locIter, startVal);
                    ctx.IntVars[forStmt.Identifier] = locIter;

                    fn.While(
                        () => fn.LeS(fn.LoadLocal(locIter), fn.LoadLocal(locEnd)),
                        () =>
                        {
                            EmitStatements(ctx, forStmt.Statements);
                            fn.StoreLocal(locIter, fn.Add(fn.LoadLocal(locIter), fn.ConstI32(1)));
                        },
                        fuelPerIteration: 1);

                    if (existed) ctx.IntVars[forStmt.Identifier] = prevLoc;
                    else ctx.IntVars.Remove(forStmt.Identifier);
                    break;
                }

                default:
                    throw new NotSupportedException($"Fluid statement {stmt.GetType().Name} is not supported in this sample.");
            }
        }
    }

    /// <summary>
    /// Copies static template text into Buffer 0 using ONE hoisted writable CheckBufWindow
    /// and packed 64-bit (4 UTF-16 chars at once!) WindowStoreI64 instructions!
    /// </summary>
    private static void EmitCopyLiteralText(LoweringContext ctx, string text)
    {
        var fn = ctx.Fn;
        var pos = fn.LoadLocal(ctx.LocPos);
        int byteLen = text.Length * 2;
        var win = fn.CheckBufWindow(ctx.BufOut, fn.Shl(pos, fn.ConstI32(1)), byteLen, writable: true);

        int i = 0;
        while (i + 4 <= text.Length)
        {
            long packed = (long)text[i]
                | ((long)text[i + 1] << 16)
                | ((long)text[i + 2] << 32)
                | ((long)text[i + 3] << 48);
            fn.WindowStoreI64(win, i * 2, fn.ConstI64(packed));
            i += 4;
        }
        while (i + 2 <= text.Length)
        {
            int packed = text[i] | (text[i + 1] << 16);
            fn.WindowStoreI32(win, i * 2, fn.ConstI32(packed));
            i += 2;
        }
        if (i < text.Length)
        {
            fn.WindowStoreU16(win, i * 2, fn.ConstI32(text[i]));
        }

        fn.StoreLocal(ctx.LocPos, fn.Add(pos, fn.ConstI32(text.Length)));
    }

    private static void EmitOutputExpression(LoweringContext ctx, Expression expr)
    {
        // String literal
        if (expr is LiteralExpression lit && lit.Value is StringValue sv)
        {
            string s = sv.ToStringValue(s_literalEvalCtx);
            if (s.Length > 0) EmitCopyLiteralText(ctx, s);
            return;
        }

        // String variable with optional upcase/downcase filter
        if (TryExtractStringExpr(ctx, expr, out int strIdx, out int mode))
        {
            var newPos = ctx.Fn.CallLocalI32(
                ctx.FnWriteStr,
                ctx.Fn.LoadLocal(ctx.LocPos).AsValue(),
                ctx.Fn.ConstI32(strIdx).AsValue(),
                ctx.Fn.ConstI32(mode).AsValue());
            ctx.Fn.StoreLocal(ctx.LocPos, newPos);
            return;
        }

        // Integer expression (with optional Liquid arithmetic filters: plus, minus, times, divided_by, modulo)
        var intVal = EmitIntExpr(ctx, expr);
        var nextPos = ctx.Fn.CallLocalI32(
            ctx.FnWriteI32,
            ctx.Fn.LoadLocal(ctx.LocPos).AsValue(),
            intVal.AsValue());
        ctx.Fn.StoreLocal(ctx.LocPos, nextPos);
    }

    private static bool TryExtractStringExpr(LoweringContext ctx, Expression expr, out int strIdx, out int mode)
    {
        if (expr is FilterExpression fe && fe.Name is "upcase" or "downcase")
        {
            if (TryExtractStringExpr(ctx, fe.Input, out strIdx, out _))
            {
                mode = fe.Name == "upcase" ? 1 : 2;
                return true;
            }
        }
        if (expr is MemberExpression me && me.Segments.Count == 1 && me.Segments[0] is IdentifierSegment idSeg)
        {
            if (ctx.StrVars.TryGetValue(idSeg.Identifier, out strIdx))
            {
                mode = 0;
                return true;
            }
        }
        strIdx = -1;
        mode = 0;
        return false;
    }

    private static ValI32 EmitIntExpr(LoweringContext ctx, Expression expr)
    {
        var fn = ctx.Fn;
        switch (expr)
        {
            case LiteralExpression lit:
                return fn.ConstI32((int)lit.Value.ToNumberValue(s_literalEvalCtx));

            case MemberExpression me when me.Segments.Count == 1 && me.Segments[0] is IdentifierSegment idSeg:
                if (ctx.IntVars.TryGetValue(idSeg.Identifier, out var loc))
                    return fn.LoadLocal(loc);
                throw new KeyNotFoundException($"Unknown integer template variable '{idSeg.Identifier}'.");

            case FilterExpression fe:
            {
                var input = EmitIntExpr(ctx, fe.Input);
                var arg = fe.Parameters.Count > 0 ? EmitIntExpr(ctx, fe.Parameters[0].Expression) : fn.ConstI32(0);
                return fe.Name switch
                {
                    "plus" => fn.Add(input, arg),
                    "minus" => fn.Sub(input, arg),
                    "times" => fn.Mul(input, arg),
                    "divided_by" => fn.DivS(input, arg),
                    "modulo" => fn.RemS(input, arg),
                    _ => throw new NotSupportedException($"Filter '{fe.Name}' is not supported on integers in this sample."),
                };
            }

            default:
                throw new NotSupportedException($"Fluid expression {expr.GetType().Name} is not supported.");
        }
    }

    private static ValI32 EmitBoolExpr(LoweringContext ctx, Expression expr)
    {
        var fn = ctx.Fn;
        return expr switch
        {
            EqualBinaryExpression eq => fn.Eq(EmitIntExpr(ctx, eq.Left), EmitIntExpr(ctx, eq.Right)),
            NotEqualBinaryExpression ne => fn.Ne(EmitIntExpr(ctx, ne.Left), EmitIntExpr(ctx, ne.Right)),
            LowerThanBinaryExpression lt => lt.Strict
                ? fn.LtS(EmitIntExpr(ctx, lt.Left), EmitIntExpr(ctx, lt.Right))
                : fn.LeS(EmitIntExpr(ctx, lt.Left), EmitIntExpr(ctx, lt.Right)),
            GreaterThanBinaryExpression gt => gt.Strict
                ? fn.GtS(EmitIntExpr(ctx, gt.Left), EmitIntExpr(ctx, gt.Right))
                : fn.GeS(EmitIntExpr(ctx, gt.Left), EmitIntExpr(ctx, gt.Right)),
            AndBinaryExpression and => EmitShortCircuitAnd(ctx, and.Left, and.Right),
            OrBinaryExpression or => EmitShortCircuitOr(ctx, or.Left, or.Right),
            _ => fn.Ne(EmitIntExpr(ctx, expr), fn.ConstI32(0)),
        };
    }

    private static ValI32 EmitShortCircuitAnd(LoweringContext ctx, Expression left, Expression right)
    {
        var fn = ctx.Fn;
        var res = fn.DeclareLocalI32();
        fn.IfElse(
            EmitBoolExpr(ctx, left),
            () => fn.StoreLocal(res, EmitBoolExpr(ctx, right)),
            () => fn.StoreLocal(res, fn.ConstI32(0)));
        return fn.LoadLocal(res);
    }

    private static ValI32 EmitShortCircuitOr(LoweringContext ctx, Expression left, Expression right)
    {
        var fn = ctx.Fn;
        var res = fn.DeclareLocalI32();
        fn.IfElse(
            EmitBoolExpr(ctx, left),
            () => fn.StoreLocal(res, fn.ConstI32(1)),
            () => fn.StoreLocal(res, EmitBoolExpr(ctx, right)));
        return fn.LoadLocal(res);
    }

    /// <summary>
    /// Pure native MicroJit function formatting a signed 32-bit int directly into UTF-16 Buffer 0.
    /// Zero GC allocations, zero managed calls!
    /// </summary>
    private static FuncId EmitWriteI32Helper(IrModuleBuilder mb, BufferId bufOut)
    {
        var fn = mb.DefineFunction("write_i32", IrType.I32, IrType.I32, IrType.I32);
        var locPos = fn.DeclareLocalI32();
        var locVal = fn.DeclareLocalI32();
        var locStart = fn.DeclareLocalI32();
        var locEnd = fn.DeclareLocalI32();

        fn.StoreLocal(locPos, fn.ArgI32(0));
        fn.StoreLocal(locVal, fn.ArgI32(1));

        // Fast path: 0
        var lblNonZero = fn.DefineLabel();
        fn.BranchIfTrue(fn.Ne(fn.LoadLocal(locVal), fn.ConstI32(0)), lblNonZero);
        var p0 = fn.LoadLocal(locPos);
        fn.BufStoreU16(bufOut, fn.Shl(p0, fn.ConstI32(1)), fn.ConstI32('0'));
        fn.Return(fn.Add(p0, fn.ConstI32(1)));

        fn.MarkLabel(lblNonZero);
        fn.If(fn.LtS(fn.LoadLocal(locVal), fn.ConstI32(0)), () =>
        {
            var pn = fn.LoadLocal(locPos);
            fn.BufStoreU16(bufOut, fn.Shl(pn, fn.ConstI32(1)), fn.ConstI32('-'));
            fn.StoreLocal(locPos, fn.Add(pn, fn.ConstI32(1)));
            fn.StoreLocal(locVal, fn.Neg(fn.LoadLocal(locVal)));
        });

        // Write digits in reverse order into bufOut[start..pos), then reverse in-place
        fn.StoreLocal(locStart, fn.LoadLocal(locPos));
        fn.While(
            () => fn.GtS(fn.LoadLocal(locVal), fn.ConstI32(0)),
            () =>
            {
                var v = fn.LoadLocal(locVal);
                var q = fn.DivS(v, fn.ConstI32(10));
                var digit = fn.Sub(v, fn.Mul(q, fn.ConstI32(10)));
                var p = fn.LoadLocal(locPos);
                fn.BufStoreU16(bufOut, fn.Shl(p, fn.ConstI32(1)), fn.Add(digit, fn.ConstI32('0')));
                fn.StoreLocal(locPos, fn.Add(p, fn.ConstI32(1)));
                fn.StoreLocal(locVal, q);
            },
            fuelPerIteration: 0);

        // Reverse digits [locStart .. locPos - 1]
        fn.StoreLocal(locEnd, fn.Sub(fn.LoadLocal(locPos), fn.ConstI32(1)));
        fn.While(
            () => fn.LtS(fn.LoadLocal(locStart), fn.LoadLocal(locEnd)),
            () =>
            {
                var lo = fn.LoadLocal(locStart);
                var hi = fn.LoadLocal(locEnd);
                var cLo = fn.BufLoadU16(bufOut, fn.Shl(lo, fn.ConstI32(1)));
                var cHi = fn.BufLoadU16(bufOut, fn.Shl(hi, fn.ConstI32(1)));
                fn.BufStoreU16(bufOut, fn.Shl(lo, fn.ConstI32(1)), cHi);
                fn.BufStoreU16(bufOut, fn.Shl(hi, fn.ConstI32(1)), cLo);
                fn.StoreLocal(locStart, fn.Add(lo, fn.ConstI32(1)));
                fn.StoreLocal(locEnd, fn.Sub(hi, fn.ConstI32(1)));
            },
            fuelPerIteration: 0);

        fn.Return(fn.LoadLocal(locPos));
        return fn.FuncId;
    }

    private static FuncId EmitWriteStringHelper(
        IrModuleBuilder mb,
        BufferId bufOut,
        HelperId hGetStrLen,
        HelperId hGetStrChunk4)
    {
        var fn = mb.DefineFunction("write_str", IrType.I32, IrType.I32, IrType.I32, IrType.I32);
        var locPos = fn.DeclareLocalI32();
        var locIdx = fn.DeclareLocalI32();
        var locLen = fn.DeclareLocalI32();

        fn.StoreLocal(locPos, fn.ArgI32(0));
        var strIdx = fn.ArgI32(1);
        var mode = fn.ArgI32(2);
        fn.StoreLocal(locLen, fn.CallHelperI32(hGetStrLen, strIdx.AsValue()));
        fn.StoreLocal(locIdx, fn.ConstI32(0));

        // Copy 4 UTF-16 chars per host call using 64-bit packed chunks
        fn.While(
            () => fn.LeS(fn.Add(fn.LoadLocal(locIdx), fn.ConstI32(4)), fn.LoadLocal(locLen)),
            () =>
            {
                var i = fn.LoadLocal(locIdx);
                var packed = fn.CallHelperI64(hGetStrChunk4, strIdx.AsValue(), i.AsValue(), mode.AsValue());
                var p = fn.LoadLocal(locPos);
                fn.BufStoreI64(bufOut, fn.Shl(p, fn.ConstI32(1)), packed);
                fn.StoreLocal(locPos, fn.Add(p, fn.ConstI32(4)));
                fn.StoreLocal(locIdx, fn.Add(i, fn.ConstI32(4)));
            },
            fuelPerIteration: 1);

        // Copy remaining 1..3 trailing chars
        fn.If(fn.LtS(fn.LoadLocal(locIdx), fn.LoadLocal(locLen)), () =>
        {
            var i = fn.LoadLocal(locIdx);
            var packed = fn.CallHelperI64(hGetStrChunk4, strIdx.AsValue(), i.AsValue(), mode.AsValue());
            var locPack = fn.DeclareLocalI64();
            fn.StoreLocal(locPack, packed);
            fn.While(
                () => fn.LtS(fn.LoadLocal(locIdx), fn.LoadLocal(locLen)),
                () =>
                {
                    var p = fn.LoadLocal(locPos);
                    var ch = fn.ToI32(fn.And(fn.LoadLocal(locPack), fn.ConstI64(0xFFFF)));
                    fn.BufStoreU16(bufOut, fn.Shl(p, fn.ConstI32(1)), ch);
                    fn.StoreLocal(locPos, fn.Add(p, fn.ConstI32(1)));
                    fn.StoreLocal(locIdx, fn.Add(fn.LoadLocal(locIdx), fn.ConstI32(1)));
                    fn.StoreLocal(locPack, fn.ShrU(fn.LoadLocal(locPack), fn.ConstI64(16)));
                },
                fuelPerIteration: 0);
        });

        fn.Return(fn.LoadLocal(locPos));
        return fn.FuncId;
    }
}
