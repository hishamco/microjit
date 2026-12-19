using System.Buffers.Binary;
using MicroJit.Expressions;
using MicroJit.Ir;
using MicroJit.Runtime;
using Xunit;

namespace MicroJit.Tests;

public sealed class ExpressionsTests
{
    public static IEnumerable<object[]> AllBackends()
    {
        yield return [JitBackendKind.Interpreter];
        if (JitCompiler.IsNativeJitSupported)
            yield return [JitBackendKind.NativeJit];
    }

    [Theory]
    [MemberData(nameof(AllBackends))]
    public void Operators_AndImplicitConstants_HypotenuseAndPolynomial(JitBackendKind backend)
    {
        var x = JitExpression.Parameter(JitType.Double, "x");
        var y = JitExpression.Parameter(JitType.Double, "y");

        // Classic System.Linq.Expressions-style Lambda<Func<...>> + C# operators
        var hypotLambda = JitExpression.Lambda<Func<double, double, double>>(
            JitExpression.Sqrt(x * x + y * y),
            x, y);

        using var compiled = hypotLambda.Compile(new JitCompileOptions { Backend = backend });
        Assert.Equal(5.0, compiled.Delegate(3.0, 4.0), precision: 12);
        Assert.Equal(13.0, compiled.InvokeDouble(5.0, 12.0), precision: 12);

        // CompileDelegate() directly returns a standard Func<double, double, double>
        Func<double, double, double> hypot = hypotLambda.CompileDelegate(new JitCompileOptions { Backend = backend });
        Assert.Equal(25.0, hypot(7.0, 24.0), precision: 12);

        // ExecutionSession works seamlessly for tight hot loops
        using var session = compiled.CreateSession();
        Assert.Equal(10.0, session.InvokeF64(6.0, 8.0), precision: 12);
    }

    [Theory]
    [MemberData(nameof(AllBackends))]
    public void MixedSignatureFunc_AllFourScalarTypes_ZeroReflection(JitBackendKind backend)
    {
        var flag = JitExpression.Parameter(JitType.Bool, "flag");
        var a = JitExpression.Parameter(JitType.Int32, "a");
        var b = JitExpression.Parameter(JitType.Int64, "b");
        var scale = JitExpression.Parameter(JitType.Double, "scale");

        // (flag ? (double)(a + (int)b) : (double)(a - (int)b)) * scale
        var body = JitExpression.Condition(
            flag,
            JitExpression.Convert(a + JitExpression.Convert(b, JitType.Int32), JitType.Double),
            JitExpression.Convert(a - JitExpression.Convert(b, JitType.Int32), JitType.Double)) * scale;

        var lambda = JitExpression.Func<bool, int, long, double, double>(body, flag, a, b, scale);
        var fn = lambda.CompileDelegate(new JitCompileOptions { Backend = backend });

        Assert.Equal(37.5, fn(true, 10, 5L, 2.5), precision: 12);
        Assert.Equal(12.5, fn(false, 10, 5L, 2.5), precision: 12);
    }

    [Theory]
    [MemberData(nameof(AllBackends))]
    public void ArithmeticBitwiseShiftsConversionsAndMath_MatchCSharpSemantics(JitBackendKind backend)
    {
        var a = JitExpression.Parameter(JitType.Int32, "a");
        var b = JitExpression.Parameter(JitType.Int32, "b");

        // Unsigned right shift + bitwise complement + unsigned compare + zero-extending ToInt64
        var expr = JitExpression.Func<int, int, long>(
            JitExpression.ConvertUnsignedToInt64(
                JitExpression.UnsignedRightShift(a, 4) ^ (~b))
            + JitExpression.Condition(JitExpression.LessThanUnsigned(a, b), 100L, 0L),
            a, b);

        var fn = expr.CompileDelegate(new JitCompileOptions { Backend = backend });
        int av = unchecked((int)0x8000_00F0);
        int bv = 0x00FF_00FF;
        long expected = (uint)((av >>> 4) ^ ~bv) + ((uint)av < (uint)bv ? 100L : 0L);
        Assert.Equal(expected, fn(av, bv));

        // Double math + bitcast roundtrip
        var d = JitExpression.Parameter(JitType.Double, "d");
        var mathLambda = JitExpression.Func<double, double>(
            JitExpression.Max(
                JitExpression.Min(JitExpression.Abs(d), 10.5),
                JitExpression.Floor(d) + JitExpression.Ceiling(d)),
            d);
        var mathFn = mathLambda.CompileDelegate(new JitCompileOptions { Backend = backend });
        Assert.Equal(3.5, mathFn(-3.5), precision: 12);
        Assert.Equal(7.0, mathFn(3.2), precision: 12);

        var bitCast = JitExpression.Func<double, double>(
            JitExpression.BitCastToDouble(JitExpression.BitCastToInt64(d)),
            d).CompileDelegate(new JitCompileOptions { Backend = backend });
        Assert.Equal(-123.456, bitCast(-123.456));
    }

    [Theory]
    [MemberData(nameof(AllBackends))]
    public void ShortCircuit_AndAlso_And_OrElse_DoNotEvaluateRightSide(JitBackendKind backend)
    {
        var d = JitExpression.Parameter(JitType.Int32, "d");

        // (d != 0) && (100 / d > 5)  -- must NOT trap DivideByZero when d == 0!
        var safeDivAnd = JitExpression.Lambda<Func<int, bool>>(
            JitExpression.AndAlso(
                JitExpression.NotEqual(d, 0),
                JitExpression.GreaterThan(JitExpression.Constant(100) / d, 5)),
            d).CompileDelegate(new JitCompileOptions { Backend = backend });

        Assert.False(safeDivAnd(0));
        Assert.True(safeDivAnd(10));
        Assert.False(safeDivAnd(25));

        // (d == 0) || (100 / d == 5) -- must NOT trap DivideByZero when d == 0!
        var safeDivOr = JitExpression.Lambda<Func<int, bool>>(
            JitExpression.OrElse(
                JitExpression.Equal(d, 0),
                JitExpression.Equal(JitExpression.Constant(100) / d, 5)),
            d).CompileDelegate(new JitCompileOptions { Backend = backend });

        Assert.True(safeDivOr(0));
        Assert.True(safeDivOr(20));
        Assert.False(safeDivOr(10));

        // Verify side-effecting right side is skipped on short-circuit
        var side = JitExpression.Variable(JitType.Int32, "side");
        var flag = JitExpression.Parameter(JitType.Bool, "flag");
        var checkSideEffect = JitExpression.Func<bool, int>(
            JitExpression.Block(
                [side],
                JitExpression.AndAlso(flag, JitExpression.Equal(JitExpression.Assign(side, 99), 99)),
                side),
            flag).CompileDelegate(new JitCompileOptions { Backend = backend });

        Assert.Equal(0, checkSideEffect(false));
        Assert.Equal(99, checkSideEffect(true));
    }

    [Theory]
    [MemberData(nameof(AllBackends))]
    public void CompoundAssignments_PrePostIncDec_AndMutatedParameters(JitBackendKind backend)
    {
        var x = JitExpression.Parameter(JitType.Int32, "x");
        var a = JitExpression.Variable(JitType.Int32, "a");
        var b = JitExpression.Variable(JitType.Int32, "b");

        var lambda = JitExpression.Lambda<Func<int, int>>(
            JitExpression.Block(
                [a, b],
                JitExpression.AddAssign(x, 10),         // x = x + 10
                JitExpression.MultiplyAssign(x, 2),     // x *= 2
                JitExpression.Assign(a, JitExpression.PostIncrementAssign(x)), // a = old x, x++
                JitExpression.Assign(b, JitExpression.PreIncrementAssign(x)),  // ++x, b = new x
                JitExpression.SubtractAssign(b, a),     // b = 2
                JitExpression.Add(x, b)),               // x + 2
            x);

        var fn = lambda.CompileDelegate(new JitCompileOptions { Backend = backend });
        // x=5 -> +10=15 -> *2=30 -> a=30, x=31 -> x=32, b=32 -> b=2 -> 32+2=34
        Assert.Equal(34, fn(5));
    }

    [Theory]
    [MemberData(nameof(AllBackends))]
    public void BlockLexicalShadowing_AndLoopReentryZeroInit(JitBackendKind backend)
    {
        var n = JitExpression.Parameter(JitType.Int32, "n");
        var outer = JitExpression.Variable(JitType.Int32, "v");
        var sum = JitExpression.Variable(JitType.Int32, "sum");
        var i = JitExpression.Variable(JitType.Int32, "i");

        // Inner block re-declares `outer` (shadowing it!) and relies on zero-init on each iteration
        var body = JitExpression.Block(
            [outer, sum],
            JitExpression.Assign(outer, 100),
            JitExpression.For(
                i, 0, JitExpression.LessThan(i, n), JitExpression.PreIncrementAssign(i),
                JitExpression.Block(
                    [outer],
                    // `outer` here is freshly zeroed on every iteration!
                    JitExpression.AddAssign(outer, i),
                    JitExpression.AddAssign(sum, outer))),
            outer + sum); // outer is still 100!

        var fn = JitExpression.Func<int, int>(body, n).CompileDelegate(new JitCompileOptions { Backend = backend });
        Assert.Equal(100 + 10, fn(5)); // 0+1+2+3+4 = 10
    }

    [Theory]
    [MemberData(nameof(AllBackends))]
    public void Loop_ValuedBreak_Continue_While_AndFuelExhaustion(JitBackendKind backend)
    {
        var limit = JitExpression.Parameter(JitType.Int32, "limit");
        var i = JitExpression.Variable(JitType.Int32, "i");
        var acc = JitExpression.Variable(JitType.Int32, "acc");
        var brk = JitExpression.Label(JitType.Int32, "break");
        var cont = JitExpression.Label("continue");

        // Sum odd numbers < limit using Loop with valued BreakLabel and ContinueLabel
        var loopExpr = JitExpression.Block(
            [i, acc],
            JitExpression.Loop(
                JitExpression.Block(
                    JitExpression.IfThen(JitExpression.GreaterThanOrEqual(i, limit), JitExpression.Break(brk, acc)),
                    JitExpression.PreIncrementAssign(i),
                    JitExpression.IfThen(JitExpression.Equal(i % 2, 0), JitExpression.Continue(cont)),
                    JitExpression.AddAssign(acc, i)),
                breakLabel: brk,
                continueLabel: cont,
                fuelPerIteration: 1));

        var opts = new JitCompileOptions { Backend = backend, ExecutionOptions = new ExecutionOptions { Fuel = 50 } };
        var fn = JitExpression.Func<int, int>(loopExpr, limit).CompileDelegate(opts);

        Assert.Equal(1 + 3 + 5 + 7 + 9, fn(10));

        // Exceeding fuel traps cleanly without hanging
        var trap = Assert.Throws<JitTrapException>(() => fn(1000));
        Assert.Equal(TrapKind.FuelExhausted, trap.Trap);
    }

    [Theory]
    [MemberData(nameof(AllBackends))]
    public void Switch_DenseJumpTable_AndSparseCompareChain_ValuedAndVoid(JitBackendKind backend)
    {
        var k = JitExpression.Parameter(JitType.Int32, "k");

        // Dense non-zero-based valued switch (keys 10..14 -> normalized to jump table!)
        var dense = JitExpression.Func<int, int>(
            JitExpression.Switch(
                k,
                JitExpression.Constant(-1),
                JitExpression.SwitchCase(100, 10),
                JitExpression.SwitchCase(200, 11, 12),
                JitExpression.SwitchCase(400, 14)),
            k).CompileDelegate(new JitCompileOptions { Backend = backend });

        Assert.Equal(100, dense(10));
        Assert.Equal(200, dense(11));
        Assert.Equal(200, dense(12));
        Assert.Equal(-1, dense(13));
        Assert.Equal(400, dense(14));
        Assert.Equal(-1, dense(0));

        // Sparse valued switch (span > 256 -> compare chain)
        var sparse = JitExpression.Func<int, int>(
            JitExpression.Switch(
                k,
                JitExpression.Constant(0),
                JitExpression.SwitchCase(1, -5000),
                JitExpression.SwitchCase(2, 100_000)),
            k).CompileDelegate(new JitCompileOptions { Backend = backend });

        Assert.Equal(1, sparse(-5000));
        Assert.Equal(2, sparse(100_000));
        Assert.Equal(0, sparse(42));
    }

    [Theory]
    [MemberData(nameof(AllBackends))]
    public void DirectEarlyReturn_ValuedLabelGoto_AndExplicitTrap(JitBackendKind backend)
    {
        var x = JitExpression.Parameter(JitType.Int32, "x");
        var lblDone = JitExpression.Label(JitType.Int32, "done");

        // Negative -> Trap; 0 -> early Return(42); even -> Goto(done, x * 2); odd -> fallthrough defaultValue x + 1
        var body = JitExpression.Block(
            JitExpression.IfThen(JitExpression.LessThan(x, 0), JitExpression.Trap(TrapKind.ExplicitTrap)),
            JitExpression.IfThen(JitExpression.Equal(x, 0), JitExpression.Return(JitExpression.Constant(42))),
            JitExpression.IfThen(JitExpression.Equal(x % 2, 0), JitExpression.Goto(lblDone, x * 2)),
            JitExpression.Label(lblDone, x + 1));

        var fn = JitExpression.Func<int, int>(body, x).CompileDelegate(new JitCompileOptions { Backend = backend });
        Assert.Equal(42, fn(0));
        Assert.Equal(12, fn(6));
        Assert.Equal(8, fn(7));
        var ex = Assert.Throws<JitTrapException>(() => fn(-1));
        Assert.Equal(TrapKind.ExplicitTrap, ex.Trap);
    }

    [Theory]
    [MemberData(nameof(AllBackends))]
    public void ProgramBuilder_Recursion_HostHelpers_AndHostExceptionPropagation(JitBackendKind backend)
    {
        var program = new JitProgramBuilder();
        var hSin = program.AddHelper(Math.Sin, "sin");
        var hThrow = program.AddHelper(x => x == 1337 ? throw new InvalidOperationException("expr-boom") : x * 3, "tripleOrThrow");

        var fib = program.DeclareFunction("fib", JitType.Int64, JitType.Int32);
        var n = JitExpression.Parameter(JitType.Int32, "n");
        program.DefineFunction(fib, JitExpression.Lambda(
            JitExpression.Condition(
                JitExpression.LessThanOrEqual(n, 1),
                JitExpression.Convert(n, JitType.Int64),
                JitExpression.Call(fib, n - 1) + JitExpression.Call(fib, n - 2)),
            n));

        var x = JitExpression.Parameter(JitType.Double, "x");
        program.DefineFunction("sin_plus_one", JitExpression.Lambda(
            JitExpression.Call(hSin, x) + 1.0,
            x));

        var v = JitExpression.Parameter(JitType.Int32, "v");
        program.DefineFunction("call_helper", JitExpression.Lambda(
            JitExpression.Call(hThrow, v),
            v));

        using var module = program.Compile(backend);
        Assert.Equal(55L, module.GetFunction("fib").InvokeI64(10));
        Assert.Equal(2.0, module.GetFunction("sin_plus_one").InvokeF64(Math.PI / 2), precision: 12);
        Assert.Equal(30, module.GetFunction("call_helper").InvokeI32(10));

        var thrown = Assert.Throws<InvalidOperationException>(() => module.GetFunction("call_helper").InvokeI32(1337));
        Assert.Equal("expr-boom", thrown.Message);
    }

    [Theory]
    [MemberData(nameof(AllBackends))]
    public void Buffers_UsingWindow_ConstData_AndSimdScans(JitBackendKind backend)
    {
        var buf = new BufferId(0);

        // 1) Hoisted UsingWindow reading & writing a byte buffer
        var off = JitExpression.Parameter(JitType.Int32, "off");
        var winExpr = JitExpression.Lambda(
            "window_rw",
            JitExpression.UsingWindow(buf, off, byteLength: 8, writable: true, w =>
                JitExpression.Block(
                    JitExpression.WindowStoreInt32(w, 4, JitExpression.WindowLoadInt32(w, 0) * 3),
                    JitExpression.WindowLoadInt32(w, 4))),
            [off]);

        using var compiledWin = winExpr.Compile(new JitCompileOptions { Backend = backend });
        byte[] data = new byte[16];
        BinaryPrimitives.WriteInt32LittleEndian(data.AsSpan(4, 4), 14);

        int res = compiledWin.InvokeInt32(data.AsSpan(), 4);
        Assert.Equal(42, res);
        Assert.Equal(42, BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(8, 4)));

        // Passing read-only buffer to writable window traps ReadOnlyBuffer
        var roTrap = Assert.Throws<JitTrapException>(() => compiledWin.InvokeInt32((ReadOnlySpan<byte>)data, 4));
        Assert.Equal(TrapKind.ReadOnlyBuffer, roTrap.Trap);

        // 2) SIMD bitmap scan via JitProgramBuilder + AddAsciiBitmapRanges
        var program = new JitProgramBuilder();
        var digitsBmp = program.AddAsciiBitmapRanges(('0', '9'));
        var start = JitExpression.Parameter(JitType.Int32, "start");
        var pos = JitExpression.Variable(JitType.Int32, "pos");
        program.DefineFunction("first_digit_run_len", JitExpression.Lambda(
            JitExpression.Block(
                [pos],
                JitExpression.Assign(pos, JitExpression.FindCharBitmap(buf, start, digitsBmp)),
                JitExpression.Condition(
                    JitExpression.LessThan(pos, 0),
                    0,
                    JitExpression.SkipCharBitmap(buf, pos, digitsBmp) - pos)),
            start));

        using var scanMod = program.Compile(backend);
        using var sess = scanMod.CreateSession("first_digit_run_len");
        Assert.Equal(5, (int)sess.InvokeWithReadOnlyChars("hello world 12345 foo".AsSpan(), 0));
        Assert.Equal(0, (int)sess.InvokeWithReadOnlyChars("no digits here!".AsSpan(), 0));
    }

    [Fact]
    public void ExpressionVisitor_RewritesTreeAndPreservesUnchangedNodes()
    {
        var x = JitExpression.Parameter(JitType.Int32, "x");
        var y = JitExpression.Parameter(JitType.Int32, "y");
        var tree = JitExpression.Func<int, int, int>((x + 2) * (y + 3), x, y);

        // Identity visitor preserves reference equality
        var identity = new IdentityVisitor();
        Assert.Same(tree, identity.Visit(tree));

        // Constant-doubling visitor rewrites all Int32 constants
        var doubler = new DoubleIntConstantsVisitor();
        var rewritten = (JitLambdaExpression<Func<int, int, int>>)doubler.Visit(tree)!;
        Assert.NotSame(tree, rewritten);

        var origFn = tree.CompileDelegate();
        var newFn = rewritten.CompileDelegate();
        // Original: (1 + 2) * (1 + 3) = 12; Rewritten: (1 + 4) * (1 + 6) = 35
        Assert.Equal(12, origFn(1, 1));
        Assert.Equal(35, newFn(1, 1));
    }

    [Fact]
    public void Validation_RejectsInvalidTypesUnboundVariablesAndLeakedWindows()
    {
        var i = JitExpression.Parameter(JitType.Int32, "i");
        var d = JitExpression.Parameter(JitType.Double, "d");

        // Type mismatch on binary add
        Assert.Throws<ArgumentException>(() => JitExpression.Add(i, d));
        // Duplicate switch case
        Assert.Throws<ArgumentException>(() => JitExpression.Switch(i, 0, JitExpression.SwitchCase(1, 5), JitExpression.SwitchCase(2, 5)));
        // Unbound variable in lambda
        Assert.Throws<InvalidOperationException>(() => JitExpression.Func<int, int>(i + JitExpression.Variable(JitType.Int32, "unbound"), i).Compile());
        // Undefined label target
        var missingLbl = JitExpression.Label("missing");
        Assert.Throws<InvalidOperationException>(() => JitExpression.Action(JitExpression.Goto(missingLbl)).Compile());

        // Window variable leaked outside UsingWindow scope
        JitParameterExpression? leakedWin = null;
        var scope = JitExpression.UsingWindow(new BufferId(0), 0, 8, writable: false, w =>
        {
            leakedWin = w;
            return JitExpression.WindowLoadInt32(w, 0);
        });
        var badLambda = JitExpression.Lambda(JitExpression.Block(scope, JitExpression.WindowLoadInt32(leakedWin!, 0)));
        Assert.Throws<InvalidOperationException>(() => badLambda.Compile());

        // Factory validation error branches
        Assert.Throws<ArgumentException>(() => JitExpression.Default(JitType.BufferWindow));
        Assert.Throws<ArgumentException>(() => JitExpression.Parameter(JitType.Void));
        Assert.Throws<ArgumentException>(() => JitExpression.Parameter(JitType.BufferWindow));
        Assert.Throws<ArgumentException>(() => JitExpression.Label(JitType.BufferWindow));
        Assert.Throws<ArgumentException>(() => JitExpression.Negate(JitExpression.Constant(true)));
        Assert.Throws<ArgumentException>(() => JitExpression.UnaryPlus(JitExpression.Constant(true)));
        Assert.Throws<ArgumentException>(() => JitExpression.OnesComplement(d));
        Assert.Throws<ArgumentException>(() => JitExpression.Not(d));
        Assert.Throws<ArgumentException>(() => JitExpression.Modulo(d, d));
        Assert.Throws<ArgumentException>(() => JitExpression.And(d, d));
        Assert.Throws<ArgumentException>(() => JitExpression.LeftShift(d, d));
        Assert.Throws<ArgumentException>(() => JitExpression.Equal(i, d));
        Assert.Throws<ArgumentException>(() => JitExpression.LessThan(JitExpression.Constant(true), JitExpression.Constant(false)));
        Assert.Throws<ArgumentException>(() => JitExpression.Convert(JitExpression.Empty(), JitType.Int32));
        Assert.Throws<ArgumentException>(() => JitExpression.Convert(i, JitType.Void));
        Assert.Throws<ArgumentException>(() => JitExpression.AddAssign(JitExpression.Variable(JitType.Bool), JitExpression.Constant(true)));
        Assert.Throws<ArgumentException>(() => JitExpression.ModuloAssign(d, d));
        Assert.Throws<ArgumentException>(() => JitExpression.AndAssign(d, d));
        Assert.Throws<ArgumentException>(() => JitExpression.LeftShiftAssign(d, d));
        Assert.Throws<ArgumentException>(() => JitExpression.PreIncrementAssign(JitExpression.Variable(JitType.Bool)));
        Assert.Throws<ArgumentException>(() => JitExpression.Block());
        Assert.Throws<ArgumentException>(() => JitExpression.Block([i, i], i));
        Assert.Throws<ArgumentException>(() => JitExpression.Block(JitType.Double, [], [i]));
        Assert.Throws<ArgumentException>(() => JitExpression.Block(JitType.BufferWindow, [], [i]));
        Assert.Throws<ArgumentException>(() => JitExpression.Condition(JitExpression.Constant(true), i, d));
        Assert.Throws<ArgumentException>(() => JitExpression.Condition(JitExpression.Constant(true), i, i, JitType.Double));
        Assert.Throws<ArgumentException>(() => JitExpression.Condition(JitExpression.Constant(true), i, i, JitType.BufferWindow));
        Assert.Throws<ArgumentException>(() => JitExpression.Loop(JitExpression.Empty(), continueLabel: JitExpression.Label(JitType.Int32)));
        Assert.Throws<ArgumentOutOfRangeException>(() => JitExpression.Loop(JitExpression.Empty(), fuelPerIteration: -1));
        Assert.Throws<ArgumentException>(() => JitExpression.While(JitExpression.Constant(true), JitExpression.Empty(), breakLabel: JitExpression.Label(JitType.Int32)));
        Assert.Throws<ArgumentException>(() => JitExpression.While(JitExpression.Constant(true), JitExpression.Empty(), continueLabel: JitExpression.Label(JitType.Int32)));
        Assert.Throws<ArgumentOutOfRangeException>(() => JitExpression.While(JitExpression.Constant(true), JitExpression.Empty(), fuelPerIteration: -1));
        Assert.Throws<ArgumentException>(() => JitExpression.For(i, 0, JitExpression.Constant(true), JitExpression.Empty(), JitExpression.Empty(), breakLabel: JitExpression.Label(JitType.Int32)));
        Assert.Throws<ArgumentException>(() => JitExpression.For(i, 0, JitExpression.Constant(true), JitExpression.Empty(), JitExpression.Empty(), continueLabel: JitExpression.Label(JitType.Int32)));
        Assert.Throws<ArgumentOutOfRangeException>(() => JitExpression.For(i, 0, JitExpression.Constant(true), JitExpression.Empty(), JitExpression.Empty(), fuelPerIteration: -1));
        Assert.Throws<ArgumentException>(() => JitExpression.SwitchCase(i));
        Assert.Throws<ArgumentException>(() => JitExpression.SwitchCase(i, 1, 1));
        Assert.Throws<ArgumentException>(() => JitExpression.Switch(i, 0));
        Assert.Throws<ArgumentException>(() => JitExpression.Switch(i, 0.0, JitExpression.SwitchCase(i, 1)));
        Assert.Throws<ArgumentException>(() => JitExpression.Goto(JitExpression.Label(), 1));
        Assert.Throws<ArgumentException>(() => JitExpression.Goto(JitExpression.Label(JitType.Int32)));
        Assert.Throws<ArgumentException>(() => JitExpression.Goto(JitExpression.Label(JitType.Int32), 1.0));
        Assert.Throws<ArgumentException>(() => JitExpression.Goto(JitExpression.Label(), null, JitType.BufferWindow));
        Assert.Throws<ArgumentException>(() => JitExpression.Return(JitType.BufferWindow));
        Assert.Throws<ArgumentException>(() => JitExpression.Return(JitExpression.Empty()));
        Assert.Throws<ArgumentException>(() => JitExpression.Return(i, JitType.BufferWindow));
        Assert.Throws<ArgumentException>(() => JitExpression.Label(JitExpression.Label(), 1));
        Assert.Throws<ArgumentException>(() => JitExpression.Label(JitExpression.Label(JitType.Int32), 1.0));
        Assert.Throws<ArgumentException>(() => JitExpression.Trap(TrapKind.None));
        Assert.Throws<ArgumentException>(() => JitExpression.Trap(TrapKind.ExplicitTrap, JitType.BufferWindow));
        Assert.Throws<ArgumentOutOfRangeException>(() => JitExpression.CheckFuel(0));
        Assert.Throws<ArgumentOutOfRangeException>(() => JitExpression.Helper(new HelperId(-1), JitType.Int32));
        Assert.Throws<ArgumentException>(() => JitExpression.Helper(new HelperId(0), JitType.BufferWindow));
        Assert.Throws<ArgumentException>(() => JitExpression.Helper(new HelperId(0), JitType.Int32, JitType.Int32, JitType.Int32, JitType.Int32, JitType.Int32, JitType.Int32));
        Assert.Throws<ArgumentException>(() => JitExpression.Helper(new HelperId(0), JitType.Int32, JitType.Void));
        Assert.Throws<ArgumentOutOfRangeException>(() => JitExpression.BufferLength(new BufferId(-1)));
        Assert.Throws<ArgumentOutOfRangeException>(() => JitExpression.BufferLoadInt32(new BufferId(-1), 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => JitExpression.BufferStoreInt32(new BufferId(-1), 0, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => JitExpression.UsingWindow(new BufferId(-1), 0, 8, false, _ => 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => JitExpression.UsingWindow(new BufferId(0), 0, 0, false, _ => 0));
        Assert.Throws<ArgumentException>(() => JitExpression.UsingWindow(new BufferId(0), 0, 8, false, w => w));
        Assert.Throws<ArgumentException>(() => JitExpression.WindowLoadInt32(i, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => JitExpression.WindowLoadInt32(leakedWin!, -1));
        Assert.Throws<ArgumentException>(() => JitExpression.WindowStoreInt32(i, 0, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => JitExpression.WindowStoreInt32(leakedWin!, -1, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => JitExpression.DataLength(new DataId(-1)));
        Assert.Throws<ArgumentOutOfRangeException>(() => JitExpression.DataLoadUInt8(new DataId(-1), 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => JitExpression.MatchBytes(new BufferId(-1), 0, new DataId(0), 0, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => JitExpression.MatchBytes(new BufferId(0), 0, new DataId(-1), 0, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => JitExpression.FindChar(new BufferId(-1), 0, 'a'));
        Assert.Throws<ArgumentOutOfRangeException>(() => JitExpression.FindCharRange(new BufferId(-1), 0, 'a', 'z'));
        Assert.Throws<ArgumentOutOfRangeException>(() => JitExpression.FindCharBitmap(new BufferId(-1), 0, new DataId(0)));
        Assert.Throws<ArgumentOutOfRangeException>(() => JitExpression.FindCharBitmap(new BufferId(0), 0, new DataId(-1)));
        Assert.Throws<ArgumentOutOfRangeException>(() => JitExpression.SkipCharRange(new BufferId(-1), 0, 'a', 'z'));
        Assert.Throws<ArgumentOutOfRangeException>(() => JitExpression.SkipCharBitmap(new BufferId(-1), 0, new DataId(0)));
        Assert.Throws<ArgumentOutOfRangeException>(() => JitExpression.SkipCharBitmap(new BufferId(0), 0, new DataId(-1)));
        Assert.Throws<ArgumentOutOfRangeException>(() => JitExpression.FindByte(new BufferId(-1), 0, 0));
        Assert.Throws<ArgumentException>(() => JitExpression.Lambda(i, i, i));
        Assert.Throws<ArgumentException>(() => JitExpression.Lambda(i, i, JitExpression.Parameter(JitType.Int32), JitExpression.Parameter(JitType.Int32), JitExpression.Parameter(JitType.Int32), JitExpression.Parameter(JitType.Int32)));
        Assert.Throws<ArgumentException>(() => JitExpression.Func<int, double>(i, i));
        Assert.Throws<ArgumentException>(() => JitExpression.Func<int, int>(i, d));
        Assert.Throws<NotSupportedException>(() => JitExpression.Func<string, int>(i, i));
        Assert.Throws<NotSupportedException>(() => JitExpression.Lambda<Func<bool, int, long, double, double>>(d, JitExpression.Parameter(JitType.Bool), i, JitExpression.Parameter(JitType.Int64), d));

        // Nested lambda rejected during lowering
        var nested = JitExpression.Lambda(JitExpression.Lambda(1));
        Assert.Throws<NotSupportedException>(() => nested.Compile());

        // Duplicate label rejected during lowering
        var dupLbl = JitExpression.Label("dup");
        var dupLambda = JitExpression.Action(JitExpression.Block(JitExpression.Label(dupLbl), JitExpression.Label(dupLbl)));
        Assert.Throws<InvalidOperationException>(() => dupLambda.Compile());

        // Return type mismatch in direct Return(value)
        Assert.Throws<InvalidOperationException>(() => JitExpression.Func<int>(JitExpression.Block(JitExpression.Return(), 0)).Compile());
        Assert.Throws<InvalidOperationException>(() => JitExpression.Func<int>(JitExpression.Block(JitExpression.Return(1.5), 0)).Compile());

        // Constant accessors on wrong type
        var cInt = JitExpression.Constant(42);
        Assert.Equal(42, cInt.Int32Value);
        Assert.Throws<InvalidOperationException>(() => cInt.BoolValue);
        Assert.Throws<InvalidOperationException>(() => cInt.Int64Value);
        Assert.Throws<InvalidOperationException>(() => cInt.DoubleValue);
        Assert.True(JitExpression.Constant(true).BoolValue);
        Assert.Equal(9L, JitExpression.Constant(9L).Int64Value);
        Assert.Equal(2.5, JitExpression.Constant(2.5).DoubleValue);
        Assert.Throws<InvalidOperationException>(() => JitExpression.Constant(true).Int32Value);
    }

    [Theory]
    [MemberData(nameof(AllBackends))]
    public void AllScalarOps_Int64_Double_Bool_AndAll12Conversions(JitBackendKind backend)
    {
        var opts = new JitCompileOptions { Backend = backend };

        // Int64 full operator suite (arithmetic, unary, bitwise, shifts, comparisons)
        var a64 = JitExpression.Parameter(JitType.Int64, "a");
        var b64 = JitExpression.Parameter(JitType.Int64, "b");
        var i64Ops = JitExpression.Func<long, long, long>(
            ((+a64) + (-b64) * 2L - (a64 / b64) + (a64 % b64))
            ^ ((~a64) & (b64 | 0xFFL))
            ^ JitExpression.LeftShift(b64, 2L)
            ^ JitExpression.RightShift(a64, 1L)
            ^ JitExpression.UnsignedRightShift(a64, 3L)
            + JitExpression.Condition(JitExpression.Equal(a64, b64), 1L, 0L)
            + JitExpression.Condition(JitExpression.NotEqual(a64, b64), 2L, 0L)
            + JitExpression.Condition(JitExpression.LessThan(a64, b64), 4L, 0L)
            + JitExpression.Condition(JitExpression.LessThanOrEqual(a64, b64), 8L, 0L)
            + JitExpression.Condition(JitExpression.GreaterThan(a64, b64), 16L, 0L)
            + JitExpression.Condition(JitExpression.GreaterThanOrEqual(a64, b64), 32L, 0L),
            a64, b64).CompileDelegate(opts);

        long x = 100L, y = 7L;
        long exp64 = ((+x) + (-y) * 2L - (x / y) + (x % y))
            ^ ((~x) & (y | 0xFFL))
            ^ (y << 2)
            ^ (x >> 1)
            ^ ((x >>> 3) + 0L + 2L + 0L + 0L + 16L + 32L);
        Assert.Equal(exp64, i64Ops(x, y));

        // Int32 full operator suite (including !/~, GtU, all compares)
        var a32 = JitExpression.Parameter(JitType.Int32, "a");
        var b32 = JitExpression.Parameter(JitType.Int32, "b");
        var i32Ops = JitExpression.Func<int, int, int>(
            ((+a32) - (-b32) + (a32 / b32) + (a32 % b32) + (a32 & b32) + (a32 | b32) + (a32 ^ b32))
            + JitExpression.LeftShift(b32, 1) + JitExpression.RightShift(a32, 1) + JitExpression.Not(b32)
            + JitExpression.Condition(JitExpression.GreaterThanUnsigned(a32, b32), 1, 0)
            + JitExpression.Condition(JitExpression.LessThanOrEqual(a32, b32), 2, 0),
            a32, b32).CompileDelegate(opts);
        Assert.Equal(
            (20 - (-3) + (20 / 3) + (20 % 3) + (20 & 3) + (20 | 3) + (20 ^ 3)) + (3 << 1) + (20 >> 1) + (~3) + 1 + 0,
            i32Ops(20, 3));

        // Double full operator & comparison suite
        var d1 = JitExpression.Parameter(JitType.Double, "d1");
        var d2 = JitExpression.Parameter(JitType.Double, "d2");
        var dblOps = JitExpression.Func<double, double, double>(
            (+d1) + (-d2) + (d1 - d2) + (d1 / d2)
            + JitExpression.Condition(JitExpression.Equal(d1, d2), 1.0, 0.0)
            + JitExpression.Condition(JitExpression.NotEqual(d1, d2), 2.0, 0.0)
            + JitExpression.Condition(JitExpression.LessThan(d1, d2), 4.0, 0.0)
            + JitExpression.Condition(JitExpression.LessThanOrEqual(d1, d2), 8.0, 0.0)
            + JitExpression.Condition(JitExpression.GreaterThan(d1, d2), 16.0, 0.0)
            + JitExpression.Condition(JitExpression.GreaterThanOrEqual(d1, d2), 32.0, 0.0),
            d1, d2).CompileDelegate(opts);
        Assert.Equal(10.0 - 4.0 + 6.0 + 2.5 + 2.0 + 16.0 + 32.0, dblOps(10.0, 4.0), precision: 12);

        // Bool operators (!, &, |, ^, ==, !=) + all 12 scalar conversions + identity conversion + Default
        var pB = JitExpression.Parameter(JitType.Bool, "b");
        var pI = JitExpression.Parameter(JitType.Int32, "i");
        var pL = JitExpression.Parameter(JitType.Int64, "l");
        var pD = JitExpression.Parameter(JitType.Double, "d");
        var convFn = JitExpression.Func<bool, int, long, double, int>(
            JitExpression.Convert((!pB) ^ (pB & true) | (pB ^ false), JitType.Int32)
            + JitExpression.Convert(JitExpression.Convert(pB, JitType.Int64), JitType.Int32)
            + JitExpression.Convert(JitExpression.Convert(pB, JitType.Double), JitType.Int32)
            + JitExpression.Convert(JitExpression.Convert(pI, JitType.Bool), JitType.Int32)
            + JitExpression.Convert(JitExpression.Convert(pI, JitType.Int64), JitType.Int32)
            + JitExpression.Convert(JitExpression.Convert(pI, JitType.Double), JitType.Int32)
            + JitExpression.Convert(JitExpression.Convert(pL, JitType.Bool), JitType.Int32)
            + JitExpression.Convert(JitExpression.Convert(pL, JitType.Double), JitType.Int32)
            + JitExpression.Convert(JitExpression.Convert(pD, JitType.Bool), JitType.Int32)
            + JitExpression.Convert(JitExpression.Convert(pD, JitType.Int64), JitType.Int32)
            + JitExpression.Convert(pI, JitType.Int32)
            + JitExpression.Default(JitType.Int32)
            + JitExpression.Convert(JitExpression.Default(JitType.Int64), JitType.Int32)
            + JitExpression.Convert(JitExpression.Default(JitType.Double), JitType.Int32)
            + JitExpression.Convert(JitExpression.Default(JitType.Bool), JitType.Int32),
            pB, pI, pL, pD).CompileDelegate(opts);

        // b=true -> (!true ^ true | true)=1, +1 +1 +1 +3 +3 +1 +4 +1 +5 +3 = 24
        Assert.Equal(24, convFn(true, 3, 4L, 5.9));
    }

    [Theory]
    [MemberData(nameof(AllBackends))]
    public void AllCompoundAssigns_PrePostIncDec_AcrossAllTypes(JitBackendKind backend)
    {
        var opts = new JitCompileOptions { Backend = backend };
        var vi = JitExpression.Variable(JitType.Int32, "vi");
        var vl = JitExpression.Variable(JitType.Int64, "vl");
        var vd = JitExpression.Variable(JitType.Double, "vd");
        var vb = JitExpression.Variable(JitType.Bool, "vb");

        var body = JitExpression.Block(
            [vi, vl, vd, vb],
            JitExpression.Assign(vi, 64),
            JitExpression.DivideAssign(vi, 2),          // 32
            JitExpression.ModuloAssign(vi, 10),         // 2
            JitExpression.LeftShiftAssign(vi, 3),       // 16
            JitExpression.RightShiftAssign(vi, 1),      // 8
            JitExpression.OrAssign(vi, 5),              // 13
            JitExpression.AndAssign(vi, 7),             // 5
            JitExpression.ExclusiveOrAssign(vi, 3),     // 6
            JitExpression.PreDecrementAssign(vi),       // 5
            JitExpression.PostDecrementAssign(vi),      // 4

            JitExpression.Assign(vl, 10L),
            JitExpression.PreIncrementAssign(vl),       // 11
            JitExpression.PostIncrementAssign(vl),      // 12
            JitExpression.PreDecrementAssign(vl),       // 11
            JitExpression.PostDecrementAssign(vl),      // 10

            JitExpression.Assign(vd, 2.5),
            JitExpression.PreIncrementAssign(vd),       // 3.5
            JitExpression.PostDecrementAssign(vd),      // 2.5
            JitExpression.AddAssign(vd, 1.5),           // 4.0

            JitExpression.Assign(vb, true),
            JitExpression.AndAssign(vb, true),
            JitExpression.OrAssign(vb, false),
            JitExpression.ExclusiveOrAssign(vb, false),

            vi + JitExpression.Convert(vl, JitType.Int32) + JitExpression.Convert(vd, JitType.Int32) + JitExpression.Convert(vb, JitType.Int32));

        var fn = JitExpression.Func<int>(body).CompileDelegate(opts);
        Assert.Equal(4 + 10 + 4 + 1, fn());
    }

    [Theory]
    [MemberData(nameof(AllBackends))]
    public void ControlFlowEdgeCases_While_ForBreakContinue_InfiniteLoopFuel_VoidSwitch_AndTerminatingBranches(JitBackendKind backend)
    {
        var opts = new JitCompileOptions { Backend = backend, ExecutionOptions = new ExecutionOptions { Fuel = 50 } };

        // 1) While with break, continue, and fuel
        var n = JitExpression.Parameter(JitType.Int32, "n");
        var i = JitExpression.Variable(JitType.Int32, "i");
        var acc = JitExpression.Variable(JitType.Int32, "acc");
        var wBrk = JitExpression.Label("w_brk");
        var wCont = JitExpression.Label("w_cont");

        var whileFn = JitExpression.Func<int, int>(
            JitExpression.Block(
                [i, acc],
                JitExpression.While(
                    JitExpression.LessThan(i, n),
                    JitExpression.Block(
                        JitExpression.PreIncrementAssign(i),
                        JitExpression.IfThen(JitExpression.Equal(i, 3), JitExpression.Continue(wCont)),
                        JitExpression.IfThen(JitExpression.Equal(i, 7), JitExpression.Break(wBrk)),
                        JitExpression.AddAssign(acc, i)),
                    breakLabel: wBrk, continueLabel: wCont, fuelPerIteration: 1),
                acc),
            n).CompileDelegate(opts);
        // i=1,2, (skip 3), 4,5,6, (break at 7) => 1+2+4+5+6 = 18
        Assert.Equal(18, whileFn(20));

        // 2) For with explicit break + continue (continue jumps to Step!)
        var fBrk = JitExpression.Label("f_brk");
        var fCont = JitExpression.Label("f_cont");
        var forFn = JitExpression.Func<int, int>(
            JitExpression.Block(
                [acc],
                JitExpression.For(
                    i, 0, JitExpression.LessThan(i, n), JitExpression.PreIncrementAssign(i),
                    JitExpression.Block(
                        JitExpression.IfThen(JitExpression.Equal(i, 2), JitExpression.Continue(fCont)),
                        JitExpression.IfThen(JitExpression.Equal(i, 5), JitExpression.Break(fBrk)),
                        JitExpression.AddAssign(acc, i)),
                    breakLabel: fBrk, continueLabel: fCont, fuelPerIteration: 1),
                acc),
            n).CompileDelegate(opts);
        // i=0,1,(skip 2),3,4,(break at 5) => 0+1+3+4 = 8
        Assert.Equal(8, forFn(10));

        // 3) Infinite Loop with no break label -> traps FuelExhausted cleanly!
        var infFn = JitExpression.Action(
            JitExpression.Loop(JitExpression.CheckFuel(2), fuelPerIteration: 1))
            .CompileDelegate(opts);
        Assert.Equal(TrapKind.FuelExhausted, Assert.Throws<JitTrapException>(() => infFn()).Trap);

        // 4) Void Switch + IfThenElse + both branches returning early + void AndAlso/OrElse + Label Return
        var retLbl = JitExpression.Label(JitType.Int32, "ret");
        var swFn = JitExpression.Func<int, int>(
            JitExpression.Block(
                [acc],
                JitExpression.AndAlso(JitExpression.GreaterThan(n, 0), JitExpression.Equal(JitExpression.Assign(acc, 1), 1)),
                JitExpression.OrElse(JitExpression.Equal(n, 99), JitExpression.Equal(JitExpression.AddAssign(acc, 2), 3)),
                JitExpression.Switch(
                    n,
                    defaultBody: null,
                    JitExpression.SwitchCase(JitExpression.AddAssign(acc, 10), 1),
                    JitExpression.SwitchCase(JitExpression.Return(retLbl, 777), 2)),
                JitExpression.IfThenElse(
                    JitExpression.Equal(n, 3),
                    JitExpression.Return(JitExpression.Constant(333)),
                    JitExpression.Return(JitExpression.Constant(100) + acc)),
                JitExpression.Label(retLbl, 0)),
            n).CompileDelegate(opts);

        Assert.Equal(113, swFn(1));  // acc=1+2+10=13 -> 113
        Assert.Equal(777, swFn(2));  // jumped to retLbl=777
        Assert.Equal(333, swFn(3));  // early return 333
        Assert.Equal(101, swFn(99)); // OrElse short-circuited! acc=1 -> 101

        // 5) Direct void Return()
        var voidRet = JitExpression.Action<int>(
            JitExpression.Block(
                JitExpression.IfThen(JitExpression.Equal(n, 0), JitExpression.Return()),
                JitExpression.Trap(TrapKind.ExplicitTrap)),
            n).CompileDelegate(opts);
        voidRet(0);
        Assert.Equal(TrapKind.ExplicitTrap, Assert.Throws<JitTrapException>(() => voidRet(1)).Trap);
    }

    [Theory]
    [MemberData(nameof(AllBackends))]
    public void AllDelegateBinders_CompiledExpressionMethods_AndStandaloneOptions(JitBackendKind backend)
    {
        var opts = new JitCompileOptions { Backend = backend };
        var pb = JitExpression.Parameter(JitType.Bool, "b");
        var pi = JitExpression.Parameter(JitType.Int32, "i");
        var pi2 = JitExpression.Parameter(JitType.Int32, "i2");
        var pi3 = JitExpression.Parameter(JitType.Int32, "i3");
        var pi4 = JitExpression.Parameter(JitType.Int32, "i4");
        var pl = JitExpression.Parameter(JitType.Int64, "l");
        var pl2 = JitExpression.Parameter(JitType.Int64, "l2");
        var pl3 = JitExpression.Parameter(JitType.Int64, "l3");
        var pl4 = JitExpression.Parameter(JitType.Int64, "l4");
        var pd = JitExpression.Parameter(JitType.Double, "d");
        var pd2 = JitExpression.Parameter(JitType.Double, "d2");
        var pd3 = JitExpression.Parameter(JitType.Double, "d3");
        var pd4 = JitExpression.Parameter(JitType.Double, "d4");

        // Zero-reflection Lambda<TDelegate> binder coverage
        Assert.True(JitExpression.Lambda<Func<bool>>(true).CompileDelegate(opts)());
        Assert.Equal(7, JitExpression.Lambda<Func<int>>(7).CompileDelegate(opts)());
        Assert.Equal(8L, JitExpression.Lambda<Func<long>>(8L).CompileDelegate(opts)());
        Assert.Equal(9.5, JitExpression.Lambda<Func<double>>(9.5).CompileDelegate(opts)());
        JitExpression.Lambda<Action>(JitExpression.Empty()).CompileDelegate(opts)();

        JitExpression.Lambda<Action<bool>>(JitExpression.Empty(), pb).CompileDelegate(opts)(true);
        JitExpression.Lambda<Action<int>>(JitExpression.Empty(), pi).CompileDelegate(opts)(1);
        JitExpression.Lambda<Action<long>>(JitExpression.Empty(), pl).CompileDelegate(opts)(1L);
        JitExpression.Lambda<Action<double>>(JitExpression.Empty(), pd).CompileDelegate(opts)(1.0);
        JitExpression.Lambda<Action<int, int>>(JitExpression.Empty(), pi, pi2).CompileDelegate(opts)(1, 2);
        JitExpression.Lambda<Action<long, long>>(JitExpression.Empty(), pl, pl2).CompileDelegate(opts)(1L, 2L);
        JitExpression.Lambda<Action<double, double>>(JitExpression.Empty(), pd, pd2).CompileDelegate(opts)(1.0, 2.0);

        Assert.False(JitExpression.Lambda<Func<bool, bool>>(!pb, pb).CompileDelegate(opts)(true));
        Assert.Equal(6, JitExpression.Lambda<Func<int, int>>(pi + 1, pi).CompileDelegate(opts)(5));
        Assert.Equal(5L, JitExpression.Lambda<Func<int, long>>(JitExpression.Convert(pi, JitType.Int64), pi).CompileDelegate(opts)(5));
        Assert.Equal(5.0, JitExpression.Lambda<Func<int, double>>(JitExpression.Convert(pi, JitType.Double), pi).CompileDelegate(opts)(5));
        Assert.True(JitExpression.Lambda<Func<int, bool>>(JitExpression.GreaterThan(pi, 0), pi).CompileDelegate(opts)(5));
        Assert.Equal(11L, JitExpression.Lambda<Func<long, long>>(pl + 1L, pl).CompileDelegate(opts)(10L));
        Assert.Equal(10, JitExpression.Lambda<Func<long, int>>(JitExpression.Convert(pl, JitType.Int32), pl).CompileDelegate(opts)(10L));
        Assert.Equal(10.0, JitExpression.Lambda<Func<long, double>>(JitExpression.Convert(pl, JitType.Double), pl).CompileDelegate(opts)(10L));
        Assert.True(JitExpression.Lambda<Func<long, bool>>(JitExpression.GreaterThan(pl, 0L), pl).CompileDelegate(opts)(10L));
        Assert.Equal(4.0, JitExpression.Lambda<Func<double, double>>(pd * 2.0, pd).CompileDelegate(opts)(2.0));
        Assert.Equal(2, JitExpression.Lambda<Func<double, int>>(JitExpression.Convert(pd, JitType.Int32), pd).CompileDelegate(opts)(2.9));
        Assert.Equal(2L, JitExpression.Lambda<Func<double, long>>(JitExpression.Convert(pd, JitType.Int64), pd).CompileDelegate(opts)(2.9));
        Assert.True(JitExpression.Lambda<Func<double, bool>>(JitExpression.GreaterThan(pd, 0.0), pd).CompileDelegate(opts)(2.0));

        Assert.True(JitExpression.Lambda<Func<bool, bool, bool>>(JitExpression.AndAlso(pb, JitExpression.Constant(true)), pb, JitExpression.Parameter(JitType.Bool)).CompileDelegate(opts)(true, false));
        Assert.Equal(7, JitExpression.Lambda<Func<int, int, int>>(pi + pi2, pi, pi2).CompileDelegate(opts)(3, 4));
        Assert.Equal(7L, JitExpression.Lambda<Func<int, int, long>>(JitExpression.Convert(pi + pi2, JitType.Int64), pi, pi2).CompileDelegate(opts)(3, 4));
        Assert.Equal(7.0, JitExpression.Lambda<Func<int, int, double>>(JitExpression.Convert(pi + pi2, JitType.Double), pi, pi2).CompileDelegate(opts)(3, 4));
        Assert.True(JitExpression.Lambda<Func<int, int, bool>>(JitExpression.LessThan(pi, pi2), pi, pi2).CompileDelegate(opts)(3, 4));
        Assert.Equal(7L, JitExpression.Lambda<Func<long, long, long>>(pl + pl2, pl, pl2).CompileDelegate(opts)(3L, 4L));
        Assert.True(JitExpression.Lambda<Func<long, long, bool>>(JitExpression.LessThan(pl, pl2), pl, pl2).CompileDelegate(opts)(3L, 4L));
        Assert.True(JitExpression.Lambda<Func<double, double, bool>>(JitExpression.LessThan(pd, pd2), pd, pd2).CompileDelegate(opts)(3.0, 4.0));
        Assert.Equal(12.0, JitExpression.Lambda<Func<double, int, double>>(pd * JitExpression.Convert(pi, JitType.Double), pd, pi).CompileDelegate(opts)(3.0, 4));
        Assert.Equal(7L, JitExpression.Lambda<Func<int, long, long>>(JitExpression.Convert(pi, JitType.Int64) + pl, pi, pl).CompileDelegate(opts)(3, 4L));

        Assert.Equal(6, JitExpression.Lambda<Func<int, int, int, int>>(pi + pi2 + pi3, pi, pi2, pi3).CompileDelegate(opts)(1, 2, 3));
        Assert.True(JitExpression.Lambda<Func<int, int, int, bool>>(JitExpression.Equal(pi + pi2, pi3), pi, pi2, pi3).CompileDelegate(opts)(1, 2, 3));
        Assert.Equal(6L, JitExpression.Lambda<Func<long, long, long, long>>(pl + pl2 + pl3, pl, pl2, pl3).CompileDelegate(opts)(1L, 2L, 3L));
        Assert.Equal(6.0, JitExpression.Lambda<Func<double, double, double, double>>(pd + pd2 + pd3, pd, pd2, pd3).CompileDelegate(opts)(1.0, 2.0, 3.0));
        Assert.True(JitExpression.Lambda<Func<double, double, double, bool>>(JitExpression.Equal(pd + pd2, pd3), pd, pd2, pd3).CompileDelegate(opts)(1.0, 2.0, 3.0));

        Assert.Equal(10, JitExpression.Lambda<Func<int, int, int, int, int>>(pi + pi2 + pi3 + pi4, pi, pi2, pi3, pi4).CompileDelegate(opts)(1, 2, 3, 4));
        Assert.Equal(10L, JitExpression.Lambda<Func<long, long, long, long, long>>(pl + pl2 + pl3 + pl4, pl, pl2, pl3, pl4).CompileDelegate(opts)(1L, 2L, 3L, 4L));
        Assert.Equal(10.0, JitExpression.Lambda<Func<double, double, double, double, double>>(pd + pd2 + pd3 + pd4, pd, pd2, pd3, pd4).CompileDelegate(opts)(1.0, 2.0, 3.0, 4.0));

        // Func & Action arities 0..4
        Assert.Equal(6, JitExpression.Func<int, int, int, int>(pi + pi2 + pi3, pi, pi2, pi3).CompileDelegate(opts)(1, 2, 3));
        JitExpression.Action<int, int>(JitExpression.Empty(), pi, pi2).CompileDelegate(opts)(1, 2);
        JitExpression.Action<int, int, int>(JitExpression.Empty(), pi, pi2, pi3).CompileDelegate(opts)(1, 2, 3);
        JitExpression.Action<int, int, int, int>(JitExpression.Empty(), pi, pi2, pi3, pi4).CompileDelegate(opts)(1, 2, 3, 4);

        // CompiledExpression untyped Invoke* + properties + JitCompileOptions with ConstData & Helpers
        var helpers = new HostHelperRegistry();
        var hId = helpers.RegisterI32(v => v + 100);
        var hSym = JitExpression.Helper(hId, "add100", JitType.Int32, JitType.Int32);
        var standOpts = new JitCompileOptions { Backend = backend, Helpers = helpers, ConstData = ["ABCD"u8.ToArray()] };
        var standLambda = JitExpression.Lambda("stand", JitExpression.Call(hSym, pi) + JitExpression.DataLength(new DataId(0)), pi);
        using (var ce = standLambda.Compile(standOpts))
        {
            Assert.Equal(backend, ce.ActiveBackend);
            Assert.NotNull(ce.Module);
            Assert.NotNull(ce.IrModule);
            Assert.Equal(JitType.Int32, ce.ReturnType);
            Assert.Single(ce.ParameterTypes);
            Assert.False(ce.IsDisposed);
            Assert.Equal(109, ce.InvokeInt32(5));
            Assert.Equal(backend == JitBackendKind.NativeJit, ce.MachineCodeBytes > 0);
        }

        using (var ceVoid = JitExpression.Lambda(JitExpression.Empty()).Compile(opts)) { ceVoid.InvokeVoid(); }
        using (var ceBool = JitExpression.Lambda(JitExpression.GreaterThan(pi, 0), pi).Compile(opts)) { Assert.True(ceBool.InvokeBool(3)); }
        using (var ceLong = JitExpression.Lambda(pl * 2L, pl).Compile(opts)) { Assert.Equal(14L, ceLong.InvokeInt64(7L)); }
    }

    [Theory]
    [MemberData(nameof(AllBackends))]
    public void AllMemoryBufferWindowDataAndSimdScanNodes_EndToEnd(JitBackendKind backend)
    {
        var buf = new BufferId(0);
        var opts = new JitCompileOptions { Backend = backend, ConstData = [[1, 2, 3, 4, 5, 6, 7, 8, (byte)'H', (byte)'i']] };

        // All 5 BufferLoad/BufferStore widths + BufferLength + DataLoadU8/U16/I64
        var rwLambda = JitExpression.Lambda("buf_all", JitExpression.Block(
            JitExpression.BufferStoreUInt8(buf, 0, 0xAB),
            JitExpression.BufferStoreUInt16(buf, 2, 0x1234),
            JitExpression.BufferStoreInt32(buf, 4, 0x01020304),
            JitExpression.BufferStoreInt64(buf, 8, 1234567890123L),
            JitExpression.BufferStoreDouble(buf, 16, 3.5),
            JitExpression.BufferLength(buf)
                + JitExpression.BufferLoadUInt8(buf, 0)
                + JitExpression.BufferLoadUInt16(buf, 2)
                + JitExpression.BufferLoadInt32(buf, 4)
                + JitExpression.Convert(JitExpression.BufferLoadInt64(buf, 8), JitType.Int32)
                + JitExpression.Convert(JitExpression.BufferLoadDouble(buf, 16), JitType.Int32)
                + JitExpression.DataLoadUInt8(new DataId(0), 0)
                + JitExpression.DataLoadUInt16(new DataId(0), 0)
                + JitExpression.Convert(JitExpression.DataLoadInt64(new DataId(0), 0), JitType.Int32)));

        using (var ce = rwLambda.Compile(opts))
        {
            byte[] mem = new byte[32];
            int r = ce.InvokeInt32(mem.AsSpan());
            int expected = 32 + 0xAB + 0x1234 + 0x01020304 + unchecked((int)1234567890123L) + 3
                + 1 + 0x0201 + 0x04030201;
            Assert.Equal(expected, r);
        }

        // All 5 WindowLoad/WindowStore widths
        var winAll = JitExpression.Lambda("win_all",
            JitExpression.UsingWindow(buf, 0, 24, writable: true, w => JitExpression.Block(
                JitExpression.WindowStoreUInt8(w, 0, 7),
                JitExpression.WindowStoreUInt16(w, 2, 300),
                JitExpression.WindowStoreInt32(w, 4, 1000),
                JitExpression.WindowStoreInt64(w, 8, 2000L),
                JitExpression.WindowStoreDouble(w, 16, 4.0),
                JitExpression.WindowLoadUInt8(w, 0)
                    + JitExpression.WindowLoadUInt16(w, 2)
                    + JitExpression.WindowLoadInt32(w, 4)
                    + JitExpression.Convert(JitExpression.WindowLoadInt64(w, 8), JitType.Int32)
                    + JitExpression.Convert(JitExpression.WindowLoadDouble(w, 16), JitType.Int32))));

        using (var ceWin = winAll.Compile(opts))
        {
            byte[] mem = new byte[32];
            Assert.Equal(7 + 300 + 1000 + 2000 + 4, ceWin.InvokeInt32(mem.AsSpan()));
        }

        // MatchBytes, FindChar, FindCharRange, SkipCharRange, FindByte
        var findByteExpr = JitExpression.Lambda("find_byte", JitExpression.FindByte(buf, 0, (byte)'Z'));
        using (var ceFb = findByteExpr.Compile(opts))
            Assert.Equal(3, ceFb.InvokeInt32("abcZef"u8));

        var matchExpr = JitExpression.Lambda("match", JitExpression.MatchBytes(buf, 0, new DataId(0), 8, 2));
        using (var ceM = matchExpr.Compile(opts))
            Assert.True(ceM.InvokeInt32("Hi!"u8) != 0);

        var charScanExpr = JitExpression.Lambda("char_scan",
            JitExpression.FindChar(buf, 0, 'X')
            + JitExpression.FindCharRange(buf, 0, '0', '9')
            + JitExpression.SkipCharRange(buf, 0, 'a', 'z'));
        using (var ceCs = charScanExpr.Compile(opts))
        {
            Assert.Equal(5 + 3 + 3, ceCs.InvokeInt32("abc99X".AsSpan()));
            Assert.True(ceCs.InvokeBool("abc99X".AsSpan()));
        }
    }

    [Fact]
    public void ProgramBuilder_AllHelpers_AsciiBitmap_AndValidationErrors()
    {
        var p = new JitProgramBuilder();
        var dataId = p.AddConstData("XYZ"u8);
        var bmpId = p.AddAsciiBitmap("aeiou");
        var hI32 = p.AddHelper((int v) => v + 1, "inc32");
        var hI64 = p.AddHelper((long v) => v + 2L, "inc64");
        var hF64 = p.AddHelper((double v) => v * 2.0, "dbl");
        var hF64_2 = p.AddHelper((double a, double b) => a + b, "add2");
        var hHost = p.AddHelper(JitType.Int32, [JitType.Int32], (host, args) =>
        {
            var h = host.Handles.Alloc("ok");
            var s = host.Handles.Get<string>(h);
            host.Handles.Free(h);
            return (int)args[0] + s.Length;
        }, "withHost");

        var x = JitExpression.Parameter(JitType.Int32, "x");
        p.DefineFunction("all_helpers", JitExpression.Lambda(
            JitExpression.Call(hI32, x)
            + JitExpression.Convert(JitExpression.Call(hI64, JitExpression.Convert(x, JitType.Int64)), JitType.Int32)
            + JitExpression.Convert(JitExpression.Call(hF64_2, JitExpression.Call(hF64, 1.5), 2.5), JitType.Int32)
            + JitExpression.Call(hHost, x)
            + JitExpression.DataLength(dataId)
            + JitExpression.DataLength(bmpId),
            x));

        using var mod = p.Compile();
        using var sess = mod.CreateSession("all_helpers", handles: new HandleTable());
        // x=5 -> inc32=6, inc64=7, add2(3.0,2.5)=5, withHost=7, dataLen=3, bmpLen=16 => 44
        Assert.Equal(44, sess.InvokeI32(5));

        // Validation errors on JitProgramBuilder
        var bad = new JitProgramBuilder();
        Assert.Throws<ArgumentException>(() => bad.DeclareFunction("w", JitType.BufferWindow));
        Assert.Throws<ArgumentException>(() => bad.DeclareFunction("tooMany", JitType.Int32, JitType.Int32, JitType.Int32, JitType.Int32, JitType.Int32, JitType.Int32));
        Assert.Throws<ArgumentException>(() => bad.DeclareFunction("badP", JitType.Int32, JitType.Void));
        var fSym = bad.DeclareFunction("f", JitType.Int32, JitType.Int32);
        Assert.Throws<InvalidOperationException>(() => bad.ToIrModule()); // undefined
        Assert.Throws<ArgumentException>(() => bad.DefineFunction(fSym, JitExpression.Lambda(1.0, x))); // return mismatch
        Assert.Throws<ArgumentException>(() => bad.DefineFunction(fSym, JitExpression.Lambda(1))); // arity mismatch
        Assert.Throws<ArgumentException>(() => bad.DefineFunction(fSym, JitExpression.Lambda(1, JitExpression.Parameter(JitType.Double)))); // param type mismatch
        bad.DefineFunction(fSym, JitExpression.Lambda(x, x));
        Assert.Throws<InvalidOperationException>(() => bad.DefineFunction(fSym, JitExpression.Lambda(x, x))); // duplicate define
        var other = new JitProgramBuilder();
        var foreignSym = other.DeclareFunction("g", JitType.Int32);
        Assert.Throws<ArgumentException>(() => bad.DefineFunction(foreignSym, JitExpression.Lambda(1)));
        Assert.Throws<ArgumentException>(() => bad.AddHelper(JitType.BufferWindow, [], (_, _) => 0));
        Assert.Throws<ArgumentException>(() => bad.AddHelper(JitType.Int32, [JitType.Void], (_, _) => 0));
    }

    [Fact]
    public void ExpressionVisitor_TraversesAndUpdatesEveryNodeType_AndToStringFormats()
    {
        var pb = new JitProgramBuilder();
        var fnSym = pb.DeclareFunction("helper_fn", JitType.Int32, JitType.Int32);
        var hSym = JitExpression.Helper(new HelperId(0), "h", JitType.Int32, JitType.Int32);
        var buf = new BufferId(0);
        var data = new DataId(0);

        var x = JitExpression.Parameter(JitType.Int32, "x");
        var v = JitExpression.Variable(JitType.Int32, "v");
        var fi = JitExpression.Variable(JitType.Int32, "fi");
        var lbl1 = JitExpression.Label(JitType.Int32, "L1");
        var lblBrk = JitExpression.Label("Lbrk");

        // Build one tree touching EVERY concrete JitExpression node type!
        var bigBody = JitExpression.Block(
            [v],
            JitExpression.Default(JitType.Int32),
            JitExpression.Empty(),
            JitExpression.Assign(v, x + 1),
            JitExpression.UnaryPlus(v),
            JitExpression.Negate(v),
            JitExpression.OnesComplement(v),
            JitExpression.Not(JitExpression.Equal(v, 0)),
            JitExpression.PreIncrementAssign(v),
            JitExpression.PreDecrementAssign(v),
            JitExpression.PostIncrementAssign(v),
            JitExpression.PostDecrementAssign(v),
            JitExpression.Convert(v, JitType.Double),
            JitExpression.AddAssign(v, 1),
            JitExpression.SubtractAssign(v, 1),
            JitExpression.MultiplyAssign(v, 1),
            JitExpression.DivideAssign(v, 1),
            JitExpression.ModuloAssign(v, 2),
            JitExpression.Condition(JitExpression.GreaterThan(v, 0), v, 0),
            JitExpression.Loop(JitExpression.Break(lblBrk), lblBrk),
            JitExpression.While(JitExpression.LessThan(v, 0), JitExpression.CheckFuel(1)),
            JitExpression.For(fi, 0, JitExpression.LessThan(fi, 1), JitExpression.PreIncrementAssign(fi), JitExpression.Empty()),
            JitExpression.Switch(v, 0, JitExpression.SwitchCase(1, 0), JitExpression.SwitchCase(2, 1)),
            JitExpression.IfThen(JitExpression.Equal(v, -99), JitExpression.Goto(lbl1, 5)),
            JitExpression.Label(lbl1, 0),
            JitExpression.IfThen(JitExpression.Equal(v, -98), JitExpression.Trap(TrapKind.ExplicitTrap)),
            JitExpression.Call(fnSym, v),
            JitExpression.Call(hSym, v),
            JitExpression.BufferLength(buf),
            JitExpression.BufferLoadInt32(buf, 0),
            JitExpression.BufferStoreInt32(buf, 0, 1),
            JitExpression.UsingWindow(buf, 0, 8, true, w => JitExpression.Block(
                JitExpression.WindowStoreInt32(w, 0, 1),
                JitExpression.WindowLoadInt32(w, 0))),
            JitExpression.DataLength(data),
            JitExpression.DataLoadUInt8(data, 0),
            JitExpression.FindChar(buf, 0, 'a'),
            JitExpression.MatchBytes(buf, 0, data, 0, 1),
            v);

        var lambda = JitExpression.Lambda("big", bigBody, x);

        // 1) Identity visit preserves reference equality across EVERY node
        var idVisitor = new IdentityVisitor();
        Assert.Same(lambda, idVisitor.Visit(lambda));
        Assert.Null(idVisitor.Visit((JitExpression?)null));

        // 2) Rewriting visitor hits EVERY Update(...) non-identity branch!
        var rewriter = new IncrementIntConstantsVisitor();
        var rewritten = rewriter.Visit(lambda);
        Assert.NotSame(lambda, rewritten);

        // 3) Exercise ToString() & symbol ToString() across all node kinds
        var toStringCollector = new ToStringCollectorVisitor();
        toStringCollector.Visit(lambda);
        Assert.True(toStringCollector.Count > 40);
        Assert.Contains("helper_fn", fnSym.ToString());
        Assert.Contains("h(", hSym.ToString());
        Assert.Contains("L1", lbl1.ToString());
        Assert.Contains("Label", JitExpression.Label().ToString());
        Assert.Contains("var_", JitExpression.Variable(JitType.Int32).ToString());
        Assert.Equal("false", JitExpression.Constant(false).ToString());
        Assert.Equal("5L", JitExpression.Constant(5L).ToString());
        Assert.Contains("1.5", JitExpression.Constant(1.5).ToString());

        // 4) Typed lambda Update fallback when body/param types change
        var typed = JitExpression.Func<int, int>(x + 1, x);
        Assert.Same(typed, typed.Update(typed.Body, typed.Parameters));
        var changedRet = typed.Update(JitExpression.Constant(1.5), typed.Parameters);
        Assert.Equal(JitType.Double, changedRet.ReturnType);
        var changedParam = typed.Update(JitExpression.Constant(1), [JitExpression.Parameter(JitType.Double)]);
        Assert.Equal(JitType.Double, changedParam.Parameters[0].Type);
    }

    private sealed class IdentityVisitor : JitExpressionVisitor { }

    private sealed class DoubleIntConstantsVisitor : JitExpressionVisitor
    {
        protected internal override JitExpression VisitConstant(JitConstantExpression node)
            => node.Type == JitType.Int32 ? JitExpression.Constant(node.Int32Value * 2) : node;
    }

    private sealed class IncrementIntConstantsVisitor : JitExpressionVisitor
    {
        protected internal override JitExpression VisitConstant(JitConstantExpression node)
            => node.Type == JitType.Int32 ? JitExpression.Constant(node.Int32Value + 1) : node;
    }

    private sealed class ToStringCollectorVisitor : JitExpressionVisitor
    {
        public int Count { get; private set; }
        public override JitExpression? Visit(JitExpression? node)
        {
            if (node is not null)
            {
                _ = node.ToString();
                _ = node.NodeType;
                Count++;
            }
            return base.Visit(node);
        }
    }
}
