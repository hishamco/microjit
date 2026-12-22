using System.Collections.Immutable;
using System.Globalization;
using MicroJit.Ir;
using MicroJit.Runtime;

namespace MicroJit.Expressions;

/// <summary>
/// Represents an immutable compile-time scalar constant expression (<see cref="JitType.Bool"/>, <see cref="JitType.Int32"/>,
/// <see cref="JitType.Int64"/>, <see cref="JitType.Single"/>, or <see cref="JitType.Double"/>).
/// </summary>
public sealed class JitConstantExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType => JitExpressionType.Constant;

    /// <inheritdoc />
    public override JitType Type { get; }

    /// <summary>Gets the raw 64-bit payload storing the constant value (IEEE-754 bits for <see cref="JitType.Single"/> and <see cref="JitType.Double"/>).</summary>
    public long RawBits { get; }

    /// <summary>Gets the boolean value when <see cref="Type"/> is <see cref="JitType.Bool"/>.</summary>
    public bool BoolValue => Type == JitType.Bool ? RawBits != 0 : throw new InvalidOperationException($"Constant is {Type}, not Bool.");

    /// <summary>Gets the 32-bit integer value when <see cref="Type"/> is <see cref="JitType.Int32"/>.</summary>
    public int Int32Value => Type == JitType.Int32 ? (int)RawBits : throw new InvalidOperationException($"Constant is {Type}, not Int32.");

    /// <summary>Gets the 64-bit integer value when <see cref="Type"/> is <see cref="JitType.Int64"/>.</summary>
    public long Int64Value => Type == JitType.Int64 ? RawBits : throw new InvalidOperationException($"Constant is {Type}, not Int64.");

    /// <summary>Gets the single-precision floating-point value when <see cref="Type"/> is <see cref="JitType.Single"/>.</summary>
    public float SingleValue => Type == JitType.Single ? BitConverter.Int32BitsToSingle((int)RawBits) : throw new InvalidOperationException($"Constant is {Type}, not Single.");

    /// <summary>Gets the double-precision floating-point value when <see cref="Type"/> is <see cref="JitType.Double"/>.</summary>
    public double DoubleValue => Type == JitType.Double ? BitConverter.Int64BitsToDouble(RawBits) : throw new InvalidOperationException($"Constant is {Type}, not Double.");

    internal JitConstantExpression(JitType type, long rawBits)
    {
        Type = type;
        RawBits = rawBits;
    }

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitConstant(this);

    /// <inheritdoc />
    public override string ToString() => Type switch
    {
        JitType.Bool => RawBits != 0 ? "true" : "false",
        JitType.Int32 => ((int)RawBits).ToString(CultureInfo.InvariantCulture),
        JitType.Int64 => RawBits.ToString(CultureInfo.InvariantCulture) + "L",
        JitType.Single => BitConverter.Int32BitsToSingle((int)RawBits).ToString("G9", CultureInfo.InvariantCulture) + "f",
        JitType.Double => BitConverter.Int64BitsToDouble(RawBits).ToString("G17", CultureInfo.InvariantCulture),
        _ => $"const({Type})",
    };
}

/// <summary>
/// Represents the zero/false/void default value of a <see cref="JitType"/>.
/// </summary>
public sealed class JitDefaultExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType => JitExpressionType.Default;

    /// <inheritdoc />
    public override JitType Type { get; }

    internal JitDefaultExpression(JitType type)
    {
        Type = type;
    }

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitDefault(this);

    /// <inheritdoc />
    public override string ToString() => $"default({Type})";
}

/// <summary>
/// Represents a named parameter, block-scoped mutable local variable, or scoped <see cref="JitType.BufferWindow"/> handle.
/// Identity is based on object reference, matching <c>System.Linq.Expressions.ParameterExpression</c>.
/// </summary>
public sealed class JitParameterExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType => JitExpressionType.Parameter;

    /// <inheritdoc />
    public override JitType Type { get; }

    /// <summary>Gets the optional human-readable name for debugging.</summary>
    public string? Name { get; }

    /// <summary>
    /// Gets the optional CLR <see cref="System.Type"/> associated with a strongly-typed parameter created via
    /// <see cref="JitExpression.Parameter{T}(string?)"/> (for example, <c>typeof(string)</c> or <c>typeof(Func&lt;int, int&gt;)</c>),
    /// or <see langword="null"/> for untyped parameters.
    /// </summary>
    public Type? ClrType { get; }

    internal JitParameterExpression(JitType type, string? name, Type? clrType = null)
    {
        Type = type;
        Name = name;
        ClrType = clrType;
    }

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitParameter(this);

    /// <inheritdoc />
    public override string ToString() => Name is { Length: > 0 } ? Name : $"var_{Type}";
}

/// <summary>
/// Represents an expression with a single unary operand (negation, logical/bitwise not, conversion, math, bit-count, or increment/decrement).
/// </summary>
public sealed class JitUnaryExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType { get; }

    /// <inheritdoc />
    public override JitType Type { get; }

    /// <summary>Gets the operand expression.</summary>
    public JitExpression Operand { get; }

    internal JitUnaryExpression(JitExpressionType nodeType, JitExpression operand, JitType type)
    {
        NodeType = nodeType;
        Operand = operand;
        Type = type;
    }

    /// <summary>
    /// Creates a new <see cref="JitUnaryExpression"/> if <paramref name="operand"/> differs from <see cref="Operand"/>; otherwise returns this instance.
    /// </summary>
    /// <param name="operand">The updated operand expression.</param>
    /// <returns>This instance if unchanged, or a new <see cref="JitUnaryExpression"/>.</returns>
    public JitUnaryExpression Update(JitExpression operand)
    {
        ArgumentNullException.ThrowIfNull(operand);
        return ReferenceEquals(operand, Operand) ? this : new JitUnaryExpression(NodeType, operand, Type);
    }

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitUnary(this);

    /// <inheritdoc />
    public override string ToString() => NodeType switch
    {
        JitExpressionType.Negate => $"(-{Operand})",
        JitExpressionType.UnaryPlus => $"(+{Operand})",
        JitExpressionType.Not => $"(!{Operand})",
        JitExpressionType.OnesComplement => $"(~{Operand})",
        JitExpressionType.PreIncrementAssign => $"(++{Operand})",
        JitExpressionType.PreDecrementAssign => $"(--{Operand})",
        JitExpressionType.PostIncrementAssign => $"({Operand}++)",
        JitExpressionType.PostDecrementAssign => $"({Operand}--)",
        JitExpressionType.Convert => $"(({Type}){Operand})",
        _ => $"{NodeType}({Operand})",
    };
}

/// <summary>
/// Represents an expression with two operands (arithmetic, bitwise, shift, logical, comparison, min/max, or assignment).
/// </summary>
public sealed class JitBinaryExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType { get; }

    /// <inheritdoc />
    public override JitType Type { get; }

    /// <summary>Gets the left operand expression.</summary>
    public JitExpression Left { get; }

    /// <summary>Gets the right operand expression.</summary>
    public JitExpression Right { get; }

    internal JitBinaryExpression(JitExpressionType nodeType, JitExpression left, JitExpression right, JitType type)
    {
        NodeType = nodeType;
        Left = left;
        Right = right;
        Type = type;
    }

    /// <summary>
    /// Creates a new <see cref="JitBinaryExpression"/> if either operand changed; otherwise returns this instance.
    /// </summary>
    /// <param name="left">The updated left operand.</param>
    /// <param name="right">The updated right operand.</param>
    /// <returns>This instance if unchanged, or a new <see cref="JitBinaryExpression"/>.</returns>
    public JitBinaryExpression Update(JitExpression left, JitExpression right)
    {
        ArgumentNullException.ThrowIfNull(left);
        ArgumentNullException.ThrowIfNull(right);
        return ReferenceEquals(left, Left) && ReferenceEquals(right, Right)
            ? this
            : new JitBinaryExpression(NodeType, left, right, Type);
    }

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitBinary(this);

    /// <inheritdoc />
    public override string ToString() => NodeType switch
    {
        JitExpressionType.Add => $"({Left} + {Right})",
        JitExpressionType.Subtract => $"({Left} - {Right})",
        JitExpressionType.Multiply => $"({Left} * {Right})",
        JitExpressionType.Divide => $"({Left} / {Right})",
        JitExpressionType.Modulo => $"({Left} % {Right})",
        JitExpressionType.DivideUnsigned => $"((u){Left} / (u){Right})",
        JitExpressionType.ModuloUnsigned => $"((u){Left} % (u){Right})",
        JitExpressionType.And => $"({Left} & {Right})",
        JitExpressionType.Or => $"({Left} | {Right})",
        JitExpressionType.ExclusiveOr => $"({Left} ^ {Right})",
        JitExpressionType.LeftShift => $"({Left} << {Right})",
        JitExpressionType.RightShift => $"({Left} >> {Right})",
        JitExpressionType.UnsignedRightShift => $"({Left} >>> {Right})",
        JitExpressionType.AndAlso => $"({Left} && {Right})",
        JitExpressionType.OrElse => $"({Left} || {Right})",
        JitExpressionType.Equal => $"({Left} == {Right})",
        JitExpressionType.NotEqual => $"({Left} != {Right})",
        JitExpressionType.LessThan => $"({Left} < {Right})",
        JitExpressionType.LessThanOrEqual => $"({Left} <= {Right})",
        JitExpressionType.GreaterThan => $"({Left} > {Right})",
        JitExpressionType.GreaterThanOrEqual => $"({Left} >= {Right})",
        JitExpressionType.Assign => $"({Left} = {Right})",
        JitExpressionType.AddAssign => $"({Left} += {Right})",
        JitExpressionType.SubtractAssign => $"({Left} -= {Right})",
        JitExpressionType.MultiplyAssign => $"({Left} *= {Right})",
        JitExpressionType.DivideAssign => $"({Left} /= {Right})",
        JitExpressionType.ModuloAssign => $"({Left} %= {Right})",
        _ => $"{NodeType}({Left}, {Right})",
    };
}

/// <summary>
/// Represents an IEEE-754 single- or double-precision fused multiply-add expression (<c>A * B + C</c>) with single rounding.
/// </summary>
public sealed class JitFmaExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType => JitExpressionType.FusedMultiplyAdd;

    /// <inheritdoc />
    public override JitType Type { get; }

    /// <summary>Gets the first multiplicand expression.</summary>
    public JitExpression A { get; }

    /// <summary>Gets the second multiplicand expression.</summary>
    public JitExpression B { get; }

    /// <summary>Gets the addend expression.</summary>
    public JitExpression C { get; }

    internal JitFmaExpression(JitExpression a, JitExpression b, JitExpression c, JitType type)
    {
        A = a;
        B = b;
        C = c;
        Type = type;
    }

    /// <summary>
    /// Creates a new <see cref="JitFmaExpression"/> if any operand changed; otherwise returns this instance.
    /// </summary>
    /// <param name="a">The updated first multiplicand.</param>
    /// <param name="b">The updated second multiplicand.</param>
    /// <param name="c">The updated addend.</param>
    /// <returns>This instance if unchanged, or a new <see cref="JitFmaExpression"/>.</returns>
    public JitFmaExpression Update(JitExpression a, JitExpression b, JitExpression c)
    {
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);
        ArgumentNullException.ThrowIfNull(c);
        if (a.Type != Type || b.Type != Type || c.Type != Type)
            throw new ArgumentException($"FusedMultiplyAdd operands must all have type {Type} (got {a.Type}, {b.Type}, {c.Type}).");
        return ReferenceEquals(a, A) && ReferenceEquals(b, B) && ReferenceEquals(c, C)
            ? this
            : new JitFmaExpression(a, b, c, Type);
    }

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitFma(this);

    /// <inheritdoc />
    public override string ToString() => $"Fma({A}, {B}, {C})";
}

/// <summary>
/// Represents a conditional expression (<c>test ? ifTrue : ifFalse</c>), <c>if</c>/<c>else</c> statement,
/// or branchless eager <see cref="JitExpressionType.Select"/> expression.
/// </summary>
public sealed class JitConditionalExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType => IsBranchless ? JitExpressionType.Select : JitExpressionType.Conditional;

    /// <inheritdoc />
    public override JitType Type { get; }

    /// <summary>Gets the <see cref="JitType.Bool"/> condition expression.</summary>
    public JitExpression Test { get; }

    /// <summary>Gets the expression evaluated when <see cref="Test"/> is <see langword="true"/>.</summary>
    public JitExpression IfTrue { get; }

    /// <summary>Gets the expression evaluated when <see cref="Test"/> is <see langword="false"/>.</summary>
    public JitExpression IfFalse { get; }

    /// <summary>
    /// Gets a value indicating whether both branches are evaluated eagerly and selected without control-flow branches
    /// (<see cref="JitExpression.Select(JitExpression, JitExpression, JitExpression)"/>).
    /// </summary>
    public bool IsBranchless { get; }

    internal JitConditionalExpression(JitExpression test, JitExpression ifTrue, JitExpression ifFalse, JitType type, bool isBranchless = false)
    {
        Test = test;
        IfTrue = ifTrue;
        IfFalse = ifFalse;
        Type = type;
        IsBranchless = isBranchless;
    }

    /// <summary>
    /// Creates a new <see cref="JitConditionalExpression"/> if any child changed; otherwise returns this instance.
    /// </summary>
    public JitConditionalExpression Update(JitExpression test, JitExpression ifTrue, JitExpression ifFalse)
    {
        ArgumentNullException.ThrowIfNull(test);
        ArgumentNullException.ThrowIfNull(ifTrue);
        ArgumentNullException.ThrowIfNull(ifFalse);
        return ReferenceEquals(test, Test) && ReferenceEquals(ifTrue, IfTrue) && ReferenceEquals(ifFalse, IfFalse)
            ? this
            : new JitConditionalExpression(test, ifTrue, ifFalse, Type, IsBranchless);
    }

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitConditional(this);

    /// <inheritdoc />
    public override string ToString() => IsBranchless ? $"Select({Test}, {IfTrue}, {IfFalse})" : $"IIF({Test}, {IfTrue}, {IfFalse})";
}

/// <summary>
/// Represents a lexically scoped block of expressions with optional mutable local variables, returning the value of its last expression (or <see cref="JitType.Void"/>).
/// </summary>
public sealed class JitBlockExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType => JitExpressionType.Block;

    /// <inheritdoc />
    public override JitType Type { get; }

    /// <summary>Gets the local variables declared in this block's lexical scope (zero-initialized on entry).</summary>
    public ImmutableArray<JitParameterExpression> Variables { get; }

    /// <summary>Gets the ordered sequence of expressions evaluated inside this block.</summary>
    public ImmutableArray<JitExpression> Expressions { get; }

    /// <summary>Gets the final expression in <see cref="Expressions"/> whose value becomes the block's result when <see cref="Type"/> is not <see cref="JitType.Void"/>.</summary>
    public JitExpression Result => Expressions[^1];

    internal JitBlockExpression(ImmutableArray<JitParameterExpression> variables, ImmutableArray<JitExpression> expressions, JitType type)
    {
        Variables = variables;
        Expressions = expressions;
        Type = type;
    }

    /// <summary>
    /// Creates a new <see cref="JitBlockExpression"/> if variables or expressions changed; otherwise returns this instance.
    /// </summary>
    public JitBlockExpression Update(ImmutableArray<JitParameterExpression> variables, ImmutableArray<JitExpression> expressions)
    {
        if (variables.Length == Variables.Length && expressions.Length == Expressions.Length)
        {
            bool same = true;
            for (int i = 0; i < variables.Length && same; i++)
                same = ReferenceEquals(variables[i], Variables[i]);
            for (int i = 0; i < expressions.Length && same; i++)
                same = ReferenceEquals(expressions[i], Expressions[i]);
            if (same) return this;
        }
        return Block(Type, variables, expressions);
    }

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitBlock(this);

    /// <inheritdoc />
    public override string ToString() => $"Block({Expressions.Length} exprs) : {Type}";
}

/// <summary>
/// Represents an unconditional loop exited via <see cref="BreakLabel"/> (and optionally continued via <see cref="ContinueLabel"/>),
/// mirroring <c>System.Linq.Expressions.LoopExpression</c> with optional per-iteration fuel metering.
/// </summary>
public sealed class JitLoopExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType => JitExpressionType.Loop;

    /// <inheritdoc />
    public override JitType Type => BreakLabel?.Type ?? JitType.Void;

    /// <summary>Gets the loop body expression evaluated on each iteration.</summary>
    public JitExpression Body { get; }

    /// <summary>Gets the optional label target that terminates the loop (and carries the loop's return value if non-void).</summary>
    public JitLabelTarget? BreakLabel { get; }

    /// <summary>Gets the optional label target that jumps to the next iteration.</summary>
    public JitLabelTarget? ContinueLabel { get; }

    /// <summary>Gets the optional execution fuel deducted on each iteration (<c>0</c> disables automatic fuel checks).</summary>
    public int FuelPerIteration { get; }

    internal JitLoopExpression(JitExpression body, JitLabelTarget? breakLabel, JitLabelTarget? continueLabel, int fuelPerIteration)
    {
        Body = body;
        BreakLabel = breakLabel;
        ContinueLabel = continueLabel;
        FuelPerIteration = fuelPerIteration;
    }

    /// <summary>
    /// Creates a new <see cref="JitLoopExpression"/> if <paramref name="body"/> changed; otherwise returns this instance.
    /// </summary>
    public JitLoopExpression Update(JitExpression body)
    {
        ArgumentNullException.ThrowIfNull(body);
        return ReferenceEquals(body, Body) ? this : new JitLoopExpression(body, BreakLabel, ContinueLabel, FuelPerIteration);
    }

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitLoop(this);

    /// <inheritdoc />
    public override string ToString() => $"Loop({Body})";
}

/// <summary>
/// Represents a condition-tested <c>while (test) { body }</c> loop with optional break/continue labels and fuel guard.
/// </summary>
public sealed class JitWhileExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType => JitExpressionType.While;

    /// <inheritdoc />
    public override JitType Type => BreakLabel?.Type ?? JitType.Void;

    /// <summary>Gets the <see cref="JitType.Bool"/> condition tested before each iteration.</summary>
    public JitExpression Test { get; }

    /// <summary>Gets the loop body expression.</summary>
    public JitExpression Body { get; }

    /// <summary>Gets the optional break label target.</summary>
    public JitLabelTarget? BreakLabel { get; }

    /// <summary>Gets the optional continue label target.</summary>
    public JitLabelTarget? ContinueLabel { get; }

    /// <summary>Gets the optional execution fuel deducted on each iteration (<c>0</c> disables automatic fuel checks).</summary>
    public int FuelPerIteration { get; }

    internal JitWhileExpression(JitExpression test, JitExpression body, JitLabelTarget? breakLabel, JitLabelTarget? continueLabel, int fuelPerIteration)
    {
        Test = test;
        Body = body;
        BreakLabel = breakLabel;
        ContinueLabel = continueLabel;
        FuelPerIteration = fuelPerIteration;
    }

    /// <summary>
    /// Creates a new <see cref="JitWhileExpression"/> if <paramref name="test"/> or <paramref name="body"/> changed; otherwise returns this instance.
    /// </summary>
    public JitWhileExpression Update(JitExpression test, JitExpression body)
    {
        ArgumentNullException.ThrowIfNull(test);
        ArgumentNullException.ThrowIfNull(body);
        return ReferenceEquals(test, Test) && ReferenceEquals(body, Body)
            ? this
            : new JitWhileExpression(test, body, BreakLabel, ContinueLabel, FuelPerIteration);
    }

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitWhile(this);

    /// <inheritdoc />
    public override string ToString() => $"While({Test}, {Body})";
}

/// <summary>
/// Represents a structured <c>for (var variable = initializer; test; step) { body }</c> loop with optional break/continue labels and fuel guard.
/// </summary>
public sealed class JitForExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType => JitExpressionType.For;

    /// <inheritdoc />
    public override JitType Type => BreakLabel?.Type ?? JitType.Void;

    /// <summary>Gets the loop variable scoped to this <c>for</c> loop.</summary>
    public new JitParameterExpression Variable { get; }

    /// <summary>Gets the initial value expression assigned to <see cref="Variable"/> once before the loop starts.</summary>
    public JitExpression Initializer { get; }

    /// <summary>Gets the <see cref="JitType.Bool"/> condition tested before each iteration.</summary>
    public JitExpression Test { get; }

    /// <summary>Gets the step expression executed after each iteration (and on <c>continue</c>).</summary>
    public JitExpression Step { get; }

    /// <summary>Gets the loop body expression.</summary>
    public JitExpression Body { get; }

    /// <summary>Gets the optional break label target.</summary>
    public JitLabelTarget? BreakLabel { get; }

    /// <summary>Gets the optional continue label target (jumps directly to <see cref="Step"/>).</summary>
    public JitLabelTarget? ContinueLabel { get; }

    /// <summary>Gets the optional execution fuel deducted on each iteration (<c>0</c> disables automatic fuel checks).</summary>
    public int FuelPerIteration { get; }

    internal JitForExpression(
        JitParameterExpression variable,
        JitExpression initializer,
        JitExpression test,
        JitExpression step,
        JitExpression body,
        JitLabelTarget? breakLabel,
        JitLabelTarget? continueLabel,
        int fuelPerIteration)
    {
        Variable = variable;
        Initializer = initializer;
        Test = test;
        Step = step;
        Body = body;
        BreakLabel = breakLabel;
        ContinueLabel = continueLabel;
        FuelPerIteration = fuelPerIteration;
    }

    /// <summary>
    /// Creates a new <see cref="JitForExpression"/> if any child changed; otherwise returns this instance.
    /// </summary>
    public JitForExpression Update(JitParameterExpression variable, JitExpression initializer, JitExpression test, JitExpression step, JitExpression body)
    {
        return ReferenceEquals(variable, Variable)
            && ReferenceEquals(initializer, Initializer)
            && ReferenceEquals(test, Test)
            && ReferenceEquals(step, Step)
            && ReferenceEquals(body, Body)
            ? this
            : new JitForExpression(variable, initializer, test, step, body, BreakLabel, ContinueLabel, FuelPerIteration);
    }

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitFor(this);

    /// <inheritdoc />
    public override string ToString() => $"For({Variable} = {Initializer}; {Test}; {Step})";
}

/// <summary>
/// Represents a multi-way integer <c>switch</c> statement or expression. Dense case ranges automatically lower to an O(1) native jump table.
/// </summary>
public sealed class JitSwitchExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType => JitExpressionType.Switch;

    /// <inheritdoc />
    public override JitType Type { get; }

    /// <summary>Gets the <see cref="JitType.Int32"/> expression whose value selects a case.</summary>
    public JitExpression SwitchValue { get; }

    /// <summary>Gets the ordered list of <see cref="JitSwitchCase"/> branches.</summary>
    public ImmutableArray<JitSwitchCase> Cases { get; }

    /// <summary>Gets the optional default branch expression executed when no case matches.</summary>
    public JitExpression? DefaultBody { get; }

    internal JitSwitchExpression(JitExpression switchValue, ImmutableArray<JitSwitchCase> cases, JitExpression? defaultBody, JitType type)
    {
        SwitchValue = switchValue;
        Cases = cases;
        DefaultBody = defaultBody;
        Type = type;
    }

    /// <summary>
    /// Creates a new <see cref="JitSwitchExpression"/> if any child changed; otherwise returns this instance.
    /// </summary>
    public JitSwitchExpression Update(JitExpression switchValue, ImmutableArray<JitSwitchCase> cases, JitExpression? defaultBody)
    {
        bool same = ReferenceEquals(switchValue, SwitchValue) && ReferenceEquals(defaultBody, DefaultBody) && cases.Length == Cases.Length;
        for (int i = 0; i < cases.Length && same; i++)
            same = ReferenceEquals(cases[i], Cases[i]);
        return same ? this : new JitSwitchExpression(switchValue, cases, defaultBody, Type);
    }

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitSwitch(this);

    /// <inheritdoc />
    public override string ToString() => $"Switch({SwitchValue}, {Cases.Length} cases)";
}

/// <summary>
/// Represents an unconditional jump (<c>goto</c>, <c>break</c>, <c>continue</c>, or <c>return</c>) to a <see cref="JitLabelTarget"/> or out of the enclosing lambda.
/// </summary>
public sealed class JitGotoExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType => JitExpressionType.Goto;

    /// <inheritdoc />
    public override JitType Type { get; }

    /// <summary>Gets the control-flow kind of this jump.</summary>
    public JitGotoKind Kind { get; }

    /// <summary>Gets the target label, or <see langword="null"/> for a direct lambda <see cref="JitGotoKind.Return"/>.</summary>
    public JitLabelTarget? Target { get; }

    /// <summary>Gets the optional value passed to <see cref="Target"/> or returned from the enclosing lambda.</summary>
    public JitExpression? Value { get; }

    internal JitGotoExpression(JitGotoKind kind, JitLabelTarget? target, JitExpression? value, JitType type)
    {
        Kind = kind;
        Target = target;
        Value = value;
        Type = type;
    }

    /// <summary>
    /// Creates a new <see cref="JitGotoExpression"/> if <paramref name="value"/> changed; otherwise returns this instance.
    /// </summary>
    public JitGotoExpression Update(JitExpression? value)
        => ReferenceEquals(value, Value) ? this : new JitGotoExpression(Kind, Target, value, Type);

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitGoto(this);

    /// <inheritdoc />
    public override string ToString() => Value is null ? $"{Kind}({Target})" : $"{Kind}({Target}, {Value})";
}

/// <summary>
/// Places a <see cref="JitLabelTarget"/> inside an expression tree and optionally supplies a default value when reached by fallthrough.
/// </summary>
public sealed class JitLabelExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType => JitExpressionType.Label;

    /// <inheritdoc />
    public override JitType Type => Target.Type;

    /// <summary>Gets the label target placed at this position.</summary>
    public JitLabelTarget Target { get; }

    /// <summary>Gets the optional default value evaluated when execution falls through into this label.</summary>
    public JitExpression? DefaultValue { get; }

    internal JitLabelExpression(JitLabelTarget target, JitExpression? defaultValue)
    {
        Target = target;
        DefaultValue = defaultValue;
    }

    /// <summary>
    /// Creates a new <see cref="JitLabelExpression"/> if <paramref name="defaultValue"/> changed; otherwise returns this instance.
    /// </summary>
    public JitLabelExpression Update(JitExpression? defaultValue)
        => ReferenceEquals(defaultValue, DefaultValue) ? this : new JitLabelExpression(Target, defaultValue);

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitLabel(this);

    /// <inheritdoc />
    public override string ToString() => $"{Target}:";
}

/// <summary>
/// Raises a clean, sandboxed runtime <see cref="TrapKind"/> (equivalent to throwing a controlled exception in <c>System.Linq.Expressions</c>).
/// </summary>
public sealed class JitTrapExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType => JitExpressionType.Trap;

    /// <inheritdoc />
    public override JitType Type { get; }

    /// <summary>Gets the <see cref="TrapKind"/> raised when this expression executes.</summary>
    public TrapKind TrapKind { get; }

    internal JitTrapExpression(TrapKind trapKind, JitType type)
    {
        TrapKind = trapKind;
        Type = type;
    }

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitTrap(this);

    /// <inheritdoc />
    public override string ToString() => $"Trap({TrapKind})";
}

/// <summary>
/// Explicitly deducts <see cref="Cost"/> units from the active execution fuel budget, trapping with <see cref="TrapKind.FuelExhausted"/> if exhausted.
/// </summary>
public sealed class JitCheckFuelExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType => JitExpressionType.CheckFuel;

    /// <inheritdoc />
    public override JitType Type => JitType.Void;

    /// <summary>Gets the positive number of fuel units deducted.</summary>
    public int Cost { get; }

    internal JitCheckFuelExpression(int cost)
    {
        Cost = cost;
    }

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitCheckFuel(this);

    /// <inheritdoc />
    public override string ToString() => $"CheckFuel({Cost})";
}

/// <summary>
/// Represents a call (or guaranteed zero-stack-growth tail call) to either a local module function (<see cref="Function"/>)
/// or a registered host helper (<see cref="Helper"/>).
/// </summary>
public sealed class JitCallExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType => IsTailCall ? JitExpressionType.TailCall : JitExpressionType.Call;

    /// <inheritdoc />
    public override JitType Type { get; }

    /// <summary>Gets the local module function symbol if this is a local call; otherwise <see langword="null"/>.</summary>
    public JitFunctionSymbol? Function { get; }

    /// <summary>Gets the registered host helper symbol if this is a host helper call; otherwise <see langword="null"/>.</summary>
    public new JitHelperSymbol? Helper { get; }

    /// <summary>Gets the ordered argument expressions passed to the call.</summary>
    public ImmutableArray<JitExpression> Arguments { get; }

    /// <summary>Gets a value indicating whether this call is a guaranteed zero-stack-growth tail call returning directly from the caller.</summary>
    public bool IsTailCall { get; }

    /// <summary>Gets the execution fuel units charged before jumping when <see cref="IsTailCall"/> is <see langword="true"/>.</summary>
    public int FuelCost { get; }

    internal JitCallExpression(JitFunctionSymbol function, ImmutableArray<JitExpression> arguments, bool isTailCall = false, int fuelCost = 0)
    {
        Function = function;
        Arguments = arguments;
        Type = function.ReturnType;
        IsTailCall = isTailCall;
        FuelCost = fuelCost;
    }

    internal JitCallExpression(JitHelperSymbol helper, ImmutableArray<JitExpression> arguments)
    {
        Helper = helper;
        Arguments = arguments;
        Type = helper.ReturnType;
    }

    /// <summary>
    /// Creates a new <see cref="JitCallExpression"/> if any argument changed; otherwise returns this instance.
    /// </summary>
    public JitCallExpression Update(ImmutableArray<JitExpression> arguments)
    {
        bool same = arguments.Length == Arguments.Length;
        for (int i = 0; i < arguments.Length && same; i++)
            same = ReferenceEquals(arguments[i], Arguments[i]);
        if (same) return this;
        if (Function is not null)
            return IsTailCall ? TailCall(Function, FuelCost, arguments) : Call(Function, arguments);
        return Call(Helper!, arguments);
    }

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitCall(this);

    /// <inheritdoc />
    public override string ToString()
    {
        string target = Function?.Name ?? Helper?.Name ?? Helper?.Id.ToString() ?? "call";
        return IsTailCall ? $"tail {target}({string.Join(", ", Arguments)})" : $"{target}({string.Join(", ", Arguments)})";
    }
}

/// <summary>
/// Represents an invocation of a managed .NET delegate — either passed dynamically per call via a
/// <see cref="JitType.Object"/> <see cref="Callback"/> expression, or bound directly at compile time via <see cref="BoundDelegate"/>.
/// </summary>
/// <remarks>
/// Lowers cleanly to a single static <c>[UnmanagedCallersOnly]</c> helper trampoline with zero reflection, making it
/// 100% NativeAOT-compatible. Both scalar arguments/returns (<c>bool</c>, <c>int</c>, <c>long</c>, <c>double</c>) and
/// arbitrary managed .NET objects/delegates (<see cref="JitType.Object"/>) are marshaled automatically through the
/// per-call generational <see cref="HandleTable"/>.
/// </remarks>
public sealed class JitInvokeExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType => JitExpressionType.Invoke;

    /// <inheritdoc />
    public override JitType Type { get; }

    /// <summary>
    /// Gets the <see cref="JitType.Object"/> expression supplying the delegate to invoke at runtime,
    /// or <see langword="null"/> when this node invokes a compile-time <see cref="BoundDelegate"/>.
    /// </summary>
    public JitExpression? Callback { get; }

    /// <summary>
    /// Gets the compile-time bound .NET delegate invoked by this node,
    /// or <see langword="null"/> when the delegate is supplied dynamically via <see cref="Callback"/>.
    /// </summary>
    public Delegate? BoundDelegate { get; }

    /// <summary>Gets the CLR delegate <see cref="System.Type"/> expected by this invocation.</summary>
    public Type DelegateType { get; }

    /// <summary>Gets the CLR return <see cref="System.Type"/>, or <see langword="null"/> for <see cref="JitType.Void"/> actions.</summary>
    public Type? ClrReturnType { get; }

    /// <summary>Gets the ordered argument expressions passed to the delegate.</summary>
    public ImmutableArray<JitExpression> Arguments { get; }

    internal ImmutableArray<JitType> ExpectedArgumentTypes { get; }
    internal IrFunctionSignature HelperSignature { get; }
    internal HostHelperDelegate Invoker { get; }

    internal JitInvokeExpression(
        JitExpression? callback,
        Delegate? boundDelegate,
        Type delegateType,
        JitType returnType,
        Type? clrReturnType,
        ImmutableArray<JitExpression> arguments,
        ImmutableArray<JitType> expectedArgumentTypes,
        IrFunctionSignature helperSignature,
        HostHelperDelegate invoker)
    {
        Callback = callback;
        BoundDelegate = boundDelegate;
        DelegateType = delegateType;
        Type = returnType;
        ClrReturnType = clrReturnType;
        Arguments = arguments;
        ExpectedArgumentTypes = expectedArgumentTypes;
        HelperSignature = helperSignature;
        Invoker = invoker;
    }

    /// <summary>
    /// Creates a new <see cref="JitInvokeExpression"/> if <paramref name="callback"/> or any argument changed; otherwise returns this instance.
    /// </summary>
    /// <param name="callback">The updated dynamic callback expression (must be non-null if this node is dynamic, or null if bound).</param>
    /// <param name="arguments">The updated argument expressions.</param>
    /// <returns>This instance if unchanged, or a new <see cref="JitInvokeExpression"/>.</returns>
    public JitInvokeExpression Update(JitExpression? callback, ImmutableArray<JitExpression> arguments)
    {
        if (Callback is not null)
        {
            ArgumentNullException.ThrowIfNull(callback);
            if (callback.Type != JitType.Object)
                throw new ArgumentException($"Invoke callback expression must have type JitType.Object (got {callback.Type}).", nameof(callback));
        }
        else if (callback is not null)
        {
            throw new ArgumentException("Cannot supply a dynamic callback expression for a compile-time bound JitInvokeExpression.", nameof(callback));
        }

        if (arguments.Length != ExpectedArgumentTypes.Length)
            throw new ArgumentException($"Invoke expected {ExpectedArgumentTypes.Length} argument(s), got {arguments.Length}.", nameof(arguments));

        bool same = ReferenceEquals(callback, Callback);
        for (int i = 0; i < arguments.Length; i++)
        {
            ArgumentNullException.ThrowIfNull(arguments[i], nameof(arguments));
            if (arguments[i].Type != ExpectedArgumentTypes[i])
                throw new ArgumentException($"Invoke argument {i} has type {arguments[i].Type}, expected {ExpectedArgumentTypes[i]}.", nameof(arguments));
            if (same && !ReferenceEquals(arguments[i], Arguments[i]))
                same = false;
        }

        return same
            ? this
            : new JitInvokeExpression(callback, BoundDelegate, DelegateType, Type, ClrReturnType, arguments, ExpectedArgumentTypes, HelperSignature, Invoker);
    }

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitInvoke(this);

    /// <inheritdoc />
    public override string ToString()
    {
        string target = Callback is not null ? Callback.ToString()! : DelegateType.Name;
        return Arguments.Length == 0 ? $"Invoke({target})" : $"Invoke({target}, {string.Join(", ", Arguments)})";
    }
}

/// <summary>
/// Queries the byte length of the runtime buffer bound to <see cref="Buffer"/>.
/// </summary>
public sealed class JitBufferLengthExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType => JitExpressionType.BufferLength;

    /// <inheritdoc />
    public override JitType Type => JitType.Int32;

    /// <summary>Gets the target <see cref="BufferId"/>.</summary>
    public BufferId Buffer { get; }

    internal JitBufferLengthExpression(BufferId buffer)
    {
        Buffer = buffer;
    }

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitBufferLength(this);

    /// <inheritdoc />
    public override string ToString() => $"BufferLength({Buffer})";
}

/// <summary>
/// Performs a bounds-checked load of <see cref="ElementKind"/> from <see cref="Buffer"/> at <see cref="ByteOffset"/>.
/// </summary>
public sealed class JitBufferLoadExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType => JitExpressionType.BufferLoad;

    /// <inheritdoc />
    public override JitType Type { get; }

    /// <summary>Gets the target <see cref="BufferId"/>.</summary>
    public BufferId Buffer { get; }

    /// <summary>Gets the <see cref="JitType.Int32"/> byte offset expression.</summary>
    public JitExpression ByteOffset { get; }

    /// <summary>Gets the element width and numeric representation being loaded.</summary>
    public JitMemoryElementKind ElementKind { get; }

    internal JitBufferLoadExpression(BufferId buffer, JitExpression byteOffset, JitMemoryElementKind elementKind)
    {
        Buffer = buffer;
        ByteOffset = byteOffset;
        ElementKind = elementKind;
        Type = elementKind.GetResultType();
    }

    /// <summary>
    /// Creates a new <see cref="JitBufferLoadExpression"/> if <paramref name="byteOffset"/> changed; otherwise returns this instance.
    /// </summary>
    public JitBufferLoadExpression Update(JitExpression byteOffset)
    {
        ArgumentNullException.ThrowIfNull(byteOffset);
        return ReferenceEquals(byteOffset, ByteOffset) ? this : new JitBufferLoadExpression(Buffer, byteOffset, ElementKind);
    }

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitBufferLoad(this);

    /// <inheritdoc />
    public override string ToString() => $"BufferLoad<{ElementKind}>({Buffer}, {ByteOffset})";
}

/// <summary>
/// Performs a bounds-checked store of <see cref="Value"/> into writable <see cref="Buffer"/> at <see cref="ByteOffset"/>.
/// </summary>
public sealed class JitBufferStoreExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType => JitExpressionType.BufferStore;

    /// <inheritdoc />
    public override JitType Type => JitType.Void;

    /// <summary>Gets the target <see cref="BufferId"/>.</summary>
    public BufferId Buffer { get; }

    /// <summary>Gets the <see cref="JitType.Int32"/> byte offset expression.</summary>
    public JitExpression ByteOffset { get; }

    /// <summary>Gets the value expression to write.</summary>
    public JitExpression Value { get; }

    /// <summary>Gets the element width and numeric representation being stored.</summary>
    public JitMemoryElementKind ElementKind { get; }

    internal JitBufferStoreExpression(BufferId buffer, JitExpression byteOffset, JitExpression value, JitMemoryElementKind elementKind)
    {
        Buffer = buffer;
        ByteOffset = byteOffset;
        Value = value;
        ElementKind = elementKind;
    }

    /// <summary>
    /// Creates a new <see cref="JitBufferStoreExpression"/> if either child changed; otherwise returns this instance.
    /// </summary>
    public JitBufferStoreExpression Update(JitExpression byteOffset, JitExpression value)
    {
        ArgumentNullException.ThrowIfNull(byteOffset);
        ArgumentNullException.ThrowIfNull(value);
        return ReferenceEquals(byteOffset, ByteOffset) && ReferenceEquals(value, Value)
            ? this
            : new JitBufferStoreExpression(Buffer, byteOffset, value, ElementKind);
    }

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitBufferStore(this);

    /// <inheritdoc />
    public override string ToString() => $"BufferStore<{ElementKind}>({Buffer}, {ByteOffset}, {Value})";
}

/// <summary>
/// Validates a contiguous buffer slice once on entry and binds a lexically scoped <see cref="WindowVariable"/>
/// for zero-bounds-check <see cref="JitWindowLoadExpression"/> and <see cref="JitWindowStoreExpression"/> accesses inside <see cref="Body"/>.
/// </summary>
public sealed class JitWindowScopeExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType => JitExpressionType.WindowScope;

    /// <inheritdoc />
    public override JitType Type => Body.Type;

    /// <summary>Gets the target <see cref="BufferId"/>.</summary>
    public BufferId Buffer { get; }

    /// <summary>Gets the <see cref="JitType.Int32"/> starting byte offset expression.</summary>
    public JitExpression ByteOffset { get; }

    /// <summary>Gets the compile-time positive byte length of the validated slice.</summary>
    public int ByteLength { get; }

    /// <summary>Gets a value indicating whether the window is validated for writes as well as reads.</summary>
    public bool Writable { get; }

    /// <summary>Gets the scoped <see cref="JitType.BufferWindow"/> variable bound across <see cref="Body"/>.</summary>
    public JitParameterExpression WindowVariable { get; }

    /// <summary>Gets the body expression that can perform hoisted window loads/stores using <see cref="WindowVariable"/>.</summary>
    public JitExpression Body { get; }

    internal JitWindowScopeExpression(
        BufferId buffer,
        JitExpression byteOffset,
        int byteLength,
        bool writable,
        JitParameterExpression windowVariable,
        JitExpression body)
    {
        Buffer = buffer;
        ByteOffset = byteOffset;
        ByteLength = byteLength;
        Writable = writable;
        WindowVariable = windowVariable;
        Body = body;
    }

    /// <summary>
    /// Creates a new <see cref="JitWindowScopeExpression"/> if <paramref name="byteOffset"/> or <paramref name="body"/> changed; otherwise returns this instance.
    /// </summary>
    public JitWindowScopeExpression Update(JitExpression byteOffset, JitExpression body)
    {
        ArgumentNullException.ThrowIfNull(byteOffset);
        ArgumentNullException.ThrowIfNull(body);
        return ReferenceEquals(byteOffset, ByteOffset) && ReferenceEquals(body, Body)
            ? this
            : new JitWindowScopeExpression(Buffer, byteOffset, ByteLength, Writable, WindowVariable, body);
    }

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitWindowScope(this);

    /// <inheritdoc />
    public override string ToString() => $"UsingWindow({Buffer}[{ByteOffset}..+{ByteLength}], rw={Writable})";
}

/// <summary>
/// Performs a statically verified zero-bounds-check load from a scoped <see cref="JitWindowScopeExpression"/> handle.
/// </summary>
public sealed class JitWindowLoadExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType => JitExpressionType.WindowLoad;

    /// <inheritdoc />
    public override JitType Type { get; }

    /// <summary>Gets the scoped <see cref="JitType.BufferWindow"/> variable.</summary>
    public JitParameterExpression Window { get; }

    /// <summary>Gets the compile-time non-negative byte offset within the window.</summary>
    public int ConstantByteOffset { get; }

    /// <summary>Gets the element width and numeric representation being loaded.</summary>
    public JitMemoryElementKind ElementKind { get; }

    internal JitWindowLoadExpression(JitParameterExpression window, int constantByteOffset, JitMemoryElementKind elementKind)
    {
        Window = window;
        ConstantByteOffset = constantByteOffset;
        ElementKind = elementKind;
        Type = elementKind.GetResultType();
    }

    /// <summary>
    /// Creates a new <see cref="JitWindowLoadExpression"/> if <paramref name="window"/> changed; otherwise returns this instance.
    /// </summary>
    public JitWindowLoadExpression Update(JitParameterExpression window)
    {
        ArgumentNullException.ThrowIfNull(window);
        return ReferenceEquals(window, Window) ? this : new JitWindowLoadExpression(window, ConstantByteOffset, ElementKind);
    }

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitWindowLoad(this);

    /// <inheritdoc />
    public override string ToString() => $"WindowLoad<{ElementKind}>({Window} + {ConstantByteOffset})";
}

/// <summary>
/// Performs a statically verified zero-bounds-check store into a writable scoped <see cref="JitWindowScopeExpression"/> handle.
/// </summary>
public sealed class JitWindowStoreExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType => JitExpressionType.WindowStore;

    /// <inheritdoc />
    public override JitType Type => JitType.Void;

    /// <summary>Gets the scoped writable <see cref="JitType.BufferWindow"/> variable.</summary>
    public JitParameterExpression Window { get; }

    /// <summary>Gets the compile-time non-negative byte offset within the window.</summary>
    public int ConstantByteOffset { get; }

    /// <summary>Gets the value expression to write.</summary>
    public JitExpression Value { get; }

    /// <summary>Gets the element width and numeric representation being stored.</summary>
    public JitMemoryElementKind ElementKind { get; }

    internal JitWindowStoreExpression(JitParameterExpression window, int constantByteOffset, JitExpression value, JitMemoryElementKind elementKind)
    {
        Window = window;
        ConstantByteOffset = constantByteOffset;
        Value = value;
        ElementKind = elementKind;
    }

    /// <summary>
    /// Creates a new <see cref="JitWindowStoreExpression"/> if <paramref name="window"/> or <paramref name="value"/> changed; otherwise returns this instance.
    /// </summary>
    public JitWindowStoreExpression Update(JitParameterExpression window, JitExpression value)
    {
        ArgumentNullException.ThrowIfNull(window);
        ArgumentNullException.ThrowIfNull(value);
        return ReferenceEquals(window, Window) && ReferenceEquals(value, Value)
            ? this
            : new JitWindowStoreExpression(window, ConstantByteOffset, value, ElementKind);
    }

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitWindowStore(this);

    /// <inheritdoc />
    public override string ToString() => $"WindowStore<{ElementKind}>({Window} + {ConstantByteOffset}, {Value})";
}

/// <summary>
/// Queries the byte length of an embedded constant data blob referenced by <see cref="Data"/>.
/// </summary>
public sealed class JitDataLengthExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType => JitExpressionType.DataLength;

    /// <inheritdoc />
    public override JitType Type => JitType.Int32;

    /// <summary>Gets the target <see cref="DataId"/>.</summary>
    public DataId Data { get; }

    internal JitDataLengthExpression(DataId data)
    {
        Data = data;
    }

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitDataLength(this);

    /// <inheritdoc />
    public override string ToString() => $"DataLength({Data})";
}

/// <summary>
/// Performs a bounds-checked read from an embedded read-only constant data blob.
/// </summary>
public sealed class JitDataLoadExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType => JitExpressionType.DataLoad;

    /// <inheritdoc />
    public override JitType Type { get; }

    /// <summary>Gets the target <see cref="DataId"/>.</summary>
    public DataId Data { get; }

    /// <summary>Gets the <see cref="JitType.Int32"/> byte offset expression.</summary>
    public JitExpression ByteOffset { get; }

    /// <summary>Gets the element width (<see cref="JitMemoryElementKind.UInt8"/>, <see cref="JitMemoryElementKind.UInt16"/>, or <see cref="JitMemoryElementKind.Int64"/>).</summary>
    public JitMemoryElementKind ElementKind { get; }

    internal JitDataLoadExpression(DataId data, JitExpression byteOffset, JitMemoryElementKind elementKind)
    {
        Data = data;
        ByteOffset = byteOffset;
        ElementKind = elementKind;
        Type = elementKind.GetResultType();
    }

    /// <summary>
    /// Creates a new <see cref="JitDataLoadExpression"/> if <paramref name="byteOffset"/> changed; otherwise returns this instance.
    /// </summary>
    public JitDataLoadExpression Update(JitExpression byteOffset)
    {
        ArgumentNullException.ThrowIfNull(byteOffset);
        return ReferenceEquals(byteOffset, ByteOffset) ? this : new JitDataLoadExpression(Data, byteOffset, ElementKind);
    }

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitDataLoad(this);

    /// <inheritdoc />
    public override string ToString() => $"DataLoad<{ElementKind}>({Data}, {ByteOffset})";
}

/// <summary>
/// Represents a SIMD-accelerated buffer scan or byte-match intrinsic (<see cref="JitExpressionType.MatchBytes"/>,
/// <see cref="JitExpressionType.FindChar"/>, <see cref="JitExpressionType.FindCharRange"/>, <see cref="JitExpressionType.FindCharBitmap"/>,
/// <see cref="JitExpressionType.SkipCharRange"/>, <see cref="JitExpressionType.SkipCharBitmap"/>, or <see cref="JitExpressionType.FindByte"/>).
/// </summary>
public sealed class JitScanExpression : JitExpression
{
    /// <inheritdoc />
    public override JitExpressionType NodeType { get; }

    /// <inheritdoc />
    public override JitType Type { get; }

    /// <summary>Gets the target <see cref="BufferId"/>.</summary>
    public BufferId Buffer { get; }

    /// <summary>Gets the starting element or byte index expression (<see cref="JitType.Int32"/>).</summary>
    public JitExpression StartIndex { get; }

    /// <summary>Gets the optional first scan argument (target char/byte, range low bound, or data offset).</summary>
    public JitExpression? Arg1 { get; }

    /// <summary>Gets the optional second scan argument (range high bound or match byte length).</summary>
    public JitExpression? Arg2 { get; }

    /// <summary>Gets the optional constant data blob (16-byte ASCII bitmap or literal pattern bytes).</summary>
    public DataId? Data { get; }

    internal JitScanExpression(
        JitExpressionType nodeType,
        JitType type,
        BufferId buffer,
        JitExpression startIndex,
        JitExpression? arg1,
        JitExpression? arg2,
        DataId? data)
    {
        NodeType = nodeType;
        Type = type;
        Buffer = buffer;
        StartIndex = startIndex;
        Arg1 = arg1;
        Arg2 = arg2;
        Data = data;
    }

    /// <summary>
    /// Creates a new <see cref="JitScanExpression"/> if any child expression changed; otherwise returns this instance.
    /// </summary>
    public JitScanExpression Update(JitExpression startIndex, JitExpression? arg1, JitExpression? arg2)
    {
        ArgumentNullException.ThrowIfNull(startIndex);
        return ReferenceEquals(startIndex, StartIndex) && ReferenceEquals(arg1, Arg1) && ReferenceEquals(arg2, Arg2)
            ? this
            : new JitScanExpression(NodeType, Type, Buffer, startIndex, arg1, arg2, Data);
    }

    /// <inheritdoc />
    protected internal override JitExpression Accept(JitExpressionVisitor visitor) => visitor.VisitScan(this);

    /// <inheritdoc />
    public override string ToString() => $"{NodeType}({Buffer}, {StartIndex})";
}
