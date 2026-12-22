using System.Runtime.InteropServices;
using MicroJit.Backends;
using MicroJit.Ir;

namespace MicroJit.Runtime;

/// <summary>
/// Delegate signature for safe managed host helpers invoked from compiled or interpreted code.
/// </summary>
/// <param name="host">The per-call <see cref="ExecutionHost"/> providing access to the <see cref="HandleTable"/>.</param>
/// <param name="args">
/// Read-only span of raw 64-bit argument representations in declaration order.
/// Convert <see cref="IrType.F64"/> values with <see cref="BitConverter.Int64BitsToDouble"/> and
/// <see cref="BitConverter.DoubleToInt64Bits"/>.
/// </param>
/// <returns>The raw 64-bit scalar return value (ignored for <see cref="IrType.Void"/> helpers).</returns>
public delegate long HostHelperDelegate(ExecutionHost host, ReadOnlySpan<long> args);

internal sealed record RegisteredHelper(IrFunctionSignature Signature, HostHelperDelegate Callback);

/// <summary>
/// Registry of safe managed C# callbacks that compiled modules can call across the managed boundary.
/// </summary>
/// <remarks>
/// Uses a single static <c>[UnmanagedCallersOnly]</c> trampoline so registered helpers are 100% NativeAOT-compatible.
/// Helper registration order and signatures must match the <see cref="IrModuleBuilder.DeclareHelper"/> calls in the module;
/// <see cref="JitCompiler.Compile(IrModule, HostHelperRegistry?, CompilationOptions)"/> validates both counts and signatures before emitting machine code.
/// </remarks>
/// <example>
/// <code language="csharp">
/// var helpers = new HostHelperRegistry();
/// var sinId = helpers.RegisterF64(Math.Sin);
///
/// var mb = new IrModuleBuilder();
/// var hSin = mb.DeclareHelper(IrType.F64, IrType.F64);
/// var fn = mb.DefineFunction("sin_plus_one", IrType.F64, IrType.F64);
/// fn.Return(fn.Add(fn.CallHelperF64(hSin, fn.ArgF64(0)), fn.ConstF64(1.0)));
///
/// using var module = JitCompiler.Compile(mb.Build(), helpers);
/// using var session = module.CreateSession("sin_plus_one");
/// double y = session.InvokeF64(Math.PI / 2); // 2.0
/// </code>
/// </example>
public sealed class HostHelperRegistry
{
    private readonly List<RegisteredHelper> _helpers = new();
    private volatile bool _sealed;

    /// <summary>
    /// Gets the number of helpers registered in this registry.
    /// </summary>
    public int Count => _helpers.Count;

    /// <summary>
    /// Gets a value indicating whether this registry has been sealed via <see cref="Seal"/> and is immutable.
    /// </summary>
    public bool IsSealed => _sealed;

    /// <summary>
    /// Seals this registry so no additional helpers can be registered, making it safe to share as a
    /// process-wide singleton across concurrent <see cref="JitCompiler.Compile(IrModule, HostHelperRegistry?, CompilationOptions)"/> calls.
    /// </summary>
    public void Seal() => _sealed = true;

    internal IrFunctionSignature GetSignature(int index) => _helpers[index].Signature;

    /// <summary>
    /// Registers a managed helper callback with an explicit IR signature.
    /// </summary>
    /// <param name="signature">The IR parameter and return types expected by callers.</param>
    /// <param name="callback">The managed callback invoked when compiled code calls this helper.</param>
    /// <returns>The assigned <see cref="HelperId"/> corresponding to its zero-based registration index.</returns>
    public HelperId Register(IrFunctionSignature signature, HostHelperDelegate callback)
    {
        if (_sealed)
            throw new InvalidOperationException("Cannot register helpers on a sealed HostHelperRegistry.");
#if NET8_0_OR_GREATER
        ArgumentNullException.ThrowIfNull(signature);
        ArgumentNullException.ThrowIfNull(callback);
#else
        NetStandardPolyfills.ThrowIfNull(signature, nameof(signature));
        NetStandardPolyfills.ThrowIfNull(callback, nameof(callback));
#endif
        int id = _helpers.Count;
        _helpers.Add(new RegisteredHelper(signature, callback));
        return new HelperId(id);
    }

    /// <summary>
    /// Registers a unary <see cref="double"/> helper (<c>F64 -&gt; F64</c>), handling bit conversion automatically.
    /// </summary>
    /// <param name="fn">The managed function to invoke.</param>
    /// <returns>The assigned <see cref="HelperId"/>.</returns>
    public HelperId RegisterF64(Func<double, double> fn)
        => Register(new IrFunctionSignature(IrType.F64, IrType.F64),
            (_, args) => BitConverter.DoubleToInt64Bits(fn(BitConverter.Int64BitsToDouble(args[0]))));

    /// <summary>
    /// Registers a binary <see cref="double"/> helper (<c>(F64, F64) -&gt; F64</c>), handling bit conversion automatically.
    /// </summary>
    /// <param name="fn">The managed function to invoke.</param>
    /// <returns>The assigned <see cref="HelperId"/>.</returns>
    public HelperId RegisterF64(Func<double, double, double> fn)
        => Register(new IrFunctionSignature(IrType.F64, IrType.F64, IrType.F64),
            (_, args) => BitConverter.DoubleToInt64Bits(fn(
                BitConverter.Int64BitsToDouble(args[0]),
                BitConverter.Int64BitsToDouble(args[1]))));

    /// <summary>
    /// Registers a unary 64-bit integer helper (<c>I64 -&gt; I64</c>).
    /// </summary>
    /// <param name="fn">The managed function to invoke.</param>
    /// <returns>The assigned <see cref="HelperId"/>.</returns>
    public HelperId RegisterI64(Func<long, long> fn)
        => Register(new IrFunctionSignature(IrType.I64, IrType.I64),
            (_, args) => fn(args[0]));

    /// <summary>
    /// Registers a unary 32-bit integer helper (<c>I32 -&gt; I32</c>).
    /// </summary>
    /// <param name="fn">The managed function to invoke.</param>
    /// <returns>The assigned <see cref="HelperId"/>.</returns>
    public HelperId RegisterI32(Func<int, int> fn)
        => Register(new IrFunctionSignature(IrType.I32, IrType.I32),
            (_, args) => fn((int)args[0]));

    /// <summary>
    /// Registers a managed helper callback that receives the active <see cref="ExecutionHost"/>.
    /// </summary>
    /// <param name="signature">The IR parameter and return types expected by callers.</param>
    /// <param name="callback">The managed callback invoked when compiled code calls this helper.</param>
    /// <returns>The assigned <see cref="HelperId"/>.</returns>
    public HelperId RegisterWithHost(IrFunctionSignature signature, HostHelperDelegate callback)
        => Register(signature, callback);

    internal void ValidateAgainst(IrModule module)
    {
        if (_helpers.Count < module.ExpectedHelpers.Length)
            throw new InvalidOperationException(
                $"Module expects {module.ExpectedHelpers.Length} helpers, but HostHelperRegistry only has {_helpers.Count}.");

        for (int i = 0; i < module.ExpectedHelpers.Length; i++)
        {
            var expected = module.ExpectedHelpers[i];
            var actual = _helpers[i].Signature;
            if (expected.ReturnType != actual.ReturnType || !ParametersEqual(expected.Parameters, actual.Parameters))
            {
                throw new InvalidOperationException(
                    $"Helper {i} signature mismatch: module expects {expected}, registry provides {actual}.");
            }
        }
    }

    private static bool ParametersEqual(System.Collections.Immutable.ImmutableArray<IrType> a, System.Collections.Immutable.ImmutableArray<IrType> b)
    {
        if (a.Length != b.Length)
            return false;
        for (int i = 0; i < a.Length; i++)
        {
            if (a[i] != b[i])
                return false;
        }
        return true;
    }

    internal long InvokeManaged(int helperId, ExecutionHost host, ReadOnlySpan<long> args)
    {
        return _helpers[helperId].Callback(host, args);
    }

    internal HostHelperRegistry Clone()
    {
        var copy = new HostHelperRegistry();
        copy._helpers.AddRange(_helpers);
        return copy;
    }
}

/// <summary>
/// Static [UnmanagedCallersOnly] trampolines + SIMD-accelerated scan intrinsics shared by x64, ARM64, and Interpreter.
/// Every helper takes &lt;= 4 integer/pointer args so all args pass in registers across Win64, SysV, and ARM64.
/// </summary>
internal static unsafe class BuiltInRuntimeHelpers
{
#if NET8_0_OR_GREATER
    private static readonly nint[] s_managedTable = BuildManagedTable();
    private static readonly GCHandle s_managedTableHandle = GCHandle.Alloc(s_managedTable, GCHandleType.Pinned);

    private static readonly Backends.X64.X64ScanStubs.StubTable? s_x64Stubs = TryBuildX64Stubs();
    private static readonly nint[] s_nativeTable = BuildNativeTable();
    private static readonly GCHandle s_nativeTableHandle = GCHandle.Alloc(s_nativeTable, GCHandleType.Pinned);

    public static nint* ManagedTablePtr => (nint*)s_managedTableHandle.AddrOfPinnedObject();
    public static nint* NativeTablePtr => (nint*)s_nativeTableHandle.AddrOfPinnedObject();
    public static nint* TablePtr => NativeTablePtr;
    public static bool UsingNativeScanStubs => s_x64Stubs is not null;

    private static Backends.X64.X64ScanStubs.StubTable? TryBuildX64Stubs()
    {
        if (System.Runtime.Intrinsics.X86.X86Base.X64.IsSupported && JitCompiler.IsNativeJitSupported)
        {
            try { return Backends.X64.X64ScanStubs.Build(); }
            catch { return null; }
        }
        return null;
    }

    private static nint[] BuildManagedTable()
    {
        var tbl = new nint[BuiltInHelperIndex.Count];
        tbl[BuiltInHelperIndex.DispatchUserHelper] = (nint)(delegate* unmanaged<NativeExecContext*, int, long*, int, long>)&DispatchUserHelper;
        tbl[BuiltInHelperIndex.MatchBytes] = (nint)(delegate* unmanaged<NativeExecContext*, long, long, int, long>)&MatchBytes;
        tbl[BuiltInHelperIndex.FindCharU16] = (nint)(delegate* unmanaged<NativeExecContext*, int, int, int, long>)&FindCharU16;
        tbl[BuiltInHelperIndex.FindCharRangeU16] = (nint)(delegate* unmanaged<NativeExecContext*, int, int, long, long>)&FindCharRangeU16;
        tbl[BuiltInHelperIndex.FindCharBitmapU16] = (nint)(delegate* unmanaged<NativeExecContext*, int, int, int, long>)&FindCharBitmapU16;
        tbl[BuiltInHelperIndex.SkipCharRangeU16] = (nint)(delegate* unmanaged<NativeExecContext*, int, int, long, long>)&SkipCharRangeU16;
        tbl[BuiltInHelperIndex.SkipCharBitmapU16] = (nint)(delegate* unmanaged<NativeExecContext*, int, int, int, long>)&SkipCharBitmapU16;
        tbl[BuiltInHelperIndex.FindByteU8] = (nint)(delegate* unmanaged<NativeExecContext*, int, int, int, long>)&FindByteU8;
        tbl[BuiltInHelperIndex.FloorF64] = (nint)(delegate* unmanaged<NativeExecContext*, long, long, long, long>)&FloorF64;
        tbl[BuiltInHelperIndex.CeilF64] = (nint)(delegate* unmanaged<NativeExecContext*, long, long, long, long>)&CeilF64;
        tbl[BuiltInHelperIndex.CopyDataToBuf] = (nint)(delegate* unmanaged<NativeExecContext*, long, long, int, long>)&CopyDataToBuf;
        return tbl;
    }

    private static nint[] BuildNativeTable()
    {
        var tbl = (nint[])s_managedTable.Clone();
        if (s_x64Stubs is not null)
        {
            tbl[BuiltInHelperIndex.MatchBytes] = s_x64Stubs.MatchBytes;
            tbl[BuiltInHelperIndex.FindCharU16] = s_x64Stubs.FindCharU16;
            tbl[BuiltInHelperIndex.FindCharRangeU16] = s_x64Stubs.FindCharRangeU16;
            tbl[BuiltInHelperIndex.FindCharBitmapU16] = s_x64Stubs.FindCharBitmapU16;
            tbl[BuiltInHelperIndex.SkipCharRangeU16] = s_x64Stubs.SkipCharRangeU16;
            tbl[BuiltInHelperIndex.SkipCharBitmapU16] = s_x64Stubs.SkipCharBitmapU16;
            tbl[BuiltInHelperIndex.FindByteU8] = s_x64Stubs.FindByteU8;
            tbl[BuiltInHelperIndex.CopyDataToBuf] = s_x64Stubs.CopyDataToBuf;
        }
        return tbl;
    }

    public static nint DispatchUserHelperWasmPtr =>
        (nint)(delegate* unmanaged<NativeExecContext*, int, int, long, long, long, long, long>)&DispatchUserHelperWasm;

    [UnmanagedCallersOnly]
    private static long DispatchUserHelperWasm(
        NativeExecContext* ctx,
        int helperId,
        int argCount,
        long a0,
        long a1,
        long a2,
        long a3)
    {
        long* args = stackalloc long[4];
        args[0] = a0;
        args[1] = a1;
        args[2] = a2;
        args[3] = a3;
        return DispatchUserHelperCore(ctx, helperId, args, argCount);
    }

    [UnmanagedCallersOnly]
    private static long DispatchUserHelper(NativeExecContext* ctx, int helperId, long* argsPtr, int argCount)
        => DispatchUserHelperCore(ctx, helperId, argsPtr, argCount);

    private static long DispatchUserHelperCore(NativeExecContext* ctx, int helperId, long* argsPtr, int argCount)
    {
        var host = ExecutionHost.Current;
        if (host is null || !host.IsInUse || host.Registry is null || (uint)helperId >= (uint)host.Registry.Count)
        {
            ctx->TrapCode = (int)TrapKind.InvalidHelperId;
            return 0;
        }

        try
        {
            var args = new ReadOnlySpan<long>(argsPtr, argCount);
            return host.Registry.InvokeManaged(helperId, host, args);
        }
        catch (Exception ex)
        {
            host.CapturedException = ex;
            ctx->TrapCode = (int)TrapKind.HostException;
            return 0;
        }
    }

    [UnmanagedCallersOnly]
    private static long FloorF64(NativeExecContext* ctx, long doubleBits, long unused1, long unused2)
        => BitConverter.DoubleToInt64Bits(Math.Floor(BitConverter.Int64BitsToDouble(doubleBits)));

    [UnmanagedCallersOnly]
    private static long CeilF64(NativeExecContext* ctx, long doubleBits, long unused1, long unused2)
        => BitConverter.DoubleToInt64Bits(Math.Ceiling(BitConverter.Int64BitsToDouble(doubleBits)));
#else
    public static bool UsingNativeScanStubs => false;
#endif

#if NET8_0_OR_GREATER
    [UnmanagedCallersOnly]
#endif
    internal static long MatchBytes(NativeExecContext* ctx, long packedBufDataIds, long packedOffsets, int byteLen)
    {
        int bufId = (int)(packedBufDataIds & 0xFFFFFFFF);
        int dataId = (int)((ulong)packedBufDataIds >> 32);
        int bufOff = (int)(packedOffsets & 0xFFFFFFFF);
        int dataOff = (int)((ulong)packedOffsets >> 32);

        if ((uint)bufId >= (uint)ctx->BufferCount)
        {
            ctx->TrapCode = (int)TrapKind.InvalidBufferId;
            return 0;
        }
        if ((uint)dataId >= (uint)ctx->DataCount)
        {
            ctx->TrapCode = (int)TrapKind.DataOutOfBounds;
            return 0;
        }

        ref readonly var buf = ref ctx->Buffers[bufId];
        ref readonly var data = ref ctx->Data[dataId];

        if (byteLen < 0 || bufOff < 0 || dataOff < 0)
            return 0;
        if ((long)bufOff + byteLen > buf.ByteLength)
            return 0;
        if ((long)dataOff + byteLen > data.ByteLength)
        {
            ctx->TrapCode = (int)TrapKind.DataOutOfBounds;
            return 0;
        }

        var spanA = new ReadOnlySpan<byte>(buf.Ptr + bufOff, byteLen);
        var spanB = new ReadOnlySpan<byte>(data.Ptr + dataOff, byteLen);
        return spanA.SequenceEqual(spanB) ? 1 : 0;
    }

#if NET8_0_OR_GREATER
    [UnmanagedCallersOnly]
#endif
    internal static long CopyDataToBuf(NativeExecContext* ctx, long packedBufDataIds, long packedOffsets, int byteLen)
    {
        int bufId = (int)(packedBufDataIds & 0xFFFFFFFF);
        int dataId = (int)((ulong)packedBufDataIds >> 32);
        int dstOff = (int)(packedOffsets & 0xFFFFFFFF);
        int srcOff = (int)((ulong)packedOffsets >> 32);

        if ((uint)bufId >= (uint)ctx->BufferCount)
        {
            ctx->TrapCode = (int)TrapKind.InvalidBufferId;
            return 0;
        }
        if ((uint)dataId >= (uint)ctx->DataCount)
        {
            ctx->TrapCode = (int)TrapKind.DataOutOfBounds;
            return 0;
        }

        ref readonly var buf = ref ctx->Buffers[bufId];
        ref readonly var data = ref ctx->Data[dataId];

        if ((buf.Flags & (uint)BufferFlags.Writable) == 0)
        {
            ctx->TrapCode = (int)TrapKind.ReadOnlyBuffer;
            return 0;
        }
        if (byteLen < 0 || dstOff < 0 || (long)dstOff + byteLen > buf.ByteLength)
        {
            ctx->TrapCode = (int)TrapKind.BufferOutOfBounds;
            return 0;
        }
        if (srcOff < 0 || (long)srcOff + byteLen > data.ByteLength)
        {
            ctx->TrapCode = (int)TrapKind.DataOutOfBounds;
            return 0;
        }

        if (byteLen == 0)
            return 0;

        new ReadOnlySpan<byte>(data.Ptr + srcOff, byteLen).CopyTo(new Span<byte>(buf.Ptr + dstOff, byteLen));
        return 0;
    }

#if NET8_0_OR_GREATER
    [UnmanagedCallersOnly]
#endif
    internal static long FindCharU16(NativeExecContext* ctx, int bufId, int startCharIdx, int targetChar)
    {
        if (!TryGetCharSpan(ctx, bufId, startCharIdx, out var slice))
            return -1;

        int found = slice.IndexOf((char)targetChar);
        return found < 0 ? -1 : startCharIdx + found;
    }

#if NET8_0_OR_GREATER
    [UnmanagedCallersOnly]
#endif
    internal static long FindCharRangeU16(NativeExecContext* ctx, int bufId, int startCharIdx, long packedLoHi)
    {
        if (!TryGetCharSpan(ctx, bufId, startCharIdx, out var slice))
            return -1;

        char lo = (char)(packedLoHi & 0xFFFF);
        char hi = (char)((packedLoHi >> 16) & 0xFFFF);
        if (lo > hi) return -1;
#if NET8_0_OR_GREATER
        int found = slice.IndexOfAnyInRange(lo, hi);
#else
        int found = -1;
        for (int i = 0; i < slice.Length; i++)
        {
            char c = slice[i];
            if (c >= lo && c <= hi) { found = i; break; }
        }
#endif
        return found < 0 ? -1 : startCharIdx + found;
    }

#if NET8_0_OR_GREATER
    [UnmanagedCallersOnly]
#endif
    internal static long FindCharBitmapU16(NativeExecContext* ctx, int bufId, int startCharIdx, int dataId)
    {
        if (!TryGetCharSpan(ctx, bufId, startCharIdx, out var slice))
            return -1;
        if ((uint)dataId >= (uint)ctx->DataCount || ctx->Data[dataId].ByteLength < 16)
        {
            ctx->TrapCode = (int)TrapKind.DataOutOfBounds;
            return -1;
        }

        byte* bmp = ctx->Data[dataId].Ptr;
        for (int i = 0; i < slice.Length; i++)
        {
            uint c = slice[i];
            if (c < 128 && (bmp[c >> 3] & (1 << (int)(c & 7))) != 0)
                return startCharIdx + i;
        }
        return -1;
    }

#if NET8_0_OR_GREATER
    [UnmanagedCallersOnly]
#endif
    internal static long SkipCharRangeU16(NativeExecContext* ctx, int bufId, int startCharIdx, long packedLoHi)
    {
        if (!TryGetCharSpan(ctx, bufId, startCharIdx, out var slice))
            return startCharIdx < 0 ? 0 : startCharIdx;

        char lo = (char)(packedLoHi & 0xFFFF);
        char hi = (char)((packedLoHi >> 16) & 0xFFFF);
        if (lo > hi) return startCharIdx;
#if NET8_0_OR_GREATER
        int found = slice.IndexOfAnyExceptInRange(lo, hi);
#else
        int found = -1;
        for (int i = 0; i < slice.Length; i++)
        {
            char c = slice[i];
            if (c < lo || c > hi) { found = i; break; }
        }
#endif
        return found < 0 ? startCharIdx + slice.Length : startCharIdx + found;
    }

#if NET8_0_OR_GREATER
    [UnmanagedCallersOnly]
#endif
    internal static long SkipCharBitmapU16(NativeExecContext* ctx, int bufId, int startCharIdx, int dataId)
    {
        if (!TryGetCharSpan(ctx, bufId, startCharIdx, out var slice))
            return startCharIdx < 0 ? 0 : startCharIdx;
        if ((uint)dataId >= (uint)ctx->DataCount || ctx->Data[dataId].ByteLength < 16)
        {
            ctx->TrapCode = (int)TrapKind.DataOutOfBounds;
            return startCharIdx;
        }

        byte* bmp = ctx->Data[dataId].Ptr;
        for (int i = 0; i < slice.Length; i++)
        {
            uint c = slice[i];
            if (c >= 128 || (bmp[c >> 3] & (1 << (int)(c & 7))) == 0)
                return startCharIdx + i;
        }
        return startCharIdx + slice.Length;
    }

#if NET8_0_OR_GREATER
    [UnmanagedCallersOnly]
#endif
    internal static long FindByteU8(NativeExecContext* ctx, int bufId, int startByteIdx, int targetByte)
    {
        if ((uint)bufId >= (uint)ctx->BufferCount)
        {
            ctx->TrapCode = (int)TrapKind.InvalidBufferId;
            return -1;
        }

        ref readonly var buf = ref ctx->Buffers[bufId];
        if (startByteIdx < 0 || startByteIdx >= buf.ByteLength)
            return -1;

        var slice = new ReadOnlySpan<byte>(buf.Ptr + startByteIdx, buf.ByteLength - startByteIdx);
        int found = slice.IndexOf((byte)targetByte);
        return found < 0 ? -1 : startByteIdx + found;
    }

    private static bool TryGetCharSpan(NativeExecContext* ctx, int bufId, int startCharIdx, out ReadOnlySpan<char> slice)
    {
        if ((uint)bufId >= (uint)ctx->BufferCount)
        {
            ctx->TrapCode = (int)TrapKind.InvalidBufferId;
            slice = default;
            return false;
        }

        ref readonly var buf = ref ctx->Buffers[bufId];
        int charLen = buf.ByteLength >> 1;
        if (startCharIdx < 0 || startCharIdx >= charLen)
        {
            slice = default;
            return false;
        }

        slice = new ReadOnlySpan<char>((char*)buf.Ptr + startCharIdx, charLen - startCharIdx);
        return true;
    }
}
