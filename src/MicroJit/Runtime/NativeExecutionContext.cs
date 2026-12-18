using System.Runtime.InteropServices;
using MicroJit.Ir;

namespace MicroJit.Runtime;

/// <summary>
/// Exception thrown when compiled or interpreted code hits a runtime safety trap
/// (buffer out-of-bounds, divide-by-zero, fuel exhaustion, stack overflow, read-only write, etc.).
/// </summary>
public sealed class JitTrapException : Exception
{
    public TrapKind Trap { get; }

    public JitTrapException(TrapKind trap, string? message = null)
        : base(message ?? $"MicroJit runtime trap: {trap}")
    {
        Trap = trap;
    }
}

/// <summary>
/// Configuration options for invoking a compiled function.
/// </summary>
public readonly struct ExecutionOptions
{
    public static readonly ExecutionOptions Default = new()
    {
        Fuel = 1_000_000,
        MaxRecursionDepth = 256,
    };

    public long Fuel { get; init; }
    public int MaxRecursionDepth { get; init; }
}

/// <summary>
/// Fixed-layout unmanaged buffer descriptor shared identically by x64, ARM64, and Interpreter.
/// Size = 16 bytes.
/// </summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeBufferDescriptor
{
    public const int OffsetPtr = 0;
    public const int OffsetByteLength = 8;
    public const int OffsetFlags = 12;
    public const int StructSize = 16;

    public byte* Ptr;        // +0  (8 bytes)
    public int ByteLength;   // +8  (4 bytes)
    public uint Flags;       // +12 (4 bytes)
}

/// <summary>
/// Fixed-layout unmanaged read-only constant data descriptor.
/// Size = 16 bytes.
/// </summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeDataDescriptor
{
    public const int OffsetPtr = 0;
    public const int OffsetByteLength = 8;
    public const int StructSize = 16;

    public byte* Ptr;        // +0  (8 bytes)
    public int ByteLength;   // +8  (4 bytes)
    public int Reserved;     // +12 (4 bytes)
}

/// <summary>
/// Fixed-layout unmanaged execution context passed as Arg0 (and pinned in CTX register) to every JIT'd function.
/// All field offsets are identical on Windows/Linux/macOS x64 and ARM64.
/// </summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeExecContext
{
    public const int OffsetFuel = 0;
    public const int OffsetTrapCode = 8;
    public const int OffsetRecursionDepth = 12;
    public const int OffsetMaxRecursionDepth = 16;
    public const int OffsetBufferCount = 20;
    public const int OffsetBuffers = 24;
    public const int OffsetDataCount = 32;
    public const int OffsetHelperCount = 36;
    public const int OffsetData = 40;
    public const int OffsetBuiltInHelpers = 48;
    public const int OffsetLocalFunctions = 56;
    public const int OffsetManagedStateHandle = 64;

    public long Fuel;                         // +0  (8 bytes)
    public int TrapCode;                      // +8  (4 bytes)
    public int RecursionDepth;                // +12 (4 bytes)
    public int MaxRecursionDepth;             // +16 (4 bytes)
    public int BufferCount;                   // +20 (4 bytes)
    public NativeBufferDescriptor* Buffers;   // +24 (8 bytes)
    public int DataCount;                     // +32 (4 bytes)
    public int HelperCount;                   // +36 (4 bytes)
    public NativeDataDescriptor* Data;        // +40 (8 bytes)
    public nint* BuiltInHelpers;              // +48 (8 bytes)
    public nint* LocalFunctions;              // +56 (8 bytes)
    public nint ManagedStateHandle;           // +64 (8 bytes)
}

/// <summary>
/// Indices into NativeExecContext.BuiltInHelpers (every built-in helper takes &lt;= 4 integer/ptr args
/// so all arguments pass strictly in registers on Win64, SysV x64, and AAPCS64 ARM64).
/// </summary>
internal static class BuiltInHelperIndex
{
    public const int DispatchUserHelper = 0;  // (ctx, helperId, long* argsPtr, argCount) -> long
    public const int MatchBytes = 1;          // (ctx, packedBufDataIds, packedOffsets, byteLen) -> long (0/1)
    public const int FindCharU16 = 2;         // (ctx, bufId, startCharIdx, targetChar) -> long (idx or -1)
    public const int FindCharRangeU16 = 3;    // (ctx, bufId, startCharIdx, packedLoHi) -> long
    public const int FindCharBitmapU16 = 4;   // (ctx, bufId, startCharIdx, dataId) -> long
    public const int SkipCharRangeU16 = 5;    // (ctx, bufId, startCharIdx, packedLoHi) -> long
    public const int SkipCharBitmapU16 = 6;   // (ctx, bufId, startCharIdx, dataId) -> long
    public const int FindByteU8 = 7;          // (ctx, bufId, startByteIdx, targetByte) -> long
    public const int FloorF64 = 8;            // (ctx, doubleBits, 0, 0) -> doubleBits
    public const int CeilF64 = 9;             // (ctx, doubleBits, 0, 0) -> doubleBits
    public const int Count = 10;
}

/// <summary>
/// Managed host context passed to user-registered C# helper delegates.
/// Provides safe access to the HandleTable and buffers without exposing raw pointers.
/// </summary>
public sealed class ExecutionHost
{
    private HandleTable? _handles;
    public HandleTable Handles => _handles ??= new HandleTable();
    internal Exception? CapturedException { get; set; }
    internal HostHelperRegistry? Registry { get; }

    internal ExecutionHost(HandleTable? handles, HostHelperRegistry? registry)
    {
        _handles = handles;
        Registry = registry;
    }
}
