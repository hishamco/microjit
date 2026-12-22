#if NETSTANDARD2_0
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace System.Runtime.CompilerServices
{
    internal static class IsExternalInit { }

    [AttributeUsage(AttributeTargets.Parameter, AllowMultiple = false, Inherited = false)]
    internal sealed class CallerArgumentExpressionAttribute : Attribute
    {
        public string ParameterName { get; }
        public CallerArgumentExpressionAttribute(string parameterName) => ParameterName = parameterName;
    }
}

namespace System.Diagnostics.CodeAnalysis
{
    [AttributeUsage(AttributeTargets.Field | AttributeTargets.Parameter | AttributeTargets.Property | AttributeTargets.ReturnValue, Inherited = false)]
    internal sealed class NotNullAttribute : Attribute { }

    [AttributeUsage(AttributeTargets.Parameter, Inherited = false)]
    internal sealed class NotNullWhenAttribute : Attribute
    {
        public bool ReturnValue { get; }
        public NotNullWhenAttribute(bool returnValue) => ReturnValue = returnValue;
    }

    [AttributeUsage(AttributeTargets.Parameter, Inherited = false)]
    internal sealed class MaybeNullWhenAttribute : Attribute
    {
        public bool ReturnValue { get; }
        public MaybeNullWhenAttribute(bool returnValue) => ReturnValue = returnValue;
    }

    [AttributeUsage(AttributeTargets.Method, Inherited = false)]
    internal sealed class DoesNotReturnAttribute : Attribute { }

    [AttributeUsage(AttributeTargets.Parameter | AttributeTargets.Property | AttributeTargets.ReturnValue, AllowMultiple = true, Inherited = false)]
    internal sealed class NotNullIfNotNullAttribute : Attribute
    {
        public string ParameterName { get; }
        public NotNullIfNotNullAttribute(string parameterName) => ParameterName = parameterName;
    }
}

namespace System
{
    internal readonly struct Index : IEquatable<Index>
    {
        private readonly int _value;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Index(int value, bool fromEnd = false)
        {
            if (value < 0)
                throw new ArgumentOutOfRangeException(nameof(value), "Non-negative number required.");
            _value = fromEnd ? ~value : value;
        }

        private Index(int value) => _value = value;

        public static Index Start => new(0);
        public static Index End => new(~0);

        public int Value => _value < 0 ? ~_value : _value;
        public bool IsFromEnd => _value < 0;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public int GetOffset(int length)
        {
            int offset = _value;
            if (IsFromEnd)
                offset += length + 1;
            return offset;
        }

        public bool Equals(Index other) => _value == other._value;
        public override bool Equals(object? value) => value is Index other && _value == other._value;
        public override int GetHashCode() => _value;
        public static implicit operator Index(int value) => new(value);
        public override string ToString() => IsFromEnd ? "^" + Value : Value.ToString();
    }

    internal readonly struct Range : IEquatable<Range>
    {
        public Index Start { get; }
        public Index End { get; }

        public Range(Index start, Index end)
        {
            Start = start;
            End = end;
        }

        public static Range StartAt(Index start) => new(start, Index.End);
        public static Range EndAt(Index end) => new(Index.Start, end);
        public static Range All => new(Index.Start, Index.End);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public (int Offset, int Length) GetOffsetAndLength(int length)
        {
            int start = Start.GetOffset(length);
            int end = End.GetOffset(length);
            if ((uint)end > (uint)length || (uint)start > (uint)end)
                throw new ArgumentOutOfRangeException(nameof(length));
            return (start, end - start);
        }

        public bool Equals(Range other) => other.Start.Equals(Start) && other.End.Equals(End);
        public override bool Equals(object? value) => value is Range other && Equals(other);
        public override int GetHashCode() => Start.GetHashCode() * 31 + End.GetHashCode();
        public override string ToString() => $"{Start}..{End}";
    }

    internal struct HashCode
    {
        private int _hash;
        private bool _initialized;

        public void Add<T>(T value)
        {
            int h = value is null ? 0 : EqualityComparer<T>.Default.GetHashCode(value);
            if (!_initialized)
            {
                _hash = h;
                _initialized = true;
            }
            else
            {
                unchecked
                {
                    uint rol5 = ((uint)_hash << 5) | ((uint)_hash >> 27);
                    _hash = ((int)rol5 + _hash) ^ h;
                }
            }
        }

        public int ToHashCode() => _hash;
    }

    internal static class NetStandard20StaticPolyfills
    {
        private const double Ln2 = 0.69314718055994530941723212145818;

        extension(ArgumentNullException)
        {
            public static void ThrowIfNull(
                [NotNull] object? argument,
                [CallerArgumentExpression(nameof(argument))] string? paramName = null)
            {
                if (argument is null)
                    throw new ArgumentNullException(paramName);
            }
        }

        extension(ArgumentException)
        {
            public static void ThrowIfNullOrWhiteSpace(
                [NotNull] string? argument,
                [CallerArgumentExpression(nameof(argument))] string? paramName = null)
            {
                if (argument is null)
                    throw new ArgumentNullException(paramName);
                if (string.IsNullOrWhiteSpace(argument))
                    throw new ArgumentException("The value cannot be an empty string or composed entirely of whitespace.", paramName);
            }
        }

        extension(Array)
        {
            public static void Fill<T>(T[] array, T value)
            {
                if (array is null) throw new ArgumentNullException(nameof(array));
                array.AsSpan().Fill(value);
            }
        }

        extension(Math)
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static double Log2(double x) => Math.Log(x) / Ln2;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static double FusedMultiplyAdd(double x, double y, double z) => (x * y) + z;
        }

        extension(BitConverter)
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static int SingleToInt32Bits(float value) => Unsafe.As<float, int>(ref value);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float Int32BitsToSingle(int value) => Unsafe.As<int, float>(ref value);
        }
    }

    internal static class MathF
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Sqrt(float x) => (float)Math.Sqrt(x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Abs(float x) => Math.Abs(x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Floor(float x) => (float)Math.Floor(x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Ceiling(float x) => (float)Math.Ceiling(x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float FusedMultiplyAdd(float x, float y, float z) => (float)(((double)x * (double)y) + (double)z);
    }
}

namespace System.Numerics
{
    internal static class BitOperations
    {
        public static int LeadingZeroCount(uint value)
        {
            if (value == 0) return 32;
            int n = 0;
            if ((value & 0xFFFF0000u) == 0) { n += 16; value <<= 16; }
            if ((value & 0xFF000000u) == 0) { n += 8; value <<= 8; }
            if ((value & 0xF0000000u) == 0) { n += 4; value <<= 4; }
            if ((value & 0xC0000000u) == 0) { n += 2; value <<= 2; }
            if ((value & 0x80000000u) == 0) { n += 1; }
            return n;
        }

        public static int LeadingZeroCount(ulong value)
        {
            uint hi = (uint)(value >> 32);
            return hi != 0 ? LeadingZeroCount(hi) : 32 + LeadingZeroCount((uint)value);
        }

        public static int TrailingZeroCount(uint value)
        {
            if (value == 0) return 32;
            int n = 0;
            if ((value & 0x0000FFFFu) == 0) { n += 16; value >>= 16; }
            if ((value & 0x000000FFu) == 0) { n += 8; value >>= 8; }
            if ((value & 0x0000000Fu) == 0) { n += 4; value >>= 4; }
            if ((value & 0x00000003u) == 0) { n += 2; value >>= 2; }
            if ((value & 0x00000001u) == 0) { n += 1; }
            return n;
        }

        public static int TrailingZeroCount(ulong value)
        {
            uint lo = (uint)value;
            return lo != 0 ? TrailingZeroCount(lo) : 32 + TrailingZeroCount((uint)(value >> 32));
        }

        public static int PopCount(uint value)
        {
            value -= (value >> 1) & 0x55555555u;
            value = (value & 0x33333333u) + ((value >> 2) & 0x33333333u);
            return (int)((((value + (value >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24);
        }

        public static int PopCount(ulong value)
            => PopCount((uint)value) + PopCount((uint)(value >> 32));
    }
}

namespace System.Collections.Generic
{
    internal sealed class ReferenceEqualityComparer : IEqualityComparer<object?>
    {
        public static ReferenceEqualityComparer Instance { get; } = new();

        private ReferenceEqualityComparer() { }

        public new bool Equals(object? x, object? y) => ReferenceEquals(x, y);

        public int GetHashCode(object? obj) => RuntimeHelpers.GetHashCode(obj!);
    }
}

namespace MicroJit
{
    internal static unsafe class NetStandardPolyfills
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static void ThrowIfNull([NotNull] object? argument, string? paramName = null)
        {
            if (argument is null)
                throw new ArgumentNullException(paramName);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static void* Alloc(nuint byteCount)
        {
            if (byteCount == 0) byteCount = 1;
            return (void*)Marshal.AllocHGlobal((IntPtr)(long)byteCount);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static void* AllocZeroed(nuint byteCount)
        {
            void* ptr = Alloc(byteCount);
            if (byteCount > 0)
                new Span<byte>(ptr, checked((int)byteCount)).Clear();
            return ptr;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static void Free(void* ptr)
        {
            if (ptr is not null)
                Marshal.FreeHGlobal((IntPtr)ptr);
        }
    }
}
#endif
