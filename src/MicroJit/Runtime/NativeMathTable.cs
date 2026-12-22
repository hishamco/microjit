#if NET8_0_OR_GREATER
using System.Runtime.InteropServices;
#endif
using MicroJit.Ir;

namespace MicroJit.Runtime;

/// <summary>
/// Resolves direct native C <c>libm</c> function pointers (<c>double(double)</c> and <c>double(double, double)</c>)
/// at process startup via <c>NativeLibrary</c> (100% NativeAOT and trim safe) with managed
/// <c>[UnmanagedCallersOnly]</c> fallbacks if an OS symbol is unavailable.
/// </summary>
internal static unsafe class NativeMathTable
{
    public static bool IsUnaryTranscendental(IrOp op) => op is
        IrOp.SinF64 or IrOp.CosF64 or IrOp.TanF64 or
        IrOp.AsinF64 or IrOp.AcosF64 or IrOp.AtanF64 or
        IrOp.SinhF64 or IrOp.CoshF64 or IrOp.TanhF64 or
        IrOp.ExpF64 or IrOp.LogF64 or IrOp.Log10F64 or IrOp.Log2F64;

    public static bool IsBinaryTranscendental(IrOp op) => op is IrOp.PowF64 or IrOp.Atan2F64;

    public static bool IsTranscendental(IrOp op) => IsUnaryTranscendental(op) || IsBinaryTranscendental(op);

#if NET8_0_OR_GREATER
    private readonly struct Entry
    {
        public readonly nint Ptr;
        public readonly bool IsNative;

        public Entry(nint ptr, bool isNative)
        {
            Ptr = ptr;
            IsNative = isNative;
        }
    }

    private static readonly Entry s_sin;
    private static readonly Entry s_cos;
    private static readonly Entry s_tan;
    private static readonly Entry s_asin;
    private static readonly Entry s_acos;
    private static readonly Entry s_atan;
    private static readonly Entry s_sinh;
    private static readonly Entry s_cosh;
    private static readonly Entry s_tanh;
    private static readonly Entry s_exp;
    private static readonly Entry s_log;
    private static readonly Entry s_log10;
    private static readonly Entry s_log2;
    private static readonly Entry s_pow;
    private static readonly Entry s_atan2;
    private static readonly Entry s_floor;
    private static readonly Entry s_ceil;
    private static readonly Entry s_floorF32;
    private static readonly Entry s_ceilF32;
    private static readonly Entry s_fmaF64;
    private static readonly Entry s_fmaF32;

    static NativeMathTable()
    {
        nint libHandle = TryLoadMathLibrary();

        s_sin = Resolve(libHandle, "sin", (nint)(delegate* unmanaged<double, double>)&FallbackSin);
        s_cos = Resolve(libHandle, "cos", (nint)(delegate* unmanaged<double, double>)&FallbackCos);
        s_tan = Resolve(libHandle, "tan", (nint)(delegate* unmanaged<double, double>)&FallbackTan);
        s_asin = Resolve(libHandle, "asin", (nint)(delegate* unmanaged<double, double>)&FallbackAsin);
        s_acos = Resolve(libHandle, "acos", (nint)(delegate* unmanaged<double, double>)&FallbackAcos);
        s_atan = Resolve(libHandle, "atan", (nint)(delegate* unmanaged<double, double>)&FallbackAtan);
        s_sinh = Resolve(libHandle, "sinh", (nint)(delegate* unmanaged<double, double>)&FallbackSinh);
        s_cosh = Resolve(libHandle, "cosh", (nint)(delegate* unmanaged<double, double>)&FallbackCosh);
        s_tanh = Resolve(libHandle, "tanh", (nint)(delegate* unmanaged<double, double>)&FallbackTanh);
        s_exp = Resolve(libHandle, "exp", (nint)(delegate* unmanaged<double, double>)&FallbackExp);
        s_log = Resolve(libHandle, "log", (nint)(delegate* unmanaged<double, double>)&FallbackLog);
        s_log10 = Resolve(libHandle, "log10", (nint)(delegate* unmanaged<double, double>)&FallbackLog10);
        s_log2 = Resolve(libHandle, "log2", (nint)(delegate* unmanaged<double, double>)&FallbackLog2);
        s_pow = Resolve(libHandle, "pow", (nint)(delegate* unmanaged<double, double, double>)&FallbackPow);
        s_atan2 = Resolve(libHandle, "atan2", (nint)(delegate* unmanaged<double, double, double>)&FallbackAtan2);
        s_floor = Resolve(libHandle, "floor", (nint)(delegate* unmanaged<double, double>)&FallbackFloor);
        s_ceil = Resolve(libHandle, "ceil", (nint)(delegate* unmanaged<double, double>)&FallbackCeil);
        s_floorF32 = Resolve(libHandle, "floorf", (nint)(delegate* unmanaged<float, float>)&FallbackFloorF32);
        s_ceilF32 = Resolve(libHandle, "ceilf", (nint)(delegate* unmanaged<float, float>)&FallbackCeilF32);
        s_fmaF64 = Resolve(libHandle, "fma", (nint)(delegate* unmanaged<double, double, double, double>)&FallbackFmaF64);
        s_fmaF32 = Resolve(libHandle, "fmaf", (nint)(delegate* unmanaged<float, float, float, float>)&FallbackFmaF32);
    }

    private static nint TryLoadMathLibrary()
    {
        if (OperatingSystem.IsWindows())
        {
            if (NativeLibrary.TryLoad("ucrtbase.dll", out nint h)) return h;
            if (NativeLibrary.TryLoad("msvcrt.dll", out h)) return h;
            return 0;
        }
        if (OperatingSystem.IsMacOS())
        {
            return NativeLibrary.TryLoad("libSystem.B.dylib", out nint h) ? h : 0;
        }
        if (OperatingSystem.IsLinux() || OperatingSystem.IsFreeBSD())
        {
            if (NativeLibrary.TryLoad("libm.so.6", out nint h)) return h;
            if (NativeLibrary.TryLoad("libm.so", out h)) return h;
            if (NativeLibrary.TryLoad("libm.so.5", out h)) return h;
            return 0;
        }
        return 0;
    }

    private static Entry Resolve(nint libHandle, string exportName, nint managedFallback)
    {
        if (libHandle != 0 && NativeLibrary.TryGetExport(libHandle, exportName, out nint ptr) && ptr != 0)
            return new Entry(ptr, isNative: true);
        return new Entry(managedFallback, isNative: false);
    }

    public static nint GetFunctionPointer(IrOp op) => GetEntry(op).Ptr;

    public static bool IsNativeLibm(IrOp op) => GetEntry(op).IsNative;

    private static Entry GetEntry(IrOp op) => op switch
    {
        IrOp.SinF64 => s_sin,
        IrOp.CosF64 => s_cos,
        IrOp.TanF64 => s_tan,
        IrOp.AsinF64 => s_asin,
        IrOp.AcosF64 => s_acos,
        IrOp.AtanF64 => s_atan,
        IrOp.SinhF64 => s_sinh,
        IrOp.CoshF64 => s_cosh,
        IrOp.TanhF64 => s_tanh,
        IrOp.ExpF64 => s_exp,
        IrOp.LogF64 => s_log,
        IrOp.Log10F64 => s_log10,
        IrOp.Log2F64 => s_log2,
        IrOp.PowF64 => s_pow,
        IrOp.Atan2F64 => s_atan2,
        IrOp.FloorF64 => s_floor,
        IrOp.CeilF64 => s_ceil,
        IrOp.FloorF32 => s_floorF32,
        IrOp.CeilF32 => s_ceilF32,
        IrOp.FmaF64 => s_fmaF64,
        IrOp.FmaF32 => s_fmaF32,
        _ => throw new ArgumentOutOfRangeException(nameof(op), op, "Not a libm math opcode."),
    };

    [UnmanagedCallersOnly] private static double FallbackSin(double x) => Math.Sin(x);
    [UnmanagedCallersOnly] private static double FallbackCos(double x) => Math.Cos(x);
    [UnmanagedCallersOnly] private static double FallbackTan(double x) => Math.Tan(x);
    [UnmanagedCallersOnly] private static double FallbackAsin(double x) => Math.Asin(x);
    [UnmanagedCallersOnly] private static double FallbackAcos(double x) => Math.Acos(x);
    [UnmanagedCallersOnly] private static double FallbackAtan(double x) => Math.Atan(x);
    [UnmanagedCallersOnly] private static double FallbackSinh(double x) => Math.Sinh(x);
    [UnmanagedCallersOnly] private static double FallbackCosh(double x) => Math.Cosh(x);
    [UnmanagedCallersOnly] private static double FallbackTanh(double x) => Math.Tanh(x);
    [UnmanagedCallersOnly] private static double FallbackExp(double x) => Math.Exp(x);
    [UnmanagedCallersOnly] private static double FallbackLog(double x) => Math.Log(x);
    [UnmanagedCallersOnly] private static double FallbackLog10(double x) => Math.Log10(x);
    [UnmanagedCallersOnly] private static double FallbackLog2(double x) => Math.Log2(x);
    [UnmanagedCallersOnly] private static double FallbackPow(double x, double y) => Math.Pow(x, y);
    [UnmanagedCallersOnly] private static double FallbackAtan2(double y, double x) => Math.Atan2(y, x);
    [UnmanagedCallersOnly] private static double FallbackFloor(double x) => Math.Floor(x);
    [UnmanagedCallersOnly] private static double FallbackCeil(double x) => Math.Ceiling(x);
    [UnmanagedCallersOnly] private static float FallbackFloorF32(float x) => MathF.Floor(x);
    [UnmanagedCallersOnly] private static float FallbackCeilF32(float x) => MathF.Ceiling(x);
    [UnmanagedCallersOnly] private static double FallbackFmaF64(double x, double y, double z) => Math.FusedMultiplyAdd(x, y, z);
    [UnmanagedCallersOnly] private static float FallbackFmaF32(float x, float y, float z) => MathF.FusedMultiplyAdd(x, y, z);
#else
    public static nint GetFunctionPointer(IrOp op) => 0;

    public static bool IsNativeLibm(IrOp op) => false;
#endif
}
