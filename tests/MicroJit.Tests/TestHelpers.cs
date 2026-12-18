using MicroJit.Ir;
using MicroJit.Runtime;
using Xunit;

namespace MicroJit.Tests;

public static class BackendTestData
{
    public static TheoryData<JitBackendKind> AllBackends()
    {
        var data = new TheoryData<JitBackendKind> { JitBackendKind.Interpreter };
        if (JitCompiler.IsNativeJitSupported)
            data.Add(JitBackendKind.NativeJit);
        return data;
    }

    public static void AssertTrap(TrapKind expected, Action action)
    {
        var ex = Assert.Throws<JitTrapException>(action);
        Assert.Equal(expected, ex.Trap);
    }

    public static void AssertDoubleBitsEqual(double expected, double actual)
    {
        Assert.Equal(BitConverter.DoubleToInt64Bits(expected), BitConverter.DoubleToInt64Bits(actual));
    }
}
