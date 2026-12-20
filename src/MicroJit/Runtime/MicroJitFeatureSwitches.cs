#if NET9_0_OR_GREATER
using System.Diagnostics.CodeAnalysis;
#endif

namespace MicroJit.Runtime;

/// <summary>
/// Compile-time trimming feature switches recognized by the .NET trimmer (ILLink) and NativeAOT (ILC).
/// </summary>
internal static class MicroJitFeatureSwitches
{
    /// <summary>
    /// Controls whether the managed IR interpreter fallback (<see cref="JitBackendKind.Interpreter"/>) is retained.
    /// Consuming NativeAOT apps targeting x64/ARM64 can set <c>&lt;MicroJitEnableInterpreter&gt;false&lt;/MicroJitEnableInterpreter&gt;</c>
    /// to trim <see cref="Backends.IrInterpreter"/> from the published binary.
    /// </summary>
#if NET9_0_OR_GREATER
    [FeatureSwitchDefinition("MicroJit.EnableInterpreter")]
#endif
    internal static bool IsInterpreterEnabled { get; } =
        AppContext.TryGetSwitch("MicroJit.EnableInterpreter", out bool enabled) ? enabled : true;

    internal static NotSupportedException CreateInterpreterDisabledException() =>
        new("The MicroJit IR interpreter has been disabled via the 'MicroJit.EnableInterpreter' feature switch.");
}
