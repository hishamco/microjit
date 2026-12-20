using System.Collections.Concurrent;
using System.Diagnostics.Metrics;
using MicroJit.Expressions;
using MicroJit.Ir;
using MicroJit.Runtime;
using Xunit;

namespace MicroJit.Tests;

public sealed class MetricsTests
{
    private static IrModule BuildSimpleModule(int constDataBytes = 0, int repeatAddCount = 1)
    {
        var mb = new IrModuleBuilder();
        if (constDataBytes > 0)
            mb.AddConstData(new byte[constDataBytes]);

        var fn = mb.DefineFunction("f", IrType.I32, IrType.I32);
        var acc = fn.ArgI32(0);
        var one = fn.ConstI32(1);
        for (int i = 0; i < repeatAddCount; i++)
            acc = fn.Add(acc, one);
        fn.Return(acc);
        return mb.Build();
    }

    [Fact]
    public void MemoryStats_TracksNativeModule_ConstData_DeferredDispose_AndStandaloneBlock()
    {
        var before = JitCompiler.GetMemoryStats();

        // 1) Small native module with 2 KB embedded ConstData + deferred release while ExecutionSession is active
        var ir = BuildSimpleModule(constDataBytes: 2048);
        var mod = JitCompiler.Compile(ir, backend: JitBackendKind.NativeJit);
        int codeBytes = mod.MachineCodeBytes;
        Assert.True(codeBytes > 0);

        var during = JitCompiler.GetMemoryStats();
        Assert.True(during.LiveModules >= 1);
        Assert.True(during.LiveMachineCodeBytes >= codeBytes);
        Assert.True(during.MappedExecutableBytes > 0);
        Assert.True(during.UnmanagedDataBytes >= 2048);
        Assert.True(during.TotalModulesCompiled > before.TotalModulesCompiled);
        Assert.True(during.TotalMachineCodeBytesEmitted >= before.TotalMachineCodeBytesEmitted + codeBytes);

        // Hold an active session lease; Dispose() must defer freeing native resources until session exits
        long freedBeforeDispose;
        using (var session = mod.CreateSession("f"))
        {
            Assert.Equal(42, session.InvokeI32(41));
            freedBeforeDispose = JitCompiler.GetMemoryStats().TotalModulesFreed;
            mod.Dispose();
            Assert.True(mod.IsDisposed);
            Assert.Equal(1, mod.ActiveExecutionCount);
        }

        var afterDispose = JitCompiler.GetMemoryStats();
        Assert.Equal(0, mod.ActiveExecutionCount);
        Assert.True(afterDispose.TotalModulesFreed > freedBeforeDispose);

        // 2) Large module (> 32 KB machine code) triggers standalone OS executable allocation + immediate unmap on Dispose
        var largeIr = BuildSimpleModule(repeatAddCount: 12000);
        long unmappedBeforeLarge = JitCompiler.GetMemoryStats().TotalExecutableBytesUnmapped;
        using (var largeMod = JitCompiler.Compile(largeIr, backend: JitBackendKind.NativeJit))
        {
            Assert.True(largeMod.MachineCodeBytes > 32 * 1024);
            var largeStats = JitCompiler.GetMemoryStats();
            Assert.True(largeStats.ActiveStandaloneBlocks >= 1);
            Assert.True(largeStats.MappedExecutableBytes >= largeMod.MachineCodeBytes);
            Assert.Equal(12001, largeMod.GetFunction("f").InvokeI32(1));
        }

        var afterLarge = JitCompiler.GetMemoryStats();
        Assert.True(afterLarge.TotalExecutableBytesUnmapped >= unmappedBeforeLarge + 32 * 1024);

        // 3) Interpreted module compiles and frees cleanly with 0 emitted native bytes
        long compiledBeforeInterp = JitCompiler.GetMemoryStats().TotalModulesCompiled;
        long freedBeforeInterp = JitCompiler.GetMemoryStats().TotalModulesFreed;
        using (var interpMod = JitCompiler.Compile(BuildSimpleModule(), backend: JitBackendKind.Interpreter))
        {
            Assert.Equal(0, interpMod.MachineCodeBytes);
            Assert.Equal(11, interpMod.GetFunction("f").InvokeI32(10));
        }

        var afterInterp = JitCompiler.GetMemoryStats();
        Assert.True(afterInterp.TotalModulesCompiled > compiledBeforeInterp);
        Assert.True(afterInterp.TotalModulesFreed > freedBeforeInterp);
    }

    [Fact]
    public void DefaultMeter_PublishesAllInstruments_AndRecordsCompileDuration()
    {
        var published = new ConcurrentDictionary<string, Instrument>();
        var intMeasurements = new ConcurrentDictionary<string, int>();
        var longMeasurements = new ConcurrentDictionary<string, long>();
        var compileDurations = new ConcurrentBag<(double Ms, string? Backend)>();

        using var listener = new MeterListener();
        listener.InstrumentPublished = (instrument, meterListener) =>
        {
            if (instrument.Meter.Name == JitMetrics.MeterName)
            {
                published[instrument.Name] = instrument;
                meterListener.EnableMeasurementEvents(instrument);
            }
        };
        listener.SetMeasurementEventCallback<int>((inst, value, _, _) => intMeasurements[inst.Name] = value);
        listener.SetMeasurementEventCallback<long>((inst, value, _, _) => longMeasurements[inst.Name] = value);
        listener.SetMeasurementEventCallback<double>((inst, value, tags, _) =>
        {
            if (inst.Name == JitMetrics.CompileDurationInstrument)
            {
                string? backend = null;
                foreach (var tag in tags)
                {
                    if (tag.Key == "microjit.backend")
                        backend = tag.Value?.ToString();
                }
                compileDurations.Add((value, backend));
            }
        });

        JitMetrics.Initialize();
        listener.Start();

        // Verify all 12 built-in instruments are published on the "MicroJit" meter
        string[] expectedInstruments =
        [
            JitMetrics.ModulesLiveInstrument,
            JitMetrics.CodeLiveBytesInstrument,
            JitMetrics.ExecutableMappedBytesInstrument,
            JitMetrics.ExecutableSlabsInstrument,
            JitMetrics.ExecutableStandaloneBlocksInstrument,
            JitMetrics.UnmanagedDataBytesInstrument,
            JitMetrics.ModulesCompiledInstrument,
            JitMetrics.ModulesFreedInstrument,
            JitMetrics.CodeEmittedBytesInstrument,
            JitMetrics.ExecutableTotalMappedBytesInstrument,
            JitMetrics.ExecutableTotalUnmappedBytesInstrument,
            JitMetrics.CompileDurationInstrument,
        ];

        foreach (string name in expectedInstruments)
            Assert.True(published.ContainsKey(name), $"Expected instrument '{name}' to be published on Meter '{JitMetrics.MeterName}'.");

        // Compile both a native module (via Expressions) and an interpreted module while listener is active
        var x = JitExpression.Parameter<int>("x");
        using var exprNative = JitExpression.Func<int, int>(x * 2 + 1, x)
            .Compile(new JitCompileOptions { Backend = JitBackendKind.NativeJit });
        using var exprInterp = JitExpression.Func<int, int>(x * 2 + 1, x)
            .Compile(new JitCompileOptions { Backend = JitBackendKind.Interpreter });

        Assert.Equal(21, exprNative.Delegate(10));
        Assert.Equal(21, exprInterp.Delegate(10));

        listener.RecordObservableInstruments();

        // Verify compile duration histogram recorded both backends
        Assert.Contains(compileDurations, d => d.Backend == "native" && d.Ms >= 0.0);
        Assert.Contains(compileDurations, d => d.Backend == "interpreter" && d.Ms >= 0.0);

        // Verify observable gauges & counters produced non-negative live readings
        Assert.True(intMeasurements[JitMetrics.ModulesLiveInstrument] >= 2);
        Assert.True(longMeasurements[JitMetrics.CodeLiveBytesInstrument] >= exprNative.MachineCodeBytes);
        Assert.True(longMeasurements[JitMetrics.ExecutableMappedBytesInstrument] > 0);
        Assert.True(intMeasurements[JitMetrics.ExecutableSlabsInstrument] >= 0);
        Assert.True(intMeasurements[JitMetrics.ExecutableStandaloneBlocksInstrument] >= 0);
        Assert.True(longMeasurements[JitMetrics.UnmanagedDataBytesInstrument] >= 0);
        Assert.True(longMeasurements[JitMetrics.ModulesCompiledInstrument] >= 2);
        Assert.True(longMeasurements[JitMetrics.ModulesFreedInstrument] >= 0);
        Assert.True(longMeasurements[JitMetrics.CodeEmittedBytesInstrument] >= exprNative.MachineCodeBytes);
        Assert.True(longMeasurements[JitMetrics.ExecutableTotalMappedBytesInstrument] > 0);
        Assert.True(longMeasurements[JitMetrics.ExecutableTotalUnmappedBytesInstrument] >= 0);
    }
}
