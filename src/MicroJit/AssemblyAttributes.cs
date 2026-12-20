#if NET8_0_OR_GREATER
using System.Runtime.CompilerServices;

// MicroJit uses strictly blittable [LibraryImport] P/Invokes, [UnmanagedCallersOnly] trampolines,
// and unmanaged function pointers. Disabling runtime marshalling prevents NativeAOT from pulling
// in legacy P/Invoke marshaling stubs and ANSI/Unicode string marshaling tables.
[assembly: DisableRuntimeMarshalling]
#endif
