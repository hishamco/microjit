using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
#if NET8_0_OR_GREATER
using System.Runtime.Intrinsics.Arm;
#endif

namespace MicroJit.Runtime;

/// <summary>
/// Point-in-time allocation and fragmentation statistics for a <see cref="CodeArena"/>.
/// </summary>
/// <param name="ActiveSlabCount">Number of currently OS-mapped shared executable slabs owned by this arena.</param>
/// <param name="MappedBytes">Total OS-mapped executable virtual memory bytes currently retained by this arena (slabs plus standalone blocks).</param>
/// <param name="LiveCodeBytes">Total emitted native machine code bytes across currently live blocks allocated from this arena.</param>
/// <param name="LiveBlockCount">Number of currently live compiled code blocks allocated from this arena.</param>
public readonly record struct CodeArenaStats(
    int ActiveSlabCount,
    long MappedBytes,
    long LiveCodeBytes,
    int LiveBlockCount);

/// <summary>
/// Scoped, memory-safe executable code arena for isolating native code lifetimes (e.g., per tenant,
/// per cache epoch, or per plugin) and preventing long-lived modules from pinning fragmented 64 KB slabs.
/// </summary>
/// <remarks>
/// Calling <see cref="Dispose"/> releases the arena's owner reference to its active slab and prevents new
/// compilations into the arena. Any previously compiled <see cref="CompiledModule"/> instances remain safely
/// executable via atomic reference counting until they are individually disposed, at which point every slab unmaps cleanly.
/// </remarks>
/// <example>
/// <code language="csharp">
/// using var arena = new CodeArena(slabSizeBytes: 32 * 1024);
/// using var module = JitCompiler.Compile(ir, new CompilationOptions { CodeArena = arena, RetainIr = false });
/// CodeArenaStats stats = arena.GetStats();
/// </code>
/// </example>
public sealed class CodeArena : IDisposable
{
    private const int DefaultSlabSizeConst = 64 * 1024;

#if NET8_0_OR_GREATER
    /// <summary>
    /// Gets the default process-wide shared executable code arena (64 KB slabs).
    /// </summary>
    public static CodeArena Shared { get; } = new(ExecutableCodeArena.Shared, isShared: true);

    internal ExecutableCodeArena Inner { get; }
    private readonly bool _isShared;

    /// <summary>Gets the OS-page-aligned slab size in bytes used by this arena.</summary>
    public int SlabSizeBytes => Inner.SlabSizeBytes;

    /// <summary>Gets a value indicating whether <see cref="Dispose"/> has been called on this arena.</summary>
    public bool IsDisposed => Inner.IsDisposed;

    private CodeArena(ExecutableCodeArena inner, bool isShared)
    {
        Inner = inner;
        _isShared = isShared;
    }

    /// <summary>
    /// Creates an isolated executable code arena with the specified slab size.
    /// </summary>
    /// <param name="slabSizeBytes">
    /// Desired slab size in bytes (rounded up to the OS page size; default 64 KB).
    /// Must be positive.
    /// </param>
    public CodeArena(int slabSizeBytes = DefaultSlabSizeConst)
    {
        if (slabSizeBytes <= 0)
            throw new ArgumentOutOfRangeException(nameof(slabSizeBytes), "Slab size must be positive.");
        Inner = new ExecutableCodeArena(slabSizeBytes);
        _isShared = false;
    }

    /// <summary>
    /// Returns an O(1), lock-free snapshot of this arena's current slab count, mapped bytes, and live code bytes.
    /// </summary>
    /// <returns>A <see cref="CodeArenaStats"/> snapshot.</returns>
    public CodeArenaStats GetStats() => Inner.GetStats();

    /// <summary>
    /// Releases this arena's owner reference to its active slab and disallows further allocations.
    /// Existing <see cref="CompiledModule"/> instances allocated from this arena remain safely executable until disposed.
    /// </summary>
    /// <exception cref="InvalidOperationException">Thrown if called on <see cref="Shared"/>.</exception>
    public void Dispose()
    {
        if (_isShared)
            throw new InvalidOperationException("Cannot dispose CodeArena.Shared.");
        Inner.Dispose();
    }
#else
    /// <summary>
    /// Gets the default process-wide shared executable code arena (64 KB slabs).
    /// </summary>
    public static CodeArena Shared { get; } = new(DefaultSlabSizeConst, isShared: true);

    private readonly bool _isShared;
    private volatile bool _disposed;

    /// <summary>Gets the configured slab size in bytes for this arena.</summary>
    public int SlabSizeBytes { get; }

    /// <summary>Gets a value indicating whether <see cref="Dispose"/> has been called on this arena.</summary>
    public bool IsDisposed => _disposed;

    private CodeArena(int slabSizeBytes, bool isShared)
    {
        SlabSizeBytes = slabSizeBytes;
        _isShared = isShared;
    }

    /// <summary>
    /// Creates an isolated executable code arena with the specified slab size.
    /// </summary>
    /// <param name="slabSizeBytes">Desired slab size in bytes (default 64 KB). Must be positive.</param>
    public CodeArena(int slabSizeBytes = DefaultSlabSizeConst)
    {
        if (slabSizeBytes <= 0)
            throw new ArgumentOutOfRangeException(nameof(slabSizeBytes), "Slab size must be positive.");
        SlabSizeBytes = slabSizeBytes;
        _isShared = false;
    }

    /// <summary>
    /// Returns a snapshot of this arena's current slab count, mapped bytes, and live code bytes.
    /// </summary>
    /// <returns>A <see cref="CodeArenaStats"/> snapshot.</returns>
    public CodeArenaStats GetStats() => default;

    /// <summary>
    /// Marks this arena as disposed.
    /// </summary>
    /// <exception cref="InvalidOperationException">Thrown if called on <see cref="Shared"/>.</exception>
    public void Dispose()
    {
        if (_isShared)
            throw new InvalidOperationException("Cannot dispose CodeArena.Shared.");
        _disposed = true;
    }
#endif
}

#if NET8_0_OR_GREATER
/// <summary>
/// Thread-safe, W^X-enforced slab arena for allocating executable machine code with near-zero syscall overhead.
/// Uses dual-mapped shared memory (RW view + RX view) on Linux/Windows and per-thread MAP_JIT on macOS ARM64,
/// so concurrent threads can safely execute from a slab while new code is bump-allocated into its unused tail.
/// Falls back transparently to single-block mmap+mprotect if dual-mapping is restricted by the OS sandbox.
/// </summary>
internal sealed unsafe class ExecutableCodeArena
{
    public const int DefaultSlabSize = 64 * 1024; // 64 KB per slab

    public static ExecutableCodeArena Shared { get; } = new(DefaultSlabSize);

    private readonly object _lock = new();
    private readonly int _slabSizeBytes;
    private DualMappedSlab? _currentSlab;
    private int _dualMapSupport; // 0 = unknown, 1 = supported, -1 = unsupported (fallback)
    private volatile bool _disposed;

    // Lock-free per-arena stats
    private int _activeSlabCount;
    private long _mappedBytes;
    private long _liveCodeBytes;
    private int _liveBlockCount;

    public int SlabSizeBytes => _slabSizeBytes;
    public bool IsDisposed => _disposed;

    public ExecutableCodeArena(int requestedSlabSize)
    {
        int pageSize = Math.Max(Environment.SystemPageSize, 4096);
        long aligned = ((long)requestedSlabSize + pageSize - 1) / pageSize * pageSize;
        if (aligned > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(requestedSlabSize), "Slab size exceeds maximum supported size.");
        _slabSizeBytes = (int)aligned;
    }

    public CodeArenaStats GetStats() => new(
        ActiveSlabCount: Volatile.Read(ref _activeSlabCount),
        MappedBytes: Volatile.Read(ref _mappedBytes),
        LiveCodeBytes: Volatile.Read(ref _liveCodeBytes),
        LiveBlockCount: Volatile.Read(ref _liveBlockCount));

    internal void OnSlabAllocated(long size)
    {
        Interlocked.Increment(ref _activeSlabCount);
        Interlocked.Add(ref _mappedBytes, size);
    }

    internal void OnSlabFreed(long size)
    {
        Interlocked.Decrement(ref _activeSlabCount);
        Interlocked.Add(ref _mappedBytes, -size);
    }

    internal void OnBlockAllocated(int codeLength, long standaloneMappedBytes)
    {
        Interlocked.Increment(ref _liveBlockCount);
        Interlocked.Add(ref _liveCodeBytes, codeLength);
        if (standaloneMappedBytes > 0)
            Interlocked.Add(ref _mappedBytes, standaloneMappedBytes);
    }

    internal void OnBlockFreed(int codeLength, long standaloneMappedBytes)
    {
        Interlocked.Decrement(ref _liveBlockCount);
        Interlocked.Add(ref _liveCodeBytes, -codeLength);
        if (standaloneMappedBytes > 0)
            Interlocked.Add(ref _mappedBytes, -standaloneMappedBytes);
    }

    public void Dispose()
    {
        DualMappedSlab? slabToRelease;
        lock (_lock)
        {
            if (_disposed) return;
            _disposed = true;
            slabToRelease = _currentSlab;
            _currentSlab = null;
        }
        slabToRelease?.Release();
    }

    /// <summary>
    /// Allocates and seals machine code into executable memory, returning a ref-counted handle.
    /// </summary>
    public ExecutableCodeBlock AllocateAndSeal(ReadOnlySpan<byte> machineCode)
    {
        if (_disposed)
            throw new ObjectDisposedException(nameof(CodeArena));
        if (machineCode.IsEmpty)
            throw new ArgumentException("Machine code buffer cannot be empty.", nameof(machineCode));

        // Large modules (> half a slab) get their own dedicated block so memory is returned promptly on Dispose.
        if (machineCode.Length > _slabSizeBytes / 2 || Volatile.Read(ref _dualMapSupport) < 0)
            return ExecutableCodeBlock.AllocateStandalone(machineCode, this);

        int alignedLen = (machineCode.Length + 15) & ~15;

        lock (_lock)
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(CodeArena));
            if (_dualMapSupport < 0)
                return ExecutableCodeBlock.AllocateStandalone(machineCode, this);

            if (_currentSlab is null || !_currentSlab.TryBumpAllocate(alignedLen, out int offset))
            {
                var nextSlab = DualMappedSlab.TryCreate(_slabSizeBytes, this);
                if (nextSlab is null)
                {
                    Volatile.Write(ref _dualMapSupport, -1);
                    return ExecutableCodeBlock.AllocateStandalone(machineCode, this);
                }

                Volatile.Write(ref _dualMapSupport, 1);
                // Release arena's owner reference on the old full slab; it stays alive until all slices dispose.
                _currentSlab?.Release();
                _currentSlab = nextSlab;

                if (!_currentSlab.TryBumpAllocate(alignedLen, out offset))
                    return ExecutableCodeBlock.AllocateStandalone(machineCode, this);
            }

            // Copy into the RW view (never executable) while readers execute from RX view (never writable).
            _currentSlab.WriteCode(offset, machineCode);
            _currentSlab.AddRef();
            return ExecutableCodeBlock.FromSlab(_currentSlab, this, offset, machineCode.Length);
        }
    }
}

/// <summary>
/// A single dual-mapped (RW + RX) or macOS MAP_JIT executable slab with atomic ref-counting.
/// Freed automatically once the arena rotates past it AND all ExecutableCodeBlocks allocated from it are disposed.
/// </summary>
internal sealed unsafe class DualMappedSlab
{
    private nint _rwBase;
    private nint _rxBase;
    private nint _winMappingHandle;
    private readonly nuint _size;
    private readonly bool _isMacArm64Jit;
    private readonly ExecutableCodeArena _ownerArena;
    private int _cursor;
    private int _refCount = 1; // Held by arena initially

    public nint RxBase => _rxBase;

    private DualMappedSlab(nint rwBase, nint rxBase, nuint size, nint winMappingHandle, bool isMacArm64Jit, ExecutableCodeArena ownerArena)
    {
        _rwBase = rwBase;
        _rxBase = rxBase;
        _size = size;
        _winMappingHandle = winMappingHandle;
        _isMacArm64Jit = isMacArm64Jit;
        _ownerArena = ownerArena;
        _ownerArena.OnSlabAllocated((long)size);
        JitMemoryTracker.OnSlabAllocated((long)size);
    }

    public static DualMappedSlab? TryCreate(int requestedSize, ExecutableCodeArena ownerArena)
    {
        nuint pageSize = (nuint)Environment.SystemPageSize;
        nuint size = (((nuint)requestedSize + pageSize - 1) / pageSize) * pageSize;

        if (OperatingSystem.IsLinux())
            return TryCreateLinuxMemfd(size, ownerArena);

        if (OperatingSystem.IsWindows())
            return TryCreateWindowsDualMap(size, ownerArena);

        if (OperatingSystem.IsMacOS() && ArmBase.Arm64.IsSupported)
            return TryCreateMacArm64Jit(size, ownerArena);

        return null;
    }

    private static DualMappedSlab? TryCreateLinuxMemfd(nuint size, ExecutableCodeArena ownerArena)
    {
        const uint MFD_CLOEXEC = 1;
        const int PROT_READ = 0x1;
        const int PROT_WRITE = 0x2;
        const int PROT_EXEC = 0x4;
        const int MAP_SHARED = 0x01;

        int fd;
        fixed (byte* pName = "microjit_slab\0"u8)
        {
            fd = NativeMemoryInterop.MemfdCreate(pName, MFD_CLOEXEC);
        }
        if (fd < 0)
            return null;

        try
        {
            if (NativeMemoryInterop.Ftruncate(fd, (nint)size) != 0)
                return null;

            nint rw = NativeMemoryInterop.Mmap(0, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (rw == -1 || rw == 0)
                return null;

            nint rx = NativeMemoryInterop.Mmap(0, size, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0);
            if (rx == -1 || rx == 0)
            {
                NativeMemoryInterop.Munmap(rw, size);
                return null;
            }

            return new DualMappedSlab(rw, rx, size, 0, isMacArm64Jit: false, ownerArena);
        }
        catch
        {
            return null;
        }
        finally
        {
            NativeMemoryInterop.CloseFd(fd);
        }
    }

    private static DualMappedSlab? TryCreateWindowsDualMap(nuint size, ExecutableCodeArena ownerArena)
    {
        const uint PAGE_EXECUTE_READWRITE = 0x40;
        const uint FILE_MAP_WRITE = 0x0002;
        const uint FILE_MAP_READ = 0x0004;
        const uint FILE_MAP_EXECUTE = 0x0020;

        nint hMap = NativeMemoryInterop.Win32.CreateFileMapping(-1, 0, PAGE_EXECUTE_READWRITE, (uint)((ulong)size >> 32), (uint)size, 0);
        if (hMap == 0)
            return null;

        nint rw = NativeMemoryInterop.Win32.MapViewOfFile(hMap, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, size);
        if (rw == 0)
        {
            NativeMemoryInterop.Win32.CloseHandle(hMap);
            return null;
        }

        nint rx = NativeMemoryInterop.Win32.MapViewOfFile(hMap, FILE_MAP_READ | FILE_MAP_EXECUTE, 0, 0, size);
        if (rx == 0)
        {
            NativeMemoryInterop.Win32.UnmapViewOfFile(rw);
            NativeMemoryInterop.Win32.CloseHandle(hMap);
            return null;
        }

        return new DualMappedSlab(rw, rx, size, hMap, isMacArm64Jit: false, ownerArena);
    }

    private static DualMappedSlab? TryCreateMacArm64Jit(nuint size, ExecutableCodeArena ownerArena)
    {
        const int PROT_READ = 0x1;
        const int PROT_WRITE = 0x2;
        const int PROT_EXEC = 0x4;
        const int MAP_PRIVATE = 0x0002;
        const int MAP_ANON = 0x1000;
        const int MAP_JIT = 0x0800;

        nint ptr = NativeMemoryInterop.Mmap(0, size, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);
        if (ptr == -1 || ptr == 0)
            return null;

        return new DualMappedSlab(ptr, ptr, size, 0, isMacArm64Jit: true, ownerArena);
    }

    public bool TryBumpAllocate(int alignedLength, out int offset)
    {
        if (_cursor + alignedLength > (int)_size)
        {
            offset = 0;
            return false;
        }
        offset = _cursor;
        _cursor += alignedLength;
        return true;
    }

    public void WriteCode(int offset, ReadOnlySpan<byte> code)
    {
        if (OperatingSystem.IsMacOS() && ArmBase.Arm64.IsSupported && _isMacArm64Jit)
        {
            NativeMemoryInterop.PthreadJitWriteProtectNp(0);
            try
            {
                code.CopyTo(new Span<byte>((void*)(_rwBase + offset), code.Length));
            }
            finally
            {
                NativeMemoryInterop.PthreadJitWriteProtectNp(1);
            }
            NativeMemoryInterop.SysIcacheInvalidate(_rxBase + offset, (nuint)code.Length);
            return;
        }

        code.CopyTo(new Span<byte>((void*)(_rwBase + offset), code.Length));
        Thread.MemoryBarrier();

        if (OperatingSystem.IsWindows())
            NativeMemoryInterop.Win32.FlushInstructionCache(NativeMemoryInterop.Win32.GetCurrentProcess(), _rxBase + offset, (nuint)code.Length);
        else if (ArmBase.Arm64.IsSupported)
            NativeMemoryInterop.ClearCacheLinux(_rxBase + offset, _rxBase + offset + code.Length);
    }

    public void AddRef() => Interlocked.Increment(ref _refCount);

    public void Release()
    {
        if (Interlocked.Decrement(ref _refCount) == 0)
        {
            Free();
            GC.SuppressFinalize(this);
        }
    }

    private void Free()
    {
        nint rx = Interlocked.Exchange(ref _rxBase, 0);
        nint rw = Interlocked.Exchange(ref _rwBase, 0);
        nint hMap = Interlocked.Exchange(ref _winMappingHandle, 0);
        if (rx == 0 && rw == 0 && hMap == 0)
            return;

        if (OperatingSystem.IsWindows())
        {
            if (rx != 0) NativeMemoryInterop.Win32.UnmapViewOfFile(rx);
            if (rw != 0 && rw != rx) NativeMemoryInterop.Win32.UnmapViewOfFile(rw);
            if (hMap != 0) NativeMemoryInterop.Win32.CloseHandle(hMap);
        }
        else
        {
            if (rx != 0) NativeMemoryInterop.Munmap(rx, _size);
            if (rw != 0 && rw != rx) NativeMemoryInterop.Munmap(rw, _size);
        }

        _ownerArena.OnSlabFreed((long)_size);
        JitMemoryTracker.OnSlabFreed((long)_size);
    }

    ~DualMappedSlab() => Free();
}

/// <summary>
/// Thread-safe, atomically ref-counted owner of W^X-enforced executable native memory
/// (either a slice inside a shared DualMappedSlab or a standalone OS page allocation).
/// </summary>
internal sealed unsafe class ExecutableCodeBlock : IDisposable
{
    private const int DisposedFlag = unchecked((int)0x8000_0000);
    private const int RefCountMask = 0x7FFF_FFFF;

    private nint _address;
    private readonly nuint _allocatedSize;
    private readonly int _codeLength;
    private readonly ExecutableCodeArena _ownerArena;
    private DualMappedSlab? _parentSlab;
    private int _state; // Bit 31 = disposed flag, Bits 0..30 = active ref count

    public nint BaseAddress => _address;
    public int CodeLength => _codeLength;
    public bool IsDisposed => (Volatile.Read(ref _state) & DisposedFlag) != 0;
    public int ActiveReferences => Volatile.Read(ref _state) & RefCountMask;

    private ExecutableCodeBlock(nint address, nuint allocatedSize, int codeLength, DualMappedSlab? parentSlab, ExecutableCodeArena ownerArena)
    {
        _address = address;
        _allocatedSize = allocatedSize;
        _codeLength = codeLength;
        _parentSlab = parentSlab;
        _ownerArena = ownerArena;
        _state = 1;
        long standaloneBytes = parentSlab is null ? (long)allocatedSize : 0;
        _ownerArena.OnBlockAllocated(codeLength, standaloneBytes);
        if (standaloneBytes > 0)
            JitMemoryTracker.OnStandaloneBlockAllocated(standaloneBytes);
    }

    public static ExecutableCodeBlock AllocateAndSeal(ReadOnlySpan<byte> machineCode, ExecutableCodeArena? arena = null)
        => (arena ?? ExecutableCodeArena.Shared).AllocateAndSeal(machineCode);

    internal static ExecutableCodeBlock FromSlab(DualMappedSlab slab, ExecutableCodeArena ownerArena, int offset, int codeLength)
        => new(slab.RxBase + offset, 0, codeLength, slab, ownerArena);

    internal static ExecutableCodeBlock AllocateStandalone(ReadOnlySpan<byte> machineCode, ExecutableCodeArena ownerArena)
    {
        nuint pageSize = (nuint)Environment.SystemPageSize;
        nuint allocSize = (((nuint)machineCode.Length + pageSize - 1) / pageSize) * pageSize;

        if (OperatingSystem.IsWindows())
            return AllocateWindows(machineCode, allocSize, ownerArena);
        if (OperatingSystem.IsMacOS())
            return AllocateMacOS(machineCode, allocSize, ownerArena);
        if (OperatingSystem.IsLinux() || OperatingSystem.IsFreeBSD())
            return AllocatePosix(machineCode, allocSize, ownerArena);

        throw new PlatformNotSupportedException("Dynamic executable memory allocation is not supported on this OS.");
    }

    private static ExecutableCodeBlock AllocateWindows(ReadOnlySpan<byte> code, nuint allocSize, ExecutableCodeArena ownerArena)
    {
        const uint MEM_COMMIT = 0x1000;
        const uint MEM_RESERVE = 0x2000;
        const uint PAGE_READWRITE = 0x04;
        const uint PAGE_EXECUTE_READ = 0x20;

        nint ptr = NativeMemoryInterop.Win32.VirtualAlloc(0, allocSize, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (ptr == 0)
            throw new OutOfMemoryException($"VirtualAlloc failed with Win32 error {Marshal.GetLastPInvokeError()}.");

        try
        {
            code.CopyTo(new Span<byte>((void*)ptr, code.Length));
            uint oldProtect;
            if (NativeMemoryInterop.Win32.VirtualProtect(ptr, allocSize, PAGE_EXECUTE_READ, &oldProtect) == 0)
                throw new InvalidOperationException($"VirtualProtect(RX) failed with Win32 error {Marshal.GetLastPInvokeError()}.");
            NativeMemoryInterop.Win32.FlushInstructionCache(NativeMemoryInterop.Win32.GetCurrentProcess(), ptr, allocSize);
            return new ExecutableCodeBlock(ptr, allocSize, code.Length, null, ownerArena);
        }
        catch
        {
            NativeMemoryInterop.Win32.VirtualFree(ptr, 0, 0x8000);
            throw;
        }
    }

    private static ExecutableCodeBlock AllocateMacOS(ReadOnlySpan<byte> code, nuint allocSize, ExecutableCodeArena ownerArena)
    {
        const int PROT_READ = 0x1;
        const int PROT_WRITE = 0x2;
        const int PROT_EXEC = 0x4;
        const int MAP_PRIVATE = 0x0002;
        const int MAP_ANON = 0x1000;
        const int MAP_JIT = 0x0800;

        bool isArm64 = ArmBase.Arm64.IsSupported;
        int flags = MAP_PRIVATE | MAP_ANON | (isArm64 ? MAP_JIT : 0);
        int prot = isArm64 ? (PROT_READ | PROT_WRITE | PROT_EXEC) : (PROT_READ | PROT_WRITE);

        nint ptr = NativeMemoryInterop.Mmap(0, allocSize, prot, flags, -1, 0);
        if (ptr == -1 || ptr == 0)
            throw new OutOfMemoryException($"mmap failed with errno {Marshal.GetLastPInvokeError()}.");

        try
        {
            if (ArmBase.Arm64.IsSupported)
            {
                NativeMemoryInterop.PthreadJitWriteProtectNp(0);
                try { code.CopyTo(new Span<byte>((void*)ptr, code.Length)); }
                finally { NativeMemoryInterop.PthreadJitWriteProtectNp(1); }
                NativeMemoryInterop.SysIcacheInvalidate(ptr, allocSize);
            }
            else
            {
                code.CopyTo(new Span<byte>((void*)ptr, code.Length));
                if (NativeMemoryInterop.Mprotect(ptr, allocSize, PROT_READ | PROT_EXEC) != 0)
                    throw new InvalidOperationException($"mprotect(RX) failed with errno {Marshal.GetLastPInvokeError()}.");
            }
            return new ExecutableCodeBlock(ptr, allocSize, code.Length, null, ownerArena);
        }
        catch
        {
            NativeMemoryInterop.Munmap(ptr, allocSize);
            throw;
        }
    }

    private static ExecutableCodeBlock AllocatePosix(ReadOnlySpan<byte> code, nuint allocSize, ExecutableCodeArena ownerArena)
    {
        const int PROT_READ = 0x1;
        const int PROT_WRITE = 0x2;
        const int PROT_EXEC = 0x4;
        const int MAP_PRIVATE = 0x02;
        const int MAP_ANONYMOUS = 0x20;

        nint ptr = NativeMemoryInterop.Mmap(0, allocSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ptr == -1 || ptr == 0)
            throw new OutOfMemoryException($"mmap failed with errno {Marshal.GetLastPInvokeError()}.");

        try
        {
            code.CopyTo(new Span<byte>((void*)ptr, code.Length));
            if (NativeMemoryInterop.Mprotect(ptr, allocSize, PROT_READ | PROT_EXEC) != 0)
                throw new InvalidOperationException($"mprotect(RX) failed with errno {Marshal.GetLastPInvokeError()}.");
            if (ArmBase.Arm64.IsSupported)
                NativeMemoryInterop.ClearCacheLinux(ptr, (nint)(ptr + (nint)allocSize));
            return new ExecutableCodeBlock(ptr, allocSize, code.Length, null, ownerArena);
        }
        catch
        {
            NativeMemoryInterop.Munmap(ptr, allocSize);
            throw;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool TryAddRef()
    {
        while (true)
        {
            int current = Volatile.Read(ref _state);
            if ((current & DisposedFlag) != 0 || (current & RefCountMask) == 0)
                return false;
            if (Interlocked.CompareExchange(ref _state, current + 1, current) == current)
                return true;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Release()
    {
        while (true)
        {
            int current = Volatile.Read(ref _state);
            int refs = current & RefCountMask;
            if (refs <= 0) return;
            int next = (current & DisposedFlag) | (refs - 1);
            if (Interlocked.CompareExchange(ref _state, next, current) == current)
            {
                if (refs - 1 == 0) FreeMemory();
                return;
            }
        }
    }

    public void Dispose()
    {
        while (true)
        {
            int current = Volatile.Read(ref _state);
            if ((current & DisposedFlag) != 0) return;
            int nextRefs = (current & RefCountMask) - 1;
            int next = DisposedFlag | nextRefs;
            if (Interlocked.CompareExchange(ref _state, next, current) == current)
            {
                if (nextRefs == 0) FreeMemory();
                GC.SuppressFinalize(this);
                return;
            }
        }
    }

    private void FreeMemory()
    {
        nint addr = Interlocked.Exchange(ref _address, 0);
        if (addr == 0) return;

        var slab = Interlocked.Exchange(ref _parentSlab, null);
        if (slab is not null)
        {
            _ownerArena.OnBlockFreed(_codeLength, 0);
            slab.Release();
            return;
        }

        if (OperatingSystem.IsWindows())
            NativeMemoryInterop.Win32.VirtualFree(addr, 0, 0x8000);
        else
            NativeMemoryInterop.Munmap(addr, _allocatedSize);

        _ownerArena.OnBlockFreed(_codeLength, (long)_allocatedSize);
        if (_allocatedSize > 0)
            JitMemoryTracker.OnStandaloneBlockFreed((long)_allocatedSize);
    }

    ~ExecutableCodeBlock() => FreeMemory();
}

/// <summary>
/// Strictly blittable, source-generated [LibraryImport] P/Invokes for executable memory allocation across Linux, macOS, and Windows.
/// </summary>
internal static unsafe partial class NativeMemoryInterop
{
    [LibraryImport("libc", EntryPoint = "memfd_create", SetLastError = true)]
    public static partial int MemfdCreate(byte* name, uint flags);

    [LibraryImport("libc", EntryPoint = "ftruncate", SetLastError = true)]
    public static partial int Ftruncate(int fd, nint length);

    [LibraryImport("libc", EntryPoint = "close", SetLastError = true)]
    public static partial int CloseFd(int fd);

    [LibraryImport("libc", EntryPoint = "mmap", SetLastError = true)]
    public static partial nint Mmap(nint addr, nuint length, int prot, int flags, int fd, nint offset);

    [LibraryImport("libc", EntryPoint = "mprotect", SetLastError = true)]
    public static partial int Mprotect(nint addr, nuint length, int prot);

    [LibraryImport("libc", EntryPoint = "munmap", SetLastError = true)]
    public static partial int Munmap(nint addr, nuint length);

    [LibraryImport("libSystem.B.dylib", EntryPoint = "pthread_jit_write_protect_np")]
    public static partial void PthreadJitWriteProtectNp(int enabled);

    [LibraryImport("libSystem.B.dylib", EntryPoint = "sys_icache_invalidate")]
    public static partial void SysIcacheInvalidate(nint start, nuint len);

    [LibraryImport("libgcc_s.so.1", EntryPoint = "__clear_cache")]
    public static partial void ClearCacheLinux(nint begin, nint end);

    internal static unsafe partial class Win32
    {
        [LibraryImport("kernel32.dll", EntryPoint = "CreateFileMappingW", SetLastError = true)]
        [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
        public static partial nint CreateFileMapping(nint hFile, nint lpAttributes, uint flProtect, uint dwMaxSizeHigh, uint dwMaxSizeLow, nint lpName);

        [LibraryImport("kernel32.dll", SetLastError = true)]
        [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
        public static partial nint MapViewOfFile(nint hFileMappingObject, uint dwDesiredAccess, uint dwFileOffsetHigh, uint dwFileOffsetLow, nuint dwNumberOfBytesToMap);

        [LibraryImport("kernel32.dll", SetLastError = true)]
        [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
        public static partial int UnmapViewOfFile(nint lpBaseAddress);

        [LibraryImport("kernel32.dll", SetLastError = true)]
        [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
        public static partial int CloseHandle(nint hObject);

        [LibraryImport("kernel32.dll")]
        [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
        public static partial nint GetCurrentProcess();

        [LibraryImport("kernel32.dll", SetLastError = true)]
        [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
        public static partial int FlushInstructionCache(nint hProcess, nint lpBaseAddress, nuint dwSize);

        [LibraryImport("kernel32.dll", SetLastError = true)]
        [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
        public static partial nint VirtualAlloc(nint lpAddress, nuint dwSize, uint flAllocationType, uint flProtect);

        [LibraryImport("kernel32.dll", SetLastError = true)]
        [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
        public static partial int VirtualProtect(nint lpAddress, nuint dwSize, uint flNewProtect, uint* lpflOldProtect);

        [LibraryImport("kernel32.dll", SetLastError = true)]
        [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
        public static partial int VirtualFree(nint lpAddress, nuint dwSize, uint dwFreeType);
    }
}
#endif
