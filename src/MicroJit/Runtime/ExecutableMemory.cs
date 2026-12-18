using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace MicroJit.Runtime;

/// <summary>
/// Thread-safe, W^X-enforced slab arena for allocating executable machine code with near-zero syscall overhead.
/// Uses dual-mapped shared memory (RW view + RX view) on Linux/Windows and per-thread MAP_JIT on macOS ARM64,
/// so concurrent threads can safely execute from a slab while new code is bump-allocated into its unused tail.
/// Falls back transparently to single-block mmap+mprotect if dual-mapping is restricted by the OS sandbox.
/// </summary>
internal sealed unsafe class ExecutableCodeArena
{
    public const int DefaultSlabSize = 64 * 1024; // 64 KB per slab

    public static ExecutableCodeArena Shared { get; } = new();

    private readonly object _lock = new();
    private DualMappedSlab? _currentSlab;
    private int _dualMapSupport; // 0 = unknown, 1 = supported, -1 = unsupported (fallback)

    /// <summary>
    /// Allocates and seals machine code into executable memory, returning a ref-counted handle.
    /// </summary>
    public ExecutableCodeBlock AllocateAndSeal(ReadOnlySpan<byte> machineCode)
    {
        if (machineCode.IsEmpty)
            throw new ArgumentException("Machine code buffer cannot be empty.", nameof(machineCode));

        // Large modules (> half a slab) get their own dedicated block so memory is returned promptly on Dispose.
        if (machineCode.Length > DefaultSlabSize / 2 || Volatile.Read(ref _dualMapSupport) < 0)
            return ExecutableCodeBlock.AllocateStandalone(machineCode);

        int alignedLen = (machineCode.Length + 15) & ~15;

        lock (_lock)
        {
            if (_dualMapSupport < 0)
                return ExecutableCodeBlock.AllocateStandalone(machineCode);

            if (_currentSlab is null || !_currentSlab.TryBumpAllocate(alignedLen, out int offset))
            {
                var nextSlab = DualMappedSlab.TryCreate(DefaultSlabSize);
                if (nextSlab is null)
                {
                    Volatile.Write(ref _dualMapSupport, -1);
                    return ExecutableCodeBlock.AllocateStandalone(machineCode);
                }

                Volatile.Write(ref _dualMapSupport, 1);
                // Release arena's owner reference on the old full slab; it stays alive until all slices dispose.
                _currentSlab?.Release();
                _currentSlab = nextSlab;

                if (!_currentSlab.TryBumpAllocate(alignedLen, out offset))
                    return ExecutableCodeBlock.AllocateStandalone(machineCode);
            }

            // Copy into the RW view (never executable) while readers execute from RX view (never writable).
            _currentSlab.WriteCode(offset, machineCode);
            _currentSlab.AddRef();
            return ExecutableCodeBlock.FromSlab(_currentSlab, offset, machineCode.Length);
        }
    }
}

/// <summary>
/// A single 64 KB dual-mapped (RW + RX) or macOS MAP_JIT executable slab with atomic ref-counting.
/// Freed automatically once the arena rotates past it AND all ExecutableCodeBlocks allocated from it are disposed.
/// </summary>
internal sealed unsafe class DualMappedSlab
{
    private nint _rwBase;
    private nint _rxBase;
    private nint _winMappingHandle;
    private readonly nuint _size;
    private readonly bool _isMacArm64Jit;
    private int _cursor;
    private int _refCount = 1; // Held by arena initially

    public nint RxBase => _rxBase;

    private DualMappedSlab(nint rwBase, nint rxBase, nuint size, nint winMappingHandle, bool isMacArm64Jit)
    {
        _rwBase = rwBase;
        _rxBase = rxBase;
        _size = size;
        _winMappingHandle = winMappingHandle;
        _isMacArm64Jit = isMacArm64Jit;
    }

    public static DualMappedSlab? TryCreate(int requestedSize)
    {
        nuint pageSize = (nuint)Environment.SystemPageSize;
        nuint size = (((nuint)requestedSize + pageSize - 1) / pageSize) * pageSize;

        if (OperatingSystem.IsLinux())
            return TryCreateLinuxMemfd(size);

        if (OperatingSystem.IsWindows())
            return TryCreateWindowsDualMap(size);

        if (OperatingSystem.IsMacOS() && RuntimeInformation.ProcessArchitecture == Architecture.Arm64)
            return TryCreateMacArm64Jit(size);

        return null;
    }

    private static DualMappedSlab? TryCreateLinuxMemfd(nuint size)
    {
        const uint MFD_CLOEXEC = 1;
        const int PROT_READ = 0x1;
        const int PROT_WRITE = 0x2;
        const int PROT_EXEC = 0x4;
        const int MAP_SHARED = 0x01;

        int fd = MemfdCreate("microjit_slab", MFD_CLOEXEC);
        if (fd < 0)
            return null;

        try
        {
            if (Ftruncate(fd, (nint)size) != 0)
                return null;

            nint rw = Mmap(0, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (rw == -1 || rw == 0)
                return null;

            nint rx = Mmap(0, size, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0);
            if (rx == -1 || rx == 0)
            {
                Munmap(rw, size);
                return null;
            }

            return new DualMappedSlab(rw, rx, size, 0, isMacArm64Jit: false);
        }
        catch
        {
            return null;
        }
        finally
        {
            CloseFd(fd);
        }
    }

    private static DualMappedSlab? TryCreateWindowsDualMap(nuint size)
    {
        const uint PAGE_EXECUTE_READWRITE = 0x40;
        const uint FILE_MAP_WRITE = 0x0002;
        const uint FILE_MAP_READ = 0x0004;
        const uint FILE_MAP_EXECUTE = 0x0020;

        nint hMap = CreateFileMapping(-1, 0, PAGE_EXECUTE_READWRITE, (uint)((ulong)size >> 32), (uint)size, null);
        if (hMap == 0)
            return null;

        nint rw = MapViewOfFile(hMap, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, size);
        if (rw == 0)
        {
            CloseHandle(hMap);
            return null;
        }

        nint rx = MapViewOfFile(hMap, FILE_MAP_READ | FILE_MAP_EXECUTE, 0, 0, size);
        if (rx == 0)
        {
            UnmapViewOfFile(rw);
            CloseHandle(hMap);
            return null;
        }

        return new DualMappedSlab(rw, rx, size, hMap, isMacArm64Jit: false);
    }

    private static DualMappedSlab? TryCreateMacArm64Jit(nuint size)
    {
        const int PROT_READ = 0x1;
        const int PROT_WRITE = 0x2;
        const int PROT_EXEC = 0x4;
        const int MAP_PRIVATE = 0x0002;
        const int MAP_ANON = 0x1000;
        const int MAP_JIT = 0x0800;

        nint ptr = Mmap(0, size, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);
        if (ptr == -1 || ptr == 0)
            return null;

        return new DualMappedSlab(ptr, ptr, size, 0, isMacArm64Jit: true);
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
        if (_isMacArm64Jit)
        {
            PthreadJitWriteProtectNp(0);
            try
            {
                code.CopyTo(new Span<byte>((void*)(_rwBase + offset), code.Length));
            }
            finally
            {
                PthreadJitWriteProtectNp(1);
            }
            SysIcacheInvalidate(_rxBase + offset, (nuint)code.Length);
            return;
        }

        code.CopyTo(new Span<byte>((void*)(_rwBase + offset), code.Length));
        Thread.MemoryBarrier();

        if (OperatingSystem.IsWindows())
            FlushInstructionCache(GetCurrentProcess(), _rxBase + offset, (nuint)code.Length);
        else if (RuntimeInformation.ProcessArchitecture == Architecture.Arm64)
            ClearCacheLinux(_rxBase + offset, _rxBase + offset + code.Length);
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

        if (OperatingSystem.IsWindows())
        {
            if (rx != 0) UnmapViewOfFile(rx);
            if (rw != 0 && rw != rx) UnmapViewOfFile(rw);
            if (hMap != 0) CloseHandle(hMap);
        }
        else
        {
            if (rx != 0) Munmap(rx, _size);
            if (rw != 0 && rw != rx) Munmap(rw, _size);
        }
    }

    ~DualMappedSlab() => Free();

    [DllImport("libc", EntryPoint = "memfd_create", SetLastError = true, CharSet = CharSet.Ansi)]
    private static extern int MemfdCreate(string name, uint flags);

    [DllImport("libc", EntryPoint = "ftruncate", SetLastError = true)]
    private static extern int Ftruncate(int fd, nint length);

    [DllImport("libc", EntryPoint = "close", SetLastError = true)]
    private static extern int CloseFd(int fd);

    [DllImport("libc", EntryPoint = "mmap", SetLastError = true)]
    private static extern nint Mmap(nint addr, nuint length, int prot, int flags, int fd, nint offset);

    [DllImport("libc", EntryPoint = "munmap", SetLastError = true)]
    private static extern int Munmap(nint addr, nuint length);

    [DllImport("libSystem.B.dylib", EntryPoint = "pthread_jit_write_protect_np")]
    private static extern void PthreadJitWriteProtectNp(int enabled);

    [DllImport("libSystem.B.dylib", EntryPoint = "sys_icache_invalidate")]
    private static extern void SysIcacheInvalidate(nint start, nuint len);

    [DllImport("libgcc_s.so.1", EntryPoint = "__clear_cache")]
    private static extern void ClearCacheLinux(nint begin, nint end);

    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    private static extern nint CreateFileMapping(nint hFile, nint lpAttributes, uint flProtect, uint dwMaxSizeHigh, uint dwMaxSizeLow, string? lpName);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern nint MapViewOfFile(nint hFileMappingObject, uint dwDesiredAccess, uint dwFileOffsetHigh, uint dwFileOffsetLow, nuint dwNumberOfBytesToMap);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool UnmapViewOfFile(nint lpBaseAddress);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool CloseHandle(nint hObject);

    [DllImport("kernel32.dll")]
    private static extern nint GetCurrentProcess();

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool FlushInstructionCache(nint hProcess, nint lpBaseAddress, nuint dwSize);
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
    private DualMappedSlab? _parentSlab;
    private int _state; // Bit 31 = disposed flag, Bits 0..30 = active ref count

    public nint BaseAddress => _address;
    public int CodeLength => _codeLength;
    public bool IsDisposed => (Volatile.Read(ref _state) & DisposedFlag) != 0;
    public int ActiveReferences => Volatile.Read(ref _state) & RefCountMask;

    private ExecutableCodeBlock(nint address, nuint allocatedSize, int codeLength, DualMappedSlab? parentSlab)
    {
        _address = address;
        _allocatedSize = allocatedSize;
        _codeLength = codeLength;
        _parentSlab = parentSlab;
        _state = 1;
    }

    public static ExecutableCodeBlock AllocateAndSeal(ReadOnlySpan<byte> machineCode)
        => ExecutableCodeArena.Shared.AllocateAndSeal(machineCode);

    internal static ExecutableCodeBlock FromSlab(DualMappedSlab slab, int offset, int codeLength)
        => new(slab.RxBase + offset, 0, codeLength, slab);

    internal static ExecutableCodeBlock AllocateStandalone(ReadOnlySpan<byte> machineCode)
    {
        nuint pageSize = (nuint)Environment.SystemPageSize;
        nuint allocSize = (((nuint)machineCode.Length + pageSize - 1) / pageSize) * pageSize;

        if (OperatingSystem.IsWindows())
            return AllocateWindows(machineCode, allocSize);
        if (OperatingSystem.IsMacOS())
            return AllocateMacOS(machineCode, allocSize);
        if (OperatingSystem.IsLinux() || OperatingSystem.IsFreeBSD())
            return AllocatePosix(machineCode, allocSize);

        throw new PlatformNotSupportedException("Dynamic executable memory allocation is not supported on this OS.");
    }

    private static ExecutableCodeBlock AllocateWindows(ReadOnlySpan<byte> code, nuint allocSize)
    {
        const uint MEM_COMMIT = 0x1000;
        const uint MEM_RESERVE = 0x2000;
        const uint PAGE_READWRITE = 0x04;
        const uint PAGE_EXECUTE_READ = 0x20;

        nint ptr = VirtualAlloc(0, allocSize, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (ptr == 0)
            throw new OutOfMemoryException($"VirtualAlloc failed with Win32 error {Marshal.GetLastPInvokeError()}.");

        try
        {
            code.CopyTo(new Span<byte>((void*)ptr, code.Length));
            if (!VirtualProtect(ptr, allocSize, PAGE_EXECUTE_READ, out _))
                throw new InvalidOperationException($"VirtualProtect(RX) failed with Win32 error {Marshal.GetLastPInvokeError()}.");
            FlushInstructionCache(GetCurrentProcess(), ptr, allocSize);
            return new ExecutableCodeBlock(ptr, allocSize, code.Length, null);
        }
        catch
        {
            VirtualFree(ptr, 0, 0x8000);
            throw;
        }
    }

    private static ExecutableCodeBlock AllocateMacOS(ReadOnlySpan<byte> code, nuint allocSize)
    {
        const int PROT_READ = 0x1;
        const int PROT_WRITE = 0x2;
        const int PROT_EXEC = 0x4;
        const int MAP_PRIVATE = 0x0002;
        const int MAP_ANON = 0x1000;
        const int MAP_JIT = 0x0800;

        bool isArm64 = RuntimeInformation.ProcessArchitecture == Architecture.Arm64;
        int flags = MAP_PRIVATE | MAP_ANON | (isArm64 ? MAP_JIT : 0);
        int prot = isArm64 ? (PROT_READ | PROT_WRITE | PROT_EXEC) : (PROT_READ | PROT_WRITE);

        nint ptr = Mmap(0, allocSize, prot, flags, -1, 0);
        if (ptr == -1 || ptr == 0)
            throw new OutOfMemoryException($"mmap failed with errno {Marshal.GetLastPInvokeError()}.");

        try
        {
            if (isArm64)
            {
                PthreadJitWriteProtectNp(0);
                try { code.CopyTo(new Span<byte>((void*)ptr, code.Length)); }
                finally { PthreadJitWriteProtectNp(1); }
                SysIcacheInvalidate(ptr, allocSize);
            }
            else
            {
                code.CopyTo(new Span<byte>((void*)ptr, code.Length));
                if (Mprotect(ptr, allocSize, PROT_READ | PROT_EXEC) != 0)
                    throw new InvalidOperationException($"mprotect(RX) failed with errno {Marshal.GetLastPInvokeError()}.");
            }
            return new ExecutableCodeBlock(ptr, allocSize, code.Length, null);
        }
        catch
        {
            Munmap(ptr, allocSize);
            throw;
        }
    }

    private static ExecutableCodeBlock AllocatePosix(ReadOnlySpan<byte> code, nuint allocSize)
    {
        const int PROT_READ = 0x1;
        const int PROT_WRITE = 0x2;
        const int PROT_EXEC = 0x4;
        const int MAP_PRIVATE = 0x02;
        const int MAP_ANONYMOUS = 0x20;

        nint ptr = Mmap(0, allocSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ptr == -1 || ptr == 0)
            throw new OutOfMemoryException($"mmap failed with errno {Marshal.GetLastPInvokeError()}.");

        try
        {
            code.CopyTo(new Span<byte>((void*)ptr, code.Length));
            if (Mprotect(ptr, allocSize, PROT_READ | PROT_EXEC) != 0)
                throw new InvalidOperationException($"mprotect(RX) failed with errno {Marshal.GetLastPInvokeError()}.");
            if (RuntimeInformation.ProcessArchitecture == Architecture.Arm64)
                ClearCacheLinux(ptr, (nint)(ptr + (nint)allocSize));
            return new ExecutableCodeBlock(ptr, allocSize, code.Length, null);
        }
        catch
        {
            Munmap(ptr, allocSize);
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
            slab.Release();
            return;
        }

        if (OperatingSystem.IsWindows())
            VirtualFree(addr, 0, 0x8000);
        else
            Munmap(addr, _allocatedSize);
    }

    ~ExecutableCodeBlock() => FreeMemory();

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern nint VirtualAlloc(nint lpAddress, nuint dwSize, uint flAllocationType, uint flProtect);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool VirtualProtect(nint lpAddress, nuint dwSize, uint flNewProtect, out uint lpflOldProtect);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool VirtualFree(nint lpAddress, nuint dwSize, uint dwFreeType);

    [DllImport("kernel32.dll")]
    private static extern nint GetCurrentProcess();

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool FlushInstructionCache(nint hProcess, nint lpBaseAddress, nuint dwSize);

    [DllImport("libc", EntryPoint = "mmap", SetLastError = true)]
    private static extern nint Mmap(nint addr, nuint length, int prot, int flags, int fd, nint offset);

    [DllImport("libc", EntryPoint = "mprotect", SetLastError = true)]
    private static extern int Mprotect(nint addr, nuint length, int prot);

    [DllImport("libc", EntryPoint = "munmap", SetLastError = true)]
    private static extern int Munmap(nint addr, nuint length);

    [DllImport("libSystem.B.dylib", EntryPoint = "pthread_jit_write_protect_np")]
    private static extern void PthreadJitWriteProtectNp(int enabled);

    [DllImport("libSystem.B.dylib", EntryPoint = "sys_icache_invalidate")]
    private static extern void SysIcacheInvalidate(nint start, nuint len);

    [DllImport("libgcc_s.so.1", EntryPoint = "__clear_cache")]
    private static extern void ClearCacheLinux(nint begin, nint end);
}
