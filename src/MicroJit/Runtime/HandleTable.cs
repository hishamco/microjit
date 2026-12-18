namespace MicroJit.Runtime;

/// <summary>
/// GC-safe, generational 32-bit handle to a managed .NET object stored in a <see cref="HandleTable"/>.
/// </summary>
/// <param name="Raw">Packed 32-bit handle representation (low 20 bits = slot index, high 12 bits = generation).</param>
/// <remarks>
/// Handles can be passed safely through native registers, NaN-boxed values, or unmanaged buffers without pinning
/// managed objects or exposing raw pointers. Stale handles are rejected via generation checks.
/// </remarks>
public readonly record struct ObjectHandle(uint Raw)
{
    internal const int IndexBits = 20;
    internal const uint IndexMask = (1u << IndexBits) - 1;
    internal const uint MaxGeneration = (1u << (32 - IndexBits)) - 1;

    /// <summary>
    /// Sentinel null handle representing the absence of an object reference.
    /// </summary>
    public static readonly ObjectHandle Null = new(0);

    /// <summary>
    /// Gets a value indicating whether this handle is <see cref="Null"/>.
    /// </summary>
    public bool IsNull => Raw == 0;

    /// <summary>
    /// Gets the zero-based slot index encoded in the lower 20 bits of <see cref="Raw"/>.
    /// </summary>
    public int Index => (int)(Raw & IndexMask);

    /// <summary>
    /// Gets the 12-bit generation counter encoded in the upper bits of <see cref="Raw"/>.
    /// </summary>
    public uint Generation => Raw >> IndexBits;

    internal static ObjectHandle Pack(int index, uint generation)
        => new(((generation & MaxGeneration) << IndexBits) | ((uint)index & IndexMask));

    /// <inheritdoc />
    public override string ToString() => IsNull ? "Handle(null)" : $"Handle(idx={Index}, gen={Generation})";
}

/// <summary>
/// Managed, GC-tracked table mapping <see cref="ObjectHandle"/> values to .NET objects with ABA/use-after-free protection.
/// </summary>
/// <example>
/// <code language="csharp">
/// var handles = new HandleTable();
/// var handle = handles.Alloc("hello");
///
/// // Pass handle.Raw as an I32/I64 argument to compiled code, then resolve safely in a host helper:
/// string text = handles.Get&lt;string&gt;(handle);
/// handles.Free(handle); // Subsequent TryGet(handle, ...) returns false even if the slot is reused.
/// </code>
/// </example>
public sealed class HandleTable
{
    private struct Slot
    {
        public object? Value;
        public ushort Generation;
        public int NextFree;
        public bool Occupied;
    }

    private Slot[] _slots;
    private int _freeHead;
    private int _count;
    private int _highWater;

    /// <summary>
    /// Gets the number of currently live object handles in this table.
    /// </summary>
    public int LiveCount => _count;

    /// <summary>
    /// Initializes a new <see cref="HandleTable"/> with the specified initial slot capacity.
    /// </summary>
    /// <param name="initialCapacity">Initial slot count (clamped to a minimum of 4).</param>
    public HandleTable(int initialCapacity = 64)
    {
        if (initialCapacity < 4) initialCapacity = 4;
        _slots = new Slot[initialCapacity];
        _freeHead = -1;
        _highWater = 0;
        _count = 0;
    }

    /// <summary>
    /// Allocates a new generational <see cref="ObjectHandle"/> referencing <paramref name="value"/>.
    /// </summary>
    /// <param name="value">The non-null managed object to store.</param>
    /// <returns>A live <see cref="ObjectHandle"/> valid until freed or cleared.</returns>
    public ObjectHandle Alloc(object value)
    {
        ArgumentNullException.ThrowIfNull(value);

        int idx;
        if (_freeHead >= 0)
        {
            idx = _freeHead;
            _freeHead = _slots[idx].NextFree;
        }
        else
        {
            if (_highWater == _slots.Length)
                Grow();
            idx = _highWater++;
            _slots[idx].Generation = 1;
        }

        ref var slot = ref _slots[idx];
        slot.Value = value;
        slot.Occupied = true;
        _count++;

        return ObjectHandle.Pack(idx, slot.Generation);
    }

    /// <summary>
    /// Attempts to resolve a handle to its managed object, returning <see langword="false"/> if null, out of range, or stale.
    /// </summary>
    /// <param name="handle">The handle to resolve.</param>
    /// <param name="value">When this method returns <see langword="true"/>, contains the stored managed object.</param>
    /// <returns><see langword="true"/> if the handle is currently live and matches the slot generation; otherwise <see langword="false"/>.</returns>
    public bool TryGet(ObjectHandle handle, out object? value)
    {
        if (handle.IsNull)
        {
            value = null;
            return false;
        }

        int idx = handle.Index;
        if ((uint)idx >= (uint)_highWater)
        {
            value = null;
            return false;
        }

        ref readonly var slot = ref _slots[idx];
        if (!slot.Occupied || slot.Generation != handle.Generation)
        {
            value = null;
            return false;
        }

        value = slot.Value;
        return true;
    }

    /// <summary>
    /// Resolves a live handle and casts the stored object to <typeparamref name="T"/>.
    /// </summary>
    /// <typeparam name="T">The expected reference type of the stored object.</typeparam>
    /// <param name="handle">The handle to resolve.</param>
    /// <returns>The strongly-typed managed object referenced by <paramref name="handle"/>.</returns>
    /// <exception cref="InvalidOperationException">Thrown when <paramref name="handle"/> is null, freed, or stale.</exception>
    /// <exception cref="InvalidCastException">Thrown when the stored object is not of type <typeparamref name="T"/>.</exception>
    public T Get<T>(ObjectHandle handle) where T : class
    {
        if (!TryGet(handle, out var obj) || obj is null)
            throw new InvalidOperationException($"Invalid or stale ObjectHandle: {handle}.");
        if (obj is not T typed)
            throw new InvalidCastException($"ObjectHandle {handle} holds {obj.GetType().Name}, not {typeof(T).Name}.");
        return typed;
    }

    /// <summary>
    /// Frees a live handle, releasing its managed object reference for GC and advancing the slot generation.
    /// </summary>
    /// <param name="handle">The handle to free.</param>
    /// <returns><see langword="true"/> if the handle was live and freed; <see langword="false"/> if it was already freed or invalid.</returns>
    public bool Free(ObjectHandle handle)
    {
        if (handle.IsNull)
            return false;

        int idx = handle.Index;
        if ((uint)idx >= (uint)_highWater)
            return false;

        ref var slot = ref _slots[idx];
        if (!slot.Occupied || slot.Generation != handle.Generation)
            return false;

        slot.Value = null; // Release reference immediately for GC
        slot.Occupied = false;

        // Advance generation (skipping 0 so Null is never matched)
        uint nextGen = (uint)slot.Generation + 1;
        if (nextGen > ObjectHandle.MaxGeneration)
            nextGen = 1;
        slot.Generation = (ushort)nextGen;

        slot.NextFree = _freeHead;
        _freeHead = idx;
        _count--;
        return true;
    }

    /// <summary>
    /// Invalidates all existing handles and releases all managed object references immediately.
    /// </summary>
    public void Clear()
    {
        for (int i = 0; i < _highWater; i++)
        {
            ref var slot = ref _slots[i];
            slot.Value = null;
            slot.Occupied = false;
            uint nextGen = (uint)slot.Generation + 1;
            if (nextGen > ObjectHandle.MaxGeneration)
                nextGen = 1;
            slot.Generation = (ushort)nextGen;
            slot.NextFree = i - 1;
        }
        _freeHead = _highWater - 1;
        _count = 0;
    }

    private void Grow()
    {
        int newCap = Math.Min(_slots.Length * 2, (int)ObjectHandle.IndexMask);
        if (newCap <= _slots.Length)
            throw new InvalidOperationException("HandleTable capacity exceeded.");
        Array.Resize(ref _slots, newCap);
    }
}
