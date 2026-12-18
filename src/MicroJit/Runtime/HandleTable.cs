namespace MicroJit.Runtime;

/// <summary>
/// GC-safe, generational 32-bit handle to a managed .NET object.
/// Can be safely passed through JIT registers, NaN-boxed values, or unmanaged buffers without pinning
/// or exposing raw managed pointers. Stale handles are caught via generation checks.
/// </summary>
public readonly record struct ObjectHandle(uint Raw)
{
    internal const int IndexBits = 20;
    internal const uint IndexMask = (1u << IndexBits) - 1;
    internal const uint MaxGeneration = (1u << (32 - IndexBits)) - 1;

    public static readonly ObjectHandle Null = new(0);
    public bool IsNull => Raw == 0;
    public int Index => (int)(Raw & IndexMask);
    public uint Generation => Raw >> IndexBits;

    internal static ObjectHandle Pack(int index, uint generation)
        => new(((generation & MaxGeneration) << IndexBits) | ((uint)index & IndexMask));

    public override string ToString() => IsNull ? "Handle(null)" : $"Handle(idx={Index}, gen={Generation})";
}

/// <summary>
/// Managed, GC-tracked table mapping ObjectHandle values to .NET objects with ABA/use-after-free protection.
/// </summary>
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

    public int LiveCount => _count;

    public HandleTable(int initialCapacity = 64)
    {
        if (initialCapacity < 4) initialCapacity = 4;
        _slots = new Slot[initialCapacity];
        _freeHead = -1;
        _highWater = 0;
        _count = 0;
    }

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

    public T Get<T>(ObjectHandle handle) where T : class
    {
        if (!TryGet(handle, out var obj) || obj is null)
            throw new InvalidOperationException($"Invalid or stale ObjectHandle: {handle}.");
        if (obj is not T typed)
            throw new InvalidCastException($"ObjectHandle {handle} holds {obj.GetType().Name}, not {typeof(T).Name}.");
        return typed;
    }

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
