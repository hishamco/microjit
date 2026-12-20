using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;

namespace MicroJit.Backends.Wasm;

internal enum WasmValType : byte
{
    I32 = 0x7F,
    I64 = 0x7E,
    F32 = 0x7D,
    F64 = 0x7C,
}

internal readonly struct WasmFuncType : IEquatable<WasmFuncType>
{
    public readonly WasmValType[] Params;
    public readonly WasmValType[] Results;

    public WasmFuncType(WasmValType[] @params, WasmValType[] results)
    {
        Params = @params;
        Results = results;
    }

    public bool Equals(WasmFuncType other)
        => MemoryMarshal.AsBytes(Params.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(other.Params.AsSpan()))
        && MemoryMarshal.AsBytes(Results.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(other.Results.AsSpan()));

    public override bool Equals(object? obj) => obj is WasmFuncType other && Equals(other);

    public override int GetHashCode()
    {
        var hc = new HashCode();
        foreach (var p in Params) hc.Add((byte)p);
        hc.Add((byte)0xFF);
        foreach (var r in Results) hc.Add((byte)r);
        return hc.ToHashCode();
    }
}

/// <summary>
/// Minimal, zero-dependency WebAssembly 2.0 binary stream writer (LEB128, sections, and opcodes).
/// </summary>
internal sealed class WasmByteWriter
{
    private byte[] _buf;
    private int _pos;

    public WasmByteWriter(int initialCapacity = 256)
    {
        _buf = new byte[initialCapacity];
    }

    public int Position => _pos;

    public ReadOnlySpan<byte> WrittenSpan => _buf.AsSpan(0, _pos);

    public byte[] ToArray() => _buf.AsSpan(0, _pos).ToArray();

    private void Ensure(int extra)
    {
        if (_pos + extra <= _buf.Length) return;
        int next = Math.Max(_buf.Length * 2, _pos + extra);
        Array.Resize(ref _buf, next);
    }

    public void WriteByte(byte b) { Ensure(1); _buf[_pos++] = b; }

    public void WriteBytes(ReadOnlySpan<byte> bytes)
    {
        Ensure(bytes.Length);
        bytes.CopyTo(_buf.AsSpan(_pos));
        _pos += bytes.Length;
    }

    public void WriteU32(uint value)
    {
        Ensure(5);
        do
        {
            byte b = (byte)(value & 0x7Fu);
            value >>= 7;
            if (value != 0) b |= 0x80;
            _buf[_pos++] = b;
        } while (value != 0);
    }

    public void WriteS32(int value)
    {
        Ensure(5);
        bool more = true;
        while (more)
        {
            byte b = (byte)(value & 0x7F);
            value >>= 7;
            bool signBit = (b & 0x40) != 0;
            if ((value == 0 && !signBit) || (value == -1 && signBit))
                more = false;
            else
                b |= 0x80;
            _buf[_pos++] = b;
        }
    }

    public void WriteS64(long value)
    {
        Ensure(10);
        bool more = true;
        while (more)
        {
            byte b = (byte)(value & 0x7F);
            value >>= 7;
            bool signBit = (b & 0x40) != 0;
            if ((value == 0 && !signBit) || (value == -1 && signBit))
                more = false;
            else
                b |= 0x80;
            _buf[_pos++] = b;
        }
    }

    public void WriteF64Bits(long bits)
    {
        Ensure(8);
        BinaryPrimitives.WriteInt64LittleEndian(_buf.AsSpan(_pos, 8), bits);
        _pos += 8;
    }

    public void WriteName(string name)
    {
        int byteCount = Encoding.UTF8.GetByteCount(name);
        WriteU32((uint)byteCount);
        Ensure(byteCount);
        Encoding.UTF8.GetBytes(name, 0, name.Length, _buf, _pos);
        _pos += byteCount;
    }

    public void WriteSection(byte sectionId, ReadOnlySpan<byte> payload)
    {
        WriteByte(sectionId);
        WriteU32((uint)payload.Length);
        WriteBytes(payload);
    }
}

/// <summary>
/// Typed WebAssembly instruction emitter for a single function body.
/// </summary>
internal sealed class WasmFuncBodyWriter
{
    private readonly WasmByteWriter _w = new(256);
    private readonly List<WasmValType> _localTypes = new();
    private readonly int _paramCount;

    public WasmFuncBodyWriter(int paramCount)
    {
        _paramCount = paramCount;
    }

    public int DeclareLocal(WasmValType type)
    {
        int idx = _paramCount + _localTypes.Count;
        _localTypes.Add(type);
        return idx;
    }

    // --- Control Flow ---
    public void Unreachable() => _w.WriteByte(0x00);
    public void Nop() => _w.WriteByte(0x01);
    public void Block(byte blockType = 0x40) { _w.WriteByte(0x02); _w.WriteByte(blockType); }
    public void Loop(byte blockType = 0x40) { _w.WriteByte(0x03); _w.WriteByte(blockType); }
    public void If(byte blockType = 0x40) { _w.WriteByte(0x04); _w.WriteByte(blockType); }
    public void Else() => _w.WriteByte(0x05);
    public void End() => _w.WriteByte(0x0B);
    public void Br(uint depth) { _w.WriteByte(0x0C); _w.WriteU32(depth); }
    public void BrIf(uint depth) { _w.WriteByte(0x0D); _w.WriteU32(depth); }
    public void BrTable(ReadOnlySpan<uint> targets, uint defaultDepth)
    {
        _w.WriteByte(0x0E);
        _w.WriteU32((uint)targets.Length);
        for (int i = 0; i < targets.Length; i++)
            _w.WriteU32(targets[i]);
        _w.WriteU32(defaultDepth);
    }
    public void Return() => _w.WriteByte(0x0F);
    public void Call(uint funcIndex) { _w.WriteByte(0x10); _w.WriteU32(funcIndex); }

    // --- Parametric ---
    public void Drop() => _w.WriteByte(0x1A);
    public void Select() => _w.WriteByte(0x1B);

    // --- Variables ---
    public void LocalGet(int idx) { _w.WriteByte(0x20); _w.WriteU32((uint)idx); }
    public void LocalSet(int idx) { _w.WriteByte(0x21); _w.WriteU32((uint)idx); }
    public void LocalTee(int idx) { _w.WriteByte(0x22); _w.WriteU32((uint)idx); }

    // --- Memory (align = 0 for unaligned-safe access matching MicroJit semantics) ---
    public void I32Load(uint offset = 0, uint align = 0) { _w.WriteByte(0x28); _w.WriteU32(align); _w.WriteU32(offset); }
    public void I64Load(uint offset = 0, uint align = 0) { _w.WriteByte(0x29); _w.WriteU32(align); _w.WriteU32(offset); }
    public void F64Load(uint offset = 0, uint align = 0) { _w.WriteByte(0x2B); _w.WriteU32(align); _w.WriteU32(offset); }
    public void I32Load8U(uint offset = 0, uint align = 0) { _w.WriteByte(0x2D); _w.WriteU32(align); _w.WriteU32(offset); }
    public void I32Load16U(uint offset = 0, uint align = 0) { _w.WriteByte(0x2F); _w.WriteU32(align); _w.WriteU32(offset); }
    public void I32Store(uint offset = 0, uint align = 0) { _w.WriteByte(0x36); _w.WriteU32(align); _w.WriteU32(offset); }
    public void I64Store(uint offset = 0, uint align = 0) { _w.WriteByte(0x37); _w.WriteU32(align); _w.WriteU32(offset); }
    public void F64Store(uint offset = 0, uint align = 0) { _w.WriteByte(0x39); _w.WriteU32(align); _w.WriteU32(offset); }
    public void I32Store8(uint offset = 0, uint align = 0) { _w.WriteByte(0x3A); _w.WriteU32(align); _w.WriteU32(offset); }
    public void I32Store16(uint offset = 0, uint align = 0) { _w.WriteByte(0x3B); _w.WriteU32(align); _w.WriteU32(offset); }

    // Bulk memory: memory.copy dstMem=0 srcMem=0 (pops dst, src, len)
    public void MemoryCopy() { _w.WriteByte(0xFC); _w.WriteU32(10); _w.WriteByte(0x00); _w.WriteByte(0x00); }

    // --- Constants ---
    public void I32Const(int v) { _w.WriteByte(0x41); _w.WriteS32(v); }
    public void I64Const(long v) { _w.WriteByte(0x42); _w.WriteS64(v); }
    public void F64ConstBits(long bits) { _w.WriteByte(0x44); _w.WriteF64Bits(bits); }

    // --- I32 Comparisons & ALU ---
    public void I32Eqz() => _w.WriteByte(0x45);
    public void I32Eq() => _w.WriteByte(0x46);
    public void I32Ne() => _w.WriteByte(0x47);
    public void I32LtS() => _w.WriteByte(0x48);
    public void I32LtU() => _w.WriteByte(0x49);
    public void I32GtS() => _w.WriteByte(0x4A);
    public void I32GtU() => _w.WriteByte(0x4B);
    public void I32LeS() => _w.WriteByte(0x4C);
    public void I32LeU() => _w.WriteByte(0x4D);
    public void I32GeS() => _w.WriteByte(0x4E);
    public void I32GeU() => _w.WriteByte(0x4F);

    public void I32Add() => _w.WriteByte(0x6A);
    public void I32Sub() => _w.WriteByte(0x6B);
    public void I32Mul() => _w.WriteByte(0x6C);
    public void I32DivS() => _w.WriteByte(0x6D);
    public void I32RemS() => _w.WriteByte(0x6F);
    public void I32And() => _w.WriteByte(0x71);
    public void I32Or() => _w.WriteByte(0x72);
    public void I32Xor() => _w.WriteByte(0x73);
    public void I32Shl() => _w.WriteByte(0x74);
    public void I32ShrS() => _w.WriteByte(0x75);
    public void I32ShrU() => _w.WriteByte(0x76);

    // --- I64 Comparisons & ALU ---
    public void I64Eqz() => _w.WriteByte(0x50);
    public void I64Eq() => _w.WriteByte(0x51);
    public void I64Ne() => _w.WriteByte(0x52);
    public void I64LtS() => _w.WriteByte(0x53);
    public void I64LtU() => _w.WriteByte(0x54);
    public void I64GtS() => _w.WriteByte(0x55);
    public void I64GtU() => _w.WriteByte(0x56);
    public void I64LeS() => _w.WriteByte(0x57);
    public void I64LeU() => _w.WriteByte(0x58);
    public void I64GeS() => _w.WriteByte(0x59);
    public void I64GeU() => _w.WriteByte(0x5A);

    public void I64Add() => _w.WriteByte(0x7C);
    public void I64Sub() => _w.WriteByte(0x7D);
    public void I64Mul() => _w.WriteByte(0x7E);
    public void I64DivS() => _w.WriteByte(0x7F);
    public void I64RemS() => _w.WriteByte(0x81);
    public void I64And() => _w.WriteByte(0x83);
    public void I64Or() => _w.WriteByte(0x84);
    public void I64Xor() => _w.WriteByte(0x85);
    public void I64Shl() => _w.WriteByte(0x86);
    public void I64ShrS() => _w.WriteByte(0x87);
    public void I64ShrU() => _w.WriteByte(0x88);

    // --- F64 Comparisons & ALU ---
    public void F64Eq() => _w.WriteByte(0x61);
    public void F64Ne() => _w.WriteByte(0x62);
    public void F64Lt() => _w.WriteByte(0x63);
    public void F64Gt() => _w.WriteByte(0x64);
    public void F64Le() => _w.WriteByte(0x65);
    public void F64Ge() => _w.WriteByte(0x66);

    public void F64Abs() => _w.WriteByte(0x99);
    public void F64Neg() => _w.WriteByte(0x9A);
    public void F64Ceil() => _w.WriteByte(0x9B);
    public void F64Floor() => _w.WriteByte(0x9C);
    public void F64Sqrt() => _w.WriteByte(0x9F);
    public void F64Add() => _w.WriteByte(0xA0);
    public void F64Sub() => _w.WriteByte(0xA1);
    public void F64Mul() => _w.WriteByte(0xA2);
    public void F64Div() => _w.WriteByte(0xA3);

    // --- Conversions & Reinterprets ---
    public void I32WrapI64() => _w.WriteByte(0xA7);
    public void I64ExtendI32S() => _w.WriteByte(0xAC);
    public void I64ExtendI32U() => _w.WriteByte(0xAD);
    public void F64ConvertI32S() => _w.WriteByte(0xB7);
    public void F64ConvertI64S() => _w.WriteByte(0xB9);
    public void I64ReinterpretF64() => _w.WriteByte(0xBD);
    public void F64ReinterpretI64() => _w.WriteByte(0xBF);

    // Non-trapping saturating float-to-int truncations (WebAssembly 2.0)
    public void I32TruncSatF64S() { _w.WriteByte(0xFC); _w.WriteU32(2); }
    public void I64TruncSatF64S() { _w.WriteByte(0xFC); _w.WriteU32(6); }

    /// <summary>
    /// Encodes local declarations (run-length compressed) + body instructions + terminal <c>end</c>.
    /// </summary>
    public byte[] FinishBody()
    {
        var outBuf = new WasmByteWriter(_w.Position + 32);

        // Run-length encode local declarations
        var groups = new List<(uint Count, WasmValType Type)>();
        for (int i = 0; i < _localTypes.Count; i++)
        {
            var t = _localTypes[i];
            if (groups.Count > 0 && groups[^1].Type == t)
                groups[^1] = (groups[^1].Count + 1, t);
            else
                groups.Add((1, t));
        }

        outBuf.WriteU32((uint)groups.Count);
        foreach (var (count, type) in groups)
        {
            outBuf.WriteU32(count);
            outBuf.WriteByte((byte)type);
        }

        outBuf.WriteBytes(_w.WrittenSpan);
        outBuf.WriteByte(0x0B); // function body end
        return outBuf.ToArray();
    }
}

/// <summary>
/// Assembles a complete valid WebAssembly binary module (<c>\0asm\1\0\0\0</c>) with Type, Import, Function, Export, and Code sections.
/// </summary>
internal sealed class WasmModuleWriter
{
    private readonly List<WasmFuncType> _types = new();
    private readonly Dictionary<WasmFuncType, uint> _typeMap = new();

    private readonly List<(string Module, string Name, byte Kind, uint TypeOrMin)> _imports = new();
    private uint _importedFuncCount;

    private readonly List<uint> _definedFuncTypeIndices = new();
    private readonly List<byte[]> _definedFuncBodies = new();
    private readonly List<(string Name, uint FuncIndex)> _exports = new();

    public uint InternType(WasmFuncType type)
    {
        if (_typeMap.TryGetValue(type, out uint idx))
            return idx;
        idx = (uint)_types.Count;
        _types.Add(type);
        _typeMap[type] = idx;
        return idx;
    }

    public void AddMemoryImport(string module, string name, uint minPages = 0)
    {
        _imports.Add((module, name, 0x02, minPages));
    }

    public uint AddFuncImport(string module, string name, WasmFuncType type)
    {
        uint typeIdx = InternType(type);
        uint funcIdx = _importedFuncCount++;
        _imports.Add((module, name, 0x00, typeIdx));
        return funcIdx;
    }

    /// <summary>
    /// Reserves a defined function index (must be called after all <see cref="AddFuncImport"/> calls).
    /// </summary>
    public uint ReserveDefinedFunc(WasmFuncType type)
    {
        uint typeIdx = InternType(type);
        uint funcIdx = _importedFuncCount + (uint)_definedFuncTypeIndices.Count;
        _definedFuncTypeIndices.Add(typeIdx);
        _definedFuncBodies.Add([]);
        return funcIdx;
    }

    public void SetDefinedFuncBody(uint funcIndex, byte[] finishedBody)
    {
        _definedFuncBodies[(int)(funcIndex - _importedFuncCount)] = finishedBody;
    }

    public void AddFuncExport(string name, uint funcIndex)
    {
        _exports.Add((name, funcIndex));
    }

    public byte[] ToArray()
    {
        var mod = new WasmByteWriter(512);
        // Magic + version 1
        mod.WriteBytes([0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);

        // Section 1: Type
        if (_types.Count > 0)
        {
            var sec = new WasmByteWriter();
            sec.WriteU32((uint)_types.Count);
            foreach (var t in _types)
            {
                sec.WriteByte(0x60);
                sec.WriteU32((uint)t.Params.Length);
                foreach (var p in t.Params) sec.WriteByte((byte)p);
                sec.WriteU32((uint)t.Results.Length);
                foreach (var r in t.Results) sec.WriteByte((byte)r);
            }
            mod.WriteSection(1, sec.WrittenSpan);
        }

        // Section 2: Import
        if (_imports.Count > 0)
        {
            var sec = new WasmByteWriter();
            sec.WriteU32((uint)_imports.Count);
            foreach (var (m, n, kind, typeOrMin) in _imports)
            {
                sec.WriteName(m);
                sec.WriteName(n);
                sec.WriteByte(kind);
                if (kind == 0x00)
                {
                    sec.WriteU32(typeOrMin);
                }
                else if (kind == 0x02) // memory limits (min only, flag=0x00)
                {
                    sec.WriteByte(0x00);
                    sec.WriteU32(typeOrMin);
                }
            }
            mod.WriteSection(2, sec.WrittenSpan);
        }

        // Section 3: Function
        if (_definedFuncTypeIndices.Count > 0)
        {
            var sec = new WasmByteWriter();
            sec.WriteU32((uint)_definedFuncTypeIndices.Count);
            foreach (uint ti in _definedFuncTypeIndices)
                sec.WriteU32(ti);
            mod.WriteSection(3, sec.WrittenSpan);
        }

        // Section 7: Export
        if (_exports.Count > 0)
        {
            var sec = new WasmByteWriter();
            sec.WriteU32((uint)_exports.Count);
            foreach (var (name, funcIdx) in _exports)
            {
                sec.WriteName(name);
                sec.WriteByte(0x00); // func export
                sec.WriteU32(funcIdx);
            }
            mod.WriteSection(7, sec.WrittenSpan);
        }

        // Section 10: Code
        if (_definedFuncBodies.Count > 0)
        {
            var sec = new WasmByteWriter();
            sec.WriteU32((uint)_definedFuncBodies.Count);
            foreach (var body in _definedFuncBodies)
            {
                sec.WriteU32((uint)body.Length);
                sec.WriteBytes(body);
            }
            mod.WriteSection(10, sec.WrittenSpan);
        }

        return mod.ToArray();
    }
}
