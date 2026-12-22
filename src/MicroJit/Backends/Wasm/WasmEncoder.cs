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
    V128 = 0x7B,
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
        for (int i = 0; i < Params.Length; i++) hc.Add((byte)Params[i]);
        hc.Add((byte)0xFF);
        for (int i = 0; i < Results.Length; i++) hc.Add((byte)Results[i]);
        return hc.ToHashCode();
    }
}

/// <summary>
/// Minimal, zero-dependency WebAssembly 2.0 binary stream writer (LEB128, sections, SIMD128, and tail-call opcodes).
/// </summary>
internal sealed class WasmByteWriter
{
    private byte[] _buf;
    private int _pos;

    public WasmByteWriter(int initialCapacity = 256)
    {
        _buf = new byte[Math.Max(32, initialCapacity)];
    }

    public int Position => _pos;

    public ReadOnlySpan<byte> WrittenSpan => _buf.AsSpan(0, _pos);

    public byte[] ToArray() => _pos == _buf.Length ? _buf : _buf.AsSpan(0, _pos).ToArray();

    public static int SizeOfU32(uint value)
    {
        if (value < (1u << 7)) return 1;
        if (value < (1u << 14)) return 2;
        if (value < (1u << 21)) return 3;
        if (value < (1u << 28)) return 4;
        return 5;
    }

    public static int SizeOfName(string name)
    {
        int byteCount = Encoding.UTF8.GetByteCount(name);
        return SizeOfU32((uint)byteCount) + byteCount;
    }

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

    public void WriteF32Bits(int bits)
    {
        Ensure(4);
        BinaryPrimitives.WriteInt32LittleEndian(_buf.AsSpan(_pos, 4), bits);
        _pos += 4;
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
    private readonly WasmByteWriter _w;
    private readonly List<WasmValType> _localTypes;
    private readonly int _paramCount;

    public WasmFuncBodyWriter(int paramCount, int estimatedBodyBytes = 256, int estimatedLocals = 8)
    {
        _paramCount = paramCount;
        _w = new WasmByteWriter(estimatedBodyBytes);
        _localTypes = new List<WasmValType>(estimatedLocals);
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
    public void ReturnCall(uint funcIndex) { _w.WriteByte(0x12); _w.WriteU32(funcIndex); }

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
    public void F32Load(uint offset = 0, uint align = 0) { _w.WriteByte(0x2A); _w.WriteU32(align); _w.WriteU32(offset); }
    public void F64Load(uint offset = 0, uint align = 0) { _w.WriteByte(0x2B); _w.WriteU32(align); _w.WriteU32(offset); }
    public void I32Load8U(uint offset = 0, uint align = 0) { _w.WriteByte(0x2D); _w.WriteU32(align); _w.WriteU32(offset); }
    public void I32Load16U(uint offset = 0, uint align = 0) { _w.WriteByte(0x2F); _w.WriteU32(align); _w.WriteU32(offset); }
    public void I32Store(uint offset = 0, uint align = 0) { _w.WriteByte(0x36); _w.WriteU32(align); _w.WriteU32(offset); }
    public void I64Store(uint offset = 0, uint align = 0) { _w.WriteByte(0x37); _w.WriteU32(align); _w.WriteU32(offset); }
    public void F32Store(uint offset = 0, uint align = 0) { _w.WriteByte(0x38); _w.WriteU32(align); _w.WriteU32(offset); }
    public void F64Store(uint offset = 0, uint align = 0) { _w.WriteByte(0x39); _w.WriteU32(align); _w.WriteU32(offset); }
    public void I32Store8(uint offset = 0, uint align = 0) { _w.WriteByte(0x3A); _w.WriteU32(align); _w.WriteU32(offset); }
    public void I32Store16(uint offset = 0, uint align = 0) { _w.WriteByte(0x3B); _w.WriteU32(align); _w.WriteU32(offset); }

    // Bulk memory: memory.copy dstMem=0 srcMem=0 (pops dst, src, len)
    public void MemoryCopy() { _w.WriteByte(0xFC); _w.WriteU32(10); _w.WriteByte(0x00); _w.WriteByte(0x00); }

    // --- Constants ---
    public void I32Const(int v) { _w.WriteByte(0x41); _w.WriteS32(v); }
    public void I64Const(long v) { _w.WriteByte(0x42); _w.WriteS64(v); }
    public void F32ConstBits(int bits) { _w.WriteByte(0x43); _w.WriteF32Bits(bits); }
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

    public void I32Clz() => _w.WriteByte(0x67);
    public void I32Ctz() => _w.WriteByte(0x68);
    public void I32Popcnt() => _w.WriteByte(0x69);
    public void I32Add() => _w.WriteByte(0x6A);
    public void I32Sub() => _w.WriteByte(0x6B);
    public void I32Mul() => _w.WriteByte(0x6C);
    public void I32DivS() => _w.WriteByte(0x6D);
    public void I32DivU() => _w.WriteByte(0x6E);
    public void I32RemS() => _w.WriteByte(0x6F);
    public void I32RemU() => _w.WriteByte(0x70);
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

    public void I64Clz() => _w.WriteByte(0x79);
    public void I64Ctz() => _w.WriteByte(0x7A);
    public void I64Popcnt() => _w.WriteByte(0x7B);
    public void I64Add() => _w.WriteByte(0x7C);
    public void I64Sub() => _w.WriteByte(0x7D);
    public void I64Mul() => _w.WriteByte(0x7E);
    public void I64DivS() => _w.WriteByte(0x7F);
    public void I64DivU() => _w.WriteByte(0x80);
    public void I64RemS() => _w.WriteByte(0x81);
    public void I64RemU() => _w.WriteByte(0x82);
    public void I64And() => _w.WriteByte(0x83);
    public void I64Or() => _w.WriteByte(0x84);
    public void I64Xor() => _w.WriteByte(0x85);
    public void I64Shl() => _w.WriteByte(0x86);
    public void I64ShrS() => _w.WriteByte(0x87);
    public void I64ShrU() => _w.WriteByte(0x88);

    // --- F32 Comparisons & ALU ---
    public void F32Eq() => _w.WriteByte(0x5B);
    public void F32Ne() => _w.WriteByte(0x5C);
    public void F32Lt() => _w.WriteByte(0x5D);
    public void F32Gt() => _w.WriteByte(0x5E);
    public void F32Le() => _w.WriteByte(0x5F);
    public void F32Ge() => _w.WriteByte(0x60);

    public void F32Abs() => _w.WriteByte(0x8B);
    public void F32Neg() => _w.WriteByte(0x8C);
    public void F32Ceil() => _w.WriteByte(0x8D);
    public void F32Floor() => _w.WriteByte(0x8E);
    public void F32Sqrt() => _w.WriteByte(0x91);
    public void F32Add() => _w.WriteByte(0x92);
    public void F32Sub() => _w.WriteByte(0x93);
    public void F32Mul() => _w.WriteByte(0x94);
    public void F32Div() => _w.WriteByte(0x95);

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
    public void F32ConvertI32S() => _w.WriteByte(0xB2);
    public void F32ConvertI64S() => _w.WriteByte(0xB4);
    public void F32DemoteF64() => _w.WriteByte(0xB6);
    public void F64ConvertI32S() => _w.WriteByte(0xB7);
    public void F64ConvertI64S() => _w.WriteByte(0xB9);
    public void F64PromoteF32() => _w.WriteByte(0xBB);
    public void I32ReinterpretF32() => _w.WriteByte(0xBC);
    public void I64ReinterpretF64() => _w.WriteByte(0xBD);
    public void F32ReinterpretI32() => _w.WriteByte(0xBE);
    public void F64ReinterpretI64() => _w.WriteByte(0xBF);

    // Non-trapping saturating float-to-int truncations (WebAssembly 2.0)
    public void I32TruncSatF32S() { _w.WriteByte(0xFC); _w.WriteU32(0); }
    public void I32TruncSatF64S() { _w.WriteByte(0xFC); _w.WriteU32(2); }
    public void I64TruncSatF32S() { _w.WriteByte(0xFC); _w.WriteU32(4); }
    public void I64TruncSatF64S() { _w.WriteByte(0xFC); _w.WriteU32(6); }

    // --- WebAssembly 2.0 128-bit SIMD (0xFD prefix) ---
    public void V128Load(uint offset = 0, uint align = 0) { _w.WriteByte(0xFD); _w.WriteU32(0); _w.WriteU32(align); _w.WriteU32(offset); }
    public void V128Store(uint offset = 0, uint align = 0) { _w.WriteByte(0xFD); _w.WriteU32(11); _w.WriteU32(align); _w.WriteU32(offset); }
    public void V128Const(ReadOnlySpan<byte> bytes16) { _w.WriteByte(0xFD); _w.WriteU32(12); _w.WriteBytes(bytes16); }
    public void I8x16Swizzle() { _w.WriteByte(0xFD); _w.WriteU32(14); }
    public void I8x16Splat() { _w.WriteByte(0xFD); _w.WriteU32(15); }
    public void I16x8Splat() { _w.WriteByte(0xFD); _w.WriteU32(16); }
    public void I8x16Eq() { _w.WriteByte(0xFD); _w.WriteU32(35); }
    public void I8x16Ne() { _w.WriteByte(0xFD); _w.WriteU32(36); }
    public void I16x8Eq() { _w.WriteByte(0xFD); _w.WriteU32(45); }
    public void I16x8GtU() { _w.WriteByte(0xFD); _w.WriteU32(50); }
    public void I16x8LeU() { _w.WriteByte(0xFD); _w.WriteU32(52); }
    public void V128Not() { _w.WriteByte(0xFD); _w.WriteU32(77); }
    public void V128And() { _w.WriteByte(0xFD); _w.WriteU32(78); }
    public void V128Xor() { _w.WriteByte(0xFD); _w.WriteU32(81); }
    public void V128AnyTrue() { _w.WriteByte(0xFD); _w.WriteU32(83); }
    public void I8x16Bitmask() { _w.WriteByte(0xFD); _w.WriteU32(100); }
    public void I8x16NarrowI16x8U() { _w.WriteByte(0xFD); _w.WriteU32(102); }
    public void I8x16ShrU() { _w.WriteByte(0xFD); _w.WriteU32(109); }
    public void I16x8Bitmask() { _w.WriteByte(0xFD); _w.WriteU32(132); }
    public void I16x8Sub() { _w.WriteByte(0xFD); _w.WriteU32(145); }
    public void I16x8MinU() { _w.WriteByte(0xFD); _w.WriteU32(151); }

    /// <summary>
    /// Computes the exact finished byte length of this function body (excluding the outer body-size U32 prefix).
    /// </summary>
    public int ComputeFinishedBodyLength(out uint groupCount)
    {
        groupCount = 0;
        int localsBytes = 0;
        int n = _localTypes.Count;
        int i = 0;
        while (i < n)
        {
            WasmValType t = _localTypes[i];
            uint run = 1;
            i++;
            while (i < n && _localTypes[i] == t)
            {
                run++;
                i++;
            }
            groupCount++;
            localsBytes += WasmByteWriter.SizeOfU32(run) + 1;
        }
        localsBytes += WasmByteWriter.SizeOfU32(groupCount);
        return localsBytes + _w.Position + 1; // +1 for terminal 0x0B
    }

    /// <summary>
    /// Writes the length-prefixed function body entry (size + run-length locals + instructions + 0x0B) directly into <paramref name="target"/>.
    /// </summary>
    public void WriteCodeEntryTo(WasmByteWriter target, int bodyLen, uint groupCount)
    {
        target.WriteU32((uint)bodyLen);
        target.WriteU32(groupCount);
        int n = _localTypes.Count;
        int i = 0;
        while (i < n)
        {
            WasmValType t = _localTypes[i];
            uint run = 1;
            i++;
            while (i < n && _localTypes[i] == t)
            {
                run++;
                i++;
            }
            target.WriteU32(run);
            target.WriteByte((byte)t);
        }
        target.WriteBytes(_w.WrittenSpan);
        target.WriteByte(0x0B);
    }
}

/// <summary>
/// Assembles a complete valid WebAssembly binary module (<c>\0asm\1\0\0\0</c>) with Type, Import, Function, Export, and Code sections
/// directly into a single exact-sized output buffer without intermediate per-section or per-body allocations.
/// </summary>
internal sealed class WasmModuleWriter
{
    private readonly List<WasmFuncType> _types = new(8);

    private readonly List<(string Module, string Name, byte Kind, uint TypeOrMin)> _imports = new(4);
    private uint _importedFuncCount;

    private readonly List<uint> _definedFuncTypeIndices = new(8);
    private readonly List<WasmFuncBodyWriter?> _definedFuncBodies = new(8);
    private readonly List<(string Name, uint FuncIndex)> _exports = new(8);

    public uint InternType(WasmFuncType type)
    {
        for (int i = 0; i < _types.Count; i++)
        {
            if (_types[i].Equals(type))
                return (uint)i;
        }
        uint idx = (uint)_types.Count;
        _types.Add(type);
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
        _definedFuncBodies.Add(null);
        return funcIdx;
    }

    public void SetDefinedFuncBody(uint funcIndex, WasmFuncBodyWriter bodyWriter)
    {
        _definedFuncBodies[(int)(funcIndex - _importedFuncCount)] = bodyWriter;
    }

    public void AddFuncExport(string name, uint funcIndex)
    {
        _exports.Add((name, funcIndex));
    }

    public byte[] ToArray()
    {
        int totalBytes = 8; // Magic + version

        // Precompute exact section payload sizes so the entire .wasm binary is written once into a single buffer!
        int sec1Len = 0;
        if (_types.Count > 0)
        {
            sec1Len = WasmByteWriter.SizeOfU32((uint)_types.Count);
            for (int i = 0; i < _types.Count; i++)
            {
                var t = _types[i];
                sec1Len += 1 + WasmByteWriter.SizeOfU32((uint)t.Params.Length) + t.Params.Length
                             + WasmByteWriter.SizeOfU32((uint)t.Results.Length) + t.Results.Length;
            }
            totalBytes += 1 + WasmByteWriter.SizeOfU32((uint)sec1Len) + sec1Len;
        }

        int sec2Len = 0;
        if (_imports.Count > 0)
        {
            sec2Len = WasmByteWriter.SizeOfU32((uint)_imports.Count);
            for (int i = 0; i < _imports.Count; i++)
            {
                var (m, n, kind, typeOrMin) = _imports[i];
                sec2Len += WasmByteWriter.SizeOfName(m) + WasmByteWriter.SizeOfName(n) + 1;
                if (kind == 0x00)
                    sec2Len += WasmByteWriter.SizeOfU32(typeOrMin);
                else if (kind == 0x02)
                    sec2Len += 1 + WasmByteWriter.SizeOfU32(typeOrMin);
            }
            totalBytes += 1 + WasmByteWriter.SizeOfU32((uint)sec2Len) + sec2Len;
        }

        int sec3Len = 0;
        if (_definedFuncTypeIndices.Count > 0)
        {
            sec3Len = WasmByteWriter.SizeOfU32((uint)_definedFuncTypeIndices.Count);
            for (int i = 0; i < _definedFuncTypeIndices.Count; i++)
                sec3Len += WasmByteWriter.SizeOfU32(_definedFuncTypeIndices[i]);
            totalBytes += 1 + WasmByteWriter.SizeOfU32((uint)sec3Len) + sec3Len;
        }

        int sec7Len = 0;
        if (_exports.Count > 0)
        {
            sec7Len = WasmByteWriter.SizeOfU32((uint)_exports.Count);
            for (int i = 0; i < _exports.Count; i++)
            {
                var (name, funcIdx) = _exports[i];
                sec7Len += WasmByteWriter.SizeOfName(name) + 1 + WasmByteWriter.SizeOfU32(funcIdx);
            }
            totalBytes += 1 + WasmByteWriter.SizeOfU32((uint)sec7Len) + sec7Len;
        }

        int bodyCount = _definedFuncBodies.Count;
        Span<int> bodyLens = bodyCount <= 64 ? stackalloc int[bodyCount] : new int[bodyCount];
        Span<uint> bodyGroupCounts = bodyCount <= 64 ? stackalloc uint[bodyCount] : new uint[bodyCount];
        int sec10Len = 0;
        if (bodyCount > 0)
        {
            sec10Len = WasmByteWriter.SizeOfU32((uint)bodyCount);
            for (int i = 0; i < bodyCount; i++)
            {
                int bLen = _definedFuncBodies[i]!.ComputeFinishedBodyLength(out uint gCount);
                bodyLens[i] = bLen;
                bodyGroupCounts[i] = gCount;
                sec10Len += WasmByteWriter.SizeOfU32((uint)bLen) + bLen;
            }
            totalBytes += 1 + WasmByteWriter.SizeOfU32((uint)sec10Len) + sec10Len;
        }

        var mod = new WasmByteWriter(totalBytes);
        mod.WriteBytes([0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);

        // Section 1: Type
        if (_types.Count > 0)
        {
            mod.WriteByte(1);
            mod.WriteU32((uint)sec1Len);
            mod.WriteU32((uint)_types.Count);
            for (int i = 0; i < _types.Count; i++)
            {
                var t = _types[i];
                mod.WriteByte(0x60);
                mod.WriteU32((uint)t.Params.Length);
                for (int p = 0; p < t.Params.Length; p++) mod.WriteByte((byte)t.Params[p]);
                mod.WriteU32((uint)t.Results.Length);
                for (int r = 0; r < t.Results.Length; r++) mod.WriteByte((byte)t.Results[r]);
            }
        }

        // Section 2: Import
        if (_imports.Count > 0)
        {
            mod.WriteByte(2);
            mod.WriteU32((uint)sec2Len);
            mod.WriteU32((uint)_imports.Count);
            for (int i = 0; i < _imports.Count; i++)
            {
                var (m, n, kind, typeOrMin) = _imports[i];
                mod.WriteName(m);
                mod.WriteName(n);
                mod.WriteByte(kind);
                if (kind == 0x00)
                {
                    mod.WriteU32(typeOrMin);
                }
                else if (kind == 0x02)
                {
                    mod.WriteByte(0x00);
                    mod.WriteU32(typeOrMin);
                }
            }
        }

        // Section 3: Function
        if (_definedFuncTypeIndices.Count > 0)
        {
            mod.WriteByte(3);
            mod.WriteU32((uint)sec3Len);
            mod.WriteU32((uint)_definedFuncTypeIndices.Count);
            for (int i = 0; i < _definedFuncTypeIndices.Count; i++)
                mod.WriteU32(_definedFuncTypeIndices[i]);
        }

        // Section 7: Export
        if (_exports.Count > 0)
        {
            mod.WriteByte(7);
            mod.WriteU32((uint)sec7Len);
            mod.WriteU32((uint)_exports.Count);
            for (int i = 0; i < _exports.Count; i++)
            {
                var (name, funcIdx) = _exports[i];
                mod.WriteName(name);
                mod.WriteByte(0x00);
                mod.WriteU32(funcIdx);
            }
        }

        // Section 10: Code
        if (bodyCount > 0)
        {
            mod.WriteByte(10);
            mod.WriteU32((uint)sec10Len);
            mod.WriteU32((uint)bodyCount);
            for (int i = 0; i < bodyCount; i++)
                _definedFuncBodies[i]!.WriteCodeEntryTo(mod, bodyLens[i], bodyGroupCounts[i]);
        }

        return mod.ToArray();
    }
}
