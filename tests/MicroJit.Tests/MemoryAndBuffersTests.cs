using System.Text;
using MicroJit.Ir;
using MicroJit.Runtime;
using Xunit;

namespace MicroJit.Tests;

public sealed class MemoryAndBuffersTests
{
    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void BufferLoadStore_AllWidthsIncludingUnalignedOffsets(JitBackendKind backend)
    {
        var mb = new IrModuleBuilder();
        var fn = mb.DefineFunction("rw_all", IrType.F64);
        var buf = new BufferId(0);

        // Deliberately unaligned offsets (1, 3, 5, 9, 17)
        fn.BufStoreU8(buf, fn.ConstI32(1), fn.ConstI32(0xAB));
        fn.BufStoreU16(buf, fn.ConstI32(3), fn.ConstI32(0xCDEF));
        fn.BufStoreI32(buf, fn.ConstI32(5), fn.ConstI32(-123456));
        fn.BufStoreI64(buf, fn.ConstI32(9), fn.ConstI64(0x1122_3344_5566_7788L));
        fn.BufStoreF64(buf, fn.ConstI32(17), fn.ConstF64(3.1415926535));

        var sum = fn.Add(
            fn.ToF64(fn.Add(fn.BufLoadU8(buf, fn.ConstI32(1)), fn.BufLoadU16(buf, fn.ConstI32(3)))),
            fn.Add(fn.ToF64(fn.BufLoadI32(buf, fn.ConstI32(5))), fn.BufLoadF64(buf, fn.ConstI32(17))));
        // Also verify BufLoadI64 round-trip via comparison
        var ok64 = fn.Eq(fn.BufLoadI64(buf, fn.ConstI32(9)), fn.ConstI64(0x1122_3344_5566_7788L));
        fn.Return(fn.Add(sum, fn.ToF64(ok64)));

        using var cm = JitCompiler.Compile(mb.Build(), null, backend);
        byte[] bytes = new byte[32];
        double res = BitConverter.Int64BitsToDouble(cm.GetFunction("rw_all").InvokeWithBytes(bytes));
        double expected = (0xAB + 0xCDEF) + (-123456.0) + 3.1415926535 + 1.0;
        BackendTestData.AssertDoubleBitsEqual(expected, res);
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void ConstData_LenAndLoads(JitBackendKind backend)
    {
        var mb = new IrModuleBuilder();
        byte[] blob = [1, 2, 0x34, 0x12, 8, 7, 6, 5, 4, 3, 2, 1];
        var d = mb.AddConstData(blob);

        var fn = mb.DefineFunction("read_data", IrType.I64);
        var len = fn.DataLen(d);
        var u8 = fn.DataLoadU8(d, fn.ConstI32(1));
        var u16 = fn.DataLoadU16(d, fn.ConstI32(2)); // 0x1234 LE
        var i64 = fn.DataLoadI64(d, fn.ConstI32(4));
        fn.Return(fn.Add(fn.ToI64(fn.Add(len, fn.Add(u8, u16))), i64));

        using var cm = JitCompiler.Compile(mb.Build(), null, backend);
        long expected = (12 + 2 + 0x1234) + BitConverter.ToInt64(blob, 4);
        Assert.Equal(expected, cm.GetFunction("read_data").InvokeI64());
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void ScanIntrinsics_All7Ops_EdgeLengthsAndNonAscii(JitBackendKind backend)
    {
        var mb = new IrModuleBuilder();
        var digitsBmp = mb.AddAsciiBitmapRanges(('0', '9'));
        var needle = mb.AddConstData(Encoding.UTF8.GetBytes("0123456789ABCDEF!"));

        var fChar = mb.DefineFunction("find_char", IrType.I32, IrType.I32, IrType.I32);
        fChar.Return(fChar.FindCharU16(new BufferId(0), fChar.ArgI32(0), fChar.ArgI32(1)));

        var fRange = mb.DefineFunction("find_range", IrType.I32, IrType.I32, IrType.I32, IrType.I32);
        fRange.Return(fRange.FindCharRangeU16(new BufferId(0), fRange.ArgI32(0), fRange.ArgI32(1), fRange.ArgI32(2)));

        var sRange = mb.DefineFunction("skip_range", IrType.I32, IrType.I32, IrType.I32, IrType.I32);
        sRange.Return(sRange.SkipCharRangeU16(new BufferId(0), sRange.ArgI32(0), sRange.ArgI32(1), sRange.ArgI32(2)));

        var fBmp = mb.DefineFunction("find_bmp", IrType.I32, IrType.I32);
        fBmp.Return(fBmp.FindCharBitmapU16(new BufferId(0), fBmp.ArgI32(0), digitsBmp));

        var sBmp = mb.DefineFunction("skip_bmp", IrType.I32, IrType.I32);
        sBmp.Return(sBmp.SkipCharBitmapU16(new BufferId(0), sBmp.ArgI32(0), digitsBmp));

        var fByte = mb.DefineFunction("find_byte", IrType.I32, IrType.I32, IrType.I32);
        fByte.Return(fByte.FindByteU8(new BufferId(0), fByte.ArgI32(0), fByte.ArgI32(1)));

        var fMatch = mb.DefineFunction("match_bytes", IrType.I32, IrType.I32, IrType.I32);
        fMatch.Return(fMatch.MatchBytes(new BufferId(0), fMatch.ArgI32(0), needle, fMatch.ConstI32(0), fMatch.ArgI32(1)));

        using var cm = JitCompiler.Compile(mb.Build(), null, backend);
        var fc = cm.GetFunction("find_char");
        var fr = cm.GetFunction("find_range");
        var sr = cm.GetFunction("skip_range");
        var fb = cm.GetFunction("find_bmp");
        var sb = cm.GetFunction("skip_bmp");
        var fby = cm.GetFunction("find_byte");
        var fm = cm.GetFunction("match_bytes");

        // Test lengths around SIMD boundaries (0, 1, 7, 8, 9, 15, 16, 17, 64+) + non-ASCII >= 128
        foreach (int prefixLen in new[] { 0, 1, 7, 8, 9, 15, 16, 37 })
        {
            string s = new string('a', prefixLen) + "012345678901" + "\u03A9" + "Z";
            Assert.Equal(prefixLen + 13, fc.InvokeWithReadOnlyChars(s, 0, 'Z'));
            Assert.Equal(prefixLen + 12, fc.InvokeWithReadOnlyChars(s, 0, '\u03A9'));
            Assert.Equal(-1L, fc.InvokeWithReadOnlyChars(s, 0, '@'));
            Assert.Equal(prefixLen, fr.InvokeWithReadOnlyChars(s, 0, '0', '9'));
            Assert.Equal(prefixLen + 12, sr.InvokeWithReadOnlyChars(s, prefixLen, '0', '9'));
            Assert.Equal(prefixLen, fb.InvokeWithReadOnlyChars(s, 0));
            Assert.Equal(prefixLen + 12, sb.InvokeWithReadOnlyChars(s, prefixLen));
        }

        // Empty / out-of-range start / inverted range
        Assert.Equal(-1L, fc.InvokeWithReadOnlyChars("", 0, 'a'));
        Assert.Equal(-1L, fc.InvokeWithReadOnlyChars("abc", -1, 'a'));
        Assert.Equal(-1L, fc.InvokeWithReadOnlyChars("abc", 3, 'a'));
        Assert.Equal(-1L, fr.InvokeWithReadOnlyChars("abc", 0, 'z', 'a')); // inverted range
        Assert.Equal(0L, sr.InvokeWithReadOnlyChars("abc", 0, 'z', 'a'));  // inverted range stops at start
        Assert.Equal(0L, sr.InvokeWithReadOnlyChars("abc", -5, 'a', 'z')); // negative start clamped to 0

        // FindByteU8 & MatchBytes across 1..32 byte lengths
        byte[] longBytes = Encoding.UTF8.GetBytes("_____0123456789ABCDEF!_____tail_bytes_here_X");
        Assert.Equal(longBytes.Length - 1, fby.InvokeWithReadOnlyBytes(longBytes, 0, (byte)'X'));
        Assert.Equal(-1L, fby.InvokeWithReadOnlyBytes(longBytes, 0, (byte)'?'));
        Assert.Equal(1L, fm.InvokeWithReadOnlyBytes(longBytes, 5, 17));
        Assert.Equal(1L, fm.InvokeWithReadOnlyBytes(longBytes, 5, 8));
        Assert.Equal(1L, fm.InvokeWithReadOnlyBytes(longBytes, 5, 0));
        Assert.Equal(0L, fm.InvokeWithReadOnlyBytes(longBytes, 6, 17));
        Assert.Equal(0L, fm.InvokeWithReadOnlyBytes(longBytes, longBytes.Length - 2, 17)); // beyond buf end -> 0 (not trap)
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void ScanIntrinsics_BitmapAvx2_NulAndNonAsciiInEveryLane(JitBackendKind backend)
    {
        var mb = new IrModuleBuilder();
        // Bitmap A: includes '\0' and 'A'..'Z'
        byte[] bmpWithNul = new byte[16];
        bmpWithNul[0] |= 1; // '\0'
        for (int c = 'A'; c <= 'Z'; c++) bmpWithNul[c >> 3] |= (byte)(1 << (c & 7));
        var dWithNul = mb.AddConstData(bmpWithNul);

        // Bitmap B: only 'a'..'z' (does NOT include '\0')
        var dLower = mb.AddAsciiBitmapRanges(('a', 'z'));

        var fFindNul = mb.DefineFunction("find_nul", IrType.I32, IrType.I32);
        fFindNul.Return(fFindNul.FindCharBitmapU16(new BufferId(0), fFindNul.ArgI32(0), dWithNul));

        var fSkipNul = mb.DefineFunction("skip_nul", IrType.I32, IrType.I32);
        fSkipNul.Return(fSkipNul.SkipCharBitmapU16(new BufferId(0), fSkipNul.ArgI32(0), dWithNul));

        var fFindLower = mb.DefineFunction("find_lower", IrType.I32, IrType.I32);
        fFindLower.Return(fFindLower.FindCharBitmapU16(new BufferId(0), fFindLower.ArgI32(0), dLower));

        var fSkipLower = mb.DefineFunction("skip_lower", IrType.I32, IrType.I32);
        fSkipLower.Return(fSkipLower.SkipCharBitmapU16(new BufferId(0), fSkipLower.ArgI32(0), dLower));

        using var cm = JitCompiler.Compile(mb.Build(), null, backend);
        var fnFindNul = cm.GetFunction("find_nul");
        var fnSkipNul = cm.GetFunction("skip_nul");
        var fnFindLower = cm.GetFunction("find_lower");
        var fnSkipLower = cm.GetFunction("skip_lower");

        // Place target / non-ASCII at every lane position 0..39 (covering 4-char scalar peel + AVX2 16-char lanes + tail)
        for (int pos = 0; pos <= 39; pos++)
        {
            char[] buf1 = new char[48];
            Array.Fill(buf1, ' ');
            buf1[pos] = '\0';
            Assert.Equal(pos, fnFindNul.InvokeWithReadOnlyChars(buf1, 0));

            char[] buf2 = new char[48];
            Array.Fill(buf2, 'a');
            buf2[pos] = '\u0100'; // low byte == 0x00, non-ASCII -> must NOT match even if '\0' were in bitmap!
            Assert.Equal(pos, fnSkipLower.InvokeWithReadOnlyChars(buf2, 0));

            char[] buf3 = new char[48];
            Array.Fill(buf3, '\u0080'); // non-ASCII whose (c & 0x7F) == 0 ('\0')!
            buf3[pos] = 'Z';
            Assert.Equal(pos, fnFindNul.InvokeWithReadOnlyChars(buf3, 0));

            char[] buf4 = new char[48];
            Array.Fill(buf4, 'A');
            buf4[pos] = '\u00E1'; // 'á' (non-ASCII whose (c & 0x7F) == 'a') -> must stop SkipCharBitmapU16
            Assert.Equal(pos, fnSkipNul.InvokeWithReadOnlyChars(buf4, 0));

            char[] buf5 = new char[48];
            Array.Fill(buf5, '\0');
            buf5[pos] = 'm';
            Assert.Equal(pos, fnFindLower.InvokeWithReadOnlyChars(buf5, 0));
        }
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void BufWindow_AllWidthsUnalignedAndAcrossBranches(JitBackendKind backend)
    {
        var mb = new IrModuleBuilder();
        var fn = mb.DefineFunction("win_rw", IrType.F64, IrType.I32, IrType.I32);
        var buf = new BufferId(0);
        var baseOff = fn.ArgI32(0);
        var mode = fn.ArgI32(1);

        // Hoist ONE 32-byte writable window and access it across branches (testing both cached GPR and MustHome spill/reload!)
        var win = fn.CheckBufWindow(buf, baseOff, 32, writable: true);
        fn.WindowStoreU8(win, 1, fn.ConstI32(0x7F));
        fn.WindowStoreU16(win, 3, fn.ConstI32(0x4321));
        fn.WindowStoreI32(win, 5, fn.ConstI32(-42000));
        fn.WindowStoreI64(win, 9, fn.ConstI64(0x0102_0304_0506_0708L));
        fn.WindowStoreF64(win, 17, fn.ConstF64(2.5));

        var acc = fn.DeclareLocalF64();
        fn.IfElse(
            fn.Eq(mode, fn.ConstI32(0)),
            () => fn.StoreLocal(acc, fn.WindowLoadF64(win, 17)),
            () => fn.StoreLocal(acc, fn.Mul(fn.WindowLoadF64(win, 17), fn.ConstF64(4.0))));

        var sum = fn.Add(
            fn.ToF64(fn.Add(fn.WindowLoadU8(win, 1), fn.WindowLoadU16(win, 3))),
            fn.Add(fn.ToF64(fn.WindowLoadI32(win, 5)), fn.LoadLocal(acc)));
        var ok64 = fn.Eq(fn.WindowLoadI64(win, 9), fn.ConstI64(0x0102_0304_0506_0708L));
        fn.Return(fn.Add(sum, fn.ToF64(ok64)));

        using var cm = JitCompiler.Compile(mb.Build(), null, backend);
        byte[] bytes = new byte[48];
        double r0 = BitConverter.Int64BitsToDouble(cm.GetFunction("win_rw").InvokeWithBytes(bytes, 8, 0));
        double r1 = BitConverter.Int64BitsToDouble(cm.GetFunction("win_rw").InvokeWithBytes(bytes, 16, 1));
        BackendTestData.AssertDoubleBitsEqual((0x7F + 0x4321) - 42000.0 + 2.5 + 1.0, r0);
        BackendTestData.AssertDoubleBitsEqual((0x7F + 0x4321) - 42000.0 + 10.0 + 1.0, r1);
    }

    [Theory]
    [MemberData(nameof(BackendTestData.AllBackends), MemberType = typeof(BackendTestData))]
    public void BufWindow_RuntimeTraps_OobReadOnlyAndInvalidBuf(JitBackendKind backend)
    {
        var mb = new IrModuleBuilder();

        var fRead = mb.DefineFunction("win_read", IrType.I32, IrType.I32);
        var wRead = fRead.CheckBufWindow(new BufferId(0), fRead.ArgI32(0), 16, writable: false);
        fRead.Return(fRead.WindowLoadU8(wRead, 15));

        var fWrite = mb.DefineFunction("win_write", IrType.I32, IrType.I32);
        var wWrite = fWrite.CheckBufWindow(new BufferId(0), fWrite.ArgI32(0), 8, writable: true);
        fWrite.WindowStoreU8(wWrite, 0, fWrite.ConstI32(1));
        fWrite.Return(fWrite.ConstI32(1));

        var fBadBuf = mb.DefineFunction("win_bad_buf", IrType.I32);
        var wBad = fBadBuf.CheckBufWindow(new BufferId(3), fBadBuf.ConstI32(0), 4);
        fBadBuf.Return(fBadBuf.WindowLoadI32(wBad, 0));

        using var cm = JitCompiler.Compile(mb.Build(), null, backend);
        byte[] buf = new byte[20];
        buf[19] = 99;

        // Exact end boundary succeeds: offset 4 + len 16 == 20
        Assert.Equal(99L, cm.GetFunction("win_read").InvokeWithReadOnlyBytes(buf, 4));

        // OOB: offset 5 + len 16 == 21 > 20, negative offset, int.MaxValue overflow
        var ex1 = Assert.Throws<JitTrapException>(() => cm.GetFunction("win_read").InvokeWithReadOnlyBytes(buf, 5));
        Assert.Equal(TrapKind.BufferOutOfBounds, ex1.Trap);

        var ex2 = Assert.Throws<JitTrapException>(() => cm.GetFunction("win_read").InvokeWithReadOnlyBytes(buf, -1));
        Assert.Equal(TrapKind.BufferOutOfBounds, ex2.Trap);

        var ex3 = Assert.Throws<JitTrapException>(() => cm.GetFunction("win_read").InvokeWithReadOnlyBytes(buf, int.MaxValue));
        Assert.Equal(TrapKind.BufferOutOfBounds, ex3.Trap);

        // Requesting writable window on read-only buffer traps ReadOnlyBuffer
        var exRo = Assert.Throws<JitTrapException>(() => cm.GetFunction("win_write").InvokeWithReadOnlyBytes(buf, 0));
        Assert.Equal(TrapKind.ReadOnlyBuffer, exRo.Trap);

        // Missing BufferId traps InvalidBufferId
        var exInv = Assert.Throws<JitTrapException>(() => cm.GetFunction("win_bad_buf").InvokeWithReadOnlyBytes(buf));
        Assert.Equal(TrapKind.InvalidBufferId, exInv.Trap);
    }
}
