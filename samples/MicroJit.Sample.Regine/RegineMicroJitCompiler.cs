using System.Buffers.Binary;
using System.Text;
using MicroJit.Ir;
using MicroJit.Runtime;
using Regine.Analysis;
using Regine.Bytecode;
using Regine.Simd;

namespace MicroJit.Sample.Regine;

/// <summary>
/// Prototype NativeAOT-compatible compiler lowering Regine's BytecodeProgram (including SIMD prefilters
/// and backtracking/deterministic bytecode ops) directly into MicroJit IR -> native x64/ARM64 machine code.
/// Uses 100% memory-safe C# (zero unsafe blocks!).
/// </summary>
public static class RegineMicroJitCompiler
{
    private const int BtEntryStrideBytes = 12; // 3 ints per backtrack entry: [kind/targetIdx, pos, aux]

    public sealed class CompiledReginePattern : IDisposable
    {
        public CompiledModule Module { get; }
        public CompiledFunction CountMatchesFn { get; }
        public bool UsesBacktrackBuffer { get; }

        public CompiledReginePattern(CompiledModule module, CompiledFunction countMatchesFn, bool usesBacktrackBuffer)
        {
            Module = module;
            CountMatchesFn = countMatchesFn;
            UsesBacktrackBuffer = usesBacktrackBuffer;
        }

        public int CountMatches(ReadOnlySpan<char> text)
        {
            var opts = new ExecutionOptions { Fuel = 10_000_000 };
            if (!UsesBacktrackBuffer)
                return (int)CountMatchesFn.InvokeWithReadOnlyChars(text, options: opts);

            // Stack-allocated / pooled safe backtrack buffer (passed as writable char buffer 1)
            Span<char> btBuf = stackalloc char[512]; // 1024 bytes = ~85 backtrack entries
            return (int)CountMatchesFn.InvokeWithCharsReadAndWrite(text, btBuf, options: opts);
        }

        public ExecutionSession CreateSession()
            => CountMatchesFn.CreateSession(new ExecutionOptions { Fuel = 10_000_000 });

        public void Dispose() => Module.Dispose();
    }

    /// <summary>
    /// Attempts to compile a Regine BytecodeProgram into a native MicroJit CountMatches function.
    /// Returns null if the program uses an unsupported opcode/feature (so Regine can fall back cleanly).
    /// </summary>
    public static CompiledReginePattern? TryCompileCountMatches(BytecodeProgram program, JitBackendKind backend = JitBackendKind.NativeJit)
    {
        if (program.UnicodeMode)
            return null; // Prototype focuses on BMP/ASCII ECMAScript patterns first

        // Pre-validate that every opcode & char class is supported before emitting
        var code = program.Code;
        var opOffsets = new List<int>();
        var ipToIndex = new Dictionary<int, int>();
        var jumpTargetIps = new HashSet<int>();
        bool needsBacktrack = false;

        int scanIp = 0;
        while (scanIp < code.Length)
        {
            ipToIndex[scanIp] = opOffsets.Count;
            opOffsets.Add(scanIp);
            var op = (OpCode)code[scanIp++];

            switch (op)
            {
                case OpCode.Success:
                case OpCode.Fail:
                case OpCode.AssertStartOfInput:
                case OpCode.AssertEndOfInput:
                    break;

                case OpCode.Jump:
                    jumpTargetIps.Add(code[scanIp]);
                    scanIp += 1;
                    break;

                case OpCode.PushBacktrack:
                    needsBacktrack = true;
                    jumpTargetIps.Add(code[scanIp]);
                    scanIp += 1;
                    break;

                case OpCode.MatchChar:
                case OpCode.MatchLiteral:
                case OpCode.SetCaptureRegister:
                case OpCode.AssertWordBoundary:
                case OpCode.AssertNonWordBoundary:
                    if (op is OpCode.AssertWordBoundary or OpCode.AssertNonWordBoundary && code[scanIp] != 0)
                        return null;
                    scanIp += 1;
                    break;

                case OpCode.MatchCharClass:
                    if (!IsCharClassSupported(program.CharClasses[code[scanIp]])) return null;
                    scanIp += 1;
                    break;

                case OpCode.AssertLookbehindChar:
                case OpCode.AssertLookaheadChar:
                case OpCode.ResetCaptureRange:
                    scanIp += 2;
                    break;

                case OpCode.AtomicLoopCharClass:
                    if (!IsCharClassSupported(program.CharClasses[code[scanIp]])) return null;
                    scanIp += 3;
                    break;

                case OpCode.GreedyLoopCharClass:
                    if (!IsCharClassSupported(program.CharClasses[code[scanIp]])) return null;
                    needsBacktrack = true;
                    jumpTargetIps.Add(code[scanIp + 3]);
                    scanIp += 4;
                    break;

                case OpCode.GreedyLoopUntilChar:
                    if (!IsCharClassSupported(program.CharClasses[code[scanIp]])) return null;
                    needsBacktrack = true;
                    jumpTargetIps.Add(code[scanIp + 4]);
                    scanIp += 5;
                    break;

                case OpCode.DisjointAltLoop:
                    if (!IsCharClassSupported(program.CharClasses[code[scanIp]])
                        || !IsCharClassSupported(program.CharClasses[code[scanIp + 1]])
                        || !IsCharClassSupported(program.CharClasses[code[scanIp + 2]]))
                        return null;
                    scanIp += 5;
                    break;

                default:
                    return null;
            }
        }

        if (!IsPrefilterSupported(program.Prefilter))
            return null;

        var mb = new IrModuleBuilder();

        // Embed constant data for literals and char-class ASCII bitmaps/tables
        var litDataIds = new DataId[program.Literals.Length];
        for (int i = 0; i < program.Literals.Length; i++)
            litDataIds[i] = mb.AddConstData(Encoding.Unicode.GetBytes(program.Literals[i]));

        var ccBitmapIds = new DataId?[program.CharClasses.Length];
        var ccTableIds = new DataId?[program.CharClasses.Length];

        DataId GetCcBitmap(SimdScanners.CompiledCharClass cc, int idx)
        {
            if (idx >= 0 && ccBitmapIds[idx].HasValue) return ccBitmapIds[idx]!.Value;
            Span<byte> bmp = stackalloc byte[16];
            if (cc.IsAsciiOnly)
            {
                BinaryPrimitives.WriteUInt64LittleEndian(bmp[..8], cc.AsciiLo);
                BinaryPrimitives.WriteUInt64LittleEndian(bmp[8..], cc.AsciiHi);
            }
            else
            {
                // Build ASCII-subset 16-byte bitmap from lookup table (for AVX2 SkipCharBitmapU16 fast-path
                // on negated BMP classes like [^"\\]: skips all matching ASCII chars at 16 chars/iter,
                // stops cleanly on any non-ASCII char or excluded char).
                var tbl = cc.GetAsciiLookupTable();
                bmp.Clear();
                for (int c = 0; c < 128; c++)
                {
                    if (tbl[c] != 0)
                        bmp[c >> 3] |= (byte)(1 << (c & 7));
                }
            }
            var id = mb.AddConstData(bmp);
            if (idx >= 0) ccBitmapIds[idx] = id;
            return id;
        }

        DataId GetCcTable(SimdScanners.CompiledCharClass cc, int idx)
        {
            if (idx >= 0 && ccTableIds[idx].HasValue) return ccTableIds[idx]!.Value;
            var id = mb.AddConstData(cc.GetAsciiLookupTable());
            if (idx >= 0) ccTableIds[idx] = id;
            return id;
        }

        DataId wordTableId = mb.AddConstData(BuildWordLookupTable());
        DataId? prefilterLitId = null;
        if (!string.IsNullOrEmpty(program.Prefilter.Literal))
            prefilterLitId = mb.AddConstData(Encoding.Unicode.GetBytes(program.Prefilter.Literal));
        DataId? prefilterCcBmpId = null;
        if (program.Prefilter.CharClass is { IsAsciiOnly: true } pcc)
            prefilterCcBmpId = GetCcBitmap(pcc, -1);
        DataId? prefixLoopTableId = null;
        if (program.Prefilter.PrefixLoopClass is { IsAsciiOnly: true } plcc)
            prefixLoopTableId = GetCcTable(plcc, -1);

        var fn = mb.DefineFunction("count_matches", IrType.I32);
        var bufText = new BufferId(0);
        var bufBt = new BufferId(1);

        // Hot register-pinned locals (pinned in Rbx, R15, R8, R9 on x64 / X22..X25 on ARM64!)
        var locPos = fn.DeclareLocalI32();        // Current cursor during match attempt
        var locSearchPos = fn.DeclareLocalI32();  // Next candidate search position
        var locCount = fn.DeclareLocalI32();      // Total matches found
        var locCand = fn.DeclareLocalI32();       // Current candidate start position
        var locFailAdv = fn.DeclareLocalI32();    // Advance position on candidate mismatch
        var locBtTop = fn.DeclareLocalI32();      // Backtrack stack top (byte offset into bufBt)

        var textLen = fn.ShrU(fn.BufLen(bufText), fn.ConstI32(1)); // charLen
        int minLen = program.MinMatchLength;

        var lblOuterLoop = fn.DefineLabel();
        var lblOuterDone = fn.DefineLabel();
        var lblMatchFailed = fn.DefineLabel();
        var lblBacktrackDispatch = fn.DefineLabel();
        var lblMatchSucceeded = fn.DefineLabel();

        // Only emit IR labels for actual branch targets (eliminating redundant register-flush barriers!)
        var ipLabels = new Dictionary<int, IrLabel>();
        foreach (int targetIp in jumpTargetIps)
        {
            if (ipToIndex.TryGetValue(targetIp, out int targetIdx) && !ipLabels.ContainsKey(targetIdx))
                ipLabels[targetIdx] = fn.DefineLabel();
        }

        // Track dynamic backtrack jump targets for Switch dispatch
        var btTargets = new List<IrLabel>();
        int RegisterBtTarget(IrLabel lbl)
        {
            int idx = btTargets.IndexOf(lbl);
            if (idx >= 0) return idx;
            idx = btTargets.Count;
            btTargets.Add(lbl);
            return idx;
        }

        // Shared scratch locals for AssertWordBoundary (avoids allocating fresh stack locals per opcode)
        LocalI32? sharedPrevW = null;
        LocalI32? sharedNextW = null;

        // --- Outer Global Search Loop (runs entirely in native JIT code!) ---
        fn.MarkLabel(lblOuterLoop);
        fn.BranchIfTrue(fn.GtS(fn.Add(fn.LoadLocal(locSearchPos), fn.ConstI32(minLen)), textLen), lblOuterDone);

        // Emit native SIMD prefilter directly inside the search loop!
        EmitPrefilter(fn, program.Prefilter, bufText, textLen, minLen,
            locSearchPos, locCand, locFailAdv, lblOuterDone,
            prefilterLitId, prefilterCcBmpId, prefixLoopTableId);

        fn.StoreLocal(locPos, fn.LoadLocal(locCand));
        if (needsBacktrack)
            fn.StoreLocal(locBtTop, fn.ConstI32(0));

        // --- Emit Lowered Bytecode Instructions ---
        for (int idx = 0; idx < opOffsets.Count; idx++)
        {
            if (ipLabels.TryGetValue(idx, out var curLbl))
                fn.MarkLabel(curLbl);

            // Attempt to fuse a straight-line sequence of fixed-width match ops into a SINGLE
            // hoisted CheckBufWindow + zero-bounds-check WindowLoadU16/I32/I64 checks!
            int fusedEndIdx = TryEmitFusedFixedRun(
                fn, program, code, opOffsets, jumpTargetIps, idx,
                bufText, textLen, locPos,
                needsBacktrack ? lblBacktrackDispatch : lblMatchFailed,
                GetCcTable);
            if (fusedEndIdx >= idx)
            {
                idx = fusedEndIdx;
                continue;
            }

            int ip = opOffsets[idx];
            var op = (OpCode)code[ip++];

            switch (op)
            {
                case OpCode.Success:
                    fn.Jump(lblMatchSucceeded);
                    break;

                case OpCode.Fail:
                    fn.Jump(needsBacktrack ? lblBacktrackDispatch : lblMatchFailed);
                    break;

                case OpCode.Jump:
                    fn.Jump(ipLabels[ipToIndex[code[ip]]]);
                    break;

                case OpCode.PushBacktrack:
                {
                    int targetBtIdx = RegisterBtTarget(ipLabels[ipToIndex[code[ip]]]);
                    // Push [targetBtIdx, pos, 0] onto bufBt via a single hoisted writable window!
                    var top = fn.LoadLocal(locBtTop);
                    var btWin = fn.CheckBufWindow(bufBt, top, BtEntryStrideBytes, writable: true);
                    fn.WindowStoreI32(btWin, 0, fn.ConstI32(targetBtIdx));
                    fn.WindowStoreI32(btWin, 4, fn.LoadLocal(locPos));
                    fn.WindowStoreI32(btWin, 8, fn.ConstI32(0));
                    fn.StoreLocal(locBtTop, fn.Add(top, fn.ConstI32(BtEntryStrideBytes)));
                    break;
                }

                case OpCode.MatchChar:
                {
                    int ch = code[ip];
                    var failLbl = needsBacktrack ? lblBacktrackDispatch : lblMatchFailed;
                    var p = fn.LoadLocal(locPos);
                    fn.BranchIfTrue(fn.GeS(p, textLen), failLbl);
                    var c = fn.BufLoadU16(bufText, fn.Shl(p, fn.ConstI32(1)));
                    fn.BranchIfTrue(fn.Ne(c, fn.ConstI32(ch)), failLbl);
                    fn.StoreLocal(locPos, fn.Add(p, fn.ConstI32(1)));
                    break;
                }

                case OpCode.MatchLiteral:
                {
                    int litIdx = code[ip];
                    string lit = program.Literals[litIdx];
                    var failLbl = needsBacktrack ? lblBacktrackDispatch : lblMatchFailed;
                    var p = fn.LoadLocal(locPos);
                    if (lit.Length == 1)
                    {
                        fn.BranchIfTrue(fn.GeS(p, textLen), failLbl);
                        var c = fn.BufLoadU16(bufText, fn.Shl(p, fn.ConstI32(1)));
                        fn.BranchIfTrue(fn.Ne(c, fn.ConstI32(lit[0])), failLbl);
                    }
                    else if (lit.Length > 0)
                    {
                        var ok = fn.MatchBytes(bufText, fn.Shl(p, fn.ConstI32(1)), litDataIds[litIdx], fn.ConstI32(0), fn.ConstI32(lit.Length * 2));
                        fn.BranchIfFalse(ok, failLbl);
                    }
                    fn.StoreLocal(locPos, fn.Add(p, fn.ConstI32(lit.Length)));
                    break;
                }

                case OpCode.MatchCharClass:
                {
                    int ccIdx = code[ip];
                    var cc = program.CharClasses[ccIdx];
                    var failLbl = needsBacktrack ? lblBacktrackDispatch : lblMatchFailed;
                    var p = fn.LoadLocal(locPos);
                    fn.BranchIfTrue(fn.GeS(p, textLen), failLbl);
                    var c = fn.BufLoadU16(bufText, fn.Shl(p, fn.ConstI32(1)));
                    EmitCharClassBranchIfNoMatch(fn, cc, ccIdx, c, failLbl, GetCcTable);
                    fn.StoreLocal(locPos, fn.Add(p, fn.ConstI32(1)));
                    break;
                }

                case OpCode.AtomicLoopCharClass:
                {
                    int ccIdx = code[ip];
                    int min = code[ip + 1];
                    int max = code[ip + 2];
                    var cc = program.CharClasses[ccIdx];
                    var failLbl = needsBacktrack ? lblBacktrackDispatch : lblMatchFailed;
                    EmitSkipCharClassRun(fn, cc, ccIdx, bufText, textLen, locPos, min, max, failLbl, GetCcBitmap, GetCcTable);
                    break;
                }

                case OpCode.GreedyLoopCharClass:
                case OpCode.GreedyLoopUntilChar:
                {
                    int ccIdx = code[ip];
                    int min = code[ip + 1];
                    int max = code[ip + 2];
                    int afterIp = op == OpCode.GreedyLoopUntilChar ? code[ip + 4] : code[ip + 3];
                    var cc = program.CharClasses[ccIdx];
                    var failLbl = lblBacktrackDispatch;
                    var afterLbl = ipLabels[ipToIndex[afterIp]];

                    var startP = fn.LoadLocal(locPos);
                    var locStart = fn.DeclareLocalI32();
                    fn.StoreLocal(locStart, startP);

                    // Advance greedily up to max
                    EmitSkipCharClassRun(fn, cc, ccIdx, bufText, textLen, locPos, min, max, failLbl, GetCcBitmap, GetCcTable);

                    var endP = fn.LoadLocal(locPos);
                    var minEnd = fn.Add(fn.LoadLocal(locStart), fn.ConstI32(min));

                    // If endP > minEnd, push greedy backtrack resume stub via hoisted writable window
                    var lblResume = fn.DefineLabel();
                    int resumeBtIdx = RegisterBtTarget(lblResume);
                    var lblSkipPush = fn.DefineLabel();
                    fn.BranchIfTrue(fn.LeS(endP, minEnd), lblSkipPush);
                    var top = fn.LoadLocal(locBtTop);
                    var btWin1 = fn.CheckBufWindow(bufBt, top, BtEntryStrideBytes, writable: true);
                    fn.WindowStoreI32(btWin1, 0, fn.ConstI32(resumeBtIdx));
                    fn.WindowStoreI32(btWin1, 4, fn.Sub(endP, fn.ConstI32(1))); // nextPos to try
                    fn.WindowStoreI32(btWin1, 8, minEnd);                       // floorPos
                    fn.StoreLocal(locBtTop, fn.Add(top, fn.ConstI32(BtEntryStrideBytes)));
                    fn.MarkLabel(lblSkipPush);
                    fn.Jump(afterLbl);

                    // Backtrack resume handler
                    fn.MarkLabel(lblResume);
                    var tryP = fn.LoadLocal(locPos);
                    var floorP = fn.BufLoadI32(bufBt, fn.Add(fn.LoadLocal(locBtTop), fn.ConstI32(8)));
                    var lblNoRePush = fn.DefineLabel();
                    fn.BranchIfTrue(fn.LeS(tryP, floorP), lblNoRePush);
                    var top2 = fn.LoadLocal(locBtTop);
                    var btWin2 = fn.CheckBufWindow(bufBt, top2, BtEntryStrideBytes, writable: true);
                    fn.WindowStoreI32(btWin2, 0, fn.ConstI32(resumeBtIdx));
                    fn.WindowStoreI32(btWin2, 4, fn.Sub(tryP, fn.ConstI32(1)));
                    fn.WindowStoreI32(btWin2, 8, floorP);
                    fn.StoreLocal(locBtTop, fn.Add(top2, fn.ConstI32(BtEntryStrideBytes)));
                    fn.MarkLabel(lblNoRePush);
                    fn.Jump(afterLbl);
                    break;
                }

                case OpCode.DisjointAltLoop:
                {
                    // E.g. JsonString: ([^"\\]|\\.)*
                    // Accelerate the primary class with AVX2 VPSHUFB SkipCharBitmapU16 (16 chars/iter)
                    // and check the 2-char escape branch with a single hoisted 4-byte BufWindow!
                    int cc0Idx = code[ip];
                    int b1FirstIdx = code[ip + 1];
                    int b1SecondIdx = code[ip + 2];
                    int min = code[ip + 3];
                    var cc0 = program.CharClasses[cc0Idx];
                    var b1First = program.CharClasses[b1FirstIdx];
                    var b1Second = program.CharClasses[b1SecondIdx];
                    var failLbl = needsBacktrack ? lblBacktrackDispatch : lblMatchFailed;

                    var cc0BmpId = GetCcBitmap(cc0, cc0Idx);

                    LocalI32? locIters = min > 0 ? fn.DeclareLocalI32() : null;
                    if (locIters.HasValue) fn.StoreLocal(locIters.Value, fn.ConstI32(0));

                    var lblAltLoop = fn.DefineLabel();
                    var lblAltDone = fn.DefineLabel();
                    var lblTryEscape = fn.DefineLabel();

                    fn.MarkLabel(lblAltLoop);
                    var p = fn.LoadLocal(locPos);
                    var skipped = fn.SkipCharBitmapU16(bufText, p, cc0BmpId);
                    if (locIters.HasValue)
                        fn.StoreLocal(locIters.Value, fn.Add(fn.LoadLocal(locIters.Value), fn.Sub(skipped, p)));
                    fn.StoreLocal(locPos, skipped);
                    fn.BranchIfTrue(fn.GeS(skipped, textLen), lblAltDone);

                    // If cc0 also matches non-ASCII chars, check whether the stopping char is non-ASCII in cc0.
                    if (!cc0.IsAsciiOnly)
                    {
                        var stopC = fn.BufLoadU16(bufText, fn.Shl(skipped, fn.ConstI32(1)));
                        fn.BranchIfTrue(fn.LtS(stopC, fn.ConstI32(128)), lblTryEscape);
                        EmitCharClassBranchIfNoMatch(fn, cc0, cc0Idx, stopC, lblTryEscape, GetCcTable);
                        fn.StoreLocal(locPos, fn.Add(skipped, fn.ConstI32(1)));
                        if (locIters.HasValue)
                            fn.StoreLocal(locIters.Value, fn.Add(fn.LoadLocal(locIters.Value), fn.ConstI32(1)));
                        fn.Jump(lblAltLoop);
                    }

                    fn.MarkLabel(lblTryEscape);
                    var p2 = fn.LoadLocal(locPos);
                    fn.BranchIfTrue(fn.GeS(fn.Add(p2, fn.ConstI32(1)), textLen), lblAltDone);
                    var escWin = fn.CheckBufWindow(bufText, fn.Shl(p2, fn.ConstI32(1)), 4);
                    var c1 = fn.WindowLoadU16(escWin, 0);
                    EmitCharClassBranchIfNoMatch(fn, b1First, b1FirstIdx, c1, lblAltDone, GetCcTable);
                    var c2 = fn.WindowLoadU16(escWin, 2);
                    EmitCharClassBranchIfNoMatch(fn, b1Second, b1SecondIdx, c2, lblAltDone, GetCcTable);
                    fn.StoreLocal(locPos, fn.Add(p2, fn.ConstI32(2)));
                    if (locIters.HasValue)
                        fn.StoreLocal(locIters.Value, fn.Add(fn.LoadLocal(locIters.Value), fn.ConstI32(1)));
                    fn.Jump(lblAltLoop);

                    fn.MarkLabel(lblAltDone);
                    if (locIters.HasValue)
                        fn.BranchIfTrue(fn.LtS(fn.LoadLocal(locIters.Value), fn.ConstI32(min)), failLbl);
                    break;
                }

                case OpCode.AssertStartOfInput:
                    fn.BranchIfTrue(fn.Ne(fn.LoadLocal(locPos), fn.ConstI32(0)), needsBacktrack ? lblBacktrackDispatch : lblMatchFailed);
                    break;

                case OpCode.AssertEndOfInput:
                    fn.BranchIfTrue(fn.Ne(fn.LoadLocal(locPos), textLen), needsBacktrack ? lblBacktrackDispatch : lblMatchFailed);
                    break;

                case OpCode.AssertWordBoundary:
                case OpCode.AssertNonWordBoundary:
                {
                    var failLbl = needsBacktrack ? lblBacktrackDispatch : lblMatchFailed;
                    var p = fn.LoadLocal(locPos);
                    sharedPrevW ??= fn.DeclareLocalI32();
                    sharedNextW ??= fn.DeclareLocalI32();
                    var prevW = sharedPrevW.Value;
                    var nextW = sharedNextW.Value;
                    fn.StoreLocal(prevW, fn.ConstI32(0));
                    fn.StoreLocal(nextW, fn.ConstI32(0));

                    fn.If(fn.GtS(p, fn.ConstI32(0)), () =>
                    {
                        var pc = fn.BufLoadU16(bufText, fn.Shl(fn.Sub(p, fn.ConstI32(1)), fn.ConstI32(1)));
                        EmitSetAsciiWordFlag(fn, pc, prevW);
                    });
                    fn.If(fn.LtS(p, textLen), () =>
                    {
                        var nc = fn.BufLoadU16(bufText, fn.Shl(p, fn.ConstI32(1)));
                        EmitSetAsciiWordFlag(fn, nc, nextW);
                    });

                    if (op == OpCode.AssertWordBoundary)
                        fn.BranchIfTrue(fn.Eq(fn.LoadLocal(prevW), fn.LoadLocal(nextW)), failLbl);
                    else
                        fn.BranchIfTrue(fn.Ne(fn.LoadLocal(prevW), fn.LoadLocal(nextW)), failLbl);
                    break;
                }

                case OpCode.AssertLookbehindChar:
                {
                    int ch = code[ip];
                    bool isPos = code[ip + 1] != 0;
                    var failLbl = needsBacktrack ? lblBacktrackDispatch : lblMatchFailed;
                    var p = fn.LoadLocal(locPos);
                    if (isPos)
                    {
                        fn.BranchIfTrue(fn.LeS(p, fn.ConstI32(0)), failLbl);
                        var prevC = fn.BufLoadU16(bufText, fn.Shl(fn.Sub(p, fn.ConstI32(1)), fn.ConstI32(1)));
                        fn.BranchIfTrue(fn.Ne(prevC, fn.ConstI32(ch)), failLbl);
                    }
                    else
                    {
                        fn.If(fn.GtS(p, fn.ConstI32(0)), () =>
                        {
                            var prevC = fn.BufLoadU16(bufText, fn.Shl(fn.Sub(p, fn.ConstI32(1)), fn.ConstI32(1)));
                            fn.BranchIfTrue(fn.Eq(prevC, fn.ConstI32(ch)), failLbl);
                        });
                    }
                    break;
                }

                case OpCode.AssertLookaheadChar:
                {
                    int ch = code[ip];
                    bool isPos = code[ip + 1] != 0;
                    var failLbl = needsBacktrack ? lblBacktrackDispatch : lblMatchFailed;
                    var p = fn.LoadLocal(locPos);
                    if (isPos)
                    {
                        fn.BranchIfTrue(fn.GeS(p, textLen), failLbl);
                        var curC = fn.BufLoadU16(bufText, fn.Shl(p, fn.ConstI32(1)));
                        fn.BranchIfTrue(fn.Ne(curC, fn.ConstI32(ch)), failLbl);
                    }
                    else
                    {
                        fn.If(fn.LtS(p, textLen), () =>
                        {
                            var curC = fn.BufLoadU16(bufText, fn.Shl(p, fn.ConstI32(1)));
                            fn.BranchIfTrue(fn.Eq(curC, fn.ConstI32(ch)), failLbl);
                        });
                    }
                    break;
                }

                case OpCode.SetCaptureRegister:
                case OpCode.ResetCaptureRange:
                    // CountMatches doesn't need to materialize sub-capture groups
                    break;
            }
        }

        // --- Backtrack Dispatcher (PC-relative Switch jump table!) ---
        fn.MarkLabel(lblBacktrackDispatch);
        if (needsBacktrack && btTargets.Count > 0)
        {
            var top = fn.LoadLocal(locBtTop);
            fn.BranchIfTrue(fn.LeS(top, fn.ConstI32(0)), lblMatchFailed);
            var newTop = fn.Sub(top, fn.ConstI32(BtEntryStrideBytes));
            fn.StoreLocal(locBtTop, newTop);
            var targetId = fn.BufLoadI32(bufBt, newTop);
            fn.StoreLocal(locPos, fn.BufLoadI32(bufBt, fn.Add(newTop, fn.ConstI32(4))));
            fn.Switch(targetId, lblMatchFailed, btTargets.ToArray());
        }
        else
        {
            fn.Jump(lblMatchFailed);
        }

        // --- Match Failed at Candidate -> Advance SearchPos ---
        fn.MarkLabel(lblMatchFailed);
        var nextCand = fn.Add(fn.LoadLocal(locCand), fn.ConstI32(1));
        var adv = fn.LoadLocal(locFailAdv);
        fn.IfElse(
            fn.GtS(adv, fn.LoadLocal(locCand)),
            () => fn.StoreLocal(locSearchPos, adv),
            () => fn.StoreLocal(locSearchPos, nextCand));
        fn.Jump(lblOuterLoop);

        // --- Match Succeeded -> Increment Count & Advance Past Match ---
        fn.MarkLabel(lblMatchSucceeded);
        fn.StoreLocal(locCount, fn.Add(fn.LoadLocal(locCount), fn.ConstI32(1)));
        var endP2 = fn.LoadLocal(locPos);
        fn.IfElse(
            fn.Eq(endP2, fn.LoadLocal(locCand)),
            () => fn.StoreLocal(locSearchPos, fn.Add(endP2, fn.ConstI32(1))),
            () => fn.StoreLocal(locSearchPos, endP2));
        fn.Jump(lblOuterLoop);

        fn.MarkLabel(lblOuterDone);
        fn.Return(fn.LoadLocal(locCount));

        var module = mb.Build(verify: true);
        var compiled = JitCompiler.Compile(module, null, backend);
        return new CompiledReginePattern(compiled, compiled.GetFunction("count_matches"), needsBacktrack);
    }

    private static bool IsCharClassSupported(SimdScanners.CompiledCharClass cc)
    {
        if (cc.IsAsciiOnly) return true;
        if (cc.FastKind is SimdScanners.CharClassFastKind.Any
            or SimdScanners.CharClassFastKind.SingleChar
            or SimdScanners.CharClassFastKind.SingleRange
            or SimdScanners.CharClassFastKind.NegatedSingleChar
            or SimdScanners.CharClassFastKind.NegatedSingleRange)
            return true;
        // Negated BMP classes like `.`, `[^\s/$.?#]`, `[^"\\]`
        if (!cc.UnicodeMode && cc.ComplementRanges is { Length: > 0 and <= 24 })
            return true;
        return false;
    }

    private static bool IsPrefilterSupported(Prefilter p) => p.Kind switch
    {
        PrefilterKind.None => true,
        PrefilterKind.StartAnchor => true,
        PrefilterKind.LeadingLiteral => !string.IsNullOrEmpty(p.Literal),
        PrefilterKind.LeadingCharClass => p.CharClass is not null && IsCharClassSupported(p.CharClass) && !p.AllowPositionZero,
        PrefilterKind.FixedDistanceLiteral => !string.IsNullOrEmpty(p.Literal),
        PrefilterKind.LookbehindLiteral => p.Literal is { Length: 1 },
        PrefilterKind.InnerLiteralWithPrefixClass => !string.IsNullOrEmpty(p.Literal)
            && p.PrefixLoopClass is { IsAsciiOnly: true }
            && p.PrefixLoopClass2 is null
            && !p.RequireTrailingAsciiNonWord,
        _ => false,
    };

    private static void EmitPrefilter(
        IrFunctionBuilder fn,
        Prefilter pre,
        BufferId bufText,
        ValI32 textLen,
        int minLen,
        LocalI32 locSearchPos,
        LocalI32 locCand,
        LocalI32 locFailAdv,
        IrLabel lblDone,
        DataId? prefilterLitId,
        DataId? prefilterCcBmpId,
        DataId? prefixLoopTableId)
    {
        switch (pre.Kind)
        {
            case PrefilterKind.None:
                fn.StoreLocal(locCand, fn.LoadLocal(locSearchPos));
                fn.StoreLocal(locFailAdv, fn.Add(fn.LoadLocal(locSearchPos), fn.ConstI32(1)));
                break;

            case PrefilterKind.StartAnchor:
                fn.BranchIfTrue(fn.Ne(fn.LoadLocal(locSearchPos), fn.ConstI32(0)), lblDone);
                fn.StoreLocal(locCand, fn.ConstI32(0));
                fn.StoreLocal(locFailAdv, fn.Add(textLen, fn.ConstI32(1)));
                break;

            case PrefilterKind.LeadingLiteral:
            {
                string lit = pre.Literal!;
                var found = fn.FindCharU16(bufText, fn.LoadLocal(locSearchPos), fn.ConstI32(lit[0]));
                fn.BranchIfTrue(fn.LtS(found, fn.ConstI32(0)), lblDone);
                fn.BranchIfTrue(fn.GtS(fn.Add(found, fn.ConstI32(minLen)), textLen), lblDone);
                fn.StoreLocal(locCand, found);
                fn.StoreLocal(locFailAdv, fn.Add(found, fn.ConstI32(1)));
                break;
            }

            case PrefilterKind.FixedDistanceLiteral:
            {
                // E.g. IsoDate: '-' at fixed offset 4 -> SSE2 FindCharU16(searchPos + 4, '-') - 4!
                string lit = pre.Literal!;
                int dist = pre.FixedOffset;
                var scanStart = fn.Add(fn.LoadLocal(locSearchPos), fn.ConstI32(dist));
                var found = fn.FindCharU16(bufText, scanStart, fn.ConstI32(lit[0]));
                fn.BranchIfTrue(fn.LtS(found, fn.ConstI32(0)), lblDone);
                var cand = fn.Sub(found, fn.ConstI32(dist));
                fn.BranchIfTrue(fn.GtS(fn.Add(cand, fn.ConstI32(minLen)), textLen), lblDone);
                fn.StoreLocal(locCand, cand);
                fn.StoreLocal(locFailAdv, fn.Add(cand, fn.ConstI32(1)));
                break;
            }

            case PrefilterKind.LookbehindLiteral:
            {
                // E.g. LookbehindPrice (?<=\$)\d+ -> SSE2 FindCharU16(max(0, searchPos - 1), '$') + 1!
                char ch = pre.Literal![0];
                var sp = fn.LoadLocal(locSearchPos);
                var scanFrom = fn.DeclareLocalI32();
                fn.IfElse(
                    fn.GtS(sp, fn.ConstI32(0)),
                    () => fn.StoreLocal(scanFrom, fn.Sub(sp, fn.ConstI32(1))),
                    () => fn.StoreLocal(scanFrom, fn.ConstI32(0)));
                var found = fn.FindCharU16(bufText, fn.LoadLocal(scanFrom), fn.ConstI32(ch));
                fn.BranchIfTrue(fn.LtS(found, fn.ConstI32(0)), lblDone);
                var cand = fn.Add(found, fn.ConstI32(1));
                fn.BranchIfTrue(fn.GtS(fn.Add(cand, fn.ConstI32(minLen)), textLen), lblDone);
                fn.StoreLocal(locCand, cand);
                fn.StoreLocal(locFailAdv, fn.Add(cand, fn.ConstI32(1)));
                break;
            }

            case PrefilterKind.LeadingCharClass:
            {
                var cc = pre.CharClass!;
                ValI32 found;
                if (cc.FastKind == SimdScanners.CharClassFastKind.SingleRange)
                    found = fn.FindCharRangeU16(bufText, fn.LoadLocal(locSearchPos), fn.ConstI32(cc.MinBmpChar), fn.ConstI32(cc.MaxBmpChar));
                else
                    found = fn.FindCharBitmapU16(bufText, fn.LoadLocal(locSearchPos), prefilterCcBmpId!.Value);
                fn.BranchIfTrue(fn.LtS(found, fn.ConstI32(0)), lblDone);
                fn.BranchIfTrue(fn.GtS(fn.Add(found, fn.ConstI32(minLen)), textLen), lblDone);
                fn.StoreLocal(locCand, found);
                fn.StoreLocal(locFailAdv, fn.Add(found, fn.ConstI32(1)));
                break;
            }

            case PrefilterKind.InnerLiteralWithPrefixClass:
            {
                // E.g. Email (@), Url (://), IPv4 (.) -> SSE2 find inner literal, then walk back over prefix class!
                string lit = pre.Literal!;
                int pMin = pre.PrefixLoopMin;
                int pMax = pre.PrefixLoopMax;
                var tblId = prefixLoopTableId!.Value;

                var locInnerScan = fn.DeclareLocalI32();
                fn.StoreLocal(locInnerScan, fn.Add(fn.LoadLocal(locSearchPos), fn.ConstI32(pMin)));

                var lblFindInner = fn.DefineLabel();
                var lblGotCand = fn.DefineLabel();
                fn.MarkLabel(lblFindInner);

                var hit = fn.FindCharU16(bufText, fn.LoadLocal(locInnerScan), fn.ConstI32(lit[0]));
                fn.BranchIfTrue(fn.LtS(hit, fn.ConstI32(0)), lblDone);

                if (lit.Length > 1)
                {
                    var lblLitMatched = fn.DefineLabel();
                    var lblLitMismatch = fn.DefineLabel();
                    if (lit.Length <= 8)
                    {
                        fn.BranchIfTrue(fn.GtS(fn.Add(hit, fn.ConstI32(lit.Length)), textLen), lblDone);
                        var litWin = fn.CheckBufWindow(bufText, fn.Shl(hit, fn.ConstI32(1)), lit.Length * 2);
                        EmitWindowLiteralCheck(fn, litWin, 0, lit, lblLitMismatch);
                        fn.Jump(lblLitMatched);
                    }
                    else
                    {
                        var litOk = fn.MatchBytes(bufText, fn.Shl(hit, fn.ConstI32(1)), prefilterLitId!.Value, fn.ConstI32(0), fn.ConstI32(lit.Length * 2));
                        fn.BranchIfTrue(litOk, lblLitMatched);
                    }
                    fn.MarkLabel(lblLitMismatch);
                    fn.StoreLocal(locInnerScan, fn.Add(hit, fn.ConstI32(1)));
                    fn.Jump(lblFindInner);
                    fn.MarkLabel(lblLitMatched);
                }

                // Walk backward while char matches prefix class (up to searchPos and pMax)
                var locBack = fn.DeclareLocalI32();
                fn.StoreLocal(locBack, hit);
                var locMinBackPos = fn.DeclareLocalI32();
                var sp = fn.LoadLocal(locSearchPos);
                if (pMax < int.MaxValue)
                {
                    var maxStart = fn.Sub(hit, fn.ConstI32(pMax));
                    fn.IfElse(
                        fn.GtS(maxStart, sp),
                        () => fn.StoreLocal(locMinBackPos, maxStart),
                        () => fn.StoreLocal(locMinBackPos, sp));
                }
                else
                {
                    fn.StoreLocal(locMinBackPos, sp);
                }

                var lblWalkBack = fn.DefineLabel();
                var lblWalkDone = fn.DefineLabel();
                fn.MarkLabel(lblWalkBack);
                var curB = fn.LoadLocal(locBack);
                fn.BranchIfTrue(fn.LeS(curB, fn.LoadLocal(locMinBackPos)), lblWalkDone);
                var prevC = fn.BufLoadU16(bufText, fn.Shl(fn.Sub(curB, fn.ConstI32(1)), fn.ConstI32(1)));
                fn.BranchIfTrue(fn.GeS(prevC, fn.ConstI32(128)), lblWalkDone);
                fn.BranchIfFalse(fn.DataLoadU8(tblId, prevC), lblWalkDone);
                fn.StoreLocal(locBack, fn.Sub(curB, fn.ConstI32(1)));
                fn.Jump(lblWalkBack);

                fn.MarkLabel(lblWalkDone);
                var backLen = fn.Sub(hit, fn.LoadLocal(locBack));
                fn.If(fn.LtS(backLen, fn.ConstI32(pMin)), () =>
                {
                    fn.StoreLocal(locInnerScan, fn.Add(hit, fn.ConstI32(1)));
                    fn.Jump(lblFindInner);
                });

                var finalCand = fn.LoadLocal(locBack);
                fn.BranchIfTrue(fn.GtS(fn.Add(finalCand, fn.ConstI32(minLen)), textLen), lblDone);
                fn.StoreLocal(locCand, finalCand);
                if (pre.SkipPastInnerLiteralOnFail)
                    fn.StoreLocal(locFailAdv, fn.Add(hit, fn.ConstI32(lit.Length)));
                else
                    fn.StoreLocal(locFailAdv, fn.Add(finalCand, fn.ConstI32(1)));
                fn.MarkLabel(lblGotCand);
                break;
            }
        }
    }

    /// <summary>
    /// Fuses a straight-line run of fixed-width match ops (MatchChar, MatchLiteral, MatchCharClass,
    /// fixed-count AtomicLoopCharClass, plus no-op capture ops) into ONE hoisted CheckBufWindow
    /// followed by zero-bounds-check WindowLoadU16 / WindowLoadI32 / WindowLoadI64 instructions.
    /// Returns the last fused bytecode index, or -1 if fewer than 2 fixed characters can be fused.
    /// </summary>
    private static int TryEmitFusedFixedRun(
        IrFunctionBuilder fn,
        BytecodeProgram program,
        int[] code,
        List<int> opOffsets,
        HashSet<int> jumpTargetIps,
        int startIdx,
        BufferId bufText,
        ValI32 textLen,
        LocalI32 locPos,
        IrLabel failLbl,
        Func<SimdScanners.CompiledCharClass, int, DataId> getCcTable)
    {
        int totalChars = 0;
        int matchOpCount = 0;
        int lastMatchIdx = -1;

        for (int k = startIdx; k < opOffsets.Count; k++)
        {
            int ip = opOffsets[k];
            if (k > startIdx && jumpTargetIps.Contains(ip))
                break;

            var op = (OpCode)code[ip];
            int stepChars;
            switch (op)
            {
                case OpCode.SetCaptureRegister:
                case OpCode.ResetCaptureRange:
                    continue;
                case OpCode.MatchChar:
                case OpCode.MatchCharClass:
                    stepChars = 1;
                    break;
                case OpCode.MatchLiteral:
                {
                    int litLen = program.Literals[code[ip + 1]].Length;
                    if (litLen is < 1 or > 8) goto doneScan;
                    stepChars = litLen;
                    break;
                }
                case OpCode.AtomicLoopCharClass:
                {
                    int min = code[ip + 2];
                    int max = code[ip + 3];
                    if (min != max || min is < 1 or > 8) goto doneScan;
                    stepChars = min;
                    break;
                }
                default:
                    goto doneScan;
            }

            if (totalChars + stepChars > 32)
                break;

            totalChars += stepChars;
            matchOpCount++;
            lastMatchIdx = k;
        }
        doneScan:

        if (totalChars < 2 || matchOpCount == 0)
            return -1;

        var p = fn.LoadLocal(locPos);
        fn.BranchIfTrue(fn.GtS(fn.Add(p, fn.ConstI32(totalChars)), textLen), failLbl);
        var win = fn.CheckBufWindow(bufText, fn.Shl(p, fn.ConstI32(1)), totalChars * 2);

        int charOff = 0;
        for (int k = startIdx; k <= lastMatchIdx; k++)
        {
            int ip = opOffsets[k];
            var op = (OpCode)code[ip++];
            switch (op)
            {
                case OpCode.SetCaptureRegister:
                case OpCode.ResetCaptureRange:
                    break;

                case OpCode.MatchChar:
                {
                    int ch = code[ip];
                    var c = fn.WindowLoadU16(win, charOff * 2);
                    fn.BranchIfTrue(fn.Ne(c, fn.ConstI32(ch)), failLbl);
                    charOff += 1;
                    break;
                }

                case OpCode.MatchLiteral:
                {
                    string lit = program.Literals[code[ip]];
                    EmitWindowLiteralCheck(fn, win, charOff * 2, lit, failLbl);
                    charOff += lit.Length;
                    break;
                }

                case OpCode.MatchCharClass:
                {
                    int ccIdx = code[ip];
                    var cc = program.CharClasses[ccIdx];
                    var c = fn.WindowLoadU16(win, charOff * 2);
                    EmitCharClassBranchIfNoMatch(fn, cc, ccIdx, c, failLbl, getCcTable);
                    charOff += 1;
                    break;
                }

                case OpCode.AtomicLoopCharClass:
                {
                    int ccIdx = code[ip];
                    int count = code[ip + 1];
                    var cc = program.CharClasses[ccIdx];
                    for (int m = 0; m < count; m++)
                    {
                        var c = fn.WindowLoadU16(win, (charOff + m) * 2);
                        EmitCharClassBranchIfNoMatch(fn, cc, ccIdx, c, failLbl, getCcTable);
                    }
                    charOff += count;
                    break;
                }
            }
        }

        fn.StoreLocal(locPos, fn.Add(p, fn.ConstI32(totalChars)));
        return lastMatchIdx;
    }

    private static void EmitWindowLiteralCheck(
        IrFunctionBuilder fn,
        ValWindow win,
        int baseByteOffset,
        string lit,
        IrLabel failLbl)
    {
        int pos = 0;
        while (pos + 4 <= lit.Length)
        {
            long packed = (long)lit[pos]
                | ((long)lit[pos + 1] << 16)
                | ((long)lit[pos + 2] << 32)
                | ((long)lit[pos + 3] << 48);
            var v64 = fn.WindowLoadI64(win, baseByteOffset + pos * 2);
            fn.BranchIfTrue(fn.Ne(v64, fn.ConstI64(packed)), failLbl);
            pos += 4;
        }
        while (pos + 2 <= lit.Length)
        {
            int packed = lit[pos] | (lit[pos + 1] << 16);
            var v32 = fn.WindowLoadI32(win, baseByteOffset + pos * 2);
            fn.BranchIfTrue(fn.Ne(v32, fn.ConstI32(packed)), failLbl);
            pos += 2;
        }
        if (pos < lit.Length)
        {
            var v16 = fn.WindowLoadU16(win, baseByteOffset + pos * 2);
            fn.BranchIfTrue(fn.Ne(v16, fn.ConstI32(lit[pos])), failLbl);
        }
    }

    private static void EmitSetAsciiWordFlag(IrFunctionBuilder fn, ValI32 ch, LocalI32 dstFlag)
    {
        // ASCII word char: [0-9] | [A-Za-z] | '_' (pure branchless/fast ALU, zero DataLoadU8 bounds check!)
        var lblIsWord = fn.DefineLabel();
        var lblDone = fn.DefineLabel();
        fn.BranchIfTrue(fn.LtU(fn.Sub(fn.Or(ch, fn.ConstI32(32)), fn.ConstI32('a')), fn.ConstI32(26)), lblIsWord);
        fn.BranchIfTrue(fn.LtU(fn.Sub(ch, fn.ConstI32('0')), fn.ConstI32(10)), lblIsWord);
        fn.BranchIfTrue(fn.Eq(ch, fn.ConstI32('_')), lblIsWord);
        fn.Jump(lblDone);
        fn.MarkLabel(lblIsWord);
        fn.StoreLocal(dstFlag, fn.ConstI32(1));
        fn.MarkLabel(lblDone);
    }

    private static void EmitCharClassBranchIfNoMatch(
        IrFunctionBuilder fn,
        SimdScanners.CompiledCharClass cc,
        int ccIdx,
        ValI32 ch,
        IrLabel failLbl,
        Func<SimdScanners.CompiledCharClass, int, DataId> getCcTable)
    {
        if (cc.FastKind == SimdScanners.CharClassFastKind.Any)
            return;

        if (cc.FastKind == SimdScanners.CharClassFastKind.SingleChar)
        {
            fn.BranchIfTrue(fn.Ne(ch, fn.ConstI32(cc.C0)), failLbl);
            return;
        }

        if (cc.FastKind == SimdScanners.CharClassFastKind.SingleRange)
        {
            fn.BranchIfTrue(fn.GtU(fn.Sub(ch, fn.ConstI32(cc.MinBmpChar)), fn.ConstI32(cc.MaxBmpChar - cc.MinBmpChar)), failLbl);
            return;
        }

        if (cc.FastKind == SimdScanners.CharClassFastKind.NegatedSingleChar)
        {
            fn.BranchIfTrue(fn.Eq(ch, fn.ConstI32(cc.C0)), failLbl);
            return;
        }

        if (cc.IsAsciiOnly)
        {
            fn.BranchIfTrue(fn.GeS(ch, fn.ConstI32(128)), failLbl);
            var tbl = getCcTable(cc, ccIdx);
            fn.BranchIfFalse(fn.DataLoadU8(tbl, ch), failLbl);
            return;
        }

        // Negated BMP class: ASCII uses 128-byte table; non-ASCII checks ComplementRanges
        var lblNonAscii = fn.DefineLabel();
        var lblOk = fn.DefineLabel();
        fn.BranchIfTrue(fn.GeS(ch, fn.ConstI32(128)), lblNonAscii);
        var tbl2 = getCcTable(cc, ccIdx);
        fn.BranchIfFalse(fn.DataLoadU8(tbl2, ch), failLbl);
        fn.Jump(lblOk);

        fn.MarkLabel(lblNonAscii);
        if (cc.ComplementRanges is { Length: > 0 } comps)
        {
            foreach (var r in comps)
            {
                if (r.End < 128) continue;
                if (r.Start == r.End)
                    fn.BranchIfTrue(fn.Eq(ch, fn.ConstI32(r.Start)), failLbl);
                else
                    fn.BranchIfTrue(fn.LtU(fn.Sub(ch, fn.ConstI32(r.Start)), fn.ConstI32(r.End - r.Start + 1)), failLbl);
            }
        }
        fn.MarkLabel(lblOk);
    }

    private static void EmitSkipCharClassRun(
        IrFunctionBuilder fn,
        SimdScanners.CompiledCharClass cc,
        int ccIdx,
        BufferId bufText,
        ValI32 textLen,
        LocalI32 locPos,
        int min,
        int max,
        IrLabel failLbl,
        Func<SimdScanners.CompiledCharClass, int, DataId> getCcBitmap,
        Func<SimdScanners.CompiledCharClass, int, DataId> getCcTable)
    {
        // Fast path: fixed small count (e.g. \d{4}, \d{2} -> ONE hoisted CheckBufWindow + unrolled WindowLoadU16!)
        if (min == max && min is > 0 and <= 8 && cc.FastKind == SimdScanners.CharClassFastKind.SingleRange)
        {
            var p = fn.LoadLocal(locPos);
            fn.BranchIfTrue(fn.GtS(fn.Add(p, fn.ConstI32(min)), textLen), failLbl);
            var win = fn.CheckBufWindow(bufText, fn.Shl(p, fn.ConstI32(1)), min * 2);
            int lo = cc.MinBmpChar;
            int width = cc.MaxBmpChar - lo;
            for (int k = 0; k < min; k++)
            {
                var c = fn.WindowLoadU16(win, k * 2);
                fn.BranchIfTrue(fn.GtU(fn.Sub(c, fn.ConstI32(lo)), fn.ConstI32(width)), failLbl);
            }
            fn.StoreLocal(locPos, fn.Add(p, fn.ConstI32(min)));
            return;
        }

        var startP = fn.LoadLocal(locPos);
        var locStart = fn.DeclareLocalI32();
        fn.StoreLocal(locStart, startP);

        if (min > 0)
            fn.BranchIfTrue(fn.GtS(fn.Add(startP, fn.ConstI32(min)), textLen), failLbl);

        if (max == int.MaxValue && cc.FastKind == SimdScanners.CharClassFastKind.SingleRange)
        {
            // Native AVX2/SSE2 SkipCharRangeU16!
            var endP = fn.SkipCharRangeU16(bufText, startP, fn.ConstI32(cc.MinBmpChar), fn.ConstI32(cc.MaxBmpChar));
            if (min > 0)
                fn.BranchIfTrue(fn.LtS(fn.Sub(endP, fn.LoadLocal(locStart)), fn.ConstI32(min)), failLbl);
            fn.StoreLocal(locPos, endP);
            return;
        }

        if (max == int.MaxValue && cc.IsAsciiOnly)
        {
            // Native AVX2 VPSHUFB + hardware BT SkipCharBitmapU16!
            var bmpId = getCcBitmap(cc, ccIdx);
            var endP = fn.SkipCharBitmapU16(bufText, startP, bmpId);
            if (min > 0)
                fn.BranchIfTrue(fn.LtS(fn.Sub(endP, fn.LoadLocal(locStart)), fn.ConstI32(min)), failLbl);
            fn.StoreLocal(locPos, endP);
            return;
        }

        // General tight native loop (bounded max or negated ASCII class)
        var locLimit = fn.DeclareLocalI32();
        if (max < int.MaxValue)
        {
            var maxEnd = fn.Add(startP, fn.ConstI32(max));
            fn.IfElse(
                fn.LtS(maxEnd, textLen),
                () => fn.StoreLocal(locLimit, maxEnd),
                () => fn.StoreLocal(locLimit, textLen));
        }
        else
        {
            fn.StoreLocal(locLimit, textLen);
        }

        var lblLoop = fn.DefineLabel();
        var lblDone = fn.DefineLabel();
        fn.MarkLabel(lblLoop);
        var cur = fn.LoadLocal(locPos);
        fn.BranchIfTrue(fn.GeS(cur, fn.LoadLocal(locLimit)), lblDone);
        var ch = fn.BufLoadU16(bufText, fn.Shl(cur, fn.ConstI32(1)));
        EmitCharClassBranchIfNoMatch(fn, cc, ccIdx, ch, lblDone, getCcTable);
        fn.StoreLocal(locPos, fn.Add(cur, fn.ConstI32(1)));
        fn.Jump(lblLoop);

        fn.MarkLabel(lblDone);
        if (min > 0)
            fn.BranchIfTrue(fn.LtS(fn.Sub(fn.LoadLocal(locPos), fn.LoadLocal(locStart)), fn.ConstI32(min)), failLbl);
    }

    private static byte[] BuildWordLookupTable()
    {
        var tbl = new byte[128];
        for (int c = '0'; c <= '9'; c++) tbl[c] = 1;
        for (int c = 'A'; c <= 'Z'; c++) tbl[c] = 1;
        for (int c = 'a'; c <= 'z'; c++) tbl[c] = 1;
        tbl['_'] = 1;
        return tbl;
    }
}
