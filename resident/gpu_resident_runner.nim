## gpu_resident_runner — Host Nim 2.4+ puro para a suite GPU-Residente CUDA.
## Zero dependencias externas (somente stdlib).
##
## Build:
##   nim c -d:release --mm:orc -o:gpu_resident_runner resident/gpu_resident_runner.nim

import std/[dynlib, json, math, os, strformat, strutils, times]

const
  MegaDim = 512
  MegaHidden = 1024
  MegaVocab = 1024
  MegaLayers = 4

  ModeFp32 = 0
  ModeQ8_0 = 1
  ModeI2_S = 2
  ModeI2_S_Dp4a = 3

  Q8BlockSize = 32
  Q8BlockBytes = 34

  SupVectorDim = 64
  SupNumDocs = 256
  SupI2sLen = 256
  SupJournalLen = 32

  CmdI2sDot = 1
  CmdVectorSearch = 2
  CmdEmitDecision = 3
  CmdHalt = 4

  TolLInfFp32 = 1e-4
  TolLInfQuant = 1e-4
  TolCosMin = 0.999
  DefaultLib = "./libgpu_resident.so"

type
  GpuDeviceInfo {.bycopy.} = object
    name: array[64, char]
    ccMajor: cint
    ccMinor: cint
    smCount: cint
    pad0: cint
    vramBytes: uint64
    sharedMemPerBlock: cint
    cooperativeLaunchSupported: cint
    barrierMaxBlocksPerSm: cint
    megaMaxBlocksPerSm: cint
    lastCudaError: cint
    pad1: cint

  BarrierBenchResult {.bycopy.} = object
    ok: cint
    numBlocks: cint
    blockSize: cint
    numBarriers: cint
    repeats: cint
    verifiedPasses: cint
    verifiedBlocks: cint
    lastCudaError: cint
    avgUsPerBarrier: cdouble
    p99UsPerBarrier: cdouble
    maxUsPerBarrier: cdouble
    minUsPerBarrier: cdouble
    totalGpuMs: cdouble

  MegaRunResult {.bycopy.} = object
    ok: cint
    mode: cint
    steps: cint
    numBlocks: cint
    blockSize: cint
    launchCount: cint
    nanOrInfCount: cint
    lastCudaError: cint
    gpuMs: cdouble
    tokPerSec: cdouble

  BitwidthEntry {.bycopy.} = object
    ok: cint
    format: cint
    rows: cint
    cols: cint
    numBuffers: cint
    repeats: cint
    bytesPerBuffer: uint64
    poolBytes: uint64
    avgUs: cdouble
    p99Us: cdouble
    maxUs: cdouble
    gbPerS: cdouble
    gwPerS: cdouble
    cosineVsFp32: cdouble
    lastCudaError: cint
    nanOrInfCount: cint

  SupervisorResult {.bycopy.} = object
    ok: cint
    totalCommandsExec: cint
    i2sDone: cint
    vecSearchesDone: cint
    decisionsDone: cint
    haltedCleanly: cint
    cyclesUsed: cint
    launchCount: cint
    gpuMs: cdouble
    journal: array[SupJournalLen, cfloat]
    lastCudaError: cint
    pad0: cint

  ProbeFn = proc(outInfo: ptr GpuDeviceInfo): cint {.cdecl.}
  BarrierFn = proc(numBarriers, repeats: cint, outRes: ptr BarrierBenchResult): cint {.cdecl.}
  MegaFn = proc(
    mode, steps, startToken: cint,
    embd, rmsW, outNormW: ptr cfloat,
    wGate, wUp, wDown, wLm: pointer,
    tensorScales: ptr cfloat,
    outTokens: ptr cint,
    outLastLogits: ptr cfloat,
    outRes: ptr MegaRunResult
  ): cint {.cdecl.}
  BitwidthFn = proc(repeats: cint, outEntries: ptr BitwidthEntry): cint {.cdecl.}
  SupervisorFn = proc(
    queryVec, docEmbeddings: ptr cfloat,
    i2sWeights: ptr uint32,
    activationX: ptr cfloat,
    cmdTypes: ptr cint,
    cmdParam0, cmdParam1: ptr cfloat,
    numCmds: cint,
    outRes: ptr SupervisorResult
  ): cint {.cdecl.}

  RunnerConfig = object
    libPath: string
    steps: int
    barriers: int
    repeats: int
    bwRepeats: int
    outPath: string
    selfTestCpu: bool

  ParityStats = object
    tokenParityExact: int
    totalSteps: int
    top1Match: bool
    maxAbsDiff: float64
    mae: float64
    cosineSim: float64
    nanOrInf: int
    passed: bool

  MegaBuffers = object
    embd: seq[float32]
    rmsW: seq[float32]
    outNormW: seq[float32]
    scales: seq[float32]
    gateF32: seq[float32]
    upF32: seq[float32]
    downF32: seq[float32]
    lmF32: seq[float32]
    gateQ8: seq[uint8]
    upQ8: seq[uint8]
    downQ8: seq[uint8]
    lmQ8: seq[uint8]
    gateI2: seq[uint32]
    upI2: seq[uint32]
    downI2: seq[uint32]
    lmI2: seq[uint32]

proc fail(msg: string, code = 1) {.noreturn.} =
  stderr.writeLine("[resident_runner] erro: " & msg)
  quit(code)

proc parseCli(): RunnerConfig =
  result = RunnerConfig(
    libPath: DefaultLib,
    steps: 32,
    barriers: 1000,
    repeats: 20,
    bwRepeats: 10,
    outPath: "metrics_resident.json",
    selfTestCpu: false
  )
  let args = commandLineParams()
  var i = 0
  while i < args.len:
    let tok = args[i]
    inc i
    if tok == "--self-test-cpu":
      result.selfTestCpu = true
    elif tok.startsWith("--"):
      let body = tok[2 .. ^1]
      let eq = body.find('=')
      var k, v: string
      if eq >= 0:
        k = body[0 ..< eq].toLowerAscii()
        v = body[eq + 1 .. ^1]
      else:
        k = body.toLowerAscii()
        if i >= args.len:
          fail(&"opcao --{k} requer valor")
        v = args[i]
        inc i
      case k
      of "lib": result.libPath = v
      of "steps": result.steps = max(1, parseInt(v))
      of "barriers": result.barriers = max(1, parseInt(v))
      of "repeats": result.repeats = max(1, parseInt(v))
      of "bw-repeats": result.bwRepeats = max(1, parseInt(v))
      of "out": result.outPath = v
      else: fail(&"opcao desconhecida: --{k}")
    else:
      fail(&"argumento inesperado: {tok}")

proc nextRng(state: var uint64): uint64 {.inline.} =
  var x = state
  x = x xor (x shr 12)
  x = x xor (x shl 25)
  x = x xor (x shr 27)
  state = x
  x * 2685821657736338717'u64

proc randFloat(state: var uint64, scale: float32): float32 {.inline.} =
  let u = (nextRng(state) and 0xFFFF'u64).float32 / 32768.0f - 1.0f
  u * scale

proc halfBitsToFloat(h: uint16): float32 =
  let sign = (h.uint32 and 0x8000'u32) shl 16
  var exp = (h.uint32 and 0x7C00'u32) shr 10
  var mant = h.uint32 and 0x03FF'u32
  var outBits: uint32 = 0'u32
  if exp == 0'u32:
    if mant == 0'u32:
      outBits = sign
    else:
      while (mant and 0x0400'u32) == 0'u32:
        mant = mant shl 1
        dec exp
      inc exp
      mant = mant and (not 0x0400'u32)
      outBits = sign or ((exp + (127'u32 - 15'u32)) shl 23) or (mant shl 13)
  elif exp == 31'u32:
    outBits = sign or 0x7F800000'u32 or (mant shl 13)
  else:
    outBits = sign or ((exp + (127'u32 - 15'u32)) shl 23) or (mant shl 13)
  cast[float32](outBits)

proc floatToHalfBits(f: float32): uint16 =
  let x = cast[uint32](f)
  let sign = (x shr 16) and 0x8000'u32
  var exp = ((x shr 23) and 0xFF'u32).int32 - 127 + 15
  var mant = x and 0x007FFFFF'u32
  if exp <= 0:
    if exp < -10:
      return sign.uint16
    mant = mant or 0x00800000'u32
    let shift = (14 - exp).int
    var halfM = mant shr shift
    let rem = mant and ((1'u32 shl shift) - 1'u32)
    let mid = 1'u32 shl (shift - 1)
    if rem > mid or (rem == mid and (halfM and 1'u32) != 0'u32):
      inc halfM
    return (sign or halfM).uint16
  elif exp >= 31:
    return (sign or 0x7C00'u32).uint16
  var halfM = mant shr 13
  let rem = mant and 0x1FFF'u32
  if rem > 0x1000'u32 or (rem == 0x1000'u32 and (halfM and 1'u32) != 0'u32):
    inc halfM
    if halfM == 0x0400'u32:
      halfM = 0'u32
      inc exp
      if exp >= 31:
        return (sign or 0x7C00'u32).uint16
  (sign or (exp.uint32 shl 10) or halfM).uint16

proc quantizeQ8(src: openArray[float32], rows, cols: int): seq[uint8] =
  let nBlocksPerRow = cols div Q8BlockSize
  result = newSeq[uint8](rows * nBlocksPerRow * Q8BlockBytes)
  for r in 0 ..< rows:
    let srcRow = r * cols
    let dstRow = r * nBlocksPerRow * Q8BlockBytes
    for b in 0 ..< nBlocksPerRow:
      let sOff = srcRow + b * Q8BlockSize
      var amax: float32 = 0.0f
      for j in 0 ..< Q8BlockSize:
        let av = abs(src[sOff + j])
        if av > amax: amax = av
      let d = if amax > 0.0f: amax / 127.0f else: 0.0f
      let dBits = floatToHalfBits(d)
      let dEff = halfBitsToFloat(dBits)
      let invD = if dEff > 0.0f: 1.0f / dEff else: 0.0f
      let dOff = dstRow + b * Q8BlockBytes
      result[dOff] = (dBits and 0xFF'u16).uint8
      result[dOff + 1] = (dBits shr 8).uint8
      for j in 0 ..< Q8BlockSize:
        var q = round(src[sOff + j] * invD).int
        if q > 127: q = 127
        if q < -127: q = -127
        result[dOff + 2 + j] = cast[uint8](q.int8)

proc quantizeI2s(src: openArray[float32], threshold: float32): seq[uint32] =
  let nUints = src.len div 16
  result = newSeq[uint32](nUints)
  for i in 0 ..< src.len:
    let v = src[i]
    let code = if v > threshold: 1'u32 elif v < -threshold: 2'u32 else: 0'u32
    result[i shr 4] = result[i shr 4] or (code shl ((i and 15) * 2))

proc buildMegaBuffers(): MegaBuffers =
  var rng = 0xC0FFEE2026'u64
  result.embd = newSeq[float32](MegaVocab * MegaDim)
  for i in 0 ..< result.embd.len:
    result.embd[i] = randFloat(rng, 0.25f)

  result.rmsW = newSeq[float32](MegaLayers * MegaDim)
  for i in 0 ..< result.rmsW.len:
    result.rmsW[i] = 0.9f + randFloat(rng, 0.1f)

  result.outNormW = newSeq[float32](MegaDim)
  for i in 0 ..< result.outNormW.len:
    result.outNormW[i] = 0.9f + randFloat(rng, 0.1f)

  result.scales = newSeq[float32](MegaLayers * 3 + 1)
  for i in 0 ..< result.scales.len:
    result.scales[i] = 0.04f

  let gateTotal = MegaLayers * MegaHidden * MegaDim
  let downTotal = MegaLayers * MegaDim * MegaHidden
  let lmTotal = MegaVocab * MegaDim

  result.gateF32 = newSeq[float32](gateTotal)
  result.upF32 = newSeq[float32](gateTotal)
  result.downF32 = newSeq[float32](downTotal)
  result.lmF32 = newSeq[float32](lmTotal)

  for i in 0 ..< gateTotal:
    result.gateF32[i] = randFloat(rng, 0.08f)
    result.upF32[i] = randFloat(rng, 0.08f)
  for i in 0 ..< downTotal:
    result.downF32[i] = randFloat(rng, 0.06f)
  for i in 0 ..< lmTotal:
    result.lmF32[i] = randFloat(rng, 0.08f)

  result.gateQ8 = quantizeQ8(result.gateF32, MegaLayers * MegaHidden, MegaDim)
  result.upQ8 = quantizeQ8(result.upF32, MegaLayers * MegaHidden, MegaDim)
  result.downQ8 = quantizeQ8(result.downF32, MegaLayers * MegaDim, MegaHidden)
  result.lmQ8 = quantizeQ8(result.lmF32, MegaVocab, MegaDim)

  result.gateI2 = quantizeI2s(result.gateF32, 0.025f)
  result.upI2 = quantizeI2s(result.upF32, 0.025f)
  result.downI2 = quantizeI2s(result.downF32, 0.020f)
  result.lmI2 = quantizeI2s(result.lmF32, 0.025f)

proc dotRowFp64(
  mode: int,
  wF32: openArray[float32],
  wQ8: openArray[uint8],
  wI2: openArray[uint32],
  rowIdx, cols: int,
  scale: float64,
  x: openArray[float64]
): float64 =
  var acc = 0.0
  if mode == ModeFp32:
    let off = rowIdx * cols
    for c in 0 ..< cols:
      acc += wF32[off + c].float64 * x[c]
    return acc
  elif mode == ModeQ8_0:
    let rowBytes = (cols div Q8BlockSize) * Q8BlockBytes
    let rOff = rowIdx * rowBytes
    for b in 0 ..< (cols div Q8BlockSize):
      let bOff = rOff + b * Q8BlockBytes
      let dBits = wQ8[bOff].uint16 or (wQ8[bOff + 1].uint16 shl 8)
      let d = halfBitsToFloat(dBits).float64
      let xBase = b * Q8BlockSize
      var bAcc = 0.0
      for j in 0 ..< Q8BlockSize:
        let q = cast[int8](wQ8[bOff + 2 + j]).float64
        bAcc += q * x[xBase + j]
      acc += d * bAcc
    return acc
  else:
    let rowUints = cols div 16
    let rOff = rowIdx * rowUints
    for u in 0 ..< rowUints:
      let p = wI2[rOff + u]
      let xBase = u * 16
      for j in 0 ..< 16:
        let code = (p shr (j * 2)) and 3'u32
        let w = if code == 1'u32: 1.0 elif code == 2'u32: -1.0 else: 0.0
        acc += w * x[xBase + j]
    return acc * scale

proc quantI8SymRound(v: float64): int8 {.inline.} =
  let r = if v >= 0.0: floor(v + 0.5) else: ceil(v - 0.5)
  var q = r.int
  if q > 127: q = 127
  if q < -127: q = -127
  q.int8

proc unpack4TritsI8x4Nim(b: uint32): uint32 {.inline.} =
  let pos = ((b and 0x55'u32) * 0x00041041'u32) and 0x01010101'u32
  let neg = (((b shr 1) and 0x55'u32) * 0x00041041'u32) and 0x01010101'u32
  let cleanPos = pos and (not neg)
  let cleanNeg = neg and (not pos)
  cleanPos or (cleanNeg * 0xFF'u32)

proc quantizeVecI8(src: openArray[float64], dst: var seq[int8]): float64 =
  var amax = 0.0
  for v in src:
    let av = abs(v)
    if av > amax: amax = av
  let scale = if amax > 0.0: (amax.float32 / 127.0f).float64 else: 0.0
  let invS = if scale > 0.0: (1.0f / scale.float32).float64 else: 0.0
  for i in 0 ..< src.len:
    let vf = src[i].float32 * invS.float32
    dst[i] = quantI8SymRound(vf.float64)
  scale

proc dotRowI2sDp4aOracle(
  wI2: openArray[uint32],
  rowIdx, cols: int,
  wScale: float64,
  xQ8: openArray[int8],
  xScale: float64
): float64 =
  let rowUints = cols div 16
  let rOff = rowIdx * rowUints
  var acc: int64 = 0
  for u in 0 ..< rowUints:
    let p = wI2[rOff + u]
    let xBase = u * 16
    for j in 0 ..< 16:
      let code = (p shr (j * 2)) and 3'u32
      let w = if code == 1'u32: 1'i64 elif code == 2'u32: -1'i64 else: 0'i64
      acc += w * xQ8[xBase + j].int64
  acc.float64 * (wScale.float32 * xScale.float32).float64

proc runOracleMegakernelFp64(
  mb: MegaBuffers,
  mode, steps, startToken: int
): tuple[tokens: seq[int], lastLogits: seq[float64]] =
  result.tokens = newSeq[int](steps)
  result.lastLogits = newSeq[float64](MegaVocab)
  var x = newSeq[float64](MegaDim)
  var xNorm = newSeq[float64](MegaDim)
  var h = newSeq[float64](MegaHidden)
  var xQ8Dim = newSeq[int8](MegaDim)
  var xQ8Hid = newSeq[int8](MegaHidden)
  var curTok = startToken

  for s in 0 ..< steps:
    if curTok < 0 or curTok >= MegaVocab: curTok = 0
    let eOff = curTok * MegaDim
    for i in 0 ..< MegaDim:
      x[i] = mb.embd[eOff + i].float64

    for l in 0 ..< MegaLayers:
      var ss = 0.0
      for i in 0 ..< MegaDim:
        ss += x[i] * x[i]
      let invRms = 1.0 / sqrt(ss / MegaDim.float64 + 1e-5)
      let rwOff = l * MegaDim
      for i in 0 ..< MegaDim:
        xNorm[i] = x[i] * invRms * mb.rmsW[rwOff + i].float64

      var xqScale = 0.0
      if mode == ModeI2_S_Dp4a:
        xqScale = quantizeVecI8(xNorm, xQ8Dim)

      let gateRowBase = l * MegaHidden
      let scG = mb.scales[l * 3 + 0].float64
      let scU = mb.scales[l * 3 + 1].float64
      for r in 0 ..< MegaHidden:
        let g = if mode == ModeI2_S_Dp4a:
                  dotRowI2sDp4aOracle(mb.gateI2, gateRowBase + r, MegaDim, scG, xQ8Dim, xqScale)
                else:
                  dotRowFp64(mode, mb.gateF32, mb.gateQ8, mb.gateI2, gateRowBase + r, MegaDim, scG, xNorm)
        let u = if mode == ModeI2_S_Dp4a:
                  dotRowI2sDp4aOracle(mb.upI2, gateRowBase + r, MegaDim, scU, xQ8Dim, xqScale)
                else:
                  dotRowFp64(mode, mb.upF32, mb.upQ8, mb.upI2, gateRowBase + r, MegaDim, scU, xNorm)
        let silu = g / (1.0 + exp(-g))
        h[r] = silu * u

      if mode == ModeI2_S_Dp4a:
        xqScale = quantizeVecI8(h, xQ8Hid)

      let downRowBase = l * MegaDim
      let scD = mb.scales[l * 3 + 2].float64
      for r in 0 ..< MegaDim:
        let d = if mode == ModeI2_S_Dp4a:
                  dotRowI2sDp4aOracle(mb.downI2, downRowBase + r, MegaHidden, scD, xQ8Hid, xqScale)
                else:
                  dotRowFp64(mode, mb.downF32, mb.downQ8, mb.downI2, downRowBase + r, MegaHidden, scD, h)
        x[r] += d

    var ss = 0.0
    for i in 0 ..< MegaDim:
      ss += x[i] * x[i]
    let finalInvRms = 1.0 / sqrt(ss / MegaDim.float64 + 1e-5)
    for i in 0 ..< MegaDim:
      xNorm[i] = x[i] * finalInvRms * mb.outNormW[i].float64

    var lmXqScale = 0.0
    if mode == ModeI2_S_Dp4a:
      lmXqScale = quantizeVecI8(xNorm, xQ8Dim)

    let scLm = mb.scales[MegaLayers * 3].float64
    var bestVal = -1e300
    var bestIdx = 0
    for v in 0 ..< MegaVocab:
      let lv = if mode == ModeI2_S_Dp4a:
                 dotRowI2sDp4aOracle(mb.lmI2, v, MegaDim, scLm, xQ8Dim, lmXqScale)
               else:
                 dotRowFp64(mode, mb.lmF32, mb.lmQ8, mb.lmI2, v, MegaDim, scLm, xNorm)
      result.lastLogits[v] = lv
      if lv > bestVal or (lv == bestVal and v < bestIdx):
        bestVal = lv
        bestIdx = v
    result.tokens[s] = bestIdx
    curTok = bestIdx

proc compareParity(
  gpuTokens: openArray[int32],
  gpuLogits: openArray[float32],
  refTokens: openArray[int],
  refLogits: openArray[float64]
): ParityStats =
  result.totalSteps = refTokens.len
  for i in 0 ..< refTokens.len:
    if gpuTokens[i].int == refTokens[i]:
      inc result.tokenParityExact

  var gpuBestIdx = 0
  var gpuBestVal = -1e300
  var refBestIdx = 0
  var refBestVal = -1e300
  var dot = 0.0
  var ng = 0.0
  var nr = 0.0
  var sumAbs = 0.0
  var maxDiff = 0.0

  for i in 0 ..< refLogits.len:
    let gv = gpuLogits[i].float64
    let rv = refLogits[i]
    if gv.isNaN or classify(gv) in {fcInf, fcNegInf}:
      inc result.nanOrInf
      continue
    if gv > gpuBestVal or (gv == gpuBestVal and i < gpuBestIdx):
      gpuBestVal = gv; gpuBestIdx = i
    if rv > refBestVal or (rv == refBestVal and i < refBestIdx):
      refBestVal = rv; refBestIdx = i
    let diff = abs(gv - rv)
    sumAbs += diff
    if diff > maxDiff: maxDiff = diff
    dot += gv * rv
    ng += gv * gv
    nr += rv * rv

  result.top1Match = (gpuBestIdx == refBestIdx)
  result.maxAbsDiff = maxDiff
  result.mae = sumAbs / refLogits.len.float64
  let denom = sqrt(ng) * sqrt(nr)
  result.cosineSim = if denom > 1e-12: dot / denom else: 0.0
  result.passed = (
    result.nanOrInf == 0 and
    result.tokenParityExact == result.totalSteps and
    result.top1Match and
    result.maxAbsDiff <= TolLInfQuant and
    result.cosineSim >= TolCosMin
  )

proc buildSupervisorInputs(): tuple[
  query: seq[float32],
  docs: seq[float32],
  i2sWeights: seq[uint32],
  actX: seq[float32],
  cmdTypes: seq[cint],
  p0: seq[float32],
  p1: seq[float32],
  expectedJournal: seq[float64]
] =
  var rng = 0x51A7F00D'u64
  result.query = newSeq[float32](SupVectorDim)
  for i in 0 ..< SupVectorDim: result.query[i] = randFloat(rng, 1.0f)

  result.docs = newSeq[float32](SupNumDocs * SupVectorDim)
  for i in 0 ..< result.docs.len: result.docs[i] = randFloat(rng, 1.0f)
  # Planta um documento alvo muito proximo da query para desempate estavel
  for i in 0 ..< SupVectorDim:
    result.docs[73 * SupVectorDim + i] = result.query[i] * 0.98f + 0.01f

  var i2sF = newSeq[float32](SupI2sLen)
  for i in 0 ..< SupI2sLen: i2sF[i] = randFloat(rng, 1.0f)
  result.i2sWeights = quantizeI2s(i2sF, 0.30f)

  result.actX = newSeq[float32](SupI2sLen)
  for i in 0 ..< SupI2sLen: result.actX[i] = randFloat(rng, 1.0f)

  result.cmdTypes = @[
    CmdI2sDot.cint, CmdVectorSearch.cint, CmdEmitDecision.cint, CmdI2sDot.cint,
    CmdVectorSearch.cint, CmdEmitDecision.cint, CmdI2sDot.cint, CmdEmitDecision.cint,
    CmdVectorSearch.cint, CmdI2sDot.cint, CmdEmitDecision.cint, CmdI2sDot.cint,
    CmdVectorSearch.cint, CmdEmitDecision.cint, CmdI2sDot.cint, CmdHalt.cint
  ]
  result.p0 = @[
    0.25f, 0.0f, 1.5f, 0.50f,
    0.0f, -2.0f, 0.125f, 3.0f,
    0.0f, 0.75f, 4.2f, 0.10f,
    0.0f, -0.5f, 0.33f, 0.0f
  ]
  result.p1 = @[
    0.0f, 0.0f, 0.25f, 0.0f,
    0.0f, 1.0f, 0.0f, -0.5f,
    0.0f, 0.0f, 0.8f, 0.0f,
    0.0f, 2.0f, 0.0f, 0.0f
  ]

  # Oraculo CPU FP64 para o journal
  var bestSim = -1e300
  for d in 0 ..< SupNumDocs:
    var dot = 0.0; var nq = 0.0; var nd = 0.0
    let off = d * SupVectorDim
    for i in 0 ..< SupVectorDim:
      let q = result.query[i].float64
      let v = result.docs[off + i].float64
      dot += q * v; nq += q * q; nd += v * v
    let denom = sqrt(nq) * sqrt(nd)
    let sim = if denom > 1e-6: dot / denom else: 0.0
    if sim > bestSim: bestSim = sim

  var i2sRawDot = 0.0
  for u in 0 ..< (SupI2sLen div 16):
    let p = result.i2sWeights[u]
    let base = u * 16
    for j in 0 ..< 16:
      let code = (p shr (j * 2)) and 3'u32
      let w = if code == 1'u32: 1.0 elif code == 2'u32: -1.0 else: 0.0
      i2sRawDot += w * result.actX[base + j].float64

  result.expectedJournal = newSeq[float64](result.cmdTypes.len)
  for i in 0 ..< result.cmdTypes.len:
    case result.cmdTypes[i].int
    of CmdI2sDot: result.expectedJournal[i] = i2sRawDot * result.p0[i].float64
    of CmdVectorSearch: result.expectedJournal[i] = bestSim
    of CmdEmitDecision: result.expectedJournal[i] = result.p0[i].float64 * 0.5 + result.p1[i].float64
    of CmdHalt: result.expectedJournal[i] = 1.0
    else: result.expectedJournal[i] = 0.0

proc modeName(m: int): string =
  case m
  of ModeFp32: "FP32"
  of ModeQ8_0: "Q8_0"
  of ModeI2_S: "I2_S"
  of ModeI2_S_Dp4a: "I2_S_DP4A"
  else: "UNKNOWN"

proc bwFormatName(f: int): string =
  case f
  of 0: "FP32"
  of 1: "FP16"
  of 2: "Q8_0"
  of 3: "I2_S"
  of 4: "I2_S_DP4A"
  of 5: "Q8_0_DP4A"
  else: "UNKNOWN"

proc cNameToString(a: array[64, char]): string =
  result = ""
  for ch in a:
    if ch == '\0': break
    result.add ch

proc writeJson(path: string, node: JsonNode) =
  let p = parentDir(path)
  if p.len > 0: createDir(p)
  writeFile(path, node.pretty() & "\n")

proc runSelfTestCpu(cfg: RunnerConfig) =
  let t0 = epochTime()
  # Roundtrip IEEE fp16 em amostra representativa
  for v in [0.0f, 1.0f, -1.0f, 0.5f, 0.03125f, 0.125f, -3.5f]:
    let rt = halfBitsToFloat(floatToHalfBits(v))
    if abs(rt - v) > 1e-3:
      fail(&"roundtrip fp16 falhou para {v}: {rt}")

  # Verificacao exaustiva dos 256 valores de byte do unpack_4trits_i8x4
  for b in 0 .. 255:
    let packed = unpack4TritsI8x4Nim(b.uint32)
    for k in 0 ..< 4:
      let code = (b shr (k * 2)) and 3
      let expected = (if code == 1: 1 elif code == 2: -1 else: 0).int8
      let got = cast[int8](((packed shr (k * 8)) and 0xFF'u32).uint8)
      if got != expected:
        fail(&"unpack_4trits_i8x4 falhou em byte={b} lane={k}: got={got} expected={expected}")

  let mb = buildMegaBuffers()
  let steps = min(cfg.steps, 4)
  var results = newJArray()
  for mode in [ModeFp32, ModeQ8_0, ModeI2_S, ModeI2_S_Dp4a]:
    let o = runOracleMegakernelFp64(mb, mode, steps, 1)
    var bad = 0
    for lv in o.lastLogits:
      if lv.isNaN or classify(lv) in {fcInf, fcNegInf}: inc bad
    if bad > 0:
      fail(&"oraculo CPU {modeName(mode)} produziu {bad} NaN/Inf")
    results.add %*{
      "mode": modeName(mode),
      "steps": steps,
      "tokens": o.tokens,
      "nan_or_inf": bad,
      "top1_logit": o.lastLogits[o.tokens[^1]]
    }

  let sup = buildSupervisorInputs()
  let dtMs = (epochTime() - t0) * 1000.0
  let report = %*{
    "status": "PASS",
    "self_test_cpu": true,
    "elapsed_ms": dtMs,
    "megakernel_oracle": results,
    "supervisor_commands": sup.cmdTypes.len,
    "supervisor_expected_journal_len": sup.expectedJournal.len
  }
  writeJson(cfg.outPath, report)
  echo &"[resident_runner] self-test-cpu PASS ({dtMs:.1f} ms) -> {cfg.outPath}"

proc main() =
  let cfg = parseCli()
  if cfg.selfTestCpu:
    runSelfTestCpu(cfg)
    return

  if not fileExists(cfg.libPath):
    fail(&"biblioteca CUDA nao encontrada: {cfg.libPath}")
  let lib = loadLib(cfg.libPath)
  if lib == nil:
    fail(&"falha ao carregar biblioteca dinamica: {cfg.libPath}")
  defer: unloadLib(lib)

  let probeFn = cast[ProbeFn](lib.symAddr("gpu_probe_device"))
  let barrierFn = cast[BarrierFn](lib.symAddr("gpu_bench_coop_barrier"))
  let megaFn = cast[MegaFn](lib.symAddr("gpu_run_persistent_megakernel"))
  let bwFn = cast[BitwidthFn](lib.symAddr("gpu_bench_bitwidths"))
  let supFn = cast[SupervisorFn](lib.symAddr("gpu_run_persistent_supervisor"))
  if probeFn == nil or barrierFn == nil or megaFn == nil or bwFn == nil or supFn == nil:
    fail("simbolos CUDA ausentes em libgpu_resident.so")

  var dev: GpuDeviceInfo
  let probeRc = probeFn(addr dev)
  if probeRc != 0:
    fail(&"gpu_probe_device falhou rc={probeRc} cuda_err={dev.lastCudaError}")
  let devName = cNameToString(dev.name)
  echo &"[resident_runner] GPU: {devName} CC={dev.ccMajor}.{dev.ccMinor} SMs={dev.smCount} VRAM={dev.vramBytes div (1024*1024)}MB coop={dev.cooperativeLaunchSupported} b_bpsm={dev.barrierMaxBlocksPerSm} m_bpsm={dev.megaMaxBlocksPerSm}"
  if dev.cooperativeLaunchSupported == 0:
    fail("GPU nao suporta cudaLaunchCooperativeKernel")

  var allOk = true

  # Prova 1: Barreira Cooperativa
  var barRes: BarrierBenchResult
  let barRc = barrierFn(cfg.barriers.cint, cfg.repeats.cint, addr barRes)
  let barOk = (barRc == 0 and barRes.ok == 1 and barRes.verifiedPasses == cfg.repeats.cint)
  if not barOk: allOk = false
  echo &"[resident_runner] Prova 1 Barreira: ok={barOk} blocks={barRes.numBlocks} passes={barRes.verifiedPasses}/{cfg.repeats} avg={barRes.avgUsPerBarrier:.2f}us p99={barRes.p99UsPerBarrier:.2f}us max={barRes.maxUsPerBarrier:.2f}us"

  # Prova 2: Megakernel Persistente (FP32, Q8_0, I2_S, I2_S_DP4A)
  let mb = buildMegaBuffers()
  var megaJson = newJArray()
  for mode in [ModeFp32, ModeQ8_0, ModeI2_S, ModeI2_S_Dp4a]:
    let oracle = runOracleMegakernelFp64(mb, mode, cfg.steps, 1)
    var gpuTokens = newSeq[cint](cfg.steps)
    var gpuLogits = newSeq[cfloat](MegaVocab)
    var mRes: MegaRunResult

    let wgPtr: pointer =
      if mode == ModeFp32: cast[pointer](unsafeAddr mb.gateF32[0])
      elif mode == ModeQ8_0: cast[pointer](unsafeAddr mb.gateQ8[0])
      else: cast[pointer](unsafeAddr mb.gateI2[0])
    let wuPtr: pointer =
      if mode == ModeFp32: cast[pointer](unsafeAddr mb.upF32[0])
      elif mode == ModeQ8_0: cast[pointer](unsafeAddr mb.upQ8[0])
      else: cast[pointer](unsafeAddr mb.upI2[0])
    let wdPtr: pointer =
      if mode == ModeFp32: cast[pointer](unsafeAddr mb.downF32[0])
      elif mode == ModeQ8_0: cast[pointer](unsafeAddr mb.downQ8[0])
      else: cast[pointer](unsafeAddr mb.downI2[0])
    let wlPtr: pointer =
      if mode == ModeFp32: cast[pointer](unsafeAddr mb.lmF32[0])
      elif mode == ModeQ8_0: cast[pointer](unsafeAddr mb.lmQ8[0])
      else: cast[pointer](unsafeAddr mb.lmI2[0])

    let mRc = megaFn(
      mode.cint, cfg.steps.cint, 1.cint,
      unsafeAddr mb.embd[0], unsafeAddr mb.rmsW[0], unsafeAddr mb.outNormW[0],
      wgPtr, wuPtr, wdPtr, wlPtr,
      unsafeAddr mb.scales[0],
      addr gpuTokens[0], addr gpuLogits[0],
      addr mRes
    )
    var parity = compareParity(gpuTokens, gpuLogits, oracle.tokens, oracle.lastLogits)
    let modeTol = if mode == ModeFp32: TolLInfFp32 else: TolLInfQuant
    let modeOk = (mRc == 0 and mRes.ok == 1 and mRes.launchCount == 1 and parity.passed and parity.maxAbsDiff <= modeTol)
    if not modeOk: allOk = false

    echo &"[resident_runner] Prova 2 Megakernel {modeName(mode)}: ok={modeOk} launches={mRes.launchCount} blocks={mRes.numBlocks} gpu_ms={mRes.gpuMs:.3f} tok/s={mRes.tokPerSec:.2f} parity={parity.tokenParityExact}/{parity.totalSteps} top1={parity.top1Match} L_inf={parity.maxAbsDiff:.3e} cos={parity.cosineSim:.7f} nan_inf={parity.nanOrInf}"
    megaJson.add %*{
      "mode": modeName(mode),
      "ok": modeOk,
      "cuda_rc": mRc,
      "last_cuda_error": mRes.lastCudaError,
      "steps": cfg.steps,
      "num_blocks": mRes.numBlocks,
      "block_size": mRes.blockSize,
      "launch_count": mRes.launchCount,
      "gpu_ms": mRes.gpuMs,
      "tok_per_sec": mRes.tokPerSec,
      "token_parity_exact": parity.tokenParityExact,
      "total_steps": parity.totalSteps,
      "top1_match": parity.top1Match,
      "l_inf": parity.maxAbsDiff,
      "mae": parity.mae,
      "cosine_sim": parity.cosineSim,
      "nan_or_inf": parity.nanOrInf
    }

  let runnerPath = getAppFilename()
  let runnerBytes = if runnerPath.len > 0 and fileExists(runnerPath): getFileSize(runnerPath) else: 0'i64
  let libBytes = if fileExists(cfg.libPath): getFileSize(cfg.libPath) else: 0'i64
  echo &"[resident_runner] binarios: runner={runnerBytes} bytes, lib={libBytes} bytes"

  # Sub-prova 2B: Streaming Uncached Bitwidth (6 formatos incl. I2_S_DP4A e Q8_0_DP4A)
  var bwEntries: array[6, BitwidthEntry]
  let bwRc = bwFn(cfg.bwRepeats.cint, addr bwEntries[0])
  var bwOk = (bwRc == 0)
  var bwJson = newJArray()
  let fp32AvgUs = bwEntries[0].avgUs
  for f in 0 ..< 6:
    let e = bwEntries[f]
    if e.ok != 1 or e.nanOrInfCount != 0: bwOk = false
    let speedupVsFp32 = if e.avgUs > 0.0 and fp32AvgUs > 0.0: fp32AvgUs / e.avgUs else: 0.0
    echo &"[resident_runner] Sub-prova 2B {bwFormatName(f)}: ok={e.ok == 1} pool_mb={e.poolBytes.float64 / 1e6:.1f} avg_us={e.avgUs:.1f} p99_us={e.p99Us:.1f} max_us={e.maxUs:.1f} GB/s={e.gbPerS:.1f} GW/s={e.gwPerS:.1f} speedup_vs_fp32={speedupVsFp32:.2f}x quant_cos_vs_fp32={e.cosineVsFp32:.6f} nan_inf={e.nanOrInfCount}"
    bwJson.add %*{
      "format": bwFormatName(f),
      "ok": (e.ok == 1),
      "rows": e.rows,
      "cols": e.cols,
      "num_buffers": e.numBuffers,
      "bytes_per_buffer": e.bytesPerBuffer.int64,
      "pool_bytes": e.poolBytes.int64,
      "repeats": e.repeats,
      "avg_us": e.avgUs,
      "p99_us": e.p99Us,
      "max_us": e.maxUs,
      "gb_per_s": e.gbPerS,
      "gw_per_s": e.gwPerS,
      "speedup_vs_fp32": speedupVsFp32,
      "cosine_vs_fp32": e.cosineVsFp32,
      "nan_or_inf": e.nanOrInfCount,
      "last_cuda_error": e.lastCudaError
    }
  if not bwOk: allOk = false

  # Prova 3: Supervisor Persistente Ring-Buffer
  let sup = buildSupervisorInputs()
  var sRes: SupervisorResult
  let supRc = supFn(
    unsafeAddr sup.query[0], unsafeAddr sup.docs[0],
    unsafeAddr sup.i2sWeights[0], unsafeAddr sup.actX[0],
    unsafeAddr sup.cmdTypes[0], unsafeAddr sup.p0[0], unsafeAddr sup.p1[0],
    sup.cmdTypes.len.cint, addr sRes
  )
  var supMaxDiff = 0.0
  var supBad = 0
  for i in 0 ..< sup.expectedJournal.len:
    let gv = sRes.journal[i].float64
    if gv.isNaN or classify(gv) in {fcInf, fcNegInf}:
      inc supBad
      continue
    let d = abs(gv - sup.expectedJournal[i])
    if d > supMaxDiff: supMaxDiff = d
  let supOk = (
    supRc == 0 and sRes.ok == 1 and sRes.launchCount == 1 and
    sRes.haltedCleanly == 1 and sRes.totalCommandsExec == sup.cmdTypes.len.cint and
    supBad == 0 and supMaxDiff <= TolLInfFp32
  )
  if not supOk: allOk = false
  echo &"[resident_runner] Prova 3 Supervisor: ok={supOk} launches={sRes.launchCount} cmds={sRes.totalCommandsExec}/{sup.cmdTypes.len} (i2s={sRes.i2sDone} vec={sRes.vecSearchesDone} dec={sRes.decisionsDone} halt={sRes.haltedCleanly}) cycles={sRes.cyclesUsed} gpu_ms={sRes.gpuMs:.4f} L_inf={supMaxDiff:.3e}"

  let report = %*{
    "status": (if allOk: "PASS" else: "FAIL"),
    "timestamp": now().format("yyyy-MM-dd'T'HH:mm:sszzz"),
    "artifacts": {
      "runner_bytes": runnerBytes,
      "lib_bytes": libBytes
    },
    "device": {
      "name": devName,
      "cc_major": dev.ccMajor,
      "cc_minor": dev.ccMinor,
      "sm_count": dev.smCount,
      "vram_bytes": dev.vramBytes.int64,
      "shared_mem_per_block": dev.sharedMemPerBlock,
      "cooperative_launch_supported": (dev.cooperativeLaunchSupported == 1),
      "barrier_max_blocks_per_sm": dev.barrierMaxBlocksPerSm,
      "mega_max_blocks_per_sm": dev.megaMaxBlocksPerSm
    },
    "proof1_coop_barrier": {
      "ok": barOk,
      "num_blocks": barRes.numBlocks,
      "block_size": barRes.blockSize,
      "num_barriers": barRes.numBarriers,
      "repeats": barRes.repeats,
      "verified_passes": barRes.verifiedPasses,
      "verified_blocks": barRes.verifiedBlocks,
      "avg_us_per_barrier": barRes.avgUsPerBarrier,
      "min_us_per_barrier": barRes.minUsPerBarrier,
      "p99_us_per_barrier": barRes.p99UsPerBarrier,
      "max_us_per_barrier": barRes.maxUsPerBarrier,
      "total_gpu_ms": barRes.totalGpuMs,
      "last_cuda_error": barRes.lastCudaError
    },
    "proof2_persistent_megakernel": megaJson,
    "proof2b_bitwidth_streaming": bwJson,
    "proof3_persistent_supervisor": {
      "ok": supOk,
      "launch_count": sRes.launchCount,
      "total_commands_exec": sRes.totalCommandsExec,
      "expected_commands": sup.cmdTypes.len,
      "i2s_done": sRes.i2sDone,
      "vec_searches_done": sRes.vecSearchesDone,
      "decisions_done": sRes.decisionsDone,
      "halts_done": sRes.haltedCleanly,
      "halted_cleanly": (sRes.haltedCleanly == 1),
      "cycles_used": sRes.cyclesUsed,
      "gpu_ms": sRes.gpuMs,
      "journal_l_inf": supMaxDiff,
      "nan_or_inf": supBad,
      "last_cuda_error": sRes.lastCudaError
    }
  }
  writeJson(cfg.outPath, report)
  echo &"[resident_runner] relatorio salvo: {cfg.outPath}"
  if not allOk:
    quit(1)

main()
