## ternary_train_runner — Host 100% Nim puro para Treino e Inferencia
## Nascendo em 1,5-bit Ternario (I2_S, zero pesos float, zero Adam FP32).
## Oraculo CPU float64 existe SOMENTE como regua de paridade e no --self-test-cpu.
##
## Build:
##   nim c -d:release --mm:orc -o:ternary_train_runner resident/ternary_train_runner.nim

import std/[dynlib, json, math, os, strformat, strutils, times]

const
  # Dimensões parametrizáveis por -d:TIn=... (preset --ternary-scale);
  # sem define, o padrão histórico 128->256->256->16 não muda.
  TIn {.intdefine.} = 128
  TH1 {.intdefine.} = 256
  TH2 {.intdefine.} = 256
  TOut {.intdefine.} = 16

  TW1 = TH1 * TIn
  TW2 = TH2 * TH1
  TW3 = TOut * TH2
  TTotalW = TW1 + TW2 + TW3
  TTotalR = TH1 + TH2 + TOut

  TW1U = TW1 div 16
  TW2U = TW2 div 16
  TW3U = TW3 div 16

  VariantInt8 = 0
  VariantInt4 = 1
  VariantStoch = 2

  GainA = 10
  ThA = 56
  GainB = 2
  ThB = 6
  PGainC = 0.010f
  RngSeed = 0x158B17E'u32

  NTrain = 4096
  NVal = 1024
  TolLInf = 1e-4
  DefaultLib = "./libgpu_resident.so"

type
  TDeviceInfo {.bycopy.} = object
    name: array[64, char]
    ccMajor: cint
    ccMinor: cint
    smCount: cint
    pad0: cint
    vramBytes: uint64
    cooperativeLaunchSupported: cint
    trainMaxBlocksPerSm: cint
    lastCudaError: cint
    pad1: cint

  TTrainResult {.bycopy.} = object
    ok: cint
    variant: cint
    steps: cint
    batchSize: cint
    numBlocks: cint
    blockSize: cint
    launchCount: cint
    nanOrInfCount: cint
    tritFlipsTotal: uint64
    initialLoss: cdouble
    finalLoss: cdouble
    gpuMs: cdouble
    stepsPerSec: cdouble
    samplesPerSec: cdouble
    lastCudaError: cint
    pad0: cint
    memFreeBeforeAlloc: uint64
    memFreeAfterAlloc: uint64

  TEvalResult {.bycopy.} = object
    ok: cint
    nSamples: cint
    repeats: cint
    nanOrInfCount: cint
    loss: cdouble
    accuracy: cdouble
    avgUs: cdouble
    p99Us: cdouble
    maxUs: cdouble
    inferencesPerSec: cdouble
    lastCudaError: cint
    pad0: cint

  TStreamResult {.bycopy.} = object
    ok: cint
    rows: cint
    cols: cint
    repeats: cint
    poolBytes: uint64
    avgUs: cdouble
    p99Us: cdouble
    maxUs: cdouble
    gbPerS: cdouble
    gwPerS: cdouble
    nanOrInfCount: cint
    lastCudaError: cint

  ProbeFn = proc(outInfo: ptr TDeviceInfo): cint {.cdecl.}
  TrainFn = proc(
    variant, steps, batchSize, nTrain: cint,
    trainXq8: ptr int8, trainXSc: ptr cfloat, trainY: ptr cint,
    w1Row, w2Row, w3Row, w2Col, w3Col: ptr uint32,
    rs1, rs2, rs3: ptr uint16,
    b1, b2, b3: ptr cfloat,
    acc1I8, acc2I8, acc3I8: ptr int8,
    acc1I4, acc2I4, acc3I4: ptr uint8,
    thA, thB: cint, pgainScale: cfloat,
    outRes: ptr TTrainResult
  ): cint {.cdecl.}
  EvalFn = proc(
    nSamples, benchRepeats: cint,
    x: ptr cfloat, y: ptr cint,
    w1Row, w2Row, w3Row: ptr uint32,
    rs1, rs2, rs3: ptr uint16,
    b1, b2, b3: ptr cfloat,
    outLogits: ptr cfloat,
    outRes: ptr TEvalResult
  ): cint {.cdecl.}
  StreamFn = proc(repeats: cint, outRes: ptr TStreamResult): cint {.cdecl.}

  RunnerConfig = object
    libPath: string
    steps: int
    batchSize: int
    variantArg: string
    benchRepeats: int
    outPath: string
    saveModelPath: string
    selfTestCpu: bool
    penalty: float64
    sweep: bool
    scale: bool

  TernaryModel = object
    w1Row: seq[uint32]
    w2Row: seq[uint32]
    w3Row: seq[uint32]
    w2Col: seq[uint32]
    w3Col: seq[uint32]
    rs1: seq[uint16]
    rs2: seq[uint16]
    rs3: seq[uint16]
    b1: seq[float32]
    b2: seq[float32]
    b3: seq[float32]

  Dataset = object
    trainX: seq[float32]
    trainXq8: seq[int8]
    trainXSc: seq[float32]
    trainY: seq[cint]
    valX: seq[float32]
    valY: seq[cint]

  AccState = object
    a1I8: seq[int8]
    a2I8: seq[int8]
    a3I8: seq[int8]
    a1I4: seq[uint8]
    a2I4: seq[uint8]
    a3I4: seq[uint8]

proc fail(msg: string, code = 1) {.noreturn.} =
  stderr.writeLine("[ternary_train] erro: " & msg)
  quit(code)

proc parseCli(): RunnerConfig =
  result = RunnerConfig(
    libPath: DefaultLib,
    steps: 500,
    batchSize: 64,
    variantArg: "all",
    benchRepeats: 100,
    outPath: "metrics_ternary.json",
    saveModelPath: "model_ternary.i2s",
    selfTestCpu: false,
    penalty: 1.0,
    sweep: false
  )
  let args = commandLineParams()
  var i = 0
  while i < args.len:
    let tok = args[i]
    inc i
    if tok == "--self-test-cpu":
      result.selfTestCpu = true
    elif tok == "--sweep":
      result.sweep = true
    elif tok == "--scale":
      result.scale = true
    elif tok.startsWith("--"):
      let body = tok[2 .. ^1]
      let eq = body.find('=')
      var k, v: string
      if eq >= 0:
        k = body[0 ..< eq].toLowerAscii()
        v = body[eq + 1 .. ^1]
      else:
        k = body.toLowerAscii()
        if i >= args.len: fail(&"opcao --{k} requer valor")
        v = args[i]
        inc i
      case k
      of "lib": result.libPath = v
      of "steps": result.steps = max(1, parseInt(v))
      of "batch": result.batchSize = parseInt(v)
      of "variant": result.variantArg = v.toLowerAscii()
      of "bench-repeats": result.benchRepeats = max(1, parseInt(v))
      of "out": result.outPath = v
      of "save-model": result.saveModelPath = v
      of "penalty": result.penalty = parseFloat(v)
      else: fail(&"opcao desconhecida: --{k}")
    else:
      fail(&"argumento inesperado: {tok}")
  if result.penalty <= 0.0 or result.penalty.isNaN or classify(result.penalty) in {fcInf, fcNegInf}:
    fail("--penalty deve ser decimal positivo e finito")
  if result.batchSize != 64:
    fail("esta fatia exige --batch 64 (alinhado ao dp4a de batch)")

proc mix32(x0: uint32): uint32 {.inline.} =
  var x = x0
  x = x xor (x shr 16)
  x = x * 0x7feb352d'u32
  x = x xor (x shr 15)
  x = x * 0x846ca68b'u32
  x = x xor (x shr 16)
  x

proc nextRng(state: var uint64): uint64 {.inline.} =
  var x = state
  x = x xor (x shr 12)
  x = x xor (x shl 25)
  x = x xor (x shr 27)
  state = x
  x * 2685821657736338717'u64

proc randFloat(state: var uint64, scale: float32): float32 {.inline.} =
  ((nextRng(state) and 0xFFFF'u64).float32 / 32768.0f - 1.0f) * scale

proc roundHalfAway(v: float64): float64 {.inline.} =
  if v >= 0.0: floor(v + 0.5) else: ceil(v - 0.5)

proc effectivePenalty(penalty: float64): tuple[thA, thB: int, thACapped, thBCapped: bool, pgainScale: float64] =
  ## Penalidade = multiplicador do freio: limiar A/B multiplicado (com teto
  ## do alcance do acumulador, declarado), probabilidade C dividida.
  let rawA = roundHalfAway(ThA.float64 * penalty).int
  let rawB = roundHalfAway(ThB.float64 * penalty).int
  result.thA = min(112, max(1, rawA))
  result.thB = min(7, max(1, rawB))
  result.thACapped = rawA > 112
  result.thBCapped = rawB > 7
  result.pgainScale = 1.0 / penalty

proc quantI8Sym(v: float64): int8 {.inline.} =
  var q = roundHalfAway(v).int
  if q > 127: q = 127
  if q < -127: q = -127
  q.int8

proc halfBitsToFloat(h: uint16): float32 =
  let sign = (h.uint32 and 0x8000'u32) shl 16
  var exp = (h.uint32 and 0x7C00'u32) shr 10
  var mant = h.uint32 and 0x03FF'u32
  var outBits: uint32 = 0'u32
  if exp == 0'u32:
    if mant == 0'u32: outBits = sign
    else:
      while (mant and 0x0400'u32) == 0'u32:
        mant = mant shl 1; dec exp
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
    if exp < -10: return sign.uint16
    mant = mant or 0x00800000'u32
    let shift = (14 - exp).int
    var hm = mant shr shift
    let rem = mant and ((1'u32 shl shift) - 1'u32)
    let mid = 1'u32 shl (shift - 1)
    if rem > mid or (rem == mid and (hm and 1'u32) != 0'u32): inc hm
    return (sign or hm).uint16
  elif exp >= 31:
    return (sign or 0x7C00'u32).uint16
  var hm = mant shr 13
  let rem = mant and 0x1FFF'u32
  if rem > 0x1000'u32 or (rem == 0x1000'u32 and (hm and 1'u32) != 0'u32):
    inc hm
    if hm == 0x0400'u32:
      hm = 0'u32; inc exp
      if exp >= 31: return (sign or 0x7C00'u32).uint16
  (sign or (exp.uint32 shl 10) or hm).uint16

proc decodeTrit(word: uint32, lane: int): int {.inline.} =
  let c = (word shr (lane * 2)) and 3'u32
  if c == 1'u32: 1 elif c == 2'u32: -1 else: 0

proc encodeTrit(t: int): uint32 {.inline.} =
  if t > 0: 1'u32 elif t < 0: 2'u32 else: 0'u32

proc getInt4(packed: openArray[uint8], idx: int): int {.inline.} =
  let bv = packed[idx shr 1]
  let nib = if (idx and 1) != 0: (bv shr 4).uint32 else: (bv and 0x0F'u8).uint32
  if (nib and 8'u32) != 0'u32: nib.int - 16 else: nib.int

proc setInt4(packed: var seq[uint8], idx, val: int) {.inline.} =
  let nib = (val and 0x0F).uint8
  if (idx and 1) == 0:
    packed[idx shr 1] = (packed[idx shr 1] and 0xF0'u8) or nib
  else:
    packed[idx shr 1] = (packed[idx shr 1] and 0x0F'u8) or (nib shl 4)

proc buildColLayout(wRow: openArray[uint32], rows, cols: int): seq[uint32] =
  let colWordsPerCol = rows div 16
  let rowU = cols div 16
  result = newSeq[uint32](cols * colWordsPerCol)
  for i in 0 ..< cols:
    let wordInRow = i shr 4
    let laneInRow = i and 15
    for rw in 0 ..< colWordsPerCol:
      let rBase = rw * 16
      var outW = 0'u32
      for k in 0 ..< 16:
        let r = rBase + k
        let code = (wRow[r * rowU + wordInRow] shr (laneInRow * 2)) and 3'u32
        outW = outW or (code shl (k * 2))
      result[i * colWordsPerCol + rw] = outW

proc initTernaryModel(): TernaryModel =
  ## Inicializacao 100% ternaria de nascenca (-1/0/+1 direto em I2_S, zero peso float).
  var rng = 0x158B17E2026'u64
  proc genLayer(rows, cols: int, rng: var uint64): seq[uint32] =
    result = newSeq[uint32](rows * (cols div 16))
    for i in 0 ..< result.len:
      var w = 0'u32
      for k in 0 ..< 16:
        let t = (nextRng(rng) mod 3'u64).int - 1
        w = w or (encodeTrit(t) shl (k * 2))
      result[i] = w

  result.w1Row = genLayer(TH1, TIn, rng)
  result.w2Row = genLayer(TH2, TH1, rng)
  result.w3Row = genLayer(TOut, TH2, rng)
  result.w2Col = buildColLayout(result.w2Row, TH2, TH1)
  result.w3Col = buildColLayout(result.w3Row, TOut, TH2)

  result.rs1 = newSeq[uint16](TH1)
  result.rs2 = newSeq[uint16](TH2)
  result.rs3 = newSeq[uint16](TOut)
  let s1 = floatToHalfBits((1.0 / sqrt(TIn.float64)).float32)
  let s2 = floatToHalfBits((1.0 / sqrt(TH1.float64)).float32)
  let s3 = floatToHalfBits((1.0 / sqrt(TH2.float64)).float32)
  for i in 0 ..< TH1: result.rs1[i] = s1
  for i in 0 ..< TH2: result.rs2[i] = s2
  for i in 0 ..< TOut: result.rs3[i] = s3

  result.b1 = newSeq[float32](TH1)
  result.b2 = newSeq[float32](TH2)
  result.b3 = newSeq[float32](TOut)

proc initAccState(): AccState =
  result.a1I8 = newSeq[int8](TW1)
  result.a2I8 = newSeq[int8](TW2)
  result.a3I8 = newSeq[int8](TW3)
  result.a1I4 = newSeq[uint8](TW1 div 2)
  result.a2I4 = newSeq[uint8](TW2 div 2)
  result.a3I4 = newSeq[uint8](TW3 div 2)

proc buildDataset(): Dataset =
  ## Dataset sintetico nao-linear deterministico gerado por professor ternario (128->64->16).
  const Th = 64
  var rng = 0xB17E1580'u64
  var tw1 = newSeq[int8](Th * TIn)
  var tb1 = newSeq[float32](Th)
  var tw2 = newSeq[int8](TOut * Th)
  for i in 0 ..< tw1.len: tw1[i] = ((nextRng(rng) mod 3'u64).int - 1).int8
  for i in 0 ..< Th: tb1[i] = randFloat(rng, 0.2f)
  for i in 0 ..< tw2.len: tw2[i] = ((nextRng(rng) mod 3'u64).int - 1).int8

  proc genSplit(n: int, rng: var uint64): tuple[x: seq[float32], xq: seq[int8], xsc: seq[float32], y: seq[cint]] =
    result.x = newSeq[float32](n * TIn)
    result.xq = newSeq[int8](n * TIn)
    result.xsc = newSeq[float32](n)
    result.y = newSeq[cint](n)
    var h: array[Th, float64]
    for s in 0 ..< n:
      let off = s * TIn
      var amax = 0.0f
      for i in 0 ..< TIn:
        let v = randFloat(rng, 1.0f)
        result.x[off + i] = v
        if abs(v) > amax: amax = abs(v)
      let sc = if amax > 0.0f: amax / 127.0f else: 0.0f
      let inv = if sc > 0.0f: 1.0f / sc else: 0.0f
      result.xsc[s] = sc
      for i in 0 ..< TIn:
        result.xq[off + i] = quantI8Sym((result.x[off + i] * inv).float64)
      for o in 0 ..< Th:
        var acc = tb1[o].float64
        let wo = o * TIn
        for i in 0 ..< TIn: acc += tw1[wo + i].float64 * result.x[off + i].float64
        h[o] = if acc > 0.0: acc else: 0.0
      var bestC = 0
      var bestV = -1e300
      for c in 0 ..< TOut:
        var acc = 0.0
        let wo = c * Th
        for i in 0 ..< Th: acc += tw2[wo + i].float64 * h[i]
        if acc > bestV: bestV = acc; bestC = c
      result.y[s] = bestC.cint

  let tr = genSplit(NTrain, rng)
  let va = genSplit(NVal, rng)
  Dataset(trainX: tr.x, trainXq8: tr.xq, trainXSc: tr.xsc, trainY: tr.y, valX: va.x, valY: va.y)

proc writeU16Le(f: File, v: uint16) =
  var b: array[2, uint8] = [(v and 0xFF'u16).uint8, ((v shr 8) and 0xFF'u16).uint8]
  doAssert f.writeBuffer(addr b[0], 2) == 2

proc writeU32Le(f: File, v: uint32) =
  var b: array[4, uint8] = [
    (v and 0xFF'u32).uint8, ((v shr 8) and 0xFF'u32).uint8,
    ((v shr 16) and 0xFF'u32).uint8, ((v shr 24) and 0xFF'u32).uint8
  ]
  doAssert f.writeBuffer(addr b[0], 4) == 4

proc readU16Le(f: File): uint16 =
  var b: array[2, uint8]
  doAssert f.readBuffer(addr b[0], 2) == 2
  b[0].uint16 or (b[1].uint16 shl 8)

proc readU32Le(f: File): uint32 =
  var b: array[4, uint8]
  doAssert f.readBuffer(addr b[0], 4) == 4
  b[0].uint32 or (b[1].uint32 shl 8) or (b[2].uint32 shl 16) or (b[3].uint32 shl 24)

proc saveI2sModel(path: string, m: TernaryModel) =
  let p = parentDir(path)
  if p.len > 0: createDir(p)
  let f = open(path, fmWrite)
  defer: f.close()
  let magic = "I2S2"
  doAssert f.writeBuffer(unsafeAddr magic[0], 4) == 4
  writeU32Le(f, TIn.uint32)
  writeU32Le(f, TH1.uint32)
  writeU32Le(f, TH2.uint32)
  writeU32Le(f, TOut.uint32)
  for v in m.rs1: writeU16Le(f, v)
  for v in m.rs2: writeU16Le(f, v)
  for v in m.rs3: writeU16Le(f, v)
  for v in m.b1: writeU32Le(f, cast[uint32](v))
  for v in m.b2: writeU32Le(f, cast[uint32](v))
  for v in m.b3: writeU32Le(f, cast[uint32](v))
  for u in m.w1Row: writeU32Le(f, u)
  for u in m.w2Row: writeU32Le(f, u)
  for u in m.w3Row: writeU32Le(f, u)

proc loadI2sModel(path: string): TernaryModel =
  let f = open(path, fmRead)
  defer: f.close()
  var magic: array[4, char]
  doAssert f.readBuffer(addr magic[0], 4) == 4
  if $magic[0] & $magic[1] & $magic[2] & $magic[3] != "I2S2":
    fail("magic invalido no arquivo .i2s (esperado I2S2)")
  if readU32Le(f).int != TIn or readU32Le(f).int != TH1 or
     readU32Le(f).int != TH2 or readU32Le(f).int != TOut:
    fail("dimensoes invalidas no arquivo .i2s")
  result.rs1 = newSeq[uint16](TH1)
  result.rs2 = newSeq[uint16](TH2)
  result.rs3 = newSeq[uint16](TOut)
  for i in 0 ..< TH1: result.rs1[i] = readU16Le(f)
  for i in 0 ..< TH2: result.rs2[i] = readU16Le(f)
  for i in 0 ..< TOut: result.rs3[i] = readU16Le(f)
  result.b1 = newSeq[float32](TH1)
  result.b2 = newSeq[float32](TH2)
  result.b3 = newSeq[float32](TOut)
  for i in 0 ..< TH1: result.b1[i] = cast[float32](readU32Le(f))
  for i in 0 ..< TH2: result.b2[i] = cast[float32](readU32Le(f))
  for i in 0 ..< TOut: result.b3[i] = cast[float32](readU32Le(f))
  result.w1Row = newSeq[uint32](TW1U)
  result.w2Row = newSeq[uint32](TW2U)
  result.w3Row = newSeq[uint32](TW3U)
  for i in 0 ..< TW1U: result.w1Row[i] = readU32Le(f)
  for i in 0 ..< TW2U: result.w2Row[i] = readU32Le(f)
  for i in 0 ..< TW3U: result.w3Row[i] = readU32Le(f)
  result.w2Col = buildColLayout(result.w2Row, TH2, TH1)
  result.w3Col = buildColLayout(result.w3Row, TOut, TH2)

proc dotI2sCpu(wRow: openArray[uint32], rowIdx, cols: int, x: openArray[int8], xOff: int): int32 =
  let rOff = rowIdx * (cols div 16)
  result = 0
  for u in 0 ..< (cols div 16):
    let p = wRow[rOff + u]
    let xb = xOff + u * 16
    for k in 0 ..< 16:
      result += (decodeTrit(p, k) * x[xb + k].int).int32

proc oracleOneStepTrain(
  variant: int,
  ds: Dataset,
  mInit: TernaryModel,
  accInit: AccState,
  batchSize: int,
  penalty: float64 = 1.0
): tuple[loss: float64, mOut: TernaryModel, accOut: AccState] =
  let eff = effectivePenalty(penalty)
  var m = mInit
  var acc = accInit
  let invB = 1.0 / batchSize.float64

  var a1f = newSeq[float64](batchSize * TH1)
  var a2f = newSeq[float64](batchSize * TH2)
  var a1q = newSeq[int8](batchSize * TH1)
  var a2q = newSeq[int8](batchSize * TH2)
  var a1sc = newSeq[float64](batchSize)
  var a2sc = newSeq[float64](batchSize)
  var dz3f = newSeq[float64](batchSize * TOut)
  var dz2f = newSeq[float64](batchSize * TH2)
  var dz1f = newSeq[float64](batchSize * TH1)
  var dz3qs = newSeq[int8](batchSize * TOut)
  var dz2qs = newSeq[int8](batchSize * TH2)
  var dz3sc = newSeq[float64](batchSize)
  var dz2sc = newSeq[float64](batchSize)
  var sumLoss = 0.0

  for s in 0 ..< batchSize:
    var amax = 0.0f
    for o in 0 ..< TH1:
      let d = dotI2sCpu(m.w1Row, o, TIn, ds.trainXq8, s * TIn)
      let v = d.float32 * (halfBitsToFloat(m.rs1[o]) * ds.trainXSc[s]) + m.b1[o]
      let rv = if v > 0.0f: v else: 0.0f
      a1f[s * TH1 + o] = rv.float64
      if rv > amax: amax = rv
    let sc1 = if amax > 0.0f: amax / 127.0f else: 0.0f
    let inv1 = if sc1 > 0.0f: 1.0f / sc1 else: 0.0f
    a1sc[s] = sc1.float64
    for o in 0 ..< TH1: a1q[s * TH1 + o] = quantI8Sym((a1f[s * TH1 + o].float32 * inv1).float64)

    amax = 0.0f
    for o in 0 ..< TH2:
      let d = dotI2sCpu(m.w2Row, o, TH1, a1q, s * TH1)
      let v = d.float32 * (halfBitsToFloat(m.rs2[o]) * sc1) + m.b2[o]
      let rv = if v > 0.0f: v else: 0.0f
      a2f[s * TH2 + o] = rv.float64
      if rv > amax: amax = rv
    let sc2 = if amax > 0.0f: amax / 127.0f else: 0.0f
    let inv2 = if sc2 > 0.0f: 1.0f / sc2 else: 0.0f
    a2sc[s] = sc2.float64
    for o in 0 ..< TH2: a2q[s * TH2 + o] = quantI8Sym((a2f[s * TH2 + o].float32 * inv2).float64)

    var logits: array[TOut, float32]
    var maxL = -1e38f
    for c in 0 ..< TOut:
      let d = dotI2sCpu(m.w3Row, c, TH2, a2q, s * TH2)
      let lv = d.float32 * (halfBitsToFloat(m.rs3[c]) * sc2) + m.b3[c]
      logits[c] = lv
      if lv > maxL: maxL = lv
    var sumE = 0.0f
    for c in 0 ..< TOut:
      logits[c] = exp(logits[c] - maxL); sumE += logits[c]
    let invE = 1.0f / sumE
    let tgt = ds.trainY[s].int
    var pt = logits[tgt] * invE
    if pt < 1e-12f: pt = 1e-12f
    sumLoss += -ln(pt.float64)
    var amaxS = 0.0f
    var scaledD: array[TOut, float32]
    for c in 0 ..< TOut:
      let dd = (logits[c] * invE - (if c == tgt: 1.0f else: 0.0f)) * invB.float32
      dz3f[s * TOut + c] = dd.float64
      scaledD[c] = dd * halfBitsToFloat(m.rs3[c])
      if abs(scaledD[c]) > amaxS: amaxS = abs(scaledD[c])
    let dsc = if amaxS > 0.0f: amaxS / 127.0f else: 0.0f
    let dinv = if dsc > 0.0f: 1.0f / dsc else: 0.0f
    dz3sc[s] = dsc.float64
    for c in 0 ..< TOut: dz3qs[s * TOut + c] = quantI8Sym((scaledD[c] * dinv).float64)

    for i in 0 ..< TH2:
      if a2f[s * TH2 + i] <= 0.0: dz2f[s * TH2 + i] = 0.0
      else:
        let d = dotI2sCpu(m.w3Col, i, TOut, dz3qs, s * TOut)
        dz2f[s * TH2 + i] = (d.float32 * dsc).float64
    amaxS = 0.0f
    for o in 0 ..< TH2:
      let sd = dz2f[s * TH2 + o].float32 * halfBitsToFloat(m.rs2[o])
      if abs(sd) > amaxS: amaxS = abs(sd)
    let dsc2 = if amaxS > 0.0f: amaxS / 127.0f else: 0.0f
    let dinv2 = if dsc2 > 0.0f: 1.0f / dsc2 else: 0.0f
    dz2sc[s] = dsc2.float64
    for o in 0 ..< TH2:
      let sd = dz2f[s * TH2 + o].float32 * halfBitsToFloat(m.rs2[o])
      dz2qs[s * TH2 + o] = quantI8Sym((sd * dinv2).float64)

    for i in 0 ..< TH1:
      if a1f[s * TH1 + i] <= 0.0: dz1f[s * TH1 + i] = 0.0
      else:
        let d = dotI2sCpu(m.w2Col, i, TH2, dz2qs, s * TH2)
        dz1f[s * TH1 + i] = (d.float32 * dsc2).float64

  result.loss = sumLoss / batchSize.float64

  var xqT = newSeq[int8](TIn * batchSize)
  var a1qT = newSeq[int8](TH1 * batchSize)
  var a2qT = newSeq[int8](TH2 * batchSize)
  var dz1qT = newSeq[int8](TH1 * batchSize)
  var dz2qT = newSeq[int8](TH2 * batchSize)
  var dz3qT = newSeq[int8](TOut * batchSize)

  for s in 0 ..< batchSize:
    for i in 0 ..< TIn: xqT[i * batchSize + s] = ds.trainXq8[s * TIn + i]
    for i in 0 ..< TH1: a1qT[i * batchSize + s] = a1q[s * TH1 + i]
    for i in 0 ..< TH2: a2qT[i * batchSize + s] = a2q[s * TH2 + i]

  proc quantDeltaT(src: openArray[float64], rows: int, dst: var seq[int8]) =
    for o in 0 ..< rows:
      var amax = 0.0f
      for s in 0 ..< batchSize:
        let av = abs(src[s * rows + o].float32)
        if av > amax: amax = av
      let inv = if amax > 0.0f: 127.0f / amax else: 0.0f
      for s in 0 ..< batchSize: dst[o * batchSize + s] = quantI8Sym((src[s * rows + o].float32 * inv).float64)

  quantDeltaT(dz1f, TH1, dz1qT)
  quantDeltaT(dz2f, TH2, dz2qT)
  quantDeltaT(dz3f, TOut, dz3qT)

  proc updateLayer(
    layerId, rows, cols: int,
    wRow: var seq[uint32],
    accI8: var seq[int8],
    accI4: var seq[uint8],
    dzT, actT: openArray[int8]
  ) =
    var sumG = 0.0
    for o in 0 ..< rows:
      for i in 0 ..< cols:
        var g: int32 = 0
        for s in 0 ..< batchSize: g += dzT[o * batchSize + s].int32 * actT[i * batchSize + s].int32
        let ag = if g < 0: -g else: g
        sumG += ag.float64
    let meanG = sumG / (rows * cols).float64
    let denom = if meanG > 1.0: meanG.float32 else: 1.0f

    for o in 0 ..< rows:
      for u in 0 ..< (cols div 16):
        let wIdx = o * (cols div 16) + u
        let oldW = wRow[wIdx]
        var newW = 0'u32
        for k in 0 ..< 16:
          let i = u * 16 + k
          let flatIdx = o * cols + i
          var g: int32 = 0
          for s in 0 ..< batchSize: g += dzT[o * batchSize + s].int32 * actT[i * batchSize + s].int32
          var gNorm = g.float32 / denom
          if gNorm > 3.0f: gNorm = 3.0f
          if gNorm < -3.0f: gNorm = -3.0f
          var trit = decodeTrit(oldW, k)
          if variant == VariantInt8:
            var gInt = roundHalfAway((gNorm * GainA.float32).float64).int
            if gInt > 32: gInt = 32
            if gInt < -32: gInt = -32
            var a = (accI8[flatIdx].int * 31) div 32 - gInt
            if a >= eff.thA and trit < 1: inc trit; a -= eff.thA
            elif a <= -eff.thA and trit > -1: dec trit; a += eff.thA
            if a > 127: a = 127
            if a < -127: a = -127
            accI8[flatIdx] = a.int8
          elif variant == VariantInt4:
            var gInt = roundHalfAway((gNorm * GainB.float32).float64).int
            if gInt > 3: gInt = 3
            if gInt < -3: gInt = -3
            var a = getInt4(accI4, flatIdx)
            # step=0: (0 and 3) == 0 -> vazamento discreto (a==0 permanece 0)
            if a > 0: dec a
            elif a < 0: inc a
            a -= gInt
            if a >= eff.thB and trit < 1: inc trit; a -= eff.thB
            elif a <= -eff.thB and trit > -1: dec trit; a += eff.thB
            if a > 7: a = 7
            if a < -7: a = -7
            setInt4(accI4, flatIdx, a)
          else:
            var pFlip = abs(gNorm) * (PGainC.float64 * eff.pgainScale).float32
            if pFlip > 0.15f: pFlip = 0.15f
            let h = mix32(RngSeed xor 0'u32 xor (layerId.uint32 * 0x85EBCA6B'u32) xor flatIdx.uint32)
            let uRand = (h and 0xFFFF'u32).float32 / 65536.0f
            if uRand < pFlip:
              if gNorm < 0.0f and trit < 1: inc trit
              elif gNorm > 0.0f and trit > -1: dec trit
          newW = newW or (encodeTrit(trit) shl (k * 2))
        wRow[wIdx] = newW

  for o in 0 ..< TH1:
    var g = 0.0f
    var gs = 0.0f
    for s in 0 ..< batchSize:
      let dz = dz1f[s * TH1 + o].float32
      g += dz
      let d = dotI2sCpu(m.w1Row, o, TIn, ds.trainXq8, s * TIn)
      gs += dz * (d.float32 * ds.trainXSc[s])
    m.b1[o] = m.b1[o] + (-0.04f * g)
    var cs = halfBitsToFloat(m.rs1[o]) + (-0.006f * gs)
    if cs < 0.03f: cs = 0.03f
    if cs > 0.35f: cs = 0.35f
    m.rs1[o] = floatToHalfBits(cs)
  for o in 0 ..< TH2:
    var g = 0.0f
    var gs = 0.0f
    for s in 0 ..< batchSize:
      let dz = dz2f[s * TH2 + o].float32
      g += dz
      let d = dotI2sCpu(m.w2Row, o, TH1, a1q, s * TH1)
      gs += dz * (d.float32 * a1sc[s].float32)
    m.b2[o] = m.b2[o] + (-0.04f * g)
    var cs = halfBitsToFloat(m.rs2[o]) + (-0.006f * gs)
    if cs < 0.03f: cs = 0.03f
    if cs > 0.35f: cs = 0.35f
    m.rs2[o] = floatToHalfBits(cs)
  for c in 0 ..< TOut:
    var g = 0.0f
    var gs = 0.0f
    for s in 0 ..< batchSize:
      let dz = dz3f[s * TOut + c].float32
      g += dz
      let d = dotI2sCpu(m.w3Row, c, TH2, a2q, s * TH2)
      gs += dz * (d.float32 * a2sc[s].float32)
    m.b3[c] = m.b3[c] + (-0.04f * g)
    var cs = halfBitsToFloat(m.rs3[c]) + (-0.03f * gs)
    if cs < 0.03f: cs = 0.03f
    if cs > 0.85f: cs = 0.85f
    m.rs3[c] = floatToHalfBits(cs)

  updateLayer(0, TH1, TIn, m.w1Row, acc.a1I8, acc.a1I4, dz1qT, xqT)
  updateLayer(1, TH2, TH1, m.w2Row, acc.a2I8, acc.a2I4, dz2qT, a1qT)
  updateLayer(2, TOut, TH2, m.w3Row, acc.a3I8, acc.a3I4, dz3qT, a2qT)
  m.w2Col = buildColLayout(m.w2Row, TH2, TH1)
  m.w3Col = buildColLayout(m.w3Row, TOut, TH2)

  result.mOut = m
  result.accOut = acc

proc oracleEvalI2sDp4a(nSamples: int, x: openArray[float32], y: openArray[cint], m: TernaryModel): tuple[logits: seq[float64], loss: float64, acc: float64] =
  result.logits = newSeq[float64](nSamples * TOut)
  var sf = newSeq[float64](max(TH1, max(TIn, TH2)))
  var sq = newSeq[int8](max(TH1, max(TIn, TH2)))
  var sumLoss = 0.0
  var correct = 0

  proc qVec(n: int): float64 =
    var amax = 0.0
    for i in 0 ..< n:
      if abs(sf[i]) > amax: amax = abs(sf[i])
    let sc = if amax > 0.0: (amax.float32 / 127.0f).float64 else: 0.0
    let inv = if sc > 0.0: (1.0f / sc.float32).float64 else: 0.0
    for i in 0 ..< n: sq[i] = quantI8Sym((sf[i].float32 * inv.float32).float64)
    sc

  for s in 0 ..< nSamples:
    for i in 0 ..< TIn: sf[i] = x[s * TIn + i].float64
    let xSc = qVec(TIn)
    for o in 0 ..< TH1:
      let d = dotI2sCpu(m.w1Row, o, TIn, sq, 0)
      let v = d.float32 * (halfBitsToFloat(m.rs1[o]) * xSc.float32) + m.b1[o]
      sf[o] = (if v > 0.0f: v else: 0.0f).float64
    let h1Sc = qVec(TH1)
    for o in 0 ..< TH2:
      let d = dotI2sCpu(m.w2Row, o, TH1, sq, 0)
      let v = d.float32 * (halfBitsToFloat(m.rs2[o]) * h1Sc.float32) + m.b2[o]
      sf[o] = (if v > 0.0f: v else: 0.0f).float64
    let h2Sc = qVec(TH2)
    var maxL = -1e300; var bestC = 0
    for c in 0 ..< TOut:
      let d = dotI2sCpu(m.w3Row, c, TH2, sq, 0)
      let lv = (d.float32 * (halfBitsToFloat(m.rs3[c]) * h2Sc.float32) + m.b3[c]).float64
      result.logits[s * TOut + c] = lv
      if lv > maxL: maxL = lv; bestC = c
    var sumE = 0.0
    for c in 0 ..< TOut: sumE += exp(result.logits[s * TOut + c] - maxL)
    let tgt = y[s].int
    var pt = exp(result.logits[s * TOut + tgt] - maxL) / sumE
    if pt < 1e-12: pt = 1e-12
    sumLoss += -ln(pt)
    if bestC == tgt: inc correct
  result.loss = sumLoss / nSamples.float64
  result.acc = correct.float64 / nSamples.float64

proc countTritDiffs(a, b: TernaryModel): int =
  for w in 0 ..< TW1U:
    for k in 0 ..< 16:
      if decodeTrit(a.w1Row[w], k) != decodeTrit(b.w1Row[w], k): inc result
  for w in 0 ..< TW2U:
    for k in 0 ..< 16:
      if decodeTrit(a.w2Row[w], k) != decodeTrit(b.w2Row[w], k): inc result
  for w in 0 ..< TW3U:
    for k in 0 ..< 16:
      if decodeTrit(a.w3Row[w], k) != decodeTrit(b.w3Row[w], k): inc result

proc maxAccDiff(variant: int, a, b: AccState): float64 =
  result = 0.0
  if variant == VariantInt8:
    for i in 0 ..< TW1:
      let d = abs(a.a1I8[i].int - b.a1I8[i].int).float64
      if d > result: result = d
    for i in 0 ..< TW2:
      let d = abs(a.a2I8[i].int - b.a2I8[i].int).float64
      if d > result: result = d
    for i in 0 ..< TW3:
      let d = abs(a.a3I8[i].int - b.a3I8[i].int).float64
      if d > result: result = d
  elif variant == VariantInt4:
    for i in 0 ..< TW1:
      let d = abs(getInt4(a.a1I4, i) - getInt4(b.a1I4, i)).float64
      if d > result: result = d
    for i in 0 ..< TW2:
      let d = abs(getInt4(a.a2I4, i) - getInt4(b.a2I4, i)).float64
      if d > result: result = d
    for i in 0 ..< TW3:
      let d = abs(getInt4(a.a3I4, i) - getInt4(b.a3I4, i)).float64
      if d > result: result = d

proc variantName(v: int): string =
  case v
  of VariantInt8: "A_INT8_10BIT"
  of VariantInt4: "B_INT4_6BIT"
  else: "C_STOCH_2BIT"

proc variantBits(v: int): int =
  case v
  of VariantInt8: 10
  of VariantInt4: 6
  else: 2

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
  let ds = buildDataset()
  let mInit = initTernaryModel()
  let aInit = initAccState()
  var varsJson = newJArray()
  for v in [VariantInt8, VariantInt4, VariantStoch]:
    let st = oracleOneStepTrain(v, ds, mInit, aInit, 64, cfg.penalty)
    let diffs = countTritDiffs(mInit, st.mOut)
    varsJson.add %*{
      "variant": variantName(v),
      "train_bits_per_weight": variantBits(v),
      "step1_loss": st.loss,
      "step1_flips": diffs
    }
  let tmpPath = if cfg.saveModelPath.len > 0: cfg.saveModelPath else: "trabalho/selftest_ternary.i2s"
  saveI2sModel(tmpPath, mInit)
  let mLoaded = loadI2sModel(tmpPath)
  let rtDiffs = countTritDiffs(mInit, mLoaded)
  if rtDiffs != 0: fail(&"roundtrip .i2s divergiu em {rtDiffs} trits")
  let ev = oracleEvalI2sDp4a(16, ds.valX, ds.valY, mLoaded)
  let modelBytes = getFileSize(tmpPath)
  let dtMs = (epochTime() - t0) * 1000.0
  var sweepTh = newJArray()
  for pen in [0.5, 0.75, 1.0, 1.5, 2.0]:
    let eff = effectivePenalty(pen)
    doAssert eff.thA >= 1 and eff.thA <= 112 and eff.thB >= 1 and eff.thB <= 7
    sweepTh.add %*{"penalty": pen, "th_a": eff.thA, "th_a_capped": eff.thACapped,
                   "th_b": eff.thB, "th_b_capped": eff.thBCapped,
                   "pgain_c_stage0": PGainC.float64 * eff.pgainScale}
  let report = %*{
    "status": "PASS",
    "self_test_cpu": true,
    "penalty": cfg.penalty,
    "sweep_thresholds": sweepTh,
    "elapsed_ms": dtMs,
    "zero_float_weight_buffers": true,
    "variants_step1": varsJson,
    "roundtrip_trit_diffs": rtDiffs,
    "model_i2s_bytes": modelBytes,
    "sample_eval_loss": ev.loss
  }
  writeJson(cfg.outPath, report)
  echo &"[ternary_train] self-test-cpu PASS ({dtMs:.1f} ms) i2s_bytes={modelBytes} -> {cfg.outPath}"

proc runScale(cfg: RunnerConfig, dev: TDeviceInfo, devName: string,
              trainFn: TrainFn, runnerBytes, libBytes: int64) =
  ## Teste de escala: treina a rede compilada (dims por -d:) sem oráculo
  ## CPU/eval/streaming — em dezenas de milhões de pesos eles são
  ## inviáveis no host; a paridade já está provada no tamanho padrão
  ## com os mesmos kernels. Mede memória e passos/s na GPU.
  let t0 = epochTime()
  let ds = buildDataset()
  let mInit = initTernaryModel()
  let aInit = initAccState()
  let hostSetupMs = (epochTime() - t0) * 1000.0
  var variants: seq[int] = @[]
  case cfg.variantArg
  of "all": variants = @[VariantInt8, VariantInt4, VariantStoch]
  of "a": variants = @[VariantInt8]
  of "b": variants = @[VariantInt4]
  of "c": variants = @[VariantStoch]
  else: fail(&"variante invalida: {cfg.variantArg} (use all|a|b|c)")
  let eff = effectivePenalty(cfg.penalty)
  var allOk = true
  var variantsJson = newJArray()
  for v in variants:
    var m = mInit
    var a = aInit
    var r: TTrainResult
    let rc = trainFn(
      v.cint, cfg.steps.cint, cfg.batchSize.cint, NTrain.cint,
      unsafeAddr ds.trainXq8[0], unsafeAddr ds.trainXSc[0], unsafeAddr ds.trainY[0],
      addr m.w1Row[0], addr m.w2Row[0], addr m.w3Row[0],
      addr m.w2Col[0], addr m.w3Col[0],
      addr m.rs1[0], addr m.rs2[0], addr m.rs3[0],
      addr m.b1[0], addr m.b2[0], addr m.b3[0],
      (if v == VariantInt8: addr a.a1I8[0] else: nil),
      (if v == VariantInt8: addr a.a2I8[0] else: nil),
      (if v == VariantInt8: addr a.a3I8[0] else: nil),
      (if v == VariantInt4: addr a.a1I4[0] else: nil),
      (if v == VariantInt4: addr a.a2I4[0] else: nil),
      (if v == VariantInt4: addr a.a3I4[0] else: nil),
      eff.thA.cint, eff.thB.cint, eff.pgainScale.cfloat,
      addr r
    )
    let weightsRowBytes = TTotalW div 4
    let weightsColBytes = (TW2 + TW3) div 4
    let accBytes = (if v == VariantInt8: TTotalW
                    elif v == VariantInt4: TTotalW div 2 else: 0)
    let scalesBiasBytes = TTotalR * 2 + TTotalR * 4
    let stateBytes = weightsRowBytes + weightsColBytes + accBytes + scalesBiasBytes
    let bytesPerWeight = stateBytes.float64 / TTotalW.float64
    let deviceDelta = r.memFreeBeforeAlloc.int64 - r.memFreeAfterAlloc.int64
    let weightsFor10Gb = 10_000_000_000.0 / bytesPerWeight
    let estSteps10Gb = if weightsFor10Gb > 0.0:
        r.stepsPerSec.float64 * TTotalW.float64 / weightsFor10Gb else: 0.0
    let lossRed = if r.initialLoss > 0.0:
        (r.initialLoss - r.finalLoss) / r.initialLoss * 100.0 else: 0.0
    let vOk = (rc == 0 and r.ok == 1 and r.launchCount == 1 and
               r.nanOrInfCount == 0 and r.tritFlipsTotal > 0 and
               not r.initialLoss.isNaN and not r.finalLoss.isNaN and
               classify(r.initialLoss) notin {fcInf, fcNegInf} and
               classify(r.finalLoss) notin {fcInf, fcNegInf} and
               deviceDelta > 0)
    if not vOk: allOk = false
    echo &"[ternary_scale] {TIn}->{TH1}->{TH2}->{TOut} pesos={TTotalW} variante={variantName(v)} ok={vOk} loss={r.initialLoss:.4f}->{r.finalLoss:.4f} (-{lossRed:.1f}%) flips={r.tritFlipsTotal} gpu_ms={r.gpuMs:.2f} steps/s={r.stepsPerSec:.2f} estado={stateBytes}B ({bytesPerWeight:.3f} B/peso) delta_vram={deviceDelta}B"
    variantsJson.add %*{
      "variant": variantName(v),
      "ok": vOk,
      "launch_count": r.launchCount,
      "num_blocks": r.numBlocks,
      "steps": cfg.steps,
      "batch_size": cfg.batchSize,
      "trit_flips_total": r.tritFlipsTotal.int64,
      "initial_loss": r.initialLoss,
      "final_loss": r.finalLoss,
      "loss_reduction_pct": lossRed,
      "train_gpu_ms": r.gpuMs,
      "ms_per_step": (if cfg.steps > 0: r.gpuMs / cfg.steps.float64 else: 0.0),
      "steps_per_sec": r.stepsPerSec,
      "samples_per_sec": r.samplesPerSec,
      "nan_or_inf": r.nanOrInfCount,
      "last_cuda_error": r.lastCudaError,
      "memory": {
        "weights_i2s_row_bytes": weightsRowBytes,
        "weights_i2s_col_bytes": weightsColBytes,
        "accumulator_bytes": accBytes,
        "row_scales_bias_bytes": scalesBiasBytes,
        "train_state_bytes": stateBytes,
        "train_state_bytes_per_weight": bytesPerWeight,
        "device_mem_free_before_alloc_bytes": r.memFreeBeforeAlloc.int64,
        "device_mem_free_after_alloc_bytes": r.memFreeAfterAlloc.int64,
        "device_alloc_delta_bytes": deviceDelta,
        "device_delta_note": "delta inclui dataset, ativações e buffers de treino além do estado"
      },
      "extrapolation_10gb_estimate": {
        "basis": "estimativa linear a partir do bytes/peso e steps/s medidos; nao e medicao",
        "weights_fitting_10gb": weightsFor10Gb.int64,
        "estimated_steps_per_sec_at_10gb": estSteps10Gb,
        "estimated_seconds_per_step_at_10gb": (if estSteps10Gb > 0.0: 1.0 / estSteps10Gb else: 0.0)
      }
    }
  let report = %*{
    "status": (if allOk: "PASS" else: "FAIL"),
    "mode": "scale",
    "timestamp": now().format("yyyy-MM-dd'T'HH:mm:sszzz"),
    "zero_float_weight_buffers": true,
    "zero_adam_fp32": true,
    "zero_ptq_baseline": true,
    "topology": &"{TIn}->{TH1}->{TH2}->{TOut}",
    "total_weights": TTotalW,
    "total_rows": TTotalR,
    "weights_vs_default_102400_x": TTotalW.float64 / 102400.0,
    "host_setup_ms": hostSetupMs,
    "artifacts": {"runner_bytes": runnerBytes, "lib_bytes": libBytes},
    "device": {
      "name": devName,
      "cc_major": dev.ccMajor,
      "cc_minor": dev.ccMinor,
      "sm_count": dev.smCount,
      "vram_bytes": dev.vramBytes.int64,
      "cooperative_launch_supported": (dev.cooperativeLaunchSupported == 1),
      "train_max_blocks_per_sm": dev.trainMaxBlocksPerSm
    },
    "variants": variantsJson
  }
  writeJson(cfg.outPath, report)
  echo &"[ternary_scale] relatorio salvo: {cfg.outPath}"
  if not allOk: quit(1)

proc main() =
  let cfg = parseCli()
  if cfg.selfTestCpu:
    runSelfTestCpu(cfg)
    return

  if not fileExists(cfg.libPath): fail(&"biblioteca CUDA nao encontrada: {cfg.libPath}")
  let lib = loadLib(cfg.libPath)
  if lib == nil: fail(&"falha ao carregar biblioteca: {cfg.libPath}")
  defer: unloadLib(lib)

  let probeFn = cast[ProbeFn](lib.symAddr("ternary_probe_device"))
  let trainFn = cast[TrainFn](lib.symAddr("ternary_train_persistent"))
  let evalFn = cast[EvalFn](lib.symAddr("ternary_eval_i2s_dp4a"))
  let streamFn = cast[StreamFn](lib.symAddr("ternary_bench_stream_dp4a"))
  if probeFn == nil or trainFn == nil or evalFn == nil or streamFn == nil:
    fail("simbolos CUDA ausentes em libgpu_resident.so")

  var dev: TDeviceInfo
  if probeFn(addr dev) != 0: fail(&"ternary_probe_device falhou cuda_err={dev.lastCudaError}")
  let devName = cNameToString(dev.name)
  let runnerPath = getAppFilename()
  let runnerBytes = if runnerPath.len > 0 and fileExists(runnerPath): getFileSize(runnerPath) else: 0'i64
  let libBytes = getFileSize(cfg.libPath)
  echo &"[ternary_train] GPU: {devName} CC={dev.ccMajor}.{dev.ccMinor} SMs={dev.smCount} VRAM={dev.vramBytes div (1024*1024)}MB coop={dev.cooperativeLaunchSupported} train_bpsm={dev.trainMaxBlocksPerSm}"
  echo &"[ternary_train] binarios: runner={runnerBytes} bytes, lib={libBytes} bytes"
  if dev.cooperativeLaunchSupported == 0: fail("GPU nao suporta cudaLaunchCooperativeKernel")

  if cfg.scale:
    runScale(cfg, dev, devName, trainFn, runnerBytes, libBytes)
    return

  let ds = buildDataset()
  let mInit = initTernaryModel()
  let aInit = initAccState()
  var variants: seq[int] = @[]
  case cfg.variantArg
  of "all": variants = @[VariantInt8, VariantInt4, VariantStoch]
  of "a": variants = @[VariantInt8]
  of "b": variants = @[VariantInt4]
  of "c": variants = @[VariantStoch]
  else: fail(&"variante invalida: {cfg.variantArg} (use all|a|b|c)")

  var allOk = true
  var bestIdx = 0
  var bestRed = -1e300
  var bestModel: TernaryModel
  var variantsJson = newJArray()

  let penalties = if cfg.sweep: @[0.5, 0.75, 1.0, 1.5, 2.0] else: @[cfg.penalty]
  var points: seq[tuple[v: int, penalty: float64]] = @[]
  for v in variants:
    for pen in penalties:
      points.add (v: v, penalty: pen)

  for idx, pt in points:
    let v = pt.v
    let penalty = pt.penalty
    let eff = effectivePenalty(penalty)
    # 1. Paridade 1-Step GPU vs Oraculo CPU FP64 (trits + acumuladores + loss)
    var m1 = mInit
    var a1 = aInit
    var r1: TTrainResult
    let rc1 = trainFn(
      v.cint, 1.cint, cfg.batchSize.cint, NTrain.cint,
      unsafeAddr ds.trainXq8[0], unsafeAddr ds.trainXSc[0], unsafeAddr ds.trainY[0],
      addr m1.w1Row[0], addr m1.w2Row[0], addr m1.w3Row[0],
      addr m1.w2Col[0], addr m1.w3Col[0],
      addr m1.rs1[0], addr m1.rs2[0], addr m1.rs3[0],
      addr m1.b1[0], addr m1.b2[0], addr m1.b3[0],
      (if v == VariantInt8: addr a1.a1I8[0] else: nil),
      (if v == VariantInt8: addr a1.a2I8[0] else: nil),
      (if v == VariantInt8: addr a1.a3I8[0] else: nil),
      (if v == VariantInt4: addr a1.a1I4[0] else: nil),
      (if v == VariantInt4: addr a1.a2I4[0] else: nil),
      (if v == VariantInt4: addr a1.a3I4[0] else: nil),
      eff.thA.cint, eff.thB.cint, eff.pgainScale.cfloat,
      addr r1
    )
    let o1 = oracleOneStepTrain(v, ds, mInit, aInit, cfg.batchSize, penalty)
    let tritDiffs1 = countTritDiffs(m1, o1.mOut)
    let accDiff1 = maxAccDiff(v, a1, o1.accOut)
    let lossDiff1 = abs(r1.initialLoss.float64 - o1.loss)
    let p1Ok = (rc1 == 0 and r1.ok == 1 and r1.launchCount == 1 and r1.nanOrInfCount == 0 and
                tritDiffs1 == 0 and accDiff1 <= TolLInf and lossDiff1 <= TolLInf)
    if not p1Ok: allOk = false

    # 2. Treino completo N passos em 1 UNICO launch cooperativo (zero pesos float!)
    var mFull = mInit
    var aFull = aInit
    var rFull: TTrainResult
    let rcF = trainFn(
      v.cint, cfg.steps.cint, cfg.batchSize.cint, NTrain.cint,
      unsafeAddr ds.trainXq8[0], unsafeAddr ds.trainXSc[0], unsafeAddr ds.trainY[0],
      addr mFull.w1Row[0], addr mFull.w2Row[0], addr mFull.w3Row[0],
      addr mFull.w2Col[0], addr mFull.w3Col[0],
      addr mFull.rs1[0], addr mFull.rs2[0], addr mFull.rs3[0],
      addr mFull.b1[0], addr mFull.b2[0], addr mFull.b3[0],
      (if v == VariantInt8: addr aFull.a1I8[0] else: nil),
      (if v == VariantInt8: addr aFull.a2I8[0] else: nil),
      (if v == VariantInt8: addr aFull.a3I8[0] else: nil),
      (if v == VariantInt4: addr aFull.a1I4[0] else: nil),
      (if v == VariantInt4: addr aFull.a2I4[0] else: nil),
      (if v == VariantInt4: addr aFull.a3I4[0] else: nil),
      eff.thA.cint, eff.thB.cint, eff.pgainScale.cfloat,
      addr rFull
    )
    var evLogits = newSeq[cfloat](NVal * TOut)
    var evRes: TEvalResult
    let evRc = evalFn(
      NVal.cint, 10.cint, unsafeAddr ds.valX[0], unsafeAddr ds.valY[0],
      unsafeAddr mFull.w1Row[0], unsafeAddr mFull.w2Row[0], unsafeAddr mFull.w3Row[0],
      unsafeAddr mFull.rs1[0], unsafeAddr mFull.rs2[0], unsafeAddr mFull.rs3[0],
      unsafeAddr mFull.b1[0], unsafeAddr mFull.b2[0], unsafeAddr mFull.b3[0],
      addr evLogits[0], addr evRes
    )
    let lossRed = if rFull.initialLoss > 0.0: (rFull.initialLoss - rFull.finalLoss) / rFull.initialLoss * 100.0 else: 0.0
    let vOk = (p1Ok and rcF == 0 and rFull.ok == 1 and rFull.launchCount == 1 and evRc == 0 and evRes.ok == 1)
    if not vOk: allOk = false
    if lossRed > bestRed:
      bestRed = lossRed
      bestIdx = idx
      bestModel = mFull

    let bitsW = variantBits(v)
    echo &"[ternary_train] Variante {variantName(v)} penalty={penalty} thA={eff.thA} thB={eff.thB} ({bitsW}b/peso treino, 2b/peso inf): ok={vOk} launches={rFull.launchCount} blocks={rFull.numBlocks} flips={rFull.tritFlipsTotal} loss={rFull.initialLoss:.4f}->{rFull.finalLoss:.4f} (-{lossRed:.1f}%) val_loss={evRes.loss:.4f} val_acc={evRes.accuracy*100.0:.2f}% gpu_ms={rFull.gpuMs:.2f} steps/s={rFull.stepsPerSec:.1f} | p1_trit_diff={tritDiffs1} p1_acc_diff={accDiff1:.1f} p1_loss_diff={lossDiff1:.3e}"
    variantsJson.add %*{
      "variant": variantName(v),
      "penalty": penalty,
      "effective_threshold_a": eff.thA,
      "threshold_a_capped": eff.thACapped,
      "effective_threshold_b": eff.thB,
      "threshold_b_capped": eff.thBCapped,
      "effective_threshold": (if v == VariantInt8: eff.thA elif v == VariantInt4: eff.thB else: 0),
      "threshold_capped": (if v == VariantInt8: eff.thACapped elif v == VariantInt4: eff.thBCapped else: false),
      "pgain_c_stage0": PGainC.float64 * eff.pgainScale,
      "ok": vOk,
      "train_bits_per_weight_logical": bitsW,
      "train_bytes_per_weight_logical": bitsW.float64 / 8.0,
      "infer_bits_per_weight": 2,
      "infer_bytes_per_weight": 0.25,
      "step1_parity": {
        "ok": p1Ok,
        "launch_count": r1.launchCount,
        "trit_diffs": tritDiffs1,
        "acc_l_inf": accDiff1,
        "loss_gpu": r1.initialLoss,
        "loss_cpu_fp64": o1.loss,
        "loss_abs_diff": lossDiff1
      },
      "launch_count": rFull.launchCount,
      "num_blocks": rFull.numBlocks,
      "steps": cfg.steps,
      "batch_size": cfg.batchSize,
      "trit_flips_total": rFull.tritFlipsTotal.int64,
      "initial_loss": rFull.initialLoss,
      "final_loss": rFull.finalLoss,
      "loss_reduction_pct": lossRed,
      "val_loss": evRes.loss,
      "val_accuracy": evRes.accuracy,
      "train_gpu_ms": rFull.gpuMs,
      "steps_per_sec": rFull.stepsPerSec,
      "samples_per_sec": rFull.samplesPerSec,
      "nan_or_inf": rFull.nanOrInfCount + evRes.nanOrInfCount,
      "last_cuda_error": rFull.lastCudaError
    }

  # 3. Exportar melhor modelo (.i2s I2S2), fazer ROUNDTRIP em disco e validar paridade FP64
  saveI2sModel(cfg.saveModelPath, bestModel)
  let i2sBytes = getFileSize(cfg.saveModelPath)
  let mDisk = loadI2sModel(cfg.saveModelPath)
  let rtDiffs = countTritDiffs(bestModel, mDisk)
  var inferLogits = newSeq[cfloat](NVal * TOut)
  var inferRes: TEvalResult
  let inferRc = evalFn(
    NVal.cint, cfg.benchRepeats.cint, unsafeAddr ds.valX[0], unsafeAddr ds.valY[0],
    unsafeAddr mDisk.w1Row[0], unsafeAddr mDisk.w2Row[0], unsafeAddr mDisk.w3Row[0],
    unsafeAddr mDisk.rs1[0], unsafeAddr mDisk.rs2[0], unsafeAddr mDisk.rs3[0],
    unsafeAddr mDisk.b1[0], unsafeAddr mDisk.b2[0], unsafeAddr mDisk.b3[0],
    addr inferLogits[0], addr inferRes
  )
  let oEv = oracleEvalI2sDp4a(NVal, ds.valX, ds.valY, mDisk)
  var inferMaxDiff = 0.0
  var inferTop1 = 0
  var inferBad = 0
  for s in 0 ..< NVal:
    let off = s * TOut
    var gb = -1e300; var gi = 0
    var rb = -1e300; var ri = 0
    for c in 0 ..< TOut:
      let gv = inferLogits[off + c].float64
      let rv = oEv.logits[off + c]
      if gv.isNaN or classify(gv) in {fcInf, fcNegInf}: inc inferBad; continue
      let d = abs(gv - rv)
      if d > inferMaxDiff: inferMaxDiff = d
      if gv > gb: gb = gv; gi = c
      if rv > rb: rb = rv; ri = c
    if gi == ri: inc inferTop1

  let inferOk = (inferRc == 0 and inferRes.ok == 1 and rtDiffs == 0 and
                 inferBad == 0 and inferTop1 == NVal and inferMaxDiff <= TolLInf)
  let bestQualOk = (bestRed >= 80.0)
  if not inferOk or not bestQualOk: allOk = false
  echo &"[ternary_train] Melhor variante: {variantName(points[bestIdx].v)} (-{bestRed:.1f}% loss) | meta>=80%: {bestQualOk}"
  echo &"[ternary_train] Inferencia I2_S_DP4A (roundtrip disco): ok={inferOk} parity={inferTop1}/{NVal} L_inf={inferMaxDiff:.3e} avg_us={inferRes.avgUs:.1f} p99_us={inferRes.p99Us:.1f} max_us={inferRes.maxUs:.1f} n_reps={inferRes.repeats} inf/s={inferRes.inferencesPerSec:.0f} model_i2s={i2sBytes} bytes"

  # 4. Benchmark de streaming uncached I2_S_DP4A (8192x8192, pool 268.4 MB)
  var stRes: TStreamResult
  let stRc = streamFn(10.cint, addr stRes)
  if stRc != 0 or stRes.ok != 1: allOk = false
  echo &"[ternary_train] Streaming I2_S_DP4A (8192x8192, pool={stRes.poolBytes.float64/1e6:.1f}MB): ok={stRes.ok==1} avg_us={stRes.avgUs:.1f} p99_us={stRes.p99Us:.1f} max_us={stRes.maxUs:.1f} GB/s={stRes.gbPerS:.1f} GW/s={stRes.gwPerS:.1f}"

  var peaksJson = newJArray()
  for v in variants:
    var peakPen = 0.0
    var peakAcc = -1.0
    var accAt1 = 0.0
    for entry in variantsJson:
      if entry["variant"].getStr() == variantName(v):
        let acc = entry["val_accuracy"].getFloat()
        if acc > peakAcc:
          peakAcc = acc
          peakPen = entry["penalty"].getFloat()
        if abs(entry["penalty"].getFloat() - 1.0) < 1e-9:
          accAt1 = acc
    peaksJson.add %*{
      "variant": variantName(v),
      "peak_penalty": peakPen,
      "peak_val_accuracy": peakAcc,
      "val_accuracy_at_penalty_1": accAt1
    }

  let report = %*{
    "status": (if allOk: "PASS" else: "FAIL"),
    "sweep": cfg.sweep,
    "penalty_grid": penalties,
    "points_total": points.len,
    "peaks": peaksJson,
    "timestamp": now().format("yyyy-MM-dd'T'HH:mm:sszzz"),
    "zero_float_weight_buffers": true,
    "zero_adam_fp32": true,
    "zero_ptq_baseline": true,
    "topology": &"{TIn}->{TH1}->{TH2}->{TOut}",
    "total_weights": TTotalW,
    "total_rows": TTotalR,
    "artifacts": {
      "runner_bytes": runnerBytes,
      "lib_bytes": libBytes,
      "model_i2s_bytes": i2sBytes,
      "header_bytes": 20,
      "row_scales_fp16_bytes": (TTotalR * 2),
      "biases_fp32_bytes": (TTotalR * 4),
      "weights_i2s_bytes": (TTotalW div 4)
    },
    "device": {
      "name": devName,
      "cc_major": dev.ccMajor,
      "cc_minor": dev.ccMinor,
      "sm_count": dev.smCount,
      "vram_bytes": dev.vramBytes.int64,
      "cooperative_launch_supported": (dev.cooperativeLaunchSupported == 1),
      "train_max_blocks_per_sm": dev.trainMaxBlocksPerSm
    },
    "variants": variantsJson,
    "best_variant": variantName(points[bestIdx].v),
    "best_loss_reduction_pct": bestRed,
    "quality_target_80pct_met": bestQualOk,
    "exported_inference_i2s_dp4a": {
      "ok": inferOk,
      "roundtrip_trit_diffs": rtDiffs,
      "parity_top1_exact": inferTop1,
      "parity_total": NVal,
      "l_inf": inferMaxDiff,
      "val_loss": inferRes.loss,
      "val_accuracy": inferRes.accuracy,
      "avg_us": inferRes.avgUs,
      "p99_us": inferRes.p99Us,
      "max_us": inferRes.maxUs,
      "repeats": inferRes.repeats,
      "inferences_per_sec": inferRes.inferencesPerSec,
      "nan_or_inf": inferRes.nanOrInfCount + inferBad,
      "last_cuda_error": inferRes.lastCudaError
    },
    "streaming_i2s_dp4a": {
      "ok": (stRes.ok == 1),
      "rows": stRes.rows,
      "cols": stRes.cols,
      "pool_bytes": stRes.poolBytes.int64,
      "repeats": stRes.repeats,
      "avg_us": stRes.avgUs,
      "p99_us": stRes.p99Us,
      "max_us": stRes.maxUs,
      "gb_per_s": stRes.gbPerS,
      "gw_per_s": stRes.gwPerS,
      "nan_or_inf": stRes.nanOrInfCount,
      "last_cuda_error": stRes.lastCudaError
    }
  }
  writeJson(cfg.outPath, report)
  echo &"[ternary_train] relatorio salvo: {cfg.outPath}"
  if not allOk: quit(1)

main()
