## cublaslt_matmul — matmul cuBLASLt em Nim puro via dynlib (sem .cu,
## sem cabeçalho C no build), provado contra oráculo CPU em Nim.
##
## Roda FP16 (acumulação FP32) e INT8 (acumulação INT32) na GPU:
## conferência elemento a elemento em 64x64x64 contra oráculo e
## medição em 4096x4096x4096 com aquecimento + repetições (mediana).
## É a régua honesta da biblioteca da Nvidia contra o streaming
## ternário I2_S_DP4A; o caminho ternário não é tocado.
##
## Layouts: tenta combinações (transposição/ordem de memória/tipo de
## escala) em ordem fixa até uma passar na conferência contra o
## oráculo; cada recusa fica registrada com o código de status medido.
## Se um tipo for recusado em todas, ele é declarado não suportado
## com os erros medidos — nenhum número é inventado.
##
## Constantes de enum conferidas em fonte primária (bindings gerados
## do cabeçalho oficial, docs.rs kn-cuda-sys 0.7.3, gerados por
## bindgen de cublasLt.h/cublas_api.h/library_types.h):
##   cublasComputeType_t: COMPUTE_32F=68, COMPUTE_32I=72
##   cudaDataType_t: R_32F=0, R_16F=2, R_8I=3, R_32I=10
##   cublasOperation_t: OP_N=0, OP_T=1
##   cublasLtMatmulDescAttributes_t: TRANSA=3, TRANSB=4
##   cublasLtMatrixLayoutAttribute_t: ORDER=1 (default COL=0)
##   cublasLtOrder_t: COL=0, ROW=1
##   cublasLtMatmulPreferenceAttributes_t: MAX_WORKSPACE_BYTES=1
##   cublasStatus_t: SUCCESS=0, INVALID_VALUE=7, NOT_SUPPORTED=15
##   cudaMemcpyKind: HostToDevice=1, DeviceToHost=2
##   cublasLtMatmulAlgo_t = 8 x uint64 (64 bytes);
##   cublasLtMatmulHeuristicResult_t = algo + workspaceSize(size_t) +
##     state(cublasStatus_t) + wavesCount(float) + reserved[4] (96 B)
##
## Uso:
##   nim c -d:release --mm:orc -o:build/cublaslt_matmul resident/cublaslt_matmul.nim
##   ./build/cublaslt_matmul --self-test-cpu [--out metrics_cublaslt.json]
##   ./build/cublaslt_matmul [--out metrics_cublaslt.json]  # no Kaggle
##
## Saída: resumo no stdout + metrics_cublaslt.json. Exit 0 só com
## PASS (FP16 conferido e medido; INT8 medido ou declarado recusado
## com erro medido).

import std/[algorithm, dynlib, json, math, monotimes, os, strformat,
            strutils, times]

# ---------------------------------------------------------------------------
# Constantes verificadas (ver cabeçalho)
# ---------------------------------------------------------------------------

const
  Compute32F = 68'i32
  Compute32I = 72'i32
  DataR32F = 0'i32
  DataR16F = 2'i32
  DataR8I = 3'i32
  DataR32I = 10'i32
  OpN = 0'i32
  OpT = 1'i32
  DescTransA = 3'i32
  DescTransB = 4'i32
  LayoutOrder = 1'i32
  OrderCol = 0'i32
  OrderRow = 1'i32
  PrefMaxWorkspace = 1'i32
  MemcpyH2D = 1'i32
  MemcpyD2H = 2'i32

  CheckN = 64
  BenchN = 4096
  WarmupReps = 5
  TimedReps = 30
  WorkspaceBytes = 32 * 1024 * 1024
  Fp16RelTol = 0.01

type
  HeuristicResult = object
    algo: array[8, uint64]
    workspaceSize: csize_t
    state: cint
    wavesCount: cfloat
    reserved: array[4, cint]

# ---------------------------------------------------------------------------
# RNG determinístico + FP16 (encode/decode em Nim puro)
# ---------------------------------------------------------------------------

type Rng = object
  state: uint64

proc nextU64(r: var Rng): uint64 =
  var x = r.state
  x = x xor (x shr 12)
  x = x xor (x shl 25)
  x = x xor (x shr 27)
  r.state = x
  x * 0x2545F4914F6CDD1D'u64

proc nextUnit(r: var Rng): float64 =
  ## Uniforme em [0, 1).
  float64(r.nextU64() shr 11) / 9007199254740992.0

proc nextRange(r: var Rng, lo, hi: int): int =
  lo + int(r.nextU64() mod uint64(hi - lo + 1))

proc f32ToHalfBits(f: float32): uint16 =
  let bits = cast[uint32](f)
  let sign = uint16((bits shr 16) and 0x8000'u32)
  let exp = int((bits shr 23) and 0xFF'u32) - 127
  let frac = bits and 0x7FFFFF'u32
  if exp >= 16:
    return sign or 0x7C00'u16 # inf (valores de entrada são pequenos)
  if exp < -24:
    return sign
  if exp < -14:
    # Subnormal half: desloca mantissa com bit implícito.
    let m = frac or 0x800000'u32
    let shift = (-14 - exp)
    var half = m shr uint32(shift + 13)
    let rem = m and ((1'u32 shl uint32(shift + 13)) - 1'u32)
    let halfway = 1'u32 shl uint32(shift + 12)
    if rem > halfway or (rem == halfway and (half and 1'u32) == 1'u32):
      half += 1'u32
    return sign or uint16(half)
  var half = uint32(exp + 15) shl 10 or (frac shr 13)
  let rem = frac and 0x1FFF'u32
  if rem > 0x1000'u32 or (rem == 0x1000'u32 and (half and 1'u32) == 1'u32):
    half += 1'u32
  sign or uint16(half)

proc halfBitsToF32(h: uint16): float32 =
  let sign = uint32(h and 0x8000'u16) shl 16
  let exp = int((h shr 10) and 0x1F'u16)
  let frac = uint32(h and 0x3FF'u16)
  var bits: uint32
  if exp == 0:
    if frac == 0:
      bits = sign
    else:
      # Subnormal: normaliza.
      var e = -14
      var m = frac
      while (m and 0x400'u32) == 0:
        m = m shl 1
        e -= 1
      m = m and 0x3FF'u32
      bits = sign or (uint32(e + 127) shl 23) or (m shl 13)
  elif exp == 31:
    bits = sign or 0x7F800000'u32 or (frac shl 13)
  else:
    bits = sign or (uint32(exp - 15 + 127) shl 23) or (frac shl 13)
  cast[float32](bits)

# ---------------------------------------------------------------------------
# Oráculo CPU + layouts de armazenamento
# ---------------------------------------------------------------------------

proc oracleF64(a, b: seq[float64], m, n, k: int): seq[float64] =
  ## A (m x k) e B (k x n) lógicos row-major -> C (m x n) row-major.
  result = newSeq[float64](m * n)
  for i in 0 ..< m:
    for kk in 0 ..< k:
      let aik = a[i * k + kk]
      if aik == 0.0: continue
      for j in 0 ..< n:
        result[i * n + j] += aik * b[kk * n + j]

proc oracleI64(a, b: seq[int], m, n, k: int): seq[int64] =
  result = newSeq[int64](m * n)
  for i in 0 ..< m:
    for kk in 0 ..< k:
      let aik = int64(a[i * k + kk])
      if aik == 0: continue
      for j in 0 ..< n:
        result[i * n + j] += aik * int64(b[kk * n + j])

proc storageDims(rows, cols: int, trans: bool): tuple[srows, scols: int] =
  if trans: (cols, rows) else: (rows, cols)

proc fillStorage[T](rows, cols: int, trans: bool, order: int32,
                    get: proc(i, j: int): T {.closure.}): seq[T] =
  ## Matriz lógica (rows x cols); armazenamento é ela mesma ou a
  ## transposta (trans), em ordem col-major ou row-major, ld justo.
  let (srows, scols) = storageDims(rows, cols, trans)
  let ld = if order == OrderCol: srows else: scols
  result = newSeq[T](srows * scols)
  for sc in 0 ..< scols:
    for sr in 0 ..< srows:
      let (i, j) = if trans: (sc, sr) else: (sr, sc)
      let idx = if order == OrderCol: sc * ld + sr else: sr * ld + sc
      result[idx] = get(i, j)

proc readStorage[T](storage: seq[T], rows, cols: int,
                    order: int32): seq[T] =
  ## Armazenamento (sem transposição na saída) -> lógico row-major.
  let ld = if order == OrderCol: rows else: cols
  result = newSeq[T](rows * cols)
  for j in 0 ..< cols:
    for i in 0 ..< rows:
      let idx = if order == OrderCol: j * ld + i else: i * ld + j
      result[i * cols + j] = storage[idx]

proc median(xs: seq[float64]): float64 =
  var s = xs
  s.sort()
  let mid = s.len div 2
  if s.len mod 2 == 1: s[mid] else: (s[mid - 1] + s[mid]) / 2.0

proc tflops(m, n, k: int, medianMs: float64): float64 =
  2.0 * float64(m) * float64(n) * float64(k) / (medianMs / 1000.0) / 1e12

proc relErr(got, refVal: float64): float64 =
  ## Erro relativo com piso 1,0 no denominador (declarado nas métricas):
  ## referência perto de zero não infla o erro de um resultado certo.
  abs(got - refVal) / max(abs(refVal), 1.0)

proc roundTo(x: float64, places: int): float64 =
  let p = pow(10.0, float64(places))
  round(x * p) / p

# ---------------------------------------------------------------------------
# dynlib: cudart + cuBLASLt (+ driver só para nome/CC da GPU)
# ---------------------------------------------------------------------------

type
  FnMalloc = proc(p: ptr pointer, size: csize_t): cint {.cdecl.}
  FnFree = proc(p: pointer): cint {.cdecl.}
  FnMemcpy = proc(dst, src: pointer, count: csize_t, kind: cint): cint {.cdecl.}
  FnSync = proc(): cint {.cdecl.}
  FnIntPtr = proc(p: ptr cint): cint {.cdecl.}
  FnSetDevice = proc(dev: cint): cint {.cdecl.}
  FnErrStr = proc(err: cint): cstring {.cdecl.}
  FnEventCreate = proc(p: ptr pointer): cint {.cdecl.}
  FnEventRecord = proc(ev, stream: pointer): cint {.cdecl.}
  FnEventSync = proc(ev: pointer): cint {.cdecl.}
  FnEventElapsed = proc(p: ptr cfloat, a, b: pointer): cint {.cdecl.}
  FnEventDestroy = proc(ev: pointer): cint {.cdecl.}

  FnLtCreate = proc(h: ptr pointer): cint {.cdecl.}
  FnLtDestroy = proc(h: pointer): cint {.cdecl.}
  FnLtVersion = proc(): csize_t {.cdecl.}
  FnDescCreate = proc(d: ptr pointer, compute, scale: cint): cint {.cdecl.}
  FnDescSetAttr = proc(d: pointer, attr: cint, val: pointer,
                       size: csize_t): cint {.cdecl.}
  FnLayoutCreate = proc(l: ptr pointer, dtype: cint, rows, cols: uint64,
                        ld: int64): cint {.cdecl.}
  FnLayoutSetAttr = proc(l: pointer, attr: cint, val: pointer,
                         size: csize_t): cint {.cdecl.}
  FnPrefCreate = proc(p: ptr pointer): cint {.cdecl.}
  FnPrefSetAttr = proc(p: pointer, attr: cint, val: pointer,
                       size: csize_t): cint {.cdecl.}
  FnHeuristic = proc(h, desc, la, lb, lc, ld, pref: pointer,
                     requested: cint, results: pointer,
                     returned: ptr cint): cint {.cdecl.}
  FnMatmul = proc(h, desc, alpha, a, la, b, lb, beta, c, lc, d, ld,
                  algo, workspace: pointer, workspaceSize: csize_t,
                  stream: pointer): cint {.cdecl.}

  FnCuInit = proc(flags: cuint): cint {.cdecl.}
  FnCuCount = proc(p: ptr cint): cint {.cdecl.}
  FnCuGet = proc(dev: ptr cint, idx: cint): cint {.cdecl.}
  FnCuName = proc(buf: cstring, len: cint, dev: cint): cint {.cdecl.}
  FnCuAttr = proc(p: ptr cint, attr: cint, dev: cint): cint {.cdecl.}

  Api = object
    cudaMalloc: FnMalloc
    cudaFree: FnFree
    cudaMemcpy: FnMemcpy
    cudaDeviceSynchronize: FnSync
    cudaGetDeviceCount: FnIntPtr
    cudaSetDevice: FnSetDevice
    cudaGetLastError: proc(): cint {.cdecl.}
    cudaGetErrorString: FnErrStr
    cudaRuntimeGetVersion: FnIntPtr
    cudaEventCreate: FnEventCreate
    cudaEventRecord: FnEventRecord
    cudaEventSynchronize: FnEventSync
    cudaEventElapsedTime: FnEventElapsed
    cudaEventDestroy: FnEventDestroy
    ltCreate: FnLtCreate
    ltDestroy: FnLtDestroy
    ltGetVersion: FnLtVersion
    descCreate: FnDescCreate
    descSetAttr: FnDescSetAttr
    descDestroy: FnLtDestroy
    layoutCreate: FnLayoutCreate
    layoutSetAttr: FnLayoutSetAttr
    layoutDestroy: FnLtDestroy
    prefCreate: FnPrefCreate
    prefSetAttr: FnPrefSetAttr
    prefDestroy: FnLtDestroy
    heuristic: FnHeuristic
    matmul: FnMatmul
    cudartPath: string
    ltPath: string

proc tryLoad(candidates: openArray[string]): tuple[handle: LibHandle, path: string] =
  for cand in candidates:
    let h = loadLib(cand)
    if h != nil:
      return (h, cand)
  (nil, "")

proc sym[T](handle: LibHandle, name: string, missing: var seq[string]): T =
  let p = symAddr(handle, cstring(name))
  if p == nil:
    missing.add name
    return nil
  cast[T](p)

proc loadApi(): tuple[api: Api, error: string] =
  var api: Api
  let (cudart, cudartPath) = tryLoad([
    "/usr/local/cuda/lib64/libcudart.so.13",
    "/usr/local/cuda/lib64/libcudart.so",
    "libcudart.so.13", "libcudart.so"])
  if cudart == nil:
    return (api, "libcudart não carregável nos caminhos padrão")
  let (lt, ltPath) = tryLoad([
    "/usr/local/cuda/lib64/libcublasLt.so.13",
    "/usr/local/cuda/lib64/libcublasLt.so",
    "libcublasLt.so.13", "libcublasLt.so"])
  if lt == nil:
    return (api, "libcublasLt não carregável nos caminhos padrão")
  api.cudartPath = cudartPath
  api.ltPath = ltPath
  var missing: seq[string] = @[]
  api.cudaMalloc = sym[FnMalloc](cudart, "cudaMalloc", missing)
  api.cudaFree = sym[FnFree](cudart, "cudaFree", missing)
  api.cudaMemcpy = sym[FnMemcpy](cudart, "cudaMemcpy", missing)
  api.cudaDeviceSynchronize = sym[FnSync](cudart, "cudaDeviceSynchronize", missing)
  api.cudaGetDeviceCount = sym[FnIntPtr](cudart, "cudaGetDeviceCount", missing)
  api.cudaSetDevice = sym[FnSetDevice](cudart, "cudaSetDevice", missing)
  api.cudaGetLastError = sym[proc(): cint {.cdecl.}](cudart, "cudaGetLastError", missing)
  api.cudaGetErrorString = sym[FnErrStr](cudart, "cudaGetErrorString", missing)
  api.cudaRuntimeGetVersion = sym[FnIntPtr](cudart, "cudaRuntimeGetVersion", missing)
  api.cudaEventCreate = sym[FnEventCreate](cudart, "cudaEventCreate", missing)
  api.cudaEventRecord = sym[FnEventRecord](cudart, "cudaEventRecord", missing)
  api.cudaEventSynchronize = sym[FnEventSync](cudart, "cudaEventSynchronize", missing)
  api.cudaEventElapsedTime = sym[FnEventElapsed](cudart, "cudaEventElapsedTime", missing)
  api.cudaEventDestroy = sym[FnEventDestroy](cudart, "cudaEventDestroy", missing)
  api.ltCreate = sym[FnLtCreate](lt, "cublasLtCreate", missing)
  api.ltDestroy = sym[FnLtDestroy](lt, "cublasLtDestroy", missing)
  api.ltGetVersion = sym[FnLtVersion](lt, "cublasLtGetVersion", missing)
  api.descCreate = sym[FnDescCreate](lt, "cublasLtMatmulDescCreate", missing)
  api.descSetAttr = sym[FnDescSetAttr](lt, "cublasLtMatmulDescSetAttribute", missing)
  api.descDestroy = sym[FnLtDestroy](lt, "cublasLtMatmulDescDestroy", missing)
  api.layoutCreate = sym[FnLayoutCreate](lt, "cublasLtMatrixLayoutCreate", missing)
  api.layoutSetAttr = sym[FnLayoutSetAttr](lt, "cublasLtMatrixLayoutSetAttribute", missing)
  api.layoutDestroy = sym[FnLtDestroy](lt, "cublasLtMatrixLayoutDestroy", missing)
  api.prefCreate = sym[FnPrefCreate](lt, "cublasLtMatmulPreferenceCreate", missing)
  api.prefSetAttr = sym[FnPrefSetAttr](lt, "cublasLtMatmulPreferenceSetAttribute", missing)
  api.prefDestroy = sym[FnLtDestroy](lt, "cublasLtMatmulPreferenceDestroy", missing)
  api.heuristic = sym[FnHeuristic](lt, "cublasLtMatmulAlgoGetHeuristic", missing)
  api.matmul = sym[FnMatmul](lt, "cublasLtMatmul", missing)
  if missing.len > 0:
    return (api, "símbolos não resolvidos: " & missing.join(", "))
  (api, "")

proc gpuInfo(): tuple[name: string, ccMajor, ccMinor, count: int] =
  result = ("?", -1, -1, 0)
  let (drv, _) = tryLoad(["libcuda.so.1", "/usr/lib64-nvidia/libcuda.so.1",
                          "/usr/local/cuda/lib64/stubs/libcuda.so"])
  if drv == nil: return
  var missing: seq[string] = @[]
  let cuInit = sym[FnCuInit](drv, "cuInit", missing)
  let cuCount = sym[FnCuCount](drv, "cuDeviceGetCount", missing)
  let cuGet = sym[FnCuGet](drv, "cuDeviceGet", missing)
  let cuName = sym[FnCuName](drv, "cuDeviceGetName", missing)
  let cuAttr = sym[FnCuAttr](drv, "cuDeviceGetAttribute", missing)
  if cuInit == nil or cuCount == nil: return
  if cuInit(0) != 0: return
  var count: cint = 0
  if cuCount(addr count) != 0: return
  result.count = count.int
  if count <= 0: return
  var dev: cint = 0
  if cuGet != nil: discard cuGet(addr dev, 0)
  if cuName != nil:
    var buf = newString(256)
    if cuName(cstring(buf), 256, dev) == 0:
      result.name = $cstring(buf)
  if cuAttr != nil:
    var v: cint = 0
    # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR=75, MINOR=76.
    if cuAttr(addr v, 75, dev) == 0: result.ccMajor = v.int
    if cuAttr(addr v, 76, dev) == 0: result.ccMinor = v.int

# ---------------------------------------------------------------------------
# Caso (FP16 ou INT8): tentativa de layout -> conferência -> medição
# ---------------------------------------------------------------------------

type
  CaseKind = enum ckFp16, ckInt8

  LayoutAttempt = object
    transA, transB: bool
    orderA, orderB, orderD: int32
    scaleType: int32

  CaseData = object
    # Lógicos row-major do tamanho de conferência e do tamanho grande.
    checkA64: seq[float64]
    checkB64: seq[float64]
    checkAI: seq[int]
    checkBI: seq[int]
    benchA64: seq[float64]
    benchB64: seq[float64]
    benchAI: seq[int]
    benchBI: seq[int]

proc attemptName(a: LayoutAttempt): string =
  let ta = if a.transA: "T" else: "N"
  let tb = if a.transB: "T" else: "N"
  let oa = if a.orderA == OrderRow: "row" else: "col"
  let ob = if a.orderB == OrderRow: "row" else: "col"
  let od = if a.orderD == OrderRow: "row" else: "col"
  let scale = if a.scaleType == DataR32F: "f32" else: "i32"
  &"trans{ta}{tb}/A-{oa}/B-{ob}/D-{od}/scale-{scale}"

proc attemptsFor(kind: CaseKind): seq[LayoutAttempt] =
  let layouts = [
    (false, false, OrderCol, OrderCol, OrderCol),
    (true, false, OrderCol, OrderCol, OrderCol),
    (false, true, OrderCol, OrderCol, OrderCol),
    (true, true, OrderCol, OrderCol, OrderCol),
    (false, false, OrderRow, OrderRow, OrderRow),
    (true, false, OrderRow, OrderCol, OrderCol),
    (false, false, OrderRow, OrderCol, OrderRow),
  ]
  let scales = if kind == ckFp16: @[DataR32F] else: @[DataR32F, DataR32I]
  for scale in scales:
    for (ta, tb, oa, ob, od) in layouts:
      result.add LayoutAttempt(transA: ta, transB: tb, orderA: oa,
                               orderB: ob, orderD: od, scaleType: scale)

proc genData(kind: CaseKind): CaseData =
  var rng = Rng(state: if kind == ckFp16: 0xC0FFEE123456789A'u64
                       else: 0xBADDCAFE98765432'u64)
  if kind == ckFp16:
    for _ in 0 ..< CheckN * CheckN:
      result.checkA64.add float64(halfBitsToF32(
        f32ToHalfBits(float32(rng.nextUnit() * 2.0 - 1.0))))
    for _ in 0 ..< CheckN * CheckN:
      result.checkB64.add float64(halfBitsToF32(
        f32ToHalfBits(float32(rng.nextUnit() * 2.0 - 1.0))))
    for _ in 0 ..< BenchN * BenchN:
      result.benchA64.add float64(halfBitsToF32(
        f32ToHalfBits(float32(rng.nextUnit() * 2.0 - 1.0))))
    for _ in 0 ..< BenchN * BenchN:
      result.benchB64.add float64(halfBitsToF32(
        f32ToHalfBits(float32(rng.nextUnit() * 2.0 - 1.0))))
  else:
    for _ in 0 ..< CheckN * CheckN: result.checkAI.add rng.nextRange(-16, 15)
    for _ in 0 ..< CheckN * CheckN: result.checkBI.add rng.nextRange(-16, 15)
    for _ in 0 ..< BenchN * BenchN: result.benchAI.add rng.nextRange(-16, 15)
    for _ in 0 ..< BenchN * BenchN: result.benchBI.add rng.nextRange(-16, 15)

proc storageBytes(kind: CaseKind, logicalF: seq[float64],
                  logicalI: seq[int], rows, cols: int, trans: bool,
                  order: int32): seq[byte] =
  if kind == ckFp16:
    let stored = fillStorage[uint16](rows, cols, trans, order,
      proc(i, j: int): uint16 = f32ToHalfBits(float32(logicalF[i * cols + j])))
    result = newSeq[byte](stored.len * 2)
    if stored.len > 0:
      copyMem(addr result[0], unsafeAddr stored[0], stored.len * 2)
  else:
    let stored = fillStorage[int8](rows, cols, trans, order,
      proc(i, j: int): int8 = int8(logicalI[i * cols + j]))
    result = newSeq[byte](stored.len)
    if stored.len > 0:
      copyMem(addr result[0], unsafeAddr stored[0], stored.len)

type
  Descs = object
    desc, la, lb, lc, ld, pref: pointer
    algo: array[8, uint64]
    workspaceNeeded: csize_t
    heuristicReturned: int

proc destroyDescs(api: Api, d: var Descs) =
  if d.pref != nil: discard api.prefDestroy(d.pref)
  if d.ld != nil: discard api.layoutDestroy(d.ld)
  if d.lc != nil: discard api.layoutDestroy(d.lc)
  if d.lb != nil: discard api.layoutDestroy(d.lb)
  if d.la != nil: discard api.layoutDestroy(d.la)
  if d.desc != nil: discard api.descDestroy(d.desc)
  d = Descs()

proc makeLayout(api: Api, dtype: int32, rows, cols: int, order: int32,
                outLayout: var pointer): cint =
  let ld = if order == OrderCol: int64(rows) else: int64(cols)
  result = api.layoutCreate(addr outLayout, dtype.cint, uint64(rows),
                            uint64(cols), ld)
  if result != 0: return
  var ord = order
  result = api.layoutSetAttr(outLayout, LayoutOrder.cint, addr ord,
                             csize_t(sizeof(int32)))

proc buildDescs(api: Api, ltHandle: pointer, kind: CaseKind,
                att: LayoutAttempt, m, n, k: int,
                d: var Descs): tuple[stage: string, status: cint] =
  ## Monta descritores + heurística. status 0 = pronto para executar.
  let compute = if kind == ckFp16: Compute32F else: Compute32I
  var st = api.descCreate(addr d.desc, compute.cint, att.scaleType.cint)
  if st != 0: return ("descCreate", st)
  var ta = if att.transA: OpT else: OpN
  var tb = if att.transB: OpT else: OpN
  st = api.descSetAttr(d.desc, DescTransA.cint, addr ta, csize_t(sizeof(int32)))
  if st != 0: return ("descSetTransA", st)
  st = api.descSetAttr(d.desc, DescTransB.cint, addr tb, csize_t(sizeof(int32)))
  if st != 0: return ("descSetTransB", st)

  let inType = if kind == ckFp16: DataR16F else: DataR8I
  let outType = if kind == ckFp16: DataR32F else: DataR32I
  let (aRows, aCols) = storageDims(m, k, att.transA)
  let (bRows, bCols) = storageDims(k, n, att.transB)
  st = makeLayout(api, inType, aRows, aCols, att.orderA, d.la)
  if st != 0: return ("layoutA", st)
  st = makeLayout(api, inType, bRows, bCols, att.orderB, d.lb)
  if st != 0: return ("layoutB", st)
  st = makeLayout(api, outType, m, n, att.orderD, d.lc)
  if st != 0: return ("layoutC", st)
  st = makeLayout(api, outType, m, n, att.orderD, d.ld)
  if st != 0: return ("layoutD", st)

  st = api.prefCreate(addr d.pref)
  if st != 0: return ("prefCreate", st)
  var maxWs = uint64(WorkspaceBytes)
  st = api.prefSetAttr(d.pref, PrefMaxWorkspace.cint, addr maxWs,
                       csize_t(sizeof(uint64)))
  if st != 0: return ("prefSetWorkspace", st)

  var results: array[8, HeuristicResult]
  var returned: cint = 0
  st = api.heuristic(ltHandle, d.desc, d.la, d.lb, d.lc, d.ld, d.pref,
                     8.cint, addr results[0], addr returned)
  if st != 0: return ("heuristic", st)
  d.heuristicReturned = returned.int
  for i in 0 ..< min(returned.int, 8):
    if results[i].state == 0:
      d.algo = results[i].algo
      d.workspaceNeeded = results[i].workspaceSize
      return ("ok", 0.cint)
  ("heuristic-sem-algo", if returned > 0: results[0].state else: 15.cint)

proc alphaBeta(att: LayoutAttempt): tuple[alpha, beta: array[4, byte]] =
  if att.scaleType == DataR32F:
    var a = 1.0'f32
    var b = 0.0'f32
    copyMem(addr result.alpha[0], addr a, 4)
    copyMem(addr result.beta[0], addr b, 4)
  else:
    var a = 1'i32
    var b = 0'i32
    copyMem(addr result.alpha[0], addr a, 4)
    copyMem(addr result.beta[0], addr b, 4)

proc devAlloc(api: Api, bytes: int): tuple[p: pointer, status: cint] =
  var p: pointer = nil
  let st = api.cudaMalloc(addr p, csize_t(bytes))
  (p, st)

proc runMatmul(api: Api, ltHandle: pointer, d: Descs, att: LayoutAttempt,
               devA, devB, devD, workspace: pointer): cint =
  var (alpha, beta) = alphaBeta(att)
  var algo = d.algo
  api.matmul(ltHandle, d.desc, addr alpha[0], devA, d.la, devB, d.lb,
             addr beta[0], devD, d.lc, devD, d.ld, addr algo[0],
             workspace, csize_t(WorkspaceBytes), nil)

proc checkAttempt(api: Api, ltHandle, workspace: pointer, kind: CaseKind,
                  data: CaseData, att: LayoutAttempt):
    tuple[ok: bool, stage: string, status: cint, maxAbs, maxRel: float64,
          outside: int] =
  ## Matmul 64^3 na GPU contra oráculo CPU, elemento a elemento.
  var d: Descs
  defer: destroyDescs(api, d)
  let (stage, st) = buildDescs(api, ltHandle, kind, att,
                               CheckN, CheckN, CheckN, d)
  if st != 0:
    return (false, stage, st, 0.0, 0.0, 0)
  let aBytes = storageBytes(kind, data.checkA64, data.checkAI,
                            CheckN, CheckN, att.transA, att.orderA)
  let bBytes = storageBytes(kind, data.checkB64, data.checkBI,
                            CheckN, CheckN, att.transB, att.orderB)
  let dElemBytes = 4
  let dBytesLen = CheckN * CheckN * dElemBytes
  var devA, devB, devD: pointer
  var cst: cint
  (devA, cst) = devAlloc(api, aBytes.len)
  if cst != 0: return (false, "cudaMallocA", cst, 0.0, 0.0, 0)
  defer: discard api.cudaFree(devA)
  (devB, cst) = devAlloc(api, bBytes.len)
  if cst != 0: return (false, "cudaMallocB", cst, 0.0, 0.0, 0)
  defer: discard api.cudaFree(devB)
  (devD, cst) = devAlloc(api, dBytesLen)
  if cst != 0: return (false, "cudaMallocD", cst, 0.0, 0.0, 0)
  defer: discard api.cudaFree(devD)
  cst = api.cudaMemcpy(devA, unsafeAddr aBytes[0], csize_t(aBytes.len),
                       MemcpyH2D.cint)
  if cst != 0: return (false, "memcpyA", cst, 0.0, 0.0, 0)
  cst = api.cudaMemcpy(devB, unsafeAddr bBytes[0], csize_t(bBytes.len),
                       MemcpyH2D.cint)
  if cst != 0: return (false, "memcpyB", cst, 0.0, 0.0, 0)
  let mst = runMatmul(api, ltHandle, d, att, devA, devB, devD, workspace)
  if mst != 0: return (false, "matmul", mst, 0.0, 0.0, 0)
  cst = api.cudaDeviceSynchronize()
  if cst != 0: return (false, "sync", cst, 0.0, 0.0, 0)
  let lastErr = api.cudaGetLastError()
  if lastErr != 0: return (false, "getLastError", lastErr, 0.0, 0.0, 0)
  var hostD = newSeq[byte](dBytesLen)
  cst = api.cudaMemcpy(addr hostD[0], devD, csize_t(dBytesLen),
                       MemcpyD2H.cint)
  if cst != 0: return (false, "memcpyD", cst, 0.0, 0.0, 0)

  if kind == ckFp16:
    var stored = newSeq[float32](CheckN * CheckN)
    copyMem(addr stored[0], addr hostD[0], dBytesLen)
    let logical = readStorage[float32](stored, CheckN, CheckN, att.orderD)
    let oracle = oracleF64(data.checkA64, data.checkB64,
                           CheckN, CheckN, CheckN)
    var maxAbs, maxRel = 0.0
    var outside = 0
    for i in 0 ..< oracle.len:
      let got = float64(logical[i])
      maxAbs = max(maxAbs, abs(got - oracle[i]))
      let r = relErr(got, oracle[i])
      maxRel = max(maxRel, r)
      if r > Fp16RelTol: outside += 1
    return (outside == 0, "oracle", 0.cint, maxAbs, maxRel, outside)
  else:
    var stored = newSeq[int32](CheckN * CheckN)
    copyMem(addr stored[0], addr hostD[0], dBytesLen)
    let logical = readStorage[int32](stored, CheckN, CheckN, att.orderD)
    let oracle = oracleI64(data.checkAI, data.checkBI,
                           CheckN, CheckN, CheckN)
    var maxAbs = 0.0
    var outside = 0
    for i in 0 ..< oracle.len:
      let diff = abs(int64(logical[i]) - oracle[i])
      maxAbs = max(maxAbs, float64(diff))
      if diff != 0: outside += 1
    return (outside == 0, "oracle", 0.cint, maxAbs, 0.0, outside)

proc benchAttempt(api: Api, ltHandle, workspace: pointer, kind: CaseKind,
                  data: CaseData, att: LayoutAttempt):
    tuple[ok: bool, stage: string, status: cint, medianMs, minMs,
          meanMs: float64, workspaceNeeded: int64, heuristicReturned: int,
          outputOk: bool] =
  var d: Descs
  defer: destroyDescs(api, d)
  let (stage, st) = buildDescs(api, ltHandle, kind, att,
                               BenchN, BenchN, BenchN, d)
  if st != 0:
    return (false, stage, st, 0.0, 0.0, 0.0, 0'i64, 0, false)
  let aBytes = storageBytes(kind, data.benchA64, data.benchAI,
                            BenchN, BenchN, att.transA, att.orderA)
  let bBytes = storageBytes(kind, data.benchB64, data.benchBI,
                            BenchN, BenchN, att.transB, att.orderB)
  let dBytesLen = BenchN * BenchN * 4
  var devA, devB, devD: pointer
  var cst: cint
  (devA, cst) = devAlloc(api, aBytes.len)
  if cst != 0: return (false, "cudaMallocA", cst, 0.0, 0.0, 0.0, 0'i64, 0, false)
  defer: discard api.cudaFree(devA)
  (devB, cst) = devAlloc(api, bBytes.len)
  if cst != 0: return (false, "cudaMallocB", cst, 0.0, 0.0, 0.0, 0'i64, 0, false)
  defer: discard api.cudaFree(devB)
  (devD, cst) = devAlloc(api, dBytesLen)
  if cst != 0: return (false, "cudaMallocD", cst, 0.0, 0.0, 0.0, 0'i64, 0, false)
  defer: discard api.cudaFree(devD)
  cst = api.cudaMemcpy(devA, unsafeAddr aBytes[0], csize_t(aBytes.len),
                       MemcpyH2D.cint)
  if cst != 0: return (false, "memcpyA", cst, 0.0, 0.0, 0.0, 0'i64, 0, false)
  cst = api.cudaMemcpy(devB, unsafeAddr bBytes[0], csize_t(bBytes.len),
                       MemcpyH2D.cint)
  if cst != 0: return (false, "memcpyB", cst, 0.0, 0.0, 0.0, 0'i64, 0, false)

  var evStart, evStop: pointer
  let useEvents = api.cudaEventCreate(addr evStart) == 0 and
                  api.cudaEventCreate(addr evStop) == 0
  defer:
    if evStart != nil: discard api.cudaEventDestroy(evStart)
    if evStop != nil: discard api.cudaEventDestroy(evStop)

  for _ in 0 ..< WarmupReps:
    let mst = runMatmul(api, ltHandle, d, att, devA, devB, devD, workspace)
    if mst != 0:
      return (false, "matmul-warmup", mst, 0.0, 0.0, 0.0, 0'i64, 0, false)
  cst = api.cudaDeviceSynchronize()
  if cst != 0:
    return (false, "sync-warmup", cst, 0.0, 0.0, 0.0, 0'i64, 0, false)

  var timesMs: seq[float64] = @[]
  for _ in 0 ..< TimedReps:
    var elapsedMs = 0.0
    if useEvents:
      discard api.cudaEventRecord(evStart, nil)
      let mst = runMatmul(api, ltHandle, d, att, devA, devB, devD, workspace)
      if mst != 0:
        return (false, "matmul-timed", mst, 0.0, 0.0, 0.0, 0'i64, 0, false)
      discard api.cudaEventRecord(evStop, nil)
      discard api.cudaEventSynchronize(evStop)
      var ms: cfloat = 0
      discard api.cudaEventElapsedTime(addr ms, evStart, evStop)
      elapsedMs = float64(ms)
    else:
      let t0 = getMonoTime()
      let mst = runMatmul(api, ltHandle, d, att, devA, devB, devD, workspace)
      if mst != 0:
        return (false, "matmul-timed", mst, 0.0, 0.0, 0.0, 0'i64, 0, false)
      discard api.cudaDeviceSynchronize()
      elapsedMs = float64((getMonoTime() - t0).inNanoseconds) / 1e6
    timesMs.add elapsedMs
  cst = api.cudaDeviceSynchronize()
  if cst != 0:
    return (false, "sync-final", cst, 0.0, 0.0, 0.0, 0'i64, 0, false)
  let lastErr = api.cudaGetLastError()
  if lastErr != 0:
    return (false, "getLastError", lastErr, 0.0, 0.0, 0.0, 0'i64, 0, false)

  # Sanidade da saída grande: FP16 tudo finito; INT8 com não-zeros.
  var hostD = newSeq[byte](dBytesLen)
  cst = api.cudaMemcpy(addr hostD[0], devD, csize_t(dBytesLen),
                       MemcpyD2H.cint)
  var outputOk = false
  if cst == 0:
    if kind == ckFp16:
      var stored = newSeq[float32](BenchN * BenchN)
      copyMem(addr stored[0], addr hostD[0], dBytesLen)
      outputOk = true
      for v in stored:
        if v.classify in {fcNan, fcInf, fcNegInf}:
          outputOk = false
          break
    else:
      var stored = newSeq[int32](BenchN * BenchN)
      copyMem(addr stored[0], addr hostD[0], dBytesLen)
      var nonzero = 0
      for v in stored:
        if v != 0: nonzero += 1
      outputOk = nonzero > stored.len div 2

  var total = 0.0
  var minMs = timesMs[0]
  for t in timesMs:
    total += t
    minMs = min(minMs, t)
  (true, "ok", 0.cint, median(timesMs), minMs, total / float64(timesMs.len),
   int64(d.workspaceNeeded), d.heuristicReturned, outputOk)

proc runCase(api: Api, ltHandle, workspace: pointer,
             kind: CaseKind): JsonNode =
  let name = if kind == ckFp16: "fp16" else: "int8"
  let data = genData(kind)
  var attemptsJson = newJArray()
  result = %*{
    "kind": name,
    "supported": false,
    "compute": if kind == ckFp16: "CUBLAS_COMPUTE_32F (acumulação FP32)"
               else: "CUBLAS_COMPUTE_32I (acumulação INT32)",
    "input_type": if kind == ckFp16: "CUDA_R_16F" else: "CUDA_R_8I",
    "output_type": if kind == ckFp16: "CUDA_R_32F" else: "CUDA_R_32I",
  }
  for att in attemptsFor(kind):
    let chk = checkAttempt(api, ltHandle, workspace, kind, data, att)
    if not chk.ok:
      attemptsJson.add %*{
        "layout": attemptName(att),
        "stage": chk.stage,
        "status": int(chk.status),
        "max_abs_err": chk.maxAbs,
        "outside_tolerance": chk.outside,
      }
      echo &"[{name}] tentativa {attemptName(att)} recusada: " &
           &"stage={chk.stage} status={chk.status} fora={chk.outside}"
      continue
    echo &"[{name}] conferência 64^3 ok em {attemptName(att)}: " &
         &"max_abs_err={chk.maxAbs} max_rel_err={chk.maxRel} fora=0"
    let bench = benchAttempt(api, ltHandle, workspace, kind, data, att)
    if not bench.ok:
      attemptsJson.add %*{
        "layout": attemptName(att),
        "stage": "bench:" & bench.stage,
        "status": int(bench.status),
      }
      echo &"[{name}] medição falhou em {attemptName(att)}: " &
           &"stage={bench.stage} status={bench.status}"
      continue
    let rate = tflops(BenchN, BenchN, BenchN, bench.medianMs)
    result["supported"] = %true
    result["layout"] = %attemptName(att)
    result["check"] = %*{
      "m": CheckN, "n": CheckN, "k": CheckN,
      "elements": CheckN * CheckN,
      "max_abs_err": chk.maxAbs,
      "max_rel_err": chk.maxRel,
      "rel_err_definition": "abs(got-ref)/max(abs(ref),1.0)",
      "rel_tolerance": if kind == ckFp16: Fp16RelTol else: 0.0,
      "outside_tolerance": chk.outside,
    }
    result["bench"] = %*{
      "m": BenchN, "n": BenchN, "k": BenchN,
      "warmup_reps": WarmupReps,
      "timed_reps": TimedReps,
      "median_ms": roundTo(bench.medianMs, 4),
      "min_ms": roundTo(bench.minMs, 4),
      "mean_ms": roundTo(bench.meanMs, 4),
      (if kind == ckFp16: "tflops" else: "tops"): roundTo(rate, 2),
      "workspace_needed_bytes": bench.workspaceNeeded,
      "heuristic_returned": bench.heuristicReturned,
      "output_sane": bench.outputOk,
    }
    result["failed_attempts"] = attemptsJson
    echo &"[{name}] {BenchN}^3 mediana={bench.medianMs:.4f} ms " &
         &"min={bench.minMs:.4f} ms " &
         (if kind == ckFp16: &"TFLOPS={rate:.2f}" else: &"TOPS={rate:.2f}")
    return
  result["failed_attempts"] = attemptsJson
  echo &"[{name}] nenhuma tentativa passou (ver failed_attempts)"

# ---------------------------------------------------------------------------
# Self-test CPU (sem GPU)
# ---------------------------------------------------------------------------

proc selfTest(): bool =
  var checks = 0
  var failures = 0
  template check(cond: bool, rotulo: string) =
    checks += 1
    if not cond:
      failures += 1
      echo "  FALHA self-test: " & rotulo

  # ABI das structs do heurístico.
  check sizeof(HeuristicResult) == 96, "sizeof heuristic == 96"
  check sizeof(array[8, uint64]) == 64, "sizeof algo == 64"

  # FP16 encode/decode.
  check f32ToHalfBits(0.0'f32) == 0x0000'u16, "half 0"
  check f32ToHalfBits(1.0'f32) == 0x3C00'u16, "half 1"
  check f32ToHalfBits(-2.0'f32) == 0xC000'u16, "half -2"
  check f32ToHalfBits(0.5'f32) == 0x3800'u16, "half 0.5"
  check halfBitsToF32(0x3C00'u16) == 1.0'f32, "decode half 1"
  check halfBitsToF32(0x7BFF'u16) == 65504.0'f32, "decode half max"
  check abs(float64(halfBitsToF32(f32ToHalfBits(0.1'f32))) - 0.1) < 0.001,
        "half 0.1 aprox"
  check abs(float64(halfBitsToF32(f32ToHalfBits(5.9604645e-8'f32))) -
            5.9604645e-8) < 1e-12, "half subnormal 2^-24"
  var rng = Rng(state: 42)
  var roundtripOk = true
  for _ in 0 ..< 10000:
    let v = float32(rng.nextUnit() * 2.0 - 1.0)
    let back = halfBitsToF32(f32ToHalfBits(v))
    if abs(float64(back) - float64(v)) > 0.001:
      roundtripOk = false
      break
  check roundtripOk, "half roundtrip 10000 valores em [-1,1]"

  # Oráculos com resultado conhecido.
  let c = oracleF64(@[1.0, 2.0, 3.0, 4.0], @[5.0, 6.0, 7.0, 8.0], 2, 2, 2)
  check c == @[19.0, 22.0, 43.0, 50.0], "oráculo f64 2x2"
  let ci = oracleI64(@[1, -2, 3, 4], @[5, 6, -7, 8], 2, 2, 2)
  check ci == @[19'i64, -10, -13, 50], "oráculo i64 2x2"

  # Layouts: preencher e reler devolve o lógico em todas as combinações.
  var logical: seq[float64] = @[]
  for i in 0 ..< 3:
    for j in 0 ..< 5:
      logical.add float64(i * 10 + j)
  for trans in [false, true]:
    for order in [OrderCol, OrderRow]:
      let stored = fillStorage[float64](3, 5, trans, order,
        proc(i, j: int): float64 = logical[i * 5 + j])
      check stored.len == 15, "storage tamanho"
      # Relê o armazenamento como matriz (srows x scols) e destranspõe.
      let (sr, sc) = storageDims(3, 5, trans)
      let backStored = readStorage[float64](stored, sr, sc, order)
      var ok = true
      for i in 0 ..< 3:
        for j in 0 ..< 5:
          let v = if trans: backStored[j * sc + i]
                  else: backStored[i * sc + j]
          if v != logical[i * 5 + j]: ok = false
      check ok, &"layout trans={trans} order={order}"
  let dStored = fillStorage[float64](3, 5, false, OrderRow,
    proc(i, j: int): float64 = logical[i * 5 + j])
  check readStorage[float64](dStored, 3, 5, OrderRow) == logical,
        "readStorage row"
  let dStoredCol = fillStorage[float64](3, 5, false, OrderCol,
    proc(i, j: int): float64 = logical[i * 5 + j])
  check readStorage[float64](dStoredCol, 3, 5, OrderCol) == logical,
        "readStorage col"

  # Mediana, TFLOPS, erro relativo, RNG determinístico.
  check median(@[3.0, 1.0, 2.0]) == 2.0, "mediana ímpar"
  check median(@[4.0, 1.0, 3.0, 2.0]) == 2.5, "mediana par"
  check abs(tflops(4096, 4096, 4096, 10.0) - 13.7439) < 0.001,
        "tflops 4096^3 em 10 ms"
  check abs(relErr(1.005, 1.0) - 0.005) < 1e-12, "relErr básico"
  check abs(relErr(0.001, 0.0) - 0.001) < 1e-12, "relErr piso 1.0"
  var r1 = Rng(state: 7)
  var r2 = Rng(state: 7)
  var same = true
  for _ in 0 ..< 100:
    if r1.nextU64() != r2.nextU64(): same = false
  check same, "rng determinístico"
  var r3 = Rng(state: 9)
  var inRange = true
  for _ in 0 ..< 1000:
    let v = r3.nextRange(-16, 15)
    if v < -16 or v > 15: inRange = false
  check inRange, "rng faixa int8"

  echo &"self-test-cpu: {checks - failures}/{checks} checks"
  failures == 0

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

proc decodeCudaVersion(raw: int): string =
  if raw <= 0: return ""
  let major = raw div 1000
  let minor = (raw mod 1000) div 10
  let patch = raw mod 10
  if patch > 0: &"{major}.{minor}.{patch}" else: &"{major}.{minor}"

proc decodeLtVersion(raw: int64): string =
  # cublasLtGetVersion: major*10000 + minor*100 + patch (ex.: 130101).
  if raw <= 0: return ""
  &"{raw div 10000}.{(raw div 100) mod 100}.{raw mod 100}"

proc main() =
  var selfTestCpu = false
  var outPath = "metrics_cublaslt.json"
  let params = commandLineParams()
  var i = 0
  while i < params.len:
    case params[i]
    of "--self-test-cpu":
      selfTestCpu = true
    of "--out":
      inc i
      if i >= params.len:
        stderr.writeLine("erro: --out requer um caminho")
        quit(2)
      outPath = params[i]
    else:
      stderr.writeLine(&"erro: argumento desconhecido: {params[i]}")
      quit(2)
    inc i

  if selfTestCpu:
    let ok = selfTest()
    let status = if ok: "PASS" else: "FAIL"
    writeFile(outPath, pretty(%*{
      "status": status,
      "mode": "self-test-cpu",
      "nim_version": NimVersion,
    }))
    echo &"cublaslt_matmul self-test-cpu: {status} (json: {outPath})"
    quit(if ok: 0 else: 1)

  let started = epochTime()
  var report = %*{
    "status": "FAIL",
    "mode": "gpu",
    "nim_version": NimVersion,
    "check_n": CheckN,
    "bench_n": BenchN,
    "warmup_reps": WarmupReps,
    "timed_reps": TimedReps,
  }
  let (api, loadErr) = loadApi()
  if loadErr.len > 0:
    report["error"] = %loadErr
    writeFile(outPath, pretty(report))
    echo &"cublaslt_matmul: FAIL ({loadErr}) (json: {outPath})"
    quit(1)
  report["cudart_path"] = %api.cudartPath
  report["cublaslt_path"] = %api.ltPath

  let gpu = gpuInfo()
  report["gpu"] = %*{
    "name": gpu.name,
    "cc": if gpu.ccMajor >= 0: &"{gpu.ccMajor}.{gpu.ccMinor}" else: "",
    "count": gpu.count,
  }
  echo &"GPU: {gpu.name} CC {gpu.ccMajor}.{gpu.ccMinor} count={gpu.count}"

  var devCount: cint = 0
  let dcSt = api.cudaGetDeviceCount(addr devCount)
  report["cuda_device_count"] = %int(devCount)
  if dcSt != 0 or devCount <= 0:
    report["error"] = %(&"cudaGetDeviceCount status={dcSt} count={devCount}")
    writeFile(outPath, pretty(report))
    echo &"cublaslt_matmul: FAIL sem GPU (json: {outPath})"
    quit(1)
  discard api.cudaSetDevice(0)
  var rtVer: cint = 0
  if api.cudaRuntimeGetVersion(addr rtVer) == 0:
    report["cuda_runtime_version"] = %decodeCudaVersion(rtVer.int)
    report["cuda_runtime_version_raw"] = %int(rtVer)
  let ltRaw = int64(api.ltGetVersion())
  report["cublaslt_version"] = %decodeLtVersion(ltRaw)
  report["cublaslt_version_raw"] = %ltRaw
  echo &"cuBLASLt versão raw={ltRaw} ({decodeLtVersion(ltRaw)}), " &
       &"CUDA runtime {decodeCudaVersion(rtVer.int)}"

  var ltHandle: pointer = nil
  let createSt = api.ltCreate(addr ltHandle)
  if createSt != 0 or ltHandle == nil:
    report["error"] = %(&"cublasLtCreate status={createSt}")
    writeFile(outPath, pretty(report))
    echo &"cublaslt_matmul: FAIL cublasLtCreate status={createSt}"
    quit(1)
  defer: discard api.ltDestroy(ltHandle)

  var workspace: pointer = nil
  let wsSt = api.cudaMalloc(addr workspace, csize_t(WorkspaceBytes))
  if wsSt != 0:
    report["error"] = %(&"cudaMalloc workspace status={wsSt}")
    writeFile(outPath, pretty(report))
    echo &"cublaslt_matmul: FAIL workspace status={wsSt}"
    quit(1)
  defer: discard api.cudaFree(workspace)

  let fp16 = runCase(api, ltHandle, workspace, ckFp16)
  let int8 = runCase(api, ltHandle, workspace, ckInt8)
  report["fp16"] = fp16
  report["int8"] = int8
  report["wall_seconds"] = %roundTo(epochTime() - started, 2)

  # PASS: FP16 conferido+medido. INT8 medido ou recusado com erro
  # medido em todas as tentativas (declarado em int8.failed_attempts).
  let ok = fp16["supported"].getBool(false)
  let status = if ok: "PASS" else: "FAIL"
  report["status"] = %status
  writeFile(outPath, pretty(report))
  echo &"cublaslt_matmul: {status} fp16={fp16[\"supported\"].getBool(false)} " &
       &"int8={int8[\"supported\"].getBool(false)} (json: {outPath})"
  quit(if ok: 0 else: 1)

main()
