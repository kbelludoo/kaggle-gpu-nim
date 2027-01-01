## cuda_graphs — CUDA Graphs + streams/eventos em Nim puro via dynlib
## (sem .cu, sem cabeçalho C no build), provado na Tesla T4.
##
## O trabalho capturado é o matmul cuBLASLt FP16 já provado no
## preset --cublaslt (layout NN col-major, acumulação FP32), em
## tamanho pequeno (128^3) e sequência longa (100 lançamentos),
## onde o custo de lançamento pesa. Compara, na mesma stream
## não-default e com eventos CUDA:
##   direto: 100 chamadas cublasLtMatmul por repetição;
##   grafo:  a mesma sequência capturada uma vez
##           (cudaStreamBeginCapture/EndCapture), instanciada
##           (cudaGraphInstantiate) e relançada com um único
##           cudaGraphLaunch por repetição.
## A saída do grafo é conferida elemento a elemento contra a do
## direto (mesma ordem de operações: diferença esperada = 0).
## O custo de captura + instanciação é medido à parte.
## O caminho ternário não é tocado.
##
## Constantes de enum conferidas como no cublaslt_matmul.nim
## (bindings gerados do cabeçalho oficial):
##   cublasComputeType_t COMPUTE_32F=68; cudaDataType_t R_32F=0,
##   R_16F=2; OP_N=0; TRANSA=3, TRANSB=4; ORDER=1, COL=0;
##   MAX_WORKSPACE_BYTES=1; cudaMemcpyKind H2D=1, D2H=2;
##   cudaStreamCaptureModeGlobal=0.
## cudaGraphInstantiate: no runtime >= 12 a assinatura é
## (exec, graph, flags); na antiga era (exec, graph, nodeErro,
## log, tamanho). Passamos (exec, graph, 0, nil, 0): flags=0 na
## nova; na antiga, nodeErro=nil e log vazio. Argumentos extras
## em registrador são ignorados pela convenção SysV x86-64.
##
## alpha/beta e o algoritmo do heurístico ficam em armazenamento
## vivo durante todo o programa: a captura do grafo pode guardar
## os ponteiros, então nada capturado aponta para a pilha.
##
## Uso:
##   nim c -d:release --mm:orc -o:build/cuda_graphs resident/cuda_graphs.nim
##   ./build/cuda_graphs --self-test-cpu [--out metrics_cuda_graphs.json]
##   ./build/cuda_graphs [--out metrics_cuda_graphs.json]  # no Kaggle
##
## Saída: resumo no stdout + metrics_cuda_graphs.json. Exit 0 só
## com PASS (grafo capturado, saída idêntica e os dois caminhos
## medidos; ganho pode ser < 1 — ausência de ganho é resultado,
## não falha, desde que medido).

import std/[algorithm, dynlib, json, math, monotimes, os, strformat,
            strutils, times]

const
  Compute32F = 68'i32
  DataR32F = 0'i32
  DataR16F = 2'i32
  OpN = 0'i32
  DescTransA = 3'i32
  DescTransB = 4'i32
  LayoutOrder = 1'i32
  OrderCol = 0'i32
  PrefMaxWorkspace = 1'i32
  MemcpyH2D = 1'i32
  MemcpyD2H = 2'i32
  CaptureModeGlobal = 0'i32

  MatN = 128          # matmul pequeno: lançamento pesa
  SeqLen = 100        # lançamentos por sequência
  WarmupReps = 5
  TimedReps = 30
  WorkspaceBytes = 32 * 1024 * 1024

type
  HeuristicResult = object
    algo: array[8, uint64]
    workspaceSize: csize_t
    state: cint
    wavesCount: cfloat
    reserved: array[4, cint]

  Rng = object
    state: uint64

proc nextU64(r: var Rng): uint64 =
  var x = r.state
  x = x xor (x shr 12)
  x = x xor (x shl 25)
  x = x xor (x shr 27)
  r.state = x
  x * 0x2545F4914F6CDD1D'u64

proc nextUnit(r: var Rng): float64 =
  float64(r.nextU64() shr 11) / 9007199254740992.0

proc f32ToHalfBits(f: float32): uint16 =
  let bits = cast[uint32](f)
  let sign = uint16((bits shr 16) and 0x8000'u32)
  let exp = int((bits shr 23) and 0xFF'u32) - 127
  let frac = bits and 0x7FFFFF'u32
  if exp >= 16:
    return sign or 0x7C00'u16
  if exp < -24:
    return sign
  if exp < -14:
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

proc median(xs: seq[float64]): float64 =
  var s = xs
  s.sort()
  let mid = s.len div 2
  if s.len mod 2 == 1: s[mid] else: (s[mid - 1] + s[mid]) / 2.0

proc roundTo(x: float64, places: int): float64 =
  let p = pow(10.0, float64(places))
  round(x * p) / p

proc diffStats(a, b: seq[float32]): tuple[maxAbs: float64, different: int] =
  ## Diferença elemento a elemento entre duas saídas.
  for i in 0 ..< min(a.len, b.len):
    let d = abs(float64(a[i]) - float64(b[i]))
    if d > result.maxAbs: result.maxAbs = d
    if a[i] != b[i]: result.different += 1

# ---------------------------------------------------------------------------
# dynlib: cudart (stream/eventos/grafo) + cuBLASLt (matmul) + driver
# ---------------------------------------------------------------------------

type
  FnMalloc = proc(p: ptr pointer, size: csize_t): cint {.cdecl.}
  FnFree = proc(p: pointer): cint {.cdecl.}
  FnMemcpy = proc(dst, src: pointer, count: csize_t, kind: cint): cint {.cdecl.}
  FnSync = proc(): cint {.cdecl.}
  FnIntPtr = proc(p: ptr cint): cint {.cdecl.}
  FnSetDevice = proc(dev: cint): cint {.cdecl.}
  FnErrStr = proc(err: cint): cstring {.cdecl.}
  FnPtrPtr = proc(p: ptr pointer): cint {.cdecl.}
  FnPtr = proc(p: pointer): cint {.cdecl.}
  FnEventRecord = proc(ev, stream: pointer): cint {.cdecl.}
  FnEventElapsed = proc(p: ptr cfloat, a, b: pointer): cint {.cdecl.}
  FnBeginCapture = proc(stream: pointer, mode: cint): cint {.cdecl.}
  FnEndCapture = proc(stream: pointer, graph: ptr pointer): cint {.cdecl.}
  FnGraphInstantiate = proc(exec: ptr pointer, graph: pointer,
                            flags: uint64, nodeErr: pointer,
                            logSize: csize_t): cint {.cdecl.}
  FnGraphLaunch = proc(exec, stream: pointer): cint {.cdecl.}
  FnGraphGetNodes = proc(graph, nodes: pointer,
                         count: ptr csize_t): cint {.cdecl.}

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
    cudaStreamCreate: FnPtrPtr
    cudaStreamDestroy: FnPtr
    cudaStreamSynchronize: FnPtr
    cudaStreamBeginCapture: FnBeginCapture
    cudaStreamEndCapture: FnEndCapture
    cudaGraphInstantiate: FnGraphInstantiate
    cudaGraphLaunch: FnGraphLaunch
    cudaGraphDestroy: FnPtr
    cudaGraphExecDestroy: FnPtr
    cudaGraphGetNodes: FnGraphGetNodes
    cudaEventCreate: FnPtrPtr
    cudaEventRecord: FnEventRecord
    cudaEventSynchronize: FnPtr
    cudaEventElapsedTime: FnEventElapsed
    cudaEventDestroy: FnPtr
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
  api.cudaStreamCreate = sym[FnPtrPtr](cudart, "cudaStreamCreate", missing)
  api.cudaStreamDestroy = sym[FnPtr](cudart, "cudaStreamDestroy", missing)
  api.cudaStreamSynchronize = sym[FnPtr](cudart, "cudaStreamSynchronize", missing)
  api.cudaStreamBeginCapture = sym[FnBeginCapture](cudart, "cudaStreamBeginCapture", missing)
  api.cudaStreamEndCapture = sym[FnEndCapture](cudart, "cudaStreamEndCapture", missing)
  api.cudaGraphInstantiate = sym[FnGraphInstantiate](cudart, "cudaGraphInstantiate", missing)
  api.cudaGraphLaunch = sym[FnGraphLaunch](cudart, "cudaGraphLaunch", missing)
  api.cudaGraphDestroy = sym[FnPtr](cudart, "cudaGraphDestroy", missing)
  api.cudaGraphExecDestroy = sym[FnPtr](cudart, "cudaGraphExecDestroy", missing)
  api.cudaGraphGetNodes = sym[FnGraphGetNodes](cudart, "cudaGraphGetNodes", missing)
  api.cudaEventCreate = sym[FnPtrPtr](cudart, "cudaEventCreate", missing)
  api.cudaEventRecord = sym[FnEventRecord](cudart, "cudaEventRecord", missing)
  api.cudaEventSynchronize = sym[FnPtr](cudart, "cudaEventSynchronize", missing)
  api.cudaEventElapsedTime = sym[FnEventElapsed](cudart, "cudaEventElapsedTime", missing)
  api.cudaEventDestroy = sym[FnPtr](cudart, "cudaEventDestroy", missing)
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
    if cuAttr(addr v, 75, dev) == 0: result.ccMajor = v.int
    if cuAttr(addr v, 76, dev) == 0: result.ccMinor = v.int

# ---------------------------------------------------------------------------
# Matmul FP16 NN col-major (layout provado no --cublaslt)
# ---------------------------------------------------------------------------

# alpha/beta vivos o programa inteiro (a captura pode guardar os
# ponteiros); nunca apontar para variável local de proc.
var gAlpha: float32 = 1.0'f32
var gBeta: float32 = 0.0'f32

type Descs = object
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

proc makeLayout(api: Api, dtype: int32, rows, cols: int,
                outLayout: var pointer): cint =
  result = api.layoutCreate(addr outLayout, dtype.cint, uint64(rows),
                            uint64(cols), int64(rows))
  if result != 0: return
  var ord = OrderCol
  result = api.layoutSetAttr(outLayout, LayoutOrder.cint, addr ord,
                             csize_t(sizeof(int32)))

proc buildDescs(api: Api, ltHandle: pointer, n: int,
                d: var Descs): tuple[stage: string, status: cint] =
  var st = api.descCreate(addr d.desc, Compute32F.cint, DataR32F.cint)
  if st != 0: return ("descCreate", st)
  var ta = OpN
  var tb = OpN
  st = api.descSetAttr(d.desc, DescTransA.cint, addr ta, csize_t(sizeof(int32)))
  if st != 0: return ("descSetTransA", st)
  st = api.descSetAttr(d.desc, DescTransB.cint, addr tb, csize_t(sizeof(int32)))
  if st != 0: return ("descSetTransB", st)
  st = makeLayout(api, DataR16F, n, n, d.la)
  if st != 0: return ("layoutA", st)
  st = makeLayout(api, DataR16F, n, n, d.lb)
  if st != 0: return ("layoutB", st)
  st = makeLayout(api, DataR32F, n, n, d.lc)
  if st != 0: return ("layoutC", st)
  st = makeLayout(api, DataR32F, n, n, d.ld)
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

  check sizeof(HeuristicResult) == 96, "sizeof heuristic == 96"
  check f32ToHalfBits(1.0'f32) == 0x3C00'u16, "half 1"
  check f32ToHalfBits(-2.0'f32) == 0xC000'u16, "half -2"
  check median(@[3.0, 1.0, 2.0]) == 2.0, "mediana ímpar"
  check median(@[4.0, 1.0, 3.0, 2.0]) == 2.5, "mediana par"
  let d0 = diffStats(@[1.0'f32, 2.0, 3.0], @[1.0'f32, 2.0, 3.0])
  check d0.maxAbs == 0.0 and d0.different == 0, "diff idêntico"
  let d1 = diffStats(@[1.0'f32, 2.5], @[1.0'f32, 2.0])
  check d1.maxAbs == 0.5 and d1.different == 1, "diff com diferença"
  check roundTo(1.23456, 4) == 1.2346, "roundTo 4 casas"
  var r1 = Rng(state: 7)
  var r2 = Rng(state: 7)
  var same = true
  for _ in 0 ..< 100:
    if r1.nextU64() != r2.nextU64(): same = false
  check same, "rng determinístico"
  check SeqLen >= 32 and TimedReps >= 30 and WarmupReps >= 5,
        "contrato de tamanhos/repetições"
  echo &"self-test-cpu: {checks - failures}/{checks} checks"
  failures == 0

# ---------------------------------------------------------------------------
# Main GPU
# ---------------------------------------------------------------------------

proc decodeCudaVersion(raw: int): string =
  if raw <= 0: return ""
  let major = raw div 1000
  let minor = (raw mod 1000) div 10
  let patch = raw mod 10
  if patch > 0: &"{major}.{minor}.{patch}" else: &"{major}.{minor}"

proc decodeLtVersion(raw: int64): string =
  if raw <= 0: return ""
  &"{raw div 10000}.{(raw div 100) mod 100}.{raw mod 100}"

proc main() =
  var selfTestCpu = false
  var outPath = "metrics_cuda_graphs.json"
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
    echo &"cuda_graphs self-test-cpu: {status} (json: {outPath})"
    quit(if ok: 0 else: 1)

  let started = epochTime()
  var report = %*{
    "status": "FAIL",
    "mode": "gpu",
    "nim_version": NimVersion,
    "mat_n": MatN,
    "seq_len": SeqLen,
    "warmup_reps": WarmupReps,
    "timed_reps": TimedReps,
    "layout": "transNN/A-col/B-col/D-col/scale-f32 (FP16, acumulação FP32)",
  }
  proc failWith(msg: string) {.closure.} =
    report["error"] = %msg
    report["wall_seconds"] = %roundTo(epochTime() - started, 2)
    writeFile(outPath, pretty(report))
    echo &"cuda_graphs: FAIL ({msg}) (json: {outPath})"
    quit(1)

  let (api, loadErr) = loadApi()
  if loadErr.len > 0:
    failWith(loadErr)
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
    failWith(&"cudaGetDeviceCount status={dcSt} count={devCount}")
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
    failWith(&"cublasLtCreate status={createSt}")
  defer: discard api.ltDestroy(ltHandle)

  var workspace: pointer = nil
  if api.cudaMalloc(addr workspace, csize_t(WorkspaceBytes)) != 0:
    failWith("cudaMalloc workspace falhou")
  defer: discard api.cudaFree(workspace)

  var d: Descs
  let (dStage, dSt) = buildDescs(api, ltHandle, MatN, d)
  if dSt != 0:
    failWith(&"descritores: stage={dStage} status={dSt}")
  defer: destroyDescs(api, d)
  report["workspace_needed_bytes"] = %int64(d.workspaceNeeded)
  report["heuristic_returned"] = %d.heuristicReturned

  # Dados determinísticos FP16; A/B compartilhados, um D por
  # lançamento da sequência (sem dependência artificial entre eles).
  var rng = Rng(state: 0x6A09E667F3BCC909'u64)
  var hostA = newSeq[uint16](MatN * MatN)
  var hostB = newSeq[uint16](MatN * MatN)
  for j in 0 ..< MatN * MatN:
    hostA[j] = f32ToHalfBits(float32(rng.nextUnit() * 2.0 - 1.0))
    hostB[j] = f32ToHalfBits(float32(rng.nextUnit() * 2.0 - 1.0))
  var devA, devB: pointer
  if api.cudaMalloc(addr devA, csize_t(hostA.len * 2)) != 0 or
     api.cudaMalloc(addr devB, csize_t(hostB.len * 2)) != 0:
    failWith("cudaMalloc A/B falhou")
  defer: discard api.cudaFree(devA)
  defer: discard api.cudaFree(devB)
  if api.cudaMemcpy(devA, addr hostA[0], csize_t(hostA.len * 2),
                    MemcpyH2D.cint) != 0 or
     api.cudaMemcpy(devB, addr hostB[0], csize_t(hostB.len * 2),
                    MemcpyH2D.cint) != 0:
    failWith("cudaMemcpy A/B falhou")
  let dBytes = MatN * MatN * 4
  var devDs: seq[pointer] = @[]
  for _ in 0 ..< SeqLen:
    var p: pointer = nil
    if api.cudaMalloc(addr p, csize_t(dBytes)) != 0:
      failWith("cudaMalloc D falhou")
    devDs.add p
  defer:
    for p in devDs: discard api.cudaFree(p)

  var stream: pointer = nil
  if api.cudaStreamCreate(addr stream) != 0 or stream == nil:
    failWith("cudaStreamCreate falhou")
  defer: discard api.cudaStreamDestroy(stream)
  var evStart, evStop: pointer
  if api.cudaEventCreate(addr evStart) != 0 or
     api.cudaEventCreate(addr evStop) != 0:
    failWith("cudaEventCreate falhou")
  defer: discard api.cudaEventDestroy(evStart)
  defer: discard api.cudaEventDestroy(evStop)

  proc launchSeq(): cint =
    ## Sequência direta: SeqLen matmuls na stream.
    for p in devDs:
      let st = api.matmul(ltHandle, d.desc, addr gAlpha, devA, d.la,
                          devB, d.lb, addr gBeta, p, d.lc, p, d.ld,
                          addr d.algo[0], workspace,
                          csize_t(WorkspaceBytes), stream)
      if st != 0: return st
    0.cint

  proc timeReps(launch: proc(): cint {.closure.}):
      tuple[ok: bool, stage: string, status: cint,
            eventMs, wallMs: seq[float64]] =
    for _ in 0 ..< WarmupReps:
      let st = launch()
      if st != 0: return (false, "warmup", st, @[], @[])
    if api.cudaStreamSynchronize(stream) != 0:
      return (false, "sync-warmup", api.cudaGetLastError(), @[], @[])
    var evMs: seq[float64] = @[]
    var wallMs: seq[float64] = @[]
    for _ in 0 ..< TimedReps:
      let t0 = getMonoTime()
      discard api.cudaEventRecord(evStart, stream)
      let st = launch()
      if st != 0: return (false, "timed", st, @[], @[])
      discard api.cudaEventRecord(evStop, stream)
      if api.cudaEventSynchronize(evStop) != 0:
        return (false, "event-sync", api.cudaGetLastError(), @[], @[])
      wallMs.add float64((getMonoTime() - t0).inNanoseconds) / 1e6
      var ms: cfloat = 0
      discard api.cudaEventElapsedTime(addr ms, evStart, evStop)
      evMs.add float64(ms)
    (true, "ok", 0.cint, evMs, wallMs)

  proc readDs(): seq[float32] =
    result = newSeq[float32](SeqLen * MatN * MatN)
    for idx, p in devDs:
      discard api.cudaMemcpy(addr result[idx * MatN * MatN], p,
                             csize_t(dBytes), MemcpyD2H.cint)

  # Caminho direto (também aquece a cuBLASLt antes da captura).
  let direct = timeReps(launchSeq)
  if not direct.ok:
    failWith(&"direto: stage={direct.stage} status={direct.status}")
  let directOut = readDs()
  let directEventMed = median(direct.eventMs)
  let directWallMed = median(direct.wallMs)
  echo &"direto: {SeqLen} x {MatN}^3 mediana evento=" &
       &"{directEventMed:.4f} ms parede={directWallMed:.4f} ms"

  # Captura do grafo (custo medido à parte).
  if api.cudaStreamSynchronize(stream) != 0:
    failWith("sync antes da captura falhou")
  let capT0 = getMonoTime()
  var capSt = api.cudaStreamBeginCapture(stream, CaptureModeGlobal.cint)
  if capSt != 0:
    failWith(&"cudaStreamBeginCapture status={capSt} " &
             &"({api.cudaGetErrorString(capSt)})")
  let seqSt = launchSeq()
  var graph: pointer = nil
  let endSt = api.cudaStreamEndCapture(stream, addr graph)
  if seqSt != 0:
    failWith(&"matmul durante captura status={seqSt}")
  if endSt != 0 or graph == nil:
    failWith(&"cudaStreamEndCapture status={endSt} " &
             &"({api.cudaGetErrorString(endSt)})")
  defer: discard api.cudaGraphDestroy(graph)
  var nodeCount: csize_t = 0
  discard api.cudaGraphGetNodes(graph, nil, addr nodeCount)
  var graphExec: pointer = nil
  let instSt = api.cudaGraphInstantiate(addr graphExec, graph, 0'u64,
                                        nil, csize_t(0))
  let captureMs = float64((getMonoTime() - capT0).inNanoseconds) / 1e6
  if instSt != 0 or graphExec == nil:
    failWith(&"cudaGraphInstantiate status={instSt} " &
             &"({api.cudaGetErrorString(instSt)})")
  defer: discard api.cudaGraphExecDestroy(graphExec)
  echo &"grafo: nós={nodeCount} captura+instanciação=" &
       &"{captureMs:.4f} ms"

  let graphRun = timeReps(proc(): cint =
    api.cudaGraphLaunch(graphExec, stream))
  if not graphRun.ok:
    failWith(&"grafo: stage={graphRun.stage} status={graphRun.status}")
  let graphOut = readDs()
  let graphEventMed = median(graphRun.eventMs)
  let graphWallMed = median(graphRun.wallMs)
  echo &"grafo: relançamento mediana evento={graphEventMed:.4f} ms " &
       &"parede={graphWallMed:.4f} ms"

  let diff = diffStats(directOut, graphOut)
  var finite = true
  for v in graphOut:
    if v.classify in {fcNan, fcInf, fcNegInf}:
      finite = false
      break
  echo &"conferência: elementos={directOut.len} diferentes=" &
       &"{diff.different} max_abs_diff={diff.maxAbs} finito={finite}"

  let eventRatio = if graphEventMed > 0: directEventMed / graphEventMed
                   else: 0.0
  let wallRatio = if graphWallMed > 0: directWallMed / graphWallMed
                  else: 0.0
  report["direct"] = %*{
    "median_event_ms": roundTo(directEventMed, 4),
    "median_wall_ms": roundTo(directWallMed, 4),
    "min_event_ms": roundTo(min(direct.eventMs), 4),
  }
  report["graph"] = %*{
    "nodes": int64(nodeCount),
    "capture_instantiate_ms": roundTo(captureMs, 4),
    "median_event_ms": roundTo(graphEventMed, 4),
    "median_wall_ms": roundTo(graphWallMed, 4),
    "min_event_ms": roundTo(min(graphRun.eventMs), 4),
  }
  report["speedup_event"] = %roundTo(eventRatio, 2)
  report["speedup_wall"] = %roundTo(wallRatio, 2)
  report["check"] = %*{
    "elements": directOut.len,
    "different_elements": diff.different,
    "max_abs_diff": diff.maxAbs,
    "output_finite": finite,
  }
  report["wall_seconds"] = %roundTo(epochTime() - started, 2)

  let ok = diff.different == 0 and finite and nodeCount > 0
  let status = if ok: "PASS" else: "FAIL"
  report["status"] = %status
  writeFile(outPath, pretty(report))
  echo &"cuda_graphs: {status} direto_evento={directEventMed:.4f} ms " &
       &"grafo_evento={graphEventMed:.4f} ms ganho_evento=" &
       &"{eventRatio:.2f}x ganho_parede={wallRatio:.2f}x " &
       &"(json: {outPath})"
  quit(if ok: 0 else: 1)

main()
