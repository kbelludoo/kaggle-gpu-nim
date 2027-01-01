## nccl_allreduce — primeira coletiva NCCL real entre as 2 Tesla T4
## do Kaggle, em Nim puro via dynlib (sem .cu, sem cabeçalho C no
## build). A sonda --nvidia-probe provou NCCL presente e 2 GPUs
## visíveis; aqui o all-reduce de soma FP32 roda de verdade nos
## 2 ranks, com conferência exata elemento a elemento e banda
## medida por tamanho — a base do data-parallel do treinador
## ternário (somar gradientes/trits entre GPUs).
##
## Processo único, 2 ranks: ncclCommInitAll cria os 2 comunicadores
## de uma vez (o caminho do NCCL para várias GPUs num processo só;
## ncclCommInitRank recebe o ncclUniqueId por valor — struct de
## 128 bytes — e a primeira prova com ponteiro voltou
## "invalid argument"), e ncclGroupStart/End envolve cada
## ncclAllReduce. Buffers send/recv separados por GPU, stream
## própria por rank.
##
## Tamanhos: 1.024 / 65.536 / 1.048.576 / 16.777.216 elementos
## FP32 (4 KiB / 256 KiB / 4 MiB / 64 MiB por rank). Rank r
## preenche (i mod 1024) + r*1000 — inteiros pequenos exatos em
## FP32 — e a soma esperada (i mod 1024)*2 + 1000 é conferida
## elemento a elemento nos 2 ranks, sem tolerância. Tempo mediano
## por all-reduce com relógio monotônico após sincronizar as
## 2 streams; banda algorítmica = bytes/tempo e de barramento =
## algorítmica * 2*(n-1)/n (fator 1 para n=2). O transporte
## interno (P2P via PCIe ou staging) é decisão do NCCL e não é
## medido aqui; peer access é reportado à parte. T4 não tem
## NVLink: o teto esperado é o PCIe entre as placas.
##
## Constantes de enum (cabeçalho oficial nccl.h / cuda_runtime):
##   ncclDataType_t Float32=7; ncclRedOp_t Sum=0;
##   cudaMemcpyKind H2D=1, D2H=2.
## ncclUniqueId tem 128 bytes opacos.
##
## Uso:
##   nim c -d:release --mm:orc -o:build/nccl_allreduce resident/nccl_allreduce.nim
##   ./build/nccl_allreduce --self-test-cpu [--out metrics_nccl.json]
##   ./build/nccl_allreduce [--out metrics_nccl.json]  # no Kaggle
##
## Saída: resumo no stdout + metrics_nccl.json. Exit 0 só com PASS
## (2 GPUs, coletiva executada, 0 divergências nos 4 tamanhos e
## tempos medidos; banda baixa é resultado, não falha).

import std/[algorithm, dynlib, json, math, monotimes, os, strformat,
            strutils, times]

const
  NcclFloat32 = 7'i32
  NcclSum = 0'i32
  MemcpyH2D = 1'i32
  MemcpyD2H = 2'i32
  NRanks = 2
  Sizes = [1_024, 65_536, 1_048_576, 16_777_216]  # elementos FP32
  WarmupReps = [5, 5, 5, 3]
  TimedReps = [50, 50, 20, 10]

proc fillValue(i, rank: int): float32 =
  float32(i mod 1024) + float32(rank * 1000)

proc expectedSum(i: int): float32 =
  float32(i mod 1024) * 2.0'f32 + 1000.0'f32

proc busFactor(n: int): float64 =
  ## Fator algorítmica -> barramento do all-reduce em anel.
  2.0 * float64(n - 1) / float64(n)

proc median(xs: seq[float64]): float64 =
  var s = xs
  s.sort()
  let mid = s.len div 2
  if s.len mod 2 == 1: s[mid] else: (s[mid - 1] + s[mid]) / 2.0

proc roundTo(x: float64, places: int): float64 =
  let p = pow(10.0, float64(places))
  round(x * p) / p

proc countDivergent(got: seq[float32]): int =
  for i in 0 ..< got.len:
    if got[i] != expectedSum(i): result += 1

# ---------------------------------------------------------------------------
# dynlib: cudart (device/stream/memória) + NCCL (coletiva)
# ---------------------------------------------------------------------------

type
  FnMalloc = proc(p: ptr pointer, size: csize_t): cint {.cdecl.}
  FnFree = proc(p: pointer): cint {.cdecl.}
  FnMemcpy = proc(dst, src: pointer, count: csize_t, kind: cint): cint {.cdecl.}
  FnIntPtr = proc(p: ptr cint): cint {.cdecl.}
  FnSetDevice = proc(dev: cint): cint {.cdecl.}
  FnErrStr = proc(err: cint): cstring {.cdecl.}
  FnPtrPtr = proc(p: ptr pointer): cint {.cdecl.}
  FnPtr = proc(p: pointer): cint {.cdecl.}
  FnCanPeer = proc(can: ptr cint, dev, peer: cint): cint {.cdecl.}

  FnNcclVersion = proc(version: ptr cint): cint {.cdecl.}
  FnNcclCommInitAll = proc(comms: ptr pointer, ndev: cint,
                           devlist: ptr cint): cint {.cdecl.}
  FnNcclAllReduce = proc(send, recv: pointer, count: csize_t,
                         datatype, op: cint, comm, stream: pointer): cint {.cdecl.}
  FnNcclGroup = proc(): cint {.cdecl.}

  FnCuInit = proc(flags: cuint): cint {.cdecl.}
  FnCuCount = proc(p: ptr cint): cint {.cdecl.}
  FnCuGet = proc(dev: ptr cint, idx: cint): cint {.cdecl.}
  FnCuName = proc(buf: cstring, len: cint, dev: cint): cint {.cdecl.}
  FnCuAttr = proc(p: ptr cint, attr: cint, dev: cint): cint {.cdecl.}

  Api = object
    cudaMalloc: FnMalloc
    cudaFree: FnFree
    cudaMemcpy: FnMemcpy
    cudaGetDeviceCount: FnIntPtr
    cudaSetDevice: FnSetDevice
    cudaGetErrorString: FnErrStr
    cudaRuntimeGetVersion: FnIntPtr
    cudaStreamCreate: FnPtrPtr
    cudaStreamDestroy: FnPtr
    cudaStreamSynchronize: FnPtr
    cudaDeviceCanAccessPeer: FnCanPeer
    ncclGetVersion: FnNcclVersion
    ncclCommInitAll: FnNcclCommInitAll
    ncclCommDestroy: FnPtr
    ncclAllReduce: FnNcclAllReduce
    ncclGroupStart: FnNcclGroup
    ncclGroupEnd: FnNcclGroup
    ncclGetErrorString: FnErrStr
    cudartPath: string
    ncclPath: string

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
  let (nccl, ncclPath) = tryLoad([
    "/usr/lib/x86_64-linux-gnu/libnccl.so.2",
    "/usr/local/cuda/lib64/libnccl.so.2",
    "libnccl.so.2", "libnccl.so"])
  if nccl == nil:
    return (api, "libnccl não carregável nos caminhos padrão")
  api.cudartPath = cudartPath
  api.ncclPath = ncclPath
  var missing: seq[string] = @[]
  api.cudaMalloc = sym[FnMalloc](cudart, "cudaMalloc", missing)
  api.cudaFree = sym[FnFree](cudart, "cudaFree", missing)
  api.cudaMemcpy = sym[FnMemcpy](cudart, "cudaMemcpy", missing)
  api.cudaGetDeviceCount = sym[FnIntPtr](cudart, "cudaGetDeviceCount", missing)
  api.cudaSetDevice = sym[FnSetDevice](cudart, "cudaSetDevice", missing)
  api.cudaGetErrorString = sym[FnErrStr](cudart, "cudaGetErrorString", missing)
  api.cudaRuntimeGetVersion = sym[FnIntPtr](cudart, "cudaRuntimeGetVersion", missing)
  api.cudaStreamCreate = sym[FnPtrPtr](cudart, "cudaStreamCreate", missing)
  api.cudaStreamDestroy = sym[FnPtr](cudart, "cudaStreamDestroy", missing)
  api.cudaStreamSynchronize = sym[FnPtr](cudart, "cudaStreamSynchronize", missing)
  api.cudaDeviceCanAccessPeer = sym[FnCanPeer](cudart, "cudaDeviceCanAccessPeer", missing)
  api.ncclGetVersion = sym[FnNcclVersion](nccl, "ncclGetVersion", missing)
  api.ncclCommInitAll = sym[FnNcclCommInitAll](nccl, "ncclCommInitAll", missing)
  api.ncclCommDestroy = sym[FnPtr](nccl, "ncclCommDestroy", missing)
  api.ncclAllReduce = sym[FnNcclAllReduce](nccl, "ncclAllReduce", missing)
  api.ncclGroupStart = sym[FnNcclGroup](nccl, "ncclGroupStart", missing)
  api.ncclGroupEnd = sym[FnNcclGroup](nccl, "ncclGroupEnd", missing)
  api.ncclGetErrorString = sym[FnErrStr](nccl, "ncclGetErrorString", missing)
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
# Prova nas 2 GPUs
# ---------------------------------------------------------------------------

type SizeResult = object
  elements: int
  bytes: int
  medianUs: float64
  algGbs: float64
  busGbs: float64
  divergent: array[NRanks, int]
  ok: bool

proc runProof(api: Api): tuple[status, error: string, gpuCount: int,
                               ncclVersion: int, peerAccess: bool,
                               sizes: seq[SizeResult]] =
  result.status = "FAIL"
  var count: cint = 0
  if api.cudaGetDeviceCount(addr count) != 0:
    result.error = "cudaGetDeviceCount falhou"
    return
  result.gpuCount = count.int
  if count < NRanks:
    result.error = &"só {count} GPU(s) visível(is); all-reduce exige {NRanks}"
    return
  var ver: cint = 0
  if api.ncclGetVersion(addr ver) == 0:
    result.ncclVersion = ver.int
  var can: cint = 0
  if api.cudaDeviceCanAccessPeer(addr can, 0, 1) == 0:
    result.peerAccess = can != 0

  template cudaCheck(expr: cint, what: string) =
    let rc = expr
    if rc != 0:
      result.error = what & ": " & $api.cudaGetErrorString(rc)
      return
  template ncclCheck(expr: cint, what: string) =
    let rc = expr
    if rc != 0:
      result.error = what & ": " & $api.ncclGetErrorString(rc)
      return

  var streams: array[NRanks, pointer]
  for r in 0 ..< NRanks:
    cudaCheck api.cudaSetDevice(cint(r)), "cudaSetDevice"
    cudaCheck api.cudaStreamCreate(addr streams[r]), "cudaStreamCreate"

  var comms: array[NRanks, pointer]
  var devlist: array[NRanks, cint] = [0'i32, 1'i32]
  ncclCheck api.ncclCommInitAll(addr comms[0], cint(NRanks),
                                addr devlist[0]), "ncclCommInitAll"

  let maxElems = Sizes[^1]
  var sendDev, recvDev: array[NRanks, pointer]
  for r in 0 ..< NRanks:
    cudaCheck api.cudaSetDevice(cint(r)), "cudaSetDevice(alloc)"
    cudaCheck api.cudaMalloc(addr sendDev[r], csize_t(maxElems * 4)), "cudaMalloc(send)"
    cudaCheck api.cudaMalloc(addr recvDev[r], csize_t(maxElems * 4)), "cudaMalloc(recv)"

  proc allReduceOnce(elems: int): string =
    ## Uma coletiva nos 2 ranks; "" se ok, senão a descrição do erro.
    let rc0 = api.ncclGroupStart()
    if rc0 != 0: return "ncclGroupStart: " & $api.ncclGetErrorString(rc0)
    for r in 0 ..< NRanks:
      let rc = api.ncclAllReduce(sendDev[r], recvDev[r], csize_t(elems),
                                 NcclFloat32, NcclSum, comms[r], streams[r])
      if rc != 0:
        discard api.ncclGroupEnd()
        return "ncclAllReduce: " & $api.ncclGetErrorString(rc)
    let rc1 = api.ncclGroupEnd()
    if rc1 != 0: return "ncclGroupEnd: " & $api.ncclGetErrorString(rc1)
    for r in 0 ..< NRanks:
      let rc = api.cudaStreamSynchronize(streams[r])
      if rc != 0:
        return "cudaStreamSynchronize: " & $api.cudaGetErrorString(rc)
    ""

  var host = newSeq[float32](maxElems)
  var allOk = true
  for si, elems in Sizes:
    var sr = SizeResult(elements: elems, bytes: elems * 4)
    # Preenche e sobe o padrão de cada rank (só os elems do tamanho).
    for r in 0 ..< NRanks:
      for i in 0 ..< elems: host[i] = fillValue(i, r)
      cudaCheck api.cudaSetDevice(cint(r)), "cudaSetDevice(h2d)"
      cudaCheck api.cudaMemcpy(sendDev[r], addr host[0],
                               csize_t(elems * 4), MemcpyH2D), "cudaMemcpy(H2D)"
    # Coletiva de conferência + cópia de volta dos 2 ranks.
    let errCheck = allReduceOnce(elems)
    if errCheck.len > 0:
      result.error = errCheck
      return
    for r in 0 ..< NRanks:
      cudaCheck api.cudaSetDevice(cint(r)), "cudaSetDevice(d2h)"
      cudaCheck api.cudaMemcpy(addr host[0], recvDev[r],
                               csize_t(elems * 4), MemcpyD2H), "cudaMemcpy(D2H)"
      sr.divergent[r] = countDivergent(host[0 ..< elems])
    # Aquecimento + repetições cronometradas (send intacto, recv
    # sobrescrito a cada coletiva).
    for _ in 1 .. WarmupReps[si]:
      let e = allReduceOnce(elems)
      if e.len > 0:
        result.error = e
        return
    var timesUs: seq[float64] = @[]
    for _ in 1 .. TimedReps[si]:
      let t0 = getMonoTime()
      let e = allReduceOnce(elems)
      let dt = getMonoTime() - t0
      if e.len > 0:
        result.error = e
        return
      timesUs.add float64(dt.inNanoseconds) / 1000.0
    sr.medianUs = median(timesUs)
    sr.algGbs = float64(sr.bytes) / (sr.medianUs * 1e-6) / 1e9
    sr.busGbs = sr.algGbs * busFactor(NRanks)
    sr.ok = sr.divergent[0] == 0 and sr.divergent[1] == 0 and sr.medianUs > 0
    if not sr.ok: allOk = false
    result.sizes.add sr

  for r in 0 ..< NRanks:
    discard api.ncclCommDestroy(comms[r])
    discard api.cudaSetDevice(cint(r))
    discard api.cudaFree(sendDev[r])
    discard api.cudaFree(recvDev[r])
    discard api.cudaStreamDestroy(streams[r])

  if allOk and result.sizes.len == Sizes.len:
    result.status = "PASS"
  else:
    result.error = "divergência ou tamanho sem medição (ver sizes)"

proc metricsJson(status, mode, error: string, gpuName: string,
                 ccMajor, ccMinor, gpuCount, ncclVersion: int,
                 peerAccess: bool, sizes: seq[SizeResult]): JsonNode =
  var arr = newJArray()
  for sr in sizes:
    arr.add %*{
      "elements": sr.elements,
      "bytes_per_rank": sr.bytes,
      "median_us": roundTo(sr.medianUs, 1),
      "alg_bandwidth_gbs": roundTo(sr.algGbs, 2),
      "bus_bandwidth_gbs": roundTo(sr.busGbs, 2),
      "divergent_rank0": sr.divergent[0],
      "divergent_rank1": sr.divergent[1],
      "ok": sr.ok
    }
  %*{
    "suite": "nccl_allreduce",
    "mode": mode,
    "status": status,
    "error": error,
    "gpu_name": gpuName,
    "cc": &"{ccMajor}.{ccMinor}",
    "gpu_count": gpuCount,
    "ranks": NRanks,
    "nccl_version": ncclVersion,
    "peer_access_0_to_1": peerAccess,
    "transport_measured": false,
    "sizes": arr
  }

# ---------------------------------------------------------------------------
# Self-test CPU (sem GPU): padrão, soma esperada, banda, mediana, JSON
# ---------------------------------------------------------------------------

proc selfTest(): tuple[ok: bool, checks: int] =
  var checks = 0
  var failures = 0
  template check(cond: bool, name: string) =
    checks += 1
    if not cond:
      failures += 1
      echo "FALHA self-test: ", name
  # Soma esperada = preenchimento rank0 + rank1, exata em FP32.
  for i in [0, 1, 1023, 1024, 65_535, 1_000_000]:
    check fillValue(i, 0) + fillValue(i, 1) == expectedSum(i),
          &"soma exata i={i}"
  check expectedSum(0) == 1000.0'f32, "soma i=0"
  check expectedSum(1023) == 3046.0'f32, "soma i=1023"
  # Divergência: vetor certo conta 0; um elemento errado conta 1.
  var good = newSeq[float32](2048)
  for i in 0 ..< good.len: good[i] = expectedSum(i)
  check countDivergent(good) == 0, "vetor certo sem divergência"
  good[777] += 1.0'f32
  check countDivergent(good) == 1, "um elemento errado conta 1"
  # Fator de barramento: n=2 -> 1; n=4 -> 1,5.
  check abs(busFactor(2) - 1.0) < 1e-12, "busFactor(2)=1"
  check abs(busFactor(4) - 1.5) < 1e-12, "busFactor(4)=1.5"
  # Banda: 64 MiB em 10 ms = 6,71 GB/s algorítmica.
  let gbs = float64(16_777_216 * 4) / 0.010 / 1e9
  check abs(gbs - 6.71) < 0.01, "banda 64MiB/10ms"
  # Mediana ímpar e par.
  check median(@[3.0, 1.0, 2.0]) == 2.0, "mediana ímpar"
  check median(@[4.0, 1.0, 2.0, 3.0]) == 2.5, "mediana par"
  # Tamanhos declarados crescentes, bytes = elementos*4.
  for si in 1 ..< Sizes.len:
    check Sizes[si] > Sizes[si - 1], "tamanhos crescentes"
  check Sizes[^1] * 4 == 64 * 1024 * 1024, "maior tamanho 64 MiB"
  # Forma do JSON com um resultado sintético.
  let fake = @[SizeResult(elements: 1024, bytes: 4096, medianUs: 25.0,
                          algGbs: 0.16, busGbs: 0.16, ok: true)]
  let j = metricsJson("PASS", "self-test-cpu", "", "?", -1, -1, 0, 0,
                      false, fake)
  check j["status"].getStr() == "PASS", "JSON status"
  check j["sizes"].len == 1 and j["sizes"][0]["ok"].getBool(), "JSON sizes"
  check j["transport_measured"].getBool() == false, "JSON transporte declarado"
  (failures == 0, checks)

proc main() =
  var selfTestCpu = false
  var outPath = "metrics_nccl.json"
  var i = 1
  while i <= paramCount():
    case paramStr(i)
    of "--self-test-cpu": selfTestCpu = true
    of "--out":
      i += 1
      if i <= paramCount(): outPath = paramStr(i)
    else: discard
    i += 1

  if selfTestCpu:
    let (ok, checks) = selfTest()
    let status = if ok: "PASS" else: "FAIL"
    writeFile(outPath, pretty(metricsJson(status, "self-test-cpu", "",
                                         "?", -1, -1, 0, 0, false, @[])))
    echo &"self-test-cpu: {checks} checagens, status={status}"
    quit(if ok: 0 else: 1)

  let info = gpuInfo()
  let (api, loadErr) = loadApi()
  if loadErr.len > 0:
    writeFile(outPath, pretty(metricsJson("FAIL", "gpu", loadErr, info.name,
                                         info.ccMajor, info.ccMinor,
                                         info.count, 0, false, @[])))
    echo "FAIL: ", loadErr
    quit(1)
  let proof = runProof(api)
  writeFile(outPath, pretty(metricsJson(proof.status, "gpu", proof.error,
                                       info.name, info.ccMajor,
                                       info.ccMinor, proof.gpuCount,
                                       proof.ncclVersion, proof.peerAccess,
                                       proof.sizes)))
  echo &"gpu={info.name} cc={info.ccMajor}.{info.ccMinor} " &
       &"gpu_count={proof.gpuCount} nccl_version={proof.ncclVersion} " &
       &"peer_access={proof.peerAccess}"
  for sr in proof.sizes:
    echo &"elements={sr.elements} bytes={sr.bytes} " &
         &"median_us={sr.medianUs:.1f} alg_gbs={sr.algGbs:.2f} " &
         &"bus_gbs={sr.busGbs:.2f} divergent={sr.divergent[0]}/{sr.divergent[1]} " &
         &"ok={sr.ok}"
  echo &"status={proof.status}" &
       (if proof.error.len > 0: " error=" & proof.error else: "")
  quit(if proof.status == "PASS": 0 else: 1)

main()
