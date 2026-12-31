## nvidia_probe — sonda Nim puro das bibliotecas Nvidia do container.
##
## Mede de verdade o que existe no ambiente onde roda (Kaggle Tesla T4):
## GPUs visíveis (nome, compute capability, contagem — caminho T4 x2),
## CUDA runtime/driver, cuBLAS, cuBLASLt, cuDNN, NCCL, cuRAND, cuSOLVER,
## cuSPARSE, cuFFT, CUTLASS/CUB/Thrust (cabeçalhos), TensorRT, NVML,
## CUDA Graphs (símbolos) e nvcc.
##
## Regra de verdade: presente só com evidência (arquivo encontrado nos
## caminhos padrão do container, versão lida de cabeçalho/soname ou
## função de versão chamada via dynlib quando a assinatura é conhecida
## e segura). Ausente é declarado ausente. Nenhuma versão vem de
## memória ou documentação: o campo `version` é montado só do que foi
## lido, e `evidence` diz exatamente de onde cada número saiu.
##
## Uso:
##   nim c -d:release --mm:orc -o:build/nvidia_probe resident/nvidia_probe.nim
##   ./build/nvidia_probe --self-test-cpu [--out metrics_probe.json]
##   ./build/nvidia_probe [--out metrics_probe.json]   # dentro do Kaggle
##
## Saída: tabela no stdout + metrics_probe.json. Exit 0 só com PASS
## (modo probe: >= 1 GPU, >= 12 itens, cudart e driver presentes).

import std/[dynlib, json, os, osproc, sequtils, strformat, strutils]

type
  Item = object
    name: string
    present: bool
    version: string
    path: string
    evidence: seq[string]

  GpuInfo = object
    index: int
    name: string
    ccMajor: int
    ccMinor: int
    memBytes: int64
    smCount: int

# Assinaturas C conhecidas e seguras para chamar via dynlib.
type
  FnIntPtr = proc(p: ptr cint): cint {.cdecl.}
  FnUint = proc(flags: cuint): cint {.cdecl.}
  FnSizeT = proc(): csize_t {.cdecl.}
  FnCint = proc(): cint {.cdecl.}
  FnHandleCreate = proc(h: ptr pointer): cint {.cdecl.}
  FnHandleVersion = proc(h: pointer, p: ptr cint): cint {.cdecl.}
  FnHandleDestroy = proc(h: pointer): cint {.cdecl.}
  FnDevCount = proc(p: ptr cint): cint {.cdecl.}
  FnDevGet = proc(dev: ptr cint, idx: cint): cint {.cdecl.}
  FnDevName = proc(buf: cstring, len: cint, dev: cint): cint {.cdecl.}
  FnDevAttr = proc(p: ptr cint, attr: cint, dev: cint): cint {.cdecl.}
  FnDevMem = proc(p: ptr csize_t, dev: cint): cint {.cdecl.}
  FnNvmlStr = proc(buf: cstring, len: cuint): cint {.cdecl.}
  FnNvmlCount = proc(p: ptr cuint): cint {.cdecl.}
  FnNvmlHandle = proc(idx: cuint, h: ptr pointer): cint {.cdecl.}
  FnNvmlName = proc(h: pointer, buf: cstring, len: cuint): cint {.cdecl.}

# ---------------------------------------------------------------------------
# Utilidades de versão (testáveis sem GPU)
# ---------------------------------------------------------------------------

proc parseSonameVersion*(filename: string): string =
  ## "libcudnn.so.9.10.2" -> "9.10.2"; "libnccl.so.2" -> "2";
  ## "libcublas.so" -> "".
  let idx = filename.find(".so.")
  if idx < 0: return ""
  let suffix = filename[idx + 4 .. ^1]
  if suffix.len == 0: return ""
  for part in suffix.split('.'):
    if part.len == 0: return ""
    for ch in part:
      if ch notin '0' .. '9': return ""
  suffix

proc versionTuple(v: string): seq[int] =
  if v.len == 0: return @[]
  for part in v.split('.'):
    try: result.add parseInt(part)
    except ValueError: result.add 0

proc cmpVersion(a, b: string): int =
  let ta = versionTuple(a)
  let tb = versionTuple(b)
  for i in 0 ..< max(ta.len, tb.len):
    let va = if i < ta.len: ta[i] else: 0
    let vb = if i < tb.len: tb[i] else: 0
    if va != vb: return cmp(va, vb)
  cmp(ta.len, tb.len)

proc decodeCudaVersion*(raw: int): string =
  ## Formato documentado do CUDA: 12080 -> "12.8" (1000*major + 10*minor).
  if raw <= 0: return ""
  let major = raw div 1000
  let minor = (raw mod 1000) div 10
  let patch = raw mod 10
  if patch > 0: &"{major}.{minor}.{patch}" else: &"{major}.{minor}"

proc parseMacroInt*(headerText, macroName: string): int =
  ## Read only a whole decimal literal (optionally parenthesized).
  ## A numeric prefix of an expression, hex/octal constant or another macro
  ## is not evidence of a version. Trailing comments are harmless.
  const ws = {' ', '\t', '\r'}
  for line in headerText.splitLines():
    let t = line.strip()
    if not t.startsWith("#"): continue
    let directive = t[1 .. ^1].strip()
    if not directive.startsWith("define") or directive.len <= 6 or
        directive[6] notin ws: continue
    let rest = directive[6 .. ^1].strip()
    if not rest.startsWith(macroName) or rest.len <= macroName.len or
        rest[macroName.len] notin ws: continue
    let value = rest[macroName.len .. ^1].strip()
    if value.len == 0: return -1
    var i = 0
    let paren = value[0] == '('
    if paren: inc i
    while i < value.len and value[i] in ws: inc i
    let start = i
    while i < value.len and value[i] in '0' .. '9': inc i
    if start == i: return -1
    let digits = value[start ..< i]
    # C integers with a leading zero are octal (except zero itself).
    if digits.len > 1 and digits[0] == '0': return -1
    while i < value.len and value[i] in ws: inc i
    if paren:
      if i >= value.len or value[i] != ')': return -1
      inc i
    while i < value.len:
      while i < value.len and value[i] in ws: inc i
      if i >= value.len: break
      if value[i] == '/' and i + 1 < value.len:
        if value[i + 1] == '/': break
        if value[i + 1] == '*':
          let close = value.find("*/", i + 2)
          if close < 0: return -1
          i = close + 2
          continue
      return -1
    try: return parseInt(digits)
    except ValueError: return -1
  -1

proc macroVersion(headerText: string, macros: seq[string]): string =
  ## Junta macros MAJOR/MINOR/PATCH lidas do cabeçalho; "" se faltar a 1ª.
  var parts: seq[string] = @[]
  for m in macros:
    let v = parseMacroInt(headerText, m)
    if v < 0:
      if parts.len == 0: return ""
      break
    parts.add $v
  parts.join(".")

# ---------------------------------------------------------------------------
# Caminhos padrão do container
# ---------------------------------------------------------------------------

proc addDir(dirs: var seq[string], path: string) =
  if path.len > 0 and path notin dirs and dirExists(path):
    dirs.add path

proc pythonSiteDirs(): seq[string] =
  ## dist-packages/site-packages dos Pythons do container (bounded:
  ## só um nível de python3.* em raízes conhecidas, sem varrer o disco).
  for root in ["/usr/local/lib", "/usr/local/lib64", "/opt/conda/lib",
               "/usr/lib", "/opt/conda/envs"]:
    if not dirExists(root): continue
    for kind, path in walkDir(root):
      if kind notin {pcDir, pcLinkToDir}: continue
      let base = extractFilename(path)
      if base.startsWith("python3"):
        for sub in ["dist-packages", "site-packages"]:
          result.addDir(path / sub)
      elif root == "/opt/conda/envs":
        for sub in ["lib"]:
          let libDir = path / sub
          if dirExists(libDir):
            for k2, p2 in walkDir(libDir):
              if k2 in {pcDir, pcLinkToDir} and
                 extractFilename(p2).startsWith("python3"):
                for s2 in ["dist-packages", "site-packages"]:
                  result.addDir(p2 / s2)

proc cudaRoots(): seq[string] =
  result.addDir("/usr/local/cuda")
  if dirExists("/usr/local"):
    for kind, path in walkDir("/usr/local"):
      if kind in {pcDir, pcLinkToDir} and
         extractFilename(path).startsWith("cuda-"):
        result.addDir(path)

proc libSearchDirs(): seq[string] =
  for entry in getEnv("LD_LIBRARY_PATH").split(':'):
    result.addDir(entry.strip())
  for root in cudaRoots():
    result.addDir(root / "lib64")
    result.addDir(root / "targets" / "x86_64-linux" / "lib")
    result.addDir(root / "lib64" / "stubs")
    result.addDir(root / "targets" / "x86_64-linux" / "lib" / "stubs")
  for d in ["/usr/lib/x86_64-linux-gnu", "/usr/lib64-nvidia",
            "/usr/lib/nvidia", "/usr/lib64", "/usr/lib",
            "/usr/local/lib", "/opt/conda/lib", "/opt/nvidia/lib64"]:
    result.addDir(d)
  for site in pythonSiteDirs():
    let nvidiaDir = site / "nvidia"
    if dirExists(nvidiaDir):
      for kind, path in walkDir(nvidiaDir):
        if kind in {pcDir, pcLinkToDir}:
          result.addDir(path / "lib")
    result.addDir(site / "torch" / "lib")
    result.addDir(site / "tensorrt_libs")
    result.addDir(site / "tensorrt" / "lib")

proc includeSearchDirs(): seq[string] =
  for root in cudaRoots():
    result.addDir(root / "include")
    result.addDir(root / "targets" / "x86_64-linux" / "include")
  for d in ["/usr/include", "/usr/include/x86_64-linux-gnu",
            "/usr/local/include", "/opt/conda/include"]:
    result.addDir(d)
  for site in pythonSiteDirs():
    let nvidiaDir = site / "nvidia"
    if dirExists(nvidiaDir):
      for kind, path in walkDir(nvidiaDir):
        if kind in {pcDir, pcLinkToDir}:
          result.addDir(path / "include")
    result.addDir(site / "tensorrt" / "include")
    result.addDir(site / "cutlass_library" / "source" / "include")
    result.addDir(site / "torch" / "include")
    result.addDir(site / "include")

# ---------------------------------------------------------------------------
# Busca de biblioteca / cabeçalho
# ---------------------------------------------------------------------------

type LibHit = object
  path: string
  sonameVersion: string
  candidates: seq[string]

proc findLib(base: string, dirs: seq[string]): LibHit =
  ## Procura `base` (ex.: "libcudnn.so") e variantes versionadas
  ## (libcudnn.so.9.10.2) nos diretórios candidatos. Prefere soname
  ## versionado fora de stubs/ (stub é só para link, não é a lib real).
  var bestScore = (-1, "")
  for dir in dirs:
    if not dirExists(dir): continue
    for kind, path in walkDir(dir):
      if kind notin {pcFile, pcLinkToFile}: continue
      let name = extractFilename(path)
      if name != base and not name.startsWith(base & "."): continue
      var ver = parseSonameVersion(name)
      if ver.len == 0 and kind == pcLinkToFile:
        try:
          let target = expandSymlink(path)
          ver = parseSonameVersion(extractFilename(target))
        except OSError:
          discard
      result.candidates.add path
      let stubPenalty = if "/stubs" in path: 0 else: 1
      let score = (stubPenalty, ver)
      if score[0] > bestScore[0] or
         (score[0] == bestScore[0] and cmpVersion(score[1], bestScore[1]) > 0):
        bestScore = score
        result.path = path
        result.sonameVersion = ver

proc findHeader(rel: string, dirs: seq[string]): string =
  for dir in dirs:
    let candidate = dir / rel
    if fileExists(candidate):
      return candidate
  ""

proc readHeaderCapped(path: string): string =
  ## Cabeçalhos de versão são pequenos; teto evita ler arquivo gigante.
  try:
    let size = getFileSize(path)
    if size > 4_000_000:
      let f = open(path)
      defer: f.close()
      result = newString(4_000_000)
      let n = f.readBuffer(addr result[0], result.len)
      result.setLen(n)
    else:
      result = readFile(path)
  except IOError, OSError:
    result = ""

proc loadLibEvidence(hit: LibHit, item: var Item): LibHandle =
  ## Tenta dlopen pelo caminho encontrado e, se falhar, pelo soname
  ## (busca do sistema). Registra o desfecho como evidência.
  if hit.path.len == 0: return nil
  result = loadLib(hit.path)
  if result != nil:
    item.evidence.add &"dlopen ok: {hit.path}"
    return
  let soname = extractFilename(hit.path)
  result = loadLib(soname)
  if result != nil:
    item.evidence.add &"dlopen pelo caminho falhou; dlopen por soname ok: {soname}"
  else:
    item.evidence.add &"arquivo presente, mas dlopen falhou: {hit.path}"

# ---------------------------------------------------------------------------
# Sonda genérica de biblioteca
# ---------------------------------------------------------------------------

type LibSpec = object
  name: string
  base: string            # ex.: "libcudnn.so"; "" = só cabeçalhos
  headerRels: seq[string] # candidatos de cabeçalho de versão
  headerMacros: seq[string]
  headerRawMacro: string  # macro única estilo CUDA_VERSION (decode)
  versionSymbol: string   # símbolo de versão chamável ("" = não chamar)
  versionKind: string     # "intptr" | "sizet" | "cint" | "handle" | ""
  presenceSymbols: seq[string]

proc probeLib(spec: LibSpec, libDirs, incDirs: seq[string],
              handle: var LibHandle): Item =
  result.name = spec.name
  var headerVersion = ""
  var headerPath = ""
  for rel in spec.headerRels:
    headerPath = findHeader(rel, incDirs)
    if headerPath.len > 0:
      let text = readHeaderCapped(headerPath)
      if spec.headerRawMacro.len > 0:
        let raw = parseMacroInt(text, spec.headerRawMacro)
        if raw > 0:
          headerVersion = decodeCudaVersion(raw)
          result.evidence.add &"cabeçalho {headerPath}: {spec.headerRawMacro}={raw} ({headerVersion})"
      elif spec.headerMacros.len > 0:
        headerVersion = macroVersion(text, spec.headerMacros)
        if headerVersion.len > 0:
          result.evidence.add &"cabeçalho {headerPath}: macros {spec.headerMacros.join(\"/\")} = {headerVersion}"
      if headerVersion.len == 0:
        result.evidence.add &"cabeçalho presente sem macro de versão lida: {headerPath}"
      break

  var fnRaw = -1
  var fnDecoded = ""
  if spec.base.len > 0:
    let hit = findLib(spec.base, libDirs)
    if hit.path.len > 0:
      result.present = true
      result.path = hit.path
      result.evidence.add &"arquivo encontrado: {hit.path}" &
        (if hit.sonameVersion.len > 0: &" (soname {hit.sonameVersion})" else: "")
      if hit.candidates.len > 1:
        let others = hit.candidates.filterIt(it != hit.path)
        let shown = others[0 ..< min(others.len, 5)].join(", ")
        result.evidence.add &"outros candidatos ({others.len}): {shown}" &
          (if others.len > 5: " ..." else: "")
      handle = loadLibEvidence(hit, result)
      if handle != nil:
        for sym in spec.presenceSymbols:
          let found = symAddr(handle, cstring(sym)) != nil
          result.evidence.add &"símbolo {sym}: " &
            (if found: "resolvido" else: "NÃO resolvido")
        if spec.versionSymbol.len > 0:
          let sym = symAddr(handle, cstring(spec.versionSymbol))
          if sym == nil:
            result.evidence.add &"símbolo de versão {spec.versionSymbol}: NÃO resolvido"
          else:
            case spec.versionKind
            of "intptr":
              var v: cint = 0
              let rc = cast[FnIntPtr](sym)(addr v)
              if rc == 0 and v > 0:
                fnRaw = v.int
                result.evidence.add &"{spec.versionSymbol}() retornou raw={v}"
              else:
                result.evidence.add &"{spec.versionSymbol}() rc={rc} valor={v}"
            of "sizet":
              let v = cast[FnSizeT](sym)()
              if v > 0:
                fnRaw = v.int
                result.evidence.add &"{spec.versionSymbol}() retornou raw={v}"
            of "cint":
              let v = cast[FnCint](sym)()
              if v > 0:
                fnRaw = v.int
                result.evidence.add &"{spec.versionSymbol}() retornou raw={v}"
            of "handle":
              # create/getVersion/destroy com nomes derivados do prefixo
              discard
            else:
              discard
      if result.version.len == 0:
        result.version = if headerVersion.len > 0: headerVersion
                         elif hit.sonameVersion.len > 0: hit.sonameVersion
                         elif fnRaw > 0: &"raw={fnRaw}"
                         else: ""
    else:
      result.evidence.add &"{spec.base} não encontrado em {libDirs.len} diretórios candidatos"
  else:
    # Item só de cabeçalhos (CUTLASS/CUB/Thrust)
    if headerPath.len > 0:
      result.present = true
      result.path = headerPath
      result.version = headerVersion
    else:
      result.evidence.add &"cabeçalho {spec.headerRels.join(\" ou \")} não encontrado em {incDirs.len} diretórios candidatos"

  if result.present and headerVersion.len > 0 and result.version.len == 0:
    result.version = headerVersion
  if not result.present and headerPath.len > 0 and spec.base.len > 0:
    # Cabeçalho sem biblioteca: não conta como presente para linkar,
    # mas a evidência fica registrada.
    result.evidence.add "cabeçalho existe, biblioteca não: tratado como ausente para uso"
  discard fnDecoded

proc probeHandleVersion(item: var Item, handle: LibHandle,
                        createSym, versionSym, destroySym: string) =
  ## Versão via handle (cuBLAS/cuSPARSE): create -> getVersion -> destroy.
  if handle == nil: return
  let create = symAddr(handle, cstring(createSym))
  let getVer = symAddr(handle, cstring(versionSym))
  let destroy = symAddr(handle, cstring(destroySym))
  if create == nil or getVer == nil:
    item.evidence.add &"símbolos {createSym}/{versionSym} não resolvidos"
    return
  var h: pointer = nil
  let rcCreate = cast[FnHandleCreate](create)(addr h)
  if rcCreate != 0 or h == nil:
    item.evidence.add &"{createSym}() rc={rcCreate}"
    return
  var v: cint = 0
  let rcVer = cast[FnHandleVersion](getVer)(h, addr v)
  if rcVer == 0 and v > 0:
    item.evidence.add &"{versionSym}(handle) retornou raw={v}"
    if item.version.len == 0:
      item.version = &"raw={v}"
  else:
    item.evidence.add &"{versionSym}(handle) rc={rcVer} valor={v}"
  if destroy != nil:
    discard cast[FnHandleDestroy](destroy)(h)

# ---------------------------------------------------------------------------
# GPUs, NVML, CUDA Graphs, nvcc
# ---------------------------------------------------------------------------

proc probeGpus(driverHandle: LibHandle, item: var Item): seq[GpuInfo] =
  item.name = "GPUs visíveis"
  if driverHandle == nil:
    item.evidence.add "libcuda não carregável: contagem de GPUs não medida via driver"
  else:
    let cuInit = symAddr(driverHandle, "cuInit")
    let cuCount = symAddr(driverHandle, "cuDeviceGetCount")
    let cuGet = symAddr(driverHandle, "cuDeviceGet")
    let cuName = symAddr(driverHandle, "cuDeviceGetName")
    let cuAttr = symAddr(driverHandle, "cuDeviceGetAttribute")
    if cuInit == nil or cuCount == nil:
      item.evidence.add "símbolos cuInit/cuDeviceGetCount não resolvidos em libcuda"
    else:
      let rcInit = cast[FnUint](cuInit)(0)
      var count: cint = 0
      let rcCount = cast[FnDevCount](cuCount)(addr count)
      item.evidence.add &"cuInit(0) rc={rcInit}; cuDeviceGetCount rc={rcCount} count={count}"
      if rcInit == 0 and rcCount == 0 and count > 0:
        item.present = true
        for i in 0 ..< count.int:
          var gpu = GpuInfo(index: i, name: "?", ccMajor: -1, ccMinor: -1,
                            memBytes: -1, smCount: -1)
          var dev: cint = i.cint
          if cuGet != nil:
            discard cast[FnDevGet](cuGet)(addr dev, i.cint)
          if cuName != nil:
            var buf = newString(256)
            if cast[FnDevName](cuName)(cstring(buf), 256, dev) == 0:
              gpu.name = $cstring(buf)
          if cuAttr != nil:
            var v: cint = 0
            # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR=75, MINOR=76,
            # MULTIPROCESSOR_COUNT=16 (enum público do driver CUDA).
            if cast[FnDevAttr](cuAttr)(addr v, 75, dev) == 0: gpu.ccMajor = v.int
            if cast[FnDevAttr](cuAttr)(addr v, 76, dev) == 0: gpu.ccMinor = v.int
            if cast[FnDevAttr](cuAttr)(addr v, 16, dev) == 0: gpu.smCount = v.int
          let cuMem = symAddr(driverHandle, "cuDeviceTotalMem_v2")
          let cuMemAlt = symAddr(driverHandle, "cuDeviceTotalMem")
          let memFn = if cuMem != nil: cuMem else: cuMemAlt
          if memFn != nil:
            var bytes: csize_t = 0
            if cast[FnDevMem](memFn)(addr bytes, dev) == 0:
              gpu.memBytes = bytes.int64
          result.add gpu
          item.evidence.add &"GPU {i}: {gpu.name} CC {gpu.ccMajor}.{gpu.ccMinor} " &
            &"SMs={gpu.smCount} mem_bytes={gpu.memBytes}"
        if result.len > 0 and result[0].ccMajor > 0:
          item.version = &"{result[0].ccMajor}.{result[0].ccMinor} " &
                         &"(sm_{result[0].ccMajor}{result[0].ccMinor})"
  # Conferência cruzada com nvidia-smi (evidência independente).
  try:
    let (outp, rc) = execCmdEx(
      "nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version " &
      "--format=csv,noheader")
    if rc == 0 and outp.strip().len > 0:
      for line in outp.strip().splitLines():
        item.evidence.add &"nvidia-smi: {line.strip()}"
    else:
      item.evidence.add &"nvidia-smi query rc={rc} (sem saída utilizável)"
  except OSError as e:
    item.evidence.add &"nvidia-smi não executável: {e.msg}"

proc probeNvml(libDirs, incDirs: seq[string]): Item =
  var handle: LibHandle = nil
  result = probeLib(LibSpec(
    name: "NVML", base: "libnvidia-ml.so",
    headerRels: @["nvml.h"], headerMacros: @["NVML_API_VERSION"],
    presenceSymbols: @["nvmlInit_v2", "nvmlSystemGetDriverVersion",
                       "nvmlDeviceGetCount_v2"]), libDirs, incDirs, handle)
  if handle == nil: return
  let init = symAddr(handle, "nvmlInit_v2")
  let shutdown = symAddr(handle, "nvmlShutdown")
  if init == nil: return
  let rcInit = cast[FnCint](init)()
  result.evidence.add &"nvmlInit_v2() rc={rcInit}"
  if rcInit != 0: return
  let drvVer = symAddr(handle, "nvmlSystemGetDriverVersion")
  if drvVer != nil:
    var buf = newString(96)
    if cast[FnNvmlStr](drvVer)(cstring(buf), 96) == 0:
      let v = $cstring(buf)
      result.evidence.add &"nvmlSystemGetDriverVersion = {v}"
      result.version = v
  let countFn = symAddr(handle, "nvmlDeviceGetCount_v2")
  if countFn != nil:
    var n: cuint = 0
    if cast[FnNvmlCount](countFn)(addr n) == 0:
      result.evidence.add &"nvmlDeviceGetCount_v2 = {n}"
  let handleFn = symAddr(handle, "nvmlDeviceGetHandleByIndex_v2")
  let nameFn = symAddr(handle, "nvmlDeviceGetName")
  if handleFn != nil and nameFn != nil and countFn != nil:
    var n: cuint = 0
    if cast[FnNvmlCount](countFn)(addr n) == 0:
      for i in 0 ..< n.int:
        var h: pointer = nil
        if cast[FnNvmlHandle](handleFn)(i.cuint, addr h) == 0 and h != nil:
          var buf = newString(96)
          if cast[FnNvmlName](nameFn)(h, cstring(buf), 96) == 0:
            result.evidence.add &"NVML GPU {i}: {$cstring(buf)}"
  if shutdown != nil:
    discard cast[FnCint](shutdown)()

proc probeGraphs(cudartHandle, driverHandle: LibHandle): Item =
  result.name = "CUDA Graphs"
  var resolved: seq[string] = @[]
  if cudartHandle != nil:
    for sym in ["cudaGraphLaunch", "cudaGraphInstantiate",
                "cudaStreamBeginCapture"]:
      if symAddr(cudartHandle, cstring(sym)) != nil:
        resolved.add sym
      else:
        result.evidence.add &"símbolo {sym} NÃO resolvido em libcudart"
  if driverHandle != nil:
    for sym in ["cuGraphLaunch", "cuGraphInstantiate"]:
      if symAddr(driverHandle, cstring(sym)) != nil:
        resolved.add sym
  if resolved.len > 0:
    result.present = true
    result.evidence.add &"símbolos resolvidos: {resolved.join(\", \")}"
    result.version = "via runtime/driver (ver itens CUDA runtime/driver)"
  else:
    result.evidence.add "nenhum símbolo de CUDA Graphs resolvido"

proc probeNvcc(): Item =
  result.name = "nvcc (toolkit)"
  for root in cudaRoots():
    let vj = root / "version.json"
    if fileExists(vj):
      try:
        let text = readFile(vj)
        result.evidence.add &"{vj}: {text.strip()[0 ..< min(text.strip().len, 300)]}"
        let j = parseJson(text)
        if j.hasKey("cuda") and j["cuda"].hasKey("version"):
          result.version = j["cuda"]["version"].getStr("")
          result.present = true
          result.path = vj
      except CatchableError as e:
        result.evidence.add &"leitura de {vj} falhou: {e.msg}"
      break
  for cmd in ["nvcc --version", "/usr/local/cuda/bin/nvcc --version"]:
    try:
      let (outp, rc) = execCmdEx(cmd)
      if rc == 0 and outp.strip().len > 0:
        for line in outp.strip().splitLines():
          result.evidence.add &"nvcc: {line.strip()}"
        result.present = true
        if result.path.len == 0:
          result.path = cmd.split(' ')[0]
        # "Cuda compilation tools, release 13.0, V13.0.88"
        let idx = outp.find("release ")
        if idx >= 0 and result.version.len == 0:
          var v = ""
          for ch in outp[idx + 8 .. ^1]:
            if ch in '0' .. '9' or ch == '.': v.add ch
            else: break
          result.version = v
        break
      else:
        result.evidence.add &"{cmd} rc={rc}"
    except OSError as e:
      result.evidence.add &"{cmd} não executável: {e.msg}"
  if not result.present:
    result.evidence.add "nvcc não encontrado nem version.json do toolkit"

# ---------------------------------------------------------------------------
# Coleta completa
# ---------------------------------------------------------------------------

type Report = object
  items: seq[Item]
  gpus: seq[GpuInfo]
  libDirs: seq[string]
  incDirs: seq[string]
  ncclSymbolsAvailable: bool

proc multiGpuNcclViable(rep: Report): bool =
  ## Prerequisites only; no NCCL collective has been executed.
  rep.gpus.len >= 2 and rep.ncclSymbolsAvailable

proc collect(): Report =
  result.libDirs = libSearchDirs()
  result.incDirs = includeSearchDirs()
  let libDirs = result.libDirs
  let incDirs = result.incDirs

  var driverHandle: LibHandle = nil
  var driverItem = probeLib(LibSpec(
    name: "CUDA driver (libcuda)", base: "libcuda.so",
    headerRels: @["cuda.h"], headerRawMacro: "CUDA_VERSION",
    versionSymbol: "cuDriverGetVersion", versionKind: "intptr"),
    libDirs, incDirs, driverHandle)
  # Versão do driver decodificada da função (formato CUDA documentado).
  block:
    var rawDriver = -1
    for ev in driverItem.evidence:
      if ev.startsWith("cuDriverGetVersion() retornou raw="):
        rawDriver = parseInt(ev.split('=')[^1])
    if rawDriver > 0:
      driverItem.version = decodeCudaVersion(rawDriver)
      driverItem.evidence.add &"driver decodificado: {driverItem.version}"

  var gpuItem = Item()
  result.gpus = probeGpus(driverHandle, gpuItem)
  result.items.add gpuItem
  result.items.add driverItem

  var cudartHandle: LibHandle = nil
  var cudartItem = probeLib(LibSpec(
    name: "CUDA runtime (cudart)", base: "libcudart.so",
    headerRels: @["cuda.h"], headerRawMacro: "CUDA_VERSION",
    versionSymbol: "cudaRuntimeGetVersion", versionKind: "intptr"),
    libDirs, incDirs, cudartHandle)
  block:
    var rawRuntime = -1
    for ev in cudartItem.evidence:
      if ev.startsWith("cudaRuntimeGetVersion() retornou raw="):
        rawRuntime = parseInt(ev.split('=')[^1])
    if rawRuntime > 0:
      cudartItem.version = decodeCudaVersion(rawRuntime)
      cudartItem.evidence.add &"runtime decodificado: {cudartItem.version}"
  result.items.add cudartItem

  var h: LibHandle = nil
  var cublasItem = probeLib(LibSpec(
    name: "cuBLAS", base: "libcublas.so",
    headerRels: @["cublas_api.h"],
    headerMacros: @["CUBLAS_VER_MAJOR", "CUBLAS_VER_MINOR", "CUBLAS_VER_PATCH"],
    presenceSymbols: @["cublasCreate_v2", "cublasSgemm_v2"]),
    libDirs, incDirs, h)
  probeHandleVersion(cublasItem, h, "cublasCreate_v2",
                     "cublasGetVersion_v2", "cublasDestroy_v2")
  result.items.add cublasItem

  h = nil
  result.items.add probeLib(LibSpec(
    name: "cuBLASLt", base: "libcublasLt.so",
    headerRels: @["cublas_api.h"],
    headerMacros: @["CUBLAS_VER_MAJOR", "CUBLAS_VER_MINOR", "CUBLAS_VER_PATCH"],
    versionSymbol: "cublasLtGetVersion", versionKind: "sizet",
    presenceSymbols: @["cublasLtMatmul"]), libDirs, incDirs, h)

  h = nil
  result.items.add probeLib(LibSpec(
    name: "cuDNN", base: "libcudnn.so",
    headerRels: @["cudnn_version.h"],
    headerMacros: @["CUDNN_MAJOR", "CUDNN_MINOR", "CUDNN_PATCHLEVEL"],
    versionSymbol: "cudnnGetVersion", versionKind: "sizet",
    presenceSymbols: @["cudnnCreate", "cudnnConvolutionForward"]),
    libDirs, incDirs, h)

  h = nil
  result.items.add probeLib(LibSpec(
    name: "NCCL", base: "libnccl.so",
    headerRels: @["nccl.h"],
    headerMacros: @["NCCL_MAJOR", "NCCL_MINOR", "NCCL_PATCH"],
    versionSymbol: "ncclGetVersion", versionKind: "intptr",
    presenceSymbols: @["ncclCommInitRank", "ncclAllReduce"]),
    libDirs, incDirs, h)
  result.ncclSymbolsAvailable = h != nil and
    symAddr(h, "ncclCommInitRank") != nil and symAddr(h, "ncclAllReduce") != nil

  h = nil
  result.items.add probeLib(LibSpec(
    name: "cuRAND", base: "libcurand.so",
    headerRels: @["curand.h"],
    headerMacros: @["CURAND_VER_MAJOR", "CURAND_VER_MINOR", "CURAND_VER_PATCH"],
    versionSymbol: "curandGetVersion", versionKind: "intptr",
    presenceSymbols: @["curandCreateGenerator"]),
    libDirs, incDirs, h)

  h = nil
  result.items.add probeLib(LibSpec(
    name: "cuSOLVER", base: "libcusolver.so",
    headerRels: @["cusolver_common.h"],
    headerMacros: @["CUSOLVER_VER_MAJOR", "CUSOLVER_VER_MINOR",
                    "CUSOLVER_VER_PATCH"],
    presenceSymbols: @["cusolverDnCreate", "cusolverDnSgesvd"]),
    libDirs, incDirs, h)

  h = nil
  var cusparseItem = probeLib(LibSpec(
    name: "cuSPARSE", base: "libcusparse.so",
    headerRels: @["cusparse.h"],
    headerMacros: @["CUSPARSE_VER_MAJOR", "CUSPARSE_VER_MINOR",
                    "CUSPARSE_VER_PATCH"],
    presenceSymbols: @["cusparseCreate", "cusparseSpMM"]),
    libDirs, incDirs, h)
  probeHandleVersion(cusparseItem, h, "cusparseCreate",
                     "cusparseGetVersion", "cusparseDestroy")
  result.items.add cusparseItem

  h = nil
  result.items.add probeLib(LibSpec(
    name: "cuFFT", base: "libcufft.so",
    headerRels: @["cufft.h"],
    headerMacros: @["CUFFT_VER_MAJOR", "CUFFT_VER_MINOR", "CUFFT_VER_PATCH"],
    presenceSymbols: @["cufftPlan1d", "cufftExecC2C"]),
    libDirs, incDirs, h)

  h = nil
  result.items.add probeLib(LibSpec(
    name: "CUTLASS (cabeçalhos)", base: "",
    headerRels: @["cutlass/version.h", "cutlass/cutlass.h"],
    headerMacros: @["CUTLASS_MAJOR", "CUTLASS_MINOR", "CUTLASS_PATCH"]),
    libDirs, incDirs, h)

  h = nil
  var cubItem = probeLib(LibSpec(
    name: "CUB (cabeçalhos)", base: "",
    headerRels: @["cub/version.cuh", "cub/cub.cuh",
                  "cccl/cub/version.cuh", "cccl/cub/cub.cuh"],
    headerMacros: @["CUB_VERSION"]), libDirs, incDirs, h)
  if cubItem.present and cubItem.version.len > 0:
    cubItem.evidence.add &"CUB_VERSION raw={cubItem.version} (macro, sem decodificar)"
  result.items.add cubItem

  h = nil
  result.items.add probeLib(LibSpec(
    name: "Thrust (cabeçalhos)", base: "",
    headerRels: @["thrust/version.h", "cccl/thrust/version.h"],
    headerMacros: @["THRUST_MAJOR_VERSION", "THRUST_MINOR_VERSION",
                    "THRUST_SUBMINOR_VERSION"]),
    libDirs, incDirs, h)

  h = nil
  result.items.add probeLib(LibSpec(
    name: "TensorRT", base: "libnvinfer.so",
    headerRels: @["NvInferVersion.h"],
    headerMacros: @["NV_TENSORRT_MAJOR", "NV_TENSORRT_MINOR",
                    "NV_TENSORRT_PATCH", "NV_TENSORRT_BUILD"],
    versionSymbol: "getInferLibVersion", versionKind: "cint",
    presenceSymbols: @["createInferBuilder"]),
    libDirs, incDirs, h)

  h = nil
  result.items.add probeLib(LibSpec(
    name: "NVSHMEM", base: "libnvshmem_host.so",
    headerRels: @["nvshmem.h"],
    headerMacros: @["NVSHMEM_MAJOR_VERSION", "NVSHMEM_MINOR_VERSION",
                    "NVSHMEM_PATCH_VERSION"],
    presenceSymbols: @["nvshmem_init", "nvshmem_my_pe"]),
    libDirs, incDirs, h)

  h = nil
  result.items.add probeLib(LibSpec(
    name: "cuSPARSELt", base: "libcusparseLt.so",
    headerRels: @["cusparseLt.h"],
    headerMacros: @["CUSPARSELT_VER_MAJOR", "CUSPARSELT_VER_MINOR",
                    "CUSPARSELT_VER_PATCH"],
    presenceSymbols: @["cusparseLtInit", "cusparseLtMatmul"]),
    libDirs, incDirs, h)

  result.items.add probeNvml(libDirs, incDirs)
  result.items.add probeGraphs(cudartHandle, driverHandle)
  result.items.add probeNvcc()

proc reportJson(rep: Report, mode, status: string): JsonNode =
  var items = newJArray()
  for it in rep.items:
    var ev = newJArray()
    for e in it.evidence: ev.add %e
    items.add %*{
      "name": it.name, "present": it.present, "version": it.version,
      "path": it.path, "evidence": ev}
  var gpus = newJArray()
  for g in rep.gpus:
    gpus.add %*{
      "index": g.index, "name": g.name,
      "compute_capability": &"{g.ccMajor}.{g.ccMinor}",
      "sm_count": g.smCount, "memory_bytes": g.memBytes}
  %*{
    "probe": "nvidia_probe", "mode": mode, "status": status,
    "nim_version": NimVersion, "os": hostOS, "cpu": hostCPU,
    "gpu_count": rep.gpus.len,
    "nccl_symbols_available": rep.ncclSymbolsAvailable,
    "multi_gpu_nccl_viable": multiGpuNcclViable(rep),
    "gpus": gpus, "items": items,
    "searched_lib_dirs": rep.libDirs,
    "searched_include_dirs": rep.incDirs}

proc printTable(rep: Report) =
  echo "item".alignLeft(28) & " " & "estado".alignLeft(9) & " " &
       "versão".alignLeft(18) & " caminho"
  for it in rep.items:
    let estado = if it.present: "presente" else: "AUSENTE"
    echo &"{it.name:<28} {estado:<9} {it.version:<18} {it.path}"
    for ev in it.evidence:
      echo &"    evidência: {ev}"
  echo &"gpu_count={rep.gpus.len} multi_gpu_nccl_viable={multiGpuNcclViable(rep)}"

# ---------------------------------------------------------------------------
# Self-test CPU (lógica sem GPU) + main
# ---------------------------------------------------------------------------

proc selfTest(): bool =
  var checks = 0
  var failures = 0
  template check(cond: bool, rotulo: string) =
    inc checks
    if cond:
      echo "  ok: " & rotulo
    else:
      inc failures
      echo "  FALHOU: " & rotulo

  check parseSonameVersion("libcudnn.so.9.10.2") == "9.10.2", "soname 9.10.2"
  check parseSonameVersion("libnccl.so.2") == "2", "soname 2"
  check parseSonameVersion("libcublas.so") == "", "soname sem versão"
  check parseSonameVersion("libfoo.so.x") == "", "soname inválido"
  check decodeCudaVersion(12080) == "12.8", "decode CUDA 12080 -> 12.8"
  check decodeCudaVersion(13000) == "13.0", "decode CUDA 13000 -> 13.0"
  check decodeCudaVersion(0) == "", "decode CUDA 0 vazio"
  let hdr = "#define CUDNN_MAJOR 9\n#define CUDNN_MINOR 10\n" &
            "#define CUDNN_PATCHLEVEL 2\n#define CUDNN_MAJOR_EXTRA 99\n"
  check parseMacroInt(hdr, "CUDNN_MAJOR") == 9, "macro sem confundir prefixo"
  check macroVersion(hdr, @["CUDNN_MAJOR", "CUDNN_MINOR",
                            "CUDNN_PATCHLEVEL"]) == "9.10.2",
        "macroVersion 9.10.2"
  check parseMacroInt(hdr, "INEXISTENTE") == -1, "macro ausente = -1"
  check parseMacroInt("#define THRUST_MAJOR_VERSION (THRUST_VERSION / 100000)\n",
                      "THRUST_MAJOR_VERSION") == -1,
        "macro-expressão não vira versão"
  check parseMacroInt("#define X_VER (3)\n", "X_VER") == 3,
        "macro literal entre parênteses"
  check cmpVersion("9.10.2", "9.9.0") > 0, "cmpVersion 9.10 > 9.9"
  for invalid in ["#define X_VER1 9", "#define X_VER 1 + 2",
                  "#define X_VER 3*4", "#define X_VER (3) + 4",
                  "#define X_VER (3", "#define X_VER 0x10",
                  "#define X_VER 012", "#define X_VER 3 /* comment */ + 1",
                  "#define X_VER 3suffix", "#define X_VER 1.5",
                  "#define X_VER 1234567890123456789012345"]:
    check parseMacroInt(invalid, "X_VER") == -1, "rejeita: " & invalid
  for valid in ["#define X_VER 3", "#define X_VER (3)",
                "#define X_VER ( 3 )", "#define X_VER 3 // comment",
                "#define X_VER 3 /* comment */", "# define X_VER 3",
                "#define X_VER\t3"]:
    check parseMacroInt(valid, "X_VER") == 3, "aceita: " & valid
  let fakeTwo = Report(gpus: @[GpuInfo(index: 0), GpuInfo(index: 1)])
  check not reportJson(fakeTwo, "test", "PASS")["multi_gpu_nccl_viable"].getBool(),
        "duas GPUs sem evidência NCCL não provam viabilidade"
  let fakeReady = Report(gpus: fakeTwo.gpus, ncclSymbolsAvailable: true)
  check reportJson(fakeReady, "test", "PASS")["multi_gpu_nccl_viable"].getBool(),
        "duas GPUs e símbolos NCCL atendem pré-requisitos"
  let fakeSingle = Report(gpus: @[GpuInfo(index: 0)], ncclSymbolsAvailable: true)
  check not reportJson(fakeSingle, "test", "PASS")["multi_gpu_nccl_viable"].getBool(),
        "uma GPU não atende pré-requisitos multi-GPU"
  check not reportJson(fakeTwo, "test", "PASS")["nccl_symbols_available"].getBool(),
        "JSON separa evidência de símbolos NCCL da contagem de GPUs"


  # Busca em diretório sintético: lib versionada + cabeçalho.
  let tmp = getTempDir() / "nvidia_probe_selftest"
  createDir(tmp / "lib")
  createDir(tmp / "include")
  writeFile(tmp / "lib" / "libfalsa.so.1.2.3", "nao e uma lib real")
  writeFile(tmp / "include" / "falsa_version.h",
            "#define FALSA_MAJOR 1\n#define FALSA_MINOR 2\n#define FALSA_PATCH 3\n")
  var handle: LibHandle = nil
  let item = probeLib(LibSpec(
    name: "Falsa", base: "libfalsa.so",
    headerRels: @["falsa_version.h"],
    headerMacros: @["FALSA_MAJOR", "FALSA_MINOR", "FALSA_PATCH"]),
    @[tmp / "lib"], @[tmp / "include"], handle)
  check item.present, "lib sintética presente por arquivo"
  check item.version == "1.2.3", "versão sintética do cabeçalho"
  let absent = probeLib(LibSpec(name: "Nada", base: "libnada.so"),
                        @[tmp / "lib"], @[tmp / "include"], handle)
  check not absent.present, "lib inexistente declarada ausente"
  removeDir(tmp)

  # Coleta real neste host (sem exigir GPU): estrutura íntegra.
  let rep = collect()
  check rep.items.len >= 12, &"coleta com >= 12 itens ({rep.items.len})"
  var allNamed = true
  var absentDeclared = true
  for it in rep.items:
    if it.name.len == 0: allNamed = false
    if not it.present and it.evidence.len == 0: absentDeclared = false
    if it.present and it.evidence.len == 0: absentDeclared = false
  check allNamed, "todos os itens nomeados"
  check absentDeclared, "presente/ausente sempre com evidência"
  let j = reportJson(rep, "self-test-cpu", "PASS")
  check j["items"].len == rep.items.len, "JSON com todos os itens"
  check j.hasKey("gpu_count") and j.hasKey("multi_gpu_nccl_viable"),
        "JSON com gpu_count e multi_gpu_nccl_viable"

  echo &"self-test-cpu: {checks - failures}/{checks} checks"
  failures == 0

proc main() =
  var selfTestCpu = false
  var outPath = "metrics_probe.json"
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
    let rep = collect()
    let status = if ok: "PASS" else: "FAIL"
    writeFile(outPath, pretty(reportJson(rep, "self-test-cpu", status)))
    echo &"nvidia_probe self-test-cpu: {status} (json: {outPath})"
    quit(if ok: 0 else: 1)

  let rep = collect()
  printTable(rep)
  var cudartOk = false
  var driverOk = false
  for it in rep.items:
    if it.name.startsWith("CUDA runtime") and it.present: cudartOk = true
    if it.name.startsWith("CUDA driver") and it.present: driverOk = true
  let ok = rep.gpus.len >= 1 and rep.items.len >= 12 and cudartOk and driverOk
  let status = if ok: "PASS" else: "FAIL"
  writeFile(outPath, pretty(reportJson(rep, "probe", status)))
  echo &"nvidia_probe: {status} gpu_count={rep.gpus.len} " &
       &"itens={rep.items.len} nim={NimVersion} (json: {outPath})"
  quit(if ok: 0 else: 1)

main()
