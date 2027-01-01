## kaggle_gpu — CLI em Nim puro para disparar, acompanhar e baixar
## treinos/testes do torchnim em GPU no Kaggle via REST API v1.
##
## Build:
##   nim c -d:release -d:ssl --mm:orc --opt:size -o:build/kaggle_gpu.exe src/kaggle_gpu.nim
##
## Autenticação (ordem de precedência):
##   1. KAGGLE_API_TOKEN               -> Authorization: Bearer <token>
##   2. KAGGLE_USERNAME + KAGGLE_KEY   -> Authorization: Basic <base64(user:key)>
##   3. --creds <arquivo> ou ~/.kaggle/kaggle.json
##
## Proxy: respeita https_proxy/HTTPS_PROXY, http_proxy/HTTP_PROXY e
## all_proxy/ALL_PROXY, com bypass por no_proxy/NO_PROXY e localhost.
## O valor do proxy nunca é impresso.

import std/[algorithm, base64, httpclient, json, monotimes, os, strformat, strutils, times, uri]
import mini_ia, poll_observer

const
  DefaultApiBase = "https://www.kaggle.com/api/v1"
  DefaultRepo = "https://github.com/kbelludoo/torchnim.git"
  DefaultBranch = "main"
  DefaultTarget = "tests/test_cuda.nim"
  DefaultArch = "sm_75"
  DefaultNimVersion = "2.4.4"
  DefaultTimeoutSec = 30
  DefaultPollIntervalSec = 10
  DefaultMaxWaitSec = 3600

type
  AuthKind = enum
    akBearer = "bearer"
    akBasic = "basic"

  AuthInfo = object
    kind: AuthKind
    source: string
    username: string
    headerValue: string

  CliConfig = object
    cmd: string
    positionals: seq[string]
    credsPath: string
    apiBase: string
    slug: string
    title: string
    scriptPath: string
    outPath: string
    repo: string
    branch: string
    target: string
    targetArgs: string
    arch: string
    nimVersion: string
    saveGlobs: seq[string]
    datasets: seq[string]
    competitions: seq[string]
    kernelSources: seq[string]
    modelSources: seq[string]
    enableGpu: bool
    enableTpu: bool
    enableInternet: bool
    isPrivate: bool
    machineShape: string
    autoSlug: bool
    residentMode: bool
    residentTernaryMode: bool
    residentTftMode: bool
    nvidiaProbeMode: bool
    cublasltMode: bool
    cudaGraphsMode: bool
    ncclMode: bool
    ternaryScaleMode: bool
    tftDatasetPath: string
    filePath: string
    bundleDir: string
    cuFile: string
    timeoutSec: int
    intervalSec: int
    maxWaitSec: int
    showHelp: bool

proc fail(msg: string, code = 1) {.noreturn.} =
  stderr.writeLine("erro: " & msg)
  quit(code)

proc parseBoolFlag(val, name: string): bool =
  let low = val.strip().toLowerAscii()
  if low in ["1", "true", "yes", "sim", "on"]:
    return true
  if low in ["0", "false", "no", "nao", "não", "off"]:
    return false
  fail(&"valor booleano inválido para --{name}: '{val}' (use true|false)")

proc parseIntFlag(val, name: string, minVal = 1): int =
  try:
    result = parseInt(val.strip())
  except ValueError:
    fail(&"inteiro inválido para --{name}: '{val}'")
  if result < minVal:
    fail(&"valor para --{name} deve ser >= {minVal} (recebido {result})")

proc splitSlug(slug: string): tuple[owner, name: string] =
  let clean = slug.strip()
  let parts = clean.split('/')
  if parts.len != 2 or parts[0].strip().len == 0 or parts[1].strip().len == 0:
    fail(&"slug inválido '{slug}'; esperado formato owner/kernel-slug")
  if parts[0].contains(' ') or parts[1].contains(' '):
    fail(&"slug inválido '{slug}'; não pode conter espaços")
  (parts[0].strip(), parts[1].strip())

proc defaultCredsPath(): string =
  let home = getHomeDir()
  if home.len > 0:
    let candidate = home / ".kaggle" / "kaggle.json"
    if fileExists(candidate):
      return candidate
  let userProfile = getEnv("USERPROFILE")
  if userProfile.len > 0:
    let candidate = userProfile / ".kaggle" / "kaggle.json"
    if fileExists(candidate):
      return candidate
  if home.len > 0:
    return home / ".kaggle" / "kaggle.json"
  if userProfile.len > 0:
    return userProfile / ".kaggle" / "kaggle.json"
  ".kaggle" / "kaggle.json"

proc resolveAuth(credsOverride: string): AuthInfo =
  if credsOverride.len > 0:
    if not fileExists(credsOverride):
      fail(&"arquivo de credenciais não encontrado: {credsOverride}")
    let raw = readFile(credsOverride)
    var node: JsonNode
    try:
      node = parseJson(raw)
    except JsonParsingError:
      fail(&"JSON inválido em {credsOverride}")
    if node.kind != JObject:
      fail(&"credenciais em {credsOverride} devem ser um objeto JSON")
    let user = node.getOrDefault("username").getStr("").strip()
    let key = node.getOrDefault("key").getStr("").strip()
    if user.len == 0 or key.len == 0:
      fail(&"arquivo {credsOverride} precisa conter 'username' e 'key' não vazios")
    return AuthInfo(
      kind: akBasic,
      source: credsOverride,
      username: user,
      headerValue: "Basic " & encode(user & ":" & key)
    )

  let apiToken = getEnv("KAGGLE_API_TOKEN").strip()
  if apiToken.len > 0:
    return AuthInfo(
      kind: akBearer,
      source: "env:KAGGLE_API_TOKEN",
      username: "",
      headerValue: "Bearer " & apiToken
    )

  let envUser = getEnv("KAGGLE_USERNAME").strip()
  let envKey = getEnv("KAGGLE_KEY").strip()
  if envUser.len > 0 or envKey.len > 0:
    if envUser.len == 0 or envKey.len == 0:
      fail("defina ambas as variáveis KAGGLE_USERNAME e KAGGLE_KEY")
    return AuthInfo(
      kind: akBasic,
      source: "env:KAGGLE_USERNAME/KAGGLE_KEY",
      username: envUser,
      headerValue: "Basic " & encode(envUser & ":" & envKey)
    )

  let path = defaultCredsPath()
  if not fileExists(path):
    fail(&"credenciais Kaggle ausentes; defina KAGGLE_API_TOKEN, KAGGLE_USERNAME+KAGGLE_KEY ou crie {path}")
  let raw = readFile(path)
  var node: JsonNode
  try:
    node = parseJson(raw)
  except JsonParsingError:
    fail(&"JSON inválido em {path}")
  if node.kind != JObject:
    fail(&"credenciais em {path} devem ser um objeto JSON")
  let user = node.getOrDefault("username").getStr("").strip()
  let key = node.getOrDefault("key").getStr("").strip()
  if user.len == 0 or key.len == 0:
    fail(&"arquivo {path} precisa conter 'username' e 'key' não vazios")
  AuthInfo(
    kind: akBasic,
    source: path,
    username: user,
    headerValue: "Basic " & encode(user & ":" & key)
  )

proc stripTrailingSlash(s: string): string =
  result = s.strip()
  while result.endsWith('/') and result.len > 1:
    result.setLen(result.len - 1)

proc proxyBypassed(hostname: string, port: string): bool =
  ## no_proxy/NO_PROXY: entradas separadas por vírgula/espaço, com ponto
  ## inicial opcional e porta opcional; "*" desliga o proxy para tudo.
  ## localhost sempre vai direto (mock local de teste, por exemplo).
  let host = hostname.toLowerAscii()
  if host in ["localhost", "127.0.0.1", "::1"]:
    return true
  var raw = getEnv("no_proxy")
  if raw.strip().len == 0:
    raw = getEnv("NO_PROXY")
  for entry in raw.split({',', ' ', '\t'}):
    var e = entry.strip().toLowerAscii()
    if e.len == 0:
      continue
    if e == "*":
      return true
    # Porta opcional no fim (ignora IPv6 entre colchetes, caso raro aqui).
    if not e.startsWith('['):
      let colon = e.rfind(':')
      if colon > 0:
        let entryPort = e[colon + 1 .. ^1]
        e = e[0 ..< colon]
        if entryPort.len > 0 and port.len > 0 and entryPort != port:
          continue
    if e.startsWith('.'):
      e = e[1 .. ^1]
    if e.len > 0 and (host == e or host.endsWith('.' & e)):
      return true
  false

proc proxyFromEnv(targetUrl: string): Proxy =
  ## Proxy do ambiente para o alvo, ou nil para conexão direta.
  ## Nunca inclui o valor da variável em mensagem de erro.
  let target = parseUri(targetUrl)
  if target.hostname.len == 0:
    return nil
  let targetPort = if target.port.len > 0: target.port
                   elif target.scheme.toLowerAscii() == "https": "443"
                   else: "80"
  if proxyBypassed(target.hostname, targetPort):
    return nil
  let names = if target.scheme.toLowerAscii() == "https":
                ["https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"]
              else:
                ["http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"]
  for name in names:
    var raw = getEnv(name).strip()
    if raw.len == 0:
      continue
    if "://" notin raw:
      raw = "http://" & raw
    let uri = parseUri(raw)
    if uri.hostname.len == 0:
      fail(&"variável de proxy inválida: {name} (sem host)")
    let scheme = uri.scheme.toLowerAscii()
    if scheme notin ["http", "https", "socks5h"]:
      fail(&"variável de proxy inválida: {name} (esquema não suportado; use http, https ou socks5h)")
    return newProxy(uri)
  nil

proc newClient(timeoutSec: int, maxRedirects = 5, targetUrl = ""): HttpClient =
  let proxy = if targetUrl.len > 0: proxyFromEnv(targetUrl) else: nil
  newHttpClient(timeout = timeoutSec * 1000, maxRedirects = maxRedirects,
                proxy = proxy)

proc isOkStatus(code: HttpCode): bool =
  let n = code.int
  n >= 200 and n < 300

proc sanitizeBody(body: string, maxLen = 400): string =
  let clean = body.strip()
  if clean.len <= maxLen:
    return clean
  clean[0 ..< maxLen] & "..."

proc sameHost(urlA, urlB: string): bool =
  let ua = parseUri(urlA)
  let ub = parseUri(urlB)
  if ua.scheme.len == 0 or ub.scheme.len == 0:
    return false
  let portA = if ua.port.len > 0: ua.port elif ua.scheme == "https": "443" else: "80"
  let portB = if ub.port.len > 0: ub.port elif ub.scheme == "https": "443" else: "80"
  ua.scheme.toLowerAscii() == ub.scheme.toLowerAscii() and
    ua.hostname.toLowerAscii() == ub.hostname.toLowerAscii() and
    portA == portB

proc resolveDownloadUrl(apiBase, rawUrl: string): string =
  let trimmed = rawUrl.strip()
  if trimmed.startsWith("http://") or trimmed.startsWith("https://"):
    return trimmed
  let baseUri = parseUri(apiBase)
  if trimmed.startsWith('/'):
    let origin = if baseUri.port.len > 0:
                   &"{baseUri.scheme}://{baseUri.hostname}:{baseUri.port}"
                 else:
                   &"{baseUri.scheme}://{baseUri.hostname}"
    return origin & trimmed
  stripTrailingSlash(apiBase) & "/" & trimmed

proc validateRelativeFileName(fileName: string): string =
  let clean = fileName.replace('\\', '/').strip()
  if clean.len == 0:
    fail("nome de arquivo de saída vazio retornado pela API")
  if clean.startsWith('/'):
    fail(&"caminho absoluto rejeitado na saída do kernel: '{fileName}'")
  if clean.len >= 2 and clean[1] == ':' and clean[0] in Letters:
    fail(&"caminho com drive rejeitado na saída do kernel: '{fileName}'")
  let segs = clean.split('/')
  for seg in segs:
    if seg == ".." or seg.len == 0:
      fail(&"caminho inseguro rejeitado na saída do kernel: '{fileName}'")
    if seg.contains('\0'):
      fail(&"caractere nulo rejeitado no nome do arquivo: '{fileName}'")
  result = segs.join($DirSep)

proc pyStrLiteral(s: string): string =
  ## Usa representação JSON válida (também é literal de string válido em Python 3).
  $(%s)

proc pyStrList(items: openArray[string]): string =
  var node = newJArray()
  for it in items:
    node.add %it
  $node

proc rotr32(x: uint32, n: uint32): uint32 {.inline.} =
  (x shr n) or (x shl (32'u32 - n))

proc sha256Hex(data: string): string =
  ## Implementação pura Nim FIPS 180-4 (zero dependências externas).
  const K: array[64, uint32] = [
    0x428a2f98'u32, 0x71374491'u32, 0xb5c0fbcf'u32, 0xe9b5dba5'u32,
    0x3956c25b'u32, 0x59f111f1'u32, 0x923f82a4'u32, 0xab1c5ed5'u32,
    0xd807aa98'u32, 0x12835b01'u32, 0x243185be'u32, 0x550c7dc3'u32,
    0x72be5d74'u32, 0x80deb1fe'u32, 0x9bdc06a7'u32, 0xc19bf174'u32,
    0xe49b69c1'u32, 0xefbe4786'u32, 0x0fc19dc6'u32, 0x240ca1cc'u32,
    0x2de92c6f'u32, 0x4a7484aa'u32, 0x5cb0a9dc'u32, 0x76f988da'u32,
    0x983e5152'u32, 0xa831c66d'u32, 0xb00327c8'u32, 0xbf597fc7'u32,
    0xc6e00bf3'u32, 0xd5a79147'u32, 0x06ca6351'u32, 0x14292967'u32,
    0x27b70a85'u32, 0x2e1b2138'u32, 0x4d2c6dfc'u32, 0x53380d13'u32,
    0x650a7354'u32, 0x766a0abb'u32, 0x81c2c92e'u32, 0x92722c85'u32,
    0xa2bfe8a1'u32, 0xa81a664b'u32, 0xc24b8b70'u32, 0xc76c51a3'u32,
    0xd192e819'u32, 0xd6990624'u32, 0xf40e3585'u32, 0x106aa070'u32,
    0x19a4c116'u32, 0x1e376c08'u32, 0x2748774c'u32, 0x34b0bcb5'u32,
    0x391c0cb3'u32, 0x4ed8aa4a'u32, 0x5b9cca4f'u32, 0x682e6ff3'u32,
    0x748f82ee'u32, 0x78a5636f'u32, 0x84c87814'u32, 0x8cc70208'u32,
    0x90befffa'u32, 0xa4506ceb'u32, 0xbef9a3f7'u32, 0xc67178f2'u32
  ]
  var h: array[8, uint32] = [
    0x6a09e667'u32, 0xbb67ae85'u32, 0x3c6ef372'u32, 0xa54ff53a'u32,
    0x510e527f'u32, 0x9b05688c'u32, 0x1f83d9ab'u32, 0x5be0cd19'u32
  ]
  let bitLen = uint64(data.len) * 8'u64
  var msg = newSeq[byte](data.len + 1)
  for i in 0 ..< data.len:
    msg[i] = byte(data[i])
  msg[data.len] = 0x80'u8
  while (msg.len mod 64) != 56:
    msg.add 0'u8
  for i in countdown(7, 0):
    msg.add byte((bitLen shr uint64(i * 8)) and 0xFF'u64)

  var w: array[64, uint32]
  var off = 0
  while off < msg.len:
    for i in 0 ..< 16:
      let j = off + i * 4
      w[i] = (uint32(msg[j]) shl 24) or (uint32(msg[j + 1]) shl 16) or
             (uint32(msg[j + 2]) shl 8) or uint32(msg[j + 3])
    for i in 16 ..< 64:
      let s0 = rotr32(w[i - 15], 7) xor rotr32(w[i - 15], 18) xor (w[i - 15] shr 3)
      let s1 = rotr32(w[i - 2], 17) xor rotr32(w[i - 2], 19) xor (w[i - 2] shr 10)
      w[i] = w[i - 16] + s0 + w[i - 7] + s1

    var a = h[0]; var b = h[1]; var c = h[2]; var d = h[3]
    var e = h[4]; var f = h[5]; var g = h[6]; var hh = h[7]
    for i in 0 ..< 64:
      let s1 = rotr32(e, 6) xor rotr32(e, 11) xor rotr32(e, 25)
      let ch = (e and f) xor ((not e) and g)
      let t1 = hh + s1 + ch + K[i] + w[i]
      let s0 = rotr32(a, 2) xor rotr32(a, 13) xor rotr32(a, 22)
      let maj = (a and b) xor (a and c) xor (b and c)
      let t2 = s0 + maj
      hh = g; g = f; f = e; e = d + t1
      d = c; c = b; b = a; a = t1 + t2
    h[0] += a; h[1] += b; h[2] += c; h[3] += d
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh
    off += 64

  result = newStringOfCap(64)
  for v in h:
    result.add toHex(v, 8).toLowerAscii()

proc collectBundleFiles(bundleDir: string): seq[tuple[rel, full: string]] =
  const allowedExts = [".cu", ".h", ".cuh", ".nim", ".nims", ".cfg"]
  if not dirExists(bundleDir):
    fail(&"diretório de bundle não encontrado: {bundleDir}")
  let rootAbs = absolutePath(bundleDir)
  for full in walkDirRec(rootAbs):
    if not fileExists(full): continue
    let ext = splitFile(full).ext.toLowerAscii()
    if ext notin allowedExts: continue
    let rel = relativePath(full, rootAbs).replace('\\', '/')
    result.add (rel, full)
  result.sort(proc(a, b: tuple[rel, full: string]): int = cmp(a.rel, b.rel))
  if result.len == 0:
    fail(&"diretório de bundle vazio ou sem arquivos fonte (.cu/.h/.cuh/.nim/.nims/.cfg): {bundleDir}")

proc generateBundleScript(cfg: CliConfig): string =
  let bundleDir = if cfg.bundleDir.len > 0: cfg.bundleDir else: "resident"
  # Sonda Nvidia e cuBLASLt são Nim puro sem kernel CUDA: cuFile vazio
  # pula o nvcc no script gerado (os outros presets exigem o .cu).
  let cuFile = (if cfg.cuFile.len > 0: cfg.cuFile
                elif cfg.nvidiaProbeMode or cfg.cublasltMode or cfg.cudaGraphsMode or
                cfg.ncclMode: ""
                elif cfg.residentTftMode: "tft_kernels.cu"
                elif cfg.residentTernaryMode or cfg.ternaryScaleMode: "ternary_train_kernels.cu"
                else: "gpu_resident_kernels.cu").replace('\\', '/')
  let target = (if cfg.target.len > 0 and cfg.target != DefaultTarget: cfg.target
                elif cfg.nvidiaProbeMode: "nvidia_probe.nim"
                elif cfg.cublasltMode: "cublaslt_matmul.nim"
                elif cfg.cudaGraphsMode: "cuda_graphs.nim"
                elif cfg.ncclMode: "nccl_allreduce.nim"
                elif cfg.residentTftMode: "tft_runner.nim"
                elif cfg.residentTernaryMode or cfg.ternaryScaleMode: "ternary_train_runner.nim"
                elif cfg.residentMode: "gpu_resident_runner.nim"
                else: cfg.target).replace('\\', '/')
  let arch = if cfg.arch.len > 0: cfg.arch else: DefaultArch
  let nimVer = if cfg.nimVersion.len > 0: cfg.nimVersion else: DefaultNimVersion
  let saveGlobs = if cfg.saveGlobs.len > 0: cfg.saveGlobs
                  elif cfg.residentTftMode: @["*.log", "*.json", "*.tftw"]
                  elif cfg.residentTernaryMode or cfg.ternaryScaleMode: @["*.log", "*.json", "*.i2s"]
                  else: @["*.log", "*.json"]

  var files = collectBundleFiles(bundleDir)
  if cfg.bundleDir.len == 0 and
     (cfg.residentMode or cfg.residentTernaryMode or cfg.residentTftMode or
      cfg.nvidiaProbeMode or cfg.cublasltMode or cfg.cudaGraphsMode or
      cfg.ncclMode or cfg.ternaryScaleMode):
    # Preset embute só os fontes da própria suíte: a fonte do kernel
    # no Kaggle tem teto de 1 MB e as suítes não se importam entre si.
    let prefixo = if cfg.nvidiaProbeMode: "nvidia_probe"
                  elif cfg.cublasltMode: "cublaslt_"
                  elif cfg.cudaGraphsMode: "cuda_graphs"
                  elif cfg.ncclMode: "nccl_"
                  elif cfg.residentTftMode: "tft_"
                  elif cfg.residentTernaryMode or cfg.ternaryScaleMode: "ternary_train_"
                  else: "gpu_resident_"
    var filtrados: seq[tuple[rel, full: string]] = @[]
    for item in files:
      if item.rel.startsWith(prefixo):
        filtrados.add item
    files = filtrados
  var hasCu = false
  var hasTarget = false
  var bundleArr = newJArray()
  for item in files:
    if item.rel == cuFile: hasCu = true
    if item.rel == target: hasTarget = true
    let raw = readFile(item.full)
    let digest = sha256Hex(raw)
    bundleArr.add %*{
      "path": item.rel,
      "sha256": digest,
      "b64": encode(raw, safe = false).replace("\r", "").replace("\n", "")
    }
  if cfg.tftDatasetPath.len > 0 and not cfg.residentTftMode:
    fail("--tft-dataset só pode ser usado com --resident-tft")
  if cfg.residentTftMode and cfg.tftDatasetPath.len == 0 and
     cfg.datasets.len == 0:
    fail("--resident-tft exige --tft-dataset <arquivo.tftbin.lz> " &
         "(embutido, lote pequeno) ou --dataset owner/nome " &
         "(anexado, via dataset-push)")
  if cfg.residentTftMode and cfg.tftDatasetPath.len > 0:
    # Dataset binário TFT embutido entra só por caminho explícito
    # validado, nunca varrendo a pasta do bundle: collectBundleFiles
    # segue só com fontes. O SHA-256 vai no bundle e é conferido na
    # extração. Sem --tft-dataset, o dataset vem anexado via
    # --dataset (caminho que escala além do teto de 1 MB da fonte).
    if not fileExists(cfg.tftDatasetPath):
      fail(&"dataset TFT não encontrado: {cfg.tftDatasetPath}")
    let lowerPath = cfg.tftDatasetPath.toLowerAscii()
    let entryName =
      if lowerPath.endsWith(".tftbin.lz"): "tft_dataset.tftbin.lz"
      elif lowerPath.endsWith(".tftbin"): "tft_dataset.tftbin"
      else:
        fail(&"dataset TFT deve terminar em .tftbin ou .tftbin.lz: " &
             cfg.tftDatasetPath)
    let rawDataset = readFile(cfg.tftDatasetPath)
    if rawDataset.len == 0 or rawDataset.len > 64 * 1024 * 1024:
      fail(&"dataset TFT com tamanho inválido: {rawDataset.len} bytes " &
           "(esperado 1..67108864)")
    bundleArr.add %*{
      "path": entryName,
      "sha256": sha256Hex(rawDataset),
      "b64": encode(rawDataset, safe = false).replace("\r", "").replace("\n", "")
    }
  if cuFile.len > 0 and not hasCu:
    fail(&"arquivo CUDA '{cuFile}' não encontrado dentro de '{bundleDir}'")
  if not hasTarget:
    fail(&"arquivo alvo Nim '{target}' não encontrado dentro de '{bundleDir}'")

  let bundleJsonLit = $bundleArr
  if bundleJsonLit.len > 940_000:
    fail(&"bundle grande demais para a fonte do kernel no Kaggle " &
         &"(teto de 1 MB; bundle embutido tem {bundleJsonLit.len} bytes). " &
         "Para TFT, use o dataset comprimido .tftbin.lz do tft_pack.")
  let cuLit = pyStrLiteral(cuFile)
  let targetLit = pyStrLiteral(target)
  # Escala ternária: mesma rede compilada 1024->4096->4096->64
  # (~21,2M pesos) via defines no nvcc e no Nim; argumentos padrão
  # rodam a variante B (int4) em modo --scale.
  let effectiveArgs = if cfg.ternaryScaleMode and cfg.targetArgs.len == 0:
        "--variant b --steps 100 --scale --out metrics_ternary_scale.json"
      else: cfg.targetArgs
  let argsLit = pyStrLiteral(effectiveArgs)
  let nvccDefinesLit = pyStrList(
    if cfg.ternaryScaleMode:
      @["-DT_IN=1024", "-DT_H1=4096", "-DT_H2=4096", "-DT_OUT=64"]
    else: @[])
  let nimDefinesLit = pyStrList(
    if cfg.ternaryScaleMode:
      @["-d:TIn=1024", "-d:TH1=4096", "-d:TH2=4096", "-d:TOut=64"]
    else: @[])
  let archLit = pyStrLiteral(arch)
  let nimVerLit = pyStrLiteral(nimVer)
  let globsLit = pyStrList(saveGlobs)

  result = &"""# Script gerado por kaggle_gpu.nim (modo bundle/resident)
import base64
import glob
import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import urllib.request

CU_FILE = {cuLit}
TARGET = {targetLit}
TARGET_ARGS = {argsLit}
ARCH = {archLit}
NIM_VERSION = {nimVerLit}
SAVE_GLOBS = {globsLit}
NVCC_DEFINES = {nvccDefinesLit}
NIM_DEFINES = {nimDefinesLit}
WORK_DIR = "/kaggle/working"
SRC_DIR = "/tmp/kaggle_bundle"
SO_NAME = "libgpu_resident.so"
BUNDLE_FILES = {bundleJsonLit}


def run(cmd, cwd=None, env=None, check=True):
    print(f"[kaggle_gpu] $ {{' '.join(cmd)}}", flush=True)
    proc = subprocess.run(cmd, cwd=cwd, env=env)
    if check and proc.returncode != 0:
        sys.exit(proc.returncode)
    return proc.returncode


def safe_join(root, rel_path):
    clean = rel_path.replace("\\\\", "/").strip()
    if not clean or clean.startswith("/") or ".." in clean.split("/"):
        print(f"[kaggle_gpu] caminho inseguro no bundle: {{rel_path}}", file=sys.stderr)
        sys.exit(2)
    if len(clean) >= 2 and clean[1] == ":" and clean[0].isalpha():
        print(f"[kaggle_gpu] caminho com drive rejeitado no bundle: {{rel_path}}", file=sys.stderr)
        sys.exit(2)
    root_abs = os.path.abspath(root)
    dst = os.path.abspath(os.path.join(root_abs, clean))
    if not (dst == root_abs or dst.startswith(root_abs + os.sep)):
        print(f"[kaggle_gpu] path traversal detectado: {{rel_path}}", file=sys.stderr)
        sys.exit(2)
    return dst


def extract_bundle(dst_dir):
    if os.path.isdir(dst_dir):
        shutil.rmtree(dst_dir)
    os.makedirs(dst_dir, exist_ok=True)
    for entry in BUNDLE_FILES:
        rel = entry["path"]
        expected = entry["sha256"].lower()
        raw = base64.b64decode(entry["b64"].encode("ascii"))
        actual = hashlib.sha256(raw).hexdigest().lower()
        if actual != expected:
            print(
                f"[kaggle_gpu] SHA-256 divergente para {{rel}}: esperado={{expected}} obtido={{actual}}",
                file=sys.stderr,
            )
            sys.exit(2)
        dst = safe_join(dst_dir, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as f:
            f.write(raw)
        print(f"[kaggle_gpu] extraido ok: {{rel}} ({{len(raw)}} bytes, sha256={{actual}})", flush=True)


def detect_arch():
    if ARCH.lower() != "auto":
        return ARCH
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        first = out.splitlines()[0].strip() if out else ""
        if "." in first:
            maj, mn = first.split(".", 1)
            maj = maj.strip()
            mn = mn.strip()
            if maj.isdigit() and mn.isdigit():
                return f"sm_{{maj}}{{mn}}"
    except Exception as exc:
        print(f"[kaggle_gpu] aviso: falha ao detectar compute_cap ({{exc}}), usando sm_75", flush=True)
    return "sm_75"


def ensure_nim():
    nim_bin = shutil.which("nim")
    if nim_bin:
        print(f"[kaggle_gpu] nim já disponível: {{nim_bin}}", flush=True)
        return os.path.dirname(nim_bin)
    nim_root = f"/tmp/nim-{{NIM_VERSION}}"
    nim_dir = os.path.join(nim_root, "bin")
    if os.path.isfile(os.path.join(nim_dir, "nim")):
        return nim_dir
    url = f"https://nim-lang.org/download/nim-{{NIM_VERSION}}-linux_x64.tar.xz"
    archive = f"/tmp/nim-{{NIM_VERSION}}-linux_x64.tar.xz"
    print(f"[kaggle_gpu] baixando {{url}}", flush=True)
    urllib.request.urlretrieve(url, archive)
    if os.path.isdir(nim_root):
        shutil.rmtree(nim_root)
    run(["tar", "-xf", archive, "-C", "/tmp"])
    return nim_dir


def copy_artifacts(src_dir):
    if not os.path.isdir(WORK_DIR):
        return
    copied = []
    seen = set()
    for pattern in SAVE_GLOBS:
        for path in sorted(glob.glob(os.path.join(src_dir, pattern))):
            if os.path.isfile(path):
                name = os.path.basename(path)
                if name in seen:
                    continue
                seen.add(name)
                dst = os.path.join(WORK_DIR, name)
                shutil.copy2(path, dst)
                copied.append(name)
    if copied:
        print(f"[kaggle_gpu] artefatos salvos em {{WORK_DIR}}: {{', '.join(copied)}}", flush=True)


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--extract-only":
        extract_bundle(sys.argv[2])
        return

    print("[kaggle_gpu] verificando GPU...", flush=True)
    run(["nvidia-smi"], check=False)

    nim_dir = ensure_nim()
    env = os.environ.copy()
    env["PATH"] = nim_dir + os.pathsep + env.get("PATH", "")

    run(["nim", "--version"], env=env)
    run(["nvcc", "--version"], env=env, check=bool(CU_FILE))
    run(["nvcc", "--list-gpu-arch"], env=env, check=False)

    extract_bundle(SRC_DIR)
    eff_arch = detect_arch()
    print(f"[kaggle_gpu] arquitetura CUDA selecionada: {{eff_arch}}", flush=True)

    if CU_FILE:
        run([
            "nvcc", "-O3", f"-arch={{eff_arch}}", "-shared", "-Xcompiler", "-fPIC",
        ] + NVCC_DEFINES + [
            CU_FILE, "-o", SO_NAME, "-lcudart",
        ], cwd=SRC_DIR, env=env)
        so_path = os.path.join(SRC_DIR, SO_NAME)
        if os.path.isfile(so_path):
            print(f"[kaggle_gpu] tamanho {{SO_NAME}}: {{os.path.getsize(so_path)}} bytes", flush=True)
    else:
        print("[kaggle_gpu] sem arquivo CUDA no bundle (sonda Nim puro): nvcc pulado", flush=True)

    run([
        "nim", "c", "-d:release", "--mm:orc",
    ] + NIM_DEFINES + [
        "-o:resident_target", TARGET,
    ], cwd=SRC_DIR, env=env)
    bin_path = os.path.join(SRC_DIR, "resident_target")
    if os.path.isfile(bin_path):
        print(f"[kaggle_gpu] tamanho resident_target: {{os.path.getsize(bin_path)}} bytes", flush=True)

    ld_path = ".:/usr/local/cuda/lib64:/usr/lib64-nvidia"
    if env.get("LD_LIBRARY_PATH"):
        ld_path = ld_path + ":" + env["LD_LIBRARY_PATH"]
    env["LD_LIBRARY_PATH"] = ld_path

    cmd = ["./resident_target"]
    if TARGET_ARGS.strip():
        cmd.extend(shlex.split(TARGET_ARGS))

    rc = run(cmd, cwd=SRC_DIR, env=env, check=False)
    copy_artifacts(SRC_DIR)
    sys.exit(rc)


if __name__ == "__main__":
    main()
"""

proc generateScript(cfg: CliConfig): string =
  if cfg.residentMode or cfg.residentTernaryMode or cfg.residentTftMode or
     cfg.nvidiaProbeMode or cfg.cublasltMode or cfg.cudaGraphsMode or
     cfg.ncclMode or cfg.ternaryScaleMode or cfg.bundleDir.len > 0:
    return generateBundleScript(cfg)
  let repo = if cfg.repo.len > 0: cfg.repo else: DefaultRepo
  let branch = if cfg.branch.len > 0: cfg.branch else: DefaultBranch
  let target = if cfg.target.len > 0: cfg.target else: DefaultTarget
  let arch = if cfg.arch.len > 0: cfg.arch else: DefaultArch
  let nimVer = if cfg.nimVersion.len > 0: cfg.nimVersion else: DefaultNimVersion
  let saveGlobs = if cfg.saveGlobs.len > 0: cfg.saveGlobs
                  else: @["*.tnim", "*.poe2nn", "*.log", "*.json"]
  let argsLit = pyStrLiteral(cfg.targetArgs)
  let repoLit = pyStrLiteral(repo)
  let branchLit = pyStrLiteral(branch)
  let targetLit = pyStrLiteral(target)
  let archLit = pyStrLiteral(arch)
  let nimVerLit = pyStrLiteral(nimVer)
  let globsLit = pyStrList(saveGlobs)

  result = &"""# Script gerado por tools/kaggle_gpu.nim (torchnim)
import glob
import os
import shlex
import shutil
import subprocess
import sys
import urllib.request

REPO = {repoLit}
BRANCH = {branchLit}
TARGET = {targetLit}
TARGET_ARGS = {argsLit}
ARCH = {archLit}
NIM_VERSION = {nimVerLit}
SAVE_GLOBS = {globsLit}
WORK_DIR = "/kaggle/working"
SRC_DIR = "/tmp/torchnim_run"


def run(cmd, cwd=None, env=None, check=True):
    print(f"[kaggle_gpu] $ {{' '.join(cmd)}}", flush=True)
    proc = subprocess.run(cmd, cwd=cwd, env=env)
    if check and proc.returncode != 0:
        sys.exit(proc.returncode)
    return proc.returncode


def ensure_nim():
    nim_bin = shutil.which("nim")
    if nim_bin:
        print(f"[kaggle_gpu] nim já disponível: {{nim_bin}}", flush=True)
        return os.path.dirname(nim_bin)
    nim_root = f"/tmp/nim-{{NIM_VERSION}}"
    nim_dir = os.path.join(nim_root, "bin")
    if os.path.isfile(os.path.join(nim_dir, "nim")):
        return nim_dir
    url = f"https://nim-lang.org/download/nim-{{NIM_VERSION}}-linux_x64.tar.xz"
    archive = f"/tmp/nim-{{NIM_VERSION}}-linux_x64.tar.xz"
    print(f"[kaggle_gpu] baixando {{url}}", flush=True)
    urllib.request.urlretrieve(url, archive)
    if os.path.isdir(nim_root):
        shutil.rmtree(nim_root)
    run(["tar", "-xf", archive, "-C", "/tmp"])
    return nim_dir


def copy_artifacts(repo_dir):
    if not os.path.isdir(WORK_DIR):
        return
    copied = []
    for pattern in SAVE_GLOBS:
        for path in glob.glob(os.path.join(repo_dir, pattern)):
            if os.path.isfile(path):
                dst = os.path.join(WORK_DIR, os.path.basename(path))
                shutil.copy2(path, dst)
                copied.append(os.path.basename(path))
    if copied:
        print(f"[kaggle_gpu] artefatos salvos em {{WORK_DIR}}: {{', '.join(copied)}}", flush=True)


def main():
    print("[kaggle_gpu] verificando GPU...", flush=True)
    run(["nvidia-smi"], check=False)

    nim_dir = ensure_nim()
    env = os.environ.copy()
    env["PATH"] = nim_dir + os.pathsep + env.get("PATH", "")

    run(["nim", "--version"], env=env)
    run(["nvcc", "--version"], env=env)

    if os.path.isdir(SRC_DIR):
        shutil.rmtree(SRC_DIR)
    run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO, SRC_DIR], env=env)

    run([
        "nvcc", "-O3", f"-arch={{ARCH}}", "-shared", "-Xcompiler", "-fPIC",
        "src/torchnim/kernels.cu", "-o", "libtorchnim_cuda.so",
    ], cwd=SRC_DIR, env=env)

    run([
        "nim", "c", "-d:release", "--mm:orc", "--path:src",
        "-o:tn_target", TARGET,
    ], cwd=SRC_DIR, env=env)

    ld_path = ".:/usr/lib64-nvidia"
    if env.get("LD_LIBRARY_PATH"):
        ld_path = ld_path + ":" + env["LD_LIBRARY_PATH"]
    env["LD_LIBRARY_PATH"] = ld_path

    cmd = ["./tn_target"]
    if TARGET_ARGS.strip():
        cmd.extend(shlex.split(TARGET_ARGS))

    rc = run(cmd, cwd=SRC_DIR, env=env, check=False)
    copy_artifacts(SRC_DIR)
    sys.exit(rc)


if __name__ == "__main__":
    main()
"""

proc apiDatasetPush(cfg: CliConfig, auth: AuthInfo) =
  ## Sobe um arquivo como dataset privado do Kaggle: pede token+URL
  ## assinada, faz PUT dos bytes (sem Authorization: a URL já é
  ## assinada e a credencial não vai para terceiro) e cria o dataset
  ## ou uma nova versão se ele já existir. É o transporte que escala
  ## além do teto de 1 MB da fonte do kernel.
  let (owner, name) = splitSlug(cfg.slug)
  if cfg.filePath.len == 0:
    fail("dataset-push exige --file <caminho>")
  if not fileExists(cfg.filePath):
    fail(&"arquivo não encontrado: {cfg.filePath}")
  let raw = readFile(cfg.filePath)
  if raw.len == 0:
    fail(&"arquivo vazio: {cfg.filePath}")
  let fileName = extractFilename(cfg.filePath)
  let modifiedSec = getFileInfo(cfg.filePath).lastWriteTime.toUnix()
  let base = stripTrailingSlash(cfg.apiBase)

  proc postJson(url, body: string): tuple[code: int, node: JsonNode,
                                           rawBody: string] =
    let client = newClient(cfg.timeoutSec, targetUrl = url)
    defer: client.close()
    client.headers = newHttpHeaders({
      "Authorization": auth.headerValue,
      "Content-Type": "application/json",
      "Accept": "application/json"
    })
    var resp: Response
    try:
      resp = client.request(url, httpMethod = HttpPost, body = body)
    except CatchableError as e:
      fail(&"falha de rede em POST {url}: {e.msg}")
    result.code = resp.code.int
    result.rawBody = resp.body
    try:
      result.node = parseJson(resp.body)
    except JsonParsingError:
      result.node = newJObject()

  let uploadUrl = base & "/datasets/upload/file/" & $raw.len & "/" &
                  $modifiedSec
  # fileName vai form-encoded (como no cliente oficial); em JSON o
  # servidor ignora e o blob nasce sem path ("Path must be non-null").
  let upClient = newClient(cfg.timeoutSec, targetUrl = uploadUrl)
  defer: upClient.close()
  upClient.headers = newHttpHeaders({
    "Authorization": auth.headerValue,
    "Content-Type": "application/x-www-form-urlencoded",
    "Accept": "application/json"
  })
  var upResp: Response
  try:
    upResp = upClient.request(uploadUrl, httpMethod = HttpPost,
                              body = "fileName=" & encodeUrl(fileName))
  except CatchableError as e:
    fail(&"falha de rede em POST /datasets/upload/file: {e.msg}")
  var up: tuple[code: int, node: JsonNode, rawBody: string]
  up.code = upResp.code.int
  up.rawBody = upResp.body
  try:
    up.node = parseJson(upResp.body)
  except JsonParsingError:
    up.node = newJObject()
  if up.code < 200 or up.code >= 300:
    fail(&"POST /datasets/upload/file retornou HTTP {up.code}: " &
         sanitizeBody(up.rawBody))
  let token = up.node.getOrDefault("token").getStr("")
  let createUrl = up.node.getOrDefault("createUrl").getStr("")
  if token.len == 0 or createUrl.len == 0:
    fail(&"resposta de upload sem token/createUrl: " &
         sanitizeBody(up.rawBody))

  let putClient = newClient(max(cfg.timeoutSec, 300),
                            targetUrl = createUrl)
  defer: putClient.close()
  putClient.headers = newHttpHeaders({
    "Content-Type": "application/octet-stream",
    # Sessão resumível do GCS: um PUT só finaliza com Content-Range
    # cobrindo o arquivo inteiro; sem ele o blob fica sem path.
    "Content-Range": "bytes 0-" & $(raw.len - 1) & "/" & $raw.len
  })
  var putResp: Response
  try:
    putResp = putClient.request(createUrl, httpMethod = HttpPut,
                                body = raw)
  except CatchableError as e:
    fail(&"falha de rede no PUT do arquivo do dataset: {e.msg}")
  echo &"dataset-push: PUT {raw.len} bytes -> HTTP {putResp.code.int}"
  if not isOkStatus(putResp.code):
    fail(&"PUT do arquivo do dataset retornou HTTP " &
         &"{putResp.code.int}: {sanitizeBody(putResp.body)}")

  let title = if cfg.title.len > 0: cfg.title
              else: name.replace('-', ' ')
  let createPayload = %*{
    "ownerSlug": owner,
    "slug": name,
    "title": title,
    "subtitle": "dataset binario TFTB comprimido (tft_pack)",
    "description": "Tabuleiros TFT extraidos em formato binario " &
                   "compacto para treino ternario; gerado por " &
                   "resident/tft_pack.nim do kaggle-gpu-nim.",
    "isPrivate": true,
    "licenseName": "CC0-1.0",
    "convertToCsv": false,
    "files": [{"name": fileName, "path": fileName, "token": token}]
  }
  let created = postJson(base & "/datasets/create/new", $createPayload)
  let createErr = created.node.getOrDefault("error").getStr("").strip()
  if created.code >= 200 and created.code < 300 and createErr.len == 0:
    let refStr = created.node.getOrDefault("ref").getStr("")
    echo &"dataset-push ok: slug={owner}/{name} ref={refStr} " &
         &"arquivo={fileName} bytes={raw.len} (criado)"
    return
  # Já existe: nova versão com o mesmo arquivo.
  let versionPayload = %*{
    "versionNotes": "atualização via kaggle_gpu dataset-push",
    "convertToCsv": false,
    "deleteOldVersions": false,
    "files": [{"name": fileName, "path": fileName, "token": token}]
  }
  let versioned = postJson(
    base & "/datasets/create/version/" & owner & "/" & name,
    $versionPayload)
  let versionErr = versioned.node.getOrDefault("error").getStr("").strip()
  if versioned.code >= 200 and versioned.code < 300 and
     versionErr.len == 0:
    let refStr = versioned.node.getOrDefault("ref").getStr("")
    echo &"dataset-push ok: slug={owner}/{name} ref={refStr} " &
         &"arquivo={fileName} bytes={raw.len} (nova versão)"
    return
  fail(&"dataset-push falhou: create HTTP {created.code} " &
       &"erro='{createErr}'; version HTTP {versioned.code} " &
       &"erro='{versionErr}' corpo={sanitizeBody(versioned.rawBody)}")

proc apiPush(cfg: CliConfig, auth: AuthInfo): JsonNode =
  let (owner, name) = splitSlug(cfg.slug)
  let scriptText =
    if cfg.scriptPath.len > 0:
      if not fileExists(cfg.scriptPath):
        fail(&"script não encontrado: {cfg.scriptPath}")
      readFile(cfg.scriptPath)
    else:
      generateScript(cfg)
  let title = if cfg.title.len > 0: cfg.title else: name.replace('-', ' ')
  let payload = %*{
    # --auto-slug: slug vazio e o Kaggle gera a partir do título.
    "slug": (if cfg.autoSlug: "" else: owner & "/" & name),
    "newTitle": title,
    "text": scriptText,
    "language": "python",
    "kernelType": "script",
    "isPrivate": cfg.isPrivate,
    "enableGpu": cfg.enableGpu,
    "enableTpu": cfg.enableTpu,
    "enableInternet": cfg.enableInternet,
    "datasetDataSources": cfg.datasets,
    "competitionDataSources": cfg.competitions,
    "kernelDataSources": cfg.kernelSources,
    "modelDataSources": cfg.modelSources
  }
  if cfg.machineShape.len > 0:
    payload["machineShape"] = %cfg.machineShape

  let url = stripTrailingSlash(cfg.apiBase) & "/kernels/push"
  let client = newClient(cfg.timeoutSec, targetUrl = url)
  defer: client.close()
  client.headers = newHttpHeaders({
    "Authorization": auth.headerValue,
    "Content-Type": "application/json",
    "Accept": "application/json"
  })
  var resp: Response
  try:
    resp = client.request(url, httpMethod = HttpPost, body = $payload)
  except CatchableError as e:
    fail(&"falha de rede em POST /kernels/push: {e.msg}")
  let body = resp.body
  if not isOkStatus(resp.code):
    fail(&"POST /kernels/push retornou HTTP {resp.code.int}: {sanitizeBody(body)}")
  try:
    result = parseJson(body)
  except JsonParsingError:
    fail(&"resposta JSON inválida de POST /kernels/push: {sanitizeBody(body)}")
  let errNode = result.getOrDefault("error")
  if errNode != nil and errNode.kind == JString:
    let errMsg = errNode.getStr("").strip()
    if errMsg.len > 0:
      fail(&"POST /kernels/push rejeitado pelo Kaggle: {errMsg}")
  let hasErrNode = result.getOrDefault("hasError")
  if hasErrNode != nil and hasErrNode.kind == JBool and hasErrNode.getBool():
    fail(&"POST /kernels/push rejeitado pelo Kaggle: {sanitizeBody(body)}")
  let refStr = result.getOrDefault("ref").getStr("").strip()
  let verNode = result.getOrDefault("versionNumber")
  let verNum = if verNode != nil and verNode.kind == JInt: verNode.getInt() else: -1
  if verNum == 0 and refStr.len == 0:
    fail(&"POST /kernels/push não criou versão: {sanitizeBody(body)}")

proc apiStatusRaw(cfg: CliConfig, auth: AuthInfo): tuple[node: JsonNode, httpCode: int, errMsg: string] =
  let (owner, name) = splitSlug(cfg.slug)
  let url = stripTrailingSlash(cfg.apiBase) &
            "/kernels/status?userName=" & encodeUrl(owner) &
            "&kernelSlug=" & encodeUrl(name)
  let client = newClient(cfg.timeoutSec, targetUrl = url)
  defer: client.close()
  client.headers = newHttpHeaders({
    "Authorization": auth.headerValue,
    "Accept": "application/json"
  })
  var resp: Response
  try:
    resp = client.request(url, httpMethod = HttpGet)
  except CatchableError as e:
    result.errMsg = &"falha de rede em GET /kernels/status: {e.msg}"
    return
  let body = resp.body
  result.httpCode = resp.code.int
  if not isOkStatus(resp.code):
    result.errMsg = &"GET /kernels/status retornou HTTP {resp.code.int}: {sanitizeBody(body)}"
    return
  try:
    result.node = parseJson(body)
  except JsonParsingError:
    result.errMsg = &"resposta JSON inválida de GET /kernels/status: {sanitizeBody(body)}"

proc apiStatus(cfg: CliConfig, auth: AuthInfo): JsonNode =
  let res = apiStatusRaw(cfg, auth)
  if res.errMsg.len > 0:
    fail(res.errMsg)
  res.node

proc downloadToFile(url, dstPath: string, apiBase: string, auth: AuthInfo, timeoutSec: int) =
  let parent = parentDir(dstPath)
  if parent.len > 0:
    createDir(parent)
  var curUrl = url
  var resp: Response
  for hop in 0 .. 5:
    let client = newClient(timeoutSec, maxRedirects = 0, targetUrl = curUrl)
    defer: client.close()
    if sameHost(curUrl, apiBase):
      client.headers = newHttpHeaders({"Authorization": auth.headerValue})
    try:
      resp = client.request(curUrl, httpMethod = HttpGet)
    except CatchableError as e:
      fail(&"falha ao baixar arquivo '{extractFilename(dstPath)}': {e.msg}")
    let codeNum = resp.code.int
    if codeNum in [301, 302, 303, 307, 308]:
      let loc = resp.headers.getOrDefault("location").strip()
      if loc.len == 0:
        fail(&"redirect HTTP {codeNum} sem Location para '{extractFilename(dstPath)}'")
      curUrl = resolveDownloadUrl(curUrl, loc)
      if hop == 5:
        fail(&"redirects excessivos ao baixar '{extractFilename(dstPath)}'")
      continue
    break
  if not isOkStatus(resp.code):
    fail(&"download retornou HTTP {resp.code.int} para '{extractFilename(dstPath)}'")
  writeFile(dstPath, resp.body)

proc apiOutput(cfg: CliConfig, auth: AuthInfo): tuple[filesDownloaded: int, logSaved: bool] =
  let (owner, name) = splitSlug(cfg.slug)
  let outDir = if cfg.outPath.len > 0: cfg.outPath else: "kaggle_out" / name
  let url = stripTrailingSlash(cfg.apiBase) &
            "/kernels/output?userName=" & encodeUrl(owner) &
            "&kernelSlug=" & encodeUrl(name)
  let client = newClient(cfg.timeoutSec, targetUrl = url)
  defer: client.close()
  client.headers = newHttpHeaders({
    "Authorization": auth.headerValue,
    "Accept": "application/json"
  })
  var resp: Response
  try:
    resp = client.request(url, httpMethod = HttpGet)
  except CatchableError as e:
    fail(&"falha de rede em GET /kernels/output: {e.msg}")
  let body = resp.body
  if not isOkStatus(resp.code):
    fail(&"GET /kernels/output retornou HTTP {resp.code.int}: {sanitizeBody(body)}")
  var node: JsonNode
  try:
    node = parseJson(body)
  except JsonParsingError:
    fail(&"resposta JSON inválida de GET /kernels/output: {sanitizeBody(body)}")

  createDir(outDir)
  let logVal = node.getOrDefault("log")
  if logVal != nil and logVal.kind == JString:
    let logStr = logVal.getStr("").strip()
    if logStr.len > 0:
      let logDst = outDir / "kernel.log"
      if logStr.startsWith("http://") or logStr.startsWith("https://") or logStr.startsWith('/'):
        let logUrl = resolveDownloadUrl(cfg.apiBase, logStr)
        downloadToFile(logUrl, logDst, cfg.apiBase, auth, cfg.timeoutSec)
      else:
        writeFile(logDst, logStr)
      result.logSaved = true
      echo &"log salvo: {logDst}"

  let filesNode = node.getOrDefault("files")
  if filesNode != nil and filesNode.kind == JArray:
    for item in filesNode:
      if item.kind != JObject:
        continue
      let rawName = item.getOrDefault("fileName").getStr("")
      let relPath = validateRelativeFileName(rawName)
      let fileUrlRaw = item.getOrDefault("url").getStr("").strip()
      if fileUrlRaw.len == 0:
        fail(&"arquivo '{rawName}' sem URL na resposta de output")
      let fileUrl = resolveDownloadUrl(cfg.apiBase, fileUrlRaw)
      let dst = outDir / relPath
      downloadToFile(fileUrl, dst, cfg.apiBase, auth, cfg.timeoutSec)
      inc result.filesDownloaded
      echo &"arquivo salvo: {dst}"

proc waitForCompletion(cfg: CliConfig, auth: AuthInfo): string =
  let inicioWait = epochTime()
  let deadline = inicioWait + cfg.maxWaitSec.float64
  var notFoundRetries = 0
  var previousState = unknown
  var previousDelay = -1
  # Old weights were trained on unverified labels. Keep that file untouched.
  let iaKaggle = novaMiniIaKaggle()
  let baseline = if cfg.intervalSec == 0: 0 else: clamp(cfg.intervalSec, 5, 60)
  while true:
    let started = getMonoTime()
    let res = apiStatusRaw(cfg, auth)
    let latency = (getMonoTime() - started).inMilliseconds
    let timedOut = epochTime() >= deadline
    let statusRaw = if res.errMsg.len == 0:
                      res.node.getOrDefault("status").getStr("")
                    else: ""
    let statusLow = statusRaw.strip().toLowerAscii()
    let state = if res.errMsg.len > 0: requestError else: classifyPoll(statusLow)
    let changed = previousState notin {unknown, requestError} and
                  state notin {unknown, requestError} and state != previousState
    let measures = MedidasKaggle(
      tempoDecorridoSec: int((epochTime() - inicioWait).max(0.0)),
      falhasPoll: notFoundRetries,
      statusMudouRecente: changed)
    let suggestion = iaKaggle.ajustar(measures, baseIntervaloSec = baseline,
                                    baseTimeoutSec = cfg.timeoutSec)
    observePoll(measures, state, res.httpCode, latency, previousDelay,
                baseline, (if baseline == 0: 0 else: suggestion.intervaloPollSec),
                notFoundRetries, timedOut)
    if res.errMsg.len > 0:
      if res.httpCode == 404 and notFoundRetries < 3 and not timedOut:
        inc notFoundRetries
        echo &"status: aguardando criação da run (tentativa {notFoundRetries}/3)..."
        previousDelay = 5
        sleep(5000)
        continue
      fail(res.errMsg)
    notFoundRetries = 0
    previousState = state
    let failureNode = res.node.getOrDefault("failureMessage")
    let failureMsg = if failureNode != nil and failureNode.kind == JString:
                       failureNode.getStr("").strip()
                     else: ""
    echo &"status: {statusRaw}"
    if state == complete:
      return statusRaw
    if state in {failed, cancelled}:
      if failureMsg.len > 0:
        fail(&"kernel encerrou com status '{statusRaw}': {failureMsg}")
      fail(&"kernel encerrou com status '{statusRaw}'")
    if timedOut:
      fail(&"timeout aguardando conclusão após {cfg.maxWaitSec}s (último status: {statusRaw})")
    # Compare a future candidate with this fixed baseline, not remote job success.
    previousDelay = baseline
    sleep(baseline * 1000)

proc printHelp() =
  echo """kaggle_gpu — runner Nim puro para treinar torchnim na GPU do Kaggle

Uso:
  kaggle_gpu <comando> [opções]

Comandos:
  check-auth    Valida credenciais Kaggle (env ou kaggle.json) sem expor segredos
  gen-script    Gera script Python para compilar e rodar torchnim em GPU
  push          Envia kernel (script gerado ou --script) para a Kaggle API v1
  status        Consulta status do kernel (aceita --slug ou arg posicional)
  wait          Aguarda conclusão do kernel (queued/running -> complete)
  output        Baixa kernel.log e arquivos de saída do kernel
  run           Executa push -> wait -> output ponta a ponta
  dataset-push  Sobe arquivo como dataset privado do Kaggle (cria ou nova versão)

Opções principais:
  --slug owner/kernel-slug    Identificador do kernel no Kaggle
  --title "Título"            Título do kernel no push
  --script caminho.py         Usa script Python existente em vez de gerar
  --out caminho               Arquivo (gen-script) ou diretório (output/run)
  --creds kaggle.json         Caminho alternativo para credenciais JSON
  --api-base URL              Base da API (padrão: https://www.kaggle.com/api/v1)
  --repo URL                  Repositório git (padrão: torchnim)
  --branch nome               Branch git (padrão: main)
  --target caminho.nim        Alvo Nim (padrão: tests/test_cuda.nim)
  --resident                  Empacota suite GPU-residente local (resident/)
  --resident-ternary          Empacota treino 1,5-bit ternario sem peso float (resident/ternary_train_*)
  --resident-tft              Empacota julgadora ternaria de TFT (resident/tft_*)
  --nvidia-probe              Empacota sonda Nim puro das bibliotecas Nvidia (resident/nvidia_probe.nim, sem .cu)
  --cublaslt                  Empacota matmul cuBLASLt Nim puro via dynlib (resident/cublaslt_matmul.nim, sem .cu)
  --cuda-graphs               Empacota CUDA Graphs Nim puro via dynlib (resident/cuda_graphs.nim, sem .cu)
  --nccl                      Empacota all-reduce NCCL Nim puro via dynlib nas 2 GPUs (resident/nccl_allreduce.nim, sem .cu)
  --ternary-scale             Treinador ternario em escala 1024->4096->4096->64 (~21,2M pesos, resident/ternary_train_*)
  --tft-dataset arquivo.tftbin.lz Dataset binario TFT comprimido embutido no bundle (SHA-256 no bundle)
  --file caminho              Arquivo do dataset-push (ex.: resident/tft_dataset.tftbin.lz)
  --auto-slug                 Push com slug vazio; Kaggle gera o slug a partir do --title
  --bundle-dir dir            Empacota pasta local .cu/.h/.nim com SHA-256 embutido
  --cu arquivo.cu             Arquivo CUDA relativo ao bundle (padrão: gpu_resident_kernels.cu)
  --args "..."                Argumentos passados ao binário compilado
  --arch sm_75|auto           Arquitetura CUDA para nvcc (padrão: sm_75; use auto na GPU)
  --nim-version 2.4.4         Versão do Nim baixada no container
  --save-glob "*.tnim"        Glob extra salvo em /kaggle/working (repetível)
  --dataset owner/ds          Dataset Kaggle anexado (repetível)
  --competition nome          Competição anexada (repetível)
  --kernel-source owner/k     Kernel de entrada anexado (repetível)
  --model-source ref          Model source anexado (repetível)
  --gpu true|false            Ativa GPU (padrão: true)
  --tpu true|false            Ativa TPU (padrão: false)
  --machine-shape SHAPE       Acelerador Kaggle (ex.: NvidiaTeslaT4, NvidiaTeslaP100)
  --internet true|false       Ativa internet (padrão: true)
  --private true|false        Kernel privado (padrão: true)
  --timeout seg               Timeout HTTP em segundos (padrão: 30)
  --interval seg              Intervalo de polling em wait/run (padrão: 10)
  --max-wait seg              Tempo máximo de espera em wait/run (padrão: 3600)
  -h, --help                  Mostra esta ajuda"""

proc parseCli(): CliConfig =
  let envBase = getEnv("KAGGLE_API_BASE").strip()
  result = CliConfig(
    apiBase: if envBase.len > 0: envBase else: DefaultApiBase,
    repo: DefaultRepo,
    branch: DefaultBranch,
    target: DefaultTarget,
    arch: DefaultArch,
    nimVersion: DefaultNimVersion,
    enableGpu: true,
    enableTpu: false,
    enableInternet: true,
    isPrivate: true,
    timeoutSec: DefaultTimeoutSec,
    intervalSec: DefaultPollIntervalSec,
    maxWaitSec: DefaultMaxWaitSec
  )

  let params = commandLineParams()
  var i = 0
  while i < params.len:
    let tok = params[i]
    inc i
    if tok == "-h" or tok == "--help":
      result.showHelp = true
      continue
    if tok.startsWith("--"):
      let body = tok[2 .. ^1]
      let eqIdx = body.find('=')
      var k: string
      var v: string
      var hasVal = false
      if eqIdx >= 0:
        k = body[0 ..< eqIdx].toLowerAscii()
        v = body[eqIdx + 1 .. ^1]
        hasVal = true
      else:
        k = body.toLowerAscii()

      template needVal(): string =
        if hasVal:
          v
        elif i < params.len:
          let nextVal = params[i]
          inc i
          nextVal
        else:
          fail(&"opção --{k} requer um valor")

      template optBoolVal(): bool =
        if hasVal:
          parseBoolFlag(v, k)
        elif i < params.len and params[i].toLowerAscii() in
            ["1", "0", "true", "false", "yes", "no", "sim", "nao", "não", "on", "off"]:
          let nextVal = params[i]
          inc i
          parseBoolFlag(nextVal, k)
        else:
          true

      case k
      of "creds":
        result.credsPath = needVal()
      of "api-base", "apibase":
        result.apiBase = needVal()
      of "slug":
        result.slug = needVal()
      of "title":
        result.title = needVal()
      of "script":
        result.scriptPath = needVal()
      of "out":
        result.outPath = needVal()
      of "repo":
        result.repo = needVal()
      of "branch":
        result.branch = needVal()
      of "target":
        result.target = needVal()
      of "resident":
        result.residentMode = optBoolVal()
      of "resident-ternary":
        result.residentTernaryMode = optBoolVal()
      of "resident-tft":
        result.residentTftMode = optBoolVal()
      of "nvidia-probe":
        result.nvidiaProbeMode = optBoolVal()
      of "cublaslt":
        result.cublasltMode = optBoolVal()
      of "cuda-graphs":
        result.cudaGraphsMode = optBoolVal()
      of "nccl":
        result.ncclMode = optBoolVal()
      of "ternary-scale":
        result.ternaryScaleMode = optBoolVal()
      of "tft-dataset":
        result.tftDatasetPath = needVal()
      of "file":
        result.filePath = needVal()
      of "auto-slug":
        result.autoSlug = optBoolVal()
      of "bundle-dir":
        result.bundleDir = needVal()
      of "cu":
        result.cuFile = needVal()
      of "args":
        result.targetArgs = needVal()
      of "arch":
        result.arch = needVal()
      of "nim-version":
        result.nimVersion = needVal()
      of "save-glob":
        let item = needVal()
        if item.len > 0: result.saveGlobs.add item
      of "dataset":
        let item = needVal()
        if item.len > 0: result.datasets.add item
      of "competition":
        let item = needVal()
        if item.len > 0: result.competitions.add item
      of "kernel-source":
        let item = needVal()
        if item.len > 0: result.kernelSources.add item
      of "model-source":
        let item = needVal()
        if item.len > 0: result.modelSources.add item
      of "gpu":
        result.enableGpu = optBoolVal()
      of "tpu":
        result.enableTpu = optBoolVal()
      of "machine-shape":
        result.machineShape = needVal()
      of "internet":
        result.enableInternet = optBoolVal()
      of "private":
        result.isPrivate = optBoolVal()
      of "timeout":
        result.timeoutSec = parseIntFlag(needVal(), k, 1)
      of "interval":
        result.intervalSec = parseIntFlag(needVal(), k, 0)
      of "max-wait":
        result.maxWaitSec = parseIntFlag(needVal(), k, 1)
      else:
        fail(&"opção desconhecida: --{k}")
    else:
      if result.cmd.len == 0:
        result.cmd = tok.toLowerAscii()
      else:
        result.positionals.add tok

proc ensureSlug(cfg: var CliConfig) =
  if cfg.slug.len == 0 and cfg.positionals.len > 0:
    cfg.slug = cfg.positionals[0]
  if cfg.slug.len == 0:
    fail("informe --slug owner/kernel-slug")
  discard splitSlug(cfg.slug)

proc main() =
  var cfg = parseCli()
  if cfg.showHelp or cfg.cmd.len == 0:
    printHelp()
    quit(0)

  case cfg.cmd
  of "check-auth":
    let auth = resolveAuth(cfg.credsPath)
    let kindStr = $auth.kind
    if auth.username.len > 0:
      echo &"auth ok (modo={kindStr}, usuario={auth.username}, origem={auth.source})"
    else:
      echo &"auth ok (modo={kindStr}, origem={auth.source})"
  of "gen-script":
    let script = generateScript(cfg)
    if cfg.outPath.len > 0:
      let parent = parentDir(cfg.outPath)
      if parent.len > 0:
        createDir(parent)
      writeFile(cfg.outPath, script)
      echo &"script gerado: {cfg.outPath} ({script.len} bytes)"
    else:
      stdout.write(script)
  of "dataset-push":
    ensureSlug(cfg)
    let auth = resolveAuth(cfg.credsPath)
    apiDatasetPush(cfg, auth)
  of "push":
    ensureSlug(cfg)
    let auth = resolveAuth(cfg.credsPath)
    let res = apiPush(cfg, auth)
    let refStr = res.getOrDefault("ref").getStr("")
    let urlStr = res.getOrDefault("url").getStr("")
    let verNode = res.getOrDefault("versionNumber")
    let verStr = if verNode != nil and verNode.kind == JInt: $verNode.getInt() else: ""
    echo &"push ok: slug={cfg.slug} ref={refStr} version={verStr} url={urlStr}"
  of "status":
    ensureSlug(cfg)
    let auth = resolveAuth(cfg.credsPath)
    let res = apiStatus(cfg, auth)
    let statusStr = res.getOrDefault("status").getStr("")
    let failureNode = res.getOrDefault("failureMessage")
    let failureMsg = if failureNode != nil and failureNode.kind == JString:
                       failureNode.getStr("").strip()
                     else: ""
    if failureMsg.len > 0:
      echo &"status: {statusStr} | failureMessage: {failureMsg}"
    else:
      echo &"status: {statusStr}"
  of "wait":
    ensureSlug(cfg)
    let auth = resolveAuth(cfg.credsPath)
    discard waitForCompletion(cfg, auth)
  of "output":
    ensureSlug(cfg)
    let auth = resolveAuth(cfg.credsPath)
    let info = apiOutput(cfg, auth)
    echo &"output ok: arquivos={info.filesDownloaded} log={info.logSaved}"
  of "run":
    ensureSlug(cfg)
    let auth = resolveAuth(cfg.credsPath)
    let res = apiPush(cfg, auth)
    let refStr = res.getOrDefault("ref").getStr("").strip()
    let normRef = if refStr.startsWith("/code/"): refStr[6 .. ^1] else: refStr
    if normRef.split('/').len == 2:
      cfg.slug = normRef
    let verNode = res.getOrDefault("versionNumber")
    let verStr = if verNode != nil and verNode.kind == JInt: $verNode.getInt() else: ""
    echo &"push ok: slug={cfg.slug} version={verStr}"
    discard waitForCompletion(cfg, auth)
    let info = apiOutput(cfg, auth)
    echo &"run ok: arquivos={info.filesDownloaded} log={info.logSaved}"
  else:
    fail(&"comando desconhecido: '{cfg.cmd}' (use --help)")

main()
