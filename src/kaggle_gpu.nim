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

import std/[base64, httpclient, json, os, strformat, strutils, times, uri]
import mini_ia

const
  DefaultApiBase = "https://www.kaggle.com/api/v1"
  DefaultRepo = "https://github.com/kbelludoo/torchnim.git"
  DefaultBranch = "main"
  DefaultTarget = "tests/test_cuda.nim"
  DefaultArch = "sm_75"
  DefaultNimVersion = "2.2.4"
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

proc newClient(timeoutSec: int, maxRedirects = 5): HttpClient =
  newHttpClient(timeout = timeoutSec * 1000, maxRedirects = maxRedirects)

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

proc generateScript(cfg: CliConfig): string =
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
    "slug": owner & "/" & name,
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

  let url = stripTrailingSlash(cfg.apiBase) & "/kernels/push"
  let client = newClient(cfg.timeoutSec)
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
  let client = newClient(cfg.timeoutSec)
  defer: client.close()
  client.headers = newHttpHeaders({
    "Authorization": auth.headerValue,
    "Accept": "application/json"
  })
  var resp: Response
  try:
    resp = client.request(url, httpMethod = HttpGet)
  except CatchableError as e:
    fail(&"falha de rede em GET /kernels/status: {e.msg}")
  let body = resp.body
  result.httpCode = resp.code.int
  if not isOkStatus(resp.code):
    result.errMsg = &"GET /kernels/status retornou HTTP {resp.code.int}: {sanitizeBody(body)}"
    return
  try:
    result.node = parseJson(body)
  except JsonParsingError:
    fail(&"resposta JSON inválida de GET /kernels/status: {sanitizeBody(body)}")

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
    let client = newClient(timeoutSec, maxRedirects = 0)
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
  let client = newClient(cfg.timeoutSec)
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
  var ultimoStatus = ""
  var statusMudouRecente = false
  var iaKaggle = carregarMiniIaKaggle()
  var medidasPoll: MedidasKaggle
  var pollPendente = false
  while true:
    let res = apiStatusRaw(cfg, auth)
    if res.errMsg.len > 0:
      if res.httpCode == 404 and notFoundRetries < 3 and epochTime() < deadline:
        inc notFoundRetries
        echo &"status: aguardando criação da run (tentativa {notFoundRetries}/3)..."
        sleep(5000)
        continue
      fail(res.errMsg)
    notFoundRetries = 0
    let node = res.node
    let statusRaw = node.getOrDefault("status").getStr("")
    let statusLow = statusRaw.strip().toLowerAscii()
    let failureNode = node.getOrDefault("failureMessage")
    let failureMsg = if failureNode != nil and failureNode.kind == JString:
                       failureNode.getStr("").strip()
                     else: ""
    statusMudouRecente = ultimoStatus.len > 0 and
                         statusLow != ultimoStatus
    ultimoStatus = statusLow
    echo &"status: {statusRaw}"
    # Sinal real do loop: o poll anterior detectou mudanca de
    # status (bom) ou so repetiu o mesmo status (ruim).
    if pollPendente and statusLow != "complete" and
       statusLow notin ["error", "failed", "cancelacknowledged", "cancelled", "canceled"]:
      iaKaggle.aprender(medidasPoll, saida = 0,
                        funcionou = statusMudouRecente)
      pollPendente = false
    if statusLow == "complete":
      if pollPendente:
        iaKaggle.aprender(medidasPoll, saida = 0, funcionou = true)
      return statusRaw
    if statusLow in ["error", "failed", "cancelacknowledged", "cancelled", "canceled"]:
      if pollPendente:
        iaKaggle.aprender(medidasPoll, saida = 0, funcionou = false)
      if failureMsg.len > 0:
        fail(&"kernel encerrou com status '{statusRaw}': {failureMsg}")
      fail(&"kernel encerrou com status '{statusRaw}'")
    if epochTime() >= deadline:
      fail(&"timeout aguardando conclusão após {cfg.maxWaitSec}s (último status: {statusRaw})")
    # Mini IA especialista ajusta o polling dentro de 5..60s,
    # em volta do intervalo configurado (padrao 10s sem dados).
    medidasPoll = MedidasKaggle(
      tempoDecorridoSec: int(epochTime() - inicioWait),
      falhasPoll: notFoundRetries,
      statusMudouRecente: statusMudouRecente)
    let ajuste = iaKaggle.ajustar(medidasPoll,
      baseIntervaloSec = cfg.intervalSec,
      baseTimeoutSec = cfg.timeoutSec)
    pollPendente = true
    sleep(ajuste.intervaloPollSec * 1000)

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
  --args "..."                Argumentos passados ao binário compilado
  --arch sm_75                Arquitetura CUDA para nvcc (padrão: sm_75)
  --nim-version 2.2.4         Versão do Nim baixada no container
  --save-glob "*.tnim"        Glob extra salvo em /kaggle/working (repetível)
  --dataset owner/ds          Dataset Kaggle anexado (repetível)
  --competition nome          Competição anexada (repetível)
  --kernel-source owner/k     Kernel de entrada anexado (repetível)
  --model-source ref          Model source anexado (repetível)
  --gpu true|false            Ativa GPU (padrão: true)
  --tpu true|false            Ativa TPU (padrão: false)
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
    let verNode = res.getOrDefault("versionNumber")
    let verStr = if verNode != nil and verNode.kind == JInt: $verNode.getInt() else: ""
    echo &"push ok: slug={cfg.slug} version={verStr}"
    discard waitForCompletion(cfg, auth)
    let info = apiOutput(cfg, auth)
    echo &"run ok: arquivos={info.filesDownloaded} log={info.logSaved}"
  else:
    fail(&"comando desconhecido: '{cfg.cmd}' (use --help)")

main()
