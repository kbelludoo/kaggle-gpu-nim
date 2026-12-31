## Testes caixa-preta para src/kaggle_gpu.nim usando servidor HTTP mock local.
##
## Build & execução:
##   nim c -r -d:release --mm:orc --threads:on -o:build/test_kaggle_gpu.exe tests/test_kaggle_gpu.nim

import std/[algorithm, base64, json, locks, net, os, osproc, strformat, strutils, times, unittest]

const
  ExePath = "build" / "kaggle_gpu.exe"
  FakeUser = "alice"
  FakeKey = "secret_key_9f8e7d6c"
  FakeToken = "tok_super_secret_123456"

type
  RecordedReq = object
    methodName: string
    target: string
    authHeader: string
    body: string

  MockServerState = object
    lock: Lock
    stop: bool
    port: int
    otherPort: int
    statusCalls: int
    mode: string
    reqs: seq[RecordedReq]

var gState: MockServerState
var gOtherState: MockServerState
var gThread: Thread[ptr MockServerState]
var gOtherThread: Thread[ptr MockServerState]

proc parseContentLength(headers: string): int =
  for line in headers.split("\r\n"):
    let idx = line.find(':')
    if idx > 0:
      let k = line[0 ..< idx].strip().toLowerAscii()
      if k == "content-length":
        return parseInt(line[idx + 1 .. ^1].strip())
  0

proc getHeader(headers, name: string): string =
  let lowName = name.toLowerAscii()
  for line in headers.split("\r\n"):
    let idx = line.find(':')
    if idx > 0:
      if line[0 ..< idx].strip().toLowerAscii() == lowName:
        return line[idx + 1 .. ^1].strip()
  ""

proc sendHttp(client: Socket, code: int, reason, contentType, body: string) =
  let resp = &"HTTP/1.1 {code} {reason}\r\n" &
             &"Content-Type: {contentType}\r\n" &
             &"Content-Length: {body.len}\r\n" &
             "Connection: close\r\n\r\n" & body
  client.send(resp)

proc readExact(client: Socket, n: int): string =
  result = ""
  while result.len < n:
    let chunk = client.recv(n - result.len, timeout = 2000)
    if chunk.len == 0:
      break
    result.add chunk

proc serverLoop(state: ptr MockServerState) {.thread.} =
  var server = newSocket()
  server.setSockOpt(OptReuseAddr, true)
  server.bindAddr(Port(0), "127.0.0.1")
  server.listen()
  let (_, boundPort) = server.getLocalAddr()
  withLock state[].lock:
    state[].port = boundPort.int

  while true:
    var stopNow = false
    withLock state[].lock:
      stopNow = state[].stop
    if stopNow:
      break

    var client: Socket
    try:
      server.accept(client)
    except CatchableError:
      continue

    var reqHeader = ""
    while not reqHeader.contains("\r\n\r\n"):
      let ch = client.recv(1, timeout = 2000)
      if ch.len == 0:
        break
      reqHeader.add ch

    if reqHeader.len == 0:
      client.close()
      continue

    let hdrEnd = reqHeader.find("\r\n\r\n")
    let rawHeaders = if hdrEnd >= 0: reqHeader[0 ..< hdrEnd] else: reqHeader
    let firstLine = rawHeaders.split("\r\n")[0]
    let parts = firstLine.split(' ')
    let methodName = if parts.len > 0: parts[0] else: ""
    let target = if parts.len > 1: parts[1] else: ""
    let cLen = parseContentLength(rawHeaders)
    let body = if cLen > 0: readExact(client, cLen) else: ""
    let authHdr = getHeader(rawHeaders, "authorization")

    var curMode = ""
    var curStatusCall = 0
    var curOtherPort = 0
    withLock state[].lock:
      if target == "/__stop__":
        state[].stop = true
        sendHttp(client, 200, "OK", "text/plain", "bye")
        client.close()
        break
      curMode = state[].mode
      curOtherPort = state[].otherPort
      state[].reqs.add RecordedReq(
        methodName: methodName,
        target: target,
        authHeader: authHdr,
        body: body
      )
      if target.startsWith("/api/v1/kernels/status"):
        inc state[].statusCalls
        curStatusCall = state[].statusCalls

    let baseUrl = &"http://127.0.0.1:{boundPort.int}"
    let otherBaseUrl = &"http://127.0.0.1:{curOtherPort}"
    if methodName == "POST" and target == "/api/v1/kernels/push":
      if curMode == "http401":
        sendHttp(client, 401, "Unauthorized", "application/json", "{\"error\":\"unauthorized\"}")
      elif curMode == "push_error":
        let resp = %*{"error": "Phone verification required", "versionNumber": 0}
        sendHttp(client, 200, "OK", "application/json", $resp)
      elif curMode == "push_renames_ref":
        let resp = %*{"ref": "/code/alice/torchnim-gpu-norm", "url": "https://www.kaggle.com/code/alice/torchnim-gpu-norm", "versionNumber": 1}
        sendHttp(client, 200, "OK", "application/json", $resp)
      else:
        let resp = %*{"ref": "alice/torchnim-gpu", "url": "https://www.kaggle.com/code/alice/torchnim-gpu", "versionNumber": 3}
        sendHttp(client, 200, "OK", "application/json", $resp)
    elif methodName == "GET" and target.startsWith("/api/v1/kernels/status"):
      var resp: JsonNode
      if curMode == "error":
        resp = %*{"status": "error", "failureMessage": "CUDA build failed"}
      elif curMode == "failed":
        resp = %*{"status": "failed", "failureMessage": "OOM on GPU"}
      elif curMode == "cancelled":
        resp = %*{"status": "cancelled", "failureMessage": newJNull()}
      elif curMode == "http401":
        sendHttp(client, 401, "Unauthorized", "application/json", "{\"error\":\"invalid credentials\"}")
        client.close()
        continue
      elif curStatusCall == 1:
        resp = %*{"status": "queued", "failureMessage": newJNull()}
      elif curStatusCall == 2:
        resp = %*{"status": "running", "failureMessage": newJNull()}
      else:
        resp = %*{"status": "complete", "failureMessage": newJNull()}
      sendHttp(client, 200, "OK", "application/json", $resp)
    elif methodName == "GET" and target.startsWith("/api/v1/kernels/output"):
      if curMode == "traversal":
        let resp = %*{
          "log": "",
          "files": [{"fileName": "../escape.txt", "url": baseUrl & "/files/weights.tnim"}]
        }
        sendHttp(client, 200, "OK", "application/json", $resp)
      elif curMode == "traversal_abs_unix":
        let resp = %*{
          "log": "",
          "files": [{"fileName": "/etc/passwd", "url": baseUrl & "/files/weights.tnim"}]
        }
        sendHttp(client, 200, "OK", "application/json", $resp)
      elif curMode == "traversal_abs_win":
        let resp = %*{
          "log": "",
          "files": [{"fileName": "C:\\Windows\\win.ini", "url": baseUrl & "/files/weights.tnim"}]
        }
        sendHttp(client, 200, "OK", "application/json", $resp)
      elif curMode == "traversal_backslash":
        let resp = %*{
          "log": "",
          "files": [{"fileName": "sub\\..\\..\\escape.txt", "url": baseUrl & "/files/weights.tnim"}]
        }
        sendHttp(client, 200, "OK", "application/json", $resp)
      elif curMode == "crosshost":
        let resp = %*{
          "log": otherBaseUrl & "/ext/kernel.log",
          "files": [{"fileName": "ext.bin", "url": baseUrl & "/redir/ext.bin"}]
        }
        sendHttp(client, 200, "OK", "application/json", $resp)
      else:
        let resp = %*{
          "log": baseUrl & "/files/kernel.log",
          "files": [{"fileName": "sub/weights.tnim", "url": baseUrl & "/files/weights.tnim"}]
        }
        sendHttp(client, 200, "OK", "application/json", $resp)
    elif methodName == "GET" and target == "/redir/ext.bin":
      let loc = otherBaseUrl & "/ext/ext.bin"
      let redirResp = "HTTP/1.1 302 Found\r\n" &
                      "Location: " & loc & "\r\n" &
                      "Content-Length: 0\r\n" &
                      "Connection: close\r\n\r\n"
      client.send(redirResp)
    elif methodName == "GET" and target == "/ext/kernel.log":
      sendHttp(client, 200, "OK", "text/plain", "external log\n")
    elif methodName == "GET" and target == "/ext/ext.bin":
      sendHttp(client, 200, "OK", "application/octet-stream", "EXT_OK")
    elif methodName == "GET" and target == "/files/kernel.log":
      sendHttp(client, 200, "OK", "text/plain", "line1\nall tests passed\n")
    elif methodName == "GET" and target == "/files/weights.tnim":
      sendHttp(client, 200, "OK", "application/octet-stream", "TNIM1_MOCK_BYTES")
    else:
      sendHttp(client, 404, "Not Found", "application/json", "{\"error\":\"not found\"}")
    client.close()

  server.close()

proc runCli(args: openArray[string], envOverrides: openArray[(string, string)] = []): tuple[outp: string, code: int] =
  var cmd = quoteShell(ExePath)
  for a in args:
    cmd.add " " & quoteShell(a)
  let saved = @[
    ("KAGGLE_API_TOKEN", getEnv("KAGGLE_API_TOKEN")),
    ("KAGGLE_USERNAME", getEnv("KAGGLE_USERNAME")),
    ("KAGGLE_KEY", getEnv("KAGGLE_KEY")),
    ("KAGGLE_API_BASE", getEnv("KAGGLE_API_BASE")),
    ("USERPROFILE", getEnv("USERPROFILE")),
    ("HOME", getEnv("HOME"))
  ]
  for (k, v) in envOverrides:
    putEnv(k, v)
  try:
    let res = execCmdEx(cmd, options = {poStdErrToStdOut})
    result = (res.output, res.exitCode)
  finally:
    for (k, v) in saved:
      if v.len == 0: delEnv(k) else: putEnv(k, v)

proc resetMock(mode: string) =
  withLock gState.lock:
    gState.mode = mode
    gState.statusCalls = 0
    gState.reqs.setLen(0)
  withLock gOtherState.lock:
    gOtherState.mode = mode
    gOtherState.statusCalls = 0
    gOtherState.reqs.setLen(0)

proc stopMock(port: int) =
  let s = newSocket()
  defer: s.close()
  try:
    s.connect("127.0.0.1", Port(port))
    s.send("GET /__stop__ HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
    discard s.recv(64, timeout = 1000)
  except CatchableError:
    discard

proc main() =
  doAssert fileExists(ExePath), &"binário ausente: {ExePath}"
  initLock(gState.lock)
  initLock(gOtherState.lock)
  createThread(gThread, serverLoop, addr gState)
  createThread(gOtherThread, serverLoop, addr gOtherState)
  var port = 0
  var otherPort = 0
  for _ in 0 ..< 100:
    withLock gState.lock:
      port = gState.port
    withLock gOtherState.lock:
      otherPort = gOtherState.port
    if port != 0 and otherPort != 0: break
    sleep(20)
  doAssert port != 0 and otherPort != 0, "mock servers não iniciaram"
  withLock gState.lock:
    gState.otherPort = otherPort

  let apiBase = &"http://127.0.0.1:{port}/api/v1"
  let tmpRoot = getTempDir() / "torchnim_kaggle_test"
  if dirExists(tmpRoot):
    removeDir(tmpRoot)
  createDir(tmpRoot)
  let credsFile = tmpRoot / "kaggle.json"
  writeFile(credsFile, $(%*{"username": FakeUser, "key": FakeKey}))
  let fakeHome = tmpRoot / "empty_home"
  createDir(fakeHome)

  defer:
    stopMock(port)
    stopMock(otherPort)
    joinThread(gThread)
    joinThread(gOtherThread)
    deinitLock(gState.lock)
    deinitLock(gOtherState.lock)
    if dirExists(tmpRoot):
      removeDir(tmpRoot)

  suite "kaggle_gpu caixa-preta":
    test "help retorna 0":
      let r = runCli(["--help"])
      check r.code == 0
      check r.outp.contains("check-auth")
      check r.outp.contains("push")
      check r.outp.contains("output")

    test "check-auth sem credenciais falha com exit 1":
      let r = runCli(["check-auth"], [
        ("KAGGLE_API_TOKEN", ""),
        ("KAGGLE_USERNAME", ""),
        ("KAGGLE_KEY", ""),
        ("USERPROFILE", fakeHome),
        ("HOME", fakeHome)
      ])
      check r.code == 1
      check r.outp.contains("ausentes")

    test "check-auth com kaggle.json funciona e não vaza key":
      let r = runCli(["check-auth", "--creds", credsFile])
      check r.code == 0
      check r.outp.contains("auth ok")
      check r.outp.contains(FakeUser)
      check not r.outp.contains(FakeKey)

    test "check-auth com KAGGLE_API_TOKEN funciona e não vaza token":
      let r = runCli(["check-auth"], [("KAGGLE_API_TOKEN", FakeToken)])
      check r.code == 0
      check r.outp.contains("bearer")
      check not r.outp.contains(FakeToken)

    test "check-auth com KAGGLE_USERNAME e KAGGLE_KEY funciona e não vaza key":
      let r = runCli(["check-auth"], [
        ("KAGGLE_API_TOKEN", ""),
        ("KAGGLE_USERNAME", FakeUser),
        ("KAGGLE_KEY", FakeKey)
      ])
      check r.code == 0
      check r.outp.contains("basic")
      check r.outp.contains(FakeUser)
      check not r.outp.contains(FakeKey)

    test "gen-script gera script Python válido com todos os passos exigidos":
      let scriptOut = tmpRoot / "runner.py"
      let r = runCli([
        "gen-script",
        "--target", "examples/gpt_mega.nim",
        "--args", "--steps 10",
        "--arch", "sm_75",
        "--out", scriptOut
      ])
      check r.code == 0
      check fileExists(scriptOut)
      let txt = readFile(scriptOut)
      check txt.contains("nvidia-smi")
      check txt.contains("nim-lang.org/download")
      check txt.contains("git") and txt.contains("clone")
      check txt.contains("nvcc") and txt.contains("ARCH = \"sm_75\"")
      check txt.contains("libtorchnim_cuda.so")
      check txt.contains("nim") and txt.contains("examples/gpt_mega.nim")
      check txt.contains("LD_LIBRARY_PATH")
      check txt.contains("/kaggle/working")

    test "push envia POST JSON correto com Authorization Basic":
      resetMock("normal")
      let r = runCli([
        "push",
        "--slug", "alice/torchnim-gpu",
        "--title", "TorchNim GPU",
        "--gpu", "true",
        "--internet", "true",
        "--dataset", "alice/my-ds",
        "--api-base", apiBase,
        "--creds", credsFile
      ])
      check r.code == 0
      check r.outp.contains("push ok")
      check not r.outp.contains(FakeKey)
      withLock gState.lock:
        check gState.reqs.len == 1
        let req = gState.reqs[0]
        check req.methodName == "POST"
        check req.target == "/api/v1/kernels/push"
        check req.authHeader == "Basic " & encode(FakeUser & ":" & FakeKey)
        let bodyJson = parseJson(req.body)
        check bodyJson["slug"].getStr() == "alice/torchnim-gpu"
        check bodyJson["enableGpu"].getBool() == true
        check bodyJson["enableInternet"].getBool() == true
        check bodyJson["isPrivate"].getBool() == true
        check bodyJson["language"].getStr() == "python"
        check bodyJson["kernelType"].getStr() == "script"
        check bodyJson["datasetDataSources"][0].getStr() == "alice/my-ds"

    test "push envia Authorization Bearer com KAGGLE_API_TOKEN":
      resetMock("normal")
      let r = runCli([
        "push",
        "--slug", "alice/torchnim-gpu",
        "--api-base", apiBase
      ], [("KAGGLE_API_TOKEN", FakeToken)])
      check r.code == 0
      check not r.outp.contains(FakeToken)
      withLock gState.lock:
        check gState.reqs.len == 1
        check gState.reqs[0].authHeader == "Bearer " & FakeToken

    test "push falha quando Kaggle retorna HTTP 200 com campo error":
      resetMock("push_error")
      let r = runCli([
        "push",
        "--slug", "alice/torchnim-gpu",
        "--api-base", apiBase,
        "--creds", credsFile
      ])
      check r.code == 1
      check r.outp.contains("Phone verification required")

    test "status consulta slug válido com query userName e kernelSlug":
      resetMock("normal")
      let r = runCli([
        "status", "alice/torchnim-gpu",
        "--api-base", apiBase,
        "--creds", credsFile
      ])
      check r.code == 0
      check r.outp.contains("queued")
      withLock gState.lock:
        check gState.reqs.len == 1
        check gState.reqs[0].methodName == "GET"
        check gState.reqs[0].target == "/api/v1/kernels/status?userName=alice&kernelSlug=torchnim-gpu"

    test "erro HTTP 401 não vaza credenciais":
      resetMock("http401")
      let r = runCli([
        "status", "alice/torchnim-gpu",
        "--api-base", apiBase,
        "--creds", credsFile
      ])
      check r.code == 1
      check r.outp.contains("HTTP 401")
      check not r.outp.contains(FakeKey)
      check not r.outp.contains("Basic ")

    test "wait percorre queued -> running -> complete e retorna 0":
      resetMock("normal")
      let r = runCli([
        "wait",
        "--slug", "alice/torchnim-gpu",
        "--interval", "0",
        "--max-wait", "10",
        "--api-base", apiBase,
        "--creds", credsFile
      ])
      check r.code == 0
      check r.outp.contains("queued")
      check r.outp.contains("running")
      check r.outp.contains("complete")

    test "wait falha com exit 1 e failureMessage em error":
      resetMock("error")
      let r = runCli([
        "wait",
        "--slug", "alice/torchnim-gpu",
        "--interval", "0",
        "--max-wait", "10",
        "--api-base", apiBase,
        "--creds", credsFile
      ])
      check r.code == 1
      check r.outp.contains("CUDA build failed")

    test "wait falha com exit 1 em failed e cancelled":
      resetMock("failed")
      let r1 = runCli([
        "wait", "--slug", "alice/torchnim-gpu",
        "--interval", "0", "--max-wait", "10",
        "--api-base", apiBase, "--creds", credsFile
      ])
      check r1.code == 1
      check r1.outp.contains("OOM on GPU")

      resetMock("cancelled")
      let r2 = runCli([
        "wait", "--slug", "alice/torchnim-gpu",
        "--interval", "0", "--max-wait", "10",
        "--api-base", apiBase, "--creds", credsFile
      ])
      check r2.code == 1
      check r2.outp.contains("cancelled")

    test "output baixa kernel.log e arquivos em subdiretório":
      resetMock("normal")
      let outDir = tmpRoot / "out_ok"
      let r = runCli([
        "output",
        "--slug", "alice/torchnim-gpu",
        "--out", outDir,
        "--api-base", apiBase,
        "--creds", credsFile
      ])
      check r.code == 0
      check readFile(outDir / "kernel.log") == "line1\nall tests passed\n"
      check readFile(outDir / "sub" / "weights.tnim") == "TNIM1_MOCK_BYTES"

    test "output não envia Authorization para outro host (direto e redirect 302)":
      resetMock("crosshost")
      let outDir = tmpRoot / "out_cross"
      let r = runCli([
        "output",
        "--slug", "alice/torchnim-gpu",
        "--out", outDir,
        "--api-base", apiBase,
        "--creds", credsFile
      ])
      check r.code == 0
      check readFile(outDir / "kernel.log") == "external log\n"
      check readFile(outDir / "ext.bin") == "EXT_OK"
      withLock gOtherState.lock:
        check gOtherState.reqs.len == 2
        for req in gOtherState.reqs:
          check req.authHeader.len == 0

    test "output rejeita traversal ../, backslash, caminho absoluto Unix e Windows":
      for mode in ["traversal", "traversal_backslash", "traversal_abs_unix", "traversal_abs_win"]:
        resetMock(mode)
        let outDir = tmpRoot / ("out_" & mode)
        let r = runCli([
          "output",
          "--slug", "alice/torchnim-gpu",
          "--out", outDir,
          "--api-base", apiBase,
          "--creds", credsFile
        ])
        check r.code == 1
      check not fileExists(tmpRoot / "escape.txt")

    test "run executa push -> wait -> output ponta a ponta":
      resetMock("normal")
      let outDir = tmpRoot / "out_run"
      let r = runCli([
        "run",
        "--slug", "alice/torchnim-gpu",
        "--interval", "0",
        "--max-wait", "10",
        "--out", outDir,
        "--api-base", apiBase,
        "--creds", credsFile
      ])
      check r.code == 0
      check r.outp.contains("push ok")
      check r.outp.contains("complete")
      check r.outp.contains("run ok")
      check fileExists(outDir / "kernel.log")
      check fileExists(outDir / "sub" / "weights.tnim")

    test "gen-script --resident gera bundle Python válido com SHA-256 e extração íntegra":
      let scriptOut = tmpRoot / "resident_runner.py"
      let extractDir = tmpRoot / "extracted_resident"
      let r = runCli([
        "gen-script",
        "--resident",
        "--arch", "sm_75",
        "--out", scriptOut
      ])
      check r.code == 0
      check fileExists(scriptOut)
      let txt = readFile(scriptOut)
      check txt.contains("gpu_resident_kernels.cu")
      check txt.contains("gpu_resident_runner.nim")
      check txt.contains("hashlib.sha256")
      check txt.contains("libgpu_resident.so")
      check txt.contains("ARCH = \"sm_75\"")
      let pyCompile = execCmdEx("python -m py_compile " & quoteShell(scriptOut), options = {poStdErrToStdOut})
      check pyCompile.exitCode == 0
      let pyExtract = execCmdEx("python " & quoteShell(scriptOut) & " --extract-only " & quoteShell(extractDir), options = {poStdErrToStdOut})
      check pyExtract.exitCode == 0
      check readFile(extractDir / "gpu_resident_kernels.cu") == readFile("resident" / "gpu_resident_kernels.cu")
      check readFile(extractDir / "gpu_resident_runner.nim") == readFile("resident" / "gpu_resident_runner.nim")

    test "gen-script --resident --arch auto inclui detecção de compute_cap":
      let scriptOut = tmpRoot / "resident_auto.py"
      let r = runCli(["gen-script", "--resident", "--arch", "auto", "--out", scriptOut])
      check r.code == 0
      let txt = readFile(scriptOut)
      check txt.contains("ARCH = \"auto\"")
      check txt.contains("compute_cap")

    test "gen-script --bundle-dir falha para pasta inexistente, vazia ou target ausente":
      let missingRes = runCli(["gen-script", "--bundle-dir", tmpRoot / "does_not_exist"])
      check missingRes.code == 1
      let emptyDir = tmpRoot / "empty_bundle"
      createDir(emptyDir)
      let emptyRes = runCli(["gen-script", "--bundle-dir", emptyDir])
      check emptyRes.code == 1
      let badTargetDir = tmpRoot / "bad_target_bundle"
      createDir(badTargetDir)
      writeFile(badTargetDir / "gpu_resident_kernels.cu", "// empty cu\n")
      let badTargetRes = runCli(["gen-script", "--bundle-dir", badTargetDir, "--target", "missing.nim"])
      check badTargetRes.code == 1

    test "push --resident envia script embutido sem vazar credenciais":
      resetMock("normal")
      let r = runCli([
        "push",
        "--slug", "alice/gpu-resident-cuda",
        "--title", "GPU Resident CUDA",
        "--resident",
        "--arch", "auto",
        "--api-base", apiBase,
        "--creds", credsFile
      ])
      check r.code == 0
      check r.outp.contains("push ok")
      check not r.outp.contains(FakeKey)
      withLock gState.lock:
        check gState.reqs.len == 1
        let bodyJson = parseJson(gState.reqs[0].body)
        let text = bodyJson["text"].getStr()
        check text.contains("gpu_resident_kernels.cu")
        check text.contains("hashlib.sha256")
        check text.contains("BUNDLE_FILES")

    test "run normaliza ref com prefixo /code/ retornado pelo push":
      resetMock("push_renames_ref")
      let outDir = tmpRoot / "out_renames"
      let r = runCli([
        "run",
        "--slug", "alice/torchnim-gpu",
        "--interval", "0",
        "--max-wait", "10",
        "--out", outDir,
        "--api-base", apiBase,
        "--creds", credsFile
      ])
      check r.code == 0
      check r.outp.contains("slug=alice/torchnim-gpu-norm")
      check fileExists(outDir / "kernel.log")
      withLock gState.lock:
        var sawNormStatus = false
        for req in gState.reqs:
          if req.target.contains("kernelSlug=torchnim-gpu-norm"):
            sawNormStatus = true
        check sawNormStatus

    test "push envia machineShape somente quando --machine-shape é informado":
      resetMock("normal")
      let r1 = runCli([
        "push", "--slug", "alice/torchnim-gpu",
        "--machine-shape", "NvidiaTeslaT4",
        "--api-base", apiBase, "--creds", credsFile
      ])
      check r1.code == 0
      withLock gState.lock:
        check gState.reqs.len == 1
        let j1 = parseJson(gState.reqs[0].body)
        check j1["machineShape"].getStr() == "NvidiaTeslaT4"

      resetMock("normal")
      let r2 = runCli([
        "push", "--slug", "alice/torchnim-gpu",
        "--api-base", apiBase, "--creds", credsFile
      ])
      check r2.code == 0
      withLock gState.lock:
        check gState.reqs.len == 1
        let j2 = parseJson(gState.reqs[0].body)
        check not j2.hasKey("machineShape")

  # Medição de latência (30 execuções de check-auth)
  var samples: seq[float64] = @[]
  for _ in 1 .. 30:
    let t0 = epochTime()
    let r = runCli(["check-auth", "--creds", credsFile])
    let dtMs = (epochTime() - t0) * 1000.0
    doAssert r.code == 0
    samples.add dtMs
  samples.sort()
  var total = 0.0
  for s in samples: total += s
  let avgMs = total / samples.len.float64
  let p99Idx = min(samples.high, int(0.99 * samples.len.float64))
  let p99Ms = samples[p99Idx]
  let maxMs = samples[^1]
  let exeSize = getFileSize(ExePath)
  echo &"\n[METRICAS] n=30 exe_bytes={exeSize} check_auth_ms_avg={avgMs:.2f} p99={p99Ms:.2f} max={maxMs:.2f}"

main()
