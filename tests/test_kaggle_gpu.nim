## Testes caixa-preta para src/kaggle_gpu.nim usando servidor HTTP mock local.
##
## Build & execução:
##   Windows: nim c -r -d:release --mm:orc --threads:on -o:build/test_kaggle_gpu.exe tests/test_kaggle_gpu.nim
##   Linux:   nim c -r -d:release --mm:orc --threads:on -o:build/test_kaggle_gpu tests/test_kaggle_gpu.nim

import std/[algorithm, base64, json, locks, net, os, osproc, sequtils, strformat, strutils, times, unittest]

const
  ExePath = when defined(windows): "build" / "kaggle_gpu.exe" else: "build" / "kaggle_gpu"
  FakeUser = "alice"
  FakeKey = "secret_key_9f8e7d6c"
  FakeToken = "tok_super_secret_123456"

proc rotr32Test(x, n: uint32): uint32 {.inline.} =
  (x shr n) or (x shl (32'u32 - n))

proc sha256HexTest(data: string): string =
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
  for i in 0 ..< data.len: msg[i] = byte(data[i])
  msg[data.len] = 0x80'u8
  while (msg.len mod 64) != 56: msg.add 0'u8
  for i in countdown(7, 0): msg.add byte((bitLen shr uint64(i * 8)) and 0xFF'u64)
  var w: array[64, uint32]
  var off = 0
  while off < msg.len:
    for i in 0 ..< 16:
      let j = off + i * 4
      w[i] = (uint32(msg[j]) shl 24) or (uint32(msg[j + 1]) shl 16) or
             (uint32(msg[j + 2]) shl 8) or uint32(msg[j + 3])
    for i in 16 ..< 64:
      let s0 = rotr32Test(w[i - 15], 7) xor rotr32Test(w[i - 15], 18) xor (w[i - 15] shr 3)
      let s1 = rotr32Test(w[i - 2], 17) xor rotr32Test(w[i - 2], 19) xor (w[i - 2] shr 10)
      w[i] = w[i - 16] + s0 + w[i - 7] + s1
    var a = h[0]; var b = h[1]; var c = h[2]; var d = h[3]
    var e = h[4]; var f = h[5]; var g = h[6]; var hh = h[7]
    for i in 0 ..< 64:
      let s1 = rotr32Test(e, 6) xor rotr32Test(e, 11) xor rotr32Test(e, 25)
      let ch = (e and f) xor ((not e) and g)
      let t1 = hh + s1 + ch + K[i] + w[i]
      let s0 = rotr32Test(a, 2) xor rotr32Test(a, 13) xor rotr32Test(a, 22)
      let maj = (a and b) xor (a and c) xor (b and c)
      let t2 = s0 + maj
      hh = g; g = f; f = e; e = d + t1
      d = c; c = b; b = a; a = t1 + t2
    h[0] += a; h[1] += b; h[2] += c; h[3] += d
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh
    off += 64
  result = newStringOfCap(64)
  for v in h: result.add toHex(v, 8).toLowerAscii()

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
      elif curMode == "notfound_then_complete" and curStatusCall == 1:
        sendHttp(client, 404, "Not Found", "application/json", "{\"error\":\"not created\"}")
        client.close()
        continue
      elif curMode == "notfound_then_complete":
        resp = %*{"status": "complete"}
      elif curMode == "invalid_json":
        sendHttp(client, 200, "OK", "application/json", "not-json")
        client.close()
        continue
      elif curMode == "unknown_then_complete" and curStatusCall == 1:
        resp = %*{"status": "PRIVATE_PAYLOAD_123"}
      elif curMode == "unknown_then_complete":
        resp = %*{"status": "complete"}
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

proc runCli(args: openArray[string], envOverrides: openArray[(string, string)] = [], workingDir = ""): tuple[outp: string, code: int] =
  var cmd = quoteShell(absolutePath(ExePath))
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
    let res = execCmdEx(cmd, options = {poStdErrToStdOut}, workingDir = workingDir)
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

    test "wait registra cada consulta real sem recompensa inferida e sem alterar legado":
      resetMock("normal")
      let work = tmpRoot / "obsnormal"
      createDir(work)
      let legacy = work / "mini_ia.log"
      writeFile(legacy, "ts=1 entradas=1,1,1,1 ajuste=0 resultado=bom pesos=f200\n")
      let before = readFile(legacy)
      let r = runCli(["wait", "--slug", "alice/torchnim-gpu", "--interval", "0",
                      "--max-wait", "10", "--api-base", apiBase, "--creds", credsFile],
                      workingDir = work)
      check r.code == 0
      let raw = readFile(work / "mini_ia.observations.jsonl")
      let rows = raw.strip().splitLines().mapIt(parseJson(it))
      require rows.len == 3
      check rows[0]["state"].getStr() == "queued"
      check rows[1]["state"].getStr() == "running"
      check rows[2]["state"].getStr() == "complete"
      check rows[0]["previous_delay_sec"].kind == JNull
      check not rows[0]["status_changed"].getBool()
      check rows[1]["status_changed"].getBool()
      for i, row in rows:
        check row["schema"].getInt() == 1
        check row["http_code"].getInt() == 200
        check row["request_ms"].getInt() >= 0
        check row["baseline_interval_sec"].getInt() == 0
        check row["suggested_interval_sec"].getInt() == 0
        check row["reward"].kind == JNull
        check not row["action_applied"].getBool()
        if i > 0: check row["previous_delay_sec"].getInt() == 0
      check readFile(legacy) == before
      check not raw.contains(FakeKey)
      check not raw.contains(FakeUser)
      check not raw.contains("torchnim-gpu")
      withLock gState.lock:
        check gState.statusCalls == rows.len

    test "wait observa falha inicial HTTP e JSON e estado terminal":
      for (mode, code, state) in [("http401", 401, "requestError"),
                                  ("invalid_json", 200, "requestError"),
                                  ("failed", 200, "failed"),
                                  ("cancelled", 200, "cancelled")]:
        resetMock(mode)
        let work = tmpRoot / ("obs_" & mode)
        createDir(work)
        let r = runCli(["wait", "--slug", "alice/torchnim-gpu", "--interval", "0",
                        "--max-wait", "10", "--api-base", apiBase, "--creds", credsFile],
                        workingDir = work)
        check r.code == 1
        let raw = readFile(work / "mini_ia.observations.jsonl")
        let rows = raw.strip().splitLines()
        require rows.len == 1
        let row = parseJson(rows[0])
        check row["state"].getStr() == state
        check row["http_code"].getInt() == code
        check row["reward"].kind == JNull
        check not row["action_applied"].getBool()
        check not raw.contains(FakeKey)
        check not raw.contains("OOM on GPU")
        check not raw.contains("invalid credentials")
        check not raw.contains("not-json")

    test "wait conserva retry 404 e registra a espera realmente solicitada":
      resetMock("notfound_then_complete")
      let work = tmpRoot / "obsretry"
      createDir(work)
      let r = runCli(["wait", "--slug", "alice/torchnim-gpu", "--interval", "0",
                      "--max-wait", "10", "--api-base", apiBase, "--creds", credsFile],
                      workingDir = work)
      check r.code == 0
      let rows = readFile(work / "mini_ia.observations.jsonl").strip().splitLines().mapIt(parseJson(it))
      require rows.len == 2
      check rows[0]["http_code"].getInt() == 404
      check rows[1]["previous_delay_sec"].getInt() == 5
      check rows[1]["elapsed_sec"].getInt() >= 5
      check rows[1]["consecutive_404_before"].getInt() == 1
      check rows[1]["state"].getStr() == "complete"
      check rows[1]["reward"].kind == JNull

    test "wait nao copia estado desconhecido no log":
      resetMock("unknown_then_complete")
      let work = tmpRoot / "obsprivacy"
      createDir(work)
      let r = runCli(["wait", "--slug", "alice/torchnim-gpu", "--interval", "0",
                      "--max-wait", "10", "--api-base", apiBase, "--creds", credsFile],
                      workingDir = work)
      check r.code == 0
      let raw = readFile(work / "mini_ia.observations.jsonl")
      let rows = raw.strip().splitLines().mapIt(parseJson(it))
      require rows.len == 2
      check rows[0]["state"].getStr() == "unknown"
      check not raw.contains("PRIVATE_PAYLOAD_123")
      check not rows[1]["status_changed"].getBool()

    test "wait usa intervalo base limitado, sem aplicar sugestao":
      resetMock("unknown_then_complete")
      let work = tmpRoot / "obsbaseline"
      createDir(work)
      let r = runCli(["wait", "--slug", "alice/torchnim-gpu", "--interval", "1",
                      "--max-wait", "10", "--api-base", apiBase, "--creds", credsFile],
                      workingDir = work)
      check r.code == 0
      let rows = readFile(work / "mini_ia.observations.jsonl").strip().splitLines().mapIt(parseJson(it))
      require rows.len == 2
      check rows[0]["baseline_interval_sec"].getInt() == 5
      check rows[1]["previous_delay_sec"].getInt() == 5
      check rows[1]["elapsed_sec"].getInt() >= 5
      check not rows[1]["action_applied"].getBool()
      withLock gState.lock:
        check gState.statusCalls == 2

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

    test "gen-script --resident gera bundle válido com SHA-256 e integridade verificada em Nim puro":
      let scriptOut = tmpRoot / "resident_runner.py"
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
      var bundleJsonLine = ""
      for line in txt.splitLines():
        if line.startsWith("BUNDLE_FILES = "):
          bundleJsonLine = line["BUNDLE_FILES = ".len .. ^1]
          break
      check bundleJsonLine.len > 0
      let entries = parseJson(bundleJsonLine)
      check entries.kind == JArray and entries.len >= 2
      var sawCu = false
      var sawNim = false
      for entry in entries:
        let rel = entry["path"].getStr()
        let expectedSha = entry["sha256"].getStr().toLowerAscii()
        let decoded = decode(entry["b64"].getStr())
        check expectedSha.len == 64
        check not rel.startsWith("/")
        check not rel.contains("..")
        check not rel.contains("\\")
        check sha256HexTest(decoded) == expectedSha
        if rel == "gpu_resident_kernels.cu":
          sawCu = true
          check decoded == readFile("resident" / "gpu_resident_kernels.cu")
        elif rel == "gpu_resident_runner.nim":
          sawNim = true
          check decoded == readFile("resident" / "gpu_resident_runner.nim")
      check sawCu and sawNim

    test "gen-script --resident-ternary --sweep embute grade de penalidade nos args":
      let scriptOut = tmpRoot / "resident_ternary_sweep_runner.py"
      let r = runCli([
        "gen-script", "--resident-ternary", "--arch", "auto",
        "--args", "--steps 500 --batch 64 --variant all --sweep --out metrics_sweep.json",
        "--out", scriptOut
      ])
      check r.code == 0
      check fileExists(scriptOut)
      let txt = readFile(scriptOut)
      check txt.contains("--sweep")
      check txt.contains("metrics_sweep.json")
      check txt.contains("ternary_train_runner.nim")
      check txt.contains("*.json")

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

    test "gen-script --resident-ternary gera bundle ternario sem peso float com SHA-256 em Nim puro":
      let scriptOut = tmpRoot / "resident_ternary_runner.py"
      let r = runCli(["gen-script", "--resident-ternary", "--arch", "auto", "--out", scriptOut])
      check r.code == 0
      check fileExists(scriptOut)
      let txt = readFile(scriptOut)
      check txt.contains("ternary_train_kernels.cu")
      check txt.contains("ternary_train_runner.nim")
      check txt.contains("*.i2s")
      var bundleJsonLine = ""
      for line in txt.splitLines():
        if line.startsWith("BUNDLE_FILES = "):
          bundleJsonLine = line["BUNDLE_FILES = ".len .. ^1]
          break
      check bundleJsonLine.len > 0
      let entries = parseJson(bundleJsonLine)
      var sawCu = false
      var sawNim = false
      for entry in entries:
        let rel = entry["path"].getStr()
        let expectedSha = entry["sha256"].getStr().toLowerAscii()
        let decoded = decode(entry["b64"].getStr())
        check sha256HexTest(decoded) == expectedSha
        if rel == "ternary_train_kernels.cu":
          sawCu = true
          check decoded == readFile("resident" / "ternary_train_kernels.cu")
        elif rel == "ternary_train_runner.nim":
          sawNim = true
          check decoded == readFile("resident" / "ternary_train_runner.nim")
      check sawCu and sawNim

    test "gen-script --resident-tft embute dataset binário com SHA-256 e exige --tft-dataset":
      # Sem dataset o preset falha fechado.
      let semDataset = runCli(["gen-script", "--resident-tft",
                               "--arch", "auto",
                               "--out", tmpRoot / "tft_sem_dataset.py"])
      check semDataset.code == 1
      # Dataset binário sintético (bytes não-texto) entra só pelo
      # caminho explícito validado, com SHA-256 conferido em Nim puro.
      let datasetPath = tmpRoot / "tft_dataset.tftbin.lz"
      var datasetBytes = "TFTB"
      for i in 0 ..< 512:
        datasetBytes.add char(i mod 256)
      writeFile(datasetPath, datasetBytes)
      let scriptOut = tmpRoot / "resident_tft_runner.py"
      let r = runCli([
        "gen-script", "--resident-tft", "--arch", "auto",
        "--tft-dataset", datasetPath,
        "--args", "--dataset tft_dataset.tftbin.lz --out metrics_tft.json " &
                  "--save-weights pesos_tft.tftw",
        "--out", scriptOut
      ])
      check r.code == 0
      check fileExists(scriptOut)
      let txt = readFile(scriptOut)
      check txt.contains("tft_kernels.cu")
      check txt.contains("tft_runner.nim")
      check txt.contains("*.tftw")
      check txt.contains("metrics_tft.json")
      var bundleJsonLine = ""
      for line in txt.splitLines():
        if line.startsWith("BUNDLE_FILES = "):
          bundleJsonLine = line["BUNDLE_FILES = ".len .. ^1]
          break
      check bundleJsonLine.len > 0
      let entries = parseJson(bundleJsonLine)
      var sawCu = false
      var sawNim = false
      var sawDataset = false
      for entry in entries:
        let rel = entry["path"].getStr()
        let expectedSha = entry["sha256"].getStr().toLowerAscii()
        let decoded = decode(entry["b64"].getStr())
        check sha256HexTest(decoded) == expectedSha
        if rel == "tft_kernels.cu":
          sawCu = true
          check decoded == readFile("resident" / "tft_kernels.cu")
        elif rel == "tft_runner.nim":
          sawNim = true
          check decoded == readFile("resident" / "tft_runner.nim")
        elif rel == "tft_dataset.tftbin.lz":
          sawDataset = true
          check decoded == datasetBytes
      check sawCu and sawNim and sawDataset
      # Extensão errada também falha fechado.
      let badPath = tmpRoot / "dataset.bin"
      writeFile(badPath, datasetBytes)
      let badExt = runCli(["gen-script", "--resident-tft",
                           "--tft-dataset", badPath,
                           "--out", tmpRoot / "tft_bad_ext.py"])
      check badExt.code == 1
      # Modo anexado (--dataset, via dataset-push): sem embed, só fontes.
      let anexadoOut = tmpRoot / "resident_tft_anexado.py"
      let anexado = runCli([
        "gen-script", "--resident-tft", "--arch", "auto",
        "--dataset", "alice/tft-ternary-dataset",
        "--args", "--dataset /kaggle/input/tft-ternary-dataset/" &
                  "tft_dataset.tftbin.lz --out metrics_tft.json",
        "--out", anexadoOut
      ])
      check anexado.code == 0
      let txtAnexado = readFile(anexadoOut)
      check txtAnexado.contains("tft_kernels.cu")
      check not txtAnexado.contains("\"path\": \"tft_dataset.tftbin.lz\"")
      # Bundle do preset só leva fontes da própria suíte.
      check not txtAnexado.contains("ternary_train_kernels.cu")
      check not txtAnexado.contains("gpu_resident_kernels.cu")

    test "gen-script --nvidia-probe embute só a sonda Nim puro, sem .cu, com SHA-256":
      let scriptOut = tmpRoot / "nvidia_probe_runner.py"
      let r = runCli(["gen-script", "--nvidia-probe", "--arch", "auto",
                      "--args", "--out metrics_probe.json",
                      "--out", scriptOut])
      check r.code == 0
      check fileExists(scriptOut)
      let txt = readFile(scriptOut)
      check txt.contains("nvidia_probe.nim")
      check txt.contains("metrics_probe.json")
      check txt.contains("CU_FILE = \"\"")
      # Bundle do preset só leva a sonda: nada das outras suítes.
      check not txt.contains("gpu_resident_kernels.cu")
      check not txt.contains("ternary_train_kernels.cu")
      check not txt.contains("tft_kernels.cu")
      var bundleJsonLine = ""
      for line in txt.splitLines():
        if line.startsWith("BUNDLE_FILES = "):
          bundleJsonLine = line["BUNDLE_FILES = ".len .. ^1]
          break
      check bundleJsonLine.len > 0
      let entries = parseJson(bundleJsonLine)
      check entries.len == 1
      let entry = entries[0]
      check entry["path"].getStr() == "nvidia_probe.nim"
      let decoded = decode(entry["b64"].getStr())
      check sha256HexTest(decoded) == entry["sha256"].getStr().toLowerAscii()
      check decoded == readFile("resident" / "nvidia_probe.nim")

    test "gen-script --cublaslt embute só o matmul Nim puro, sem .cu, com SHA-256":
      let scriptOut = tmpRoot / "cublaslt_runner.py"
      let r = runCli(["gen-script", "--cublaslt", "--arch", "auto",
                      "--args", "--out metrics_cublaslt.json",
                      "--out", scriptOut])
      check r.code == 0
      check fileExists(scriptOut)
      let txt = readFile(scriptOut)
      check txt.contains("cublaslt_matmul.nim")
      check txt.contains("metrics_cublaslt.json")
      check txt.contains("CU_FILE = \"\"")
      # Bundle do preset só leva o matmul: nada das outras suítes.
      check not txt.contains("gpu_resident_kernels.cu")
      check not txt.contains("ternary_train_kernels.cu")
      check not txt.contains("tft_kernels.cu")
      check not txt.contains("nvidia_probe.nim")
      var bundleJsonLine = ""
      for line in txt.splitLines():
        if line.startsWith("BUNDLE_FILES = "):
          bundleJsonLine = line["BUNDLE_FILES = ".len .. ^1]
          break
      check bundleJsonLine.len > 0
      let entries = parseJson(bundleJsonLine)
      check entries.len == 1
      let entry = entries[0]
      check entry["path"].getStr() == "cublaslt_matmul.nim"
      let decoded = decode(entry["b64"].getStr())
      check sha256HexTest(decoded) == entry["sha256"].getStr().toLowerAscii()
      check decoded == readFile("resident" / "cublaslt_matmul.nim")

    test "gen-script --cuda-graphs embute só o cuda_graphs Nim puro, sem .cu, com SHA-256":
      let scriptOut = tmpRoot / "cuda_graphs_runner.py"
      let r = runCli(["gen-script", "--cuda-graphs", "--arch", "auto",
                      "--args", "--out metrics_cuda_graphs.json",
                      "--out", scriptOut])
      check r.code == 0
      check fileExists(scriptOut)
      let txt = readFile(scriptOut)
      check txt.contains("cuda_graphs.nim")
      check txt.contains("metrics_cuda_graphs.json")
      check txt.contains("CU_FILE = \"\"")
      check not txt.contains("gpu_resident_kernels.cu")
      check not txt.contains("cublaslt_matmul.nim")
      check not txt.contains("nvidia_probe.nim")
      var bundleJsonLine = ""
      for line in txt.splitLines():
        if line.startsWith("BUNDLE_FILES = "):
          bundleJsonLine = line["BUNDLE_FILES = ".len .. ^1]
          break
      check bundleJsonLine.len > 0
      let entries = parseJson(bundleJsonLine)
      check entries.len == 1
      let entry = entries[0]
      check entry["path"].getStr() == "cuda_graphs.nim"
      let decoded = decode(entry["b64"].getStr())
      check sha256HexTest(decoded) == entry["sha256"].getStr().toLowerAscii()
      check decoded == readFile("resident" / "cuda_graphs.nim")

    test "gen-script --nccl embute só o nccl_allreduce Nim puro, sem .cu, com SHA-256":
      let scriptOut = tmpRoot / "nccl_runner.py"
      let r = runCli(["gen-script", "--nccl", "--arch", "auto",
                      "--args", "--out metrics_nccl.json",
                      "--out", scriptOut])
      check r.code == 0
      check fileExists(scriptOut)
      let txt = readFile(scriptOut)
      check txt.contains("nccl_allreduce.nim")
      check txt.contains("metrics_nccl.json")
      check txt.contains("CU_FILE = \"\"")
      check not txt.contains("gpu_resident_kernels.cu")
      check not txt.contains("cuda_graphs.nim")
      check not txt.contains("cublaslt_matmul.nim")
      var bundleJsonLine = ""
      for line in txt.splitLines():
        if line.startsWith("BUNDLE_FILES = "):
          bundleJsonLine = line["BUNDLE_FILES = ".len .. ^1]
          break
      check bundleJsonLine.len > 0
      let entries = parseJson(bundleJsonLine)
      check entries.len == 1
      let entry = entries[0]
      check entry["path"].getStr() == "nccl_allreduce.nim"
      let decoded = decode(entry["b64"].getStr())
      check sha256HexTest(decoded) == entry["sha256"].getStr().toLowerAscii()
      check decoded == readFile("resident" / "nccl_allreduce.nim")

    test "gen-script --ternary-scale embute treinador com defines de escala e args padrão":
      let scriptOut = tmpRoot / "ternary_scale_runner.py"
      let r = runCli(["gen-script", "--ternary-scale", "--arch", "auto",
                      "--out", scriptOut])
      check r.code == 0
      check fileExists(scriptOut)
      let txt = readFile(scriptOut)
      check txt.contains("ternary_train_runner.nim")
      check txt.contains("ternary_train_kernels.cu")
      check txt.contains("-DT_IN=1024")
      check txt.contains("-DT_H1=4096")
      check txt.contains("-DT_H2=4096")
      check txt.contains("-DT_OUT=64")
      check txt.contains("-d:TIn=1024")
      check txt.contains("-d:TH1=4096")
      check txt.contains("--variant b --steps 100 --scale")
      check txt.contains("metrics_ternary_scale.json")
      check not txt.contains("cuda_graphs.nim")
      check not txt.contains("cublaslt_matmul.nim")
      var bundleJsonLine = ""
      for line in txt.splitLines():
        if line.startsWith("BUNDLE_FILES = "):
          bundleJsonLine = line["BUNDLE_FILES = ".len .. ^1]
          break
      check bundleJsonLine.len > 0
      let entries = parseJson(bundleJsonLine)
      check entries.len == 2
      for entry in entries:
        let decoded = decode(entry["b64"].getStr())
        check sha256HexTest(decoded) == entry["sha256"].getStr().toLowerAscii()
        check decoded == readFile("resident" / entry["path"].getStr())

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
