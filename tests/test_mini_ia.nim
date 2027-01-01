import std/[unittest, os, strutils, json, tempfiles]
import ../src/[mini_ia, poll_observer]

suite "mini IA kaggle-gpu":
  test "empacotamento ternario sem erro":
    let bytes = novaMiniIaKaggle().pesosEmpacotados()
    check bytes.len == 2  # 8 pesos, 5 por byte
    check desempacotarTernario(bytes, 8) == @[1, 1, -1, 1, 0, 1, 0, 1]
  test "sem dados mantem padrao 10s/30s":
    let a = novaMiniIaKaggle().ajustar(MedidasKaggle())
    check a.intervaloPollSec == 10
    check a.timeoutHttpSec == 30
  test "espera longa espaça o polling, no limite":
    let a = novaMiniIaKaggle().ajustar(MedidasKaggle(
      tempoDecorridoSec: 3_600, falhasPoll: 9, tamanhoSaidaMb: 500.0))
    check a.intervaloPollSec > 10
    check a.intervaloPollSec <= 60
    check a.timeoutHttpSec <= 120
  test "status mudando aperta o polling":
    let a = novaMiniIaKaggle().ajustar(MedidasKaggle(
      statusMudouRecente: true))
    check a.intervaloPollSec < 10
    check a.intervaloPollSec >= 5
  test "aprendizado muda a saida":
    var ia = novaMiniIaKaggle()
    let m = MedidasKaggle(tempoDecorridoSec: 1_800, falhasPoll: 5)
    let antes = ia.ajustar(m).intervaloPollSec
    ia.aprender(m, saida = 0, funcionou = false)
    ia.aprender(m, saida = 0, funcionou = false)
    check ia.ajustar(m).intervaloPollSec != antes
  test "log persistente: aprender grava e carregar retoma":
    let log = getTempDir() / "mini_ia_log_test_kaggle-gpu-nim.log"
    removeFile(log)
    var ia = carregarMiniIaKaggle(log)  # ausente = iniciais, sem crash
    check ia.pesos == novaMiniIaKaggle().pesos
    let m = MedidasKaggle(tempoDecorridoSec: 1_800, falhasPoll: 5)
    ia.aprender(m, saida = 0, funcionou = false)
    ia.aprender(m, saida = 0, funcionou = false)
    let conteudo = readFile(log)
    check conteudo.contains("ts=")
    check conteudo.contains("entradas=")
    check conteudo.contains("ajuste=0")
    check conteudo.contains("resultado=ruim")
    check conteudo.contains("pesos=")
    let retomada = carregarMiniIaKaggle(log)
    check retomada.pesos == ia.pesos
    check retomada.ajustar(m).intervaloPollSec == ia.ajustar(m).intervaloPollSec
    writeFile(log, conteudo & "linha corrompida pesos=zz\n")
    check carregarMiniIaKaggle(log).pesos == ia.pesos
    removeFile(log)
  test "API legada aceita rotulo fornecido explicitamente":
    let log = getTempDir() / "mini_ia_loop_kaggle.log"
    removeFile(log)
    var ia = carregarMiniIaKaggle(log)
    let m = MedidasKaggle(tempoDecorridoSec: 600, falhasPoll: 0)
    discard ia.ajustar(m)
    ia.aprender(m, saida = 0, funcionou = true)  # rotulo explicito, nao inferido
    check readFile(log).contains("resultado=bom")
    check carregarMiniIaKaggle(log).pesos == ia.pesos
    removeFile(log)

  test "observador preserva log cheio e falha de escrita":
    let work = createTempDir("kaggle_obs_", "")
    defer: removeDir(work)
    let path = work / "obs.jsonl"
    writeFile(path, repeat('x', 16 * 1024 * 1024))
    observePoll(MedidasKaggle(), queued, 200, 1, -1, 10, 10, 0, false, path)
    check getFileSize(path) == 16 * 1024 * 1024
    observePoll(MedidasKaggle(), requestError, 0, 1, -1, 10, 10, 0, false, work)
    check dirExists(work)
    let other = work / "fresh.jsonl"
    observePoll(MedidasKaggle(), requestError, 0, 1, -1, 10, 10, 0, false, other)
    let row = parseJson(readFile(other))
    check row["http_code"].kind == JNull
    check row["reward"].kind == JNull
    when not defined(windows):
      let link = work / "link.jsonl"
      createSymlink(other, link)
      let before = readFile(other)
      observePoll(MedidasKaggle(), running, 200, 1, 10, 10, 5, 0, false, link)
      check readFile(other) == before
