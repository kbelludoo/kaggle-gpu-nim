## Mini IA especialista somente do kaggle-gpu-nim: nao conversa,
## so ajusta o intervalo de polling do wait e o timeout HTTP a
## partir de tempo decorrido, falhas de poll, mudanca recente de
## status e tamanho da saida. Pesos ternarios -1/0/+1 (1,58 bit),
## empacotados 5 por byte, sempre dentro de limite com numero.
import std/math
when not defined(js):
  import std/[os, strutils, times]

const Entradas = 4
const Saidas = 2

type
  MedidasKaggle* = object
    tempoDecorridoSec*: int
    falhasPoll*: int
    statusMudouRecente*: bool
    tamanhoSaidaMb*: float
  AjusteKaggle* = object
    intervaloPollSec*: int  ## 5..60 (clamp)
    timeoutHttpSec*: int    ## 15..120 (clamp)
  MiniIaKaggle* = object
    pesos*: array[Saidas, array[Entradas, int]]
    logPath*: string  ## "" = sem log; carregar* usa mini_ia.log

proc novaMiniIaKaggle*(): MiniIaKaggle =
  ## Linha 0 = intervalo, linha 1 = timeout.
  ## Colunas: tempo, falhas, status mudou, tamanho da saida.
  result.pesos = [[1, 1, -1, 1],
                  [0, 1, 0, 1]]

proc normalizar(m: MedidasKaggle): array[Entradas, float] =
  result[0] = clamp(m.tempoDecorridoSec.float / 1_800.0, 0.0, 1.0)
  result[1] = clamp(m.falhasPoll.float / 5.0, 0.0, 1.0)
  result[2] = if m.statusMudouRecente: 1.0 else: 0.0
  result[3] = clamp(m.tamanhoSaidaMb / 100.0, 0.0, 1.0)

proc pontuar(ia: MiniIaKaggle, saida: int,
             x: array[Entradas, float]): float =
  for i in 0 ..< Entradas:
    case ia.pesos[saida][i]
    of 1: result += x[i]
    of -1: result -= x[i]
    else: discard

proc ajustar*(ia: MiniIaKaggle, m: MedidasKaggle,
              baseIntervaloSec = 10, baseTimeoutSec = 30): AjusteKaggle =
  ## Sem dados devolve exatamente as bases do programa.
  let x = normalizar(m)
  result.intervaloPollSec = clamp(
    baseIntervaloSec + int(round(pontuar(ia, 0, x) * 10.0)), 5, 60)
  result.timeoutHttpSec = clamp(
    baseTimeoutSec + int(round(pontuar(ia, 1, x) * 30.0)), 15, 120)

proc registrarLog*(ia: MiniIaKaggle, m: MedidasKaggle, saida: int, funcionou: bool)

proc aprender*(ia: var MiniIaKaggle, m: MedidasKaggle, saida: int,
               funcionou: bool) =
  if saida < 0 or saida >= Saidas: return
  let x = normalizar(m)
  let passo = if funcionou: 1 else: -1
  for i in 0 ..< Entradas:
    if x[i] >= 0.5:
      ia.pesos[saida][i] = clamp(ia.pesos[saida][i] + passo, -1, 1)
  ia.registrarLog(m, saida, funcionou)

proc empacotarTernario*(pesos: openArray[int]): seq[byte] =
  var i = 0
  while i < pesos.len:
    var valor = 0
    var potencia = 1
    for j in 0 ..< 5:
      if i + j < pesos.len:
        valor += (clamp(pesos[i + j], -1, 1) + 1) * potencia
      potencia *= 3
    result.add(byte(valor))
    i += 5

proc desempacotarTernario*(bytes: openArray[byte],
                           quantidade: int): seq[int] =
  for b in bytes:
    var valor = int(b)
    for _ in 0 ..< 5:
      if result.len >= quantidade: return
      result.add(valor mod 3 - 1)
      valor = valor div 3

proc pesosEmpacotados*(ia: MiniIaKaggle): seq[byte] =
  var todos: seq[int]
  for s in 0 ..< Saidas:
    for i in 0 ..< Entradas: todos.add(ia.pesos[s][i])
  empacotarTernario(todos)

## --- Log persistente ---
## Ao aprender, anexa uma linha legivel em mini_ia.log (caminho
## em logPath) para IA ou programador ler depois; ao carregar,
## retoma os pesos da ultima linha valida, entao reiniciar nao
## perde o que ela coletou. Formato da linha:
## ts=<epoch> entradas=<csv normalizado> ajuste=<saida>
## resultado=bom|ruim pesos=<hex ternario empacotado>
## Sem segredo: so medidas normalizadas do proprio programa.
const LogPadrao* = "mini_ia.log"

when defined(js):
  proc registrarLog*(ia: MiniIaKaggle, m: MedidasKaggle, saida: int,
                     funcionou: bool) = discard
  proc carregarMiniIaKaggle*(logPath = LogPadrao): MiniIaKaggle =
    novaMiniIaKaggle()
else:
  proc pesosHex(ia: MiniIaKaggle): string =
    for b in ia.pesosEmpacotados():
      result.add(toHex(int(b), 2).toLowerAscii())

  proc registrarLog*(ia: MiniIaKaggle, m: MedidasKaggle, saida: int,
                     funcionou: bool) =
    if ia.logPath.len == 0: return
    var csv: seq[string]
    for v in normalizar(m):
      csv.add(formatFloat(v, ffDecimal, 3))
    let linha = "ts=" & $int(epochTime()) &
      " entradas=" & csv.join(",") &
      " ajuste=" & $saida &
      " resultado=" & (if funcionou: "bom" else: "ruim") &
      " pesos=" & ia.pesosHex() & "\n"
    try:
      let f = open(ia.logPath, fmAppend)
      f.write(linha)
      f.close()
    except CatchableError:
      discard  # log nunca derruba o programa

  proc carregarMiniIaKaggle*(logPath = LogPadrao): MiniIaKaggle =
    ## Ausente ou corrompido = pesos iniciais, sem crash.
    result = novaMiniIaKaggle()
    result.logPath = logPath
    if not fileExists(logPath): return
    try:
      for linha in lines(logPath):
        let i = linha.rfind(" pesos=")
        if i < 0: continue
        let hex = linha[i + 7 .. ^1].strip()
        if hex.len != ((Saidas * Entradas + 4) div 5) * 2: continue
        var bytes: seq[byte]
        var ok = true
        for j in countup(0, hex.len - 2, 2):
          try:
            bytes.add(byte(parseHexInt(hex[j .. j + 1])))
          except ValueError:
            ok = false
            break
        if not ok: continue
        let pesos = desempacotarTernario(bytes, Saidas * Entradas)
        if pesos.len != Saidas * Entradas: continue
        var k = 0
        for s in 0 ..< Saidas:
          for e in 0 ..< Entradas:
            result.pesos[s][e] = pesos[k]
            inc k
    except CatchableError:
      discard
