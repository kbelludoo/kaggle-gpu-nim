## tft_common — formato binário do dataset TFT (TFTB), métricas da
## régua da julgadora e exportação de pesos ternários (TFTW).
## Nim puro, compartilhado por tft_pack.nim (host) e
## tft_runner.nim (host local e Kaggle).
##
## TFTB v2 (little-endian, compacto porque a fonte do kernel no
## Kaggle tem teto de 1 MB):
##   magic "TFTB", u32 versao=2, u32 D (vocabulário com padding
##   múltiplo de 16), u32 H, u32 nTreino, u32 nValidacao, u32 nTeste
##   (contagens em partidas), u32 vocabCount (<= D),
##   vocabulário: vocabCount x (u16 len + bytes),
##   tabuleiros na ordem treino, validação, teste; cada partida tem
##   8 tabuleiros; cada tabuleiro: u8 placement, u8 nivel,
##   u8 somaEstrelas, u8 totalItens, u8 nnz, e nnz entradas com idx
##   crescente: varint LEB128 de (delta<<1 | temValor), onde delta é
##   a distância para o idx anterior (primeiro: idx+1) e temValor=0
##   significa valorQuantizado=16 (valor 1.0); temValor=1 é seguido
##   de i8 valorQuantizado = round(valor*16) clamp.
## O arquivo .tftbin.lz é o TFTB comprimido com o LZ77 daqui
## (magic "TFTLZ1" + u32 tamanho original + tokens), para caber no
## bundle do Kaggle; o SHA-256 do manifesto é o do TFTB descomprimido.
## Campos que vazam resultado nunca entram (ver tft_extrator.nim).

import std/[algorithm, json, math, os, strformat, strutils]

const
  TftbMagic* = "TFTB"
  TftbVersion* = 2'u32
  TftlzMagic* = "TFTLZ1"
  ValorEscala* = 16.0  ## valor float -> int8: round(v * 16)
  Escala1* = 0.12'f32  ## escala fixa da camada 1 (declarada)
  Escala2* = 0.04'f32  ## escala fixa da camada de saída (declarada)
  Top4Peso* = 0.25'f32 ## peso do termo top4 na loss (declarado)

type
  Board* = object
    placement*: int
    nivel*: int
    somaEstrelas*: int
    totalItens*: int
    idx*: seq[int]
    valQ*: seq[int8]  ## round(valor*16), clamp [-127,127]

  TftDataset* = object
    d*: int          ## dimensão com padding (múltiplo de 16)
    h*: int
    vocab*: seq[string]
    treino*: seq[array[8, Board]]
    validacao*: seq[array[8, Board]]
    teste*: seq[array[8, Board]]

  Metricas* = object
    pares*: float64       ## acerto nos pares do mesmo lobby
    paresMesmoNivel*: float64
    nParesMesmoNivel*: int
    aucTop4*: float64
    maeColocacao*: float64

proc failTft*(msg: string) {.noreturn.} =
  stderr.writeLine("[tft] erro: " & msg)
  quit(1)

# ---------- SHA-256 puro Nim (FIPS 180-4, mesmo de src/kaggle_gpu.nim) ----------
proc rotr32(x: uint32, n: uint32): uint32 {.inline.} =
  (x shr n) or (x shl (32'u32 - n))

proc sha256Hex*(data: string): string =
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

# ---------- escrita/leitura TFTB ----------
proc addU16(s: var string, v: int) =
  s.add char(v and 0xFF)
  s.add char((v shr 8) and 0xFF)

proc addU32(s: var string, v: int) =
  for i in 0 .. 3:
    s.add char((v shr (i * 8)) and 0xFF)

proc serializeDataset*(ds: TftDataset): string =
  result = TftbMagic
  result.addU32(TftbVersion.int)
  result.addU32(ds.d)
  result.addU32(ds.h)
  result.addU32(ds.treino.len)
  result.addU32(ds.validacao.len)
  result.addU32(ds.teste.len)
  result.addU32(ds.vocab.len)
  for nome in ds.vocab:
    if nome.len > 65535: failTft("nome de característica longo demais")
    result.addU16(nome.len)
    result.add nome
  for grupo in [ds.treino, ds.validacao, ds.teste]:
    for lobby in grupo:
      for b in lobby:
        if b.somaEstrelas > 255 or b.totalItens > 255 or b.idx.len > 255:
          failTft("tabuleiro fora do alcance do formato compacto")
        result.add char(b.placement)
        result.add char(b.nivel)
        result.add char(b.somaEstrelas)
        result.add char(b.totalItens)
        result.add char(b.idx.len)
        var prev = -1
        for k in 0 ..< b.idx.len:
          let delta = b.idx[k] - prev
          if delta <= 0:
            failTft("idx de característica não crescente no tabuleiro")
          prev = b.idx[k]
          let temValor = if b.valQ[k] == 16'i8: 0 else: 1
          var v = (delta shl 1) or temValor
          while true:
            let byte = v and 0x7F
            v = v shr 7
            if v == 0:
              result.add char(byte)
              break
            result.add char(byte or 0x80)
          if temValor == 1:
            result.add char(b.valQ[k].int and 0xFF)

type Leitor = object
  data: string
  pos: int

proc lerBytes(r: var Leitor, n: int): string =
  if r.pos + n > r.data.len: failTft("dataset truncado")
  result = r.data[r.pos ..< r.pos + n]
  r.pos += n

proc lerU8(r: var Leitor): int =
  if r.pos >= r.data.len: failTft("dataset truncado")
  result = r.data[r.pos].int
  inc r.pos

proc lerI8(r: var Leitor): int8 =
  let v = r.lerU8()
  if v >= 128: int8(v - 256) else: int8(v)

proc lerU16(r: var Leitor): int =
  r.lerU8() or (r.lerU8() shl 8)

proc lerU32(r: var Leitor): int =
  r.lerU16() or (r.lerU16() shl 16)

proc parseDataset*(data: string): TftDataset =
  var r = Leitor(data: data, pos: 0)
  if r.lerBytes(4) != TftbMagic: failTft("magic TFTB ausente")
  let versao = r.lerU32()
  if versao != TftbVersion.int:
    failTft(&"versão TFTB não suportada: {versao}")
  result.d = r.lerU32()
  result.h = r.lerU32()
  let nTreino = r.lerU32()
  let nVal = r.lerU32()
  let nTeste = r.lerU32()
  let vocabCount = r.lerU32()
  if result.d <= 0 or result.d mod 16 != 0 or result.d > 4096:
    failTft(&"D inválido no dataset: {result.d}")
  if result.h <= 0 or result.h mod 16 != 0 or result.h > 4096:
    failTft(&"H inválido no dataset: {result.h}")
  if vocabCount > result.d:
    failTft("vocabulário maior que D")
  for _ in 0 ..< vocabCount:
    let n = r.lerU16()
    result.vocab.add r.lerBytes(n)
  proc lerGrupo(r: var Leitor, nPartidas, d: int): seq[array[8, Board]] =
    for _ in 0 ..< nPartidas:
      var lobby: array[8, Board]
      for b in 0 .. 7:
        var board: Board
        board.placement = r.lerU8()
        board.nivel = r.lerU8()
        board.somaEstrelas = r.lerU8()
        board.totalItens = r.lerU8()
        let nnz = r.lerU8()
        if board.placement < 1 or board.placement > 8:
          failTft(&"placement inválido: {board.placement}")
        var prev = -1
        for _ in 0 ..< nnz:
          var v = 0
          var shift = 0
          while true:
            let byte = r.lerU8()
            v = v or ((byte and 0x7F) shl shift)
            shift += 7
            if (byte and 0x80) == 0: break
            if shift > 28: failTft("varint longo demais no dataset")
          let delta = v shr 1
          if delta <= 0: failTft("delta de característica inválido")
          let idx = prev + delta
          prev = idx
          if idx >= d: failTft(&"índice de característica fora de D: {idx}")
          board.idx.add idx
          board.valQ.add(if (v and 1) == 1: r.lerI8() else: 16'i8)
        lobby[b] = board
      result.add lobby
  result.treino = r.lerGrupo(nTreino, result.d)
  result.validacao = r.lerGrupo(nVal, result.d)
  result.teste = r.lerGrupo(nTeste, result.d)
  if r.pos != data.len:
    failTft(&"dataset com {data.len - r.pos} bytes sobrando")

# ---------- LZ77 simples (tokens literal/match) ----------
# Token: tag < 128 -> corrida literal de tag+1 bytes.
#        tag >= 128 -> match de comprimento tag-128+3 (3..130),
#        seguido de u16 LE (offset-1), janela de 65535 bytes.
proc comprimirLz*(data: string): string =
  result = TftlzMagic
  result.addU32(data.len)
  let n = data.len
  var head = newSeq[int](1 shl 15)
  for i in 0 ..< head.len: head[i] = -1
  var prev = newSeq[int](n)
  proc hash3(data: string, pos: int): int {.inline.} =
    let v = (data[pos].int shl 16) xor (data[pos + 1].int shl 8) xor
            data[pos + 2].int
    (v * 2654435761) shr 17 and 0x7FFF
  var litStart = 0
  var pos = 0
  proc emitirLiterais(result: var string, data: string,
                      inicio, fim: int) =
    var i = inicio
    while i < fim:
      let corrida = min(fim - i, 128)
      result.add char(corrida - 1)
      result.add data[i ..< i + corrida]
      i += corrida
  while pos < n:
    var melhorLen = 0
    var melhorOff = 0
    if pos + 3 <= n:
      var cand = head[hash3(data, pos)]
      var tentativas = 0
      while cand >= 0 and pos - cand <= 65535 and tentativas < 32:
        var l = 0
        let maxL = min(130, n - pos)
        while l < maxL and data[cand + l] == data[pos + l]:
          inc l
        if l > melhorLen:
          melhorLen = l
          melhorOff = pos - cand
          if l >= 130: break
        cand = prev[cand]
        inc tentativas
    if melhorLen >= 4:
      emitirLiterais(result, data, litStart, pos)
      result.add char(128 + melhorLen - 3)
      result.addU16(melhorOff - 1)
      # Indexa as posições cobertas pelo match (amostragem simples:
      # todas, o dataset é de poucos MB).
      let fimMatch = pos + melhorLen
      while pos < fimMatch:
        if pos + 3 <= n:
          let h = hash3(data, pos)
          prev[pos] = head[h]
          head[h] = pos
        inc pos
      litStart = pos
    else:
      if pos + 3 <= n:
        let h = hash3(data, pos)
        prev[pos] = head[h]
        head[h] = pos
      inc pos
  emitirLiterais(result, data, litStart, n)

proc descomprimirLz*(data: string): string =
  if data.len < TftlzMagic.len + 4 or
     data[0 ..< TftlzMagic.len] != TftlzMagic:
    failTft("magic TFTLZ1 ausente")
  var r = Leitor(data: data, pos: TftlzMagic.len)
  let rawLen = r.lerU32()
  result = newStringOfCap(rawLen)
  while r.pos < data.len:
    let tag = r.lerU8()
    if tag < 128:
      result.add r.lerBytes(tag + 1)
    else:
      let comprimento = tag - 128 + 3
      let offset = r.lerU16() + 1
      if offset > result.len:
        failTft("offset LZ fora da janela")
      var inicio = result.len - offset
      for _ in 0 ..< comprimento:
        result.add result[inicio]
        inc inicio
  if result.len != rawLen:
    failTft(&"LZ descomprimiu {result.len} bytes, esperado {rawLen}")

proc loadDataset*(path: string): tuple[ds: TftDataset, sha256: string,
                                        bytes: int, fileBytes: int] =
  ## Aceita TFTB puro ou TFTLZ1; o SHA-256 é sempre o do TFTB
  ## descomprimido (o mesmo do manifesto do tft_pack).
  if not fileExists(path):
    failTft(&"dataset não encontrado: {path}")
  let fileData = readFile(path)
  let data =
    if fileData.len >= TftlzMagic.len and
       fileData[0 ..< TftlzMagic.len] == TftlzMagic:
      descomprimirLz(fileData)
    else:
      fileData
  (parseDataset(data), sha256Hex(data), data.len, fileData.len)

# ---------- régua da julgadora (mesma do treinar.nim) ----------
proc baselineForca*(b: Board): float64 =
  ## Regra simples: estrelas + 0,5*itens + nível.
  b.somaEstrelas.float64 + 0.5 * b.totalItens.float64 + b.nivel.float64

proc avaliar*(forcas: seq[array[8, float64]],
              lobbies: seq[array[8, Board]]): Metricas =
  var acertos, pares = 0.0
  var acertosNivel, paresNivel = 0.0
  var erroColocacao = 0.0
  var nBoards = 0
  var positivos, negativos: seq[float64] = @[]
  for li, lobby in lobbies:
    var ordem = @[0, 1, 2, 3, 4, 5, 6, 7]
    ordem.sort(proc(a, b: int): int = cmp(forcas[li][b], forcas[li][a]))
    var prevista: array[8, int]
    for pos, b in ordem: prevista[b] = pos + 1
    for b in 0 .. 7:
      erroColocacao += abs(prevista[b] - lobby[b].placement).float64
      inc nBoards
      if lobby[b].placement <= 4: positivos.add forcas[li][b]
      else: negativos.add forcas[li][b]
    for a in 0 .. 7:
      for b in 0 .. 7:
        if lobby[a].placement < lobby[b].placement:
          pares += 1.0
          let acerto =
            if forcas[li][a] > forcas[li][b]: 1.0
            elif forcas[li][a] == forcas[li][b]: 0.5
            else: 0.0
          acertos += acerto
          if lobby[a].nivel == lobby[b].nivel:
            paresNivel += 1.0
            acertosNivel += acerto
  result.pares = if pares > 0: acertos / pares else: 0.0
  result.paresMesmoNivel =
    if paresNivel > 0: acertosNivel / paresNivel else: 0.0
  result.nParesMesmoNivel = paresNivel.int
  result.maeColocacao =
    if nBoards > 0: erroColocacao / nBoards.float64 else: 0.0
  var vitorias = 0.0
  for p in positivos:
    for n in negativos:
      if p > n: vitorias += 1.0
      elif p == n: vitorias += 0.5
  result.aucTop4 =
    if positivos.len > 0 and negativos.len > 0:
      vitorias / (positivos.len * negativos.len).float64
    else: 0.0

proc forcasBaseline*(lobbies: seq[array[8, Board]]):
    seq[array[8, float64]] =
  for lobby in lobbies:
    var f: array[8, float64]
    for b in 0 .. 7: f[b] = baselineForca(lobby[b])
    result.add f

# ---------- pesos ternários I2_S ----------
proc decodeTrit*(word: uint32, lane: int): int {.inline.} =
  let c = (word shr (lane * 2)) and 3'u32
  if c == 1'u32: 1 elif c == 2'u32: -1 else: 0

proc encodeTrit*(t: int): uint32 {.inline.} =
  if t > 0: 1'u32 elif t < 0: 2'u32 else: 0'u32

proc tritAt*(words: openArray[uint32], flatIdx: int): int {.inline.} =
  decodeTrit(words[flatIdx shr 4], flatIdx and 15)

proc forcaCpu*(ds: TftDataset, w1, w2: openArray[uint32],
               b1: openArray[float32], b2: float32,
               board: Board): float64 =
  ## Forward CPU esparso com os mesmos trits/escalas do kernel CUDA:
  ## pre1 = b1 + Escala1 * soma(trit * valor), a1 = tanh(pre1),
  ## forca = b2 + Escala2 * soma(trit2 * a1).
  var soma2 = 0.0
  for h in 0 ..< ds.h:
    var dot = 0.0
    let base = h * ds.d
    for k in 0 ..< board.idx.len:
      let t = tritAt(w1, base + board.idx[k])
      if t != 0:
        dot += t.float64 * (board.valQ[k].float64 / ValorEscala)
    let a1 = tanh(b1[h].float64 + Escala1.float64 * dot)
    let t2 = tritAt(w2, h)
    if t2 != 0:
      soma2 += t2.float64 * a1
  b2.float64 + Escala2.float64 * soma2

proc forcasCpu*(ds: TftDataset, w1, w2: openArray[uint32],
                b1: openArray[float32], b2: float32,
                lobbies: seq[array[8, Board]]): seq[array[8, float64]] =
  for lobby in lobbies:
    var f: array[8, float64]
    for b in 0 .. 7:
      f[b] = forcaCpu(ds, w1, w2, b1, b2, lobby[b])
    result.add f

proc empacotarTrits*(w1, w2: openArray[uint32], n1, n2: int): string =
  ## 5 trits por byte (3^5 = 243 < 256), trit+1 em base 3.
  let total = n1 + n2
  result = newString((total + 4) div 5)
  for grupo in 0 ..< result.len:
    var byte = 0
    var potencia = 1
    for k in 0 ..< 5:
      let idx = grupo * 5 + k
      let trit =
        if idx < n1: tritAt(w1, idx)
        elif idx < total: tritAt(w2, idx - n1)
        else: 0
      byte += (trit + 1) * potencia
      potencia *= 3
    result[grupo] = char(byte)

proc salvarPesos*(path: string, ds: TftDataset,
                  w1, w2: openArray[uint32],
                  b1: openArray[float32], b2: float32): int =
  ## TFTW: linha JSON (formato, dimensões, escalas, bias, vocabulário)
  ## + trits empacotados 5/byte. Retorna tamanho do arquivo em bytes.
  var b1Json = newJArray()
  for v in b1: b1Json.add %v.float64
  var vocabJson = newJArray()
  for nome in ds.vocab: vocabJson.add %nome
  let cabecalho = %*{
    "formato": "julgadora-ternaria-tft-kaggle-v1",
    "entrada": ds.d, "oculto": ds.h,
    "escala1": Escala1.float64, "escala2": Escala2.float64,
    "valor_escala": ValorEscala,
    "b1": b1Json, "b2": b2.float64,
    "vocabulario": vocabJson}
  let conteudo = $cabecalho & "\n" &
    empacotarTrits(w1, w2, ds.h * ds.d, ds.h)
  writeFile(path, conteudo)
  conteudo.len

# ---------- regra de atualização variante B (espelho do kernel) ----------
proc atualizarAcumuladorB*(acc: int, gNorm: float64, stage: int,
                           step: int, thB: int,
                           trit: int): tuple[acc, trit: int] =
  ## Variante B do treinador residente: acumulador int4, ganho por
  ## estágio (2 / 1 / 0,5), teto de voto (3 / 2 / 2), decaimento de 1
  ## a cada 4 passos, vira o trit ao cruzar o limiar thB.
  let ganho = if stage == 0: 2.0 elif stage == 1: 1.0 else: 0.5
  let teto = if stage == 0: 3 else: 2
  var gInt = int(round(gNorm * ganho))
  if gInt > teto: gInt = teto
  if gInt < -teto: gInt = -teto
  var a = acc
  var t = trit
  if (step and 3) == 0:
    if a > 0: dec a
    elif a < 0: inc a
  a -= gInt
  if a >= thB and t < 1:
    inc t
    a -= thB
  elif a <= -thB and t > -1:
    dec t
    a += thB
  if a > 7: a = 7
  if a < -7: a = -7
  (a, t)

proc limiarB*(penalty: float64): int =
  ## thB = clamp(round(6 * penalty), 1, 7), igual ao residente.
  min(7, max(1, int(round(6.0 * penalty))))

proc atualizarAcumuladorA*(acc: int, gNorm: float64, stage: int,
                           thA: int,
                           trit: int): tuple[acc, trit: int] =
  ## Variante A do treinador residente: acumulador int8, ganho por
  ## estágio (10 / 5 / 2), teto de voto 32, decaimento 31/32 por
  ## passo, vira o trit ao cruzar o limiar thA.
  let ganho = if stage == 0: 10 elif stage == 1: 5 else: 2
  var gInt = int(round(gNorm * ganho.float64))
  if gInt > 32: gInt = 32
  if gInt < -32: gInt = -32
  var a = (acc * 31) div 32 - gInt
  var t = trit
  if a >= thA and t < 1:
    inc t
    a -= thA
  elif a <= -thA and t > -1:
    dec t
    a += thA
  if a > 127: a = 127
  if a < -127: a = -127
  (a, t)

proc limiarA*(penalty: float64): int =
  ## thA = clamp(round(56 * penalty), 1, 112), igual ao residente.
  min(112, max(1, int(round(56.0 * penalty))))
