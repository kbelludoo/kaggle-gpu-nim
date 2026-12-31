## tft_pack — empacota partidas TFT reais no dataset binário TFTB
## para o treino ternário na T4 (--resident-tft).
##
## Reaproveita o extrator do pipeline existente (cópia vendorizada em
## tft_extrator.nim): unidade por estrela, itens, sinergias com tier,
## nível; campos que vazam resultado ficam fora. Split 80/20 por
## partida (semente 42, mesmo conjunto de teste do treinar.nim),
## vocabulário só do treino (treino+validação), validação de 15% do
## treino (semente 999 sobre partidas ordenadas por match_id).
##
## Uso:
##   nim c -d:release --mm:orc -o:build/tft_pack resident/tft_pack.nim
##   ./build/tft_pack --dataset <pasta/partidas> \
##       --out resident/tft_dataset.tftbin
##
## Gera o .tftbin (fora do git) e o manifesto JSON ao lado
## (<out>.manifest.json) com contagens e SHA-256.

import std/[algorithm, json, math, os, sets, strformat, strutils, tables]
import tft_extrator
import tft_common

type Rng = object
  estado: uint64

proc proximo(r: var Rng): uint64 =
  r.estado = r.estado xor (r.estado shl 13)
  r.estado = r.estado xor (r.estado shr 7)
  r.estado = r.estado xor (r.estado shl 17)
  r.estado

proc uniforme(r: var Rng): float64 =
  (r.proximo() shr 11).float64 / 9007199254740992.0

proc embaralhar[T](r: var Rng, s: var seq[T]) =
  for i in countdown(s.len - 1, 1):
    let j = int(r.uniforme() * (i + 1).float64)
    swap(s[i], s[j])

when isMainModule:
  var dirDataset = ""
  var outPath = "resident/tft_dataset.tftbin"
  var oculto = 512
  var i = 1
  while i <= paramCount():
    case paramStr(i)
    of "--dataset": inc i; dirDataset = paramStr(i)
    of "--out": inc i; outPath = paramStr(i)
    of "--oculto": inc i; oculto = parseInt(paramStr(i))
    else:
      stderr.writeLine("Uso: tft_pack --dataset DIR [--out arquivo.tftbin] " &
                       "[--oculto 512]")
      quit(1)
    inc i
  if dirDataset.len == 0:
    stderr.writeLine("erro: informe --dataset <pasta de partidas>")
    quit(1)
  if oculto <= 0 or oculto mod 16 != 0:
    stderr.writeLine("erro: --oculto deve ser múltiplo positivo de 16")
    quit(1)

  let (tabuleiros, partidas, puladas) = extrair(dirDataset)
  echo &"[tft_pack] partidas ranked: {partidas} (puladas: {puladas}), " &
       &"tabuleiros: {tabuleiros.len}"
  if partidas < 20:
    stderr.writeLine("erro: dataset pequeno demais para split 80/20")
    quit(2)

  # Split 80/20 por partida, semente fixa (igual ao treinar.nim).
  var ids: seq[string] = @[]
  var vistos = initHashSet[string]()
  for t in tabuleiros:
    if t.matchId notin vistos:
      vistos.incl t.matchId
      ids.add t.matchId
  ids.sort()
  var rngSplit = Rng(estado: 42)
  rngSplit.embaralhar(ids)
  let nTeste = max(1, ids.len div 5)
  let idsTeste = ids[0 ..< nTeste].toHashSet()
  var treinoBruto, testeBruto: seq[Tabuleiro] = @[]
  for t in tabuleiros:
    if t.matchId in idsTeste: testeBruto.add t
    else: treinoBruto.add t

  # Vocabulário só do treino (treino+validação), ordenado.
  var nomesSet = initHashSet[string]()
  for t in treinoBruto:
    for nome in t.nomes: nomesSet.incl nome
  var nomes: seq[string] = @[]
  for nome in nomesSet: nomes.add nome
  nomes.sort()
  var vocab = initTable[string, int]()
  for idx, nome in nomes: vocab[nome] = idx
  let d = ((nomes.len + 15) div 16) * 16

  var duplicadas = 0
  proc codificar(bruto: seq[Tabuleiro]): seq[array[8, Board]] =
    var porPartida = initTable[string, seq[Board]]()
    for t in bruto:
      var b = Board(placement: t.placement, nivel: t.nivel,
                    somaEstrelas: t.somaEstrelas,
                    totalItens: t.totalItens)
      # Funde características repetidas (ex.: mesma unidade duas
      # vezes) somando os valores, e ordena por idx para o formato
      # compacto delta+varint.
      var pares: seq[tuple[idx, q: int]] = @[]
      for k, nome in t.nomes:
        if vocab.hasKey(nome):
          let q = int(round(t.valores[k].float64 * ValorEscala))
          pares.add (vocab[nome], q)
      pares.sort()
      for (idx, q) in pares:
        if b.idx.len > 0 and b.idx[^1] == idx:
          inc duplicadas
          b.valQ[^1] = int8(clamp(b.valQ[^1].int + q, -127, 127))
        else:
          b.idx.add idx
          b.valQ.add int8(clamp(q, -127, 127))
      porPartida.mgetOrPut(t.matchId, @[]).add b
    var chaves: seq[string] = @[]
    for id, boards in porPartida:
      if boards.len == 8: chaves.add id
    chaves.sort()
    for id in chaves:
      var lobby: array[8, Board]
      for b in 0 .. 7: lobby[b] = porPartida[id][b]
      result.add lobby

  let treinoVal = codificar(treinoBruto)
  let teste = codificar(testeBruto)

  # Validação: 15% do treino, semente 999 (partidas ordenadas por id
  # antes do embaralhamento; o treinar.nim usava ordem de tabela).
  var idxTreino = newSeq[int](treinoVal.len)
  for k in 0 ..< idxTreino.len: idxTreino[k] = k
  var rngVal = Rng(estado: 999)
  rngVal.embaralhar(idxTreino)
  let nVal = max(1, treinoVal.len * 15 div 100)
  var treino, validacao: seq[array[8, Board]] = @[]
  for pos, idx in idxTreino:
    if pos < nVal: validacao.add treinoVal[idx]
    else: treino.add treinoVal[idx]

  let ds = TftDataset(d: d, h: oculto, vocab: nomes, treino: treino,
                      validacao: validacao, teste: teste)
  let conteudo = serializeDataset(ds)
  let parent = parentDir(outPath)
  if parent.len > 0: createDir(parent)
  writeFile(outPath, conteudo)
  let sha = sha256Hex(conteudo)
  # Versão comprimida para caber no teto de 1 MB da fonte do kernel.
  let comprimido = comprimirLz(conteudo)
  let lzPath = outPath & ".lz"
  writeFile(lzPath, comprimido)
  let shaLz = sha256Hex(comprimido)

  # Conferência: relê os dois arquivos e mede a regra simples.
  let (relido, shaRelido, _, _) = loadDataset(outPath)
  doAssert shaRelido == sha
  let (_, shaRelidoLz, _, _) = loadDataset(lzPath)
  doAssert shaRelidoLz == sha
  doAssert relido.treino.len == treino.len and
           relido.validacao.len == validacao.len and
           relido.teste.len == teste.len
  var nnzTotal, nnzMax = 0
  for grupo in [treino, validacao, teste]:
    for lobby in grupo:
      for b in lobby:
        nnzTotal += b.idx.len
        nnzMax = max(nnzMax, b.idx.len)
  let nBoards = (treino.len + validacao.len + teste.len) * 8
  let base = avaliar(forcasBaseline(teste), teste)

  let manifesto = %*{
    "formato": "tftb-v2",
    "arquivo": extractFilename(outPath),
    "sha256": sha,
    "bytes": conteudo.len,
    "arquivo_lz": extractFilename(lzPath),
    "sha256_lz": shaLz,
    "bytes_lz": comprimido.len,
    "caracteristicas_duplicadas_fundidas": duplicadas,
    "partidas_ranked": partidas,
    "partidas_puladas": puladas,
    "treino_partidas": treino.len,
    "validacao_partidas": validacao.len,
    "teste_partidas": teste.len,
    "treino_tabuleiros": treino.len * 8,
    "validacao_tabuleiros": validacao.len * 8,
    "teste_tabuleiros": teste.len * 8,
    "vocabulario": nomes.len,
    "d_com_padding": d,
    "oculto": oculto,
    "nnz_medio": nnzTotal.float64 / nBoards.float64,
    "nnz_max": nnzMax,
    "baseline_teste": {
      "pares_pct": base.pares * 100.0,
      "pares_mesmo_nivel_pct": base.paresMesmoNivel * 100.0,
      "n_pares_mesmo_nivel": base.nParesMesmoNivel,
      "auc_top4": base.aucTop4}}
  let manifestPath = outPath & ".manifest.json"
  writeFile(manifestPath, manifesto.pretty() & "\n")

  echo &"[tft_pack] split: treino {treino.len} partidas " &
       &"({treino.len * 8} tabuleiros), validação {validacao.len} " &
       &"({validacao.len * 8}), teste {teste.len} ({teste.len * 8})"
  echo &"[tft_pack] vocabulário {nomes.len} (D com padding {d}), " &
       &"oculto {oculto}, nnz médio " &
       &"{nnzTotal.float64 / nBoards.float64:.1f} (máx {nnzMax})"
  echo &"[tft_pack] regra simples no teste: pares " &
       &"{base.pares * 100:.1f}%, mesmo nível " &
       &"{base.paresMesmoNivel * 100:.1f}% " &
       &"({base.nParesMesmoNivel} pares), AUC top4 {base.aucTop4:.3f}"
  echo &"[tft_pack] dataset: {outPath} ({conteudo.len} bytes, " &
       &"sha256={sha})"
  echo &"[tft_pack] comprimido p/ Kaggle: {lzPath} " &
       &"({comprimido.len} bytes, sha256={shaLz}); " &
       &"duplicadas fundidas: {duplicadas}"
  echo &"[tft_pack] manifesto: {manifestPath}"
