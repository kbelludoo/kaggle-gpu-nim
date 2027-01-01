## Empacotador em fluxo do dataset TFT grande: duas passadas nos JSON,
## sem guardar tabuleiro com texto em memória (o tft_pack original
## estoura RAM com 100k+ partidas). Split determinístico por hash do
## match_id: 20% teste, dos 80% restantes 15% validação.
import std/[algorithm, json, math, os, sets, strformat, strutils, tables]
import tft_common

proc campo(p: JsonNode, nome: string): JsonNode =
  if p.kind == JObject and p.hasKey(nome) and p[nome].kind != JNull:
    p[nome]
  else:
    newJArray()

proc hashId(s: string): uint64 =
  result = 1469598103934665603'u64
  for c in s:
    result = (result xor c.uint64) * 1099511628211'u64

proc setAtual(info: JsonNode): bool =
  ## Pureza do set atual: alguma trait DA_*19 nos participantes.
  for p in info.campo("participants"):
    for tr in p.campo("traits"):
      let nome = tr.campo("name").getStr()
      if nome.startsWith("DA_") and "19" in nome: return true
  false

proc grupoDe(matchId: string): int =
  ## 0 treino, 1 validação, 2 teste
  let h = hashId(matchId) mod 1000
  if h < 200: 2
  elif h < 320: 1
  else: 0

proc nomesValores(p: JsonNode): tuple[nomes: seq[string],
                                      valores: seq[float32],
                                      nivel, estrelas, itens: int] =
  let nivel = p.campo("level").getInt()
  result.nivel = nivel
  result.nomes.add &"L:{nivel}"; result.valores.add 1.0'f32
  var contagemItens = initTable[string, int]()
  var nUnidades, somaEstrelas, totalItens, carries = 0
  for u in p.campo("units"):
    let id = u.campo("character_id").getStr()
    if id.len == 0: continue
    let estrela = clamp(u.campo("tier").getInt(), 1, 3)
    inc nUnidades; somaEstrelas += estrela
    result.nomes.add &"U:{id}:{estrela}"; result.valores.add 1.0'f32
    var itensNaUnidade = 0
    for item in u.campo("itemNames"):
      let nome = item.getStr()
      if nome.len == 0: continue
      contagemItens[nome] = contagemItens.getOrDefault(nome, 0) + 1
      inc totalItens; inc itensNaUnidade
    if itensNaUnidade >= 3: inc carries
  for nome, n in contagemItens:
    result.nomes.add &"I:{nome}"; result.valores.add n.float32
  result.estrelas = somaEstrelas; result.itens = totalItens
  for tr in p.campo("traits"):
    let nome = tr.campo("name").getStr()
    if nome.len == 0: continue
    let numUnidades = tr.campo("num_units").getInt()
    let tier = tr.campo("tier_current").getInt()
    if numUnidades > 0:
      result.nomes.add &"TQ:{nome}"
      result.valores.add min(numUnidades.float32 / 6.0'f32, 1.0'f32)
    if tier > 0:
      result.nomes.add &"T:{nome}:{tier}"; result.valores.add 1.0'f32
  let augments = p.campo("augments")
  if augments.kind == JArray:
    for a in augments:
      let nome = a.getStr()
      if nome.len > 0:
        result.nomes.add &"A:{nome}"; result.valores.add 1.0'f32
  for (nome, valor) in [("N:unidades", nUnidades.float32 / 10.0'f32),
                        ("N:estrelas", somaEstrelas.float32 / 24.0'f32),
                        ("N:itens", totalItens.float32 / 18.0'f32),
                        ("N:carry3", carries.float32 / 3.0'f32),
                        ("N:nivel", nivel.float32 / 10.0'f32)]:
    result.nomes.add nome; result.valores.add valor

when isMainModule:
  var dirDataset, outPath = ""
  var oculto = 4096
  var i = 1
  while i <= paramCount():
    case paramStr(i)
    of "--dataset": inc i; dirDataset = paramStr(i)
    of "--out": inc i; outPath = paramStr(i)
    of "--oculto": inc i; oculto = parseInt(paramStr(i))
    else: quit("uso: --dataset DIR --out ARQ [--oculto 4096]", 1)
    inc i
  var arquivos: seq[string] = @[]
  for c in walkFiles(dirDataset / "*.json"): arquivos.add c
  arquivos.sort()
  echo &"[pack_stream] {arquivos.len} arquivos"
  # Passada 1: vocabulário só de treino+validação, contagens.
  var nomesSet = initHashSet[string]()
  var contagem = [0, 0, 0]
  var vistos = initHashSet[string]()
  var puladas = 0
  for caminho in arquivos:
    var embrulho: JsonNode
    try: embrulho = parseJson(readFile(caminho))
    except CatchableError: inc puladas; continue
    let info = embrulho.campo("dados").campo("info")
    if info.campo("queue_id").getInt() != 1100: inc puladas; continue
    let participantes = info.campo("participants")
    if participantes.kind != JArray or participantes.len != 8:
      inc puladas; continue
    if not setAtual(info): inc puladas; continue
    let mid = embrulho.campo("match_id").getStr()
    if mid in vistos: inc puladas; continue
    vistos.incl mid
    let g = grupoDe(embrulho.campo("match_id").getStr())
    inc contagem[g]
    if g != 2:
      for p in participantes:
        for nome in nomesValores(p).nomes: nomesSet.incl nome
  echo &"[pack_stream] ranked treino={contagem[0]} val={contagem[1]} " &
       &"teste={contagem[2]} puladas={puladas} vocab={nomesSet.len}"
  var nomes: seq[string] = @[]
  for n in nomesSet: nomes.add n
  nomes.sort()
  var vocab = initTable[string, int]()
  for idx, nome in nomes: vocab[nome] = idx
  let d = ((nomes.len + 15) div 16) * 16
  # Passada 2: codifica direto nos grupos.
  var grupos: array[3, seq[array[8, Board]]]
  var vistos2 = initHashSet[string]()
  for caminho in arquivos:
    var embrulho: JsonNode
    try: embrulho = parseJson(readFile(caminho))
    except CatchableError: continue
    let info = embrulho.campo("dados").campo("info")
    if info.campo("queue_id").getInt() != 1100: continue
    let participantes = info.campo("participants")
    if participantes.kind != JArray or participantes.len != 8: continue
    if not setAtual(info): continue
    let mid = embrulho.campo("match_id").getStr()
    if mid in vistos2: continue
    vistos2.incl mid
    let g = grupoDe(embrulho.campo("match_id").getStr())
    var lobby: array[8, Board]
    var bi = 0
    for p in participantes:
      let nv = nomesValores(p)
      var b = Board(placement: p.campo("placement").getInt(),
                    nivel: nv.nivel, somaEstrelas: nv.estrelas,
                    totalItens: nv.itens)
      var pares: seq[tuple[idx, q: int]] = @[]
      for k, nome in nv.nomes:
        if vocab.hasKey(nome):
          pares.add (vocab[nome],
                     int(round(nv.valores[k].float64 * ValorEscala)))
      pares.sort()
      for (idx, q) in pares:
        if b.idx.len > 0 and b.idx[^1] == idx:
          b.valQ[^1] = int8(clamp(b.valQ[^1].int + q, -127, 127))
        else:
          b.idx.add idx; b.valQ.add int8(clamp(q, -127, 127))
      lobby[bi] = b; inc bi
    grupos[g].add lobby
  let ds = TftDataset(d: d, h: oculto, vocab: nomes,
                      treino: grupos[0], validacao: grupos[1],
                      teste: grupos[2])
  let conteudo = serializeDataset(ds)
  writeFile(outPath, conteudo)
  let sha = sha256Hex(conteudo)
  let comprimido = comprimirLz(conteudo)
  writeFile(outPath & ".lz", comprimido)
  let (relido, shaRelido, _, _) = loadDataset(outPath)
  doAssert shaRelido == sha
  let base = avaliar(forcasBaseline(relido.teste), relido.teste)
  echo &"[pack_stream] TFTB {conteudo.len} bytes, .lz {comprimido.len}, " &
       &"D={d} H={oculto} vocab={nomes.len} sha256={sha}"
  echo &"[pack_stream] baseline teste: pares {base.pares * 100:.2f}%, " &
       &"mesmo nível {base.paresMesmoNivel * 100:.2f}% " &
       &"({base.nParesMesmoNivel} pares), AUC {base.aucTop4:.4f}, " &
       &"MAE {base.maeColocacao:.3f}"
  writeFile(outPath & ".manifest.json", (%*{
    "partidas": {"treino": contagem[0], "validacao": contagem[1],
                 "teste": contagem[2]},
    "puladas": puladas, "vocabulario": nomes.len, "d": d,
    "oculto": oculto, "tftb_bytes": conteudo.len,
    "lz_bytes": comprimido.len, "sha256": sha,
    "split": "hash match_id: 68% treino, 12% validação, 20% teste"
  }).pretty() & "\n")
