## tft_runner — host Nim puro do treino da julgadora ternária de TFT
## na GPU (--resident-tft). Lê o dataset binário TFTB gerado por
## tft_pack.nim, inicializa trits uniformes -1/0/+1 (zero peso float),
## chama tft_train (tft_kernels.cu, variante B int4 + dp4a) e avalia
## na régua da julgadora: pares do mesmo lobby, pares do mesmo nível,
## AUC top4 e regra simples no mesmo teste. Exporta pesos ternários
## empacotados (.tftw) fora do git.
##
## Build:
##   nim c -d:release --mm:orc -o:tft_runner resident/tft_runner.nim
## Self-test local (sem GPU): ./tft_runner --self-test-cpu

import std/[dynlib, json, math, os, strformat, strutils, times]
import tft_common

const DefaultLib = "./libgpu_resident.so"

type
  TftResult {.bycopy.} = object
    ok: cint
    epochsRun: cint
    bestEpoch: cint
    nanOrInfCount: cint
    tritFlipsTotal: uint64
    bestValPairs: cdouble
    finalTrainLoss: cdouble
    trainMs: cdouble
    ccMajor: cint
    ccMinor: cint
    smCount: cint
    lastCudaError: cint
    gpuName: array[64, char]

  TftTrainFn = proc(
    d, h, nTrainMatches, nValMatches, nBoards: cint,
    epochs, batchMatches, patience: cint,
    variant: cint, penalty: cfloat, seed: cuint,
    xq: ptr int8, placement: ptr uint8,
    w1Row, w2Row: ptr uint32,
    b1, b2: ptr cfloat,
    outRes: ptr TftResult): cint {.cdecl.}

  Config = object
    libPath: string
    datasetPath: string
    outPath: string
    weightsPath: string
    epochs: int
    batchMatches: int
    patience: int
    penalty: float64
    variant: int  ## 0 = A (int8), 1 = B (int4)
    sweep: bool
    ensemble: int
    seed: uint32
    selfTestCpu: bool

proc parseCli(): Config =
  result = Config(libPath: DefaultLib,
                  datasetPath: "tft_dataset.tftbin",
                  outPath: "metrics_tft.json",
                  weightsPath: "pesos_tft.tftw",
                  epochs: 40, batchMatches: 32, patience: 10,
                  penalty: 1.5, variant: 0, sweep: false, ensemble: 1,
                  seed: 1234'u32, selfTestCpu: false)
  let args = commandLineParams()
  var i = 0
  while i < args.len:
    let tok = args[i]
    inc i
    if tok == "--self-test-cpu":
      result.selfTestCpu = true
    elif tok == "--sweep":
      result.sweep = true
    elif tok.startsWith("--"):
      let body = tok[2 .. ^1]
      let eq = body.find('=')
      var k, v: string
      if eq >= 0:
        k = body[0 ..< eq].toLowerAscii()
        v = body[eq + 1 .. ^1]
      else:
        k = body.toLowerAscii()
        if i >= args.len: failTft(&"opção --{k} requer valor")
        v = args[i]
        inc i
      case k
      of "lib": result.libPath = v
      of "dataset": result.datasetPath = v
      of "out": result.outPath = v
      of "save-weights": result.weightsPath = v
      of "epochs": result.epochs = parseInt(v)
      of "batch-matches": result.batchMatches = parseInt(v)
      of "patience": result.patience = parseInt(v)
      of "penalty": result.penalty = parseFloat(v)
      of "variant":
        case v.toLowerAscii()
        of "a": result.variant = 0
        of "b": result.variant = 1
        else: failTft("--variant deve ser a ou b")
      of "seed": result.seed = parseUInt(v).uint32
      of "ensemble": result.ensemble = parseInt(v)
      else: failTft(&"opção desconhecida: --{k}")
    else:
      failTft(&"argumento inesperado: {tok}")
  if result.epochs <= 0: failTft("--epochs deve ser positivo")
  if result.batchMatches <= 0 or result.batchMatches > 64:
    failTft("--batch-matches deve estar em 1..64")
  if result.patience <= 0: failTft("--patience deve ser positivo")
  if result.penalty <= 0.0 or result.penalty.isNaN or
     classify(result.penalty) in {fcInf, fcNegInf}:
    failTft("--penalty deve ser decimal positivo e finito")

# ---------- aleatório determinístico ----------
proc nextRng(state: var uint64): uint64 {.inline.} =
  var x = state
  x = x xor (x shr 12)
  x = x xor (x shl 25)
  x = x xor (x shr 27)
  state = x
  x * 2685821657736338717'u64

proc initTrits(nWeights: int, rng: var uint64): seq[uint32] =
  ## Inicialização ternária de nascença: trit uniforme -1/0/+1 direto
  ## em I2_S, zero peso float (mesma do treinador residente).
  result = newSeq[uint32](nWeights div 16)
  for i in 0 ..< result.len:
    var w = 0'u32
    for k in 0 ..< 16:
      let t = (nextRng(rng) mod 3'u64).int - 1
      w = w or (encodeTrit(t) shl (k * 2))
    result[i] = w

proc cNameToString(a: array[64, char]): string =
  for c in a:
    if c == '\0': break
    result.add c

proc metricasJson(m: Metricas): JsonNode =
  %*{"pares_pct": m.pares * 100.0,
     "pares_mesmo_nivel_pct": m.paresMesmoNivel * 100.0,
     "n_pares_mesmo_nivel": m.nParesMesmoNivel,
     "auc_top4": m.aucTop4,
     "mae_colocacao": m.maeColocacao}

# ---------- self-test CPU ----------
proc runSelfTestCpu(cfg: Config) =
  let t0 = epochTime()
  # SHA-256 vetor conhecido.
  doAssert sha256Hex("abc") ==
    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
  # Dataset sintético: roundtrip TFTB.
  var lobby: array[8, Board]
  for b in 0 .. 7:
    lobby[b] = Board(placement: b + 1, nivel: 8 + (b mod 2),
                     somaEstrelas: 20 - b, totalItens: 12 - b,
                     idx: @[0, 5, 17], valQ: @[16'i8, 32, -16])
  let ds = TftDataset(d: 32, h: 16, vocab: @["U:a:3", "I:b"],
                      treino: @[lobby], validacao: @[lobby],
                      teste: @[lobby])
  let relido = parseDataset(serializeDataset(ds))
  doAssert relido.d == 32 and relido.h == 16
  doAssert relido.vocab == @["U:a:3", "I:b"]
  doAssert relido.teste[0][3].placement == 4
  doAssert relido.teste[0][3].idx == @[0, 5, 17]
  doAssert relido.teste[0][3].valQ == @[16'i8, 32, -16]
  # Régua: força perfeita = -placement acerta 100% dos pares e AUC 1.
  var forcas: seq[array[8, float64]] = @[]
  var f: array[8, float64]
  for b in 0 .. 7: f[b] = -(b + 1).float64
  forcas.add f
  let m = avaliar(forcas, @[lobby])
  doAssert abs(m.pares - 1.0) < 1e-12
  doAssert abs(m.aucTop4 - 1.0) < 1e-12
  doAssert abs(m.maeColocacao) < 1e-12
  # Força invertida acerta 0%.
  for b in 0 .. 7: f[b] = (b + 1).float64
  forcas[0] = f
  doAssert avaliar(forcas, @[lobby]).pares == 0.0
  # Regra simples: somaEstrelas decrescente acompanha placement aqui.
  doAssert avaliar(forcasBaseline(@[lobby]), @[lobby]).pares == 1.0
  # Acumulador variante B: gradiente negativo consistente vira o trit
  # para cima ao cruzar thB=5 (penalty 0.75), estágio 0, sem decaimento
  # nos passos 1..3 (decaimento só quando step mod 4 == 0).
  doAssert limiarB(0.75) == 5
  doAssert limiarB(1.0) == 6
  var acc = 0
  var trit = 0
  # gNorm=-1, ganho 2 -> voto +2 por passo: acc 2, 4, depois 6>=5 vira.
  for step in 1 .. 3:
    let r = atualizarAcumuladorB(acc, -1.0, 0, step, limiarB(0.75), trit)
    acc = r.acc
    trit = r.trit
  doAssert trit == 1 and acc == 1
  # Acumulador variante A: thA(1.5)=84; voto +10/passo com gNorm=-1
  # (ganho 10) e decaimento 31/32 não vira em 3 passos.
  doAssert limiarA(1.5) == 84
  doAssert limiarA(3.0) == 112
  var accA = 0
  var tritA = 0
  for _ in 1 .. 3:
    let r = atualizarAcumuladorA(accA, -1.0, 0, limiarA(1.5), tritA)
    accA = r.acc
    tritA = r.trit
  doAssert tritA == 0 and accA > 20
  # Forward CPU com trits zerados = b2.
  let w1 = newSeq[uint32](16 * 32 div 16)
  let w2 = newSeq[uint32](16 div 16)
  let b1 = newSeq[float32](16)
  doAssert abs(forcaCpu(ds, w1, w2, b1, 0.5'f32, lobby[0]) - 0.5) < 1e-12
  # Empacotamento 5 trits/byte: tamanho exato.
  doAssert empacotarTrits(w1, w2, 16 * 32, 16).len ==
    (16 * 32 + 16 + 4) div 5
  # LZ77: roundtrip em dado repetitivo e em dado pseudo-aleatório.
  var repetitivo = ""
  for i in 0 ..< 5000:
    repetitivo.add char((i * 7) mod 23)
  doAssert descomprimirLz(comprimirLz(repetitivo)) == repetitivo
  doAssert comprimirLz(repetitivo).len < repetitivo.len
  var rngTeste = 0x1234567'u64
  var aleatorio = ""
  for _ in 0 ..< 3000:
    aleatorio.add char(nextRng(rngTeste) mod 256)
  doAssert descomprimirLz(comprimirLz(aleatorio)) == aleatorio
  doAssert descomprimirLz(comprimirLz("")) == ""
  let dtMs = (epochTime() - t0) * 1000.0
  let node = %*{"status": "PASS", "mode": "self-test-cpu",
                "checks": ["sha256", "tftb_roundtrip", "regua_pares_auc",
                           "baseline", "acumulador_b", "acumulador_a",
                           "forward_cpu",
                           "empacotar_trits", "lz77_roundtrip"],
                "ms": dtMs}
  writeFile(cfg.outPath, node.pretty() & "\n")
  echo &"[tft] self-test-cpu PASS ({dtMs:.1f} ms) -> {cfg.outPath}"

# ---------- treino GPU ----------
proc main() =
  let cfg = parseCli()
  if cfg.selfTestCpu:
    runSelfTestCpu(cfg)
    return

  var datasetPath = cfg.datasetPath
  if not fileExists(datasetPath) and dirExists("/kaggle/input"):
    # Dataset anexado pode montar em /kaggle/input/<slug>/ ou
    # /kaggle/input/datasets/<owner>/<slug>/; procura pelo nome.
    let alvo = extractFilename(datasetPath)
    for caminho in walkDirRec("/kaggle/input"):
      if extractFilename(caminho) == alvo:
        datasetPath = caminho
        break
  let (ds, sha, datasetBytes, fileBytes) = loadDataset(datasetPath)
  echo &"[tft] dataset {datasetPath}: arquivo {fileBytes} bytes, " &
       &"TFTB {datasetBytes} bytes sha256={sha}"
  echo &"[tft] partidas treino={ds.treino.len} " &
       &"validacao={ds.validacao.len} teste={ds.teste.len} " &
       &"(tabuleiros {(ds.treino.len + ds.validacao.len + ds.teste.len) * 8}), " &
       &"vocab={ds.vocab.len} D={ds.d} H={ds.h}"
  echo &"[tft] modo: " &
       (if cfg.sweep: "varredura de configurações (escolha pela validação)"
        else: &"variante {(if cfg.variant == 0: \"A-int8\" else: \"B-int4\")} " &
              &"penalty={cfg.penalty} epochs<={cfg.epochs} " &
              &"batch={cfg.batchMatches} patience={cfg.patience}")

  if not fileExists(cfg.libPath):
    failTft(&"biblioteca CUDA não encontrada: {cfg.libPath}")
  let lib = loadLib(cfg.libPath)
  if lib == nil:
    failTft(&"falha ao carregar biblioteca: {cfg.libPath}")
  defer: unloadLib(lib)
  let trainFn = cast[TftTrainFn](lib.symAddr("tft_train"))
  if trainFn == nil:
    failTft("símbolo tft_train ausente em libgpu_resident.so")

  # Tabuleiros densos int8 na ordem treino, validação, teste.
  let nBoards = (ds.treino.len + ds.validacao.len + ds.teste.len) * 8
  var xq = newSeq[int8](nBoards * ds.d)
  var placement = newSeq[uint8](nBoards)
  var bi = 0
  for grupo in [ds.treino, ds.validacao, ds.teste]:
    for lobby in grupo:
      for b in lobby:
        placement[bi] = b.placement.uint8
        for k in 0 ..< b.idx.len:
          let atual = xq[bi * ds.d + b.idx[k]].int
          xq[bi * ds.d + b.idx[k]] =
            int8(clamp(atual + b.valQ[k].int, -127, 127))
        inc bi

  type TrainCfg = tuple[variant: int, penalty: float64,
                        batchMatches: int, seed: uint32]
  let configs: seq[TrainCfg] =
    if cfg.ensemble > 1:
      var cs: seq[TrainCfg] = @[]
      for k in 0 ..< cfg.ensemble:
        cs.add (variant: cfg.variant, penalty: cfg.penalty,
                batchMatches: cfg.batchMatches,
                seed: cfg.seed + (k * 1000).uint32)
      cs
    elif cfg.sweep:
      # Grade declarada: variantes A/B x penalidades dos picos da
      # varredura sintética e vizinhas, batch 32/64. Escolha pela
      # validação; teste só é medido no vencedor.
      @[(variant: 1, penalty: 0.75, batchMatches: 32, seed: cfg.seed),
        (variant: 1, penalty: 1.5, batchMatches: 32, seed: cfg.seed),
        (variant: 0, penalty: 0.75, batchMatches: 32, seed: cfg.seed),
        (variant: 0, penalty: 1.5, batchMatches: 32, seed: cfg.seed),
        (variant: 0, penalty: 3.0, batchMatches: 32, seed: cfg.seed),
        (variant: 0, penalty: 1.5, batchMatches: 64, seed: cfg.seed),
        (variant: 0, penalty: 1.5, batchMatches: 32,
         seed: cfg.seed + 777'u32)]
    else:
      @[(variant: cfg.variant, penalty: cfg.penalty,
         batchMatches: cfg.batchMatches, seed: cfg.seed)]

  var sweepJson = newJArray()
  var melhorVal = -1.0
  var res: TftResult
  var escolhida: TrainCfg
  var w1, w2: seq[uint32]
  var b1: seq[float32]
  var b2: seq[float32]
  var tempoTotalMs = 0.0
  var modelos: seq[tuple[w1, w2: seq[uint32], b1: seq[float32],
                         b2: float32, seed: uint32,
                         trainSeconds: float64]] = @[]
  for tc in configs:
    var rng = 0x158B17E2026'u64 xor tc.seed.uint64
    var cw1 = initTrits(ds.h * ds.d, rng)
    var cw2 = initTrits(ds.h, rng)
    var cb1 = newSeq[float32](ds.h)
    var cb2 = @[0.0'f32]
    var cres: TftResult
    let rc = trainFn(
      ds.d.cint, ds.h.cint, ds.treino.len.cint, ds.validacao.len.cint,
      nBoards.cint, cfg.epochs.cint, tc.batchMatches.cint,
      cfg.patience.cint, tc.variant.cint, tc.penalty.cfloat, tc.seed,
      addr xq[0], addr placement[0],
      addr cw1[0], addr cw2[0], addr cb1[0], addr cb2[0], addr cres)
    if rc != 0 or cres.ok != 1:
      failTft(&"tft_train falhou rc={rc} ok={cres.ok} " &
              &"cuda_err={cres.lastCudaError} nan={cres.nanOrInfCount}")
    tempoTotalMs += cres.trainMs.float64
    let nomeVariante = if tc.variant == 0: "A-int8" else: "B-int4"
    echo &"[tft] config variante={nomeVariante} penalty={tc.penalty} " &
         &"batch={tc.batchMatches} seed={tc.seed}: " &
         &"{cres.epochsRun} épocas, melhor {cres.bestEpoch}, " &
         &"validação pares {cres.bestValPairs.float64 * 100:.1f}%, " &
         &"loss {cres.finalTrainLoss.float64:.4f}, " &
         &"flips={cres.tritFlipsTotal}, " &
         &"{cres.trainMs.float64 / 1000.0:.1f}s"
    sweepJson.add %*{
      "variante": nomeVariante, "penalty": tc.penalty,
      "batch_matches": tc.batchMatches, "seed": tc.seed.int64,
      "epochs_run": cres.epochsRun.int,
      "best_epoch": cres.bestEpoch.int,
      "best_val_pairs_pct": cres.bestValPairs.float64 * 100.0,
      "final_train_loss": cres.finalTrainLoss.float64,
      "trit_flips_total": cres.tritFlipsTotal.int64,
      "train_seconds": cres.trainMs.float64 / 1000.0}
    modelos.add (w1: cw1, w2: cw2, b1: cb1, b2: cb2[0],
                 seed: tc.seed,
                 trainSeconds: cres.trainMs.float64 / 1000.0)
    if cres.bestValPairs.float64 > melhorVal:
      melhorVal = cres.bestValPairs.float64
      res = cres
      escolhida = tc
      w1 = cw1
      w2 = cw2
      b1 = cb1
      b2 = cb2
  let gpuName = cNameToString(res.gpuName)
  echo &"[tft] GPU: {gpuName} CC={res.ccMajor}.{res.ccMinor} " &
       &"SMs={res.smCount}"
  echo &"[tft] escolhida pela validação: variante=" &
       &"{(if escolhida.variant == 0: \"A-int8\" else: \"B-int4\")} " &
       &"penalty={escolhida.penalty} batch={escolhida.batchMatches} " &
       &"seed={escolhida.seed} (validação pares {melhorVal * 100:.1f}%, " &
       &"tempo total da grade {tempoTotalMs / 1000.0:.1f}s)"

  # Avaliação CPU independente com os trits exportados.
  let mTeste = avaliar(forcasCpu(ds, w1, w2, b1, b2[0], ds.teste),
                       ds.teste)
  let mVal = avaliar(forcasCpu(ds, w1, w2, b1, b2[0], ds.validacao),
                     ds.validacao)
  let baseTeste = avaliar(forcasBaseline(ds.teste), ds.teste)
  let baseVal = avaliar(forcasBaseline(ds.validacao), ds.validacao)
  echo &"[tft] teste: pares {mTeste.pares * 100:.1f}%, mesmo nível " &
       &"{mTeste.paresMesmoNivel * 100:.1f}% " &
       &"({mTeste.nParesMesmoNivel} pares), AUC top4 " &
       &"{mTeste.aucTop4:.3f}, MAE colocação {mTeste.maeColocacao:.2f}"
  echo &"[tft] regra simples no mesmo teste: pares " &
       &"{baseTeste.pares * 100:.1f}%, mesmo nível " &
       &"{baseTeste.paresMesmoNivel * 100:.1f}%, AUC top4 " &
       &"{baseTeste.aucTop4:.3f}"
  echo &"[tft] validação (CPU): pares {mVal.pares * 100:.1f}% " &
       &"(regra simples {baseVal.pares * 100:.1f}%)"

  let pesosBytes = salvarPesos(cfg.weightsPath, ds, w1, w2, b1, b2[0])
  let pesosKb = pesosBytes div 1024
  echo &"[tft] pesos exportados: {cfg.weightsPath} ({pesosBytes} bytes, " &
       &"{pesosKb} KB)"

  var ensembleJson = newJNull()
  var pesosEnsembleBytes = 0
  if cfg.ensemble > 1:
    var soma: seq[array[8, float64]] = @[]
    var indivJson = newJArray()
    for mi, mo in modelos:
      let f = forcasCpu(ds, mo.w1, mo.w2, mo.b1, mo.b2, ds.teste)
      if soma.len == 0: soma = f
      else:
        for i in 0 ..< soma.len:
          for b in 0 .. 7: soma[i][b] += f[i][b]
      let miTeste = avaliar(f, ds.teste)
      let base = cfg.weightsPath
      let dotPos = base.rfind('.')
      let caminho = if dotPos > 0: base[0 ..< dotPos] & "_s" &
                      $(mi + 1) & base[dotPos .. ^1]
                    else: base & "_s" & $(mi + 1)
      let bytes = salvarPesos(caminho, ds, mo.w1, mo.w2, mo.b1, mo.b2)
      pesosEnsembleBytes += bytes
      echo &"[tft] ensemble s{mi + 1} seed={mo.seed}: teste pares " &
           &"{miTeste.pares * 100:.2f}%, mesmo nível " &
           &"{miTeste.paresMesmoNivel * 100:.2f}%, AUC " &
           &"{miTeste.aucTop4:.4f}, MAE {miTeste.maeColocacao:.3f}, " &
           &"pesos {bytes} bytes -> {caminho}"
      indivJson.add %*{"seed": mo.seed.int64,
        "train_seconds": mo.trainSeconds,
        "pesos_bytes": bytes, "pesos_arquivo": caminho,
        "teste": metricasJson(miTeste)}
    for i in 0 ..< soma.len:
      for b in 0 .. 7: soma[i][b] /= modelos.len.float64
    let mEns = avaliar(soma, ds.teste)
    echo &"[tft] ENSEMBLE {modelos.len}x{ds.h}: teste pares " &
         &"{mEns.pares * 100:.2f}%, mesmo nível " &
         &"{mEns.paresMesmoNivel * 100:.2f}% " &
         &"({mEns.nParesMesmoNivel} pares), AUC {mEns.aucTop4:.4f}, " &
         &"MAE {mEns.maeColocacao:.3f}, pesos total " &
         &"{pesosEnsembleBytes} bytes"
    ensembleJson = %*{"n": modelos.len, "oculto": ds.h,
      "individuais": indivJson, "teste": metricasJson(mEns),
      "pesos_total_bytes": pesosEnsembleBytes,
      "train_seconds_total": tempoTotalMs / 1000.0}
  let reguaOk = mTeste.pares >= 0.62 and mTeste.aucTop4 >= 0.70 and
                (cfg.ensemble > 1 or pesosBytes <= 256 * 1024)
  let acimaBaseline = mTeste.pares > baseTeste.pares
  let node = %*{
    "status": (if reguaOk: "PASS" else: "FAIL"),
    "mode": "resident-tft",
    "gpu": gpuName,
    "cc": &"{res.ccMajor}.{res.ccMinor}",
    "sm_count": res.smCount.int,
    "dataset_sha256": sha,
    "dataset_bytes": datasetBytes,
    "partidas": {"treino": ds.treino.len,
                 "validacao": ds.validacao.len,
                 "teste": ds.teste.len},
    "tabuleiros": {"treino": ds.treino.len * 8,
                   "validacao": ds.validacao.len * 8,
                   "teste": ds.teste.len * 8},
    "vocabulario": ds.vocab.len,
    "d": ds.d, "oculto": ds.h,
    "variante": (if escolhida.variant == 0: "A-int8" else: "B-int4"),
    "penalty": escolhida.penalty,
    "seed": escolhida.seed.int64,
    "sweep": cfg.sweep,
    "sweep_configs": sweepJson,
    "epochs_max": cfg.epochs,
    "epochs_run": res.epochsRun.int,
    "best_epoch": res.bestEpoch.int,
    "batch_matches": escolhida.batchMatches,
    "patience": cfg.patience,
    "best_val_pairs_pct": res.bestValPairs.float64 * 100.0,
    "final_train_loss": res.finalTrainLoss.float64,
    "trit_flips_total": res.tritFlipsTotal.int64,
    "train_seconds": res.trainMs.float64 / 1000.0,
    "sweep_train_seconds_total": tempoTotalMs / 1000.0,
    "nan_or_inf_count": res.nanOrInfCount.int,
    "teste": metricasJson(mTeste),
    "validacao_cpu": metricasJson(mVal),
    "baseline_teste": metricasJson(baseTeste),
    "baseline_validacao": metricasJson(baseVal),
    "acima_da_regra_simples": acimaBaseline,
    "ensemble": ensembleJson,
    "pesos_bytes": pesosBytes,
    "pesos_kb": pesosKb,
    "regua": {"pares_min_pct": 62.0, "auc_top4_min": 0.70,
              "pesos_max_kb": 256, "ok": reguaOk}}
  writeFile(cfg.outPath, node.pretty() & "\n")
  echo &"[tft] status={node[\"status\"].getStr()} " &
       &"acima_da_regra_simples={acimaBaseline} -> {cfg.outPath}"

main()
