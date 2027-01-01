# kaggle-gpu-nim

CLI em **Nim 2.4+ puro** (zero dependências externas, somente stdlib) para disparar, acompanhar e baixar treinos/testes em GPU via **Kaggle REST API v1** — sem precisar do CLI Python `kaggle`.

## Recursos

- **Autenticação segura** (nunca imprime tokens, chaves ou headers `Authorization`):
  1. `KAGGLE_API_TOKEN` → `Authorization: Bearer <token>`
  2. `KAGGLE_USERNAME` + `KAGGLE_KEY` → `Authorization: Basic`
  3. `--creds <caminho>` ou `~/.kaggle/kaggle.json`
- **Gerador de script GPU (`gen-script`)**:
  - **Modo `torchnim` (padrão):** gera script Python para clonar o repo, compilar `nvcc -arch=sm_XX` e rodar o alvo Nim na GPU do Kaggle.
  - **Modo bundle/residente (`--resident` / `--bundle-dir` / `--cu`):** empacota arquivos locais (`.cu/.h/.cuh/.nim/.nims/.cfg`) em base64 + SHA-256 puro-Nim (FIPS 180-4) dentro do script Python, valida integridade na extração, suporta `--arch auto` (detecta `compute_cap` via `nvidia-smi`) e `--extract-only <dir>` para verificação local.
- **Ciclo completo na REST API v1**: `push`, `status`, `wait`, `output` e `run` ponta a ponta, mais `dataset-push` (sobe arquivo como dataset privado, cria ou gera nova versão) para dados que não cabem no teto de 1 MB da fonte do kernel.
- **Presets residentes**: `--resident` (suíte GPU-residente), `--resident-ternary` (treino 1,5-bit nascendo ternário), `--resident-tft` (julgadora ternária de TFT com dado real) e `--nvidia-probe` (sonda Nim puro das bibliotecas Nvidia do container, sem `.cu`); cada preset embute só os fontes da própria suíte.
- **Proteções embutidas**:
  - Detecta erros silenciosos dentro de respostas `HTTP 200` do `POST /kernels/push` (ex.: `error`, `hasError`, `versionNumber: 0` sem `ref`).
  - Normaliza `ref` com prefixo `/code/` retornado pelo `POST /kernels/push` (ex.: `/code/owner/slug-normalizado`) durante o comando `run`.
  - Retry automático (até 3x) para `HTTP 404` transitório logo após o `push` em `wait`.
  - Nunca envia `Authorization` para hosts diferentes de `apiBase` (inclusive em redirects `301`/`302`/`303`/`307`/`308`).
  - Rejeita path traversal (`../`, `\`, caminhos absolutos Unix/Windows) ao salvar arquivos de `output` e ao extrair bundles.
  - Deduplica artefatos copiados para `/kaggle/working`.

## Build

```powershell
nim c -d:release -d:ssl --mm:orc --opt:size -o:build/kaggle_gpu.exe src/kaggle_gpu.nim
```

No Linux:

```bash
nim c -d:release -d:ssl --mm:orc --opt:size -o:build/kaggle_gpu src/kaggle_gpu.nim
```

*(No Windows com `-d:ssl`, as DLLs OpenSSL `libssl-1_1-x64.dll` / `libcrypto-1_1-x64.dll` da pasta `bin` do Nim precisam estar no `PATH`.)*

## Autenticação

Opção 1 — API Token (recomendado):

```powershell
[Environment]::SetEnvironmentVariable("KAGGLE_API_TOKEN", "SEU_TOKEN", "User")
```

Opção 2 — `kaggle.json` legado em `C:\Users\<user>\.kaggle\kaggle.json` (ou `~/.kaggle/kaggle.json`):

```json
{"username":"seu_usuario","key":"sua_chave"}
```

## Comandos

```powershell
# Validar credenciais
.\build\kaggle_gpu.exe check-auth

# Gerar script Python para compilar e rodar torchnim na GPU
.\build\kaggle_gpu.exe gen-script --target tests/test_cuda.nim --arch sm_75 --out runner.py

# Enviar, aguardar conclusão e baixar log + artefatos
.\build\kaggle_gpu.exe run --slug SEU_USER/torchnim-cuda-test --title "TorchNim CUDA Test" --target tests/test_cuda.nim --interval 15 --max-wait 900 --out kaggle_out/test

# Suíte GPU-Residente CUDA + Nim (local -> Kaggle; T4 validada; arquitetura detectada)
.\build\kaggle_gpu.exe gen-script --resident --arch auto --out trabalho/resident_runner.py
.\build\kaggle_gpu.exe run --slug SEU_USER/gpu-resident-cuda-nim --title "GPU Resident CUDA Nim" --resident --arch auto --interval 10 --max-wait 600 --out kaggle_out/resident

# Treino e inferência nascendo em 1,5-bit ternário (I2_S, zero peso float, zero Adam FP32)
.\build\kaggle_gpu.exe run --slug SEU_USER/gpu-resident-ternary-1-5bit --title "GPU Resident Ternary 1.5bit" --resident-ternary --arch auto --args "--steps 500 --batch 64 --variant all --out metrics_ternary.json --save-model model_ternary.i2s" --interval 10 --max-wait 600 --out kaggle_out/ternary

# Bundle CUDA+Nim customizado
.\build\kaggle_gpu.exe gen-script --bundle-dir minha_pasta --cu kernels.cu --target main.nim --arch sm_75 --out runner.py

# Comandos separados
.\build\kaggle_gpu.exe push --slug SEU_USER/meu-kernel --target examples/gpt_mega.nim --args "--steps 100"
.\build\kaggle_gpu.exe status SEU_USER/meu-kernel
.\build\kaggle_gpu.exe wait --slug SEU_USER/meu-kernel --interval 15 --max-wait 3600
.\build\kaggle_gpu.exe output --slug SEU_USER/meu-kernel --out kaggle_out/meu-kernel
```

Use `--help` para ver todas as flags (`--resident`, `--bundle-dir`, `--cu`, `--machine-shape`, `--repo`, `--branch`, `--dataset`, `--save-glob`, `--gpu`, `--internet`, `--private`, `--creds`, `--api-base`, `--timeout`).

## Suíte GPU-Residente (`resident/`)

Arquivos autocontidos em [`resident/`](resident/):
- `resident/gpu_resident_kernels.cu`: biblioteca `libgpu_resident.so` (`extern "C"`, zero dependências além de CUDA Runtime + `<cooperative_groups.h>`, 100% dos retornos `cudaError_t` verificados e propagados).
- `resident/gpu_resident_runner.nim`: host Nim puro com oráculo CPU `float64` independente e modo `--self-test-cpu`.

Build e self-test CPU local:

```powershell
nim c -d:release --mm:orc -o:build/gpu_resident_runner.exe resident/gpu_resident_runner.nim
.\build\gpu_resident_runner.exe --self-test-cpu --out trabalho/self_test_cpu.json
```

### Resultados reais medidos no Kaggle (`Tesla T4`, `sm_75`, CUDA 13.0, Driver `580.178.04`, **Nim `2.4.4`**, v5 — foco ternário 1,58-bit `I2_S_DP4A`)

Execução `kaggle_gpu.exe run` E2E concluída com `V5_RC=0`, `0` warnings `nvcc`, `status: "PASS"` em `kaggle_out/resident_v5/metrics_resident.json`:
- **Binários Linux remotos (`Nim 2.4.4`):** `resident_target = 291.776 bytes` (`284,9 KB`) · `libgpu_resident.so = 278.288 bytes` (`271,8 KB`)
- **Ocupação cooperativa:** `barrier_max_blocks_per_sm = 4` · `mega_max_blocks_per_sm = 3`

| Prova | Configuração | Métricas medidas (v5) | Vs FP32 / v3 | Paridade / Verificação |
| :--- | :--- | :--- | :---: | :--- |
| **Prova 1 — Barreira Cooperativa** | `80 × 256`, `1000` `grid.sync()` × `20` reps | média `2.320 us` · P99/máx `2.330 us` | — | `20/20` passes, `80/80` blocos, `cuda_err=0` |
| **Prova 2 — Megakernel FP32** | `4 camadas`, `120 blocos`, `32 steps`, **`1 launch`** | `9.975 ms` · `3208.15 tok/s` | `1.00×` | `32/32`, `top1=true`, `L_inf=1.258e-6`, `cos=0.999999999999934`, `nan_inf=0` |
| **Prova 2 — Megakernel Q8_0** | `4 camadas`, `120 blocos`, `32 steps`, **`1 launch`** | `15.719 ms` · `2035.74 tok/s` | `0.63×` | `32/32`, `top1=true`, `L_inf=1.095e-6`, `cos=0.999999999999941`, `nan_inf=0` |
| **Prova 2 — Megakernel I2_S (FP32 act)** | `4 camadas`, `120 blocos`, `32 steps`, **`1 launch`** | `13.806 ms` · `2317.78 tok/s` | `0.72×` | `32/32`, `top1=true`, `L_inf=8.204e-7`, `cos=0.999999999999940`, `nan_inf=0` |
| **Prova 2 — Megakernel `I2_S_DP4A` (W1.58A8)** | `4 camadas`, `120 blocos`, `32 steps`, **`1 launch`** | **`9.892 ms`** · **`3234.97 tok/s`** | **`1.01×`** | **`32/32`, `top1=true`, `L_inf=2.383e-7`, `cos=0.999999999999997`, `nan_inf=0`** |
| **Sub-prova 2B — Streaming FP32** | `8192×8192`, pool `536.9 MB`, `10` reps | avg `1005.4 us` · P99 `1013.8 us` · `267.0 GB/s` (`66.8 GW/s`) | `1.00×` | `quant_cos_vs_fp32=1.000000`, `nan_inf=0` |
| **Sub-prova 2B — Streaming FP16** | `8192×8192`, pool `402.7 MB`, `10` reps | avg `631.9 us` · P99 `636.6 us` · `212.4 GB/s` (`106.2 GW/s`) | `1.59×` | `quant_cos_vs_fp32=1.000000`, `nan_inf=0` |
| **Sub-prova 2B — Streaming Q8_0** | `8192×8192`, pool `285.2 MB`, `10` reps | avg `1839.0 us` · P99 `1846.0 us` · `38.8 GB/s` (`36.5 GW/s`) | `0.55×` | `quant_cos_vs_fp32=0.999993`, `nan_inf=0` |
| **Sub-prova 2B — Streaming I2_S (FP32 act)** | `8192×8192`, pool `268.4 MB`, `10` reps | avg `481.8 us` · P99 `486.3 us` · `34.8 GB/s` (`139.3 GW/s`) | `2.09×` | `quant_cos_vs_fp32=0.943355`*, `nan_inf=0` |
| **Sub-prova 2B — Streaming `I2_S_DP4A` (W1.58A8)** | `8192×8192`, pool `268.4 MB`, `10` reps, `x_q8` em SMEM | **avg `119.8 us` · P99/máx `125.4 us` · `140.0 GB/s` (`559.9 GW/s`)** | **`8.39×`** (`27.2×` vs v3) | `quant_cos_vs_fp32=0.943349`*, `nan_inf=0` |
| **Prova 3 — Supervisor Ring-Buffer** | **`1 launch`**, `16` cmds (`6 i2s + 4 vec + 5 dec + 1 halt`) | `gpu_ms=0.1864 ms` · `16` ciclos | — | `halted_cleanly=true`, `journal L_inf=1.258e-7`, `nan_inf=0` |

*\*Nota: na Sub-prova 2B, `quant_cos_vs_fp32` mede a fidelidade de quantização ternária/int8 contra os pesos FP32 contínuos (`0.943349` em `I2_S_DP4A` é esperado para ternário 1,58-bit e praticamente idêntico aos `0.943355` de `I2_S` com ativação FP32); a paridade numérica GPU vs oráculo CPU `float64` do mesmo formato é verificada na Prova 2 (`L_inf=2.383e-7`, `cos=0.999999999999997`).*

### Probe factual `NvidiaTeslaP100` (`sm_60`) no Kaggle
- Um push privado com `--machine-shape NvidiaTeslaP100` (`kbelludoo2/gpu-resident-p100-probe`) foi aceito pela API (`version=1`), porém o Kaggle **alocou `Tesla T4` (`CC 7.5`, `40 SMs`)** — nesse pedido a P100 não foi entregue; a disponibilidade em futuras alocações não foi testada.
- `nvcc --list-gpu-arch` (CUDA `13.0` do container Kaggle) lista somente: `compute_75` a `compute_121` (**`sm_60` foi removido do CUDA 13.0**).
- `__dp4a` usado em `I2_S_DP4A` requer arquitetura **`sm_61+`** (ex.: `sm_75` T4, `sm_86`/`sm_89`).

### Limites conhecidos
- A tentativa registrada de alocar `P100 (sm_60)` recebeu uma T4. O `nvcc` CUDA 13.0 desse container não compila `sm_60`, e `__dp4a` exige `sm_61+`; confirme a GPU e a toolchain da sessão antes de executar.
- Apenas o bootstrap mínimo enviado dentro de `POST /kernels/push` usa `language: "python"` (exigência da Kaggle REST API v1, que aceita apenas `"python"` ou `"r"`). Todo o CLI, suíte de testes (`26/26` + `7/7`), validação SHA-256/base64 e runners GPU são **100% Nim puro** (portáveis entre Windows e Linux).

## Treino e Inferência Nascendo em 1,5-bit Ternário (`--resident-ternary`)

Preset integrado para treinar e inferir uma MLP `128→256→256→16` (`102.400` pesos, `528` linhas) **nascendo em ternário `-1/0/+1` (`I2_S`, 2 bits/peso)** em **1 único `cudaLaunchCooperativeKernel`**, sem master weights FP32/FP16, sem Adam FP32, sem PTQ e sem warm-start float:
- `resident/ternary_train_kernels.cu`: forward e backward via `__dp4a` com pesos empacotados em dois layouts (`w_row` e `w_col`), escalas por linha FP16 (`row_scale_f16[528]`) e biases FP32 (`bias[528]`) declarados à parte, normalização por `mean_abs_g`, aritmética IEEE-754 explícita (`__fadd_rn`, `__fmul_rn`, `__fdiv_rn`), calibração discreta em 3 estágios e exportação/inferência `I2_S_DP4A`.
- `resident/ternary_train_runner.nim`: host 100% Nim puro com `--self-test-cpu`, oráculo CPU `float64` (usado somente como régua de paridade), gravação/leitura `I2S2` (`.i2s`) e benchmark de streaming uncached.

Build e self-test CPU local:

```powershell
nim c -d:release --mm:orc -o:build/ternary_train_runner.exe resident/ternary_train_runner.nim
.\build\ternary_train_runner.exe --self-test-cpu --out trabalho/self_test_ternary_cpu.json --save-model trabalho/selftest_ternary.i2s
```

### Resultados reais medidos no Kaggle (`Tesla T4`, `sm_75`, CUDA 13.0, **Nim `2.4.4`**, v5)

Execução `kaggle_gpu.exe run` (`kbelludoo2/gpu-resident-ternary-1-5bit`, `version=5`, `--steps 500 --batch 64 --variant all`): `exit 0` em **`43,72 s`** (`<= 120 s`), `status: "PASS"`, `0` warnings do `nvcc`, `coop=1`, `train_bpsm=2`, `blocks=80`, `launch_count=1`, `nan_or_inf=0`, `last_cuda_error=0`.
- **Artefatos Linux remotos:** `runner = 334.200 B` · `libgpu_resident.so = 292.648 B` · `model_ternary.i2s = 28.788 B` (`I2S2`: `20 B` header + `1.056 B` escalas FP16 + `2.112 B` biases FP32 + `25.600 B` pesos `I2_S`).

| Variante | Bits / peso (treino → inf) | Bytes / peso (treino → inf) | Loss treino (batch `B=64`) | Redução | `val_loss` (`1024`) | `val_acc` | Flips totais | `gpu_ms` | `steps/s` | Paridade 1-step (trits / acc / loss) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`A_INT8_10BIT`** (melhor) | `10 → 2` | `1,25 → 0,25` | `2.7375803 → 0.2527594` | **`-90,77%`** | `1.9706036` | **`52,64%`** | `345.372` | `963,38` | `519,0` | `0 / 0.0 / 2.788e-8` |
| **`B_INT4_6BIT`** | `6 → 2` | `0,75 → 0,25` | `2.7375803 → 0.5707503` | `-79,15%` | **`1.6211930`** | `47,56%` | `458.867` | `838,65` | `596,2` | `0 / 0.0 / 2.788e-8` |
| **`C_STOCH_2BIT`** (pior) | `2 → 2` | `0,25 → 0,25` | `2.7375803 → 1.5671133` | `-42,76%` | `1.8401686` | `43,55%` | `211.082` | **`836,64`** | **`597,6`** | `0 / 0.0 / 2.788e-8` |

- **Inferência exportada `I2_S_DP4A` (pós-roundtrip em disco `.i2s`):** `roundtrip_trit_diffs=0`, `parity_top1_exact=1024/1024`, **`L_inf=0.0`**, média `123,01 us` · P99/máx `130,94 us` (`repeats=100`), **`8.324.359 inf/s`**, `nan_or_inf=0`.
- **Streaming uncached `I2_S_DP4A` (`8192×8192`, pool `268,4 MB`):** média `84,04 us` · P99/máx `86,08 us` (`repeats=10`), **`199,64 GB/s`**, **`798,55 GW/s`**, `nan_or_inf=0`.
- **Ressalvas medidas:** `initial_loss`/`final_loss` são do batch 0 / batch final (`B=64`); `A_INT8_10BIT` atingiu `-90,77%` no treino com `val_loss=1.9706` (sinal de overfitting parcial / crescimento de margem de logits após ~7,8 épocas no dataset sintético de 4096 amostras), enquanto `B_INT4_6BIT` obteve menor `val_loss` (`1.6212`) e `val_acc=47,56%`.

### Varredura de penalidade (`--sweep`, mesma régua da v5)

Penalidade é multiplicador único do freio das viradas: limiar de virada multiplicado nas variantes A/B (teto do acumulador: A ≤ 112, B ≤ 7, corte declarado) e probabilidade de virada da C dividida; ganho e vazamento inalterados, estágios de esfriamento proporcionais. Uso: `--penalty <decimal>` num treino só ou `--sweep` para a grade 0.5/0.75/1.0/1.5/2.0 × A/B/C (15 treinos, 500 passos, batch 64, mesma seed/dataset) gravando `metrics_sweep.json`.

Execução única na Tesla T4 (`kbelludoolord/ternary-penalty-sweep`, version=1, slug renomeado pelo Kaggle a partir do título): exit 0 em 59 s de parede, status PASS, 0 warnings do nvcc, Nim 2.4.4 no log. Paridade de 1 passo exata nos 15 pontos (trit_diffs=0, acc_l_inf=0.0, loss_abs_diff=2.79e-8) e o ponto 1.0 reproduziu a v5 bit a bit (A 52,64%, B 47,56%, C 43,55%).

| Variante | Penalidade | Limiar efetivo | Loss treino | Redução | val_loss | val_acc | Flips | steps/s |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `A_INT8_10BIT` | 0.5 | 28 | 2.7376 → 0.8357 | -69.47% | 1.5253 | 52.73% | 974064 | 495.1 |
| `A_INT8_10BIT` | 0.75 | 42 | 2.7376 → 0.3743 | -86.33% | 1.7636 | 52.54% | 648912 | 587.9 |
| `A_INT8_10BIT` | 1.0 | 56 | 2.7376 → 0.2528 | -90.77% | 1.9706 | 52.64% | 345372 | 588.1 |
| `A_INT8_10BIT` | 1.5 | 84 | 2.7376 → 0.2053 | -92.50% | 2.0147 | 53.22% | 109595 | 588.1 |
| `A_INT8_10BIT` | 2.0 | 112 | 2.7376 → 0.4057 | -85.18% | 1.9959 | 53.12% | 36733 | 588.3 |
| `B_INT4_6BIT` | 0.5 | 3 | 2.7376 → 1.9347 | -29.33% | 2.0004 | 36.43% | 2256602 | 589.1 |
| `B_INT4_6BIT` | 0.75 | 5 | 2.7376 → 0.8948 | -67.32% | 1.5978 | 50.39% | 638697 | 589.2 |
| `B_INT4_6BIT` | 1.0 | 6 | 2.7376 → 0.5708 | -79.15% | 1.6212 | 47.56% | 458867 | 589.2 |
| `B_INT4_6BIT` | 1.5 | 7 (teto) | 2.7376 → 0.6438 | -76.48% | 1.7121 | 48.54% | 334084 | 589.2 |
| `B_INT4_6BIT` | 2.0 | 7 (teto) | 2.7376 → 0.6438 | -76.48% | 1.7121 | 48.54% | 334084 | 589.3 |
| `C_STOCH_2BIT` | 0.5 | pgain 0.0200 | 2.7376 → 1.5251 | -44.29% | 1.8271 | 42.77% | 415253 | 590.3 |
| `C_STOCH_2BIT` | 0.75 | pgain 0.0133 | 2.7376 → 1.5833 | -42.16% | 1.8326 | 41.41% | 281227 | 590.1 |
| `C_STOCH_2BIT` | 1.0 | pgain 0.0100 | 2.7376 → 1.5671 | -42.76% | 1.8402 | 43.55% | 211082 | 590.5 |
| `C_STOCH_2BIT` | 1.5 | pgain 0.0067 | 2.7376 → 1.4900 | -45.57% | 1.8625 | 39.75% | 142101 | 589.9 |
| `C_STOCH_2BIT` | 2.0 | pgain 0.0050 | 2.7376 → 1.4153 | -48.30% | 1.8188 | 44.34% | 106954 | 590.2 |

Picos de val_acc: **A em 1.5 → 53,22%** (+0,59 p.p. vs 1.0), **B em 0.75 → 50,39%** (+2,83 p.p. vs 1.0), **C em 2.0 → 44,34%** (+0,78 p.p. vs 1.0, curva ruidosa e não monotônica). Limites honestos: dataset sintético e seed única, val_acc em 1024 amostras (diferenças de ~1 p.p. são ~10 amostras); B satura no teto do acumulador int4 (penalidade 1.5 e 2.0 dão o mesmo limiar 7 e resultado idêntico); loss de treino é do batch final B=64 e a A segue com overfitting parcial (val_loss sobe com a penalidade mesmo quando val_acc sobe).

## Julgadora ternária de TFT na T4 (`--resident-tft`)

Treino da julgadora de força de tabuleiro de TFT nascendo ternária, com dado real de partidas ranked e a régua de pares do mesmo lobby. Rede `D→512→1` (força escalar por tabuleiro), pesos só como trits `I2_S`, forward/backward via `__dp4a`, acumulador inteiro do treinador residente (variante A int8 ou B int4), zero peso float e zero Adam FP32. Loss par a par dentro do lobby (28 pares/partida, peso maior quando o vencedor ficou no topo) + termo top4 (peso 0,25) sobre a mesma força; o rótulo é a colocação real, sem professor. Escalas fixas declaradas (`0,12` / `0,04`) e biases FP32 são os únicos floats por camada.

- `resident/tft_extrator.nim`: extrator de características (cópia vendorizada do pipeline de TFT): unidade por estrela, itens, sinergias com tier, nível. Ouro restante, rodada da eliminação, dano e puuid ficam fora (vazam o placar).
- `resident/tft_pack.nim`: empacota a pasta de partidas no dataset binário compacto `TFTB` v2 + versão comprimida `.tftbin.lz` (LZ77 em Nim puro) + manifesto JSON com contagens e SHA-256. Split 80/20 por partida (semente 42), vocabulário só do treino, validação de 15% do treino. Dataset e pesos nunca vão para o git.
- `resident/tft_kernels.cu` + `resident/tft_runner.nim`: treino na GPU com validação a cada época, snapshot dos melhores trits e parada antecipada; `--sweep` treina uma grade declarada de configurações e escolhe pela validação (teste só é medido no vencedor). Avaliação final em CPU com os trits exportados: pares, pares do mesmo nível, AUC top4 e regra simples (estrelas + itens + nível) na mesma régua. Pesos exportados `.tftw` (JSON + trits 5/byte).

A fonte do kernel no Kaggle tem teto de 1 MB, então o dataset vai como dataset privado anexado (`dataset-push`, cria ou gera nova versão), não embutido no script; o SHA-256 do dataset descomprimido é impresso no log e gravado nas métricas. Para lote pequeno, `--tft-dataset arquivo.tftbin.lz` embute no bundle com SHA-256 conferido na extração.

```bash
export PATH="$HOME/.nimble/bin:$PATH"
nim c -d:release --mm:orc -o:build/tft_pack resident/tft_pack.nim
nim c -d:release --mm:orc -o:build/tft_runner resident/tft_runner.nim
nim c -d:release -d:ssl --mm:orc --opt:size -o:build/kaggle_gpu src/kaggle_gpu.nim
./build/tft_runner --self-test-cpu --out trabalho/self_test_tft.json

# 1) Empacotar as partidas (pasta com os JSON do coletor)
./build/tft_pack --dataset <pasta/partidas> --out resident/tft_dataset.tftbin

# 2) Subir o dataset privado (cria ou gera nova versão)
./build/kaggle_gpu dataset-push --slug SEU_USER/tft-ternary-dataset \
  --title "TFT Ternary Dataset" --file resident/tft_dataset.tftbin.lz

# 3) Treinar na T4 com a grade de configurações
./build/kaggle_gpu run --slug SEU_USER/tft-ternary-judge \
  --title "TFT Ternary Judge" --resident-tft --arch auto \
  --machine-shape NvidiaTeslaT4 --dataset SEU_USER/tft-ternary-dataset \
  --args "--dataset /kaggle/input/tft-ternary-dataset/tft_dataset.tftbin.lz --out metrics_tft.json --save-weights pesos_tft.tftw --sweep --epochs 40 --patience 10" \
  --interval 10 --max-wait 600 --out kaggle_out/tft
```

Repetir com um lote maior (ex.: o farm da VPS) é o mesmo caminho trocando só a pasta do passo 1: o `dataset-push` gera nova versão do mesmo dataset e o comando do passo 3 não muda.

### Prova medida (lote local BR, Tesla T4)

Dataset: 2.648 partidas ranked (71 puladas), split treino 1.802 / validação 317 / teste 529 partidas (14.416 / 2.536 / 4.232 tabuleiros), vocabulário 580 (`D=592` com padding), `TFTB` 1.363.554 bytes (`.lz` 827.614), SHA-256 `9ac7f4908fea7e41a5549748f179d886f722b61e79a7ce07f5eccc5ad63fc7c4` no log e nas métricas. Execução `kbelludoolord/tft-ternary-judge` version=2: parede 47,0 s, `status: "PASS"`, 0 warnings do `nvcc`, Nim 2.4.4 no log, grade de 7 configurações em 8,5 s de treino total. Escolhida pela validação: **variante A (int8), penalty 0,75, batch 32 partidas, melhor época 36/40, validação 87,7% nos pares, treino 2,0 s**.

| Régua no teste (529 partidas) | Julgadora ternária | Regra simples |
| :--- | ---: | ---: |
| Pares do mesmo lobby | **87,8%** | 85,3% |
| Pares do mesmo nível (4.616 pares) | **83,9%** | 81,0% |
| AUC top4 | **0,925** | 0,908 |
| Erro médio de colocação | **0,77** | 0,82 |

Pesos exportados: 82 KB (teto da régua: 256 KB; pares ≥ 62% e AUC ≥ 0,70 cumpridos com folga, acima da regra simples no mesmo teste). Grade completa (validação): B/0,75 → 77,9%; B/1,5 → 82,0%; A/0,75 → 87,7%; A/1,5 → 86,6%; A/3,0 → 87,6%; A/1,5 batch 64 → 87,6%; A/1,5 outra seed → 86,3%. A variante B (int4) oscila e fica abaixo da regra simples neste problema; a A (int8) é a que aprende além da contagem. Limites honestos: lote só BR e menor que a referência da RX 6600 (6.864 partidas, 88,1% pares / 84,0% mesmo nível / AUC 0,935, split diferente); número de prova de pipeline, não medida final do jogo — com o lote grande o mesmo comando reempacota e retreina.

### Lote grande (107.453 partidas, ensemble 4x4096)

Para 100k+ partidas o `tft_pack` original estoura RAM; `resident/tft_pack_stream.nim` empacota em duas passadas nos JSON (split determinístico por hash do `match_id`: 68% treino, 12% validação, 20% teste, vocabulário só de treino+validação, só set atual) e o runner ganhou `--ensemble N`: treina N membros com seeds deslocadas, exporta `pesos_s1..sN.tftw` e avalia a média das forças no teste, com os números individuais e do ensemble no JSON de métricas. Sem `--ensemble`, o comportamento é o de antes.

```bash
nim c -d:release --mm:orc -o:build/tft_pack_stream resident/tft_pack_stream.nim
./build/tft_pack_stream --dataset <pasta/partidas> --out resident/tft_dataset_110k.tftbin --oculto 4096
./build/kaggle_gpu dataset-push --slug SEU_USER/tft-ternary-dataset-110k \
  --title "TFT Ternary Dataset 110k" --file resident/tft_dataset_110k.tftbin.lz
./build/kaggle_gpu run --slug SEU_USER/tft-ternary-judge --title "TFT Ternary Judge" \
  --resident-tft --arch auto --machine-shape NvidiaTeslaT4 \
  --dataset SEU_USER/tft-ternary-dataset-110k \
  --args "--dataset /kaggle/input/tft-ternary-dataset-110k/tft_dataset_110k.tftbin.lz --out metrics_tft_ensemble.json --save-weights pesos_4096.tftw --ensemble 4 --variant a --penalty 0.75 --epochs 40 --patience 10" \
  --interval 15 --max-wait 3600 --out kaggle_out/tft_ensemble
```

Medido na Tesla T4 (conta `kbelludoolord`, dataset privado `tft-ternary-dataset-110k`): 112.651 arquivos lidos, 107.453 partidas ranked do set atual (treino 72.922 / validação 13.030 / teste 21.501, 5.198 puladas), vocabulário 599 (`D=608`, `H=4096`), `TFTB` 55.431.655 bytes (`.lz` 34.161.587), SHA-256 `297629272d66f584ebdb3215396bc8e042ccd06310fa1b89b88c3d610a565a2d`. Variante A (int8), penalty 0,75, batch 32, até 40 épocas com paciência 10; treino total dos 4 membros 1.828 s, `status: "PASS"`, NaN/Inf 0.

| Régua no teste (21.501 partidas) | Melhor membro (seed 2234) | Ensemble 4x4096 | Regra simples |
| :--- | ---: | ---: | ---: |
| Pares do mesmo lobby | **88,4%** | 88,2% | 84,7% |
| Pares do mesmo nível (185.714 pares) | 84,8% | 84,7% | 80,4% |
| AUC top4 | **0,936** | 0,933 | 0,907 |
| Erro médio de colocação | **0,73** | 0,75 | 0,85 |

Limite honesto: o ensemble ficou **abaixo** do melhor membro. Dois dos quatro membros pararam cedo e fracos (seed 1234: melhor época 4, validação 84,5%, teste 84,3%; seed 4234: melhor época 8, validação 85,2%, teste 85,0%), enquanto os outros dois treinaram até perto do fim (seeds 2234 e 3234: validação 88,5%, teste 88,4% e 88,4%). A média com membros fracos puxa o conjunto para baixo; selecionar membros pela validação antes de votar é o próximo passo, ainda não implementado. Pesos: ~598 KB por membro, 2.394.155 bytes no total — acima do teto de 256 KB da régua original, que vale para a rede única de 512 do lote pequeno. E a comparação com os 87,8% do lote pequeno é só referência: dataset, split e tamanho de teste são outros (aqui o teste sozinho tem 21.501 partidas contra 529), então 88,4% aqui não é "ganho de 0,6 ponto" sobre a mesma régua — é a mesma julgadora medida com muito mais dado, acima da regra simples por 3,7 pontos nos pares.

O caminho `--ensemble` do código atual foi provado de novo, curto, na T4 em 2027-01-01 (`kbelludoolord/tft-ensemble-nim` version=2, parede 58 s, exit 0, `PASS`): ensemble de 2 membros no lote pequeno fez 86,5% nos pares (membros 86,5% e 84,9%, regra simples 85,3%, AUC 0,917), só para validar o caminho sem repetir o treino grande.


## Sonda das bibliotecas Nvidia (`--nvidia-probe`)

`resident/nvidia_probe.nim` é Nim puro sem kernel CUDA: dentro do container ele mede GPUs visíveis (nome, compute capability, contagem), CUDA runtime/driver, cuBLAS, cuBLASLt, cuDNN, NCCL, cuRAND, cuSOLVER, cuSPARSE, cuSPARSELt, cuFFT, CUTLASS/CUB/Thrust (cabeçalhos), TensorRT, NVSHMEM, NVML, CUDA Graphs e nvcc — presente só com evidência (arquivo, versão de cabeçalho/soname ou função de versão via dynlib), ausente declarado ausente. Grava `metrics_probe.json` e imprime a tabela.

```bash
nim c -d:release --mm:orc -o:build/nvidia_probe resident/nvidia_probe.nim
./build/nvidia_probe --self-test-cpu --out trabalho/self_test_probe.json
./build/kaggle_gpu run --slug SEU_USER/nvidia-probe --title "Nvidia Probe" \
  --nvidia-probe --arch auto --machine-shape NvidiaTeslaT4 \
  --args "--out metrics_probe.json" --interval 10 --max-wait 600 \
  --out kaggle_out/nvidia-probe
```

Prova medida (`kbelludoolord/nvidia-probe` version=3, parede 47,0 s, exit 0, `status: PASS`, Nim 2.4.4): **2× Tesla T4** CC 7.5 (40 SMs cada), CUDA 13.0 / driver 580.178.04, cuBLAS/cuBLASLt 13.1.1, cuDNN 9.14.0, NCCL 2.28.3, cuRAND 10.4.0, cuSOLVER 12.0.4, cuSPARSE 12.6.3, cuSPARSELt 0.8.0, cuFFT 12.0.0, CUB/Thrust em `include/cccl`, NVSHMEM (soname 3), NVML e CUDA Graphs presentes; **CUTLASS e TensorRT ausentes** nos caminhos padrão. Mapa completo com uso no treino ternário e como ligar cada biblioteca em Nim: [`docs/nvidia-stack.md`](docs/nvidia-stack.md).

## Matmul cuBLASLt (`--cublaslt`)

`resident/cublaslt_matmul.nim` é Nim puro sem kernel CUDA: carrega `libcudart` e `libcublasLt` via dynlib (constantes de enum conferidas nos bindings gerados do cabeçalho oficial), roda matmul FP16 (acumulação FP32) e INT8 (acumulação INT32), confere elemento a elemento em 64×64×64 contra oráculo CPU em Nim e mede 4096×4096×4096 com 5 aquecimentos + 30 repetições (mediana, eventos CUDA). Layouts são tentados em ordem fixa até um passar no oráculo; recusa fica registrada com o código medido. É a régua honesta da biblioteca da Nvidia contra o streaming ternário `I2_S_DP4A` — o caminho ternário não muda. Grava `metrics_cublaslt.json`.

```bash
nim c -d:release --mm:orc -o:build/cublaslt_matmul resident/cublaslt_matmul.nim
./build/cublaslt_matmul --self-test-cpu --out trabalho/self_test_cublaslt.json
./build/kaggle_gpu run --slug SEU_USER/cublaslt-matmul --title "cuBLASLt Matmul Nim" \
  --cublaslt --arch auto --machine-shape NvidiaTeslaT4 \
  --args "--out metrics_cublaslt.json" --interval 10 --max-wait 600 \
  --out kaggle_out/cublaslt
```

Prova medida (`kbelludoolord/cublaslt-matmul-nim` version=1, parede 58 s, exit 0, `status: PASS`, Nim 2.4.4, Tesla T4 CC 7.5, cuBLASLt 13.1.1, CUDA runtime 13.0): **FP16** layout NN col-major, erro relativo máximo 9,6e-7 na conferência 64³ (0 fora da tolerância de 0,01), mediana **6,6608 ms** em 4096³ = **20,63 TFLOPS**; **INT8** layout NN col-major com escala INT32 (escala FP32 recusada com status 7 em todos os layouts), erro **exato (0)** na conferência, mediana **12,6085 ms** = **10,90 TOPS**. Limite honesto: é o primeiro algoritmo do heurístico no layout NN — piso medido da biblioteca, não pico da placa (saída FP32 no FP16 e NN no INT8 não são o caminho rápido dos tensor cores).

## CUDA Graphs (`--cuda-graphs`)

`resident/cuda_graphs.nim` é Nim puro sem kernel CUDA: carrega `libcudart` e `libcublasLt` via dynlib, cria stream não-default e eventos CUDA, e compara a mesma sequência de 100 matmuls FP16 pequenos (128×128×128, layout NN col-major já provado no `--cublaslt`) lançada direto contra a sequência capturada num CUDA Graph (`cudaStreamBeginCapture`/`EndCapture`/`cudaGraphInstantiate`) e relançada com um único `cudaGraphLaunch`. Saída conferida elemento a elemento entre os dois caminhos; custo de captura + instanciação medido à parte. Grava `metrics_cuda_graphs.json`.

```bash
nim c -d:release --mm:orc -o:build/cuda_graphs resident/cuda_graphs.nim
./build/cuda_graphs --self-test-cpu --out trabalho/self_test_cuda_graphs.json
./build/kaggle_gpu run --slug SEU_USER/cuda-graphs --title "CUDA Graphs Nim" \
  --cuda-graphs --arch auto --machine-shape NvidiaTeslaT4 \
  --args "--out metrics_cuda_graphs.json" --interval 10 --max-wait 600 \
  --out kaggle_out/cuda-graphs
```

Prova medida (`kbelludoolord/cuda-graphs-nim` version=1, parede 52 s, exit 0, `status: PASS`, Nim 2.4.4, Tesla T4 CC 7.5, CUDA runtime 13.0, cuBLASLt 13.1.1): grafo com **100 nós**, saída **idêntica** à do direto (1.638.400 elementos, 0 diferentes, diferença máxima 0); mediana por sequência de 100 lançamentos (5 aquecimentos + 30 repetições, eventos CUDA): direto **0,7938 ms**, grafo **0,7504 ms** — ganho de **1,06×** (parede também 1,06×). Captura + instanciação custou **4,0947 ms**, ou seja, o grafo só se paga depois de ~94 relançamentos da sequência. Limite honesto: neste tamanho cada matmul já leva ~7,5 µs de GPU, então o overhead de lançamento (~0,43 µs por lançamento economizado) é fração pequena do total; o ganho cresce quando o trabalho por lançamento é menor ou a sequência é relançada muitas vezes — que é o caso do passo de treino residente.

## Escala do treinador ternário (`--ternary-scale`)

O mesmo treinador ternário de nascença compilado bem maior: dimensões parametrizadas por define (`-DT_IN/-DT_H1/-DT_H2/-DT_OUT` no nvcc, `-d:TIn/-d:TH1/-d:TH2/-d:TOut` no Nim; sem define, o padrão 128→256→256→16 não muda). O preset compila 1024→4096→4096→64 (**21.233.664 pesos**, 207× o padrão) e roda o runner com `--scale` (variante B/int4 por padrão), que mede memória de estado em bytes/peso, delta real de VRAM via `cudaMemGetInfo` e passos/s, sem oráculo CPU/eval/streaming (inviáveis nesse tamanho no host; a paridade com oráculo continua provada no tamanho padrão com os mesmos kernels). Grava `metrics_ternary_scale.json`.

```bash
./build/kaggle_gpu run --slug SEU_USER/ternary-scale --title "Ternary Scale Nim" \
  --ternary-scale --arch auto --machine-shape NvidiaTeslaT4 \
  --interval 10 --max-wait 600 --out kaggle_out/ternary-scale
```

Prova medida (`kbelludoolord/ternary-scale-nim` version=1, exit 0, `status: PASS`, Nim 2.4.4, Tesla T4 CC 7.5): 100 passos batch 64 num único launch cooperativo, perda **4,1526 → 3,0410 (−26,8%)**, 9.808.568 flips de trit, NaN/Inf 0; tempo de GPU **16.994,95 ms = 5,88 passos/s** (169,95 ms/passo). Estado de treino **20.234.624 bytes = 0,953 byte/peso** (pesos I2_S linha 5.308.416 + coluna 4.259.840 + acumulador int4 10.616.832 + escalas/bias 49.536); delta de VRAM medido 31.457.280 bytes (inclui dataset, ativações e buffers). Extrapolação linear declarada (estimativa, não medição): a 0,953 byte/peso caberiam ~**10,49 bilhões de pesos em 10 GB**, mas no ritmo medido cada passo batch 64 levaria ~84 s nessa escala — memória não é o gargalo, velocidade por passo é; escalar de verdade pede batch maior e kernels mais eficientes, não só caber.

## Streaming Q8_0 com `__dp4a` (`Q8_0_DP4A`, W8A8)

A sub-prova 2B ganhou um sexto formato, `Q8_0_DP4A`: mesmos 34 bytes por bloco de 32 pesos do `Q8_0`, mas em planos separados (todos os `qs` int8 contíguos, depois todas as escalas FP16) para leitura alinhada `uint4` e 4 `__dp4a` por leitura, com a ativação quantizada por bloco de 32 (escala própria por bloco, preparada uma vez no host da medição, fora do tempo do kernel — igual ao `x_q8` já usado pelo `I2_S_DP4A`). Kernel: 1 warp por linha, `x_q8` em shared memory como `uint4`. Os formatos antigos e o caminho ternário não mudam; o megakernel `MODE_Q8_0` continua o escalar antigo.

```bash
./build/kaggle_gpu run --resident --slug SEU_USER/q8-dp4a --title "Q8_0 dp4a streaming Nim" \
  --out kaggle_out/q8-dp4a
```

Prova medida (`kbelludoolord/q8-0-dp4a-streaming-nim` version=1, exit 0, `status: PASS`, parede 55 s, Nim 2.4.4, Tesla T4 CC 7.5; streaming 8192×8192, pool 285,2 MB, 10 reps, todos na mesma execução):

| Formato | avg | GB/s | GW/s | Vs FP32 | Cosseno vs FP32 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 1001,2 us | 268,1 | 67,0 | 1,00× | 1,000000 |
| Q8_0 (escalar antigo) | 2025,2 us | 35,2 | 33,1 | 0,49× | 0,999993 |
| **`Q8_0_DP4A` (W8A8)** | **285,9 us** | **249,4** | **234,7** | **3,50×** | **0,999985** |
| `I2_S_DP4A` (ternário, referência) | 135,5 us | 123,8 | 495,3 | 7,39× | 0,943349 |

O gap do Q8_0 contra o FP32 fechou e inverteu: **7,1× o Q8_0 escalar e 3,50× o FP32** na mesma régua, com fidelidade praticamente igual à do Q8_0 antigo (cosseno 0,999985 contra 0,999993; a pequena queda é a quantização da ativação por bloco) e `nan_inf=0`. Os 249,4 GB/s são ~78% do teto teórico de 320 GB/s da T4 — o kernel já é limitado por banda de memória, não por conta. Limites declarados: layout em planos (não é o `block_q8_0` interleaved do ggml), quantização da ativação fora do kernel medido e matriz sintética 8192×8192 da sub-prova 2B, não um modelo real.

## All-reduce NCCL nas 2 T4 (`--nccl`)

`resident/nccl_allreduce.nim` é Nim puro sem kernel CUDA: carrega `libcudart` e `libnccl.so.2` via dynlib e executa a primeira coletiva NCCL real entre as 2 GPUs — all-reduce de soma FP32 em processo único com 2 ranks (`ncclCommInitAll` + `ncclGroupStart`/`End` em volta de cada `ncclAllReduce`, stream e buffers send/recv próprios por GPU). É a base do data-parallel do treinador ternário (somar gradientes/trits entre GPUs). Conferência exata sem tolerância: rank `r` preenche `(i mod 1024) + r*1000` (inteiros pequenos exatos em FP32) e a soma esperada é conferida elemento a elemento nos 2 ranks. Grava `metrics_nccl.json`.

```bash
nim c -d:release --mm:orc -o:build/nccl_allreduce resident/nccl_allreduce.nim
./build/nccl_allreduce --self-test-cpu --out trabalho/self_test_nccl.json
./build/kaggle_gpu run --slug SEU_USER/nccl-all-reduce --title "NCCL all-reduce Nim" \
  --nccl --arch auto --machine-shape NvidiaTeslaT4 \
  --args "--out metrics_nccl.json" --interval 10 --max-wait 600 \
  --out kaggle_out/nccl
```

Prova medida (`kbelludoolord/nccl-all-reduce-nim` version=2, parede 35 s, exit 0, `status: PASS`, Nim 2.4.4, **2× Tesla T4** CC 7.5, NCCL 2.28.3; a v1 falhou no `ncclCommInitRank` com o uniqueId passado por ponteiro — ele vai por valor — e foi corrigida para `ncclCommInitAll`): **0 divergências** nos 4 tamanhos nos 2 ranks, mediana por all-reduce (relógio monotônico após sincronizar as 2 streams):

| Elementos FP32 | Bytes/rank | Mediana | Banda algorítmica = barramento* |
| ---: | ---: | ---: | ---: |
| 1.024 | 4 KiB | 37,1 µs | 0,11 GB/s |
| 65.536 | 256 KiB | 123,8 µs | 2,12 GB/s |
| 1.048.576 | 4 MiB | 692,9 µs | 6,05 GB/s |
| 16.777.216 | 64 MiB | 10.059,7 µs | **6,67 GB/s** |

\* Fator de barramento `2*(n-1)/n = 1` para n=2. Limites honestos: `cudaDeviceCanAccessPeer` voltou **false** nesta execução (sem P2P direto entre as T4, que também não têm NVLink), então o NCCL usa staging interno — o transporte exato não é medido aqui (`transport_measured: false` no JSON) e os 6,67 GB/s refletem esse caminho, não um teto de PCIe. Processo único com 2 ranks; broadcast/all-gather e múltiplos processos ficam para fatias futuras.

## Testes

Suíte de caixa-preta **100% Nim puro** (zero Python local, Windows/Linux; 37 cenários, incluindo os presets novos CUDA Graphs, ternary-scale e nccl e os cinco testes de telemetria do wait), usando dois servidores HTTP mock locais:

```powershell
nim c -r -d:release --mm:orc --threads:on -o:build/test_kaggle_gpu.exe tests/test_kaggle_gpu.nim
```

## Licença

MIT

## Mini IA especialista (1,58 bit)

A mini IA de `src/mini_ia.nim` sugere intervalos de polling (5–60 s) e timeout HTTP (15–120 s) com pesos ternários -1/0/+1. No loop real de `wait` (também usado por `run`), o intervalo efetivo é a base configurada, limitada a 5–60 s, preservando explicitamente `--interval 0` e a espera de 5 s para novas execuções ainda não encontradas. O timeout HTTP não é alterado pela rede.

Cada consulta do loop, inclusive estados terminais e erros retornados, grava uma observação JSONL versão 1 em `mini_ia.observations.jsonl` no diretório de trabalho: tempo, estado em categorias fixas, mudança de estado, código HTTP, latência, espera anterior, base, sugestão e prazo. Sem slug, resposta, credencial, mensagem de erro ou conteúdo do job. O log não é enviado a nenhum serviço e para de crescer em 16 MiB (um processo CLI por histórico). Falha de gravação não derruba o programa.

Uma mudança de estado ou conclusão do job não prova que o intervalo foi melhor. Por isso o loop registra `action_applied=false` e `reward=null`, não chama `aprender` e não carrega pesos de `mini_ia.log` legado. O arquivo antigo é preservado, assim como a API explícita. Treinamento exige rótulos auditados e comparação controlada de candidatos com a base, medindo atraso de detecção e número de chamadas; não use conclusão do job como recompensa. Nenhuma coleta inicia treinamento ou novas runs.
