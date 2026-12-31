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
- **Ciclo completo na REST API v1**: `push`, `status`, `wait`, `output` e `run` ponta a ponta.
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

# Suíte GPU-Residente CUDA + Nim (local -> Kaggle T4/P100)
.\build\kaggle_gpu.exe gen-script --resident --arch auto --out trabalho/resident_runner.py
.\build\kaggle_gpu.exe run --slug SEU_USER/gpu-resident-cuda-nim --title "GPU Resident CUDA Nim" --resident --arch auto --interval 10 --max-wait 600 --out kaggle_out/resident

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
- Um push privado com `--machine-shape NvidiaTeslaP100` (`kbelludoo2/gpu-resident-p100-probe`) foi aceito pela API (`version=1`), porém o Kaggle **alocou `Tesla T4` (`CC 7.5`, `40 SMs`)** — confirmando a indisponibilidade/descontinuação da P100 neste runtime.
- `nvcc --list-gpu-arch` (CUDA `13.0` do container Kaggle) lista somente: `compute_75` a `compute_121` (**`sm_60` foi removido do CUDA 13.0**).
- `__dp4a` usado em `I2_S_DP4A` requer arquitetura **`sm_61+`** (ex.: `sm_75` T4, `sm_86`/`sm_89`).

### Limites conhecidos
- A GPU `P100 (sm_60)` não é alocada pelo runtime Kaggle atual e não é suportada pelo CUDA `13.0` nem por `__dp4a`.
- Apenas o bootstrap mínimo enviado dentro de `POST /kernels/push` usa `language: "python"` (exigência da Kaggle REST API v1, que aceita apenas `"python"` ou `"r"`). Todo o CLI, suíte de testes (`24/24` + `7/7`), validação SHA-256/base64 e runner GPU são **100% Nim puro** (portáveis entre Windows e Linux).

## Testes

Suíte de caixa-preta **100% Nim puro** (zero Python local; portável Windows `build/kaggle_gpu.exe` / Linux `build/kaggle_gpu`; 24 cenários: 18 originais + 5 de bundle/residente/normalização `/code/` + 1 de `--machine-shape`) usando dois servidores HTTP mock locais:

```powershell
nim c -r -d:release --mm:orc --threads:on -o:build/test_kaggle_gpu.exe tests/test_kaggle_gpu.nim
```

## Licença

MIT

## Mini IA especialista (1,58 bit)

`src/mini_ia.nim` é uma mini IA que entende somente do kaggle-gpu-nim: não conversa e não gasta cota sozinha. A partir de tempo decorrido, falhas de poll, mudança recente de status e tamanho da saída, ela ajusta o intervalo de polling do `wait` (limite 5–60 s, em volta do `--interval` configurado) e o timeout HTTP (limite 15–120 s). Pesos ternários -1/0/+1 empacotados 5 por byte; sem dados, mantém o padrão atual (10 s / 30 s).

Log persistente: ao aprender, a mini IA anexa uma linha legível em `mini_ia.log` (`ts=<epoch> entradas=<csv normalizado> ajuste=<saída> resultado=bom|ruim pesos=<hex ternário>`), para IA ou programador ler depois; ao abrir, ela relê o log e retoma os pesos da última linha válida, sem perder o que coletou ao reiniciar. Para zerar o aprendizado, apague o `mini_ia.log` (ausente ou corrompido = pesos iniciais, sem erro). Aprendizado ligado no loop do `wait`: cada poll registra se detectou mudança de status, e o desfecho complete/erro fecha o sinal.


