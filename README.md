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

Use `--help` para ver todas as flags (`--resident`, `--bundle-dir`, `--cu`, `--repo`, `--branch`, `--dataset`, `--save-glob`, `--gpu`, `--internet`, `--private`, `--creds`, `--api-base`, `--timeout`).

## Suíte GPU-Residente (`resident/`)

Arquivos autocontidos em [`resident/`](resident/):
- `resident/gpu_resident_kernels.cu`: biblioteca `libgpu_resident.so` (`extern "C"`, zero dependências além de CUDA Runtime + `<cooperative_groups.h>`, 100% dos retornos `cudaError_t` verificados e propagados).
- `resident/gpu_resident_runner.nim`: host Nim puro com oráculo CPU `float64` independente e modo `--self-test-cpu`.

Build e self-test CPU local:

```powershell
nim c -d:release --mm:orc -o:build/gpu_resident_runner.exe resident/gpu_resident_runner.nim
.\build\gpu_resident_runner.exe --self-test-cpu --out trabalho/self_test_cpu.json
```

### Resultados reais medidos no Kaggle (`Tesla T4`, `sm_75`, CUDA 13.0, Driver `580.178.04`, v3)

Execução `kaggle_gpu.exe run` E2E concluída em `54 s` (`RUN_RC=0`, `0` warnings `nvcc`, `status: "PASS"` em `kaggle_out/resident_v3/metrics_resident.json`):

| Prova | Configuração | Métricas medidas | Paridade / Verificação |
| :--- | :--- | :--- | :--- |
| **Prova 1 — Barreira Cooperativa** | `80 blocos × 256 threads`, `1000` `grid.sync()` × `20` reps | média `2.706 us` · mín `2.698 us` · P99 `2.715 us` · máx `2.715 us` | `20/20` passes, `80/80` blocos, `cuda_err=0` |
| **Prova 2 — Megakernel FP32** | `4 camadas`, `32 steps`, **`1 launch`** | `17.264 ms` · **`1853.61 tok/s`** | `32/32` exato, `top1=true`, `L_inf=1.017e-6`, `cos=0.999999999999945`, `nan_inf=0` |
| **Prova 2 — Megakernel Q8_0** | `4 camadas`, `32 steps`, **`1 launch`** | `36.561 ms` · **`875.26 tok/s`** | `32/32` exato, `top1=true`, `L_inf=1.266e-6`, `cos=0.999999999999910`, `nan_inf=0` |
| **Prova 2 — Megakernel I2_S** | `4 camadas`, `32 steps`, **`1 launch`** | `21.456 ms` · **`1491.41 tok/s`** | `32/32` exato, `top1=true`, `L_inf=7.904e-7`, `cos=0.999999999999943`, `nan_inf=0` |
| **Sub-prova 2B — Streaming FP32** | `8192×8192`, pool `536.9 MB`, `10` reps | avg `990.0 us` · P99 `994.8 us` · **`271.2 GB/s`** (`67.8 GW/s`) | `quant_cos_vs_fp32=1.000000`, `nan_inf=0` |
| **Sub-prova 2B — Streaming FP16** | `8192×8192`, pool `402.7 MB`, `10` reps | avg `624.2 us` · P99 `635.2 us` · **`215.0 GB/s`** (`107.5 GW/s`) | `quant_cos_vs_fp32=1.000000`, `nan_inf=0` |
| **Sub-prova 2B — Streaming Q8_0** | `8192×8192`, pool `285.2 MB`, `10` reps | avg `5933.1 us` · P99 `5957.6 us` · `12.0 GB/s` (`11.3 GW/s`) | `quant_cos_vs_fp32=0.999993`, `nan_inf=0` |
| **Sub-prova 2B — Streaming I2_S** | `8192×8192`, pool `268.4 MB`, `10` reps | avg `3263.3 us` · P99 `3269.2 us` · `5.1 GB/s` (`20.6 GW/s`) | `quant_cos_vs_fp32=0.943355`, `nan_inf=0` |
| **Prova 3 — Supervisor Ring-Buffer** | **`1 launch`**, `16` cmds (`6 i2s + 4 vec + 5 dec + 1 halt`) | `gpu_ms=0.1550 ms` · `16` ciclos | `halted_cleanly=true`, `journal L_inf=1.258e-7`, `nan_inf=0` |

### Limites conhecidos
- A execução remota ao vivo foi validada em **Tesla T4 (`sm_75`)**; **P100 (`sm_60`)** é suportada via `--arch auto`/`--arch sm_60`, mas não foi testada ao vivo nesta sessão (Kaggle alocou 2× T4).
- Na Sub-prova 2B, os kernels `Q8_0` e `I2_S` não usam vetorização de ativações `x` nem `dp4a`, o que explica a banda menor (`12.0` e `5.1 GB/s`) em comparação ao `FP32` (`float4`, `271.2 GB/s`).

## Testes

Suíte de caixa-preta (23 cenários: 18 originais + 5 de bundle/residente/normalização `/code/`) usando dois servidores HTTP mock locais:

```powershell
nim c -r -d:release --mm:orc --threads:on -o:build/test_kaggle_gpu.exe tests/test_kaggle_gpu.nim
```

## Licença

MIT

## Mini IA especialista (1,58 bit)

`src/mini_ia.nim` é uma mini IA que entende somente do kaggle-gpu-nim: não conversa e não gasta cota sozinha. A partir de tempo decorrido, falhas de poll, mudança recente de status e tamanho da saída, ela ajusta o intervalo de polling do `wait` (limite 5–60 s, em volta do `--interval` configurado) e o timeout HTTP (limite 15–120 s). Pesos ternários -1/0/+1 empacotados 5 por byte; sem dados, mantém o padrão atual (10 s / 30 s).

Log persistente: ao aprender, a mini IA anexa uma linha legível em `mini_ia.log` (`ts=<epoch> entradas=<csv normalizado> ajuste=<saída> resultado=bom|ruim pesos=<hex ternário>`), para IA ou programador ler depois; ao abrir, ela relê o log e retoma os pesos da última linha válida, sem perder o que coletou ao reiniciar. Para zerar o aprendizado, apague o `mini_ia.log` (ausente ou corrompido = pesos iniciais, sem erro). Aprendizado ligado no loop do `wait`: cada poll registra se detectou mudança de status, e o desfecho complete/erro fecha o sinal.


