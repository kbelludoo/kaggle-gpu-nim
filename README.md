# kaggle-gpu-nim

CLI em **Nim 2.4+ puro** (zero dependências externas, somente stdlib) para disparar, acompanhar e baixar treinos/testes em GPU via **Kaggle REST API v1** — sem precisar do CLI Python `kaggle`.

## Recursos

- **Autenticação segura** (nunca imprime tokens, chaves ou headers `Authorization`):
  1. `KAGGLE_API_TOKEN` → `Authorization: Bearer <token>`
  2. `KAGGLE_USERNAME` + `KAGGLE_KEY` → `Authorization: Basic`
  3. `--creds <caminho>` ou `~/.kaggle/kaggle.json`
- **Gerador de script GPU (`gen-script`)**: gera script Python pronto para o container Linux x86_64 do Kaggle (`nvidia-smi`, download do Nim, `git clone`, `nvcc -arch=sm_XX`, `nim c -d:release --mm:orc`, execução com `LD_LIBRARY_PATH` e cópia de artefatos para `/kaggle/working`).
- **Ciclo completo na REST API v1**: `push`, `status`, `wait`, `output` e `run` ponta a ponta.
- **Proteções embutidas**:
  - Detecta erros silenciosos dentro de respostas `HTTP 200` do `POST /kernels/push` (ex.: `error`, `hasError`, `versionNumber: 0` sem `ref`).
  - Retry automático (até 3x) para `HTTP 404` transitório logo após o `push` em `wait`.
  - Nunca envia `Authorization` para hosts diferentes de `apiBase` (inclusive em redirects `301`/`302`/`303`/`307`/`308`).
  - Rejeita path traversal (`../`, `\`, caminhos absolutos Unix/Windows) ao salvar arquivos de `output`.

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

# Comandos separados
.\build\kaggle_gpu.exe push --slug SEU_USER/meu-kernel --target examples/gpt_mega.nim --args "--steps 100"
.\build\kaggle_gpu.exe status SEU_USER/meu-kernel
.\build\kaggle_gpu.exe wait --slug SEU_USER/meu-kernel --interval 15 --max-wait 3600
.\build\kaggle_gpu.exe output --slug SEU_USER/meu-kernel --out kaggle_out/meu-kernel
```

Use `--help` para ver todas as flags (`--repo`, `--branch`, `--dataset`, `--save-glob`, `--gpu`, `--internet`, `--private`, `--creds`, `--api-base`, `--timeout`).

## Testes

Suíte de caixa-preta (18 cenários) usando dois servidores HTTP mock locais:

```powershell
nim c -r -d:release --mm:orc --threads:on -o:build/test_kaggle_gpu.exe tests/test_kaggle_gpu.nim
```

## Licença

MIT

## Mini IA especialista (1,58 bit)

`src/mini_ia.nim` é uma mini IA que entende somente do kaggle-gpu-nim: não conversa e não gasta cota sozinha. A partir de tempo decorrido, falhas de poll, mudança recente de status e tamanho da saída, ela ajusta o intervalo de polling do `wait` (limite 5–60 s, em volta do `--interval` configurado) e o timeout HTTP (limite 15–120 s). Pesos ternários -1/0/+1 empacotados 5 por byte; sem dados, mantém o padrão atual (10 s / 30 s).

Log persistente: ao aprender, a mini IA anexa uma linha legível em `mini_ia.log` (`ts=<epoch> entradas=<csv normalizado> ajuste=<saída> resultado=bom|ruim pesos=<hex ternário>`), para IA ou programador ler depois; ao abrir, ela relê o log e retoma os pesos da última linha válida, sem perder o que coletou ao reiniciar. Para zerar o aprendizado, apague o `mini_ia.log` (ausente ou corrompido = pesos iniciais, sem erro). Aprendizado ligado no loop do `wait`: cada poll registra se detectou mudança de status, e o desfecho complete/erro fecha o sinal.


