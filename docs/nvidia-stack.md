# Mapa da stack Nvidia no Kaggle (medido na Tesla T4)

Medição real da sonda `resident/nvidia_probe.nim` (preset `--nvidia-probe`),
execução `kbelludoolord/nvidia-probe` version=3 no Kaggle: parede 47,0 s,
exit 0, `status: PASS`, Nim 2.4.4 no container, artefato
`metrics_probe.json` com a evidência completa de cada linha abaixo
(arquivo encontrado, versão lida de cabeçalho/soname ou função de versão
chamada via dynlib). Nada aqui vem de documentação: presente só com
evidência medida; ausente é ausente nos caminhos padrão buscados
(33 diretórios de biblioteca, 28 de cabeçalho, listados no JSON).

**GPUs visíveis: 2× Tesla T4** (CC 7.5 / `sm_75`, 40 SMs, 15.636.037.632
bytes cada), contadas via driver (`cuDeviceGetCount=2`), NVML
(`nvmlDeviceGetCount_v2=2`) e `nvidia-smi` — o caminho T4 x2/NCCL é
viável nesta alocação.

| Biblioteca | Estado medido | Versão medida | Uso no treino ternário | Como ligar em Nim |
| :--- | :--- | :--- | :--- | :--- |
| GPUs visíveis | presente (2× Tesla T4) | CC 7.5 (`sm_75`) | data-parallel nas 2 T4; régua de SMs/memória | driver via dynlib (`cuInit`, `cuDeviceGetCount`, `cuDeviceGetName`, `cuDeviceGetAttribute`) |
| CUDA driver (`libcuda`) | presente `/usr/local/nvidia/lib64/libcuda.so.580.178.04` | 13.0 (driver 580.178.04) | contexto/módulos/graphs sem runtime; multi-GPU | dynlib `libcuda.so.1` + `symAddr`, como a sonda |
| CUDA runtime (`cudart`) | presente `/usr/local/cuda/lib64/libcudart.so.13.0.96` | 13.0 | launches, streams, memória dos kernels residentes | dynlib ou link `--passL:"-L/usr/local/cuda/lib64 -lcudart"` |
| cuBLAS | presente `/usr/local/cuda/lib64/libcublas.so.13.1.1.3` | 13.1.1 | GEMM FP16/FP32 de referência contra o `dp4a` ternário | dynlib `libcublas.so.13` (`cublasCreate_v2`, `cublasSgemm_v2` resolvidos) ou `-lcublas` |
| cuBLASLt | presente `/usr/local/cuda/lib64/libcublasLt.so.13.1.1.3` | 13.1.1 | matmul com epílogo/escala (INT8/FP16) e heurística de algoritmo | dynlib `libcublasLt.so.13` (`cublasLtMatmul`, `cublasLtGetVersion` resolvidos) ou `-lcublasLt` |
| cuDNN | presente `/usr/lib/x86_64-linux-gnu/libcudnn.so.9.14.0` | 9.14.0 | convolução/atenção de referência; backend de grafos | dynlib `libcudnn.so.9` (`cudnnCreate`, `cudnnConvolutionForward` resolvidos) |
| NCCL | presente `/usr/lib/x86_64-linux-gnu/libnccl.so.2.28.3` | 2.28.3 | all-reduce de gradientes/trits entre as 2 T4 | dynlib `libnccl.so.2` (`ncclCommInitRank`, `ncclAllReduce` resolvidos) |
| cuRAND | presente `/usr/local/cuda/lib64/libcurand.so.10.4.0.35` | 10.4.0 | ruído estocástico no device (variante C, flips) | dynlib `libcurand.so.10` (`curandCreateGenerator` resolvido) ou `-lcurand` |
| cuSOLVER | presente `/usr/local/cuda/lib64/libcusolver.so.12.0.4.66` | 12.0.4 | SVD/QR p/ análise de pesos (baixa prioridade) | dynlib `libcusolver.so.12` (`cusolverDnCreate`, `cusolverDnSgesvd` resolvidos) |
| cuSPARSE | presente `/usr/local/cuda/lib64/libcusparse.so.12.6.3.3` | 12.6.3 | SpMM se o ternário virar esparso estruturado | dynlib `libcusparse.so.12` (`cusparseCreate`, `cusparseSpMM` resolvidos) |
| cuSPARSELt | presente `.../dist-packages/nvidia/cusparselt/lib/libcusparseLt.so.0` | 0.8.0 | esparsidade 2:4 com tensor cores (T4 é sm_75: conferir suporte) | dynlib pelo caminho do pacote pip (`cusparseLtInit`, `cusparseLtMatmul` resolvidos) |
| cuFFT | presente `/usr/local/cuda/lib64/libcufft.so.12.0.0.61` | 12.0.0 | sem uso direto no treino ternário atual | dynlib `libcufft.so.12` (`cufftPlan1d` resolvido) |
| CUTLASS (cabeçalhos) | **ausente** nos 28 diretórios de cabeçalho buscados | — | GEMM templado seria o caminho p/ kernel ternário fundido | não há o que ligar: vendorizar cabeçalhos no bundle ou usar WMMA nativo do `nvcc` |
| CUB (cabeçalhos) | presente `/usr/local/cuda/include/cccl/cub/version.cuh` | macro `CUB_VERSION=300001` (bruto, sem decodificar) | reduções/scan nos kernels `.cu` | `#include <cub/cub.cuh>` com `-I/usr/local/cuda/include/cccl` no `nvcc` |
| Thrust (cabeçalhos) | presente `/usr/local/cuda/include/cccl/thrust/version.h` | não lida (macros de versão são expressões derivadas, sem literal) | algoritmos de device nos kernels `.cu` | `#include <thrust/...>` com `-I/usr/local/cuda/include/cccl` no `nvcc` |
| TensorRT | **ausente** nos 33 diretórios de biblioteca buscados | — | inferência otimizada fora do treino | não há o que ligar neste container |
| NVSHMEM | presente `.../dist-packages/nvidia/nvshmem/lib/libnvshmem_host.so.3` | soname 3 (macro de versão não lida; `nvshmem_my_pe` resolvido, `nvshmem_init` não) | comunicação GPU-GPU fina, depois do NCCL | dynlib pelo caminho do pacote pip |
| NVML | presente `/usr/local/nvidia/lib64/libnvidia-ml.so.580.178.04` | driver 580.178.04 | vigia de temperatura/clock/memória das 2 T4 | dynlib `libnvidia-ml.so.1` (`nvmlInit_v2` e contagem chamados) |
| CUDA Graphs | presente (símbolos resolvidos em cudart e driver) | via runtime/driver 13.0 | capturar o passo de treino e relançar sem overhead de launch | dynlib: `cudaGraphLaunch`/`cudaStreamBeginCapture` (runtime) ou `cuGraphLaunch` (driver) |
| nvcc (toolkit) | presente (`nvcc --version` no container) | 13.0 (release 13.0, V13.0.88) | compila os kernels residentes `sm_75` | já é o caminho dos presets residentes |

## Ordem sugerida das próximas fatias

1. **cuBLASLt** — FEITA (`--cublaslt`, `resident/cublaslt_matmul.nim`,
   Nim puro via dynlib): matmul FP16/INT8 conferido contra oráculo CPU
   e medido na T4 como régua honesta contra o streaming `I2_S_DP4A`
   (números no README). Próximo uso: epílogo/escala no treino.
2. **CUDA Graphs** — capturar o passo de treino residente; medir overhead
   de launch antes/depois.
3. **NCCL nas 2 T4** — data-parallel com all-reduce; a alocação medida tem
   2 GPUs; a próxima alocação pode ter apenas uma. Na mesma sessão, rode a
   sonda e uma pequena coletiva all-reduce com valores e soma conhecidos
   antes de treinar. Se faltarem pré-requisitos, pule a fatia sem iniciar o
   treino. A sonda de símbolos por si só não verifica comunicação.
4. **cuDNN** — convolução/atenção de referência para quando a rede sair da MLP.
5. **WMMA nativo ou CUTLASS vendorizado** — CUTLASS está ausente no
   container; ou os cabeçalhos entram no bundle (licença BSD, conferir) ou
   o kernel usa `wmma` do próprio CUDA.
6. **cuRAND** — ruído no device para a variante estocástica, sem voltar à CPU.
7. **NVML** — vigia de clock/temperatura durante treinos longos nas 2 T4.
8. **cuSPARSE/cuSPARSELt, NVSHMEM, cuSOLVER, cuFFT** — só quando uma fatia
   concreta pedir; TensorRT não existe neste container.

## Limites honestos da medição

- Ausência = não encontrado nos caminhos padrão buscados (listados no
  `metrics_probe.json`), não prova de inexistência em qualquer canto do
  disco.
- Versões com raw de função de versão no JSON: cuBLAS/cuBLASLt `130101`,
  cuDNN `91400`, NCCL `22803`, cuRAND `10400`, cuSPARSE `12603` — a versão
  da tabela é a lida dos macros de cabeçalho, conferindo com o soname.
- Thrust: cabeçalho presente, mas as macros `THRUST_*_VERSION` são
  expressões derivadas; a sonda não inventa o número. CUB: só o macro
  bruto `CUB_VERSION=300001`, sem decodificação chutada.
- NVSHMEM: presente por arquivo + dlopen + `nvshmem_my_pe`; `nvshmem_init`
  não resolveu nesta lib host — ligar de verdade exige conferir a API
  desta versão antes de usar.
- A contagem de 2 GPUs é desta alocação medida; outra execução pode
  alocar 1. O preset reporta `gpu_count` e `nccl_symbols_available`
  separadamente; `multi_gpu_nccl_viable` só fica verdadeiro com pelo menos
  duas GPUs visíveis **e** os símbolos `ncclCommInitRank` e `ncclAllReduce`
  realmente resolvidos. Isso verifica pré-requisitos, não executa uma
  coletiva NCCL nem prova desempenho de treinamento. A leitura de macros
  aceita somente literais decimais completos (opcionalmente entre parênteses
  e com comentários finais), sem inferir valores a partir de expressões.
