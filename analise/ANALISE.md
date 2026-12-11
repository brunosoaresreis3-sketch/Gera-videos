# Engenharia reversa do Wan 2.2 (Alibaba): como ele gera vídeo

Repositório: `github.com/Wan-Video/Wan2.2` (Apache 2.0), clonado em `/home/user/repos/Wan2.2`.
Os números abaixo foram medidos rodando o código real do modelo (`analise/sonda.py`), não tirados do README.

## 1. Visão geral: 3 peças + um laço

```
prompt ──► T5 (umT5-XXL) ──► embeddings de texto [512 × 4096]
                                    │ (cross-attention)
ruído gaussiano ──► DiT (transformer de difusão) × N passos ──► latente limpo ──► VAE decoder ──► vídeo RGB
         (no espaço latente comprimido)
```

| Peça | Arquivo | Papel |
|---|---|---|
| Codificador de texto | `wan/modules/t5.py` | umT5-XXL (multilíngue, entende português/chinês). Prompt → 512 tokens × 4096 dims. |
| VAE de vídeo 3D | `wan/modules/vae2_1.py`, `vae2_2.py` | Comprime/descomprime o vídeo. Convoluções 3D **causais** (cada frame só “vê” o passado). |
| DiT | `wan/modules/model.py` (546 linhas!) | O “cérebro”: prevê como remover o ruído do latente. |
| Amostrador | `wan/utils/fm_solvers*.py` | Flow Matching com solver UniPC ou DPM++. |
| Pipelines | `wan/text2video.py`, `image2video.py`, `textimage2video.py`, `speech2video.py`, `animate.py` | Amarram tudo. |

## 2. O VAE: por que dá pra gerar vídeo numa GPU

- **Wan 2.1 VAE** (usado pelos modelos 14B): compressão `4×8×8` (tempo × altura × largura), 16 canais.
- **Wan 2.2 VAE** (usado pelo 5B): primeiro faz *pixel-unshuffle* 2×2 (`patchify`), depois comprime 4×8×8 → total **4×16×16**, 48 canais. É o truque que deixa o 5B rodar 720p numa GPU doméstica.
- Por isso o número de frames é sempre **4n+1** (81, 121): o 1º frame é codificado sozinho (vira “imagem”), os demais em blocos de 4 com cache causal (`encode()` em `vae2_2.py:783`). Isso também permite tratar uma imagem como vídeo de 1 frame — base do image-to-video.

## 3. O DiT, bloco a bloco (`model.py`)

1. **Patch embedding**: `Conv3d` com kernel/stride `(1,2,2)` → cada pedaço 1×2×2 do latente vira 1 token.
2. **40 blocos idênticos** (14B) ou 30 (5B), cada um com:
   - **Self-attention 3D completa** entre todos os tokens de todos os frames (é aqui que nasce a coerência temporal). Q e K passam por RMSNorm (*qk_norm*).
   - **RoPE 3D**: as dimensões de cada cabeça são divididas em 3 fatias — tempo, altura, largura — cada uma com sua rotação (`rope_apply`). O modelo sabe “onde e quando” está cada token sem embedding de posição aprendido.
   - **Cross-attention** com o texto do T5 (é assim que o prompt manda).
   - **FFN** com GELU.
   - **Modulação adaLN**: o passo de tempo *t* vira 6 vetores (shift/scale/gate × atenção e FFN) que modulam o bloco. Diferente do DiT original, a projeção do tempo é **compartilhada** entre blocos (`time_projection`) e cada bloco só soma um viés aprendido (`self.modulation`), o que economiza muitos parâmetros.
3. **Head** zerada no início (verificado: saída = 0 no init), depois *unpatchify* via `einsum`.

Medido com o código real:

| Modelo | Parâmetros | Por bloco | Peso em bf16 |
|---|---|---|---|
| T2V/I2V A14B — **cada** especialista | 14,29 B | 351 M | 26,6 GiB |
| TI2V 5B | 5,00 B | 164 M | 9,3 GiB |

## 4. A grande novidade do 2.2: MoE de dois especialistas

Não é um MoE de tokens como nos LLMs. São **dois DiTs 14B completos** (`high_noise_model` e `low_noise_model`), e o pipeline troca de um para o outro **no tempo**:

```python
# text2video.py
if t.item() >= boundary:   # boundary = 0.875 * 1000
    model = high_noise_model   # define layout, composição, movimento
else:
    model = low_noise_model    # refina detalhes e textura
```

- 27 B de parâmetros no total, mas só 14 B ativos por passo → custo de um 14B, capacidade maior.
- Com 40 passos e `shift=12`, medi **26 passos no especialista de ruído alto e 14 no de ruído baixo**: o shift alto concentra o esforço na fase de estrutura.
- Cada especialista tem sua própria força de CFG: `(3.0 baixo, 4.0 alto)`.
- Com `offload_model=True`, o especialista inativo vai para a CPU, então só ~27 GiB de pesos ficam na GPU por vez.

## 5. O laço de geração (flow matching + CFG)

```python
latente = ruído(seed)
for t in timesteps:                                       # 40–50 passos
    v_cond   = dit(latente, t, texto)
    v_uncond = dit(latente, t, prompt_negativo)
    v = v_uncond + cfg * (v_cond - v_uncond)             # classifier-free guidance
    latente = solver.step(v, t, latente)                  # UniPC
video = vae.decode(latente)
```

- É **flow matching**: o modelo prevê uma *velocidade* (direção ruído → dado), não o ruído em si.
- Agendamento: `sigma' = shift·σ / (1 + (shift-1)·σ)`. Quanto maior o shift, mais passos em ruído alto.
- Duas chamadas do DiT por passo (com/sem prompt) → 80 forwards de 14B para um vídeo.
- O **prompt negativo padrão** fica hard-coded em chinês em `shared_config.py` (“cores saturadas, superexposto, estático, dedos extras, três pernas, andando de costas…”).

## 6. Image-to-video no 5B: um truque elegante

Em `textimage2video.py` não existe encoder de imagem separado. A imagem é codificada pelo VAE como o **1º frame latente** e uma máscara (`masks_like`) faz:
- o 1º frame recebe **timestep 0** (“já está limpo”), os outros o *t* atual — o timestep é **por token**, não por vídeo;
- a cada passo, o 1º frame é re-substituído pela imagem: `latent = (1-mask)*imagem + mask*latent`.

Assim o mesmo modelo faz T2V e I2V. (O I2V-A14B, ao contrário, concatena a imagem como canais extras — o `y` no `forward`.)

## 7. Onde está o custo (e por que precisa de GPU grande)

| Cenário | Latente | Tokens na atenção |
|---|---|---|
| A14B 720p, 81 frames | [16, 21, 90, 160] | **75.600** |
| A14B 480p, 81 frames | [16, 21, 60, 104] | 32.760 |
| TI2V-5B 720p, 121 frames | [48, 31, 44, 80] | 27.280 |

A self-attention é quadrática: 75 mil tokens ≈ 5,7 bilhões de pares por camada, por cabeça. Por isso:
- o código **exige** FlashAttention 2/3 (`attention.py` dá `assert` em CUDA);
- existe *sequence parallel* (Ulysses) em `wan/distributed/` para dividir os tokens entre várias GPUs;
- o 5B, com o VAE 4×16×16, chega a 720p com ~3× menos tokens que o 14B.

## 8. Resumo em uma frase

Wan 2.2 = **T5 multilíngue** + **VAE 3D causal** + **DiT com RoPE 3D e adaLN compartilhado**, treinado com **flow matching**, e no 14B dividido em **dois especialistas por faixa de ruído**. Não há nada de exótico: o resultado vem de escala, dados e desses truques de eficiência.

## Como reproduzir esta análise

```bash
pip install torch "diffusers>=0.31" easydict
python3 analise/sonda.py
```

A sonda importa o `model.py` original, troca o FlashAttention por atenção padrão do PyTorch e roda na CPU. Não precisa de GPU nem baixar os pesos (os modelos grandes são instanciados no dispositivo `meta`).
