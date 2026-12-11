# Gera-videos

Estudo de modelos de código aberto para geração de vídeo com IA.

## Análise: Wan 2.2 (Alibaba)

- [`analise/ANALISE.md`](analise/ANALISE.md): engenharia reversa do [Wan 2.2](https://github.com/Wan-Video/Wan2.2): VAE 3D, transformer de difusão (DiT), MoE de dois especialistas, laço de geração e custos.
- [`analise/sonda.py`](analise/sonda.py): script que roda o código original do modelo em miniatura na CPU e mede parâmetros, tokens e o agendamento de ruído.

### Rodar a sonda

```bash
git clone --depth 1 https://github.com/Wan-Video/Wan2.2.git
mkdir -p Wan2.2/analise && cp analise/sonda.py Wan2.2/analise/
pip install torch "diffusers>=0.31" easydict
cd Wan2.2 && python3 analise/sonda.py
```

O Wan 2.2 é licenciado sob Apache 2.0; este repositório não copia o código dele, apenas o importa.
