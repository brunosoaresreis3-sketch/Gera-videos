"""Sonda de engenharia reversa do Wan 2.2: roda o DiT real em miniatura na CPU,
conta os parâmetros das configs oficiais e reproduz o agendamento de ruído.
Uso: python3 analise/sonda.py   (a partir da raiz do repositório)"""
import importlib.util, math, sys, types, pathlib
import numpy as np, torch, torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Pacotes falsos para importar só model.py, sem T5/VAE/flash_attn.
for name in ("wan", "wan.modules"):
    m = types.ModuleType(name); m.__path__ = []; sys.modules[name] = m

def sdpa_attention(q, k, v, k_lens=None, window_size=(-1, -1), **_):
    # Substitui flash_attn (só CUDA) por atenção padrão; respeita k_lens como máscara.
    q, k, v = (t.transpose(1, 2).float() for t in (q, k, v))  # [B,N,L,D]
    mask = None
    if k_lens is not None:
        mask = torch.arange(k.size(2))[None, :] < k_lens[:, None]
        mask = mask[:, None, None, :]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2)

att = types.ModuleType("wan.modules.attention"); att.flash_attention = sdpa_attention
sys.modules["wan.modules.attention"] = att
spec = importlib.util.spec_from_file_location("wan.modules.model", ROOT / "wan/modules/model.py")
model_mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = model_mod
spec.loader.exec_module(model_mod)
WanModel = model_mod.WanModel

print("== 1. Forward do DiT real em miniatura (CPU) ==")
torch.manual_seed(0)
tiny = WanModel(dim=128, ffn_dim=256, num_heads=4, num_layers=2, text_dim=64, in_dim=16, out_dim=16).eval()
lat = torch.randn(16, 6, 8, 8)            # [C, F_lat, H_lat, W_lat]
seq_len = 6 * (8 // 2) * (8 // 2)         # patch (1,2,2) -> 96 tokens
ctx = [torch.randn(7, 64)]                # 7 tokens de texto
with torch.no_grad():
    out = tiny([lat], t=torch.tensor([500.]), context=ctx, seq_len=seq_len)[0]
print(f"entrada {tuple(lat.shape)} -> saída {tuple(out.shape)}; tokens={seq_len}")
assert out.shape == lat.shape
print("saída é zero no init (head zerada):", bool(out.abs().max() == 0))

print("\n== 2. Parâmetros das configs oficiais (instanciado em 'meta', sem memória) ==")
cfgs = {
  "T2V/I2V A14B (cada especialista)": dict(dim=5120, ffn_dim=13824, num_heads=40, num_layers=40, in_dim=16, out_dim=16),
  "TI2V 5B": dict(dim=3072, ffn_dim=14336, num_heads=24, num_layers=30, in_dim=48, out_dim=48),
}
for nome, c in cfgs.items():
    with torch.device("meta"):
        m = WanModel(**c)
    n = sum(p.numel() for p in m.parameters())
    blk = sum(p.numel() for p in m.blocks[0].parameters())
    print(f"{nome:34s} {n/1e9:6.2f} B params | {blk/1e6:6.1f} M por bloco | {n*2/2**30:5.1f} GiB em bf16")

print("\n== 3. Tamanho da sequência (o que custa VRAM) ==")
def seq(frames, w, h, stride, patch=(1, 2, 2)):
    f = (frames - 1) // stride[0] + 1
    return f, h // stride[1], w // stride[2], f * (h // stride[1] // patch[1]) * (w // stride[2] // patch[2])
for nome, fr, w, h, st, ch in [("A14B 720p 81 frames", 81, 1280, 720, (4, 8, 8), 16),
                               ("A14B 480p 81 frames", 81, 832, 480, (4, 8, 8), 16),
                               ("TI2V-5B 720p 121 frames", 121, 1280, 704, (4, 16, 16), 48)]:
    f, hl, wl, L = seq(fr, w, h, st)
    print(f"{nome:26s} latente [{ch},{f},{hl},{wl}] -> {L:,} tokens")

print("\n== 4. Agendamento de ruído e troca de especialista (MoE) ==")
steps, shift, boundary = 40, 12.0, 0.875
s = np.linspace(1, 0, steps + 1)[:steps]
sig = shift * s / (1 + (shift - 1) * s)
t = sig * 1000
alto = int((t >= boundary * 1000).sum())
print(f"40 passos, shift=12: {alto} passos no especialista de RUÍDO ALTO (t>=875), {steps-alto} no de RUÍDO BAIXO")
print("primeiros t:", np.round(t[:5]).astype(int).tolist(), "... últimos:", np.round(t[-3:]).astype(int).tolist())
