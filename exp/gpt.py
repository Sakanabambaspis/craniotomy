import math
import torch
import torch.nn as nn
from torch.nn import functional as F

class LayerNorm(nn.Module):
    def __init__(self, ndim, bias=False):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None
    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg['n_embd'] % cfg['n_head'] == 0
        self.n_head = cfg['n_head']
        self.n_embd = cfg['n_embd']
        self.c_attn = nn.Linear(cfg['n_embd'], 3 * cfg['n_embd'], bias=cfg.get('bias', False))
        self.c_proj = nn.Linear(cfg['n_embd'], cfg['n_embd'], bias=cfg.get('bias', False))
    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)

class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.c_fc = nn.Linear(cfg['n_embd'], 4 * cfg['n_embd'], bias=cfg.get('bias', False))
        self.c_proj = nn.Linear(4 * cfg['n_embd'], cfg['n_embd'], bias=cfg.get('bias', False))
    def forward(self, x):
        return self.c_proj(F.gelu(self.c_fc(x)))

class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln_1 = LayerNorm(cfg['n_embd'], cfg.get('bias', False))
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = LayerNorm(cfg['n_embd'], cfg.get('bias', False))
        self.mlp = MLP(cfg)
    def forward(self, x, return_resid=False):
        x = x + self.attn(self.ln_1(x))
        if return_resid: resid_mid = x
        x = x + self.mlp(self.ln_2(x))
        return (x, resid_mid) if return_resid else x

class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg['vocab_size'], cfg['n_embd'])
        self.wpe = nn.Embedding(cfg['block_size'], cfg['n_embd'])
        self.h = nn.ModuleList([Block(cfg) for _ in range(cfg['n_layer'])])
        self.ln_f = LayerNorm(cfg['n_embd'], cfg.get('bias', False))
        self.lm_head = nn.Linear(cfg['n_embd'], cfg['vocab_size'], bias=False)
        self.lm_head.weight = self.wte.weight

    @classmethod
    def from_ckpt(cls, path):
        ck = torch.load(path, map_location='cpu', weights_only=False)
        cfg = ck['model_args']
        m = cls(cfg)
        sd = {}
        for k, v in ck['model'].items():
            k = k.replace('_orig_mod.', '')
            if k.startswith('transformer.'):
                k = k[len('transformer.'):]
            sd[k] = v
        missing, unexpected = m.load_state_dict(sd, strict=False)
        assert not unexpected, unexpected[:5]
        assert set(missing) <= {'lm_head.weight'}, missing[:5]
        m.eval()
        return m

    def forward(self, idx, capture_layers=None, capture_positions=None):
        """Returns logits and optionally hidden states.
        capture_layers: list of layer indices (0-based) whose resid_post is captured.
        capture_positions: [B, K] long tensor of positions to gather (or None -> all).
        """
        B, T = idx.size()
        assert T <= self.cfg['block_size']
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        caps = {}
        for li, block in enumerate(self.h):
            want = capture_layers is not None and li in capture_layers
            if want:
                x, resid_mid = block(x, return_resid=True)
                caps[li] = x if capture_positions is None else torch.gather(
                    x, 1, capture_positions.unsqueeze(-1).expand(-1, -1, x.size(-1)))
            else:
                x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits, caps

    def forward_kv(self, idx, past=None, start=0):
        """forward() with an explicit KV cache, for incremental decoding.

        idx: (B,T) NEW tokens only. past: the kv list returned by an earlier call,
        covering positions [0, start). start: absolute position of idx[:, 0].
        Returns (logits, kv) with kv covering [0, start+T). The tensors in `past`
        are never modified, so a caller can keep one and branch several
        continuations from it.
        """
        B, T = idx.size()
        C = self.cfg['n_embd']
        nh = self.cfg['n_head']
        assert start + T <= self.cfg['block_size']
        x = self.wte(idx) + self.wpe(torch.arange(start, start + T, device=idx.device))
        kvs = []
        for li, block in enumerate(self.h):
            q, k, v = block.attn.c_attn(block.ln_1(x)).split(C, dim=2)
            q = q.view(B, T, nh, C // nh).transpose(1, 2)
            k = k.view(B, T, nh, C // nh).transpose(1, 2)
            v = v.view(B, T, nh, C // nh).transpose(1, 2)
            if past is not None:
                k = torch.cat([past[li][0], k], dim=2)
                v = torch.cat([past[li][1], v], dim=2)
            kvs.append((k, v))
            # query i (absolute position start+i) may attend keys [0, start+i]
            S = k.size(2) - T
            allowed = torch.arange(S + T, device=idx.device)[None, :] <= (start + torch.arange(T, device=idx.device))[:, None]
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
            y = y.transpose(1, 2).contiguous().view(B, T, C)
            x = x + block.attn.c_proj(y)
            x = x + block.mlp(block.ln_2(x))
        return self.lm_head(self.ln_f(x)), kvs

if __name__ == '__main__':
    import os, sys, time
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from paths import DATA_DIR
    torch.set_num_threads(12)
    m = GPT.from_ckpt(str(DATA_DIR / 'ckpt8.pt'))
    n = sum(p.numel() for p in m.parameters())
    print(f'params {n/1e6:.2f}M')
    for B, T in [(32, 80), (128, 80)]:
        idx = torch.randint(0, 32, (B, T))
        t0 = time.time()
        with torch.inference_mode():
            for _ in range(3):
                logits, caps = m(idx, capture_layers=[0, 3, 7])
        dt = (time.time() - t0) / 3
        print(f'B={B} T={T}: {dt:.2f}s / batch -> {B*T/dt:,.0f} tok/s')
