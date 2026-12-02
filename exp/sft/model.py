"""Verbalizer: activation -> caption. P projection + LoRA-tuned causal LM.

The ONLY input is the projected activation (soft-token prefix); no move
tokens, no prompt text — context-leakage control is structural.
"""
import json
import numpy as np
import torch
import torch.nn as nn

QWEN = 'Qwen/Qwen2.5-0.5B-Instruct'


class CharTokenizer:
    """Minimal HF-compatible char tokenizer for the tiny smoke test."""
    eos_token = '|'
    pad_token = '>'
    eos_token_id = 92   # '|' -> ord(124)-32
    pad_token_id = 62   # '>'
    vocab_size = 96     # chr(32)..chr(126)

    def _ids(self, text):
        return [ord(c) - 32 for c in text if 32 <= ord(c) <= 126]

    def __call__(self, texts, return_tensors='pt', padding=True, truncation=True,
                 max_length=None):
        ids = [self._ids(t)[: max_length - 1 if max_length else 10**6] for t in texts]
        L = max(len(x) for x in ids)
        input_ids = torch.full((len(ids), L), self.pad_token_id, dtype=torch.long)
        attn = torch.zeros(len(ids), L, dtype=torch.long)
        for i, x in enumerate(ids):
            input_ids[i, :len(x)] = torch.tensor(x)
            attn[i, :len(x)] = 1
        return {'input_ids': input_ids, 'attention_mask': attn}

    def decode(self, ids):
        return ''.join(chr(i + 32) for i in ids if 0 <= i <= 94)


class Verbalizer(nn.Module):
    def __init__(self, model_name=QWEN, d_act=512, K=16, lora_r=32, lora_alpha=64,
                 dtype=torch.bfloat16, tiny=False, grad_ckpt=False, n_queries=0,
                 proj='linear', full_ft=False):
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, get_peft_model
        self.tiny = tiny
        self.model_name = model_name
        self.proj_type = proj
        self.full_ft = full_ft
        if tiny:
            from transformers import GPT2Config, GPT2LMHeadModel
            cfg = GPT2Config(n_embd=64, n_layer=2, n_head=4, n_positions=256,
                             vocab_size=96, resid_pdrop=0.0, attn_pdrop=0.0)
            self.lm = GPT2LMHeadModel(cfg)
            self.tokenizer = CharTokenizer()
            self.eos_id = self.tokenizer.eos_token_id
        else:
            self.lm = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
        d_model = self.lm.config.hidden_size if not tiny else self.lm.config.n_embd
        self.K = K
        self.d_model = d_model
        if proj == 'mlp':
            self.P = nn.Sequential(
                nn.Linear(d_act, 2048),
                nn.GELU(),
                nn.Linear(2048, K * d_model),
            )
            self.P_norm = nn.RMSNorm(d_model)
            emb_rms = self.lm.get_input_embeddings().weight.detach().float().pow(2).mean(-1).sqrt().mean().item()
            with torch.no_grad():
                self.P_norm.weight.fill_(emb_rms)
        else:
            self.P = nn.Linear(d_act, K * d_model, bias=False)
            nn.init.normal_(self.P.weight, std=0.02)
            self.P_norm = None
        # question tokens: one learned embedding per question, placed before the
        # activation tokens (the only other input besides the activation)
        self.n_queries = n_queries
        if n_queries:
            self.Q = nn.Embedding(n_queries, d_model)
            nn.init.normal_(self.Q.weight, std=self.lm.get_input_embeddings().weight.detach().float().std().item())
        if not tiny and not full_ft:
            lcfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.05,
                              target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj',
                                              'gate_proj', 'up_proj', 'down_proj'],
                              task_type='CAUSAL_LM')
            self.lm = get_peft_model(self.lm, lcfg)
        self.eos_id = self.tokenizer.eos_token_id
        if grad_ckpt:
            # large rungs of the capacity ladder: recompute activations in backward
            self.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            self.lm.enable_input_require_grads()

    def prefix(self, x):
        """x: (B,512) RAW activations -> (B,K,d_model) soft-token prefix."""
        z = (x - self.norm_mean.to(x)) / self.norm_std.to(x)
        out = self.P(z).view(-1, self.K, self.d_model)
        if self.P_norm is not None:
            out = self.P_norm(out)
        return out

    def set_norm(self, mean, std):
        self.register_buffer('norm_mean', torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer('norm_std', torch.as_tensor(std, dtype=torch.float32))

    @property
    def prefix_len(self):
        return self.K + (1 if self.n_queries else 0)

    def soft_prefix(self, x, q=None):
        """(B,512) raw activations + optional question ids -> (B,prefix_len,d_model)."""
        parts = [self.prefix(x.float())]
        if self.n_queries:
            if q is None:
                q = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
            parts.insert(0, self.Q(q.to(x.device))[:, None, :].float())
        return torch.cat(parts, dim=1)

    def forward(self, x, cap_ids, cap_mask, q=None):
        """Teacher-forced CE on caption tokens (prefix positions are -100)."""
        B, L = cap_ids.shape
        pre = self.soft_prefix(x, q).to(self.lm_dtype())
        cap_emb = self.lm.get_input_embeddings()(cap_ids)
        inputs = torch.cat([pre, cap_emb], dim=1)
        attn = torch.cat([torch.ones(B, self.prefix_len, device=x.device, dtype=cap_mask.dtype),
                          cap_mask], dim=1)
        labels = torch.cat([torch.full((B, self.prefix_len), -100, device=x.device, dtype=torch.long),
                            cap_ids.masked_fill(cap_mask == 0, -100)], dim=1)
        out = self.lm(inputs_embeds=inputs, attention_mask=attn, labels=labels)
        return out.loss, out.logits

    def lm_dtype(self):
        p = next(self.lm.parameters())
        return p.dtype

    @torch.inference_mode()
    def generate(self, x, max_new_tokens=140, do_sample=False, temperature=1.0, top_p=1.0, q=None):
        was_training = self.lm.training
        self.lm.eval()   # no LoRA dropout while sampling
        pre = self.soft_prefix(x, q).to(self.lm_dtype())
        attn = torch.ones(x.shape[0], self.prefix_len, device=x.device, dtype=torch.long)
        kw = dict(top_p=top_p, temperature=temperature) if do_sample else {}
        seq = self.lm.generate(inputs_embeds=pre, attention_mask=attn,
                               max_new_tokens=max_new_tokens, do_sample=do_sample,
                               eos_token_id=self.eos_id,
                               pad_token_id=self.eos_id, **kw)
        if was_training:
            self.lm.train()
        texts = []
        for row in seq:
            ids = []
            for t in row.tolist():
                if t == self.eos_id:
                    break
                if t < self.tokenizer.vocab_size and t != self.tokenizer.pad_token_id:
                    ids.append(t)
            texts.append(self.tokenizer.decode(ids))
        return texts

    def generate_ids(self, x, max_new_tokens=140, do_sample=False, temperature=1.0, top_p=1.0, q=None):
        """The sampled continuation, including its first eos, mask 0 after it.

        GRPO must score exactly the tokens that were sampled: decode/re-encode
        round trips change token boundaries and silently drop the eos, so the
        policy never gets a gradient on stopping."""
        was_training = self.lm.training
        self.lm.eval()
        pre = self.soft_prefix(x, q).to(self.lm_dtype())
        attn = torch.ones(x.shape[0], self.prefix_len, device=x.device, dtype=torch.long)
        kw = dict(top_p=top_p, temperature=temperature) if do_sample else {}
        with torch.inference_mode():   # only the sampling: the ids must stay differentiable inputs
            seq = self.lm.generate(inputs_embeds=pre, attention_mask=attn,
                                   max_new_tokens=max_new_tokens, do_sample=do_sample,
                                   eos_token_id=self.eos_id, pad_token_id=self.eos_id, **kw)
        if was_training:
            self.lm.train()
        rows = seq.tolist()
        ids = torch.full((len(rows), len(rows[0])), self.eos_id, dtype=torch.long, device=seq.device)
        mask = torch.zeros_like(ids)
        for i, row in enumerate(rows):
            keep = row.index(self.eos_id) + 1 if self.eos_id in row else len(row)
            ids[i, :keep] = torch.tensor(row[:keep], dtype=torch.long, device=seq.device)
            mask[i, :keep] = 1
        return ids, mask

    def decode_ids(self, row):
        """One row of generate_ids output -> text, special tokens dropped."""
        toks = [int(t) for t in row if int(t) != self.eos_id and int(t) < self.tokenizer.vocab_size]
        if self.tiny:
            return self.tokenizer.decode(toks)
        return self.tokenizer.decode(toks, skip_special_tokens=True)

    def trainable_parameters(self):
        p_params = list(self.P.parameters()) + (list(self.P_norm.parameters()) if self.P_norm is not None else [])
        if self.n_queries:
            p_params += list(self.Q.parameters())
        if self.tiny or self.full_ft:
            return p_params + list(self.lm.parameters())
        return p_params + [p for p in self.lm.parameters() if p.requires_grad]

    def save(self, out_dir):
        import os
        os.makedirs(out_dir, exist_ok=True)
        torch.save({'P': self.P.state_dict(),
                    'P_norm': (self.P_norm.state_dict() if self.P_norm is not None else None),
                    'proj': self.proj_type, 'full_ft': self.full_ft,
                    'norm_mean': self.norm_mean, 'norm_std': self.norm_std,
                    'K': self.K, 'tiny': self.tiny,
                    'model_name': getattr(self, 'model_name', None),
                    'n_queries': self.n_queries,
                    'Q': (self.Q.state_dict() if self.n_queries else None)}, f'{out_dir}/verbalizer_P.pt')
        if not self.tiny:
            if self.full_ft:
                self.lm.save_pretrained(f'{out_dir}/lm_full')
            else:
                self.lm.save_pretrained(f'{out_dir}/adapters')

    def load(self, out_dir, is_trainable=False):
        ck = torch.load(f'{out_dir}/verbalizer_P.pt', map_location='cpu', weights_only=False)
        assert ck.get('n_queries', 0) == self.n_queries, \
            f'checkpoint has n_queries={ck.get("n_queries", 0)}, model built with {self.n_queries}'
        self.P.load_state_dict(ck['P'])
        if self.P_norm is not None and ck.get('P_norm') is not None:
            self.P_norm.load_state_dict(ck['P_norm'])
        if self.n_queries:
            self.Q.load_state_dict(ck['Q'])
        self.set_norm(ck['norm_mean'], ck['norm_std'])
        if not self.tiny:
            if ck.get('full_ft', False):
                from transformers import AutoModelForCausalLM
                dev = next(self.P.parameters()).device
                dt = self.lm_dtype()
                self.lm = AutoModelForCausalLM.from_pretrained(f'{out_dir}/lm_full', torch_dtype=dt).to(dev)
                for p in self.lm.parameters():
                    p.requires_grad_(is_trainable)
            else:
                from peft import PeftModel
                base = self.lm.unload() if hasattr(self.lm, 'unload') else self.lm
                # is_trainable=False (the default) freezes every adapter: fine for scoring,
                # but a trainer that calls load() and then updates must pass True
                self.lm = PeftModel.from_pretrained(base, f'{out_dir}/adapters',
                                                    is_trainable=is_trainable)
