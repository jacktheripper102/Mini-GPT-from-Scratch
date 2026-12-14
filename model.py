"""MiniGPT: a small decoder-only transformer (~14M params with the default config)."""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 8192
    block_size: int = 256      # context length
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1
    bias: bool = False         # no biases in Linear/LayerNorm: slightly faster, same quality


class LayerNorm(nn.Module):
    def __init__(self, dim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.proj.is_residual_out = True
        self.dropout = cfg.dropout
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x, kv_cache=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, nh, T, hs)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        if kv_cache is not None:
            # Generation only: reuse the keys/values of earlier tokens instead of recomputing them.
            if "k" in kv_cache:
                assert T == 1, "with a filled cache, feed one new token at a time"
                k = torch.cat((kv_cache["k"], k), dim=2)
                v = torch.cat((kv_cache["v"], v), dim=2)
            kv_cache["k"], kv_cache["v"] = k, v
        # Causal mask when queries and keys cover the same positions (training, or the first
        # pass over the prompt). A single new token may look at every cached position.
        is_causal = q.size(2) == k.size(2)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=is_causal, dropout_p=self.dropout if self.training else 0.0
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.proj.is_residual_out = True
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = LayerNorm(cfg.n_embd, cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = LayerNorm(cfg.n_embd, cfg.bias)
        self.mlp = MLP(cfg)

    def forward(self, x, kv_cache=None):
        x = x + self.attn(self.ln1(x), kv_cache)
        x = x + self.mlp(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = LayerNorm(cfg.n_embd, cfg.bias)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            std = 0.02
            if getattr(m, "is_residual_out", False):  # GPT-2 scaled init for residual projections
                std /= math.sqrt(2 * self.cfg.n_layer)
            nn.init.normal_(m.weight, mean=0.0, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding=False):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.pos_emb.weight.numel()
        return n

    def forward(self, idx, targets=None, kv_cache=None, start_pos=0):
        """kv_cache (generation only): a list with one dict per layer, filled in as tokens are fed.
        start_pos: position of idx[:, 0] in the sequence, needed when feeding tokens after a cache."""
        B, T = idx.shape
        assert start_pos + T <= self.cfg.block_size, (
            f"sequence length {start_pos + T} > block_size {self.cfg.block_size}"
        )
        pos = torch.arange(start_pos, start_pos + T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for i, block in enumerate(self.blocks):
            x = block(x, None if kv_cache is None else kv_cache[i])
        x = self.ln_f(x)
        if targets is None:
            return self.lm_head(x[:, [-1], :]), None  # only last position at inference
        logits = self.lm_head(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        return logits, loss

    def configure_optimizer(self, weight_decay, lr, betas, device_type):
        # decay 2D weights (matmuls, embeddings); don't decay norms/biases
        params = [p for p in self.parameters() if p.requires_grad]
        decay = [p for p in params if p.dim() >= 2]
        no_decay = [p for p in params if p.dim() < 2]
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        fused = device_type == "cuda"
        return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=fused)

    @staticmethod
    def _sample(logits, temperature, top_k, top_p):
        """Pick the next token from last-position logits of shape (B, vocab)."""
        if temperature == 0:
            return logits.argmax(dim=-1, keepdim=True)
        logits = logits / temperature
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("inf")
        if top_p is not None:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True)
            cum = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            remove = cum - F.softmax(sorted_logits, dim=-1) > top_p
            sorted_logits[remove] = -float("inf")
            logits = torch.full_like(logits, -float("inf")).scatter(1, sorted_idx, sorted_logits)
        return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)

    @torch.inference_mode()
    def generate_stream(self, idx, max_new_tokens, temperature=0.8, top_k=None, top_p=None,
                        eos_id=None, use_cache=True):
        """Like generate(), but yields each new token (a (B, 1) tensor) as soon as it is chosen.

        With use_cache=True, earlier tokens' keys/values are kept, so each step only runs the
        model on the one new token. Once the text is longer than block_size the model has to
        slide its window, so it then recomputes the last block_size tokens each step, exactly
        as the uncached version does.
        """
        block_size = self.cfg.block_size
        cache = None
        for _ in range(max_new_tokens):
            T = idx.size(1)
            if not use_cache or T > block_size:
                cache = None
                logits, _ = self(idx[:, -block_size:])
            elif cache is None:  # first step: run the whole prompt once and fill the cache
                cache = [{} for _ in self.blocks]
                logits, _ = self(idx, kv_cache=cache)
            else:  # later steps: only the newest token
                logits, _ = self(idx[:, -1:], kv_cache=cache, start_pos=T - 1)
            next_id = self._sample(logits[:, -1, :], temperature, top_k, top_p)
            idx = torch.cat((idx, next_id), dim=1)
            yield next_id
            if eos_id is not None and (next_id == eos_id).all():
                break

    @torch.inference_mode()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=None, top_p=None, eos_id=None,
                 use_cache=True):
        """Returns idx with the new tokens appended (same as before; now uses the KV cache)."""
        new = list(self.generate_stream(idx, max_new_tokens, temperature, top_k, top_p, eos_id, use_cache))
        return torch.cat([idx, *new], dim=1)


if __name__ == "__main__":
    m = MiniGPT(GPTConfig())
    print(f"MiniGPT parameters: {m.num_params() / 1e6:.2f}M")
