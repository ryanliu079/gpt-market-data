"""GPT with extra continuous inputs added to the token embedding (M4b).

x_t = wte(token_t) + wpe(t) + W_aux @ f_t, where f_t holds the selected
features of day t. W_aux starts at zero, so at initialisation the model is
exactly the returns-only GPT and any gain has to be learned. With no features
selected this is the plain GPT from model.py.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import GPT, GPTConfig


@dataclass
class GPTAuxConfig(GPTConfig):
    n_aux: int = 0  # number of feature columns fed to the model


class GPTAux(GPT):
    def __init__(self, config: GPTAuxConfig):
        super().__init__(config)
        self.aux_proj = nn.Linear(config.n_aux, config.n_embd, bias=False) if config.n_aux else None
        if self.aux_proj is not None:
            nn.init.zeros_(self.aux_proj.weight)

    def forward(self, idx, aux=None, targets=None):
        b, t = idx.size()
        assert t <= self.config.block_size
        pos = torch.arange(0, t, dtype=torch.long, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)
        if self.aux_proj is not None:
            x = x + self.aux_proj(aux)
        x = self.transformer.drop(x)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        return logits, loss
