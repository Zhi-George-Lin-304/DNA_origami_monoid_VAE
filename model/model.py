import torch
import torch.nn as nn


class SeqVAE(nn.Module):
    def __init__(self, max_delta:int, n_vocab:int, sym_vocab:int=2, zmod_vocab:int=7,
                 emb_dim:int=64, hid_dim:int=128, latent_dim:int=32, max_len:int=256):
        super().__init__()
        self.max_len = max_len
        self.n_vocab = n_vocab

        # token embeddings
        self.sym_emb   = nn.Embedding(sym_vocab, emb_dim)
        self.delta_emb = nn.Embedding(max_delta+1, emb_dim)  # classes 1..max_delta
        self.zmod_emb  = nn.Embedding(zmod_vocab, emb_dim)
        # n embedding
        self.n_emb     = nn.Embedding(n_vocab, emb_dim)

        # encoder
        self.enc_lstm = nn.LSTM(input_size=emb_dim*4, hidden_size=hid_dim, num_layers=1,
                                batch_first=True, bidirectional=True)
        self.to_mu     = nn.Linear(hid_dim*2, latent_dim)
        self.to_logvar = nn.Linear(hid_dim*2, latent_dim)

        # decoder conditioning
        self.latent_to_dec = nn.Linear(latent_dim, hid_dim)
        self.n_to_dec      = nn.Linear(emb_dim, hid_dim)
        self.pos_emb       = nn.Embedding(max_len, hid_dim)
        self.dec_lstm      = nn.LSTM(input_size=hid_dim, hidden_size=hid_dim, num_layers=1, batch_first=True)

        # per-position heads
        self.out_sym   = nn.Linear(hid_dim, sym_vocab)
        self.out_delta = nn.Linear(hid_dim, max_delta+1)  # class 0 unused
        self.out_zmod  = nn.Linear(hid_dim, zmod_vocab)

        # global heads (from latent): predict n and length
        self.n_head    = nn.Linear(latent_dim, n_vocab)          # CE over n classes
        self.len_head  = nn.Linear(latent_dim, max_len)          # CE over {1..max_len}; we'll offset by -1

    def encode(self, sym_ids, delta_ids, zmod_ids, n_id, mask):
        B, T = sym_ids.shape
        tok = torch.cat([
            self.sym_emb(torch.clamp(sym_ids, min=0)),
            self.delta_emb(torch.clamp(delta_ids, min=0)),
            self.zmod_emb(torch.clamp(zmod_ids, min=0)),
            self.n_emb(n_id).unsqueeze(1).expand(B, T, -1)  # condition every token on n
        ], dim=-1)
        tok = tok * mask.unsqueeze(-1)
        enc_out, _ = self.enc_lstm(tok)
        masked = enc_out * mask.unsqueeze(-1)
        denom = (mask.sum(dim=1, keepdim=True) + 1e-6)
        pooled = masked.sum(dim=1) / denom  # (B, 2*H)
        mu, logvar = self.to_mu(pooled), self.to_logvar(pooled)
        return mu, logvar

    def reparam(self, mu, logvar):
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        return mu + eps*std

    def decode(self, z, n_id, T):
        B = z.size(0)
        base = self.latent_to_dec(z).unsqueeze(1)                    # (B,1,H)
        nvec = self.n_to_dec(self.n_emb(n_id)).unsqueeze(1)          # (B,1,H)
        positions = torch.arange(T, device=z.device).unsqueeze(0).expand(B, T)
        pos = self.pos_emb(positions)                                # (B,T,H)
        dec_in = base + nvec + pos
        dec_out, _ = self.dec_lstm(dec_in)
        return self.out_sym(dec_out), self.out_delta(dec_out), self.out_zmod(dec_out)

    def forward(self, sym_ids, delta_ids, zmod_ids, n_id, mask):
        mu, logvar = self.encode(sym_ids, delta_ids, zmod_ids, n_id, mask)
        z = self.reparam(mu, logvar)
        logits_sym, logits_delta, logits_zmod = self.decode(z, n_id, T=sym_ids.size(1))
        # global predictions
        logits_n   = self.n_head(z)
        logits_len = self.len_head(z)  # predicts 1..max_len by mapping target L->index L-1
        return logits_sym, logits_delta, logits_zmod, logits_n, logits_len, mu, logvar