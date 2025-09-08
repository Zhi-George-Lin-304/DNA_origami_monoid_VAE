import json, os, math, argparse
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

PAD = -1

# ----------------------------
# Data utils
# ----------------------------
def load_honeycomb_records(path: str) -> List[Dict]:
    with open(path, "r") as f:
        data = json.load(f)
    recs = [r for r in data if r.get("lattice") == "honeycomb" and len(r.get("generators", [])) > 0 and r.get("n") is not None]
    if not recs:
        raise ValueError("No honeycomb records with available 'n' found.")
    return recs

def analyze_vocab(records: List[Dict]) -> Dict:
    # Δ range
    delta_vals = []
    n_vals = set()
    for r in records:
        n_vals.add(int(r["n"]))
        for g in r["generators"]:
            d = int(round(float(g.get("Delta", 1))))
            delta_vals.append(max(1, d))
    max_delta = int(max(delta_vals)) if delta_vals else 1
    n_list = sorted(list(n_vals))
    n2id = {n:i for i,n in enumerate(n_list)}
    id2n = {i:n for n,i in n2id.items()}
    return {
        "sym2id": {"alpha":0, "beta":1},
        "id2sym": {0:"alpha", 1:"beta"},
        "max_delta": max_delta,
        "n2id": n2id,
        "id2n": id2n,
        "n_vocab": len(n_list)
    }

def encode_generators(gens: List[Dict], sym2id: Dict, max_delta: int):
    sym_ids, delta_ids, zmod = [], [], []
    for g in gens:
        s = sym2id.get(g.get("sym","alpha"),0)
        d = max(1, min(max_delta, int(round(float(g.get("Delta",1))))))
        z = int(g.get("z", 0))
        sym_ids.append(s)
        delta_ids.append(d)
        zmod.append(z % 7)  # honeycomb layering
    return np.int64(sym_ids), np.int64(delta_ids), np.int64(zmod)

class HoneycombDataset(Dataset):
    def __init__(self, records: List[Dict], vocab: Dict, max_len: int = 256):
        self.vocab = vocab
        self.max_len = max_len
        self.samples = []
        for r in records:
            gens = r["generators"]
            sym, delt, zmod = encode_generators(gens, vocab["sym2id"], vocab["max_delta"])
            T = min(len(sym), max_len)
            # pad/truncate
            sym = np.pad(sym[:T], (0, max_len-T), constant_values=PAD)
            delt = np.pad(delt[:T], (0, max_len-T), constant_values=PAD)
            zmod = np.pad(zmod[:T], (0, max_len-T), constant_values=PAD)
            mask = (sym != PAD).astype(np.float32)

            n_id = vocab["n2id"][int(r["n"])]
            self.samples.append((sym, delt, zmod, mask, T, n_id))

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        sym, delt, zmod, mask, T, n_id = self.samples[idx]
        return (torch.from_numpy(sym),
                torch.from_numpy(delt),
                torch.from_numpy(zmod),
                torch.from_numpy(mask),
                torch.tensor(T, dtype=torch.long),
                torch.tensor(n_id, dtype=torch.long))

# ----------------------------
# Model
# ----------------------------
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

# ----------------------------
# Losses
# ----------------------------
def masked_ce_loss(logits, targets, mask):
    B, T, C = logits.shape
    loss = nn.functional.cross_entropy(
        logits.reshape(B*T, C),
        torch.clamp(targets, min=0).reshape(B*T),
        reduction="none"
    ).reshape(B, T)
    weight = ((targets != PAD).float() * mask)
    denom = weight.sum().clamp_min(1.0)
    return (loss * weight).sum() / denom

def ce_loss(logits, targets):
    return nn.functional.cross_entropy(logits, targets)

def kl_divergence(mu, logvar):
    return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

# ----------------------------
# Training & Sampling
# ----------------------------
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    records = load_honeycomb_records(args.data)
    vocab = analyze_vocab(records)
    ds = HoneycombDataset(records, vocab, max_len=args.max_len)
    n_train = int(len(ds)*0.9)
    train_ds, val_ds = torch.utils.data.random_split(ds, [n_train, len(ds)-n_train], generator=torch.Generator().manual_seed(42))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = SeqVAE(
        max_delta=vocab["max_delta"],
        n_vocab=vocab["n_vocab"],
        emb_dim=args.emb_dim, hid_dim=args.hid_dim,
        latent_dim=args.latent_dim, max_len=args.max_len
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_val = float("inf")
    Path(args.outdir).mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs+1):
        model.train()
        tr = []
        for sym, delt, zmod, mask, T, n_id in train_loader:
            sym, delt, zmod, mask, T, n_id = sym.to(device), delt.to(device), zmod.to(device), mask.to(device), T.to(device), n_id.to(device)
            opt.zero_grad()
            logits_sym, logits_delta, logits_zmod, logits_n, logits_len, mu, logvar = model(sym, delt, zmod, n_id, mask)
            loss_sym   = masked_ce_loss(logits_sym, sym, mask)
            loss_delta = masked_ce_loss(logits_delta, delt, mask)
            loss_zmod  = masked_ce_loss(logits_zmod, zmod, mask)
            # global targets
            loss_n     = ce_loss(logits_n, n_id)
            # length target in [1..max_len] -> index [0..max_len-1]
            L_idx = (T.clamp(min=1, max=args.max_len) - 1)
            loss_len   = ce_loss(logits_len, L_idx)
            kl = kl_divergence(mu, logvar)
            loss = loss_sym + loss_delta + loss_zmod + args.n_weight*loss_n + args.len_weight*loss_len + args.kl_weight*kl
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr.append(loss.item())

        # validation
        model.eval()
        with torch.no_grad():
            vals = []
            for sym, delt, zmod, mask, T, n_id in val_loader:
                sym, delt, zmod, mask, T, n_id = sym.to(device), delt.to(device), zmod.to(device), mask.to(device), T.to(device), n_id.to(device)
                logits_sym, logits_delta, logits_zmod, logits_n, logits_len, mu, logvar = model(sym, delt, zmod, n_id, mask)
                loss_sym   = masked_ce_loss(logits_sym, sym, mask)
                loss_delta = masked_ce_loss(logits_delta, delt, mask)
                loss_zmod  = masked_ce_loss(logits_zmod, zmod, mask)
                loss_n     = ce_loss(logits_n, n_id)
                L_idx = (T.clamp(min=1, max=args.max_len) - 1)
                loss_len   = ce_loss(logits_len, L_idx)
                kl = kl_divergence(mu, logvar)
                loss = loss_sym + loss_delta + loss_zmod + args.n_weight*loss_n + args.len_weight*loss_len + args.kl_weight*kl
                vals.append(loss.item())
            valm = float(np.mean(vals))
        print(f"Epoch {epoch:03d} | train {np.mean(tr):.4f} | val {valm:.4f}")

        if valm < best_val:
            best_val = valm
            ckpt = {"model": model.state_dict(), "vocab": vocab, "args": vars(args)}
            torch.save(ckpt, os.path.join(args.outdir, "vae_honeycomb_best.pt"))
    # final
    torch.save(ckpt, os.path.join(args.outdir, "vae_honeycomb_last.pt"))

def sample(args, ckpt_path, num_samples=5, out_path="samples_delta.json"):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device)
    vocab = ckpt["vocab"]; margs = ckpt["args"]
    model = SeqVAE(
        max_delta=vocab["max_delta"], n_vocab=vocab["n_vocab"],
        emb_dim=margs["emb_dim"], hid_dim=margs["hid_dim"],
        latent_dim=margs["latent_dim"], max_len=margs["max_len"]
    ).to(device)
    model.load_state_dict(ckpt["model"]); model.eval()

    out = []
    with torch.no_grad():
        for _ in range(num_samples):
            z = torch.randn(1, margs["latent_dim"], device=device)
            # predict n and length from latent (unless overridden)
            logits_n = model.n_head(z)
            if args.n_override is not None:
                if int(args.n_override) not in vocab["n2id"]:
                    raise ValueError(f"n_override={args.n_override} not in training n-set: {list(vocab['n2id'].keys())}")
                n_id = torch.tensor([vocab["n2id"][int(args.n_override)]], device=device)
            else:
                n_id = torch.argmax(logits_n, dim=-1)

            logits_len = model.len_head(z)
            if args.fixed_len is not None:
                L = int(args.fixed_len)
            else:
                L_idx = torch.argmax(logits_len, dim=-1).item()
                L = int(L_idx + 1)  # back to 1..max_len

            L = max(1, min(L, margs["max_len"]))
            # decode
            logits_sym, logits_delta, logits_zmod = model.decode(z, n_id, T=L)
            sym_ids   = torch.argmax(logits_sym, dim=-1)[0].tolist()
            delta_ids = torch.argmax(logits_delta[:, :, 1:], dim=-1)[0].tolist()
            delta_ids = [d+1 for d in delta_ids]
            zmod_ids  = torch.argmax(logits_zmod, dim=-1)[0].tolist()

            gens = []
            for t in range(L):
                s = vocab["id2sym"].get(sym_ids[t], "alpha")
                d = max(1, min(vocab["max_delta"], int(delta_ids[t])))
                zmod = int(zmod_ids[t]) % 7
                gens.append({"sym": s, "Delta": d, "z_mod7": zmod, "z": t})  # z=t is a simple placeholder

            out.append({
                "lattice": "honeycomb",
                "n": vocab["id2n"][int(n_id.item())],
                "generators": gens,
                "abs_refs": []
            })

    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {num_samples} samples to {out_path}")

# ----------------------------
# CLI
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="delta_dataset.json")
    ap.add_argument("--outdir", type=str, default="checkpoints")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--emb_dim", type=int, default=64)
    ap.add_argument("--hid_dim", type=int, default=128)
    ap.add_argument("--latent_dim", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--kl_weight", type=float, default=0.1)
    ap.add_argument("--n_weight", type=float, default=1.0)
    ap.add_argument("--len_weight", type=float, default=0.3)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--sample_only", action="store_true")
    ap.add_argument("--ckpt", type=str, default="checkpoints/vae_honeycomb_best.pt")
    ap.add_argument("--num_samples", type=int, default=5)
    ap.add_argument("--n_override", type=int, default=None, help="Force a specific n at sampling (must exist in training set).")
    ap.add_argument("--fixed_len", type=int, default=None, help="Force a specific output length at sampling.")
    ap.add_argument("--sample_out", type=str, default="samples_delta.json")
    args = ap.parse_args()

    if args.sample_only:
        sample(args, args.ckpt, args.num_samples, args.sample_out)
    else:
        train(args)
        # sample a few right after training
        ckpt_path = os.path.join(args.outdir, "vae_honeycomb_best.pt")
        if os.path.exists(ckpt_path):
            sample(args, ckpt_path, args.num_samples, args.sample_out)

if __name__ == "__main__":
    main()
