import json, os, math, random, argparse
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ----------------------------
# Data utilities
# ----------------------------
PAD = -1  # padding marker for sym/delta/zmod fields

def load_honeycomb_records(path: str) -> List[Dict]:
    with open(path, "r") as f:
        data = json.load(f)
    # keep honeycomb only and non-empty generators
    records = [r for r in data if r.get("lattice") == "honeycomb" and len(r.get("generators", [])) > 0]
    if not records:
        raise ValueError("No honeycomb records found. Check your dataset or detection.")
    return records

def analyze_vocab(records: List[Dict]) -> Dict:
    # sym ∈ {alpha, beta}
    delta_vals = []
    for r in records:
        for g in r["generators"]:
            if "Delta" in g and isinstance(g["Delta"], int):
                delta_vals.append(g["Delta"])
            else:
                # be robust to float or missing
                delta_vals.append(int(round(float(g["Delta"]))))
    max_delta = int(max(delta_vals)) if delta_vals else 1
    return {
        "sym2id": {"alpha": 0, "beta": 1},
        "id2sym": {0: "alpha", 1: "beta"},
        "max_delta": max_delta
    }

def encode_generators(gens: List[Dict], sym2id: Dict, max_delta: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return arrays of shape (T,) for sym_ids, delta_ids, zmod7_ids
    - sym_ids: 0/1
    - delta_ids: in [1..max_delta] capped
    - zmod7_ids: in [0..6] from z % 7
    """
    sym_ids, delta_ids, zmod_ids = [], [], []
    for g in gens:
        s = sym2id.get(g["sym"], 0)
        d = int(g.get("Delta", 1))
        d = max(1, min(max_delta, d))
        z = int(g.get("z", 0))
        zmod = z % 7  # honeycomb layering
        sym_ids.append(s)
        delta_ids.append(d)
        zmod_ids.append(zmod)
    return np.array(sym_ids, dtype=np.int64), np.array(delta_ids, dtype=np.int64), np.array(zmod_ids, dtype=np.int64)

class HoneycombDataset(Dataset):
    def __init__(self, records: List[Dict], vocab: Dict, max_len: int = 256):
        self.vocab = vocab
        self.max_len = max_len
        self.samples = []
        for r in records:
            gens = r["generators"]
            sym, delt, zmod = encode_generators(gens, vocab["sym2id"], vocab["max_delta"])
            # truncate or pad
            T = min(len(sym), max_len)
            sym = sym[:T]; delt = delt[:T]; zmod = zmod[:T]
            padlen = max_len - T
            if padlen > 0:
                sym = np.pad(sym, (0, padlen), constant_values=PAD)
                delt = np.pad(delt, (0, padlen), constant_values=PAD)
                zmod = np.pad(zmod, (0, padlen), constant_values=PAD)
            self.samples.append((sym, delt, zmod, T))
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        sym, delt, zmod, T = self.samples[idx]
        # mask: 1 for valid tokens, 0 for pad
        mask = (sym != PAD).astype(np.float32)
        return (
            torch.from_numpy(sym),
            torch.from_numpy(delt),
            torch.from_numpy(zmod),
            torch.from_numpy(mask),
            torch.tensor(T, dtype=torch.int64),
        )

# ----------------------------
# Model: LSTM-VAE (sequence-to-sequence, non-autoregressive decoding)
# ----------------------------
class SeqVAE(nn.Module):
    def __init__(self, max_delta:int, sym_vocab:int=2, zmod_vocab:int=7,
                 emb_dim:int=64, hid_dim:int=128, latent_dim:int=32, max_len:int=256):
        super().__init__()
        self.max_len = max_len
        # Embeddings
        self.sym_emb = nn.Embedding(sym_vocab, emb_dim)      # ignore PAD at loss time
        self.delta_emb = nn.Embedding(max_delta+1, emb_dim)  # delta ids in [1..max_delta]
        self.zmod_emb = nn.Embedding(zmod_vocab, emb_dim)

        # Encoder LSTM over concatenated embeddings
        self.enc_lstm = nn.LSTM(input_size=emb_dim*3, hidden_size=hid_dim, num_layers=1, batch_first=True, bidirectional=True)
        self.to_mu = nn.Linear(hid_dim*2, latent_dim)
        self.to_logvar = nn.Linear(hid_dim*2, latent_dim)

        # Decoder: latent -> per-position context + MLP heads
        self.latent_to_dec = nn.Linear(latent_dim, hid_dim)
        self.dec_pos_emb = nn.Embedding(max_len, hid_dim)  # position embeddings
        self.dec_lstm = nn.LSTM(input_size=hid_dim, hidden_size=hid_dim, num_layers=1, batch_first=True)

        # Output heads (classifiers)
        self.out_sym = nn.Linear(hid_dim, sym_vocab)
        self.out_delta = nn.Linear(hid_dim, max_delta+1)   # index 0 unused; we'll mask it
        self.out_zmod = nn.Linear(hid_dim, zmod_vocab)

    def encode(self, sym_ids, delta_ids, zmod_ids, mask):
        # Replace PAD with zeros in embeddings by masking after concat
        emb = torch.cat([
            self.sym_emb(torch.clamp(sym_ids, min=0)),
            self.delta_emb(torch.clamp(delta_ids, min=0)),
            self.zmod_emb(torch.clamp(zmod_ids, min=0)),
        ], dim=-1)  # (B, T, 3*emb_dim)
        # pack with mask? Simpler: just multiply by mask
        emb = emb * mask.unsqueeze(-1)
        enc_out, _ = self.enc_lstm(emb)
        # mean-pool with mask
        masked = enc_out * mask.unsqueeze(-1)
        denom = (mask.sum(dim=1, keepdim=True) + 1e-6)
        pooled = masked.sum(dim=1) / denom  # (B, 2*hid_dim)
        mu = self.to_mu(pooled)
        logvar = self.to_logvar(pooled)
        return mu, logvar

    def reparam(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, T=None):
        B = z.size(0)
        if T is None:
            T = self.max_len
        # repeat latent across positions + add positional embeddings
        base = self.latent_to_dec(z).unsqueeze(1)  # (B,1,H)
        positions = torch.arange(T, device=z.device).unsqueeze(0).expand(B, T)
        pos_emb = self.dec_pos_emb(positions)      # (B,T,H)
        dec_in = base + pos_emb
        dec_out, _ = self.dec_lstm(dec_in)         # (B,T,H)
        logits_sym = self.out_sym(dec_out)
        logits_delta = self.out_delta(dec_out)
        logits_zmod = self.out_zmod(dec_out)
        return logits_sym, logits_delta, logits_zmod

    def forward(self, sym_ids, delta_ids, zmod_ids, mask):
        mu, logvar = self.encode(sym_ids, delta_ids, zmod_ids, mask)
        z = self.reparam(mu, logvar)
        logits_sym, logits_delta, logits_zmod = self.decode(z, T=sym_ids.size(1))
        return logits_sym, logits_delta, logits_zmod, mu, logvar

# ----------------------------
# Loss
# ----------------------------
def masked_ce_loss(logits, targets, mask, ignore_index=PAD, valid_class_start=0):
    """
    logits: (B,T,C), targets: (B,T), mask: (B,T)
    ignores positions where targets==PAD
    Optionally, you can mask class 0 if it's unused (for delta head).
    """
    B, T, C = logits.shape
    loss = nn.functional.cross_entropy(
        logits.view(B*T, C),
        torch.clamp(targets, min=0).view(B*T),
        reduction='none'
    ).view(B, T)
    # zero out pad positions
    loss = loss * (targets != ignore_index).float() * mask
    denom = ( (targets != ignore_index).float() * mask ).sum().clamp_min(1.0)
    return loss.sum() / denom

def kl_divergence(mu, logvar):
    # KL between N(mu, sigma) and N(0,1)
    return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

# ----------------------------
# Training / Sampling
# ----------------------------
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    records = load_honeycomb_records(args.data)
    vocab = analyze_vocab(records)
    ds = HoneycombDataset(records, vocab, max_len=args.max_len)
    n_train = int(len(ds) * 0.9)
    train_ds, val_ds = torch.utils.data.random_split(ds, [n_train, len(ds)-n_train], generator=torch.Generator().manual_seed(42))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

    model = SeqVAE(
        max_delta=vocab["max_delta"],
        sym_vocab=2,
        zmod_vocab=7,
        emb_dim=args.emb_dim,
        hid_dim=args.hid_dim,
        latent_dim=args.latent_dim,
        max_len=args.max_len
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_val = float("inf")
    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs+1):
        model.train()
        tr_losses = []
        for sym, delt, zmod, mask, T in train_loader:
            sym = sym.to(device); delt = delt.to(device); zmod = zmod.to(device); mask = mask.to(device)
            opt.zero_grad()
            logits_sym, logits_delta, logits_zmod, mu, logvar = model(sym, delt, zmod, mask)
            # For delta head, class 0 is unused; but we still compute CE on true ids [1..max_delta]
            loss_sym = masked_ce_loss(logits_sym, sym, mask)
            loss_delta = masked_ce_loss(logits_delta, delt, mask)
            loss_zmod = masked_ce_loss(logits_zmod, zmod, mask)
            kl = kl_divergence(mu, logvar)
            loss = loss_sym + loss_delta + loss_zmod + args.kl_weight * kl
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_losses.append(loss.item())
        # validation
        model.eval()
        with torch.no_grad():
            val_losses = []
            for sym, delt, zmod, mask, T in val_loader:
                sym = sym.to(device); delt = delt.to(device); zmod = zmod.to(device); mask = mask.to(device)
                logits_sym, logits_delta, logits_zmod, mu, logvar = model(sym, delt, zmod, mask)
                loss_sym = masked_ce_loss(logits_sym, sym, mask)
                loss_delta = masked_ce_loss(logits_delta, delt, mask)
                loss_zmod = masked_ce_loss(logits_zmod, zmod, mask)
                kl = kl_divergence(mu, logvar)
                loss = loss_sym + loss_delta + loss_zmod + args.kl_weight * kl
                val_losses.append(loss.item())
            val_mean = float(np.mean(val_losses))
        print(f"Epoch {epoch:03d} | train {np.mean(tr_losses):.4f} | val {val_mean:.4f}")
        if val_mean < best_val:
            best_val = val_mean
            ckpt = {
                "model": model.state_dict(),
                "vocab": vocab,
                "args": vars(args)
            }
            torch.save(ckpt, os.path.join(args.outdir, "vae_honeycomb_best.pt"))
    # final save
    torch.save(ckpt, os.path.join(args.outdir, "vae_honeycomb_last.pt"))

def sample(args, ckpt_path:str, num_samples:int=5, seq_len:int=128, out_path:str="samples_delta.json"):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device)
    vocab = ckpt["vocab"]
    model_args = ckpt["args"]
    model = SeqVAE(
        max_delta=vocab["max_delta"],
        sym_vocab=2, zmod_vocab=7,
        emb_dim=model_args["emb_dim"],
        hid_dim=model_args["hid_dim"],
        latent_dim=model_args["latent_dim"],
        max_len=model_args["max_len"]
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    out = []
    with torch.no_grad():
        for _ in range(num_samples):
            z = torch.randn(1, model_args["latent_dim"], device=device)
            logits_sym, logits_delta, logits_zmod = model.decode(z, T=seq_len)
            sym_ids = torch.argmax(logits_sym, dim=-1)[0].cpu().tolist()
            delta_ids = torch.argmax(logits_delta[:, :, 1:], dim=-1)[0].cpu().tolist()  # choose among [1..max_delta]
            delta_ids = [d+1 for d in delta_ids]
            zmod_ids = torch.argmax(logits_zmod, dim=-1)[0].cpu().tolist()

            gens = []
            for t in range(seq_len):
                s = vocab["id2sym"].get(sym_ids[t], "alpha")
                d = max(1, min(vocab["max_delta"], int(delta_ids[t])))
                zmod = int(zmod_ids[t]) % 7
                # Reconstruct a plausible absolute z by folding zmod into 7-bp layers
                z_abs = t  # simple monotone proxy (you can refine later)
                gens.append({"sym": s, "Delta": d, "z_mod7": zmod, "z": z_abs})

            out.append({
                "lattice": "honeycomb",
                "n": None,                 # to be assigned later by your indexer/solver
                "generators": gens,
                "abs_refs": []             # filled by your index-assignment step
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
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--sample_only", action="store_true")
    ap.add_argument("--ckpt", type=str, default="checkpoints/vae_honeycomb_best.pt")
    ap.add_argument("--num_samples", type=int, default=5)
    ap.add_argument("--sample_len", type=int, default=128)
    ap.add_argument("--sample_out", type=str, default="samples_delta.json")
    args = ap.parse_args()

    if args.sample_only:
        sample(args, args.ckpt, args.num_samples, args.sample_len, args.sample_out)
    else:
        train(args)
        # optional: sample a few right after training
        ckpt_path = os.path.join(args.outdir, "vae_honeycomb_best.pt")
        if os.path.exists(ckpt_path):
            sample(args, ckpt_path, args.num_samples, args.sample_len, args.sample_out)

if __name__ == "__main__":
    main()
