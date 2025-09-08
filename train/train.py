import os
from pathlib import Path
from data_utils.data_utils import load_honeycomb_records, analyze_vocab, HoneycombDataset
from model.model import SeqVAE
from model.loss import masked_ce_loss, ce_loss, kl_divergence
import numpy as np
import torch
import torch.nn as nn
import csv
from torch.utils.data import DataLoader

PAD = -1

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

    # --- track all losses ---
    history = []  # list of dicts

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
            loss_n     = ce_loss(logits_n, n_id)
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

        trm = float(np.mean(tr))
        print(f"Epoch {epoch:03d} | train {trm:.4f} | val {valm:.4f}")

        # --- log the losses ---
        history.append({"epoch": epoch, "train_loss": trm, "val_loss": valm})

        if valm < best_val:
            best_val = valm
            ckpt = {"model": model.state_dict(), "vocab": vocab, "args": vars(args)}
            torch.save(ckpt, os.path.join(args.outdir, "vae_honeycomb_best.pt"))

    # save last checkpoint
    torch.save(ckpt, os.path.join(args.outdir, "vae_honeycomb_last.pt"))

    # save loss history to CSV
    csv_path = os.path.join(args.outdir, "loss_history.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss"])
        writer.writeheader()
        writer.writerows(history)

    return history  #

