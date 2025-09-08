import json
from data_utils.data_utils import *
from model.model import SeqVAE
from model.loss import *
import torch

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
