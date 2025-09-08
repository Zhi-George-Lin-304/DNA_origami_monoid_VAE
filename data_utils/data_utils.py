import json
from typing import List, Dict
import numpy as np
import torch
from torch.utils.data import Dataset

PAD = -1 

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

def _encode_generators(gens: List[Dict], sym2id: Dict, max_delta: int):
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
            sym, delt, zmod = _encode_generators(gens, vocab["sym2id"], vocab["max_delta"])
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