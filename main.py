import os, argparse
from train.train import train
from sample.sample import sample

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="delta_dataset.json")
    ap.add_argument("--outdir", type=str, default="checkpoints")
    ap.add_argument("--epochs", type=int, default=500)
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
