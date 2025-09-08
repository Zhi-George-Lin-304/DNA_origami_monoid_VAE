import torch
import torch.nn as nn

PAD = -1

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