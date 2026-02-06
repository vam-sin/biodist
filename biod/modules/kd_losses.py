import torch.nn.functional as F
import torch.nn as nn
import torch

def fitnet(feats_s, feats_t):
    return F.mse_loss(feats_s, feats_t)

def eucosine(feats_s, feats_t): 
    # combined euclidean + cosine distance based distillation loss
    feats_s = F.normalize(feats_s, p=2, dim=1)
    feats_t = F.normalize(feats_t, p=2, dim=1)
    euc_l = torch.norm(feats_s - feats_t, p=2, dim=1).mean()
    cos_l = 1 - F.cosine_similarity(feats_s, feats_t).mean()

    return euc_l + cos_l

def logits(log_s, log_t):
    return F.mse_loss(log_s, log_t)
