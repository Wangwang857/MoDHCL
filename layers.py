import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.nn.parameter import Parameter


class HGCN_conv(nn.Module):
    def __init__(self, in_ft, out_ft, bias=True):
        super(HGCN_conv, self).__init__()
        self.weight = Parameter(torch.Tensor(in_ft, out_ft))
        if bias:
            self.bias = Parameter(torch.Tensor(out_ft))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, x: torch.Tensor, G: torch.Tensor):
        x = x.matmul(self.weight)
        x = G.matmul(x)
        if self.bias is not None:
            x = x + self.bias
        return x


class LowRankTensorFusion(nn.Module):

    def __init__(self, dim1, dim2, output_dim, rank):
        super(LowRankTensorFusion, self).__init__()
        self.rank = rank
        # Append an extra dimension for the Bias Trick
        self.proj1 = nn.Parameter(torch.Tensor(rank, dim1 + 1, output_dim))
        self.proj2 = nn.Parameter(torch.Tensor(rank, dim2 + 1, output_dim))

        nn.init.xavier_normal_(self.proj1)
        nn.init.xavier_normal_(self.proj2)

    def forward(self, x1, x2):
        batch_size = x1.size(0)
        # Bias trick: concatenate an all-ones vector
        x1_bias = torch.cat([x1, torch.ones(batch_size, 1, device=x1.device)], dim=1)
        x2_bias = torch.cat([x2, torch.ones(batch_size, 1, device=x2.device)], dim=1)

        # Compute projection via Einsum: shape [Batch, Rank, OutputDim]
        out1 = torch.einsum('bd, rdo -> bro', x1_bias, self.proj1)
        out2 = torch.einsum('bd, rdo -> bro', x2_bias, self.proj2)
        out = torch.sum(out1 * out2, dim=1)
        return out


class SupConLoss(nn.Module):
    """ Supervised Contrastive Learning """

    def __init__(self, temperature=0.07, base_temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature

    def forward(self, features, labels=None, mask=None):
        device = features.device
        if len(features.shape) == 3:
            bsz, n_views = features.shape[:2]
            features = features.view(bsz * n_views, -1)
            if labels is not None:
                labels = labels.repeat_interleave(n_views)

        features = F.normalize(features, dim=1)
        batch_size = features.shape[0]

        if labels is not None and mask is None:
            labels = labels.contiguous().view(-1, 1)
            mask = torch.eq(labels, labels.T).float().to(device)
        elif mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)

        anchor_dot_contrast = torch.div(torch.matmul(features, features.T), self.temperature)
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        logits_mask = torch.scatter(torch.ones_like(mask), 1, torch.arange(batch_size).view(-1, 1).to(device), 0)
        mask = mask * logits_mask

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)

        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-6)
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        return loss.mean()