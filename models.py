import torch
import torch.nn as nn
import torch.nn.functional as F
from layers import HGCN_conv, LowRankTensorFusion


class AutoEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(AutoEncoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, hidden_dim),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, input_dim)
        )

    def forward(self, x):
        z = self.encoder(x)
        recon = self.decoder(z)
        return z, recon


class CrossModalAttention(nn.Module):
    def __init__(self, dim, num_heads=4):
        super(CrossModalAttention, self).__init__()
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.fusion_pool = nn.Sequential(
            nn.Linear(dim, 1),
            nn.Softmax(dim=1)
        )

    def forward(self, stacked_z):
        attn_out, _ = self.attn(stacked_z, stacked_z, stacked_z)
        weights = self.fusion_pool(attn_out)
        joint_emb = torch.sum(attn_out * weights, dim=1)
        return joint_emb


class FinalModel(nn.Module):
    def __init__(self, input_dims, num_classes, config):
        super(FinalModel, self).__init__()
        self.config = config
        self.num_modalities = len(input_dims)
        self.num_classes = num_classes

        # AE Branch
        self.aes = nn.ModuleList([AutoEncoder(d, config.AE_HIDDEN_DIM) for d in input_dims])
        self.cross_attn = CrossModalAttention(config.AE_HIDDEN_DIM)

        # HGCN Branch
        self.hgcns = nn.ModuleList([])
        for i in range(self.num_modalities):
            self.hgcns.append(nn.ModuleList([
                HGCN_conv(input_dims[i], config.HGNN_HIDDEN_DIM),
                HGCN_conv(config.HGNN_HIDDEN_DIM, config.HGNN_HIDDEN_DIM)
            ]))

        self.graph_fusion = nn.Linear(config.HGNN_HIDDEN_DIM * self.num_modalities, config.FUSION_DIM)
        # Low-Rank Tensor Fusion
        self.lmf = LowRankTensorFusion(dim1=config.AE_HIDDEN_DIM, dim2=config.FUSION_DIM,
                                       output_dim=config.FUSION_DIM, rank=config.LMF_RANK)
        # Class-Aware Gating Mechanism
        self.gate_layer = nn.Sequential(
            nn.Linear(config.AE_HIDDEN_DIM + config.FUSION_DIM, config.FUSION_DIM),
            nn.Sigmoid()
        )
        # Feature Distribution Calibration
        self.register_buffer('prototypes', torch.zeros(num_classes, config.FUSION_DIM))

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(config.FUSION_DIM, 128),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(128, num_classes)
        )

    def update_prototypes(self, features, labels):
        for c in torch.unique(labels):
            mask = (labels == c)
            class_feat = features[mask].mean(dim=0)
            self.prototypes[c] = self.config.PROTO_MOMENTUM * self.prototypes[c] + \
                                 (1 - self.config.PROTO_MOMENTUM) * class_feat.detach()

    def forward(self, x_list, G_list):
        ae_loss = 0
        z_list = []
        h_list = []

        for i, mod_x in enumerate(x_list):
            z, recon = self.aes[i](mod_x)
            ae_loss += F.mse_loss(recon, mod_x)
            z_list.append(z)
        stacked_z = torch.stack(z_list, dim=1)
        z_global = self.cross_attn(stacked_z)

        for i in range(self.num_modalities):
            h = x_list[i]
            for conv in self.hgcns[i]:
                h = conv(h, G_list[i])
                h = F.leaky_relu(h, 0.25)
                h = F.dropout(h, self.config.DROPOUT, training=self.training)
            h_list.append(h)
        h_concat = torch.cat(h_list, dim=1)
        h_graph = F.relu(self.graph_fusion(h_concat))


        z_norm = F.normalize(z_global, dim=1)
        h_norm = F.normalize(h_graph, dim=1)
        ortho_loss = torch.mean((z_norm * h_norm).sum(dim=1) ** 2)


        interaction_feat = self.lmf(z_global, h_graph)
        gate = self.gate_layer(torch.cat([z_global, h_graph], dim=1))
        fused_feat = z_global + (gate * h_graph) + interaction_feat

        logits = self.classifier(fused_feat)
        return logits, fused_feat, ae_loss, ortho_loss, h_list