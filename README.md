# MoDHCL: A Multi-Omics Dual-Branch Hypergraph Contrastive Learning Framework for Cancer Subtype Classification
MoDHCL is a dual-branch hypergraph contrastive learning framework for multi-omics cancer subtyping. MoDHCL jointly learns global semantic representations through omics-specific autoencoders with cross-omics attention and local topological representations through modality-specific hypergraph convolutional networks. An orthogonal decoupling constraint explicitly promotes complementary representation learning between the two branches, while low-rank tensor fusion and class-aware gating effectively integrate heterogeneous multi-omics features. In addition, momentum-updated class prototypes and log-prior correction jointly alleviate class imbalance at both the representation and decision levels.

## Dependencies
- Python 3.11
- PyTorch 2.6.0
- CUDA 12.6

## Run
```bash
python main.py
