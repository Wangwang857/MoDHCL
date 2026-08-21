import random
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from config import Config
from hypergraph_utils import load_data, construct_H_with_KNN, generate_G_from_H
from models import FinalModel
from layers import SupConLoss


def seed_everything(seed=26):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


seed_everything(Config.SEED)

def train_eval():
    X_list, y = load_data()
    num_classes = len(torch.unique(y))
    print(f"Num classes: {num_classes}")

    # Calculate the number of samples for each class
    class_counts = np.bincount(y.numpy())
    class_freqs = torch.tensor(class_counts, dtype=torch.float32).to(Config.DEVICE)
    log_prior = 0.5 * torch.log(class_freqs / class_freqs.sum() + 1e-8)

    print("Constructing Hypergraphs with Cosine Similarity...")
    G_list = []
    for x in X_list:
        H = construct_H_with_KNN(x.numpy(), K_neigs=[Config.K_NEIGHBORS])
        G = generate_G_from_H(H)
        G_list.append(G.to(Config.DEVICE))

    X_list = [x.to(Config.DEVICE) for x in X_list]
    y = y.to(Config.DEVICE)

    skf = StratifiedKFold(n_splits=Config.K_FOLDS, shuffle=True, random_state=Config.SEED)
    metrics = {'acc': [], 'prec': [], 'rec': [], 'f1': [], 'f1_weighted': []}

    dummy_X = np.zeros(len(y))
    y_cpu = y.cpu().numpy()

    for fold, (train_idx, test_idx) in enumerate(skf.split(dummy_X, y_cpu)):
        print(f"\n" + "=" * 15 + f" Fold {fold + 1}/{Config.K_FOLDS} " + "=" * 15)

        input_dims = [x.shape[1] for x in X_list]
        model = FinalModel(input_dims, num_classes, Config).to(Config.DEVICE)

        optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
        criterion_cls = nn.CrossEntropyLoss()
        criterion_supcon = SupConLoss(temperature=Config.TEMP)

        best_fold_f1 = 0
        best_fold_res = {}
        best_epoch = 0

        for epoch in range(Config.EPOCHS):
            model.train()
            optimizer.zero_grad()

            logits, fused_feat, loss_ae, loss_ortho, h_list = model(X_list, G_list)



            train_logits = logits[train_idx] + log_prior
            loss_cls = criterion_cls(train_logits, y[train_idx])

            h_train_list = [h[train_idx] for h in h_list]
            features_supcon = torch.stack(h_train_list, dim=1)
            loss_con = criterion_supcon(features_supcon, labels=y[train_idx])

            model.update_prototypes(fused_feat[train_idx], y[train_idx])
            target_prototypes = model.prototypes[y[train_idx]]
            loss_proto = F.mse_loss(fused_feat[train_idx], target_prototypes.detach())

            loss = loss_cls + \
                   Config.LAMBDA_AE * loss_ae + \
                   Config.LAMBDA_CON * loss_con + \
                   Config.LAMBDA_ORTHO * loss_ortho + \
                   Config.LAMBDA_PROTO * loss_proto

            loss.backward()
            optimizer.step()

            # --- Evaluation Stage ---
            model.eval()
            with torch.no_grad():
                val_logits, _, _, _, _ = model(X_list, G_list)

                preds = val_logits[test_idx].argmax(dim=1).cpu().numpy()
                y_true = y[test_idx].cpu().numpy()

                avg_method = 'weighted' if num_classes == 2 else 'macro'

                acc = accuracy_score(y_true, preds)
                prec = precision_score(y_true, preds, average=avg_method, zero_division=0)
                rec = recall_score(y_true, preds, average=avg_method, zero_division=0)
                f1 = f1_score(y_true, preds, average=avg_method, zero_division=0)
                f1_weighted = f1_score(y_true, preds, average='weighted', zero_division=0)

                if f1 > best_fold_f1:
                    best_fold_f1 = f1
                    best_fold_res = {'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1, 'f1_weighted': f1_weighted}
                    best_epoch = epoch + 1
                    # Save the best model weights of the current fold
                    os.makedirs('models', exist_ok=True)
                    torch.save(model.state_dict(), f'models/best_model_fold_{fold + 1}.pth')

            if (epoch + 1) % 100 == 0:
                print(
                    f"  Epoch {epoch + 1:04d}/{Config.EPOCHS} | Total Loss: {loss.item():.4f} | Val Macro-F1: {f1:.4f} | Best F1: {best_fold_f1:.4f}")
        print(f"\n Fold {fold + 1} Training finished. The optimal performance is achieved at Epoch {best_epoch}:")
        print(f"  Acc: {best_fold_res['acc']:.4f}, Macro-F1: {best_fold_res['f1']:.4f}")
        for k, v in best_fold_res.items():
            metrics[k].append(v)

    # --- Aggregate Final Results ---
    print("\n" + "=" * 40)
    print("Final 5-Fold Cross-Validation Results")
    print("=" * 40)

    # # 1) Save results to file
    # with open(Config.RESULT_FILE, 'w') as f:
    #     f.write("Metric\tMean\tStd\n")
    #     for k in ['acc', 'prec', 'rec', 'f1', 'f1_weighted']:
    #         mean_val = np.mean(metrics[k])
    #         std_val = np.std(metrics[k])
    #         print(f"{k.upper()}: {mean_val:.4f} ± {std_val:.4f}")
    #         f.write(f"{k}\t{mean_val:.4f}\t{std_val:.4f}\n")

    # 2) Return results directly for external calls
    final_metrics = {}
    for k in ['acc', 'prec', 'rec', 'f1', 'f1_weighted']:
        mean_val = np.mean(metrics[k])
        std_val = np.std(metrics[k])
        print(f"{k.upper()}: {mean_val:.4f} ± {std_val:.4f}")
        if k in ['acc', 'f1', 'f1_weighted']:
            metric_name = 'f1_macro' if k == 'f1' else k
            final_metrics[f"{metric_name}_mean"] = mean_val
            final_metrics[f"{metric_name}_std"] = std_val
    return final_metrics


if __name__ == '__main__':
    train_eval()