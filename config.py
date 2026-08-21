import torch

class Config:
    # Basic Configuration
    DATA_DIR = './data/BRCA'
    MODALITY_FILES = ['mrna.csv', 'methylation.csv', 'mirna.csv', 'protein.csv', 'cnv.csv']
    LABEL_FILE = 'labels.csv'
    RESULT_FILE = 'results_final.txt'
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Training Parameters
    SEED = 26
    K_FOLDS = 5
    EPOCHS = 1500
    LEARNING_RATE = 0.0005
    WEIGHT_DECAY = 1e-4

    # Model Parameters
    K_NEIGHBORS = 10
    AE_HIDDEN_DIM = 256
    HGNN_HIDDEN_DIM = 128
    FUSION_DIM = 256
    LMF_RANK = 16
    DROPOUT = 0.5
    PROTO_MOMENTUM = 0.2

    # Loss Weights
    LAMBDA_AE = 0.1
    LAMBDA_CON = 0.1
    LAMBDA_ORTHO = 0.1
    LAMBDA_PROTO = 0.1
    TEMP = 0.07