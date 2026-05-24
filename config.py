# config.py — single source of truth for all hyperparameters

# Data
DATASET_NAME = "pubmed-rct/PubMed_20k_RCT_numbers_replaced_with_at_sign"
MAX_LEN      = 128       # max tokens per sentence
VOCAB_SIZE   = 10000     # for TF-IDF and embedding models
EMBED_DIM    = 64        # embedding dimension for MLP, RNN, LSTM

# Training
BATCH_SIZE      = 64
EPOCHS          = 10
LEARNING_RATE   = 1e-3
DISTILBERT_LR   = 2e-5   # DistilBERT needs a much smaller learning rate
RANDOM_SEED     = 42

# Labels
LABEL2ID = {
    "background":  0,
    "objective":   1,
    "methods":     2,
    "results":     3,
    "conclusions": 4,
}
ID2LABEL   = {v: k for k, v in LABEL2ID.items()}
NUM_CLASSES = 5

# Paths
RESULTS_PATH = "outputs/results/results_log.csv"
FIGURES_PATH = "outputs/figures/"
MODELS_PATH  = "outputs/models/"
