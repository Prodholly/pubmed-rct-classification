# src/train_utils.py
# Reusable training and evaluation loops for MLP, RNN, LSTM, and DistilBERT.
# Used by: notebooks/03_mlp.ipynb, 04_rnn_lstm.ipynb, 05_distilbert.ipynb


def train_one_epoch(model, loader, optimizer, criterion, device):
    """Run one full training epoch. Returns (avg_loss, accuracy)."""
    pass


def evaluate(model, loader, criterion, device):
    """Evaluate model on a dataloader. Returns (avg_loss, accuracy, macro_f1)."""
    pass


def full_training_run(model, train_loader, val_loader,
                      epochs, lr, device, model_name):
    """
    Train for `epochs` epochs, log metrics each epoch, save weights.
    Returns history dict with keys: train_loss, val_loss, train_acc, val_acc.
    """
    pass


def plot_curves(history, model_name, figures_path, save=True):
    """Plot and optionally save loss + accuracy curves for a training history dict."""
    pass
