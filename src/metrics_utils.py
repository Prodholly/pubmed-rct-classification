# src/metrics_utils.py
# Evaluation helpers: predictions, confusion matrices, comparison charts, result logging.
# Used by: notebooks/06_comparison.ipynb


def get_predictions(model, loader, device, is_bert=False):
    """Run inference and return (true_labels, predicted_labels) as plain lists."""
    pass


def plot_confusion_matrices(models_dict, loader_dict, device, label_names, figures_path):
    """
    Plot a 2×2 grid of confusion matrices (one per neural model).
    models_dict: {name: model}, loader_dict: {name: (loader, is_bert)}
    """
    pass


def plot_final_comparison(results_df, figures_path):
    """Bar charts of test accuracy and macro F1 across all models."""
    pass


def plot_all_loss_curves(histories_dict, epochs, figures_path):
    """Overlay loss curves and validation accuracy for all neural models."""
    pass


def log_results(results_dict, results_path):
    """Append a results dict to the CSV log at results_path."""
    pass
