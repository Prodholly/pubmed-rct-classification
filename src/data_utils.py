# src/data_utils.py
# Utilities for loading, tokenizing, and batching PubMed RCT data.
# Used by: notebooks/03_mlp.ipynb, 04_rnn_lstm.ipynb, 05_distilbert.ipynb


from datasets import load_dataset
def get_dataset():
    return load_dataset("armanc/pubmed-rct20k")



def build_vocab(texts, max_vocab):
    """Build a word-to-index vocabulary from a list of raw text strings."""
    pass


def text_to_ids(text, vocab, max_len):
    """Convert a single text string to a padded list of token IDs."""
    pass


class TextDataset:
    """PyTorch Dataset wrapping tokenized texts and integer labels."""
    pass


def make_dataloaders(train_texts, train_labels,
                     val_texts,   val_labels,
                     test_texts,  test_labels,
                     vocab, batch_size):
    """Return (train_loader, val_loader, test_loader) for the custom vocab models."""
    pass


class BERTDataset:
    """PyTorch Dataset for HuggingFace tokenizer output (DistilBERT)."""
    pass


def make_bert_dataloaders(train_texts, train_labels,
                          val_texts,   val_labels,
                          test_texts,  test_labels,
                          tokenizer, max_len, batch_size):
    """Return (train_loader, val_loader, test_loader) for DistilBERT."""
    pass
