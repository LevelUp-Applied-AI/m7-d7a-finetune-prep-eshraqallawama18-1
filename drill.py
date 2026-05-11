import numpy as np
import pandas as pd

from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer, TrainingArguments
from sklearn.metrics import accuracy_score, f1_score


def make_dataset(csv_path: str, test_size: float, seed: int) -> DatasetDict:
    """
    Load a CSV with text and label columns; split into train/test.

    Returns a DatasetDict with keys "train" and "test".
    """

    # read CSV into DataFrame
    df = pd.read_csv(csv_path)

    # convert DataFrame to Hugging Face Dataset
    ds = Dataset.from_pandas(df, preserve_index=False)

    # split dataset
    ds_dict = ds.train_test_split(
        test_size=test_size,
        seed=seed
    )

    return ds_dict


def tokenize_dataset(
    ds_dict: DatasetDict,
    tokenizer_name: str,
    max_length: int
) -> DatasetDict:
    """
    Tokenize all splits in a DatasetDict using the named tokenizer.

    The result has input_ids and attention_mask columns added to each split.
    """

    # load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    # tokenize function
    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length
        )

    # tokenize all splits
    tokenized = ds_dict.map(
        tokenize_fn,
        batched=True
    )

    return tokenized


def make_training_args(
    output_dir: str,
    lr: float,
    epochs: int,
    batch_size: int,
    seed: int
) -> TrainingArguments:
    """
    Build a TrainingArguments with the standard fine-tuning configuration.
    """

    args =  TrainingArguments(
        output_dir=output_dir,
        learning_rate=lr,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        seed=seed,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
    )
    
    args.eval_strategy = "epoch"
    args.save_strategy = "epoch"

    return args 

def compute_metrics(eval_pred):
    """
    Convert model logits + labels into a metrics dict.

    Returns: {"accuracy": float, "macro_f1": float}
    """

    # unpack
    logits, labels = eval_pred

    # predictions from logits
    predictions = np.argmax(logits, axis=1)

    # metrics
    accuracy = accuracy_score(labels, predictions)

    macro_f1 = f1_score(
        labels,
        predictions,
        average="macro"
    )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
    }