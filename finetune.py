"""
Fine-tuning utilities for the evaluation protocol.
"""

import logging
import os
from typing import List, Optional, Tuple

import torch
from torch.utils.data import Dataset, random_split
from transformers import DataCollatorForLanguageModeling, Trainer, TrainingArguments

from config import ExperimentConfig, ModelConfig
from models import load_model_and_tokenizer

logger = logging.getLogger(__name__)


class CLMTextDataset(Dataset):
    """Tokenized causal-language-model dataset from raw texts."""

    def __init__(self, texts: List[str], tokenizer, max_length: int):
        self.examples = []
        for text in texts:
            enc = tokenizer(
                text,
                truncation=True,
                max_length=max_length,
                padding=False,
                return_tensors="pt",
            )
            ids = enc["input_ids"].squeeze(0)
            if ids.numel() >= 2:
                self.examples.append(ids)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx):
        return {"input_ids": self.examples[idx]}


def finetune_model(
    exp_config: ExperimentConfig,
    members: List[str],
    model=None,
    tokenizer=None,
    output_dir: Optional[str] = None,
    save_model: bool = True,
) -> Tuple[torch.nn.Module, object, Optional[str]]:
    """Fine-tune a target model on member samples and optionally save it."""
    if model is None or tokenizer is None:
        model, tokenizer = load_model_and_tokenizer(
            exp_config.model_config,
            cache_dir=exp_config.cache_dir,
            device=exp_config.memtrace.device,
        )

    if output_dir is None:
        output_dir = os.path.join(
            exp_config.output_dir,
            "finetuned_models",
            f"{exp_config.model_key}_{exp_config.dataset_key}",
        )

    os.makedirs(output_dir, exist_ok=True)

    logger.info("Fine-tuning %s on %d member texts", exp_config.model_config.short_name, len(members))

    dataset = CLMTextDataset(
        texts=members,
        tokenizer=tokenizer,
        max_length=exp_config.memtrace.finetune_max_len,
    )
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    if len(dataset) >= 8:
        eval_size = max(1, int(round(0.25 * len(dataset))))
        train_size = len(dataset) - eval_size
        generator = torch.Generator().manual_seed(exp_config.memtrace.seed)
        train_dataset, eval_dataset = random_split(dataset, [train_size, eval_size], generator=generator)
        eval_strategy = "epoch"
        save_strategy = "epoch" if save_model else "no"
        load_best_model_at_end = save_model
        metric_for_best_model = "eval_loss"
        logger.info("Fine-tune split: train=%d, eval=%d", train_size, eval_size)
    else:
        train_dataset = dataset
        eval_dataset = None
        eval_strategy = "no"
        save_strategy = "epoch" if save_model else "no"
        load_best_model_at_end = False
        metric_for_best_model = None
        logger.warning("Dataset too small for validation split; training without eval holdout.")

    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=exp_config.memtrace.finetune_epochs,
        per_device_train_batch_size=exp_config.memtrace.finetune_batch_size,
        learning_rate=exp_config.memtrace.finetune_lr,
        logging_steps=50,
        eval_strategy=eval_strategy,
        save_strategy=save_strategy,
        load_best_model_at_end=load_best_model_at_end,
        metric_for_best_model=metric_for_best_model,
        greater_is_better=False if metric_for_best_model else None,
        fp16=(torch.cuda.is_available() and exp_config.model_config.dtype == "float16"),
        report_to="none",
        seed=exp_config.memtrace.seed,
        dataloader_drop_last=False,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )
    trainer.train()

    if eval_dataset is not None:
        metrics = trainer.evaluate(eval_dataset=eval_dataset)
        logger.info("Fine-tune validation metrics: %s", metrics)

    if save_model:
        trainer.save_model(output_dir)
        tokenizer.save_pretrained(output_dir)
        logger.info("Fine-tuned model saved to %s", output_dir)
        return trainer.model, tokenizer, output_dir

    return trainer.model, tokenizer, None


def load_finetuned_model(
    model_path: str,
    model_cfg: ModelConfig,
    cache_dir: str = "./cache",
    device: str = "cuda",
):
    """Load a fine-tuned checkpoint from disk."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs = {"cache_dir": cache_dir, "trust_remote_code": True}
    if model_cfg.dtype == "float16":
        kwargs["torch_dtype"] = torch.float16
    else:
        kwargs["torch_dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    if model_cfg.dtype in ("float32", "float16"):
        model = model.to(device)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(model_path, cache_dir=cache_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if getattr(model.config, "pad_token_id", None) is None and tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer
