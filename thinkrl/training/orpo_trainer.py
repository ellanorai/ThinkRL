"""Reference-free offline preference training."""

from thinkrl.algorithms.orpo import ORPOAlgorithm, ORPOConfig
from thinkrl.training.dpo_trainer import DPOTrainer, DPOTrainerConfig


class ORPOTrainer(DPOTrainer):
    """Use the preference-pair loader with the ORPO objective."""

    def __init__(self, model, tokenizer, train_dataset, config=None, optimizer=None, args=None, **kwargs):
        cfg = config or ORPOConfig()
        args = args or DPOTrainerConfig(
            num_train_epochs=cfg.n_epochs, per_device_train_batch_size=cfg.batch_size, output_dir="./orpo_output"
        )
        super().__init__(
            algorithm=ORPOAlgorithm(model, config=cfg, optimizer=optimizer),
            tokenizer=tokenizer,
            train_dataset=train_dataset,
            args=args,
            **kwargs,
        )

    def train(self):
        metrics = super().train()
        if self.algorithm.update.pending:
            metrics["grad_norm"] = self.algorithm.update.flush()
        return metrics
