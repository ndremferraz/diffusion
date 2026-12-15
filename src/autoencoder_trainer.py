import os
import csv
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import time
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import DataLoader, TensorDataset
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

import numpy as np

from model import Autoencoder, VAELoss

# AdamW optimizer parameters
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 1e-1
BETA1 = 0.9
BETA2 = 0.95
DROPOUT = 0.1

# Learning rate decay settings
LR_STEP_DIVISOR = 5
LR_STEP_GAMMA = 0.5
LR_STEP_SIZE = 20

BATCH_SIZE = 16
DATA_TYPE = torch.float32
LOG_EVERY_N_BATCHES = 10


def log_progress(message: str):
    rank = dist.get_rank() if dist.is_initialized() else int(os.environ.get("RANK", "0"))
    if rank == 0:
        print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


class VAE_trainer:
    """Write per-epoch metrics and the best checkpoint to a directory per run."""

    def __init__(self,
                 train_data: DataLoader,
                 valid_data: DataLoader, 
                 model: Autoencoder,
                 pt_dtype: torch.dtype,
                 local_rank: int,
                 epochs: int = 10,
                 output_dir: str | Path | None = None):

        self.local_rank = local_rank
        self.rank = dist.get_rank()
        self.device = torch.device("cuda", self.local_rank)
        self.dtype = pt_dtype
        self.output_dir = (
            Path(output_dir) if output_dir is not None
            else Path("runs") / "vae" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        )

        with self._time_stage(f"Moving model to {self.device} ({pt_dtype})"):
            self.model = model.to(device=self.device,dtype=pt_dtype)
        with self._time_stage("Wrapping model in DistributedDataParallel"):
            self.model = DDP(self.model, device_ids=[self.local_rank])

        self.train_data = train_data
        self.valid_data = valid_data

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=LEARNING_RATE,
            betas=(BETA1, BETA2),
            weight_decay=WEIGHT_DECAY,
        )
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=LR_STEP_SIZE,
            gamma=LR_STEP_GAMMA,
        )

        self.epochs = epochs
        self.best_valid_loss = float("inf")

    @contextmanager
    def _time_stage(self, label: str, enabled: bool = True):
        if not enabled or self.rank != 0:
            yield
            return

        log_progress(f"{label}: starting")
        started_at = time.perf_counter()
        yield
        # CUDA work is asynchronous; wait only for explicitly timed stages.
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        log_progress(f"{label}: finished in {time.perf_counter() - started_at:.2f}s")

    def _log_batch_progress(self, phase, batch_index, total_batches, loss, started_at):
        if self.rank != 0 or not (
            batch_index == 1
            or batch_index % LOG_EVERY_N_BATCHES == 0
            or batch_index == total_batches
        ):
            return

        loss_value = loss.detach().item()
        elapsed = time.perf_counter() - started_at
        seconds_per_batch = elapsed / batch_index
        eta = seconds_per_batch * (total_batches - batch_index)
        memory = ""
        if self.device.type == "cuda":
            allocated = torch.cuda.memory_allocated(self.device) / 2**30
            reserved = torch.cuda.memory_reserved(self.device) / 2**30
            memory = f", GPU memory={allocated:.2f} GiB allocated/{reserved:.2f} GiB reserved"
        log_progress(
            f"{phase} batch {batch_index}/{total_batches}: loss={loss_value:.6f}, "
            f"elapsed={elapsed:.1f}s, {seconds_per_batch:.2f}s/batch, "
            f"ETA={eta / 60:.1f} min{memory}"
        )

    def _checkpoint_save(self,
                         epoch: int,
                         train_losses: dict[str, float],
                         valid_losses: dict[str, float]):

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.module.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_valid_loss": self.best_valid_loss,
            "train_losses": train_losses,
            "valid_losses": valid_losses,
        }
        checkpoint_path = self.output_dir / "best.pt"
        temporary_path = self.output_dir / "best.pt.tmp"
        with temporary_path.open("wb") as file:
            torch.save(checkpoint, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, checkpoint_path)

    def _write_metric(self,
                      epoch: int,
                      train_losses: dict[str, float],
                      valid_losses: dict[str, float],
                      learning_rate: float):

        metrics_path = self.output_dir / "metrics.csv"
        row = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            **{f"train_{key}": value for key, value in train_losses.items()},
            **{f"valid_{key}": value for key, value in valid_losses.items()},
        }
        with metrics_path.open("a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            if file.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            os.fsync(file.fileno())

        log_progress(
            f"Epoch {epoch}/{self.epochs}: "
            f"train_loss={train_losses['loss']:.6f}, "
            f"valid_loss={valid_losses['loss']:.6f}, "
            f"lr={learning_rate:.3g}"
        )

    @torch.no_grad()
    def _run_valid(self, criterion: VAELoss):

        model = self.model
        model.eval()
        started_at = time.perf_counter()
        total_batches = len(self.valid_data)
        log_progress(f"Validation: {total_batches} batches; waiting for first batch")

        loss_totals = torch.zeros(4,
                                  device=self.device,
                                  dtype=torch.float64)

        for batch_index, (y,) in enumerate(self.valid_data, start=1):

            first_batch = batch_index == 1
            if first_batch:
                log_progress(
                    f"Validation: first batch received after "
                    f"{time.perf_counter() - started_at:.2f}s, shape={tuple(y.shape)}, dtype={y.dtype}"
                )
            with self._time_stage("Validation first batch: data transfer", first_batch):
                y = y.to(self.device, dtype=self.dtype, non_blocking=True)
            with self._time_stage("Validation first batch: forward pass", first_batch):
                _, y_tilda, mu, logvar = model(y)

            with self._time_stage("Validation first batch: loss calculation", first_batch):
                loss, loss_rec, loss_kl = criterion(y, y_tilda, mu, logvar)
            batch_size = y.shape[0]

            loss_totals[0] += loss * batch_size
            loss_totals[1] += loss_rec * batch_size
            loss_totals[2] += loss_kl * batch_size
            loss_totals[3] += batch_size
            self._log_batch_progress("Validation", batch_index, total_batches, loss, started_at)

        with self._time_stage("Validation: reducing losses across ranks"):
            dist.all_reduce(loss_totals, op=dist.ReduceOp.SUM)
        n_samples = loss_totals[3].item()
        log_progress(f"Validation completed in {time.perf_counter() - started_at:.2f}s")

        model.train()

        if n_samples == 0:
            return {
                "loss": float("inf"),
                "loss_rec": float("inf"),
                "loss_kl": float("inf")
            }

        return {
            "loss": loss_totals[0].item() / n_samples,
            "loss_rec": loss_totals[1].item() / n_samples,
            "loss_kl": loss_totals[2].item() / n_samples
        }

    def _run_train(self, criterion: VAELoss):

        model = self.model
        optimizer = self.optimizer
        scheduler = self.scheduler

        model.train()
        started_at = time.perf_counter()
        total_batches = len(self.train_data)
        log_progress(f"Training: {total_batches} batches; waiting for first batch")

        loss_totals = torch.zeros(
            4,
            device=self.device,
            dtype=torch.float64
        )

        for batch_index, (x,) in enumerate(self.train_data, start=1):

            first_batch = batch_index == 1
            if first_batch:
                log_progress(
                    f"Training: first batch received after "
                    f"{time.perf_counter() - started_at:.2f}s, shape={tuple(x.shape)}, dtype={x.dtype}"
                )

            optimizer.zero_grad(set_to_none=True)

            with self._time_stage("Training first batch: data transfer", first_batch):
                x = x.to(self.device, dtype=self.dtype, non_blocking=True)

            with self._time_stage("Training first batch: forward pass", first_batch):
                _, x_tilda, mu, logvar = model(x)

            with self._time_stage("Training first batch: loss calculation", first_batch):
                loss, loss_rec, loss_kl = criterion(
                    x, x_tilda, mu, logvar
                )

            with self._time_stage("Training first batch: backward pass", first_batch):
                loss.backward()
            with self._time_stage("Training first batch: optimizer step", first_batch):
                optimizer.step()

            batch_size = x.shape[0]

            loss_totals[0] += loss.detach() * batch_size
            loss_totals[1] += loss_rec.detach() * batch_size
            loss_totals[2] += loss_kl.detach() * batch_size
            loss_totals[3] += batch_size
            self._log_batch_progress("Training", batch_index, total_batches, loss, started_at)

        scheduler.step()

        with self._time_stage("Training: reducing losses across ranks"):
            dist.all_reduce(loss_totals, op=dist.ReduceOp.SUM)

        n_samples = loss_totals[3].item()
        log_progress(f"Training completed in {time.perf_counter() - started_at:.2f}s")

        if n_samples == 0:
            raise RuntimeError("Empty training dataset")

        return {
            "loss": loss_totals[0].item() / n_samples,
            "loss_rec": loss_totals[1].item() / n_samples,
            "loss_kl": loss_totals[2].item() / n_samples
        }


    def train(self):

        criterion = VAELoss(
            lambda_rec=1.0,
            lambda_kl=1e-4
        )

        self.model.train()

        if self.rank == 0:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            log_progress(f"Training output: {self.output_dir.resolve()}")

        for epoch in range(self.epochs):

            epoch_started_at = time.perf_counter()
            log_progress(
                f"Epoch {epoch + 1}/{self.epochs}: starting, "
                f"best_valid_loss={self.best_valid_loss:.6f}"
            )
        
            self.train_data.sampler.set_epoch(epoch)

            learning_rate = self.optimizer.param_groups[0]["lr"]
            train_loss = self._run_train(criterion)
            valid_loss = self._run_valid(criterion)

            improved = valid_loss["loss"] < self.best_valid_loss
            if improved:
                self.best_valid_loss = valid_loss["loss"]

            if self.rank == 0:
                with self._time_stage("Writing epoch metrics"):
                    self._write_metric(epoch + 1, train_loss, valid_loss, learning_rate)
                if improved:
                    with self._time_stage(f"Saving checkpoint to {self.output_dir / 'best.pt'}"):
                        self._checkpoint_save(epoch + 1, train_loss, valid_loss)
            log_progress(
                f"Epoch {epoch + 1}/{self.epochs}: finished in "
                f"{time.perf_counter() - epoch_started_at:.2f}s"
            )

        log_progress("Waiting for all ranks to finish training")
        dist.barrier()
        log_progress("Training run finished")

def prepare_dataloader(dataset: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = torch.from_numpy(dataset)
    dataset = TensorDataset(dataset)
    
    sampler = DistributedSampler(dataset, shuffle=shuffle)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        pin_memory=True,
        shuffle=False,
        sampler=sampler,
    )

def setup():
    # Initialize the process group using NCCL (standard for NVIDIA GPUs)
    started_at = time.perf_counter()
    log_progress("Initializing NCCL distributed process group")
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    log_progress(
        f"Distributed setup finished in {time.perf_counter() - started_at:.2f}s; "
        f"world_size={dist.get_world_size()}, device=cuda:{local_rank} "
        f"({torch.cuda.get_device_name(local_rank)})"
    )
    return local_rank

def cleanup():
    dist.destroy_process_group()

def main():
    local_rank = setup()

    started_at = time.perf_counter()
    log_progress("Loading ../data_generation/scenes.npy")
    data = np.load('../data_generation/scenes.npy')
    log_progress(
        f"Dataset loaded in {time.perf_counter() - started_at:.2f}s: "
        f"shape={data.shape}, dtype={data.dtype}, size={data.nbytes / 2**30:.2f} GiB"
    )
    train_data = data[:9500]
    valid_data = data[9500:9750]

    started_at = time.perf_counter()
    log_progress("Creating training and validation DataLoaders")
    train_dataset = prepare_dataloader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    valid_dataset = prepare_dataloader(valid_data, batch_size=BATCH_SIZE, shuffle=False)
    log_progress(
        f"DataLoaders ready in {time.perf_counter() - started_at:.2f}s: "
        f"train={len(train_data)} samples/{len(train_dataset)} batches per rank, "
        f"validation={len(valid_data)} samples/{len(valid_dataset)} batches per rank, "
        f"batch_size={BATCH_SIZE}, workers={train_dataset.num_workers}"
    )

    started_at = time.perf_counter()
    log_progress("Creating autoencoder")
    model = Autoencoder(dropout=DROPOUT)
    log_progress(
        f"Autoencoder created in {time.perf_counter() - started_at:.2f}s: "
        f"{sum(parameter.numel() for parameter in model.parameters()):,} parameters"
    )
    trainer = VAE_trainer(train_data=train_dataset,
                          valid_data=valid_dataset,
                          model=model,
                          pt_dtype=DATA_TYPE,
                          local_rank=local_rank)

    trainer.train()

    cleanup()

if __name__ == "__main__":
    main()
