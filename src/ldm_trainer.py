import os
import csv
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

from model import Autoencoder, UNet, NoiseScheduler

# AdamW optimizer parameters
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 1e-1
BETA1 = 0.9
BETA2 = 0.95
DROPOUT = 0.1

# Learning rate decay settings
LR_STEP_DIVISOR = 5
LR_STEP_GAMMA = 0.5 ** (1 / 10)
LR_STEP_SIZE = 2

BATCH_SIZE = 16
EPOCHS = 4
DATA_TYPE = torch.float32

class UNet_trainer:

    def __init__(self,
                 train_data: DataLoader,
                 valid_data: DataLoader, 
                 model: UNet,
                 autoencoder: Autoencoder,
                 pt_dtype: torch.dtype,
                 local_rank: int,
                 epochs: int = EPOCHS,
                 output_dir: str | Path | None = None,
                 learning_rate: float = LEARNING_RATE,
                 lr_step_size: int = LR_STEP_SIZE):

        self.local_rank = local_rank
        self.rank = dist.get_rank()
        self.device = torch.device("cuda", self.local_rank)
        self.dtype = pt_dtype
        self.output_dir = (
            Path(output_dir) if output_dir is not None
            else Path("runs") / "unet" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        )

        self.model = model.to(device=self.device,dtype=pt_dtype)
        self.model = DDP(self.model, device_ids=[self.local_rank])
        
        self.autoencoder = autoencoder.to(device=self.device)
        self.autoencoder.requires_grad_(False)
        self.autoencoder.eval()

        self.train_data = train_data
        self.valid_data = valid_data

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            betas=(BETA1, BETA2),
            weight_decay=WEIGHT_DECAY,
        )
        self.lr_scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=lr_step_size,
            gamma=LR_STEP_GAMMA,
        )
        self.noise_scheduler = NoiseScheduler().to(self.device)

        self.epochs = epochs
        self.best_valid_loss = float("inf")

    def _checkpoint_save(self,
                         epoch: int,
                         train_losses: dict[str, float],
                         valid_losses: dict[str, float]):

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.module.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.lr_scheduler.state_dict(),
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

        print(
            f"Epoch {epoch}/{self.epochs}: "
            f"train_loss={train_losses['loss']:.6f}, "
            f"valid_loss={valid_losses['loss']:.6f}, "
            f"lr={learning_rate:.3g}",
            flush=True,
        )

    @torch.no_grad()
    def _run_valid(self):

        model = self.model
        noise_scheduler = self.noise_scheduler
        model.eval()

        loss_totals = torch.zeros(2,
                                  device=self.device,
                                  dtype=torch.float64)

        for (y,) in self.valid_data:

            y = y.to(self.device, dtype=self.dtype, non_blocking=True)
            mu, logvar = self.autoencoder.encoder(y)

            std = torch.exp(0.5 * logvar)
            epsilon = torch.randn_like(std)
            z = mu + std * epsilon

            t = torch.randint(0, 
                              noise_scheduler.timesteps,
                              (z.shape[0],),
                              device=z.device)

            noise = torch.randn_like(z)
            z_t = noise_scheduler.q_sample(z, t, noise)

            t_input = t.to(z_t.dtype) / noise_scheduler.timesteps
            t_input = t_input.view(-1, 1, 1, 1, 1, 1).expand_as(z_t)
            noise_pred = model(z_t, t_input)

            loss = F.mse_loss(noise_pred, noise)

            batch_size = y.shape[0]

            loss_totals[0] += loss * batch_size
            loss_totals[1] += batch_size

        dist.all_reduce(loss_totals, op=dist.ReduceOp.SUM)
        n_samples = loss_totals[1].item()

        model.train()

        if n_samples == 0:
            return {
                "loss": float("inf")
            }

        if self.rank == 0:
            print(f"Validation finished: loss={loss_totals[0].item() / n_samples}")

        return {
            "loss": loss_totals[0].item() / n_samples
        }

    def _run_train(self):

        model = self.model
        optimizer = self.optimizer
        lr_scheduler = self.lr_scheduler
        noise_scheduler = self.noise_scheduler

        model.train()

        loss_totals = torch.zeros(
            4,
            device=self.device,
            dtype=torch.float64
        )

        for i, (x,) in enumerate(self.train_data):

            optimizer.zero_grad(set_to_none=True)

            x = x.to(self.device, dtype=self.dtype, non_blocking=True)

            with torch.no_grad():

                mu, logvar = self.autoencoder.encoder(x)
                std = torch.exp(0.5 * logvar)
                epsilon = torch.randn_like(std)
                z = mu + std * epsilon

            t = torch.randint(0, 
                                noise_scheduler.timesteps,
                                (z.shape[0],),
                                device=z.device)

            noise = torch.randn_like(z)
            z_t = noise_scheduler.q_sample(z, t, noise)

            t_input = t.to(z_t.dtype) / noise_scheduler.timesteps
            t_input = t_input.view(-1, 1, 1, 1, 1, 1).expand_as(z_t)
            noise_pred = model(z_t, t_input)

            loss = F.mse_loss(noise_pred, noise)

            loss.backward()
            optimizer.step()

            batch_size = x.shape[0]

            local_loss = loss.detach()
            loss_totals[0] += local_loss * batch_size
            loss_totals[1] += batch_size

            if self.rank == 0:
                print(f"Batch {i}/{len(self.train_data)}: train_loss={local_loss}")

        lr_scheduler.step()

        dist.all_reduce(loss_totals, op=dist.ReduceOp.SUM)

        n_samples = loss_totals[1].item()

        if n_samples == 0:
            raise RuntimeError("Empty training dataset")

        return {
            "loss": loss_totals[0].item() / n_samples
        }


    def train(self):

        self.model.train()

        if self.rank == 0:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            print(f"Training output: {self.output_dir.resolve()}", flush=True)

        for epoch in range(self.epochs):

            if self.rank == 0:
                print(f"Epoch {epoch}/{self.epochs}: best_valid_loss={self.best_valid_loss}")

            self.train_data.sampler.set_epoch(epoch)

            learning_rate = self.optimizer.param_groups[0]["lr"]
            train_loss = self._run_train()
            valid_loss = self._run_valid()

            improved = valid_loss["loss"] < self.best_valid_loss
            if improved:
                self.best_valid_loss = valid_loss["loss"]

            if self.rank == 0:
                self._write_metric(epoch + 1, train_loss, valid_loss, learning_rate)
                if improved:
                    self._checkpoint_save(epoch + 1, train_loss, valid_loss)

        dist.barrier()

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
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank

def cleanup():
    dist.destroy_process_group()

def parse_args():
    parser = argparse.ArgumentParser(description="Train the latent diffusion UNet.",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data_path", "--data-path", type=Path,
                        default=Path(__file__).resolve().parent.parent / "data_generation" / "scenes.npy",
                        help="Path to the scenes.npy dataset")
    parser.add_argument("--autoencoder_checkpoint", "--autoencoder-checkpoint",
                        type=Path, required=True,
                        help="Path to a trained autoencoder checkpoint (best.pt)")
    parser.add_argument("--batch_size", "--batch-size", type=int, default=BATCH_SIZE,
                        help="Batch size per process")
    parser.add_argument("--learning_rate", "--learning-rate", type=float, default=LEARNING_RATE,
                        help="Initial learning rate")
    parser.add_argument("--epochs", type=int, default=EPOCHS,
                        help="Number of training epochs")
    parser.add_argument("--lr_step_size", "--lr-step-size", type=int, default=LR_STEP_SIZE,
                        help="Number of epochs between learning rate decays")
    return parser.parse_args()

def main():
    args = parse_args()
    local_rank = setup()

    data = np.load(args.data_path)
    train_data = data[:9500]
    valid_data = data[9500:9750]

    train_dataset = prepare_dataloader(train_data, batch_size=args.batch_size, shuffle=True)
    valid_dataset = prepare_dataloader(valid_data, batch_size=args.batch_size, shuffle=False)

    autoencoder = Autoencoder(dropout=DROPOUT)
    checkpoint = torch.load(args.autoencoder_checkpoint, map_location="cpu", weights_only=True)
    autoencoder.load_state_dict(checkpoint["model_state_dict"])
    
    unet = UNet(dropout=DROPOUT)
    trainer = UNet_trainer(train_data=train_dataset,
                           valid_data=valid_dataset,
                           model=unet,
                           autoencoder=autoencoder,
                           pt_dtype=DATA_TYPE,
                           local_rank=local_rank,
                           epochs=args.epochs,
                           learning_rate=args.learning_rate,
                           lr_step_size=args.lr_step_size)

    trainer.train()
    cleanup()


if __name__ == "__main__":
    main()
