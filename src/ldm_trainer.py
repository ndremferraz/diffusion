import os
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

from model import UNet

# AdamW optimizer parameters
LEARNING_RATE = 6e-4
MAX_ITERS = 600000
WEIGHT_DECAY = 1e-1
BETA1 = 0.9
BETA2 = 0.95
GRAD_CLIP = 1.0
DROPOUT = 0.1

# Learning rate decay settings
LR_STEP_DIVISOR = 5
LR_STEP_GAMMA = 0.5
LR_STEP_SIZE = 20

BATCH_SIZE = 16
EVAL_INTERVAL = 100
DATA_TYPE = torch.float32

class LDM_trainer:

    def __init__(self,
                 train_data: DataLoader,
                 valid_data: DataLoader, 
                 model: UNet,
                 pt_dtype: torch.dtype,
                 local_rank: int,
                 epochs: int = 100):

        self.local_rank = local_rank
        self.device = torch.device("cuda", self.local_rank)

        self.model = model.to(device=self.device,dtype=pt_dtype)
        self.model = DDP(self.model, device_ids=[self.local_rank])

        self.train_data = train_data
        self.test_data = valid_data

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
        self.train_losses: list[float] = []
        self.valid_losses: list[float] = []
        self.best_valid_loss = float("inf")

    def _batch_run():

        return 0

    def _run_valid():

        return 0

    def _checkpoint():

        return 0

    def _write_metric():

        return 0

    def train(self):

        for i in range(self.epochs):

            self.model.train()

            ## Implement Training here

        return 0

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

def main():
    local_rank = setup()

    train_np = np.load('../data_generation/scenes.npy')
    valid_np = np.load('../data_generation/scenes.npy')

    train_dataset = prepare_dataloader(train_np, batch_size=BATCH_SIZE, shuffle=True)
    valid_dataset = prepare_dataloader(valid_np, batch_size=BATCH_SIZE, shuffle=False)

    model = UNet(droput=DROPOUT)
    trainer = LDM_trainer(train_data=train_dataset,
                          valid_data=valid_dataset,
                          model=model,
                          pt_dtype=DATA_TYPE,
                          local_rank=local_rank)

    trainer.train()

    cleanup()


if __name__ == "__main__":
    main()
