#!/usr/bin/env bash
set -e  # Stop the script immediately if any command fails

git switch troubleshoot
unzip ./data_generation/scenes.zip
cd src
torchrun --standalone --nnodes=1 --nproc-per-node=1 autoencoder_trainer.py
