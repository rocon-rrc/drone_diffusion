import os
import sys
import argparse
import torch
import numpy as np
from pathlib import Path

# Add the project root to the Python path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from utils.logger import setup_logger, log_config
from utils.config import load_config, ConfigError
from diffusion.core import GaussianDiffusion # Will be a PyTorch nn.Module
from diffusion.model import TemporalUnet      # Will be a PyTorch nn.Module
from data.dataset import DiffusionTrajDataset # Will be a torch.utils.data.Dataset
from torch.utils.data import DataLoader
from training.trainer import Trainer          # Will be converted to a PyTorch trainer
from data.loader import Batch # Import the dataclass


def parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Train a Gaussian Diffusion model")
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        required=True,
        help="Path to the configuration file (e.g., experiment.yaml)",
    )
    return parser.parse_args()

def collate_fn(batch_list: list[dict]) -> Batch:
    """Collates a list of dictionary samples into a single Batch object."""
    # This is the default collate behavior, but now we wrap it in our dataclass
    collated = torch.utils.data.default_collate(batch_list)
    return Batch(
        trajectories=collated['trajectories'],
        conditions=collated['conditions'],
        mask=collated['mask']
    )


def main() -> None:
    """Main training script."""
    args = parse_args()

    try:
        config = load_config(args.config)
        config.workdir = str(Path(config.workdir).expanduser().resolve())
    except ConfigError as e:
        print(f"[ERROR] Failed to load configuration: {e}", file=sys.stderr)
        sys.exit(1)

    # Setup logging (remains the same)
    setup_logger(log_file=os.path.join(config.workdir, "training.log"))
    log_config(config)

    # --- PyTorch specific setup ---
    # 1. Set device (GPU or CPU)
    device = torch.device("cpu") #torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. Set random seed for reproducibility
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    # --- End PyTorch specific setup ---

    # Dataset and DataLoader
    ds = DiffusionTrajDataset(
        dataset_path=config.dataset_path,
        horizon=config.horizon,
        max_path_length=config.max_path_length,
    )

    # Use PyTorch's native DataLoader
    loader = DataLoader(
        dataset=ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,  # Recommended for performance
        pin_memory=True, # Recommended for performance
        collate_fn=collate_fn
    )

    # Model definition
    # Note: These will be PyTorch nn.Module subclasses
    model = TemporalUnet(
        horizon=config.horizon,
        transition_dim=ds.transition_dim,
        cond_dim=ds.obs_dim,
        dim=config.dim,
        dim_mults=config.dim_mults,
        attention=config.attention,
    ).to(device) # Move the model to the selected device

    diffusion = GaussianDiffusion(
        model=model, # Pass the instantiated model object
        horizon=config.horizon,
        observation_dim=ds.obs_dim,
        action_dim=ds.action_dim,
        n_timesteps=config.n_timesteps,
        clip_denoised=config.clip_denoised,
        predict_epsilon=config.predict_epsilon,
    ).to(device) # Also move the diffusion wrapper to the device

    # Optimizer
    optimizer = torch.optim.Adam(
        diffusion.parameters(),
        lr=config.learning_rate
    )
    
    # The trainer class will now be designed for PyTorch.
    # It will manage the model, optimizer, and training loop internally.
    trainer = Trainer(
        diffusion_model=diffusion,
        optimizer=optimizer,
        train_loader=loader,
        device=device,
        workdir=config.workdir,
        total_steps=config.total_steps,
        log_every=config.log_every,
        save_every=config.save_every,
        ema_decay=config.ema_decay, # EMA is handled inside the PyTorch trainer
        grad_accum_steps=config.grad_accum_steps,
        update_ema_every=config.update_ema_every,
        warmup_steps=config.warmup_steps,
        resume=config.resume,
    )
    
    # The training loop is started without needing to pass an RNG key
    trainer.train()


if __name__ == "__main__":
    main()