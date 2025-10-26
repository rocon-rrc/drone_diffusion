# training/trainer.py

import logging
import os
from itertools import cycle

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# Import our new EMA helper
from .ema import ExponentialMovingAverage


class Trainer:
    def __init__(
        self,
        diffusion_model,      # The main nn.Module
        optimizer: torch.optim.Optimizer,
        train_loader: DataLoader,
        device: torch.device,
        workdir: str,
        total_steps: int,
        grad_accum_steps: int = 1,
        lr_scheduler=None,    # Optional: for learning rate scheduling
        ema_decay: float = 0.9999,
        update_ema_every: int = 1,
        warmup_steps: int = 1000,
        log_every: int = 100,
        save_every: int = 1000,
        resume: bool = False,
    ):
        self.model = diffusion_model
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.device = device
        self.workdir = workdir
        os.makedirs(self.workdir, exist_ok=True)

        self.total_steps = total_steps
        self.grad_accum_steps = grad_accum_steps
        self.lr_scheduler = lr_scheduler
        
        # Initialize EMA handler
        self.ema = ExponentialMovingAverage(self.model, decay=ema_decay)
        self.update_ema_every = update_ema_every
        self.warmup_steps = warmup_steps

        self.log_every = log_every
        self.save_every = save_every
        
        self.step = 0
        self.data_iterator = cycle(train_loader)

        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)
        self.logger.info(f"Trainer initialized. Working directory: {self.workdir}")

        if resume:
            self._load_checkpoint()

    def _save_checkpoint(self):
        """Saves the current state to a checkpoint."""
        ckpt_path = os.path.join(self.workdir, f"checkpoint_step_{self.step}.pt")
        state = {
            'step': self.step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'ema_model_state_dict': self.ema.state_dict(),
            'scheduler_state_dict': self.lr_scheduler.state_dict() if self.lr_scheduler else None,
        }
        torch.save(state, ckpt_path)
        self.logger.info(f"[Checkpoint] Saved at step {self.step}")
        
        # Save a 'latest' checkpoint for easy resuming
        latest_path = os.path.join(self.workdir, "checkpoint_latest.pt")
        torch.save(state, latest_path)

    def _load_checkpoint(self):
        """Loads the latest checkpoint from the working directory."""
        latest_path = os.path.join(self.workdir, "checkpoint_latest.pt")
        if not os.path.exists(latest_path):
            self.logger.info("No checkpoint found. Starting from scratch.")
            return

        try:
            checkpoint = torch.load(latest_path, map_location=self.device)
            self.step = checkpoint['step']
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.ema.load_state_dict(checkpoint['ema_model_state_dict'])
            if self.lr_scheduler and 'scheduler_state_dict' in checkpoint:
                self.lr_scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            
            self.logger.info(f"Resumed training from checkpoint at step {self.step}")
        except Exception as e:
            self.logger.error(f"Failed to load checkpoint: {e}. Starting from scratch.")
            self.step = 0

    def train(self):
        """Main training loop."""
        self.logger.info(f"Starting training from step {self.step + 1}...")
        
        progress_bar = tqdm(initial=self.step, total=self.total_steps, desc="Training")
        self.model.train()

        while self.step < self.total_steps:
            self.optimizer.zero_grad()
            
            # --- Gradient Accumulation Loop ---
            for _ in range(self.grad_accum_steps):
                # The data iterator now yields Batch objects directly
                batch = next(self.data_iterator)
                
                # Move batch to the correct device using attribute access
                # This is the line we are fixing:
                trajectories = batch.trajectories.to(self.device)
                conditions = batch.conditions.to(self.device)
                mask = batch.mask.to(self.device)

                # Forward pass to compute loss (we assume model has a p_loss method)
                loss = self.model.p_loss(trajectories, conditions, mask)
                scaled_loss = loss / self.grad_accum_steps
                
                # Backward pass
                scaled_loss.backward()
            
            # --- Update Step ---
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            if self.lr_scheduler:
                self.lr_scheduler.step()

            # --- EMA Update ---
            if self.step >= self.warmup_steps and self.step % self.update_ema_every == 0:
                self.ema.update(self.model)

            self.step += 1
            progress_bar.update(1)

            # --- Logging & Checkpointing ---
            if self.step % self.log_every == 0:
                lr = self.lr_scheduler.get_last_lr()[0] if self.lr_scheduler else self.optimizer.param_groups[0]['lr']
                log_msg = f"Step: {self.step}, Loss: {loss.item():.4f}, LR: {lr:.6f}"
                progress_bar.set_postfix_str(log_msg)
                self.logger.info(log_msg)

            if self.step % self.save_every == 0:
                self._save_checkpoint()
        
        progress_bar.close()
        self._save_checkpoint() # Final save
        self.logger.info("Training completed.")