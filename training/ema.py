# training/ema.py

import torch
from torch import nn
from copy import deepcopy

class ExponentialMovingAverage:
    """
    Maintains an exponential moving average of model parameters for evaluation.
    This is a common technique to improve model performance and stability.
    """
    def __init__(self, model: nn.Module, decay: float):
        """
        Args:
            model (nn.Module): The model to track.
            decay (float): The decay factor for the moving average.
        """
        self.decay = decay
        # Create a deepcopy of the model to hold the EMA parameters
        self.ema_model = deepcopy(model)
        # EMA model is used for evaluation, so set it to eval mode
        self.ema_model.eval()

    def update(self, model: nn.Module):
        """
        Update the EMA parameters with the current model parameters.
        This is typically called after each training step.
        """
        with torch.no_grad():
            for p_ema, p in zip(self.ema_model.parameters(), model.parameters()):
                # The EMA update rule: ema_param = decay * ema_param + (1 - decay) * current_param
                p_ema.data.mul_(self.decay).add_(p.data, alpha=1 - self.decay)

    def state_dict(self) -> dict:
        """Returns the state dictionary of the EMA model for checkpointing."""
        return self.ema_model.state_dict()

    def load_state_dict(self, state_dict: dict):
        """Loads the EMA model's state dictionary from a checkpoint."""
        self.ema_model.load_state_dict(state_dict)