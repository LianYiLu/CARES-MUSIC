"""DETR-style set-prediction loss for variable-cardinality DOA estimation.

Each sample contains a variable number of true sources K in {1, ..., K_max}.
The regressor head outputs `number_of_slots` predictions, each consisting of
a (angle, presence_logit) pair.

The loss has two terms:

1. Optimal-assignment **angle regression**: We solve a one-to-one assignment
   between the `number_of_slots` predicted angles and the K true angles using
   the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`) on a
   wrapped-L1 cost matrix; we then apply RMSPE on the K matched pairs.

2. **Presence binary classification**: For every slot, the target is 1 if the
   slot was matched to a true angle and 0 otherwise.  We use BCE-with-logits.

The padding convention follows the rest of this codebase:
    true_angles[:, :K] -- the K real angles (in [-pi/2, pi/2])
    true_angles[:, K:] -- np.pi sentinel padding
so K = argmax(true_angles, dim=1) per sample, exactly like
`MinimalPermutationRMSPE`.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def _wrapped_difference(predicted, truth):
    """Per-element wrapped difference in (-pi/2, pi/2]."""
    return torch.fmod(predicted - truth + math.pi / 2, math.pi) - math.pi / 2


class DETRDoALoss(nn.Module):
    """DETR-style set-prediction loss for DOA estimation.

    Parameters
    ----------
    number_of_slots : int
        Output cardinality of the head (M_slots).  Default 7 to match the
        existing peak_finder.
    presence_weight : float
        Multiplier on the BCE presence loss (lambda in the paper).
    device : torch.device
    """

    def __init__(
            self,
            number_of_slots=7,
            presence_weight=1.0,
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    ):
        super().__init__()
        self.number_of_slots = number_of_slots
        self.presence_weight = float(presence_weight)
        self.device = device

    def loss(self, predicted_angles, presence_logits, true_angles):
        """Compute the DETR DoA loss.

        Parameters
        ----------
        predicted_angles : Tensor, shape [B, M_slots]
        presence_logits  : Tensor, shape [B, M_slots]
        true_angles      : Tensor, shape [B, M_target] (M_target may differ
            from M_slots; only the leading K columns matter).
        """
        batch_size = true_angles.shape[0]
        # K per sample, derived from the pi-padding convention.
        K_per_sample = torch.argmax(true_angles, dim=1)

        angle_loss_acc = torch.zeros((), device=self.device, dtype=predicted_angles.dtype)
        presence_loss_acc = torch.zeros((), device=self.device, dtype=predicted_angles.dtype)

        for batch_index in range(batch_size):
            K = int(K_per_sample[batch_index].item())
            pred_angle = predicted_angles[batch_index]            # [M_slots]
            logits     = presence_logits[batch_index]             # [M_slots]
            true       = true_angles[batch_index, :K]             # [K]

            # 1) Build M_slots x K cost matrix (wrapped absolute distance).
            #    Detached for Hungarian; the algorithm itself is not differentiable.
            with torch.no_grad():
                cost = _wrapped_difference(pred_angle[:, None], true[None, :]).abs()
                row_ind, col_ind = linear_sum_assignment(cost.cpu().numpy())

            # 2) Angle regression on the K matched slots (RMSPE, wrapped).
            diff_matched = _wrapped_difference(pred_angle[row_ind], true[col_ind])
            angle_loss = (diff_matched ** 2).mean().sqrt()

            # 3) Presence BCE on all M_slots: 1 for matched, 0 for unmatched.
            target = torch.zeros(self.number_of_slots, device=self.device, dtype=logits.dtype)
            target[row_ind] = 1.0
            presence_loss = F.binary_cross_entropy_with_logits(logits, target)

            angle_loss_acc = angle_loss_acc + angle_loss
            presence_loss_acc = presence_loss_acc + presence_loss

        return (angle_loss_acc + self.presence_weight * presence_loss_acc) / batch_size
