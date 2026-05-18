"""Hinton et al. (2015) arXiv:1503.02531 — distillation loss.

Section 2:
  - Soft targets: q_i = exp(z_i/T) / sum_j exp(z_j/T)
  - Train student with CE to soft targets at temperature T, scaled by T^2
  - Plus CE to hard labels at temperature T=1 on the same student logits
  - Hard-term weight should be considerably smaller than soft (speech: 0.5)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def softmax_with_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Eq. (1) in the paper."""
    return F.softmax(logits / temperature, dim=1)


class HintonDistillationLoss(nn.Module):
    """Paper Eq. combined objective (Section 2, paragraph 4).

    L = w_soft * T^2 * CE_soft(σ(z_s/T), σ(z_t/T))
      + w_hard * CE_hard(y, σ(z_s/1))

    CE_soft uses teacher probabilities as targets (detach).
    """

    def __init__(
        self,
        temperature: float = 20.0,
        w_soft: float = 1.0,
        w_hard: float = 0.1,
    ):
        super().__init__()
        self.temperature = temperature
        self.w_soft = w_soft
        self.w_hard = w_hard

    def forward(self, student_logits, teacher_logits, targets):
        t = self.temperature
        # Cross-entropy with soft targets (equivalent to KL up to constant)
        soft_teacher = softmax_with_temperature(teacher_logits.detach(), t)
        log_soft_student = F.log_softmax(student_logits / t, dim=1)
        soft_loss = -(soft_teacher * log_soft_student).sum(dim=1).mean()

        hard_loss = F.cross_entropy(student_logits, targets)
        total = self.w_soft * (t * t) * soft_loss + self.w_hard * hard_loss
        return total, soft_loss, hard_loss


# Alias for generic vision pipeline (alpha = w_soft / (w_soft + w_hard) style)
class KnowledgeDistillationLoss(HintonDistillationLoss):
    """Backward-compatible wrapper using alpha on the soft term."""

    def __init__(self, temperature: float = 4.0, alpha: float = 0.7):
        w_hard = max(1.0 - alpha, 1e-8)
        super().__init__(
            temperature=temperature,
            w_soft=alpha,
            w_hard=w_hard,
        )
