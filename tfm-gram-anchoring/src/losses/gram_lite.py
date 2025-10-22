import torch
import torch.nn as nn

class GramLite(nn.Module):
    """
    GA-lite: preserva gram matrices a partir de un subconjunto de tokens.
    Diseñada para ser estable en GPU (submuestreo) y barata.
    """
    def __init__(self, token_subsample: int = 256):
        super().__init__()
        self.token_subsample = token_subsample

    @torch.no_grad()
    def _subsample(self, X: torch.Tensor) -> torch.Tensor:
        # X: (B, N, D)
        B, N, D = X.shape
        n_keep = min(self.token_subsample, N)
        idx = torch.randperm(N, device=X.device)[:n_keep]
        return X[:, idx, :]

    def forward(self, student_tokens: torch.Tensor, teacher_tokens: torch.Tensor) -> torch.Tensor:
        # student/teacher: (B, N, D), sin normalizar
        with torch.no_grad():
            T = self._subsample(teacher_tokens)
            Gt = torch.einsum('bnd,bmd->bnm', T, T)  # (B, n, n)

        S = self._subsample(student_tokens)          # grad sólo aquí
        Gs = torch.einsum('bnd,bmd->bnm', S, S)
        return torch.mean((Gs - Gt) ** 2)