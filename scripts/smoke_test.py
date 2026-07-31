from __future__ import annotations

import numpy as np
import torch

from astramia.continuum import ContinuumModel
from astramia.trajectory import trajectory_embedding


def main() -> None:
    torch.manual_seed(5)
    embeddings = torch.randn(16, 8)
    recall = []
    creation = []
    for _ in range(8):
        recall.append(trajectory_embedding([embeddings + 0.02 * torch.randn(16, 8) for _ in range(2)], embeddings).numpy())
        drift = torch.linspace(0, 1, 16).unsqueeze(1)
        creation.append(trajectory_embedding([embeddings + drift * torch.randn(1, 8) for _ in range(2)], embeddings).numpy())
    model = ContinuumModel.fit(np.asarray(recall), np.asarray(creation), kappa=0.25)
    print({"recall_score": model.score(np.mean(recall, axis=0)), "creation_score": model.score(np.mean(creation, axis=0))})


if __name__ == "__main__":
    main()
