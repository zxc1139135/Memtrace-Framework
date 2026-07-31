import torch

from astramia.trajectory import content_basis, trajectory_embedding


def test_content_basis_and_embedding_shape():
    torch.manual_seed(3)
    embeddings = torch.randn(8, 6)
    layers = [embeddings + 0.1 * torch.randn(8, 6) for _ in range(3)]
    basis = content_basis(embeddings, beta=0.9)
    encoded = trajectory_embedding(layers, embeddings, beta=0.9)
    assert basis.shape[0] == 6
    assert encoded.shape == (18,)
    assert torch.isfinite(encoded).all()
