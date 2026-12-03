import torch

from vital.trainers.stage2 import detached_phys_embeddings


def test_qa_embeddings_do_not_update_projector():
    projector = torch.nn.Linear(4, 3)
    features = detached_phys_embeddings(projector, torch.randn(2, 4))
    assert not features.requires_grad
    assert all(parameter.grad is None for parameter in projector.parameters())
