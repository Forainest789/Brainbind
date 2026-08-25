import torch

from src.models.backbones.s4ae import S4AEBackbone


def test_capacity_adapter_is_on_the_embedding_gradient_path():
    model = S4AEBackbone(
        modality="fmri",
        C_in=2,
        C=4,
        C_latent=3,
        L=8,
        L_norm=4,
        num_blocks=1,
        num_blocks_decoder=0,
        embedding_dim=6,
        fmri_C_in=None,
        fmri_L=None,
        capacity_adapter_hidden_dim=5,
    )

    embedding = model({"fmri": torch.randn(2, 2, 8)})["embedding"]
    embedding.sum().backward()

    assert embedding.shape == (2, 6)
    assert model.capacity_adapter[0].weight.grad is not None


def test_capacity_adapter_is_absent_by_default():
    model = S4AEBackbone(
        modality="fmri",
        C_in=2,
        C=4,
        C_latent=3,
        L=8,
        L_norm=4,
        num_blocks=1,
        num_blocks_decoder=0,
        embedding_dim=6,
        fmri_C_in=None,
        fmri_L=None,
    )

    assert model.capacity_adapter is None
    assert not any(key.startswith("capacity_adapter.") for key in model.state_dict())
