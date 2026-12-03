import torch

from vital.losses import (
    CrossSampleOrdinalSupervision,
    LossRegistry,
    PlaceValueAwareNumericalSupervision,
    build_loss_registry,
)


def test_auxiliary_hr_loss_key_and_gradient():
    prediction = torch.tensor([60.0, 80.0], requires_grad=True)
    target = torch.tensor([62.0, 76.0])
    loss, logs = LossRegistry({"l_aux": 1.0}).compute(
        {"phys_pred_hr": prediction, "gt_hr": target}
    )
    assert set(logs) == {"l_aux", "total"}
    loss.backward()
    assert prediction.grad is not None


def test_standard_loss_class_names():
    pv = PlaceValueAwareNumericalSupervision(range(10))
    ordinal = CrossSampleOrdinalSupervision()
    assert pv.__class__.__name__ == "PlaceValueAwareNumericalSupervision"
    assert ordinal.__class__.__name__ == "CrossSampleOrdinalSupervision"


def test_legacy_loss_keys_are_rejected():
    for key in ("phys_hr_mse", "numeric_hr", "domain_generalization"):
        try:
            build_loss_registry({key: {"weight": 1.0}})
        except ValueError as error:
            assert key in str(error)
        else:
            raise AssertionError(f"legacy key {key} was accepted")
