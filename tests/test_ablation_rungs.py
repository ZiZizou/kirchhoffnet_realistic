import torch

from hw import HWConfig, HWConstraints
from stage_transfer import StageTransfer


def test_identity_transfer_is_clamped_copy_without_parameters():
    hw = HWConfig(constraints=HWConstraints(hw_compliance=True, hw_clamp_transfer=True))
    transfer = StageTransfer(3, 3, activation="identity", hw=hw)
    x = torch.tensor([[-8.0, -1.25, 9.0], [0.0, 2.0, -3.0]])
    expected = torch.clamp(x, -hw.units.x_hard, hw.units.x_hard)
    assert torch.equal(transfer(x), expected)
    assert list(transfer.parameters()) == []
    assert transfer.activation == "identity"


def test_none_and_identity_are_same_parameter_free_transfer():
    """identity names the explicit no-transform copy; none remains backward-compatible."""
    hw = HWConfig(constraints=HWConstraints(hw_compliance=True, hw_clamp_transfer=True))
    x = torch.tensor([[-8.0, -1.25, 9.0], [0.0, 2.0, -3.0]])
    none = StageTransfer(3, 3, activation="none", hw=hw)
    identity = StageTransfer(3, 3, activation="identity", hw=hw)
    torch.testing.assert_close(none(x), identity(x), rtol=0, atol=0)
    assert not list(none.parameters()) and not list(identity.parameters())



def test_one_way_toy_current_and_legacy_preset_hashes():
    import pytest
    import hw as hw_mod
    from hw.constraints import compliance_legs, leg_factors
    from hw.units import HWUnits

    with pytest.raises(ValueError, match="requires hw_compliance"):
        HWConstraints(hw_one_way_edges=True)
    units = HWUnits()
    ip = torch.tensor([[4.0, 4.0]], dtype=torch.float64)
    im = torch.tensor([[2.0, 2.0]], dtype=torch.float64)
    xd = torch.tensor([[0.2, -0.2]], dtype=torch.float64)
    xs = torch.tensor([[0.1, -0.1]], dtype=torch.float64)
    polarity = torch.tensor([1, -1])
    got_d, got_s = compliance_legs(ip, im, xd, xs, units, one_way_polarity=polarity)
    ft_d, fb_d = leg_factors(xd, units)
    ft_s, fb_s = leg_factors(xs, units)
    torch.testing.assert_close(got_d, torch.cat((ip[:, :1] * ft_d[:, :1], -im[:, 1:] * fb_d[:, 1:]), dim=1))
    torch.testing.assert_close(got_s, torch.cat((im[:, :1] * ft_s[:, :1], -ip[:, 1:] * fb_s[:, 1:]), dim=1))
    assert torch.count_nonzero(im[:, :1]) == 1 and torch.count_nonzero(ip[:, 1:]) == 1
    assert HWConfig.from_dict(hw_mod.load_preset("phase3a_full")).hash() == "9c9fe3fe9ec3"
    assert HWConfig.from_dict(hw_mod.load_preset("phase3a_core")).hash() == "eda59b5b6e0c"
    assert HWConfig.from_dict(hw_mod.load_preset("phase3a_full_oneway")).hash() == "3b971c1b517f"


def test_one_way_audit_checkpoint_roundtrip_and_spectre_rejection(tmp_path):
    import pytest
    import hw as hw_mod
    import torch
    from hw.audit import load_model
    from export.spectre_export import export_model

    hw = HWConfig.from_dict(hw_mod.load_preset("phase3a_full_oneway"))
    model = load_model(None, hw)
    checkpoint = tmp_path / "oneway.pt"
    torch.save(model.state_dict(), checkpoint)
    restored = load_model(str(checkpoint), hw)
    assert restored.state_dict().keys() == model.state_dict().keys()
    assert all(stage.hw.constraints.hw_one_way_edges for stage in restored.net.core.stages)
    with pytest.raises(NotImplementedError, match="hw_one_way_edges"):
        export_model(restored, tmp_path / "spectre", mode="hw", hw=hw)
