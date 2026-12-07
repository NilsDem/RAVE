import gin
import pytest
import torch
import torch.nn as nn

from rave import spectro_discriminator

gin.enter_interactive_mode()

def _parse_v4_config(bindings=None):
    gin.clear_config()
    gin.parse_config_files_and_bindings(["v4.gin"], bindings or [])


def test_v4_spectro_discriminator_forward():
    _parse_v4_config([
        "spectro_discriminator.SpectroDiscriminator.capacity = 2",
    ])

    discriminator = gin.get_configurable(
        "spectro_discriminator.SpectroDiscriminator")()
    x = torch.randn(2, 1, 4096*16)

    with torch.no_grad():
        features = discriminator(x)

    assert len(features) == 6
    for scale_features in features:
        assert len(scale_features) == 7
        for feature_map in scale_features:
            assert feature_map.shape[0] == x.shape[0]
            assert feature_map.ndim == 4
            assert torch.isfinite(feature_map).all()


def _small_discriminator(norm, n_channels=1):
    return spectro_discriminator.SpectroDiscriminator(
        n_ffts=[256, 512], hop_lengths=[64, 128], capacity=4, channels=[1, 2, 4, 4, 4, 8],
        n_channels=n_channels, norm=norm)


@pytest.mark.parametrize("n_channels", [1, 2])
def test_discriminator_norm_layers(n_channels):
    instance = _small_discriminator("instance", n_channels)
    group = _small_discriminator("group", n_channels)
    assert not any(isinstance(m, nn.GroupNorm) for m in instance.modules())
    assert not any(isinstance(m, nn.InstanceNorm2d) for m in group.modules())
    # same modules in the same order: the group norm only adds its per-channel affine tensors
    kept = [k for k in group.state_dict() if k.split(".")[-2] not in ("ln1", "ln2", "pre_ln")]
    assert list(instance.state_dict()) == kept
    x = torch.randn(2, n_channels, 4096)
    for discriminator in (instance, group):
        features = discriminator.discriminators(x)
        assert all(torch.isfinite(f).all() for scale in features for f in scale)


def test_discriminator_norm_from_gin():
    gin.clear_config()
    gin.parse_config("spectro_discriminator.SpectroDiscriminator.norm = 'group'")
    discriminator = spectro_discriminator.SpectroDiscriminator(
        n_ffts=[256], hop_lengths=[64], capacity=4, channels=[1, 2, 4, 4, 4, 8])
    gin.clear_config()
    assert any(isinstance(m, nn.GroupNorm) for m in discriminator.modules())


def test_discriminator_unknown_norm():
    with pytest.raises(ValueError):
        _small_discriminator("batch")


def test_v4_config_uses_group_norm():
    _parse_v4_config(["spectro_discriminator.SpectroDiscriminator.capacity = 2"])
    discriminator = gin.get_configurable("spectro_discriminator.SpectroDiscriminator")()
    assert any(isinstance(m, nn.GroupNorm) for m in discriminator.modules())
    assert not any(isinstance(m, nn.InstanceNorm2d) for m in discriminator.modules())


def test_v4_config_norm_can_be_overridden():
    _parse_v4_config(["spectro_discriminator.SpectroDiscriminator.capacity = 2",
                      "spectro_discriminator.SpectroDiscriminator.norm = 'instance'"])
    discriminator = gin.get_configurable("spectro_discriminator.SpectroDiscriminator")()
    assert any(isinstance(m, nn.InstanceNorm2d) for m in discriminator.modules())


def test_discriminator_norm_is_required():
    # no norm in the config: building the discriminator fails (no silent default)
    gin.clear_config()
    with pytest.raises(RuntimeError, match="norm"):
        spectro_discriminator.SpectroDiscriminator(
            n_ffts=[256], hop_lengths=[64], capacity=4, channels=[1, 2, 4, 4, 4, 8])


@pytest.mark.parametrize("n_channels", [1, 2])
def test_v4_newdiscrim_config_and_forward(n_channels):
    gin.clear_config()
    gin.parse_config_files_and_bindings(
        ["v4_newdiscrim.gin"],
        ["spectro_discriminator.SpectroDiscriminator.capacity = 2",
         f"RAVE.n_channels = {n_channels}"],
    )
    discriminator = gin.get_configurable("spectro_discriminator.SpectroDiscriminator")(
        n_channels=n_channels
    )
    assert not any(isinstance(m, (nn.GroupNorm, nn.InstanceNorm2d)) for m in discriminator.modules())
    assert any(hasattr(m, "weight_g") for m in discriminator.modules())
    assert len(discriminator.sub_discriminators()) == 6

    x = torch.randn(2, n_channels, 4096 * 16)
    with torch.no_grad():
        features = discriminator(x)
    assert len(features) == 6
    # 2D patch output preserves both frequency (>1 for nfft >= 256) and time dimensions
    assert features[-1][-1].shape[-2] > 1
    assert all(torch.isfinite(f).all() for scale in features for f in scale)
    gin.clear_config()


def test_relativistic_gan_and_gp_floor():
    from rave import core

    a = torch.zeros(2, 1, 8, 16)
    b = torch.zeros(2, 1, 8, 16)
    loss_dis, loss_gen = core.relativistic_gan(a, b)
    expected = torch.tensor(2.0).log()
    torch.testing.assert_close(2.0 * loss_dis, expected)
    torch.testing.assert_close(loss_gen, expected)

    # Higher real score lowers D loss and raises G loss
    d_better, g_harder = core.relativistic_gan(a + 2.0, b - 2.0)
    assert d_better < loss_dis
    assert g_harder > loss_gen


def test_import_weights_copies_each_key_and_projections():
    import rave

    gin.clear_config()
    gin.parse_config_files_and_bindings(
        ["v4_newdiscrim.gin"],
        ["CAPACITY = 2", "LATENT_SIZE = 8", "spectro_discriminator.SpectroDiscriminator.capacity = 2", "RAVE.n_channels = 1"],
    )
    src = rave.RAVE()
    dst = rave.RAVE()
    src.projections["pca_0"] = torch.arange(24, dtype=torch.float32).reshape(3, 8)
    with torch.no_grad():
        for i, (_, p) in enumerate(src.encoder.named_parameters()):
            p.fill_(float(i + 1) * 0.01)
    weights = {
        k: v.clone()
        for k, v in src.state_dict().items()
        if k.startswith(("encoder.", "projections."))
    }
    dst.import_weights(weights, strict=True)
    for k, v in src.encoder.state_dict().items():
        torch.testing.assert_close(dst.encoder.state_dict()[k], v)
    torch.testing.assert_close(dst.projections["pca_0"], src.projections["pca_0"])
    gin.clear_config()
