"""Tests for small helpers in the model utils modules."""

import importlib
import logging

import numpy as np
import pytest
import torch

from deepcleanhybrid.model.utils import attention_entropy, get_grad_norm

ALL_CHANS = [f"H1:CH-{i:02d}" for i in range(20)]
BASELINE = ALL_CHANS[:5]
NOISY_POOL = ALL_CHANS[5:]


@pytest.fixture(params=["deepcleanhybrid", "perchannelcnn"])
def select_chans(request):
    return importlib.import_module(f"{request.param}.model.utils").select_chans


class TestSelectChans:
    def test_keeps_all_baseline_channels_first(self, select_chans):
        _, names, _ = select_chans(ALL_CHANS, BASELINE, NOISY_POOL, [3])
        assert names[: len(BASELINE)] == BASELINE

    def test_samples_requested_number_without_duplicates(self, select_chans):
        np.random.seed(0)
        _, names, noisy = select_chans(ALL_CHANS, BASELINE, NOISY_POOL, [7])
        assert len(noisy) == 7
        assert len(set(names)) == len(names)
        assert set(noisy) <= set(NOISY_POOL)

    def test_indices_match_names(self, select_chans):
        idx, names, _ = select_chans(ALL_CHANS, BASELINE, NOISY_POOL, [4])
        assert [ALL_CHANS[i] for i in idx] == names

    def test_caps_at_pool_size(self, select_chans):
        _, _, noisy = select_chans(ALL_CHANS, BASELINE, NOISY_POOL, [100])
        assert sorted(noisy) == sorted(NOISY_POOL)

    def test_reproducible_with_seed(self, select_chans):
        np.random.seed(42)
        first = select_chans(ALL_CHANS, BASELINE, NOISY_POOL, [2, 4, 6])
        np.random.seed(42)
        second = select_chans(ALL_CHANS, BASELINE, NOISY_POOL, [2, 4, 6])
        assert first == second


class TestAttentionEntropy:
    def test_uniform_attention_is_one(self):
        C = 8
        attn = torch.full((3, 2, C, C), 1.0 / C)
        assert attention_entropy(attn).item() == pytest.approx(1.0, abs=1e-5)

    def test_one_hot_attention_is_zero(self):
        C = 8
        attn = torch.eye(C).expand(3, 2, C, C)
        assert attention_entropy(attn).item() == pytest.approx(0.0, abs=1e-5)

    def test_unnormalized_uniform_is_log_c(self):
        C = 8
        attn = torch.full((1, 1, C, C), 1.0 / C)
        value = attention_entropy(attn, normalize=False).item()
        assert value == pytest.approx(np.log(C), rel=1e-5)


class TestGetGradNorm:
    def test_matches_global_l2_norm(self):
        model = torch.nn.Linear(10, 3)
        model(torch.randn(4, 10)).sum().backward()
        grads = torch.cat([p.grad.flatten() for p in model.parameters()])
        expected = torch.linalg.vector_norm(grads).item()
        assert get_grad_norm(model.parameters()) == pytest.approx(expected, rel=1e-5)

    def test_zero_without_gradients(self):
        assert get_grad_norm(torch.nn.Linear(3, 3).parameters()) == 0.0


@pytest.mark.parametrize("pkg", ["deepclean", "deepcleanhybrid", "perchannelcnn"])
class TestGetDevice:
    def test_cpu(self, pkg):
        utils = importlib.import_module(f"{pkg}.model.utils")
        assert utils.get_device("cpu").type == "cpu"
        assert utils.get_device("CPU").type == "cpu"

    def test_cuda_falls_back_to_cpu(self, pkg, monkeypatch, caplog):
        utils = importlib.import_module(f"{pkg}.model.utils")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        with caplog.at_level(logging.WARNING):
            assert utils.get_device("cuda:0").type == "cpu"


class TestDeepCleanTrain:
    def _loader(self, n=4, C=3, L=512):
        x = torch.randn(n, C, L)
        y = torch.randn(n, L)
        return torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(x, y), batch_size=2
        )

    def test_runs_with_validation(self, tmp_path, monkeypatch):
        from deepclean.logger import Logger
        from deepclean.model import utils
        from deepclean.model.deepclean import DeepClean

        monkeypatch.chdir(tmp_path)
        model = DeepClean(3)
        history = utils.train(
            self._loader(),
            model,
            torch.nn.MSELoss(),
            torch.device("cpu"),
            torch.optim.Adam(model.parameters(), lr=1e-3),
            None,
            val_loader=self._loader(),
            max_epochs=1,
            logger=Logger(outdir="out", metrics=["loss"]),
        )
        assert len(history["train_loss"]) == 1
        assert history["val_loss"][0] > 0

    def test_dynamic_channels_not_supported(self):
        from deepclean.model import utils
        from deepclean.model.deepclean import DeepClean

        model = DeepClean(3)
        with pytest.raises(NotImplementedError):
            utils.train(
                self._loader(),
                model,
                torch.nn.MSELoss(),
                torch.device("cpu"),
                torch.optim.Adam(model.parameters()),
                None,
                dynamic_channels=True,
            )
