import json
import shutil
import sys

import numpy as np
import pytest

from lsq_iod.tracking.transfer_models import fit, predict


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    pytest.importorskip("torch")
    rng = np.random.default_rng(83)
    z = rng.uniform(-0.8, 0.8, (144, 3))
    x = np.repeat(z[:, None, :], 12, axis=1)
    x[..., 1] *= np.linspace(-1.0, 1.0, 12)
    y = [0.1, -0.03, 0.12] + z * [1.2, -0.8, 0.3]
    output = tmp_path_factory.mktemp("transfer")
    lock = fit(x[:112], y[:112], x[112:], y[112:], output)
    return output, lock, x[112:], y[112:], y[:112]


def test_validation_selects_a_correction_for_a_known_ordered_signal(trained):
    output, lock, x, y, train_y = trained
    predictions = predict(x, output)
    for name, result in predictions.items():
        rms = np.sqrt(np.mean(np.sum((result - y) ** 2, axis=1)))
        assert rms == pytest.approx(lock["validation_rmse_m"][name])
    assert lock["selected"] == min(lock["validation_rmse_m"], key=lock["validation_rmse_m"].get)
    np.testing.assert_array_equal(predictions["physics"], 0)
    np.testing.assert_allclose(predictions["mean"][0], train_y.mean(0))
    assert lock["validation_rmse_m"]["ridge"] < 0.1 * lock["validation_rmse_m"]["physics"]
    assert lock["validation_rmse_m"]["gru"] < 0.4 * lock["validation_rmse_m"]["physics"]
    # Forward and reversed tapes have the same mean but opposite slopes in channel two.
    backwards = predict(x[:, ::-1], output)["ridge"]
    np.testing.assert_allclose(backwards[:, 1], -0.06 - y[:, 1], atol=0.04)
    far = predict(100 * x, output)
    for name in ("ridge", "gru"):
        assert np.max(np.linalg.norm(far[name], axis=1)) <= lock["correction_cap_m"] + 1e-12


def test_numpy_replay_matches_pytorch_native_gate_and_readout(trained, monkeypatch):
    import torch

    output, lock, x, _, _ = trained
    with np.load(output / "transfer-weights.npz", allow_pickle=False) as weights:
        tape = torch.from_numpy(np.clip((x - weights["center"]) / weights["scale"], -6, 6).astype("f4"))
        predictions = []
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            for i in range(len(lock["gru_seeds"])):
                native = torch.nn.GRU(x.shape[2], 16, batch_first=True)
                head = torch.nn.Linear(16 + x.shape[2], 3)
                for module in (native, head):
                    module.load_state_dict({k: torch.from_numpy(weights[k][i]) for k in module.state_dict()})
                _, hidden = native(tape)
                predictions.append(head(torch.cat([hidden.squeeze(0), tape.mean(1)], dim=1)).numpy())
        expected = weights["target_mean"] + weights["target_scale"] * np.mean(predictions, axis=0)
        limit = float(weights["limit_m"])
    for row in expected:
        if np.linalg.norm(row) > limit:
            row *= limit / np.linalg.norm(row)
    monkeypatch.setitem(sys.modules, "torch", None)
    np.testing.assert_allclose(predict(x, output)["gru"], expected, rtol=1e-5, atol=1e-6)


def test_future_bins_and_shortened_targets_are_rejected_before_training(tmp_path):
    x, y = np.zeros((4, 12, 3)), np.zeros((4, 3))
    with pytest.raises(ValueError, match="12"):
        fit(np.pad(x, ((0, 0), (0, 1), (0, 0))), y, x, y, tmp_path)
    with pytest.raises(ValueError, match="target"):
        fit(x, y[:-1], x, y, tmp_path)
    assert not list(tmp_path.iterdir())


def test_replay_rejects_an_artifact_from_a_different_fit(trained, tmp_path):
    output, _, x, _, _ = trained
    shutil.copyfile(output / "learners.json", tmp_path / "learners.json")
    np.savez(tmp_path / "transfer-weights.npz", center=x.mean((0, 1)))
    with pytest.raises(ValueError, match="do not match"):
        predict(x, tmp_path)
    assert json.loads((tmp_path / "learners.json").read_text())["training_origins"] == 112
