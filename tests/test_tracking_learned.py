import numpy as np
import pytest

pytest.importorskip("torch")

from lsq_iod.tracking.learned import gate_weights, load_gate, save_gate, train_gate


def _paired_sequences(groups, seed):
    rng = np.random.default_rng(seed)
    # Three histories have the same noise and prefix; their final feature
    # identifies which one continued. No earlier posterior can distinguish them.
    noise = rng.normal(scale=0.08, size=(groups, 1, 4, 3))
    x = np.repeat(noise, 3, axis=1)
    x[:, :, -1, :] += np.eye(3) * 2.0
    return x.reshape(-1, 4, 3), np.tile(np.arange(3), groups)


@pytest.mark.parametrize("arch", ["gru", "transformer"])
def test_learns_only_from_visible_evidence_and_restores_inference(tmp_path, arch):
    x, y = _paired_sequences(16, 7)
    vx, vy = _paired_sequences(6, 193)
    gate = train_gate(arch, x, y, vx, vy, seed=11, epochs=20)
    weights = gate_weights(gate, vx)
    np.testing.assert_allclose(weights.sum(axis=-1), 1, atol=1e-6)
    np.testing.assert_array_equal(weights[:, -1].argmax(axis=-1), vy)
    # The three modes remain plausible while their observed prefixes are identical.
    assert weights[:, :3].max() < 0.65
    np.testing.assert_allclose(gate_weights(gate, vx[:, :3]), weights[:, :3], rtol=1e-5, atol=1e-6)
    assert gate.val_nll < np.log(3)
    file = tmp_path / "gate.npz"
    save_gate(gate, file)
    restored = load_gate(file)
    assert restored.best_epoch == gate.best_epoch
    np.testing.assert_array_equal(gate_weights(restored, vx), weights)
