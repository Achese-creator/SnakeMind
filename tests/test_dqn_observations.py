import numpy as np
import pytest

from snakemind.agents.dqn.observations import encode_observation


@pytest.mark.parametrize("direction", [0, 1, 2, 3])
def test_encoder_adds_correct_direction_channel(direction):
    observation = np.zeros((3, 10, 10), dtype=np.int8)
    observation[0, 4, 6] = 1
    observation[1, 4, 5] = 1
    observation[2, 2, 8] = 1

    encoded = encode_observation(
        observation,
        {"direction": direction},
    )

    assert encoded.shape == (7, 10, 10)
    assert np.array_equal(encoded[:3], observation)
    assert encoded[3 + direction, 4, 6] == 1
    assert encoded[3:].sum() == 1


def test_encoder_rejects_invalid_direction():
    observation = np.zeros((3, 10, 10), dtype=np.int8)
    observation[0, 4, 4] = 1

    with pytest.raises(ValueError, match="direction"):
        encode_observation(observation, {"direction": 4})


def test_encoder_rejects_missing_head():
    observation = np.zeros((3, 10, 10), dtype=np.int8)

    with pytest.raises(ValueError, match="exactly one"):
        encode_observation(observation, {"direction": 1})


def test_encoder_rejects_wrong_observation_shape():
    observation = np.zeros((10, 10), dtype=np.int8)

    with pytest.raises(ValueError, match="shape"):
        encode_observation(observation, {"direction": 1})
