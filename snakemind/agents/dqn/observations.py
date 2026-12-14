import numpy as np


def encode_observation(
    observation: np.ndarray,
    info: dict,
) -> np.ndarray:
    """Add four direction channels to a three-channel Snake observation.

    Input channels:
        0: head
        1: body
        2: food

    Additional channels:
        3: facing up
        4: facing right
        5: facing down
        6: facing left

    The active direction channel marks the snake's head position.
    """
    observation = np.asarray(observation, dtype=np.int8)

    if observation.ndim != 3 or observation.shape[0] != 3:
        raise ValueError(
            "Expected observation with shape (3, height, width)."
        )

    direction = info.get("direction")

    if direction not in (0, 1, 2, 3):
        raise ValueError("info['direction'] must be 0, 1, 2 or 3.")

    head_positions = np.argwhere(observation[0] == 1)

    if len(head_positions) != 1:
        raise ValueError("Observation must contain exactly one snake head.")

    encoded = np.zeros(
        (7, observation.shape[1], observation.shape[2]),
        dtype=np.int8,
    )
    encoded[:3] = observation

    head_y, head_x = head_positions[0]
    encoded[3 + direction, head_y, head_x] = 1

    return encoded
