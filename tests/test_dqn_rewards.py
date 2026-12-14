import pytest

from snakemind.agents.dqn.rewards import (
    food_distance_potential,
    shape_reward,
)


def test_food_distance_potential_is_negative_and_normalized():
    info = {"head": (5, 5), "food": (8, 8)}

    assert food_distance_potential(info, board_size=10) == pytest.approx(-1 / 3)


def test_food_distance_potential_is_zero_when_food_is_absent():
    info = {"head": (5, 5), "food": None}

    assert food_distance_potential(info, board_size=10) == 0.0


def test_moving_closer_to_food_produces_positive_shaping():
    current = {"head": (2, 2), "food": (7, 2)}
    next_info = {"head": (3, 2), "food": (7, 2)}

    result = shape_reward(
        reward=-0.01,
        current_info=current,
        next_info=next_info,
        board_size=10,
    )

    assert result > -0.01


def test_moving_away_from_food_produces_negative_shaping():
    current = {"head": (2, 2), "food": (7, 2)}
    next_info = {"head": (1, 2), "food": (7, 2)}

    result = shape_reward(
        reward=-0.01,
        current_info=current,
        next_info=next_info,
        board_size=10,
    )

    assert result < -0.01


def test_terminal_transition_does_not_bootstrap_potential():
    current = {"head": (5, 5), "food": (8, 5)}
    next_info = {"head": (5, 5), "food": (8, 5)}

    result = shape_reward(
        reward=-10.0,
        current_info=current,
        next_info=next_info,
        board_size=10,
        terminated=True,
    )

    assert result == pytest.approx(-10.0 + 3 / 18)


def test_truncated_transition_retains_next_potential():
    current = {"head": (5, 5), "food": (8, 5)}
    next_info = {"head": (6, 5), "food": (8, 5)}

    result = shape_reward(
        reward=-0.01,
        current_info=current,
        next_info=next_info,
        board_size=10,
        terminated=False,
    )

    assert result > -0.01


def test_zero_scale_preserves_original_reward():
    info = {"head": (5, 5), "food": (8, 5)}

    result = shape_reward(
        reward=10.0,
        current_info=info,
        next_info=info,
        board_size=10,
        scale=0.0,
    )

    assert result == 10.0


@pytest.mark.parametrize("board_size", [0, 1])
def test_invalid_board_size_raises(board_size):
    with pytest.raises(ValueError):
        food_distance_potential(
            {"head": (0, 0), "food": (1, 1)},
            board_size,
        )
