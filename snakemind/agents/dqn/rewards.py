def food_distance_potential(info: dict, board_size: int) -> float:
    """Return a normalized negative Manhattan distance to the food."""
    if board_size < 2:
        raise ValueError("board_size must be at least 2.")

    food = info.get("food")
    head = info.get("head")

    # A board-filling terminal state has no remaining food.
    if food is None:
        return 0.0

    if head is None:
        raise ValueError("head must be present when food exists.")

    distance = abs(head[0] - food[0]) + abs(head[1] - food[1])
    maximum_distance = 2 * (board_size - 1)

    return -distance / maximum_distance


def shape_reward(
    reward: float,
    current_info: dict,
    next_info: dict,
    board_size: int,
    gamma: float = 0.99,
    scale: float = 1.0,
    terminated: bool = False,
) -> float:
    """Apply potential-based reward shaping to one environment transition."""
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be between 0 and 1.")

    if scale < 0.0:
        raise ValueError("scale cannot be negative.")

    current_potential = food_distance_potential(current_info, board_size)

    # True terminal states have no future potential.
    # Truncated states retain their potential because they bootstrap.
    next_potential = (
        0.0
        if terminated
        else food_distance_potential(next_info, board_size)
    )

    shaping = scale * (
        gamma * next_potential - current_potential
    )

    return float(reward + shaping)
