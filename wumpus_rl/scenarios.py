"""Small, intentional board sets used to teach one concept at a time.

These are lessons rather than evaluation boards. Evaluation still uses unseen
random boards.

Board symbols:

* H: home
* G: gold
* P: pit
* W: Wumpus
* E: empty
"""

from __future__ import annotations

from .env import Action

Board = tuple[str, ...]


# No Wumpus and no pits. These teach navigation, gold collection, and return.
EMPTY_GOLD_BOARDS: tuple[Board, ...] = (
    (
        "EEEG",
        "EEEE",
        "EEEE",
        "HEEE",
    ),
    (
        "EEEE",
        "EEEE",
        "GEEE",
        "HEEE",
    ),
    (
        "EEEE",
        "EEEE",
        "EEEE",
        "HEEG",
    ),
)


# Pits are placed near, but not on, a certifiable safe route. These teach that
# breeze observations matter and that retreating through visited cells is safe.
PIT_LESSON_BOARDS: tuple[Board, ...] = (
    (
        "EEEG",
        "PPEE",
        "EEEE",
        "HEEE",
    ),
    (
        "GEEE",
        "EEEE",
        "EEPP",
        "HEEE",
    ),
    (
        "EEGE",
        "PEEE",
        "EEEE",
        "HEEP",
    ),
)


# A complete hazard wall separates home from gold. The single Wumpus is the
# only traversable part of the wall. All three boards support the same cautious
# strategy: certify the bottom two rows, walk west along the wall until a
# stench identifies the gate, shoot north, and cross. Keeping that shared
# prefix matters because identical observations must not have contradictory
# teacher actions.
SHOOT_REQUIRED_BOARDS: tuple[Board, ...] = (
    (
        "GEEE",
        "WPPP",
        "EEEE",
        "HEEE",
    ),
    (
        "EGEE",
        "PWPP",
        "EEEE",
        "HEEE",
    ),
    (
        "EEGE",
        "PPWP",
        "EEEE",
        "HEEE",
    ),
)


# A demonstration is a complete worked solution. It is used only while
# training: the resulting (observation, action, reward, next observation)
# transitions go into the same replay buffer as the agent's own experience.
# At evaluation time the agent receives no hints and must choose every action.
#
# Writing these paths out also makes the lesson inspectable. For example, the
# first path walks east along the bottom, moves up, scouts west to the Wumpus,
# shoots north, crosses the now-safe square, gets the gold, and returns home.
SHOOT_REQUIRED_DEMONSTRATIONS: dict[Board, tuple[Action, ...]] = {
    SHOOT_REQUIRED_BOARDS[0]: (
        Action.TURN_RIGHT,
        Action.FORWARD,
        Action.FORWARD,
        Action.FORWARD,
        Action.TURN_LEFT,
        Action.FORWARD,
        Action.TURN_LEFT,
        Action.FORWARD,
        Action.FORWARD,
        Action.FORWARD,
        Action.TURN_RIGHT,
        Action.SHOOT,
        Action.FORWARD,
        Action.FORWARD,
        Action.TURN_RIGHT,
        Action.TURN_RIGHT,
        Action.FORWARD,
        Action.FORWARD,
        Action.FORWARD,
    ),
    SHOOT_REQUIRED_BOARDS[1]: (
        Action.TURN_RIGHT,
        Action.FORWARD,
        Action.FORWARD,
        Action.FORWARD,
        Action.TURN_LEFT,
        Action.FORWARD,
        Action.TURN_LEFT,
        Action.FORWARD,
        Action.FORWARD,
        Action.TURN_RIGHT,
        Action.SHOOT,
        Action.FORWARD,
        Action.FORWARD,
        Action.TURN_RIGHT,
        Action.TURN_RIGHT,
        Action.FORWARD,
        Action.FORWARD,
        Action.FORWARD,
        Action.TURN_RIGHT,
        Action.FORWARD,
    ),
    SHOOT_REQUIRED_BOARDS[2]: (
        Action.TURN_RIGHT,
        Action.FORWARD,
        Action.FORWARD,
        Action.FORWARD,
        Action.TURN_LEFT,
        Action.FORWARD,
        Action.TURN_LEFT,
        Action.FORWARD,
        Action.TURN_RIGHT,
        Action.SHOOT,
        Action.FORWARD,
        Action.FORWARD,
        Action.TURN_RIGHT,
        Action.TURN_RIGHT,
        Action.FORWARD,
        Action.FORWARD,
        Action.FORWARD,
        Action.TURN_RIGHT,
        Action.FORWARD,
        Action.FORWARD,
    ),
}


ALL_LESSON_BOARDS = (
    EMPTY_GOLD_BOARDS
    + PIT_LESSON_BOARDS
    + SHOOT_REQUIRED_BOARDS
)
