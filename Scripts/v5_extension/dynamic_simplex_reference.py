import math
import random

from bisect import bisect_right
from itertools import product

import numpy as np


SENSORS = ("camera", "lidar", "radar")

MASKS = tuple(range(8))

MODE = {
    0: "normal",
    1: "degraded",
    2: "fallback",
    3: "fallback"
}

PERFORMANCE = {
    "normal": 1.0,
    "degraded": 0.5,
    "fallback": 0.0
}


def mask_from_flags(flags):

    flags = np.asarray(flags, dtype=bool)

    if flags.shape != (3,):
        raise ValueError("Expected three sensor flags")

    return sum(
        (1 << j)
        for j, value in enumerate(flags)
        if value
    )


def flags_from_mask(mask):

    return np.array(
        [bool(mask & (1 << j)) for j in range(3)],
        dtype=bool
    )


def mode_from_mask(mask):

    return MODE[bin(mask).count("1")]


def subsets(mask):

    return tuple(
        value for value in MASKS
        if value & mask == value
    )


class ObservableTransitionModel:

    """
    Joint eight-state Markov model of observable
    camera/LiDAR/RADAR fault combinations.

    No injected-fault labels or future actual
    observations are accepted by the supervisor.
    """

    def __init__(self, counts, smoothing=0.5):

        counts = np.asarray(counts, dtype=float)

        if counts.shape != (8, 8):
            raise ValueError("Expected 8 x 8 counts")

        if not np.isfinite(counts).all():
            raise ValueError("Non-finite counts")

        if np.any(counts < 0):
            raise ValueError("Negative counts")

        if not math.isfinite(smoothing) or smoothing <= 0:
            raise ValueError("Invalid smoothing")

        self.counts = counts.copy()

        self.smoothing = float(smoothing)

        smoothed = counts + smoothing

        self.matrix = (
            smoothed /
            smoothed.sum(axis=1, keepdims=True)
        )

        self.cumulative = np.cumsum(
            self.matrix, axis=1
        ).tolist()

        for row in self.cumulative:
            row[-1] = 1.0

    @classmethod
    def fit(cls, episodes, smoothing=0.5):

        counts = np.zeros((8, 8), dtype=np.int64)

        transitions = 0

        for episode in episodes:

            episode = np.asarray(episode)

            if episode.ndim != 2 or episode.shape[1] != 3:
                raise ValueError("Invalid episode shape")

            if not np.isin(episode, [0, 1]).all():
                raise ValueError("Expected binary observations")

            masks = [
                mask_from_flags(row)
                for row in episode
            ]

            for current, following in zip(
                masks[:-1], masks[1:]
            ):

                counts[current, following] += 1
                transitions += 1

        if transitions == 0:
            raise ValueError("No transitions available")

        return cls(counts, smoothing)

    def sample(self, observed, rng):

        return bisect_right(
            self.cumulative[observed],
            rng.random()
        )

    def sensor_risk(self, observed):

        risk = np.zeros(3, dtype=float)

        for state in MASKS:

            risk += (
                self.matrix[observed, state]
                * flags_from_mask(state)
            )

        return risk

    def trusted_fault_risk(self, observed, quarantine):

        trusted = 7 ^ quarantine

        return float(sum(
            self.matrix[observed, future]
            for future in MASKS
            if future & trusted
        ))

    def to_dict(self):

        return {
            "counts": self.counts.tolist(),
            "smoothing": self.smoothing,
            "sensor_order": list(SENSORS),
            "model_type": "joint_observable_fault_markov"
        }


class Edge:

    def __init__(self):

        self.visits = 0
        self.total_value = 0.0
        self.children = {}

    @property
    def mean(self):

        if self.visits == 0:
            return 0.0

        return self.total_value / self.visits


class Node:

    def __init__(self, state, actions):

        self.state = state
        self.visits = 0

        self.edges = {
            action: Edge()
            for action in actions
        }


class DynamicSimplexReference:

    """
    Dynamic Simplex-inspired reference policy.

    This is not the original trained LBC/VAE
    implementation and is not a safety-certified
    autonomous vehicle controller.
    """

    def __init__(
        self,
        transition_model,
        simulations=500,
        horizon=12,
        exploration=math.sqrt(2),
        discount=0.9,
        performance_weight=1.0,
        risk_weight=1.0,
        switching_weight=0.5,
        dwell_frames=5,
        seed=2027
    ):

        if simulations < 1 or horizon < 2:
            raise ValueError("Invalid planning budget")

        if dwell_frames < 1:
            raise ValueError("Invalid dwell requirement")

        if not 0 < discount <= 1:
            raise ValueError("Invalid discount")

        for value in (
            exploration,
            performance_weight,
            risk_weight,
            switching_weight
        ):

            if not math.isfinite(value) or value < 0:
                raise ValueError("Invalid planning weight")

        self.model = transition_model
        self.simulations = int(simulations)
        self.horizon = int(horizon)
        self.exploration = float(exploration)
        self.discount = float(discount)
        self.performance_weight = float(performance_weight)
        self.risk_weight = float(risk_weight)
        self.switching_weight = float(switching_weight)
        self.dwell_frames = int(dwell_frames)

        self.rng = random.Random(seed)

        self.quarantine = 0
        self.streak = (0, 0, 0)

        self.total_decisions = 0
        self.mcts_decisions = 0
        self.forward_switches = 0
        self.reverse_switches = 0

        self.last_search = {}

        # Precompute all eight observable states
        # and eight possible quarantine masks.

        self.risk_table = {

            (observed, quarantine):
                self.model.trusted_fault_risk(
                    observed, quarantine
                )

            for observed in MASKS
            for quarantine in MASKS
        }

        self.forward_table = {}

        for observed in MASKS:

            for old in MASKS:

                mandatory = old | observed

                candidates = [

                    candidate

                    for candidate in MASKS

                    if candidate & mandatory == mandatory
                ]

                self.forward_table[(observed, old)] = max(
                    candidates,
                    key=lambda candidate: (
                        self.myopic_value(
                            observed, candidate
                        ),
                        -bin(candidate).count("1"),
                        -candidate
                    )
                )

    def myopic_value(self, observed, quarantine):

        performance = PERFORMANCE[
            mode_from_mask(quarantine)
        ]

        risk = self.risk_table[
            (observed, quarantine)
        ]

        return (
            self.performance_weight * performance
            - self.risk_weight * risk
        )

    def prepare(self, observed, old, streak):

        # Mandatory current-fault quarantine.
        mandatory = old | observed

        # Myopic forward selection has no
        # switching penalty.
        quarantine = self.forward_table[
            (observed, old)
        ]

        assert quarantine & mandatory == mandatory

        updated = []

        for j in range(3):

            bit = 1 << j

            if observed & bit:
                updated.append(0)

            elif (quarantine & bit) and (old & bit):

                updated.append(
                    min(
                        self.dwell_frames,
                        streak[j] + 1
                    )
                )

            else:
                updated.append(0)

        forward_changed = quarantine != old

        return (
            observed,
            quarantine,
            tuple(updated),
            forward_changed
        )

    def actions(self, state):

        observed, quarantine, streak, forward = state

        # Forward protection takes precedence
        # over reverse switching this frame.
        if forward:
            return (quarantine,)

        eligible = 0

        for j in range(3):

            bit = 1 << j

            if (
                quarantine & bit
                and not observed & bit
                and streak[j] >= self.dwell_frames
            ):

                eligible |= bit

        # Each action is a retained quarantine mask.
        admissible = []

        for restored in subsets(eligible):

            action = quarantine ^ restored

            if observed & ~action:
                continue

            # Do not reverse into a state that the
            # forward rule would immediately reject.
            if self.forward_table[(observed, action)] != action:
                continue

            admissible.append(action)

        return tuple(sorted(set(admissible + [quarantine])))

    def transition(self, state, action):

        observed, quarantine, streak, _ = state

        next_observed = self.model.sample(
            observed, self.rng
        )

        trusted = 7 ^ action

        risk_event = float(
            bool(next_observed & trusted)
        )

        performance = PERFORMANCE[
            mode_from_mask(action)
        ]

        reverse_mode_switch = float(
            mode_from_mask(action)
            != mode_from_mask(quarantine)
        )

        reward = (
            self.performance_weight * performance
            - self.risk_weight * risk_event
            - self.switching_weight * reverse_mode_switch
        )

        retained_streak = tuple(
            streak[j] if action & (1 << j) else 0
            for j in range(3)
        )

        following = self.prepare(
            next_observed,
            action,
            retained_streak
        )

        return reward, following

    def rollout(self, state, depth):

        value = 0.0
        factor = 1.0

        for _ in range(depth):

            action = self.rng.choice(
                self.actions(state)
            )

            reward, state = self.transition(
                state, action
            )

            value += factor * reward

            factor *= self.discount

        return value

    def select_edge(self, node):

        unvisited = [

            action

            for action, edge in node.edges.items()

            if edge.visits == 0
        ]

        if unvisited:
            return self.rng.choice(unvisited)

        log_visits = math.log(
            max(1, node.visits)
        )

        return max(
            node.edges,
            key=lambda action: (
                node.edges[action].mean
                + self.exploration * math.sqrt(
                    log_visits /
                    node.edges[action].visits
                ),
                -action
            )
        )

    def simulate(self, node, depth, statistics):

        if depth == 0:
            return 0.0

        action = self.select_edge(node)

        edge = node.edges[action]

        reward, following = self.transition(
            node.state, action
        )

        if depth == 1:

            value = reward

        elif following not in edge.children:

            child = Node(
                following,
                self.actions(following)
            )

            edge.children[following] = child

            statistics["expanded_nodes"] += 1

            continuation = self.rollout(
                following,
                depth - 1
            )

            statistics["rollout_steps"] += depth - 1

            child.visits += 1

            value = reward + self.discount * continuation

        else:

            continuation = self.simulate(
                edge.children[following],
                depth - 1,
                statistics
            )

            value = reward + self.discount * continuation

        edge.visits += 1
        edge.total_value += value

        node.visits += 1

        statistics["backups"] += 1

        return value

    def plan(self, state):

        actions = self.actions(state)

        self.last_search = {
            "simulations": 0,
            "expanded_nodes": 0,
            "rollout_steps": 0,
            "backups": 0,
            "root_actions": list(actions)
        }

        if len(actions) == 1:
            return actions[0]

        root = Node(state, actions)

        self.mcts_decisions += 1

        statistics = self.last_search

        for _ in range(self.simulations):

            self.simulate(
                root,
                self.horizon,
                statistics
            )

        statistics["simulations"] = self.simulations

        statistics["root_visits"] = {

            str(action): edge.visits

            for action, edge in root.edges.items()
        }

        statistics["root_values"] = {

            str(action): edge.mean

            for action, edge in root.edges.items()
        }

        # Select most visited root action.
        return max(
            root.edges,
            key=lambda action: (
                root.edges[action].visits,
                root.edges[action].mean,
                bin(action).count("1")
            )
        )

    def step(self, observed_faults, probabilities=None):

        observed = mask_from_flags(observed_faults)

        previous = self.quarantine

        state = self.prepare(
            observed,
            previous,
            self.streak
        )

        action = self.plan(state)

        # Mandatory safety invariant.
        assert observed & ~action == 0

        if state[3]:
            assert action == state[1]

        if mode_from_mask(state[1]) != mode_from_mask(previous):
            self.forward_switches += 1

        if mode_from_mask(action) != mode_from_mask(state[1]):
            self.reverse_switches += 1

        restored = previous & ~action

        self.quarantine = action

        self.streak = tuple(
            state[2][j] if action & (1 << j) else 0
            for j in range(3)
        )

        self.total_decisions += 1

        return {
            "mode": mode_from_mask(action),
            "quarantined": flags_from_mask(action),
            "restored": flags_from_mask(restored),
            "risk": self.model.sensor_risk(observed),
            "search": dict(self.last_search)
        }
