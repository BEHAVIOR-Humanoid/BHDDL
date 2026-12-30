"""`open` and `closed`: hinge and slide thresholds read from the taxonomy's open/close config."""

import mujoco
from bhddl.errors import SamplingError
from bhddl.logic_base import UnaryAtomicFormula
from bhddl.mujoco.states.registry import State, register

#: Hinge open fraction above which `open` holds, unless the asset's `open_threshold` says otherwise.
OPEN_THRESHOLD = 0.50
#: Hinge open fraction at or below which `closed` holds, unless the asset's `close_threshold` says otherwise.
CLOSE_THRESHOLD = 0.05


def _threshold(backend, body_id, state, key, default):
    config = backend.get_state_config(body_id, state)
    if isinstance(config, dict) and key in config:
        value = float(config[key])
        if not 0.0 <= value < 1.0:
            raise ValueError(f"{key} must be in [0, 1), got {value}")
        return value
    return default


def open_threshold(backend, body_id):
    """OPEN_THRESHOLD, or this asset's own `open_threshold` if it declares one.

    Independent of `close_threshold`: a knob that reads open early still has to return to its stop to read closed.
    """
    return _threshold(backend, body_id, "open", "open_threshold", OPEN_THRESHOLD)


def close_threshold(backend, body_id):
    """CLOSE_THRESHOLD, or this asset's own `close_threshold` if it declares one.

    Per asset because a hinge's rest pose can sit above its stop (carton flaps); the default stays right for a door.
    Every mechanism that asks "is it shut" (tape, heat) reads this same bar, so they agree with `closed`.
    """
    return _threshold(backend, body_id, "close", "close_threshold", CLOSE_THRESHOLD)


class _OpennessPredicate(UnaryAtomicFormula):
    """Shared `open`/`closed` machinery: hinge open fractions against the asset's or the default thresholds."""
    CLOSE_THRESHOLD = CLOSE_THRESHOLD
    OPEN_THRESHOLD = OPEN_THRESHOLD
    FULLY_OPEN_FRACTION = 1.0
    TRUE_MEANS_OPEN = None

    def _validate_subpredicate(self, sub_predicate):
        if sub_predicate:
            raise ValueError(f"{self.predicate} does not support subpredicates")

    def _openness_memo(self):
        """(model, hinges memo, threshold memo), rebuilt whenever `backend.model` is a different object.

        Both answers depend only on the compiled model, the body's synset and the read-only taxonomy.
        """
        model = self.backend.model
        memo = self.__dict__.get("_openness_cache")
        if memo is None or memo[0] is not model:
            memo = (model, {}, {})
            self._openness_cache = memo
        return memo

    def _openness_key(self, obj_id):
        obj_id = int(obj_id)
        return obj_id, self.backend.id_to_synset.get(obj_id)

    def _get_hinges(self, obj_id):
        # Memoised per (body, synset); a config that raises is never cached, so it raises on every call.
        _model, hinges_memo, _thresholds = self._openness_memo()
        key = self._openness_key(obj_id)
        if key in hinges_memo:
            return hinges_memo[key]
        open_config = self.backend.get_state_config(obj_id, "open")
        close_config = self.backend.get_state_config(obj_id, "close")
        if open_config is None or close_config is None:
            hinges_memo[key] = None
            return None
        if open_config != close_config:
            raise ValueError("open and close state configurations must match")
        config = open_config
        if not isinstance(config, dict):
            raise ValueError("state configuration must be an object")
        suffixes = config.get("joint_suffixes")
        if suffixes is not None and not isinstance(suffixes, (list, tuple)):
            raise ValueError("joint_suffixes must be a list")
        if not isinstance(config.get("sample_all_hinges", False), bool):
            raise ValueError("sample_all_hinges must be a boolean")
        if not isinstance(config.get("two_sided", False), bool):
            raise ValueError("two_sided must be a boolean")
        hinges = self.backend.utils.get_limited_hinges(
            obj_id, suffixes, two_sided=bool(config.get("two_sided", False)))
        hinges_memo[key] = hinges
        return hinges

    def _sample_all_hinges(self, obj_id):
        """True when SAMPLING this state must drive every hinge, not one at random (`sample_all_hinges`).

        Evaluation is unaffected: there ANY hinge past the threshold still counts as open.
        """
        config = self.backend.get_state_config(obj_id, "open") or {}
        return bool(config.get("sample_all_hinges", False))

    def _open_threshold(self, obj_id):
        """`open_threshold` for this body, memoised per (body, synset)."""
        _model, _hinges, thresholds = self._openness_memo()
        key = self._openness_key(obj_id)
        if key not in thresholds:
            thresholds[key] = open_threshold(self.backend, obj_id)
        return thresholds[key]

    def _close_threshold(self, obj_id):
        """`close_threshold` for this body, memoised per (body, synset)."""
        _model, _hinges, thresholds = self._openness_memo()
        key = self._openness_key(obj_id) + ("close",)
        if key not in thresholds:
            thresholds[key] = close_threshold(self.backend, obj_id)
        return thresholds[key]

    def _evaluate(self, obj_id, sub_predicate=None):
        self._validate_subpredicate(sub_predicate)
        if self.backend.model is None or self.backend.data is None:
            return False
        try:
            hinges = self._get_hinges(obj_id)
        except (TypeError, ValueError) as exc:
            body_name = self.backend.id_to_object.get(obj_id, f"body id {obj_id}")
            raise ValueError(f"{self.predicate}: invalid open/close configuration for {body_name}: {exc}") from exc
        if not hinges:
            body_name = self.backend.id_to_object.get(obj_id, f"body id {obj_id}")
            raise ValueError(
                f"{self.predicate}: '{body_name}' has no open/close configuration"
                + ("" if hinges is None else " that matches a limited hinge")
                + "; the goal could never be met")

        fractions = [
            self.backend.utils.hinge_open_fraction(hinge)
            for hinge in hinges
        ]
        if self.TRUE_MEANS_OPEN:
            # Fridge rule by default: ANY hinge past the threshold is open; `require_all` asks for every hinge.
            test = all if self._require_all(obj_id) else any
            return test(value > self._open_threshold(obj_id) for value in fractions)
        return all(value <= self._close_threshold(obj_id) for value in fractions)

    def _require_all(self, obj_id):
        config = self.backend.get_state_config(obj_id, "open")
        return bool(isinstance(config, dict) and config.get("require_all", False))

    def _sample(self, obj_id, binary_state, sub_predicate=None):
        self._validate_subpredicate(sub_predicate)
        if self.backend.model is None or self.backend.data is None:
            raise SamplingError(
                f"{self.predicate}: MuJoCo model or data is unavailable"
            )

        body_name = self.backend.id_to_object.get(obj_id, f"body id {obj_id}")
        try:
            hinges = self._get_hinges(obj_id)
        except (TypeError, ValueError) as exc:
            raise SamplingError(
                f"{self.predicate}: invalid state configuration: {exc}"
            ) from exc
        if hinges is None:
            raise SamplingError(
                f"{self.predicate}: '{body_name}' does not support this state"
            )
        if not hinges:
            raise SamplingError(
                f"{self.predicate}: '{body_name}' has no compatible limited hinges"
            )

        desired_open = (
            bool(binary_state)
            if self.TRUE_MEANS_OPEN
            else not bool(binary_state)
        )
        try:
            rest = self._sample_close_fraction(obj_id)
            fraction = self._sample_open_fraction(obj_id) if desired_open else None
        except (TypeError, ValueError) as exc:
            raise SamplingError(
                f"{self.predicate}: invalid state configuration for '{body_name}': {exc}"
            ) from exc
        two_sided = tuple(hinge.name for hinge in hinges if hinge.two_sided)
        if two_sided and (desired_open or any(
                self._rest_fraction(rest, hinge) != 0.0 for hinge in hinges)):
            # Creases of a closed loop have no per-joint pose: the rest pose is its only consistent fixture.
            raise SamplingError(
                f"{self.predicate}: '{body_name}' has two-sided hinges "
                f"({', '.join(two_sided)}), so only `closed` at the rest pose can be "
                f"sampled. Which way a closed linkage folds is not a per-joint fraction."
            )
        for hinge in hinges:
            self.backend.utils.set_hinge_open_fraction(
                hinge, self._rest_fraction(rest, hinge))
        if desired_open:
            chosen = (hinges if self._sample_all_hinges(obj_id)
                      else (hinges[int(self.backend.rng.integers(0, len(hinges)))],))
            for hinge in chosen:
                self.backend.utils.set_hinge_open_fraction(hinge, fraction)
        mujoco.mj_kinematics(self.backend.model, self.backend.data)

    def _sample_close_fraction(self, obj_id):
        """Where `closed` PUTS a hinge: 0 by default, or the asset's `close_fraction` (scalar or joint-suffix map).

        A start pose only, not a limit; it must stay under `_close_threshold` or the state just written would read open.
        """
        config = self.backend.get_state_config(obj_id, "close")
        if not isinstance(config, dict) or "close_fraction" not in config:
            return 0.0
        limit = self._close_threshold(obj_id)
        value = config["close_fraction"]
        if not isinstance(value, dict):
            return self._check_close_fraction(value, limit)
        rest = {}
        for suffix, fraction in value.items():
            if not str(suffix):
                raise ValueError(
                    "close_fraction keys must be non-empty joint suffixes")
            rest[str(suffix)] = self._check_close_fraction(fraction, limit)
        return rest

    @staticmethod
    def _check_close_fraction(value, limit):
        value = float(value)
        if not 0.0 <= value < limit:
            raise ValueError(
                f"close_fraction must be in [0, {limit}), got {value}")
        return value

    @staticmethod
    def _rest_fraction(rest, hinge):
        """One hinge's rest fraction: a scalar covers every hinge, a map picks per joint.

        Map keys are joint-name suffixes (as `joint_suffixes` matches); longest match wins, unlisted hinges rest at 0.
        """
        if not isinstance(rest, dict):
            return rest
        matches = [suffix for suffix in rest if hinge.name.endswith(suffix)]
        if not matches:
            return 0.0
        return rest[max(matches, key=len)]

    def _sample_open_fraction(self, obj_id):
        """FULLY_OPEN_FRACTION, or the asset's own `sample_fraction` from its `open` state.

        For lids whose fully open pose collides with the scene; must stay above the open threshold.
        """
        config = self.backend.get_state_config(obj_id, "open")
        if not (isinstance(config, dict) and "sample_fraction" in config):
            return self.FULLY_OPEN_FRACTION
        value = float(config["sample_fraction"])
        if not self._open_threshold(obj_id) < value <= 1.0:
            raise ValueError(
                f"sample_fraction must be above the open threshold and at most 1, got {value}")
        return value


class OpenPredicate(_OpennessPredicate):
    predicate = 'open'
    TRUE_MEANS_OPEN = True


class ClosePredicate(_OpennessPredicate):
    predicate = 'closed'
    TRUE_MEANS_OPEN = False


register(State(
    name='openness',
    predicates={'open': OpenPredicate, 'closed': ClosePredicate},
    configs=('open', 'close'),
    doc='a hinge or slide past its open / shut threshold',
))
