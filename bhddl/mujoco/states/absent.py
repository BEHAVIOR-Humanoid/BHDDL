"""`absent`: the object is not in play this episode (parked, or not yet cut free)."""

import numpy as np
import mujoco
from bhddl.errors import SamplingError
from bhddl.mujoco.scene.constants import HIDDEN_POS, HIDDEN_Z_CUTOFF
from bhddl.logic_base import NoHold, UnaryAtomicFormula
from bhddl.mujoco.states.registry import State, register


class AbsentPredicate(NoHold, UnaryAtomicFormula):
    """This object is not in play this episode: it stays parked on the assembly grid
    (HIDDEN_POS, below HIDDEN_Z_CUTOFF). Lets an :init `or` randomize how many objects are
    dealt in; the goal needs a matching `(absent ...)` branch so such an episode can complete.
    """

    predicate = 'absent'

    def is_vacuous(self):
        """An absent object is the one thing that makes a step free -- see Expression."""
        return bool(self.evaluate())

    def _evaluate(self, obj_id, sub_predicate=None):
        if sub_predicate:
            raise ValueError(f"absent takes no sub-predicate, got {sub_predicate}")
        if self.backend.model is None or self.backend.data is None:
            return False
        # A cut vegetable is parked too, but it is in the episode in pieces, not absent.
        if self.backend.cut.is_sliced(obj_id):
            return False
        return float(self.backend.data.xpos[obj_id][2]) < HIDDEN_Z_CUTOFF

    def _sample(self, obj_id, binary_state, sub_predicate=None):
        if sub_predicate:
            raise ValueError(f"absent takes no sub-predicate, got {sub_predicate}")
        if not binary_state:
            # `(not (absent x))` only says x is somewhere in the world; nothing to place.
            return
        if self.backend.model is None or self.backend.data is None:
            return
        model, data = self.backend.model, self.backend.data
        body_name = self.backend.id_to_object.get(obj_id)
        jnt = int(model.body_jntadr[obj_id])
        if jnt < 0 and self.backend.utils.flex_of_body(obj_id) >= 0:
            # A cloth root has no joint; move its body frame and the vertices ride along.
            parked = np.asarray(data.xpos[obj_id], dtype=float).copy()
            parked[2] = HIDDEN_POS[2]
            self.backend.utils.set_body_position(obj_id, parked)
            mujoco.mj_kinematics(model, data)
            return
        mocap = int(model.body_mocapid[obj_id])
        if jnt < 0 and mocap >= 0:
            # A mocap root is moved by mocap_pos; its jointed parts ride along.
            data.mocap_pos[mocap] = (float(data.xpos[obj_id][0]), float(data.xpos[obj_id][1]),
                                     HIDDEN_POS[2])
            mujoco.mj_kinematics(model, data)
            return
        if jnt < 0 or model.jnt_type[jnt] != mujoco.mjtJoint.mjJNT_FREE:
            raise SamplingError(
                f"absent: '{body_name}' has no free joint — a fixture cannot be parked, "
                f"and a branch that leaves one out is not expressing absence")
        qadr = int(model.jnt_qposadr[jnt])
        data.qpos[qadr:qadr + 7] = model.qpos0[qadr:qadr + 7]
        dadr = int(model.jnt_dofadr[jnt])
        if dadr >= 0:
            data.qvel[dadr:dadr + 6] = 0.0

        mujoco.mj_kinematics(model, data)


register(State(
    name='absent',
    predicates={'absent': AbsentPredicate},
    doc='the object is out of play (parked or consumed)',
))
