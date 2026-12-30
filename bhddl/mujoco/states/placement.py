"""What the placement predicates share: the side requests of a sub-predicate, the body
subtree of an object and the body that carries one of its sites."""

import numpy as np
import mujoco


def _side_requests(backend, sub_predicate):
    """The side names in a sub-predicate request (front/rear/left/right), canonical order.

    Shared by `ontop`, `inside` and `under`; the names are RegionManager.SIDE_AXES.
    """
    subs = [sub_predicate] if isinstance(sub_predicate, str) else list(sub_predicate or [])
    return sorted(s for s in subs if s in backend.region_manager.SIDE_AXES)


def _side_band_local(backend, site_info, sides):
    """(pos, half) of the cavity narrowed to the near HALF at each named side, in the container's frame.

    Applied to the site's LOCAL box before it is transformed: "front" is the container's own -y.
    """
    pos = np.array(site_info['pos'], dtype=float)
    half = np.array(site_info['size'], dtype=float)
    for side in sides:
        axis, sign = backend.region_manager.SIDE_AXES[side]
        half[axis] *= 0.5
        pos[axis] += (-half[axis] if sign < 0.0 else half[axis])
    return pos, half


def _model_memo(model):
    """Per-model memo of (body subtrees, site owners); rebuilt when `model` is a different object."""
    got = _MODEL_MEMO.get(id(model))
    if got is None or got[0] is not model:
        got = (model, {}, {})
        _MODEL_MEMO[id(model)] = got
    return got


_MODEL_MEMO: dict = {}


def _body_subtree(model, root):
    """Body ids of `root` and everything parented under it. Bodies are depth-first, so a
    subtree is contiguous and one forward pass finds it. Memoised per model."""
    _m, subtrees, _owners = _model_memo(model)
    got = subtrees.get(int(root))
    if got is not None:
        return got
    out = {int(root)}
    for body in range(int(root) + 1, model.nbody):
        if int(model.body_parentid[body]) in out:
            out.add(body)
    subtrees[int(root)] = out
    return out


def _site_owner_body(model, root, body_name, site_name):
    """Body id that carries `site_name` of the object rooted at `root`; `root` if unknown.

    A site on a moving part (a dishwasher rack) must be read in that part's frame. Memoised per model.
    """
    _m, _subtrees, owners = _model_memo(model)
    key = (int(root), site_name)
    got = owners.get(key)
    if got is not None:
        return got
    owner = int(root)
    subtree = _body_subtree(model, root)
    for candidate in (f"{body_name}_{site_name}", site_name):
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, candidate)
        if sid >= 0 and int(model.site_bodyid[sid]) in subtree:
            owner = int(model.site_bodyid[sid])
            break
    owners[key] = owner
    return owner
