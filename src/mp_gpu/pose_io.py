"""Pose output formats.

npz (default): lossless, numpy-only container of the same data a holistic .pose file holds.
  data    float32 [T, P, 3]    body / face / left_hand / right_hand (P = 543), plus body world (P = 576) with
                               --world; same order as pose_format.utils.holistic. x, y in pixels and z as in
                               pose_format, except world: x, y, z in metres, hip-centred (not scaled by the
                               frame size as pose_format does)
  conf    float32 [T, P]       visibility (body/world) or 1/0 presence (face/hands)
  fps, width, height           scalars
  components  str [C]          component names, in order
  points      str [P]          "COMPONENT/POINT" per column
  persons_t   float32 [K]      (mp-gpu) times (s) of the frames checked for multiple people
  persons_n   int8 [K]         (mp-gpu) number of people found by the pose detector at those times
No pickle is needed to read it:  z = np.load(path); z["data"], z["conf"], ...

.pose: standard pose_format file (pose_format.utils.holistic layout).
"""
import numpy as np


WORLD = "POSE_WORLD_LANDMARKS"
NP_WORLD, NP_NO_WORLD = 576, 543


def _header(width, height, world=True):
    from pose_format.pose_header import PoseHeader, PoseHeaderDimensions
    from pose_format.utils.holistic import holistic_components
    comps = [c for c in holistic_components("XYZC", 0) if world or c.name != WORLD]
    return PoseHeader(version=0.2, dimensions=PoseHeaderDimensions(width=width, height=height, depth=0),
                      components=comps)


def _has_world(npoints):
    assert npoints in (NP_WORLD, NP_NO_WORLD), npoints
    return npoints == NP_WORLD


_NAMES = {}


def holistic_names(world=True):
    """(component names [C], point names [P]) for the holistic layout, with or without body world."""
    if world not in _NAMES:
        comps = _header(1, 1, world).components
        _NAMES[world] = (np.array([c.name for c in comps]),
                         np.array([f"{c.name}/{p}" for c in comps for p in c.points]))
    return _NAMES[world]


def save_npz(path, data, conf, fps, width, height, compress=True, **extra):
    comps, points = holistic_names(_has_world(data.shape[1]))
    assert data.shape[1] == len(points), (data.shape, len(points))
    (np.savez_compressed if compress else np.savez)(
        path, data=data.astype(np.float32), conf=conf.astype(np.float32),
        fps=np.float32(fps), width=np.int32(width), height=np.int32(height),
        components=comps, points=points, **extra)


def save_pose(path, data, conf, fps, width, height):
    from pose_format import Pose
    from pose_format.numpy.pose_body import NumPyPoseBody
    pose = Pose(_header(width, height, _has_world(data.shape[1])), NumPyPoseBody(fps=fps, data=data[:, None], confidence=conf[:, None]))
    with open(path, "wb") as f:
        pose.write(f)


def load(path):
    """Load .npz or .pose -> dict(data [T,P,3], conf [T,P], fps, width, height); P = 576 with world, else 543."""
    if str(path).endswith(".npz"):
        z = np.load(path)
        return dict(data=z["data"], conf=z["conf"], fps=float(z["fps"]), width=int(z["width"]), height=int(z["height"]))
    from pose_format import Pose
    p = Pose.read(open(path, "rb").read())
    return dict(data=np.asarray(p.body.data[:, 0].filled(0), np.float32), conf=np.asarray(p.body.confidence[:, 0], np.float32),
                fps=float(p.body.fps), width=p.header.dimensions.width, height=p.header.dimensions.height)


def npz_to_pose(path):
    """npz -> pose_format.Pose (to use pose_format tools: normalize, visualize, component selection)."""
    from pose_format import Pose
    from pose_format.numpy.pose_body import NumPyPoseBody
    d = load(path)
    return Pose(_header(d["width"], d["height"], _has_world(d["data"].shape[1])),
                NumPyPoseBody(fps=d["fps"], data=d["data"][:, None], confidence=d["conf"][:, None]))


def pose_to_npz(pose_path, npz_path):
    d = load(pose_path)
    save_npz(npz_path, d["data"], d["conf"], d["fps"], d["width"], d["height"])
