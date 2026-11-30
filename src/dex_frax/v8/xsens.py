"""Joint semantics and transverse-axis calibration for 100STYLE XSens BVH."""

_LIMB_ALIASES = {
    'Hip': 'UpLeg', 'Knee': 'Leg', 'Ankle': 'Foot',
    'Shoulder': 'Arm', 'Elbow': 'ForeArm', 'Wrist': 'Hand',
}
_REQUIRED_ALIASES = {'Chest': 'Spine'}
for side in ('Left', 'Right'):
    _REQUIRED_ALIASES.update({side + name: side + alias for name, alias in _LIMB_ALIASES.items()})
_ALIASES = {
    **_REQUIRED_ALIASES,
    'Chest2': 'Spine1', 'Chest3': 'Spine2', 'Chest4': 'Spine3',
    'LeftWrist__EndSite': 'LeftHand__EndSite', 'RightWrist__EndSite': 'RightHand__EndSite',
}

# Index-minus-pinky direction inferred from the neutral arms-lateral T-pose.
TRANSVERSE_AXIS = (0., 0., 1.)


def matches(names):
    names = set(names)
    return _REQUIRED_ALIASES.keys() <= names and names.isdisjoint(_ALIASES.values())


def semantic_name(name):
    return _ALIASES.get(name, name)
