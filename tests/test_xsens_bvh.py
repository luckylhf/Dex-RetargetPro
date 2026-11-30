import numpy as np
from scipy.spatial.transform import Rotation

from dex_frax.source_integrity import inspect, recheck_bvh
from dex_frax.v8.bvh import Motion, resample
from dex_frax.v8.source import adapt


def test_xsens_hand_targets_and_speed_audits_share_the_100style_rig():
    joints = [
        ('Hips', -1, (0., 0., 0.)),
        ('Chest', 0, (0., .15, 0.)),
        ('Chest2', 1, (0., .10, 0.)),
        ('Chest3', 2, (0., .10, 0.)),
        ('Chest4', 3, (0., .10, 0.)),
        ('Neck', 4, (0., .14, 0.)),
        ('Head', 5, (0., .09, 0.)),
    ]
    for side, sign in (('Left', 1), ('Right', -1)):
        shoulder = len(joints)
        hip = shoulder + 4
        joints.extend([
            (side + 'Shoulder', 4, (.15 * sign, 0., 0.)),
            (side + 'Elbow', shoulder, (.3 * sign, 0., 0.)),
            (side + 'Wrist', shoulder + 1, (.25 * sign, 0., 0.)),
            (side + 'Wrist__EndSite', shoulder + 2, (.17 * sign, 0., 0.)),
            (side + 'Hip', 0, (.10 * sign, -.10, 0.)),
            (side + 'Knee', hip, (0., -.40, 0.)),
            (side + 'Ankle', hip + 1, (0., -.40, 0.)),
            (side + 'Toe', hip + 2, (0., -.07, .18)),
        ])
    names, parents, offsets = zip(*joints)
    offsets = np.asarray(offsets)
    count, fps = 12, 60.
    local_p = np.broadcast_to(offsets, (count, len(names), 3)).copy()
    local_p[:, 0, 1] = 1.
    local_r = np.broadcast_to(np.eye(3), (count, len(names), 3, 3)).copy()
    wrist_angles = np.linspace(10., 20., count)[:, None]
    wrist_rotation = Rotation.from_euler('X', wrist_angles, degrees=True).as_matrix()
    for side in ('Left', 'Right'):
        local_r[:, names.index(side + 'Wrist')] = wrist_rotation
    motion = Motion(list(names), np.asarray(parents), offsets, local_p, local_r,
                    fps, count, fps, '100STYLE fixture')

    native, report = inspect(motion, 'auto')
    sampled = resample(native, 50.)
    recheck = recheck_bvh(sampled, report['source_type'], report, native=native)
    assert report['source_type'] == 'mocap'
    for audit in (report, recheck):
        assert audit['human_speed']['landmarks']['pelvis_spin'] == ['Hips', 'Spine2']
        for side in ('Left', 'Right'):
            assert audit['human_speed']['landmarks'][side + '_hand'] == side + 'Hand__EndSite'

    positions, orientations = sampled.fk()
    for source in ('auto', 'mocap'):
        targets = adapt(sampled, source)
        assert targets['source_rig'] == '100style'
        for side in ('Left', 'Right'):
            wrist = side + 'Wrist'
            hand = targets['sides'][side]
            distal = positions[wrist + '__EndSite'] - positions[wrist]
            np.testing.assert_allclose(hand['hand_forward'], distal / .17, atol=1e-12)
            np.testing.assert_allclose(hand['hand_width'], orientations[wrist][:, :, 2], atol=1e-12)
            np.testing.assert_allclose(hand['forearm_width'], orientations[side + 'Elbow'][:, :, 2], atol=1e-12)
    assert sampled.names == list(names)
