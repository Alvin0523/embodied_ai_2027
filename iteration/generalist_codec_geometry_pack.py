"""Validate sparse TRAIN archives, then atomically preserve only measured non-image arrays.

Invoke pack from project root in .train-env with PYTHONPATH containing iteration.
The sidecar must describe filled, uncompressed HDF5 byte intervals [start, end).
This never opens any image stream or follows links to another file.
"""
from pathlib import Path
import hashlib
import json
import math
import os
import sys
import tempfile
import numpy as np

BASE = 'data/demo_0'
ROBOT = 'articulation/robot'
FIXTURE = 'articulation/Chamber001_01'
MOVING = ('rigid_object/Chamber002', 'rigid_object/Chamber002_01', 'rigid_object/spongebody')
BODIES = (ROBOT, FIXTURE, *MOVING, 'rigid_object/Table291')


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def _shapes(n):
    shapes = {'actions': (n, 20), 'obs/joint_pos': (n, 77), 'obs/joint_vel': (n, 77),
              'obs/eef_pos': (n, 2, 3), 'obs/eef_quat': (n, 2, 4), 'obs/gripper_pos': (n, 2)}
    for group, length in [('initial_state', 1), ('states', n)]:
        for body in BODIES:
            prefix = group + '/' + body + '/'
            shapes[prefix+'root_pose'] = (length, 7)
            # Fixed chamber and table velocities carry no geometric supervision.
            # One chamber velocity chunk is stored inside the JPEG region on 306.
            if body == ROBOT or body in MOVING:
                shapes[prefix+'root_velocity'] = (length, 6)
            if body in (ROBOT, FIXTURE):
                for k in ('joint_position', 'joint_velocity'):
                    shapes[prefix+k] = (length, 77 if body == ROBOT else 5)
    return shapes


def _ranges(ep, src):
    meta = json.loads(src.with_suffix('.ranges.json').read_text())
    size = src.stat().st_size
    _check(meta['episode'] == ep and meta['split'] == 'train' and meta['size'] == size,
           'Range metadata episode/split/size mismatch')
    segments = meta['ranges']
    _check(0 < len(segments) <= 16, 'Invalid filled segment count')
    previous = 0
    for lo, hi in segments:
        _check(type(lo) is int and type(hi) is int and previous <= lo < hi <= size,
               'Bad or unsorted byte ranges')
        previous = hi
    _check(segments[0][0] == 0 and segments[-1][1] == size, 'Missing file header or end')
    if 'ranges_sha256' in meta:
        hashes = []
        with src.open('rb') as f:
            for lo, hi in segments:
                f.seek(lo)
                left = hi-lo
                digest = hashlib.sha256()
                while left:
                    b = f.read(min(left,1024**2))
                    _check(len(b)>0, 'Unexpected EOF in sparse reconstruction')
                    digest.update(b)
                    left -= len(b)
                hashes.append(digest.hexdigest())
        _check(hashes == meta['ranges_sha256'], 'Sparse range SHA256 mismatch')
    return segments


def _extents(ds, ranges):
    """Reject sparse fill, unavailable ranges, indirect references and plugin filters."""
    key = ds.name
    _check(not ds.is_virtual and ds.external is None, f'External dataset {key}')
    p = ds.id.get_create_plist()
    _check(all(p.get_filter(i)[0] in (1, 2, 3) for i in range(p.get_nfilters())),
           f'Unsupported filter {key}')
    if ds.chunks:
        grid = [math.ceil(n/c) for n, c in zip(ds.shape, ds.chunks)]
        count = ds.id.get_num_chunks()
        _check(count == math.prod(grid) and count <= 65536 and math.prod(ds.chunks)*4 < 64*1024**2,
               f'Missing or excessive chunks {key}')
        extents = []
        seen = set()
        for i in range(count):
            z = ds.id.get_chunk_info(i)
            off = z.chunk_offset
            _check(z.filter_mask == 0 and off not in seen and len(off) == ds.ndim and
                   all(0 <= j < n and j % c == 0 for j,n,c in zip(off,ds.shape,ds.chunks)),
                   f'Bad chunk coordinates or skipped filters {key}')
            seen.add(off)
            extents.append((z.byte_offset, z.size))
    else:
        extents = [(ds.id.get_offset(), ds.id.get_storage_size())]
        _check(extents[0][1] == ds.nbytes, f'Unallocated contiguous array {key}')
    use = [0]*len(ranges)
    for start, size in extents:
        _check(start is not None and start >= 0 and size > 0, f'Unallocated block {key}')
        for i, (lo, hi) in enumerate(ranges):
            if lo <= start and start + size <= hi:
                use[i] += size
                break
        else:
            raise ValueError(f'Uncovered HDF5 block {key} [{start}, {start+size})')
    _check(sum(use) == ds.id.get_storage_size(), f'Inconsistent byte accounting {key}')
    return dict(chunks=len(extents), bytes=sum(use), bytes_by_segment=use,
                first=min(o for o,s in extents), end=max(o+s for o,s in extents))


def _read(src, ranges, n):
    try:
        import h5py
    except ModuleNotFoundError:
        sys.path.append('ecm2027_sim_track/.venv/lib/python3.12/site-packages')
        import h5py
    data, coverage = {}, {}
    with h5py.File(src, 'r') as f:
        def get(key):
            obj = f
            for k in key.split('/'):
                _check(isinstance(obj.get(k, getlink=True), h5py.HardLink), f'Missing or indirect {key}')
                obj = obj[k]
            return obj
        d = get(BASE)
        _check(f.attrs.get('format_version') == 1 and list(f['data']) == ['demo_0'] and
               d.attrs.get('success') == 1, 'Unsupported or unsuccessful demonstration')
        T = int(d.attrs['num_samples'])
        _check(n <= T <= n + 5000, f'Unexpected length {T} for {n} cached rows')
        attrs = {path: {k: f[path].attrs[k] for k in keys if k in f[path].attrs}
                 for path, keys in [('/', ('format_version',)), ('data', ('env_args', 'total')),
                                    (BASE, ('num_samples', 'source_demo', 'success'))]}
        for k, shape in _shapes(T).items():
            ds = get(BASE + '/' + k)
            _check(isinstance(ds, h5py.Dataset) and ds.shape == shape and ds.dtype == np.dtype('<f4'),
                   f'Invalid dtype or shape at {k}, expected {shape} float32')
            coverage[k] = _extents(ds, ranges)
            data[k] = ds[()]
            _check(np.isfinite(data[k]).all(), f'Nonfinite {k}')
    return data, attrs, coverage


def _validate(row, data):
    import torch
    from generalist_codec_audit import load
    from geometry import fk, mat, defaults
    _, a, q, _ = load(row)
    n, T = len(a), len(data['actions'])
    _check(a.shape == (int(row['frames']),20) and q.shape == (n,77) and
           hashlib.sha256(a.tobytes()).hexdigest() == row['action_hash'], 'Stale training cache')
    p = data['obs/joint_pos']
    actions = data['actions']
    candidates = np.flatnonzero(np.all(p[:T-n+1] == q[0],axis=1))
    valid = [int(i) for i in candidates if np.array_equal(q,p[i:i+n]) and np.array_equal(a,actions[i:i+n])]
    _check(len(valid) == 1, f'No unique exact q + action alignment, found {len(valid)}')
    offset = valid[0]
    _check(hashlib.sha256(actions[offset:offset+n].tobytes()).hexdigest() == row['action_hash'],
           'Action bytes differ from training')
    q_hash = hashlib.sha256(q.tobytes()).hexdigest()
    _check(hashlib.sha256(p[offset:offset+n].tobytes()).hexdigest() == q_hash,
           'Joint bytes differ from training')
    def seq(k):
        return np.concatenate((data['initial_state/'+k],data['states/'+k]))
    def peak(x):
        return float(np.max(np.abs(x)))
    def span(x):
        return float(np.ptp(x,axis=0).max())
    joint_error = peak(seq(ROBOT+'/joint_position')[:-1] - np.float32(defaults) - p)
    vel_error = peak(seq(ROBOT+'/joint_velocity')[:-1] - data['obs/joint_vel'])
    grip_error = peak(p[:,[76,75]] * [1,-1] - data['obs/gripper_pos'])
    _check(max(joint_error,vel_error,grip_error) < 2.e-6,
           f'Joint vs state mismatch q={joint_error} vel={vel_error} grip={grip_error}')
    pose = {body: seq(body+'/root_pose') for body in BODIES}
    quat_error = max(peak(np.linalg.norm(x,axis=-1) - 1.) for x in
                     [v[:,3:] for v in pose.values()] + [data['obs/eef_quat']])
    _check(quat_error < 1.e-4, f'Invalid pose quaternion {quat_error}')
    change = {k: span(pose[k][:,:3]) for k in (ROBOT,*MOVING)}
    change.update(q=span(p), actions=span(actions), gripper=span(data['obs/gripper_pos']),
                  hinge=span(seq(FIXTURE+'/joint_position')[:,0]), wrist=span(data['obs/eef_pos']))
    _check(min(change.values()) > 1.e-5, f'Missing measured trajectory {change}')
    # HDF5 states correspond to t+1. Apply the fixed local half-turn X between public
    # USD wrists and recorded end effector frames. Quaternion storage is x,y,z,w.
    root = pose[ROBOT][:-1]
    with torch.no_grad():
        wrist = fk(torch.from_numpy(p))[:,0].numpy()
        r = mat(torch.from_numpy(root[:,3:])).numpy()[:,None]
        xyz = root[:,None,:3] + (r @ wrist[:,:,:3,3:4])[...,0]
        basis = (r @ wrist[:,:,:3,:3]) * [1., -1., -1.]
        fk_error = peak(xyz-data['obs/eef_pos'])
        orientation_error = peak(basis-mat(torch.from_numpy(data['obs/eef_quat'])).numpy())
    _check(max(fk_error, orientation_error) < 1.e-5,
           f'Both-wrist FK mismatch xyz={fk_error} rotation={orientation_error}')
    return dict(episode=int(row['episode']), split='train', frames=n, source_frames=T, offset=offset,
                source_offset=offset, action_hash=row['action_hash'], q_sha256=q_hash,
                verified_action_rows=n, verified_q_rows=n, verified_fk_rows=T,
                max_joint_error=joint_error, max_velocity_error=vel_error, max_gripper_error=grip_error,
                max_quaternion_error=quat_error, max_fk_error=fk_error,
                max_orientation_error=orientation_error, spans=change)


def _publish(dest, data, attrs):
    import h5py
    dest.parent.mkdir(parents=True,exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=dest.name+'.',suffix='.partial',dir=dest.parent)
    os.close(fd)
    try:
        with h5py.File(tmp, 'w') as f:
            for path, metadata in attrs.items():
                group = f.require_group(path)
                for k, v in metadata.items():
                    group.attrs[k] = v
            for k,v in data.items():
                f.create_dataset(BASE+'/'+k, data=v, compression='gzip', compression_opts=1,
                                 shuffle=True, fletcher32=True)
        with h5py.File(tmp, 'r') as f:
            for k,v in data.items():
                ds = f[BASE+'/'+k]
                _check(ds.dtype == v.dtype and ds.shape == v.shape and ds[()].tobytes() == v.tobytes(),
                       f'Compact verification failed at {k}')
        size = os.stat(tmp).st_size
        digest = _sha(tmp)
        os.link(tmp,dest)
        return dict(sha256=digest, bytes=size, size=size)
    finally:
        os.unlink(tmp)


def pack(ep: int, src: Path, dest: Path) -> dict:
    """Export one of the remaining 586 train trajectories. Refuse any existing destination."""
    from generalist_codec_audit import train_rows
    _check(__debug__, 'Use Python without -O to keep cache checks enabled')
    rows = {int(r['episode']):r for r in train_rows() if r['batch'] != '2' and int(r['episode']) != 1}
    _check(type(ep) is int and len(rows) == 586 and ep in rows, 'Outside the 586 train-only expansion')
    src, dest = Path(src), Path(dest)
    if os.path.lexists(dest):
        raise FileExistsError(dest)
    ranges = _ranges(ep,src)
    row = rows[ep]
    meta = json.loads(src.with_suffix('.ranges.json').read_text())
    _check(meta.get('action_hash', row['action_hash']) == row['action_hash'], 'Sidecar action hash mismatch')
    _check(meta.get('revision', 'b53d7a5b1ff5e9b401d2e0cb1cd4f138e9afbb59') ==
           'b53d7a5b1ff5e9b401d2e0cb1cd4f138e9afbb59', 'Wrong archive revision')
    data, attrs, coverage = _read(src,ranges,int(row['frames']))
    result = _validate(row,data)
    result.update(source_ranges=ranges, coverage=coverage, keys=list(data),
                  checked_chunks=sum(x['chunks'] for x in coverage.values()),
                  stored_source_bytes=sum(x['bytes'] for x in coverage.values()))
    result.update(_publish(dest,data,attrs))
    return result
