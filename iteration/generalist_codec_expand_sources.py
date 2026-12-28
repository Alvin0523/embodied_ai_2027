"""Read and cross-check measured training states for the extended bimanual labels."""
from generalist_codec_bar import (read, load, sha, allowed, train_rows, SYNC, INPUT, BAR,
                                  OPEN, ORIG, h5py, Path, torch, np, hashlib)
from generalist_codec_sync_data import npdigest
from geometry import defaults

ROOT = SYNC.parent
BAR2 = ROOT/'bar-v2'
SYNC2 = ROOT/'sync-v2'
COMPACT = ROOT/'archives-v1/compact'
MODEL = ROOT/'intent/opening/styles.json'
AUTHORED = MODEL.parent/'authored.json'
REV = 'b53d7a5b1ff5e9b401d2e0cb1cd4f138e9afbb59'
PINNED = {
    SYNC/'index.json': '95a4fec6188c9c79f2666c8f31b78808a5750a90b819353813439e866d07c2ac',
    BAR/'index.json': '2b2c85afae438cb667f75501c02770db82bb4ef53cba1bf187771743be616cc5',
    INPUT/'index.json': 'fff39bf267bb1f65f678e0383bdc04a969464ab4a6587f32f163abf2fd08ed54',
    OPEN/'index.json': 'b249d33263aaa4a85c8249560b5d2f093b39c846c35dbec4612bd34ef4ca85e4',
    MODEL: '07b9f804de4acaaafe881d7525885bb4c7c50c498d50c5100c1288daaccd6d5a',
    AUTHORED: '2a654bd8b60a14a2ea9e240e5ee7a62d878a312598d3bcee87fb53bd018fb12d',
}

class Dataset:
    def __init__(self):
        if not __debug__:
            raise RuntimeError('Do not disable training source checks')
        for path, digest in PINNED.items():
            assert sha(path) == digest, path
        def index(base):
            d = read(base/'index.json')
            assert d['split'] == 'train' and all(x['split']=='train' for x in d['records'])
            return {x['episode']:x for x in d['records']}
        self.rows = {int(x['episode']):x for x in train_rows()}
        self.sync, self.old, self.bar, self.style = [index(k) for k in (SYNC, INPUT, BAR, OPEN)]
        assert len(self.rows) == 802 and set(self.rows) == set(self.sync) == set(self.style)
        assert len(self.old) == 216 and set(self.old) == set(self.bar)
        for i,r in self.rows.items():
            assert self.sync[i]['measured'] == (i in self.old) == (r['batch']=='2' or i==1)
            assert r['action_hash'] == self.sync[i]['action_hash'] == self.style[i]['action_hash']
            assert int(r['frames']) == self.sync[i]['frames']
        self.model = read(MODEL)['modes'][1]

    def available(self):
        # Only look inside allowlisted training directories and only after source.json.
        return sorted(i for i in self.rows if i in self.old or (COMPACT/str(i)/'source.json').is_file())

    def source(self, i, verify=True):
        row = self.rows[i]
        if i in self.old:
            r = self.old[i]
            src = Path('pilot/original1/galbot_success.hdf5') if i==1 else ORIG/str(i)/'galbot_success.hdf5'
            expected = r['source_sha']
            sidecar = PINNED[INPUT/'index.json']
        else:
            p = COMPACT/str(i)/'source.json'
            r = read(p)
            ar = r['archive_ranges']
            assert r['revision']==ar['revision']==REV and ar['episode']==i and ar['split']=='train'
            assert ar['action_hash']==row['action_hash']
            assert ar['archive'].startswith('Roco_ChamberTask/batch'+row['batch']+'/')
            src = p.parent/'galbot_success.hdf5'
            assert src.is_file() and not src.is_symlink()
            expected = r['files'][src.name]['sha256']
            assert r.get('sha256',expected)==expected and src.stat().st_size==r['files'][src.name]['size']
            sidecar = sha(p)
        assert r['episode']==i and r['split']=='train' and r['action_hash']==row['action_hash']
        assert int(row['frames']) == r['frames'] and type(r['offset']) is int and r['offset']>=0
        if verify:
            assert sha(src)==expected, f'{i} source hash mismatch'
        return src, r, dict(origin='original' if i in self.old else 'compact', reduced=bool(r.get('reduced',False)),
                            hdf5_sha256=expected, sidecar_sha256=sidecar, source_offset=r['offset'])

    def old_tensor(self,i,base):
        v = {SYNC:self.sync, BAR:self.bar, OPEN:self.style}[base][i]
        path = base/'train'/f'{i:03}.pt'
        assert sha(path)==v['sha256']
        item = load(path)
        for k in ('episode','frames','action_hash','split'):
            assert item[k]==v[k]
        return item

    def raw(self,i):
        path,r,origin = self.source(i)
        n, offset = r['frames'],r['offset']
        sl = slice(offset,n+offset)
        with h5py.File(path,'r') as f:
            d = f['data/demo_0']
            T=int(d.attrs['num_samples'])
            assert n+offset<=T and d.attrs['success'] and T==r.get('source_frames',T)
            assert npdigest(d['actions'][sl])==r['action_hash']
            def state(k):
                key = 'articulation/'+k
                return np.concatenate([d['initial_state/'+key][()],d['states/'+key][()]])[sl]
            root = state('robot/root_pose')
            angle = -state('Chamber001_01/joint_position')[:,0]
            q = d['obs/joint_pos'][sl]
            if 'q_sha256' in r:
                assert npdigest(q)==r['q_sha256']
            assert np.max(np.abs(q-(state('robot/joint_position')-np.float32(defaults))))<2.e-6
            wrist = d['obs/eef_pos'][sl]
            orientation = d['obs/eef_quat'][sl]
            key = 'articulation/Chamber001_01/root_pose'
            if 'states/'+key in d:
                fixture = state('Chamber001_01/root_pose')
                valid = np.ones(n,dtype=bool)
            else:
                assert origin['reduced']
                a = d['states/'+key+'_verified'][()]
                v = d['states/'+key+'_mask'][()]
                assert v.dtype==np.bool_ and v.shape==(T,) and a.shape==(T,7)
                assert np.isfinite(a[v]).all() and np.isnan(a[~v]).all()
                fixture = np.concatenate((d['initial_state/'+key][()],a))[sl]
                valid = np.concatenate(([True],v))[sl]
        assert q.shape==(n,77) and root.shape==fixture.shape==(n,7) and wrist.shape==(n,2,3)
        assert angle.shape==(n,) and orientation.shape==(n,2,4) and valid.shape==(n,)
        assert all(np.isfinite(u).all() for u in (q,wrist,root,angle,orientation,fixture[valid]))
        for rotation in (root[:,3:],orientation,fixture[valid,3:]):
            assert np.max(np.abs(np.linalg.norm(rotation,axis=-1)-1.),initial=0.) < 1e-4
        return dict(q=q,root=root,angle=angle,fixture=fixture,fixture_valid=valid,wrist=wrist,orientation=orientation),origin
