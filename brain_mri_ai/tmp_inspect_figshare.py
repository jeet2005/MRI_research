import pathlib
import h5py
root = pathlib.Path(r'd:/MRI/brain_mri_ai/data/figshare')
files = sorted(root.glob('*.mat'))[:20]
vals = set()
for p in files:
    with h5py.File(p,'r') as f:
        lb = f['cjdata']['label'][()]
        vals.add(tuple(lb.flatten().tolist()))
        print(p.name, lb.shape, lb.flatten().tolist())
print('unique labels', vals)
