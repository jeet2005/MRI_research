"""Inspect downloaded datasets and print counts for Kaggle and Figshare."""
import pathlib
from collections import Counter
import h5py


def inspect_kaggle(root: pathlib.Path):
    training_dir = root / 'Training'
    testing_dir = root / 'Testing'
    print('Kaggle training counts:')
    for cls_dir in sorted(training_dir.iterdir()):
        if cls_dir.is_dir():
            print(f'  {cls_dir.name}: {sum(1 for _ in cls_dir.glob("*.*"))}')
    print('Kaggle testing counts:')
    for cls_dir in sorted(testing_dir.iterdir()):
        if cls_dir.is_dir():
            print(f'  {cls_dir.name}: {sum(1 for _ in cls_dir.glob("*.*"))}')


def inspect_figshare(root: pathlib.Path):
    print('Figshare .mat files count:', sum(1 for _ in root.glob('*.mat')))
    labels = Counter()
    for mat_path in sorted(root.glob('*.mat')):
        with h5py.File(mat_path, 'r') as f:
            label_raw = int(f['cjdata']['label'][()].flatten()[0])
            labels[label_raw] += 1
    print('Figshare labels:', dict(labels))


def main():
    project_root = pathlib.Path(__file__).resolve().parents[1]
    kaggle_root = project_root / 'data'
    figshare_root = project_root / 'data' / 'figshare'
    print('Project root:', project_root)
    inspect_kaggle(kaggle_root)
    inspect_figshare(figshare_root)


if __name__ == '__main__':
    main()
