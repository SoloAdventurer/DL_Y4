"""Chest X-ray pneumonia dataset (Kermany et al. 2018, "Chest X-Ray Images (Pneumonia)" on Kaggle).

Layout on Kaggle: <root>/{train,val,test}/{NORMAL,PNEUMONIA}/*.jpeg

Two split modes:
  - "official" (default, used for every model we compare): the official 624-image test set is kept
    as-is. The official val folder has only 16 images, so it is merged back into train and a new
    validation set (~10%) is carved out *by patient*, so no child appears in both train and val.
  - "random": Paper 3's protocol. All images are pooled and split at random, image by image.
    The same child can land in train and test. Used only for the critique experiment.

Labels: 0 = NORMAL, 1 = PNEUMONIA.
"""
import hashlib
import os
import random
import re
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

CLASSES = ["NORMAL", "PNEUMONIA"]
IMG_EXTS = {".jpeg", ".jpg", ".png"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

KAGGLE_CANDIDATES = [
    "/kaggle/input/chest-xray-pneumonia/chest_xray",
    "/content/chest_xray",  # Colab, after downloading with the Kaggle API
    "data/chest_xray",
]


# --------------------------------------------------------------------------- locating the data
def _is_data_root(path: Path) -> bool:
    return all((path / split / cls).is_dir() for split in ("train", "test") for cls in CLASSES)


def find_data_root(hint: str | None = None) -> Path:
    """Return the folder that contains train/ and test/. Searches the usual Kaggle/Colab paths."""
    candidates = [hint] if hint else []
    candidates += KAGGLE_CANDIDATES
    for c in candidates:
        if c and _is_data_root(Path(c)):
            return Path(c)
    # Fall back to searching (the Kaggle dataset also contains a nested copy and a __MACOSX folder)
    for base in [c for c in candidates if c and Path(c).exists()] + ["/kaggle/input"]:
        for dirpath, dirnames, _ in os.walk(base):
            dirnames[:] = [d for d in dirnames if d != "__MACOSX"]
            if _is_data_root(Path(dirpath)):
                return Path(dirpath)
    raise FileNotFoundError(
        "Could not find the chest X-ray dataset. On Kaggle, add the dataset "
        "'paultimothymooney/chest-xray-pneumonia' to the notebook, or pass its path explicitly."
    )


# --------------------------------------------------------------------------- indexing images
_PNEUMONIA_RE = re.compile(r"^(person\d+)_(bacteria|virus)", re.IGNORECASE)
_NORMAL_RE = re.compile(r"^((?:NORMAL2-)?IM-\d+)-", re.IGNORECASE)


def parse_filename(name: str, label: int) -> tuple[str, str]:
    """Return (patient_id, subtype) from a file name.

    Pneumonia files look like 'person1_bacteria_1.jpeg' / 'person1_virus_6.jpeg'.
    Normal files look like 'IM-0115-0001.jpeg' or 'NORMAL2-IM-0927-0001.jpeg'.
    Unknown patterns fall back to the file stem (treated as its own patient).
    """
    if label == 1:
        m = _PNEUMONIA_RE.match(name)
        if m:
            return f"P-{m.group(1).lower()}", m.group(2).lower()
        return f"P-{Path(name).stem}", "unknown"
    m = _NORMAL_RE.match(name)
    return (f"N-{m.group(1).upper()}" if m else f"N-{Path(name).stem}"), "normal"


def list_images(root: Path, split: str) -> list[dict]:
    """One record per image: path, label, patient, subtype, source (official split name)."""
    records = []
    for label, cls in enumerate(CLASSES):
        folder = Path(root) / split / cls
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() not in IMG_EXTS:
                continue
            patient, subtype = parse_filename(p.name, label)
            # Kaggle numbers patients separately in each folder (e.g. person1 has bacterial pneumonia in
            # train/ but viral in test/, and no image is shared), so ids are only meaningful within a
            # folder. val/ was carved out of train/ and shares its numbering.
            patient = f"{'test' if split == 'test' else 'train'}/{patient}"
            records.append({"path": str(p), "label": label, "patient": patient,
                            "subtype": subtype, "source": split})
    return records


# --------------------------------------------------------------------------- splitting
def _patient_split(records: list[dict], frac: float, rng: random.Random) -> tuple[list, list]:
    """Hold out ~frac of images per class, moving whole patients at a time."""
    keep, held = [], []
    for label in (0, 1):
        by_patient = defaultdict(list)
        for r in records:
            if r["label"] == label:
                by_patient[r["patient"]].append(r)
        patients = sorted(by_patient)
        rng.shuffle(patients)
        target = frac * sum(len(v) for v in by_patient.values())
        n_held = 0
        for pid in patients:
            if n_held < target:
                held += by_patient[pid]
                n_held += len(by_patient[pid])
            else:
                keep += by_patient[pid]
    return keep, held


def _image_split(records: list[dict], frac: float, rng: random.Random) -> tuple[list, list]:
    """Hold out ~frac of images per class, image by image (ignores patients)."""
    keep, held = [], []
    for label in (0, 1):
        items = [r for r in records if r["label"] == label]
        rng.shuffle(items)
        n = round(frac * len(items))
        held += items[:n]
        keep += items[n:]
    return keep, held


def make_splits(root: Path, mode: str = "official", val_frac: float = 0.1,
                test_frac: float = 0.08, seed: int = 42) -> dict[str, list[dict]]:
    """Return {"train", "val", "test"} lists of records. See the module docstring for the modes.

    The split seed is fixed separately from the training seed so every model sees the same split.
    """
    rng = random.Random(seed)
    if mode == "official":
        pool = list_images(root, "train")
        if (Path(root) / "val").is_dir():
            pool += list_images(root, "val")
        train, val = _patient_split(pool, val_frac, rng)
        test = list_images(root, "test")
    elif mode == "random":
        pool = [r for s in ("train", "val", "test") if (Path(root) / s).is_dir()
                for r in list_images(root, s)]
        rest, test = _image_split(pool, test_frac, rng)
        train, val = _image_split(rest, val_frac, rng)
    else:
        raise ValueError(f"unknown split mode: {mode}")
    return {"train": train, "val": val, "test": test}


def patient_overlap(a: list[dict], b: list[dict]) -> int:
    """Number of patients that appear in both sets (should be 0 for a clean split)."""
    return len({r["patient"] for r in a} & {r["patient"] for r in b})


def shared_patient_examples(a: list[dict], b: list[dict], n: int = 5) -> dict[str, tuple[list, list]]:
    """A few patient ids found in both sets, with their file names in each (to eyeball the overlap)."""
    shared = sorted({r["patient"] for r in a} & {r["patient"] for r in b})[:n]
    return {pid: ([Path(r["path"]).name for r in a if r["patient"] == pid],
                  [Path(r["path"]).name for r in b if r["patient"] == pid]) for pid in shared}


def duplicate_images(a: list[dict], b: list[dict]) -> list[tuple[str, str]]:
    """Pairs of byte-identical files across two sets. Unlike patient ids, this does not depend on
    how files are named, so it is hard evidence of leakage when non-empty."""
    def md5(path):
        with open(path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()

    seen = {md5(r["path"]): r["path"] for r in a}
    return [(seen[h], r["path"]) for r in b if (h := md5(r["path"])) in seen]


def split_summary(splits: dict[str, list[dict]]) -> list[dict]:
    """Image and patient counts per split, for printing as a table."""
    rows = []
    for name, recs in splits.items():
        n_pos = sum(r["label"] for r in recs)
        rows.append({"split": name, "images": len(recs), "normal": len(recs) - n_pos,
                     "pneumonia": n_pos, "patients": len({r["patient"] for r in recs})})
    return rows


def class_counts(records: list[dict]) -> tuple[int, int]:
    """(n_negative, n_positive). Used for CheXNet's class weights."""
    n_pos = sum(r["label"] for r in records)
    return len(records) - n_pos, n_pos


# --------------------------------------------------------------------------- torch dataset
class ChestXrayDataset(Dataset):
    def __init__(self, records: list[dict], transform=None):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        img = Image.open(r["path"]).convert("RGB")  # X-rays are grayscale; pretrained CNNs expect 3 channels
        if self.transform is not None:
            img = self.transform(img)
        return img, r["label"]


def get_transforms(img_size: int = 224, train: bool = True):
    """Same augmentation for every model (evaluation rule in the plan).

    Train: CheXNet's horizontal flip plus Paper 3's small rotation / shift / scale.
    Eval: resize and ImageNet normalisation only.
    """
    from torchvision import transforms as T  # imported here so the split logic works without torchvision

    if train:
        return T.Compose([
            T.Resize((img_size, img_size)),
            T.RandomHorizontalFlip(),
            T.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def _resize_one(job):
    src, dst, size = job
    if not os.path.exists(dst):
        Image.open(src).convert("L").resize((size, size), Image.BILINEAR).save(dst)


def default_cache_dir() -> Path:
    """Where resized copies go. On Kaggle /tmp is not saved as notebook output, so downloads stay small."""
    return Path("/tmp/chest_xray_cache") if Path("/kaggle").exists() else Path("results/image_cache")


def cache_resized(splits: dict[str, list[dict]], size: int, cache_dir=None) -> dict[str, list[dict]]:
    """Resize every image once to size x size and point the records at the copies.

    The originals are large JPEGs (up to ~2,000 px), so decoding them every epoch makes data loading,
    not the GPU, the bottleneck. get_transforms resizes to the same square size anyway, so training
    on the copies gives the same inputs, only faster.
    """
    from concurrent.futures import ThreadPoolExecutor  # Pillow releases the GIL while decoding/resizing

    cache_dir = Path(cache_dir or default_cache_dir()) / str(size)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out, jobs = {}, []
    for name, recs in splits.items():
        out[name] = []
        for r in recs:
            dst = cache_dir / f"{r['source']}_{CLASSES[r['label']]}_{Path(r['path']).stem}.png"
            jobs.append((r["path"], str(dst), size))
            out[name].append({**r, "path": str(dst)})
    with ThreadPoolExecutor(max_workers=(os.cpu_count() or 2) * 2) as pool:
        list(pool.map(_resize_one, jobs))
    return out


def make_loaders(splits: dict[str, list[dict]], img_size: int = 224, batch_size: int = 32,
                 num_workers: int = 2, balanced: bool = False) -> dict[str, DataLoader]:
    """balanced=True draws training images so both classes are equally likely (Paper 3 balanced its
    classes by augmenting each to 4,500 images); an epoch still has len(train) samples."""
    from torch.utils.data import WeightedRandomSampler

    loaders = {}
    for name, recs in splits.items():
        is_train = name == "train"
        sampler = None
        if is_train and balanced:
            n_neg, n_pos = class_counts(recs)
            weights = [1.0 / (n_pos if r["label"] else n_neg) for r in recs]
            sampler = WeightedRandomSampler(weights, num_samples=len(recs), replacement=True)
        loaders[name] = DataLoader(
            ChestXrayDataset(recs, get_transforms(img_size, train=is_train)),
            batch_size=batch_size, shuffle=is_train and sampler is None, sampler=sampler,
            num_workers=num_workers, pin_memory=torch.cuda.is_available(), drop_last=False,
            persistent_workers=num_workers > 0,
        )
    return loaders
