"""AutoDL dataset setup: discover and prepare datasets from /root/autodl-pub/.

Usage:
    python autodl_setup.py              # discover and setup all available datasets
    python autodl_setup.py --list       # list available datasets without copying
    python autodl_setup.py cifar10      # setup a specific dataset
"""

import os
import shutil
import argparse
import subprocess
import sys

AUTODL_PUB = "/root/autodl-pub"
AUTODL_TMP_DATA = "/root/autodl-tmp/data"

# Mapping: dataset_name -> torchvision subdirectory
DATASET_SUBDIRS = {
    "cifar10": "cifar-10-batches-py",
    "cifar100": "cifar-100-python",
    "mnist": "MNIST",
    "fashionmnist": "FashionMNIST",
}


def _list_pub_entries():
    """List all entries under autodl-pub."""
    if not os.path.isdir(AUTODL_PUB):
        return []
    try:
        return os.listdir(AUTODL_PUB)
    except PermissionError:
        return []


def _find_dataset_in_pub(dataset_name: str) -> str | None:
    """Find a dataset in autodl-pub by matching directory or archive names."""
    subdir = DATASET_SUBDIRS.get(dataset_name)
    if not subdir:
        return None

    entries = _list_pub_entries()
    entries_lower = {e.lower(): e for e in entries}

    # Direct match of torchvision subdirectory name
    if subdir.lower() in entries_lower:
        path = os.path.join(AUTODL_PUB, entries_lower[subdir.lower()])
        if os.path.isdir(path):
            return path

    # Match archive files
    for ext in [".zip", ".tar", ".tar.gz", ".tgz"]:
        for name in [subdir, dataset_name, dataset_name.replace("mnist", "MNIST")]:
            for candidate in [f"{name}{ext}", f"{name.lower()}{ext}",
                              f"{name.upper()}{ext}"]:
                if candidate.lower() in entries_lower:
                    return os.path.join(AUTODL_PUB, entries_lower[candidate.lower()])

    # Loose match: any entry containing the dataset name
    for entry in entries:
        el = entry.lower()
        if subdir.lower() in el or dataset_name.lower() in el:
            return os.path.join(AUTODL_PUB, entry)

    return None


def _already_exists(dataset_name: str) -> bool:
    """Check if dataset is already prepared in autodl-tmp."""
    subdir = DATASET_SUBDIRS.get(dataset_name)
    target = os.path.join(AUTODL_TMP_DATA, subdir)
    return os.path.isdir(target)


def _extract_archive(src: str, dst_dir: str):
    """Extract zip or tar archive to dst_dir."""
    os.makedirs(dst_dir, exist_ok=True)

    src_lower = src.lower()
    if src_lower.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2")):
        subprocess.run(["tar", "-xf", src, "-C", dst_dir], check=True)
    elif src_lower.endswith(".zip"):
        subprocess.run(["unzip", "-q", src, "-d", dst_dir], check=True)
    else:
        raise ValueError(f"Unknown archive format: {src}")


def setup_dataset(dataset_name: str, force: bool = False) -> bool:
    """Prepare a single dataset. Returns True on success."""
    if dataset_name not in DATASET_SUBDIRS:
        print(f"[skip] Unknown dataset: {dataset_name}")
        return False

    if _already_exists(dataset_name) and not force:
        print(f"[ok] {dataset_name} already exists at {AUTODL_TMP_DATA}")
        return True

    src = _find_dataset_in_pub(dataset_name)
    if src is None:
        print(f"[not found] {dataset_name} not in {AUTODL_PUB}")
        print(f"  -> Will be auto-downloaded by torchvision on first run.")
        return False

    subdir = DATASET_SUBDIRS[dataset_name]
    target = os.path.join(AUTODL_TMP_DATA, subdir)

    print(f"[setup] {dataset_name}: {src} -> {target}")

    if os.path.isdir(src):
        # Direct copy of directory
        if os.path.exists(target):
            shutil.rmtree(target)
        shutil.copytree(src, target)
        print(f"[done] {dataset_name} copied ({_dir_size(target):.1f} MB)")
    else:
        # Extract archive
        _extract_archive(src, AUTODL_TMP_DATA)
        # After extraction, check if torchvision subdir exists
        if not os.path.isdir(target):
            # Extracted files might be directly in tmp/data, not in a subdir
            # or the archive might have a different internal structure
            extracted = set(os.listdir(AUTODL_TMP_DATA))
            for item in extracted:
                item_lower = item.lower()
                if subdir.lower() in item_lower and os.path.isdir(os.path.join(AUTODL_TMP_DATA, item)):
                    os.rename(os.path.join(AUTODL_TMP_DATA, item), target)
                    break
        print(f"[done] {dataset_name} extracted ({_dir_size(target):.1f} MB)")

    return True


def _dir_size(path: str) -> float:
    """Return directory size in MB."""
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            try:
                total += os.path.getsize(fp)
            except OSError:
                pass
    return total / (1024 * 1024)


def list_available():
    """Print all available and missing datasets."""
    print(f"Scanning {AUTODL_PUB} ...\n")
    pub_entries = _list_pub_entries()
    if not pub_entries:
        print("  (empty or inaccessible)")
    else:
        print(f"  Contents ({len(pub_entries)} entries):")
        for e in sorted(pub_entries):
            print(f"    {e}")

    print(f"\nDataset status:")
    for name, subdir in DATASET_SUBDIRS.items():
        src = _find_dataset_in_pub(name)
        ready = _already_exists(name)
        status = "ready" if ready else ("found" if src else "missing")
        size = ""
        if ready:
            size = f" ({_dir_size(os.path.join(AUTODL_TMP_DATA, subdir)):.1f} MB)"
        print(f"  {name:15s} -> {status:8s} {size}")


def main():
    parser = argparse.ArgumentParser(description="AutoDL dataset setup")
    parser.add_argument("datasets", nargs="*",
                        help="Dataset names to setup (cifar10 cifar100 mnist fashionmnist). "
                             "If omitted, setup all.")
    parser.add_argument("--list", action="store_true",
                        help="List available datasets without copying.")
    parser.add_argument("--force", action="store_true",
                        help="Re-copy even if dataset already exists.")
    args = parser.parse_args()

    if not os.path.isdir(AUTODL_PUB):
        print(f"[warn] {AUTODL_PUB} not found. Skipping AutoDL pub setup.")
        print(f"  Datasets will be downloaded by torchvision automatically.")
        return

    os.makedirs(AUTODL_TMP_DATA, exist_ok=True)

    if args.list:
        list_available()
        return

    targets = args.datasets if args.datasets else list(DATASET_SUBDIRS.keys())
    success = 0
    for ds in targets:
        if setup_dataset(ds, force=args.force):
            success += 1

    print(f"\nSetup complete: {success}/{len(targets)} datasets ready.")
    print(f"Data root: {AUTODL_TMP_DATA}")


if __name__ == "__main__":
    main()
