"""Read the original MNIST IDX files without a torchvision dependency."""
import gzip
import hashlib
import struct
import urllib.request
from pathlib import Path

import torch
from torch.utils.data import TensorDataset

BASE = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


def fetch(name, root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    payload = path.read_bytes() if path.exists() else urllib.request.urlopen(
        BASE + name, timeout=60).read()
    if hashlib.md5(payload).hexdigest() != FILES[name]:
        raise ValueError(f"MNIST checksum mismatch: {name}")
    if not path.exists():
        path.write_bytes(payload)
    return gzip.decompress(payload)


def load_mnist(root, train=True, limit=None, seed=42):
    prefix = "train" if train else "t10k"
    image_bytes = fetch(f"{prefix}-images-idx3-ubyte.gz", root)
    label_bytes = fetch(f"{prefix}-labels-idx1-ubyte.gz", root)
    magic, n, rows, cols = struct.unpack(">IIII", image_bytes[:16])
    label_magic, label_n = struct.unpack(">II", label_bytes[:8])
    if (magic, label_magic, rows, cols) != (2051, 2049, 28, 28):
        raise ValueError("Unexpected MNIST IDX header")
    if n != label_n or len(image_bytes) != 16 + n * 784 or len(label_bytes) != 8 + n:
        raise ValueError("Mismatched or truncated MNIST records")
    if limit is not None and not 1 <= limit <= n:
        raise ValueError(f"limit must be between 1 and {n}")
    images = torch.frombuffer(bytearray(image_bytes[16:]), dtype=torch.uint8).reshape(n, 1, 28, 28)
    labels = torch.frombuffer(bytearray(label_bytes[8:]), dtype=torch.uint8).long()
    if limit is not None:
        indices = torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:limit]
        images, labels = images[indices], labels[indices]
    # Standard MNIST normalization, after selecting the subset to save memory.
    return TensorDataset((images.float() / 255 - 0.1307) / 0.3081, labels)
