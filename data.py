"""Datasets and runs: download the images, load them in a fixed order, and load the labels and neighbour graphs of
one run (all runs are listed in runs.csv).

    python data.py download                  # DTD, Pets, Flowers-102, Fashion-MNIST, EuroSAT -> data/
    python data.py food101n <Food-101N zip>   # verified Food-101N samples -> data/food101n/ and labels/food101n_real.npz
    python data.py inst dtd                  # pixel-space instance-dependent noise (20% and 40%) -> labels/
"""
import io
import os
import sys
import zipfile

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import datasets

CACHE_DIR = os.environ.get("CACHE_DIR", "cache")     # cached features and k-NN graphs
RUNS = pd.read_csv("runs.csv", keep_default_na=False)
MEDMNIST = {"blood": "bloodmnist", "derma": "dermamnist", "path": "pathmnist"}


def synthetic_noise(clean, kind, rate, seed):
    """Flip exactly int(rate * N) labels: 'pair' c -> c+1, 'symm' c -> random other class."""
    C = clean.max() + 1
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(clean), int(rate * len(clean)), replace=False)
    noisy = clean.copy()
    if kind == "pair":
        noisy[idx] = (clean[idx] + 1) % C
    else:
        noisy[idx] = (clean[idx] + rng.integers(1, C, len(idx))) % C
    return noisy


def inst_noise(images, clean, rate, seed=0):
    """Pixel-space instance-dependent noise: the `rate` share of images whose 20 nearest neighbours (16x16 grey
    pixels, cosine) carry the most other labels get the most frequent other label among these neighbours."""
    rng = np.random.default_rng(seed)
    N, C = len(clean), int(clean.max()) + 1
    x = torch.from_numpy(images).float().cuda().mean(-1, keepdim=True)
    x = torch.nn.functional.interpolate(x.permute(0, 3, 1, 2), size=16, mode="area").flatten(1)
    x = torch.nn.functional.normalize(x - x.mean(0), dim=1)
    neighbours = []
    for s in range(0, N, 4096):
        sim = x[s:s + 4096] @ x.T
        sim[torch.arange(len(sim)), torch.arange(s, s + len(sim))] = -1e4
        neighbours.append(sim.topk(20, dim=1).indices.cpu())
    ny = clean[torch.cat(neighbours).numpy()]
    inconsistency = (ny != clean[:, None]).mean(1) + 1e-6 * rng.random(N)
    noisy = clean.copy()
    for i in np.argsort(-inconsistency)[:int(rate * N)]:
        counts = np.bincount(ny[i][ny[i] != clean[i]], minlength=C)
        noisy[i] = counts.argmax() if counts.sum() > 0 else (clean[i] + rng.integers(1, C)) % C
    return noisy


def load_run(run):
    """Given labels y, clean labels, true noise mask (for evaluation only), neighbour graphs, number of classes.
    Food-101N has no corrected labels, only a binary verification of the given label: there clean is None."""
    cfg = RUNS[RUNS.run == run].iloc[0]
    clean = np.load(f"{CACHE_DIR}/features/{cfg.backbone}_{cfg.features}_targets.npy").astype(np.int64)
    g = np.load(f"{CACHE_DIR}/graphs/{cfg.backbone}_{cfg.features}.npz")
    graphs = {name: g[name] for name in g.files}
    if cfg.noise == "verified":
        labels = np.load(f"labels/{cfg.label_file}")
        y = labels[cfg.label_key].astype(np.int64)
        assert (y == clean).all()                    # the features were stored with the given labels
        return y, None, 1 - labels["verified"].astype(int), graphs, 101
    if cfg.noise in ("symm", "pair"):
        y = synthetic_noise(clean, cfg.noise, int(cfg.rate) / 100, int(cfg.seed))
    else:
        labels = np.load(f"labels/{cfg.label_file}")
        assert (labels["clean_label"] == clean).all()
        y = labels[cfg.label_key].astype(np.int64)
    noisy = (y != clean).astype(int)
    return y, clean, noisy, graphs, int(clean.max()) + 1


def load_images(dataset):
    """uint8 images (N, H, W, 3) and their labels, in the fixed order used by all runs."""
    if dataset in ("c10", "c100"):
        cifar = datasets.CIFAR10 if dataset == "c10" else datasets.CIFAR100
        ds = cifar(f"data/{dataset}", train=True, download=True)
        return ds.data, np.array(ds.targets)
    if dataset in ("c10test", "c100test"):
        # the labels returned here are the corrected labels; the given (noisy) labels are in labels/
        cifar = datasets.CIFAR10 if dataset == "c10test" else datasets.CIFAR100
        ds = cifar(f"data/{dataset[:-4]}", train=False, download=True)
        return ds.data, np.load(f"labels/{dataset}_real.npz")["clean_label"]
    if dataset.replace("28", "") in MEDMNIST:
        # MedMNIST v2 is downloaded by hand from Zenodo record 10519652 into data/medmnist/
        name = MEDMNIST[dataset.replace("28", "")]
        if dataset.endswith("28"):
            file = f"data/medmnist/{name}.npz"
        else:
            file = f"data/medmnist/{name}_64.npz"
        z = np.load(file)
        images = z["train_images"]
        if images.ndim == 3:                        # grey images: repeat to 3 channels
            images = np.repeat(images[..., None], 3, -1)
        return images, z["train_labels"].ravel()
    z = np.load(f"data/{dataset}/{dataset}.npz")
    return z["train_images"], z["train_labels"].ravel()


def save_images(name, images, labels):
    os.makedirs(f"data/{name}", exist_ok=True)
    np.savez(f"data/{name}/{name}.npz", train_images=images, train_labels=np.array(labels))
    print(name, images.shape)


def download():
    """DTD, Pets and Flowers-102: all splits pooled, RGB, resized to 96x96. Fashion-MNIST: grey repeated 3 times."""
    splits = {"dtd": ["train", "val", "test"], "pets": ["trainval", "test"], "flowers102": ["train", "val", "test"]}
    for name in splits:
        images, labels = [], []
        for split in splits[name]:
            if name == "dtd":
                ds = datasets.DTD(f"data/{name}", split=split, partition=1, download=True)
            elif name == "pets":
                ds = datasets.OxfordIIITPet(f"data/{name}", split=split, download=True)
            else:
                ds = datasets.Flowers102(f"data/{name}", split=split, download=True)
            for image, label in ds:
                images.append(np.asarray(image.convert("RGB").resize((96, 96), Image.BICUBIC)))
                labels.append(label)
        save_images(name, np.stack(images), labels)

    ds = datasets.FashionMNIST("data/fmnist", train=True, download=True)
    save_images("fmnist", np.repeat(ds.data.numpy()[..., None], 3, -1), ds.targets.numpy())

    ds = datasets.EuroSAT("data/eurosat", download=True)
    images = []
    for image, label in ds:
        images.append(np.asarray(image.convert("RGB")))
    save_images("eurosat", np.stack(images), ds.targets)


def prepare_food101n(zip_path):
    """Food-101N (Lee et al. 2018): only the human-verified samples (meta/verified_train.tsv and verified_val.tsv,
    pooled), resized to 96x96 like DTD and Pets. The given label is the class folder of the web image; the
    verification label (1 = the given label is correct) is kept separately and used only for evaluation.
    Byte-identical images listed under different classes are kept (236 groups, 482 images)."""
    archive = zipfile.ZipFile(zip_path)
    root = "Food-101N_release/"
    classes = archive.read(root + "meta/classes.txt").decode().split()[1:]
    images, labels, verified, keys = [], [], [], []
    for split in ["verified_train", "verified_val"]:
        for line in archive.read(f"{root}meta/{split}.tsv").decode().splitlines()[1:]:
            key, ok = line.strip().split("\t")
            if root + "images/" + key not in archive.NameToInfo:      # one listed image is not in the archive
                continue
            raw = archive.read(root + "images/" + key)
            images.append(np.asarray(Image.open(io.BytesIO(raw)).convert("RGB").resize((96, 96), Image.BICUBIC)))
            labels.append(classes.index(key.split("/")[0]))
            verified.append(int(ok))
            keys.append(key)
    save_images("food101n", np.stack(images), labels)
    np.savez_compressed("labels/food101n_real.npz", noisy_label=np.array(labels), verified=np.array(verified),
                        key=np.array(keys, dtype="S"))
    print("verified samples", len(labels), "errors", len(labels) - sum(verified))


if __name__ == "__main__" and sys.argv[1:] == ["download"]:
    download()
if __name__ == "__main__" and sys.argv[1:2] == ["food101n"]:
    prepare_food101n(sys.argv[2])
if __name__ == "__main__" and sys.argv[1:2] == ["inst"]:
    images, clean = load_images(sys.argv[2])
    for rate in (20, 40):
        noisy = inst_noise(images, clean.astype(np.int64), rate / 100)
        np.savez(f"labels/{sys.argv[2]}_inst{rate}.npz", clean_label=clean, noisy_label=noisy)
        print(sys.argv[2], rate, (noisy != clean).mean())
