"""Features of three frozen ViTs and cosine k-NN graphs (images from data.py).

    python features.py dtd       # one dataset -> cache/features/ and cache/graphs/, all three backbones
    python features.py all       # every dataset in runs.csv; finished datasets and backbones are skipped
"""
import os
import sys

import numpy as np
import timm
import torch

from data import CACHE_DIR, RUNS, load_images

MODELS = {"dino": "vit_small_patch14_dinov2.lvd142m",
          "sup": "vit_base_patch16_224.augreg2_in21k_ft_in1k",
          "clip": "vit_base_patch16_clip_224.openai"}
BATCH = 128


def extract(model_name, images, prefix):
    """Saves, for blocks 1-12, the CLS token and the mean patch token (before the final norm), and the final CLS
    embedding (after the norm). Stored in fp16 memory-mapped files: prefix_cls.npy (13, N, D), prefix_avg.npy (12, N, D)."""
    if "dinov2" in model_name:
        model = timm.create_model(model_name, pretrained=True, num_classes=0, img_size=224)
    else:
        model = timm.create_model(model_name, pretrained=True, num_classes=0)
    model = model.cuda().eval().half()
    config = timm.data.resolve_data_config({}, model=model)
    mean = torch.tensor(config["mean"]).view(1, 3, 1, 1).cuda()
    std = torch.tensor(config["std"]).view(1, 3, 1, 1).cuda()

    N, dim = len(images), model.embed_dim
    first_patch = model.num_prefix_tokens          # tokens before the first patch token (CLS, registers)
    cls = np.lib.format.open_memmap(prefix + "_cls.npy", "w+", np.float16, (13, N, dim))
    avg = np.lib.format.open_memmap(prefix + "_avg.npy", "w+", np.float16, (12, N, dim))

    with torch.no_grad():
        for start in range(0, N, BATCH):
            end = min(start + BATCH, N)
            x = torch.from_numpy(images[start:end]).permute(0, 3, 1, 2).cuda().float() / 255.0
            x = torch.nn.functional.interpolate(x, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
            x = ((x - mean) / std).half()

            # the same steps as model.forward_features, keeping the output of every block
            tokens = model.norm_pre(model.patch_drop(model._pos_embed(model.patch_embed(x))))
            for block_index, block in enumerate(model.blocks):
                tokens = block(tokens)
                cls[block_index, start:end] = tokens[:, 0].float().cpu().numpy()
                avg[block_index, start:end] = tokens[:, first_patch:].mean(1).float().cpu().numpy()
            final = model.norm(tokens)
            cls[12, start:end] = final[:, 0].float().cpu().numpy()
    cls.flush()
    avg.flush()


def knn(features, k):
    """k nearest neighbours by cosine similarity after centring; an example is never its own neighbour."""
    x = torch.from_numpy(np.array(features)).cuda().float()
    x = x - x.mean(0, keepdim=True)
    x = torch.nn.functional.normalize(x, dim=1).half()
    neighbours = []
    for start in range(0, len(x), 2048):
        similarity = x[start:start + 2048] @ x.T
        rows = torch.arange(len(similarity))
        similarity[rows, start + rows] = -1e4          # exclude the example itself
        neighbours.append(similarity.topk(k, dim=1).indices.cpu())
    return torch.cat(neighbours).numpy().astype(np.int32)


def process(dataset):
    """Features and graphs of one dataset, one backbone after the other."""
    todo = [b for b in MODELS if not os.path.exists(f"{CACHE_DIR}/graphs/{b}_{dataset}.npz")]
    if not todo:
        return
    images, targets = load_images(dataset)
    os.makedirs(f"{CACHE_DIR}/features", exist_ok=True)
    os.makedirs(f"{CACHE_DIR}/graphs", exist_ok=True)
    for backbone in todo:
        model_name = MODELS[backbone]
        prefix = f"{CACHE_DIR}/features/{backbone}_{dataset}"
        extract(model_name, images, prefix)
        np.save(prefix + "_targets.npy", targets)

        cls = np.load(prefix + "_cls.npy", mmap_mode="r")
        avg = np.load(prefix + "_avg.npy", mmap_mode="r")
        graphs = {"final250": knn(cls[12], 250)}
        for block_index in range(12):
            graphs[f"cls{block_index}"] = knn(cls[block_index], 20)
            graphs[f"avg{block_index}"] = knn(avg[block_index], 20)
        np.savez(f"{CACHE_DIR}/graphs/{backbone}_{dataset}.npz", **graphs)   # written last: marks the backbone as done
        print(backbone, dataset, "done", flush=True)


if __name__ == "__main__":
    for dataset in (RUNS.features.unique() if sys.argv[1:] == ["all"] else sys.argv[1:]):
        process(dataset)
