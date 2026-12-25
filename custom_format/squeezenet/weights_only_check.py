"""Score SqueezeNet 1.1 with and without cutting activations to 10 bits.

inference.ipynb cuts the activations as well as the weights. The other models
cut only the weights, so this script measures both cases with the notebook's
own functions. Added December 2026.

Needs best_squeezenet11_custom_quant.npz (from quantize.ipynb) and the
extracted CIFAR-10 files in ./data. Usage: python weights_only_check.py [images]
"""
import contextlib
import io
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
MEAN = np.array([0.4914, 0.4822, 0.4465], np.float32)
STD = np.array([0.2023, 0.1994, 0.2010], np.float32)


def load_notebook_functions():
    cells = json.loads((HERE / "inference.ipynb").read_text(encoding="utf8"))["cells"]
    env = {"np": np, "QUANTIZED_NPZ": str(HERE / "best_squeezenet11_custom_quant.npz")}
    wanted = ("data     = np.load", "def chop_to_nbits_np", "weights = {}",
              "bias_params = {}", "def conv2d_custom", "def fire_module_forward")
    with contextlib.redirect_stdout(io.StringIO()):
        for cell in cells:
            source = "".join(cell["source"])
            if cell["cell_type"] == "code" and source.startswith(wanted):
                exec(source, env)
    return env


def main():
    env = load_notebook_functions()
    with open(HERE / "data/cifar-10-batches-py/test_batch", "rb") as f:
        batch = pickle.load(f, encoding="latin1")
    images = batch["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    labels = np.array(batch["labels"])
    total = min(int(sys.argv[1]) if len(sys.argv) > 1 else 10_000, len(labels))

    cut = env["chop_to_nbits_np"]
    modes = {"weights and activations": cut, "weights only": lambda x, n_exp, n_man: x}
    correct = dict.fromkeys(modes, 0)
    for start in range(0, total, 32):
        stop = min(start + 32, total)
        x = np.stack([
            ((np.asarray(Image.fromarray(im).resize((96, 96), Image.BILINEAR), np.float32) / 255
              - MEAN) / STD).transpose(2, 0, 1)
            for im in images[start:stop]
        ]).astype(np.float32)
        for name, fn in modes.items():
            env["chop_to_nbits_np"] = fn
            correct[name] += int((env["squeezenet11_forward"](x).argmax(1) == labels[start:stop]).sum())
    for name, hits in correct.items():
        print(f"{name}: {100 * hits / total:.2f}% on {total} images")


if __name__ == "__main__":
    main()
