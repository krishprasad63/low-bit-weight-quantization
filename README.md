# Low-bit weight quantization

**How few bits can a neural network's weights use before accuracy breaks?**

This is a study of number formats for neural network weights, from 16 bits down to 4. It was tested first on image classifiers and then on a 3.8-billion-parameter language model, Phi-3 Mini. It includes a custom floating-point format whose exponent and mantissa widths are worked out from each network's own weights.

![Accuracy change against bits per weight](assets/accuracy_vs_bits.svg)

**Main result:** at 6 bits per weight, all 11 networks stayed within 0.91 points of their 32-bit accuracy, and the stored weights were 4.1 to 5.3 times smaller. At 4 bits, seven networks stayed within 2.2 points, but EfficientNet-B1 lost 14.7.

Work done on a laptop RTX 4060 GPU: image classifiers from 28 May to 19 June 2026, and Phi-3 Mini from 7 to 14 July 2026.

## Why bits matter for hardware

- **Memory:** weights have to be stored and moved to the arithmetic units. Halving the bits halves the data for both.
- **Arithmetic:** a floating-point multiplier multiplies the mantissas and adds the exponents, so a shorter mantissa needs a smaller multiplier.
- **The trade-off:** exponent bits set the range of values a format can hold, and mantissa bits set its precision. With few bits, each one has to be spent on the right side.

This project measures the accuracy and storage side of that trade-off. It does not measure power, area or speed.

## The formats

![Bit layouts](assets/bit_layouts.svg)

FP8 and FP6 also store one scale per output channel, so each channel uses the format's full range.

### The custom format

The method follows *A Mathematical Approach Towards Quantization of Floating Point Weights in Low Power Neural Networks* (VLSI Design Conference, VLSID 2020).

1. Find the smallest-magnitude weight in the network and its binary exponent.
2. Use it to choose the number of exponent bits.
3. Choose the mantissa bits from the network's depth.
4. Re-bias the exponent, cut off the extra mantissa bits, and save the raw bit patterns.
5. Reload them and test on all 10,000 test images.

For example, the smallest weight in ResNet-18 has a binary exponent of -34. The formula gives 5 exponent bits, and the depth rule gives 2 mantissa bits, so each weight uses 8 bits.

For ResNet-18, ResNet-50, ConvNeXt-Tiny, MobileNetV2, ShuffleNet V2 and SqueezeNet, the inference pass (convolution, batch norm, pooling and so on) is written in NumPy instead of using PyTorch layers.

## Results

### Custom format

| Model | Dataset | Format (sign, exponent, mantissa) | FP32 | Custom | Drop (points) |
|---|---|---|---|---|---|
| ConvNeXt-Tiny | CIFAR-100 | 1, 5, 4 (10-bit) | 85.84% | 85.52% | 0.32 |
| ResNet-50 | CIFAR-100 | 1, 5, 4 (10-bit) | 81.20% | 80.70% | 0.50 |
| VGG-16 | CIFAR-10 | 1, 7, 2 (10-bit) | 94.55% | 93.41% | 1.14 |
| SqueezeNet 1.1* | CIFAR-10 | 1, 5, 4 (10-bit) | 81.12% | 79.90% | 1.22 |
| ResNet-18 | CIFAR-10 | 1, 5, 2 (8-bit) | 95.75% | 94.19% | 1.56 |
| RegNet-X-400MF | CIFAR-100 | 1, 7, 4 (12-bit) | 85.84% | 84.01% | 1.83 |
| ShuffleNet V2 | CIFAR-10 | 1, 5, 4 (10-bit) | 93.99% | 91.99% | 2.00 |
| MobileNetV2 | CIFAR-10 | 1, 5, 4 (10-bit) | 92.94% | 90.84% | 2.10 |
| Swin-T | CIFAR-100 | 1, 5, 2 (8-bit) | 80.99% | 77.63% | 3.36 |

\* The original June 2026 SqueezeNet notebook also cut the activations to 10 bits and scored 75.77%. The figure above cuts only the weights, like the other models. It was measured in December 2026 with `custom_format/squeezenet/weights_only_check.py`.

No model met the 0.3-point tolerance used as the target in the notebooks. ConvNeXt-Tiny came closest.

### Standard formats

Accuracy (%) on the full test set.

| Model | FP32 | FP16 | BF16 | FP8 | FP6 | NF4 | INT8 (linear layers only) |
|---|---|---|---|---|---|---|---|
| ResNet-18 | 95.77 | 95.75 | 95.77 | 95.76 | 95.74 | 95.61 | 95.75 |
| ResNet-50 | 81.21 | 81.19 | 81.14 | 81.21 | 81.12 | 80.92 | 81.19 |
| VGG-16 | 94.55 | 94.55 | 94.56 | 94.56 | 94.48 | 94.40 | 94.55 |
| MobileNetV2 | 92.93 | 92.94 | 92.84 | 92.84 | 92.69 | 92.14 | 92.93 |
| EfficientNet-B1 | 85.51 | 84.51 | 83.90 | 86.98 | 86.09 | 70.82 | 85.41 |
| InceptionV3 | 85.21 | 85.23 | 85.23 | 84.85 | 84.60 | 77.83 | 85.23 |
| SqueezeNet1.1 | 80.57 | 80.59 | 80.39 | 80.22 | 80.00 | 76.33 | 80.54 |
| RegNet-X-400MF | 84.46 | 84.47 | 84.35 | 84.82 | 83.55 | 72.82 | 84.44 |
| ConvNeXt-Tiny | 86.01 | 86.02 | 86.06 | 86.01 | 86.00 | 85.97 | 85.83 |
| ShuffleNet-V2 | 93.38 | 93.35 | 93.36 | 93.04 | 92.94 | 91.23 | 93.40 |
| Swin-T | 81.54 | 81.53 | 81.55 | 81.41 | 81.48 | 80.50 | 81.54 |

Size relative to the FP32 weights alone (higher is smaller on disk):

| Model | FP32 (MiB) | FP16 | FP8 | FP6 | NF4 |
|---|---|---|---|---|---|
| ResNet-18 | 42.63 | 2.0x | 3.9x | 5.3x | 7.0x |
| ResNet-50 | 90.43 | 2.0x | 3.9x | 5.2x | 6.8x |
| VGG-16 | 57.17 | 2.0x | 4.0x | 5.3x | 7.0x |
| MobileNetV2 | 8.53 | 1.9x | 3.0x | 4.3x | 4.2x |
| EfficientNet-B1 | 24.89 | 1.9x | 2.8x | 4.1x | 3.2x |
| InceptionV3 | 83.18 | 2.0x | 3.9x | 5.2x | 6.8x |
| SqueezeNet1.1 | 2.78 | 2.0x | 3.3x | 4.6x | 4.7x |
| RegNet-X-400MF | 19.59 | 1.9x | 3.6x | 4.8x | 6.0x |
| ConvNeXt-Tiny | 106.42 | 2.0x | 3.8x | 5.1x | 6.3x |
| ShuffleNet-V2 | 4.82 | 1.9x | 3.0x | 4.1x | 4.1x |
| Swin-T | 105.27 | 2.0x | 3.9x | 5.1x | 6.8x |

INT8 here is PyTorch's dynamic quantization. It only converts linear layers, so it barely shrinks convolutional networks.

### The 32-bit networks

| Model | Dataset | Start | Best test accuracy |
|---|---|---|---|
| ResNet-18 | CIFAR-10 | from scratch | 95.82% |
| VGG-16 | CIFAR-10 | from scratch | 94.62% |
| MobileNetV2 | CIFAR-10 | from scratch | 92.94% |
| Inception V3 | CIFAR-10 | from scratch | 86.01% |
| SqueezeNet 1.1 | CIFAR-10 | from scratch | 81.12% |
| ViT-B/16 | CIFAR-10 | from scratch | 56.36% |
| ResNet-50 | CIFAR-100 | from scratch | 81.20% |
| ShuffleNet V2 | CIFAR-10 | ImageNet weights | 93.99% |
| EfficientNet-B1 | CIFAR-10 | ImageNet weights | 86.09% |
| ConvNeXt-Tiny | CIFAR-100 | ImageNet weights | 85.84% |
| RegNet-X-400MF | CIFAR-100 | ImageNet weights | 85.84% |
| Swin-T | CIFAR-100 | ImageNet weights | 80.99% |

### Language model: Phi-3 Mini

The 10-bit custom format, applied to Microsoft's Phi-3-mini-4k-instruct. All models were scored on the same five short sentences, so this is a quick check and not a benchmark. Lower perplexity is better.

| Model | Bits per quantized weight | Perplexity | Size (GiB) |
|---|---|---|---|
| Original (BF16) | 16 | 22.80 | 7.12 |
| Custom format, 1 + 5 + 4 | 10 | 22.64 | 4.52 |
| NF4, output layer kept in BF16 | 4.25 | 30.87 | 2.16 |

Unlike the image classifier files, the 10-bit weights here are truly packed, so the saved model is 36.5% smaller. Details are in [phi3-mini](phi3-mini/README.md).

## What the results show

- **Bit count alone does not decide accuracy.** ResNet-18 lost 1.56 points in the 8-bit custom format but only 0.01 in FP8, which is also 8 bits. FP8 splits its bits differently and adds a scale per channel. This study did not test which of these matters more.
- **The network matters as much as the format.** At 4 bits, ResNet-50 lost 0.29 points and RegNet-X lost 11.64.
- **Activations need care too.** In the 10-bit format, SqueezeNet lost 1.22 points with only its weights cut, and 5.35 with its activations cut as well.

## Limitations

These are for the image classifiers. Phi-3 Mini has its own list in [its README](phi3-mini/README.md).

- Only weights are quantized, apart from the SqueezeNet case above and PyTorch's dynamic INT8. Other activations stay in FP32, and weights are expanded back to FP32 to run, so these results show storage savings and accuracy, not faster inference.
- The custom format for these models is saved in 16-bit containers, so its files are about the size of FP16. The bit counts above are the format's width, not the saved file size.
- The best epoch was picked using the test set, so the training accuracies are slightly optimistic.
- FP32 baselines differ a little between sections because the evaluation settings differ (for example, some saved checkpoints are from the last epoch). Compare numbers within a table.
- The size logs inside some notebooks compare against checkpoints that also hold optimizer data. The table above uses weights only.
- In the ResNet-18 custom inference notebook, some printed labels say "10-bit". The format is 8-bit.
- The EfficientNet, RegNet and ConvNeXt training notebooks were saved before the training log was complete. Their accuracies come from the saved checkpoints.

## Folders

- `custom_format/`: one `quantize` and one `inference` notebook per model
- `weight_formats/`: FP16, BF16, FP8, FP6, NF4 and INT8
- `comparison/`: evaluates all six formats together
- `training/`: one notebook per model
- `phi3-mini/`: the language model work, with its own README
- `assets/`: the figures above
- `results/`: the tables as CSV files

## Running it

```
pip install -r requirements.txt
jupyter notebook
```

For Phi-3 Mini, follow the steps in its README. For the image classifiers, CIFAR-10 and CIFAR-100 download automatically. Trained weights are not included because of their size, so run a training notebook first and copy its `.pth` file into the folder of the notebook that uses it. The notebooks were run on Windows with an NVIDIA GPU, and paths were made relative for this repository.
