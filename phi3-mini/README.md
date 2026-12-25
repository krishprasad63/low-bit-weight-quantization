# Phi-3 Mini weight quantization

This folder applies the low-bit formats from the rest of this repo to a language model: Microsoft's [Phi-3-mini-4k-instruct](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct), which has 3.8 billion parameters. The work was done from 7 to 14 July 2026 on a laptop with an RTX 4060 (8 GB).

## Results

Every model is scored on the same five short sentences. Lower perplexity is better.

| Model | Bits per quantized weight | Perplexity | Size | Smaller by |
|---|---|---|---|---|
| Original (BF16) | 16 | 22.80 | 7.12 GiB | |
| 10-bit float (1 sign, 5 exponent, 4 mantissa) | 10 | 22.64 | 4.52 GiB | 36.5% |
| 4-bit NF4, output layer kept in BF16 | 4.25 | 30.87 | 2.16 GiB | 69.6% |

The exponent width of the 10-bit format comes from the VLSID 2020 paper "A Mathematical Approach Towards Quantization of Floating Point Weights in Low Power Neural Networks". NF4 is the format introduced with QLoRA.

A layer-by-layer search over ten formats also produced a model called "Custom Hybrid V1". Its selection rule chose the 10-bit format for every layer, so its results are the same as the 10-bit model's.

## Limits

- Five sentences are a quick check, not a benchmark. The next step is a standard set such as WikiText-2.
- There is no comparison with GPTQ or AWQ.
- Keeping the output layer (`lm_head`) in BF16 was not tested against quantizing it.
- Only storage gets smaller. Weights are expanded to BF16 before running, so there is no speedup or saving in memory use.

## Correction, December 2026

The saved tables in notebooks 07 and 09 average six sentences for the later models but five for the original. That overstates the loss in quality, giving 49.47 instead of 30.87 for the 4-bit model. The outputs are kept as they were run, with a note at the top of each notebook. Notebook 10 and the report use the same five sentences throughout.

## Contents

| Path | What it does |
|---|---|
| `Phi3_Mini_Download_Setup.ipynb` | Downloads the model, checks its hashes and collects weight statistics |
| `quantization_research/01` to `04` | Choose, test, pack and evaluate the 10-bit format |
| `quantization_research/05` to `07` | Search formats layer by layer, then pack and evaluate the result |
| `quantization_research/08` and `09` | Pack and evaluate the 4-bit model |
| `quantization_research/10` | Builds the PDF report |
| `quantization_research/runtime_code/` | Quantizers, bit-packing and unpacking |
| `quantization_research/results/` | Saved measurements; start with `corrected_comparison.csv` |
| `quantization_research/reports/` | The report |

## Running it

Run the setup notebook from this folder and the numbered notebooks from `quantization_research/`, in order. Allow about 20 GB of disk space. The model weights and packed models are not included, because they are too large for GitHub. The setup notebook downloads the original, and the later notebooks rebuild the packed versions.

Phi-3 Mini is released by Microsoft under the MIT License.
