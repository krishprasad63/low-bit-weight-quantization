# Phi-3 Mini Quantization Research Protocol

## Core Position

The VLSI 2020 paper is a starting hypothesis, not a universal proof for Phi-3 Mini. Its exponent rule helped produce the first 10-bit custom-float checkpoint, but stronger claims require comparison against modern LLM quantization methods and larger evaluations.

## Non-Negotiable Requirements

1. Quantize only from the original verified Microsoft Phi-3 Mini checkpoint.
2. Save a real quantized artifact that can be loaded later without re-quantizing.
3. Keep original model weights out of quantized evaluation, except when used as an explicit baseline.
4. Use GPU for tensor-heavy quantization, dequantization, and evaluation when available.
5. Store future notebook outputs under `quantization_research/results/`.
6. Record provenance: source checkpoint, quantized artifact path, bit format, number of quantized parameters, and evaluation device.
7. Compare quality, storage, load time, inference speed, and reconstruction error.

## Reference Baselines To Compare Against

- BF16 original model.
- Paper custom float: 10-bit, then lower-bit variants.
- NF4 / FP4 style 4-bit quantization.
- GPTQ-style post-training quantization.
- AWQ-style activation-aware quantization.
- HQQ-style calibration-free low-bit quantization.
- VPTQ/AQLM/QuIP#-style vector or additive codebook quantization for extreme low-bit targets.
- SignRound/AutoRound-style optimized rounding for 2-4 bit post-training quantization.
- D2Quant-style down-projection and activation-drift handling for sub-4-bit quantization.

## Evaluation Dimensions

- Storage size and compression percentage.
- Percentage of parameters quantized.
- Effective bits per parameter.
- Layerwise MSE, MAE, relative MAE, max error, zero fraction.
- Loss and perplexity on fixed text sets.
- Deterministic generation quality on fixed prompts.
- Tokens per second.
- GPU memory usage where measurable.
- Load time from quantized artifact.

## Artifact Rule

A quantized model artifact must include enough metadata/config/tokenizer/runtime code to be usable without the original weight shards. It may still depend on standard Python packages such as PyTorch and Transformers.

## Current Milestone

The current 10-bit custom-float packed artifact is a valid first milestone:

- 129 Linear layers packed.
- 97.42% of parameters quantized.
- 7.117 GiB original safetensor weights reduced to 4.518 GiB packed artifact.
- Direct packed-artifact evaluation passed provenance audit.

## Custom Hybrid V1 Pipeline

The next research path is now split into three explicit stages:

1. `05_phi3_custom_hybrid_quantizer_design.ipynb`
   - Collects activation-channel statistics.
   - Scores custom-float, NF4/INT4, block-FP4-style, FP6, and FP8 candidates layer by layer.
   - Writes a measured mixed-bit recipe and method report under `results/custom_hybrid_v1/`.
2. `06_phi3_pack_custom_hybrid_v1_checkpoint.ipynb`
   - Uses the Notebook 05 recipe to pack a real custom quantized checkpoint.
   - Saves packed Linear shards, passthrough tensors, copied config/tokenizer files, copied runtime code, manifest, size summary, and shard verification.
   - Output artifact: `quantized_models/phi3_custom_hybrid_v1_packed`.
3. `07_phi3_evaluate_custom_hybrid_v1_checkpoint.ipynb`
   - Loads the custom artifact directly from its manifest.
   - Does not use original BF16 weights for reconstruction.
   - Saves direct evaluation loss, perplexity, generation speed, size comparison, and provenance audit.

## Useful Next Directions

- Evaluate on a larger benchmark text set.
- Add full public-method baselines: GPTQ, AWQ, HQQ, NF4/bitsandbytes, AutoRound, and vector-codebook methods where feasible on RTX 4060 8GB.
- Add down-projection-specific handling and activation-drift checks if Custom Hybrid V1 loses quality in `down_proj` layers.
- Add a true low-bit inference kernel/backend only after artifact quality is proven; dequantized PyTorch loading validates quality and storage, not maximum speed.
- Move toward 4-bit only after controlled 10-bit, 8-bit, and 6-bit evidence.
