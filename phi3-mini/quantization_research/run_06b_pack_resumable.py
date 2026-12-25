import gc
import json
import shutil
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_DIR / "Phi-3-mini-4k-instruct"
RESEARCH_DIR = PROJECT_DIR / "quantization_research"
RESULT_DIR = RESEARCH_DIR / "results" / "custom_hybrid_v1"
RUNTIME_DIR = RESEARCH_DIR / "runtime_code"
RECIPE_JSON = RESULT_DIR / "custom_hybrid_v1_recipe.json"

OUT_DIR = PROJECT_DIR / "quantized_models" / "phi3_custom_hybrid_v1_packed"
LAYER_DIR = OUT_DIR / "linear_layers"
MODEL_FILES_DIR = OUT_DIR / "model_files"
ARTIFACT_RUNTIME_DIR = OUT_DIR / "runtime_code"
PASSTHROUGH_DIR = OUT_DIR / "passthrough_tensors"
MANIFEST_PATH = OUT_DIR / "manifest.json"
PARTIAL_MANIFEST_PATH = OUT_DIR / "manifest.partial.json"
PACKING_RESULTS_JSON = RESULT_DIR / "06_custom_hybrid_v1_packing_results.json"
PACKING_SUMMARY_CSV = RESULT_DIR / "06_custom_hybrid_v1_packing_summary.csv"

sys.path.insert(0, str(RUNTIME_DIR))
from phi3_custom_quant_runtime import (  # noqa: E402
    DEFAULT_CANDIDATES,
    clear_memory,
    folder_size_bytes,
    get_candidate,
    load_json,
    quantize_tensor_to_shard,
    safe_layer_filename,
)


def log(message):
    print(message, flush=True)


def gib(n):
    return n / 1024**3


def copy_metadata_files():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LAYER_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_FILES_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    PASSTHROUGH_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    weight_suffixes = {".safetensors", ".bin", ".pt", ".pth", ".ckpt"}
    skip_names = {"model.safetensors.index.json"}
    copied = 0
    for src in MODEL_DIR.iterdir():
        if src.is_dir():
            continue
        if src.suffix.lower() in weight_suffixes or src.name in skip_names:
            continue
        dst = MODEL_FILES_DIR / src.name
        shutil.copy2(src, dst)
        copied += 1

    runtime_src = RUNTIME_DIR / "phi3_custom_quant_runtime.py"
    runtime_dst = ARTIFACT_RUNTIME_DIR / runtime_src.name
    shutil.copy2(runtime_src, runtime_dst)
    log(f"Copied metadata files: {copied}")
    log(f"Copied runtime: {runtime_dst}")
    return runtime_dst


def validate_existing_shard(path):
    try:
        shard = torch.load(path, map_location="cpu")
        ok = all(k in shard for k in ("packed", "shape", "numel", "encoding", "payload_bits"))
        del shard
        return ok
    except Exception:
        return False


def read_safetensors_header(path):
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    return header_len, header


def torch_dtype_from_safetensors(dtype):
    mapping = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
        "F64": torch.float64,
        "I64": torch.int64,
        "I32": torch.int32,
        "I16": torch.int16,
        "I8": torch.int8,
        "U8": torch.uint8,
        "BOOL": torch.bool,
    }
    if dtype not in mapping:
        raise ValueError(f"Unsupported safetensors dtype: {dtype}")
    return mapping[dtype]


def read_safetensor_tensor_no_mmap(path, key, clone=False):
    header_len, header = read_safetensors_header(path)
    info = header[key]
    begin, end = info["data_offsets"]
    shape = tuple(info["shape"])
    dtype = torch_dtype_from_safetensors(info["dtype"])
    data_start = 8 + header_len
    with open(path, "rb") as f:
        f.seek(data_start + begin)
        raw = f.read(end - begin)
    tensor = torch.frombuffer(raw, dtype=dtype).reshape(shape)
    return tensor.clone() if clone else tensor


def add_manifest_entry_from_shard(key, layer_name, source_shard_path, shard_path, candidate):
    shard = torch.load(shard_path, map_location="cpu")
    packed_bytes = int(shard["packed"].numel())
    scale_bytes = int(shard["scales"].numel() * shard["scales"].element_size()) if "scales" in shard else 0
    shard_file_bytes = shard_path.stat().st_size
    numel = int(shard["numel"])
    bf16_bytes = int(numel * 2)
    row = {
        "state_key": key,
        "layer_name": layer_name,
        "source_safetensor_shard": str(source_shard_path),
        "shard": str(shard_path),
        "shard_relative": str(shard_path.relative_to(OUT_DIR)),
        "shape": list(shard["shape"]),
        "numel": numel,
        "candidate": candidate["name"],
        "payload_bits": int(candidate["payload_bits"]),
        "estimated_bits_per_weight": float(candidate["estimated_bits_per_weight"]),
        "packed_bytes": packed_bytes,
        "scale_bytes": scale_bytes,
        "shard_file_bytes": shard_file_bytes,
        "bf16_bytes_estimate": bf16_bytes,
        "encoding": shard["encoding"],
        "scale_storage": shard.get("scale_storage"),
    }
    del shard
    return row


def write_partial_manifest(manifest, packing_rows):
    PARTIAL_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    pd.DataFrame(packing_rows).to_csv(PACKING_SUMMARY_CSV, index=False)


def main():
    start = time.perf_counter()
    log("=== Phi-3 Custom Hybrid V1 resumable packer ===")
    log(f"Project dir: {PROJECT_DIR}")
    log(f"Output dir: {OUT_DIR}")
    log(f"Runtime candidates: {[c['name'] for c in DEFAULT_CANDIDATES]}")

    if not RECIPE_JSON.exists():
        raise FileNotFoundError(f"Missing recipe. Run Notebook 05 first: {RECIPE_JSON}")
    index_path = MODEL_DIR / "model.safetensors.index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Missing safetensor index: {index_path}")

    runtime_dst = copy_metadata_files()
    recipe = load_json(RECIPE_JSON)
    recipe_layers = recipe["layers"]
    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    ordered_keys = list(weight_map.keys())
    linear_weight_names = {layer_name + ".weight" for layer_name in recipe_layers}
    missing_recipe_keys = sorted(linear_weight_names - set(weight_map))
    if missing_recipe_keys:
        raise RuntimeError(f"Recipe keys missing from safetensors: {missing_recipe_keys[:5]}")

    keys_by_shard = defaultdict(list)
    for key in ordered_keys:
        keys_by_shard[weight_map[key]].append(key)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    log(f"Compute device: {device}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        log(f"GPU: {props.name} {props.total_memory / 1024**3:.2f} GiB")

    manifest = {
        "format_name": "phi3_custom_hybrid_v1_packed",
        "method_name": recipe.get("method_name", "Phi3 Custom Hybrid V1"),
        "artifact_dir": str(OUT_DIR),
        "source_model_dir_used_for_packing": str(MODEL_DIR),
        "source_safetensor_index": str(index_path),
        "model_files_dir": str(MODEL_FILES_DIR),
        "model_files_relative_dir": "model_files",
        "runtime_file": str(runtime_dst),
        "runtime_relative_file": str(runtime_dst.relative_to(OUT_DIR)),
        "recipe_path_used_for_packing": str(RECIPE_JSON),
        "quantization_compute_device": str(device),
        "linear_layers": {},
        "passthrough_state_paths": [],
        "passthrough_relative_paths": [],
        "created_with": "run_06b_pack_resumable.py",
        "source_loading_mode": "standalone_resumable_streamed_safetensors_no_full_model_load",
    }

    packing_rows = []
    total_linear_params = 0
    total_packed_bytes = 0
    total_scale_bytes = 0
    total_shard_file_bytes = 0
    total_bf16_linear_bytes = 0
    candidate_counts = {}
    packed_new = 0
    skipped_existing = 0
    passthrough_tensor_count = 0

    for source_shard_name, shard_keys in keys_by_shard.items():
        source_shard_path = MODEL_DIR / source_shard_name
        passthrough_path = PASSTHROUGH_DIR / (Path(source_shard_name).stem + "_passthrough.pth")
        need_passthrough = not passthrough_path.exists()
        shard_passthrough = {}

        log(f"Opening source shard without mmap: {source_shard_path.name} ({len(shard_keys)} tensors)")
        for key in shard_keys:
            if key in linear_weight_names:
                layer_name = key[:-7]
                layer_recipe = recipe_layers[layer_name]
                candidate_name = layer_recipe["chosen_candidate"]
                candidate = get_candidate(candidate_name)
                shard_path = LAYER_DIR / safe_layer_filename(layer_name)

                if shard_path.exists() and validate_existing_shard(shard_path):
                    skipped_existing += 1
                    log(f"[skip {skipped_existing:03d}] existing {layer_name}")
                else:
                    if shard_path.exists():
                        shard_path.unlink()
                    tensor = read_safetensor_tensor_no_mmap(source_shard_path, key, clone=False)
                    packed_new += 1
                    log(f"[pack {packed_new:03d}] {layer_name} -> {candidate_name}")
                    shard = quantize_tensor_to_shard(tensor, candidate, compute_device=device)
                    shard.update({"layer_name": layer_name, "state_key": key, "recipe_entry": layer_recipe})
                    torch.save(shard, shard_path)
                    del tensor, shard
                    clear_memory()

                row = add_manifest_entry_from_shard(key, layer_name, source_shard_path, shard_path, candidate)
                manifest["linear_layers"][key] = {k: v for k, v in row.items() if k != "state_key"}
                packing_rows.append(row)
                total_linear_params += int(row["numel"])
                total_packed_bytes += int(row["packed_bytes"])
                total_scale_bytes += int(row["scale_bytes"])
                total_shard_file_bytes += int(row["shard_file_bytes"])
                total_bf16_linear_bytes += int(row["bf16_bytes_estimate"])
                candidate_counts[candidate_name] = candidate_counts.get(candidate_name, 0) + 1

                if (packed_new + skipped_existing) % 5 == 0:
                    manifest["linear_layers_completed_so_far"] = len(manifest["linear_layers"])
                    write_partial_manifest(manifest, packing_rows)
            elif need_passthrough:
                shard_passthrough[key] = read_safetensor_tensor_no_mmap(source_shard_path, key, clone=True).cpu()

        if need_passthrough and shard_passthrough:
            torch.save(shard_passthrough, passthrough_path)
            log(f"Saved passthrough: {passthrough_path.name} tensors={len(shard_passthrough)}")
        if passthrough_path.exists():
            passthrough_tensor_count += len(torch.load(passthrough_path, map_location="cpu"))
            manifest["passthrough_state_paths"].append(str(passthrough_path))
            manifest["passthrough_relative_paths"].append(str(passthrough_path.relative_to(OUT_DIR)))
        del shard_passthrough
        clear_memory()

    if len(manifest["linear_layers"]) != len(linear_weight_names):
        manifest["linear_layers_completed_so_far"] = len(manifest["linear_layers"])
        write_partial_manifest(manifest, packing_rows)
        raise RuntimeError(f"Only completed {len(manifest['linear_layers'])}/{len(linear_weight_names)} linear layers. Re-run this script to resume.")

    manifest["total_linear_params"] = total_linear_params
    manifest["total_packed_code_bytes"] = total_packed_bytes
    manifest["total_scale_bytes"] = total_scale_bytes
    manifest["total_linear_payload_plus_scale_bytes"] = total_packed_bytes + total_scale_bytes
    manifest["total_linear_shard_file_bytes"] = total_shard_file_bytes
    manifest["linear_bf16_bytes_estimate"] = total_bf16_linear_bytes
    manifest["linear_payload_plus_scale_compression_vs_bf16_percent"] = (1 - (total_packed_bytes + total_scale_bytes) / total_bf16_linear_bytes) * 100
    manifest["effective_payload_plus_scale_bits_per_linear_weight"] = (total_packed_bytes + total_scale_bytes) * 8 / total_linear_params
    manifest["passthrough_state_bytes"] = sum(Path(p).stat().st_size for p in manifest["passthrough_state_paths"])
    manifest["passthrough_tensor_count"] = passthrough_tensor_count
    manifest["candidate_counts"] = candidate_counts
    manifest["resumed_existing_linear_shards"] = skipped_existing
    manifest["newly_packed_linear_shards"] = packed_new
    manifest["created_seconds"] = time.perf_counter() - start

    source_safetensor_bytes = sum(p.stat().st_size for p in MODEL_DIR.glob("*.safetensors"))
    artifact_bytes = folder_size_bytes(OUT_DIR)
    linear_dir_bytes = folder_size_bytes(LAYER_DIR)
    model_files_bytes = folder_size_bytes(MODEL_FILES_DIR)
    runtime_bytes = folder_size_bytes(ARTIFACT_RUNTIME_DIR)
    manifest["size_summary"] = {
        "source_safetensors_gib": gib(source_safetensor_bytes),
        "artifact_total_gib": gib(artifact_bytes),
        "linear_shards_gib": gib(linear_dir_bytes),
        "passthrough_state_gib": gib(manifest["passthrough_state_bytes"]),
        "model_files_gib": gib(model_files_bytes),
        "runtime_code_gib": gib(runtime_bytes),
        "artifact_reduction_vs_source_percent": (1 - artifact_bytes / source_safetensor_bytes) * 100 if source_safetensor_bytes else None,
        "linear_payload_plus_scale_gib": gib(manifest["total_linear_payload_plus_scale_bytes"]),
        "linear_payload_plus_scale_reduction_vs_bf16_percent": manifest["linear_payload_plus_scale_compression_vs_bf16_percent"],
    }

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if PARTIAL_MANIFEST_PATH.exists():
        PARTIAL_MANIFEST_PATH.unlink()
    pd.DataFrame(packing_rows).to_csv(PACKING_SUMMARY_CSV, index=False)
    packing_results = {
        "manifest_path": str(MANIFEST_PATH),
        "artifact_dir": str(OUT_DIR),
        "candidate_counts": candidate_counts,
        "size_summary": manifest["size_summary"],
        "linear_summary": {
            "linear_layers": len(manifest["linear_layers"]),
            "linear_params": manifest["total_linear_params"],
            "effective_payload_plus_scale_bits_per_linear_weight": manifest["effective_payload_plus_scale_bits_per_linear_weight"],
            "linear_payload_plus_scale_compression_vs_bf16_percent": manifest["linear_payload_plus_scale_compression_vs_bf16_percent"],
        },
        "packing_summary_csv": str(PACKING_SUMMARY_CSV),
    }
    PACKING_RESULTS_JSON.write_text(json.dumps(packing_results, indent=2), encoding="utf-8")

    log("=== COMPLETE ===")
    log(f"Manifest: {MANIFEST_PATH}")
    log(f"Linear layers: {len(manifest['linear_layers'])}")
    log(f"Existing shards reused: {skipped_existing}")
    log(f"New shards packed: {packed_new}")
    log(f"Effective bits/Linear weight: {manifest['effective_payload_plus_scale_bits_per_linear_weight']:.4f}")
    log(f"Artifact total GiB: {manifest['size_summary']['artifact_total_gib']:.4f}")


if __name__ == "__main__":
    try:
        main()
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
