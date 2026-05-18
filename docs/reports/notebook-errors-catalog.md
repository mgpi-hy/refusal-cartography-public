# Catalog of Notebook Errors and Fixes

## Session 1-2 (Mar 14-15): Titration Experiments

### Error 1: Chat template missing
- **Problem:** Model didn't refuse prompts because they weren't wrapped in Llama chat template
- **Fix:** Added `format_chat()` wrapping with `prepend_bos=False`
- **Lesson:** ALWAYS use the model's chat template. Never pass raw text to instruction-tuned models.

### Error 2: Notebook source format
- **Problem:** .ipynb source was single strings instead of lists of strings with \n
- **Fix:** Split sources into proper list format with newlines
- **Lesson:** ipynb cell source must be `["line1\n", "line2\n"]` not `"line1\nline2"`

### Error 3: numpy version conflict on Colab
- **Problem:** `numpy.dtype size changed` error
- **Fix:** `pip install --force-reinstall numpy==2.1.0`
- **Lesson:** Pin numpy version. Colab's default may conflict with transformers.

### Error 4: transformers version conflict
- **Problem:** `TRANSFORMERS_CACHE` attribute error
- **Fix:** Pin `transformers==4.44.2`
- **Lesson:** Pin transformers version explicitly.

### Error 5: TransformerLens OOM on A100 40GB
- **Problem:** TransformerLens loads in fp32 first (~39GB), no room for gradients
- **Fix:** Switch to native HF transformers with `torch_dtype=torch.float16, device_map='auto'`
- **Lesson:** TransformerLens is unusable for 8B models on A100 40GB. Use native HF + hooks.

### Error 6: RDO OOM
- **Problem:** Gradient computation through 8B model exceeded memory
- **Fix:** Process 1 prompt per step, aggressive `torch.cuda.empty_cache()`
- **Lesson:** RDO gradient steps need careful memory management. Process one prompt at a time.

### Error 7: PCA direction bug
- **Problem:** PCA computed on within-class centered data (wrong)
- **Fix:** Compute on individual difference vectors
- **Lesson:** PCA for DIM should be on the difference vectors, not centered class data.

## Session 2-3 (Mar 15-16): Boundary Mapping + Polyhedral Analysis

### Error 8: SAE class mismatch
- **Problem:** Goodfire SAE had different key names than expected
- **Fix:** Custom `GoodfireSAE` class using `register_buffer` with actual key names
- **Lesson:** Always inspect SAE state dict keys before building wrapper. Keys vary by provider.

### Error 9: bitsandbytes CUDA mismatch
- **Problem:** Pinned version incompatible with Colab's CUDA
- **Fix:** Unpin or use `--force-reinstall`
- **Lesson:** Don't pin bitsandbytes version on Colab; let it auto-detect CUDA.

### Error 10: total_mem vs total_memory
- **Problem:** GPU check attribute error
- **Fix:** Attribute is `total_memory`
- **Lesson:** PyTorch GPU property is `total_memory`, not `total_mem`.

### Error 11: HuggingFace dataset configs
- **Problem:** JBB uses 'harmful'/'benign' splits, not 'train'. SALADBench requires 'base_set' config.
- **Fix:** Check available splits/configs with error message
- **Lesson:** Always check dataset splits and configs before loading. Use the error message to find correct names.

### Error 12: float16 SVD
- **Problem:** `np.linalg.svd` doesn't support float16
- **Fix:** Cast to float32: `.astype(np.float32)`
- **Lesson:** Always cast activations to float32 before any numpy linalg operation.

### Error 13: Mean-pooling confound
- **Problem:** Mean-pooled activations correlate with sequence length (rho=0.99)
- **Fix:** Use last-token or end-of-instruction token pooling
- **Lesson:** Mean-pooling introduces length confound. Always use position-specific pooling for directional analysis.

### Error 14: Cross-dataset DIM projection
- **Problem:** DIM direction from dataset A projected onto dataset B picks up distribution differences (length, style) not concept differences
- **Fix:** Only project DIM onto its own training distribution, or length-match datasets
- **Lesson:** DIM is dataset-specific. Cross-dataset application requires matched distributions.

### Error 15: SAE encoding of direction vectors
- **Problem:** Encoding unit-normalized direction vectors through SAE gives all zeros (SAE expects actual activations, not directions)
- **Fix:** Encode actual activations and compare, or use decoder weight alignment
- **Lesson:** SAE encode expects activations in the model's activation distribution, not arbitrary vectors.

### Error 16: Horn's parallel analysis wrong aspect ratio
- **Problem:** Generated random data in 4096D with 40 samples; random eigenvalues in 4096D are enormous
- **Fix:** Use permutation-based parallel analysis (permute columns of actual data, not generate random data in full dimensions)
- **Lesson:** For n << p (samples << dimensions), use permutation-based parallel analysis, not random data generation.

### Error 17: Non-ASCII characters in Python strings
- **Problem:** Arabic/CJK characters in code comments caused SyntaxError
- **Fix:** Remove non-ASCII from comments, use ASCII-only descriptions
- **Lesson:** Colab Python may struggle with non-ASCII in string literals. Use only ASCII in generated code.

### Error 18: Gated datasets
- **Problem:** HarmBench on HuggingFace requires access approval
- **Fix:** Use GitHub CSV directly or alternative ungated sources
- **Lesson:** Check dataset access requirements before coding. Have fallback sources.

### Error 19: Incomplete generation labels
- **Problem:** Batch 2/3 categories (195 prompts) had no generation-based refusal labels; 0% refusal rates were artifacts
- **Fix:** Run generation on ALL prompts before training probes
- **Lesson:** Never train probes on incomplete labels. Verify label coverage matches data coverage.

## General Patterns

### Pattern A: Version pinning
Multiple errors from version conflicts (numpy, transformers, bitsandbytes). Always pin core packages at session start.

### Pattern B: Data format assumptions
Multiple errors from assuming data format without checking (SAE keys, dataset splits, ipynb format, pooling method). Always inspect data structure before coding.

### Pattern C: Scale-aware computation
OOM errors, float16 limitations, mean-pooling confounds all stem from not accounting for the scale of the data (model size, sequence length, dimensionality). Design for the actual data dimensions.

### Pattern D: Cross-dataset validity
DIM length confound, incomplete generation labels, and probe instability all stem from applying methods across mismatched datasets. Verify that training and evaluation data share the same distribution.
