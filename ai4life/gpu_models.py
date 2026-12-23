"""Models that only run on an NVIDIA (CUDA) GPU.

Some models cannot run on a CPU at all, e.g. TorchScript weights exported
with the device fixed to CUDA (persistent-ladybird) or TensorFlow models with
channels-first 3D convolutions (easy-going-sauropod). They are still offered
on AI4EOSC, but marked so that users see they need a GPU:

- ``requires_gpu: true`` in their ``models/filtered_models.json`` entry;
- `` (GPU)`` after their ``id``, which the AI4EOSC dashboard shows in the
  model list (the loader finds a model by the first word of its name, so
  ``"persistent-ladybird (GPU)"`` still finds ``persistent-ladybird``);
- a note at the start of their ``description``;
- the tag ``GPU_TAG`` in their ``tags``.

The CI runs on CPUs only. A model whose CPU test fails with one of the
``GPU_ERROR_PATTERNS`` is marked this way instead of being reported as
failed. The filter keeps the mark when it rewrites filtered_models.json.

This module has no heavy imports, so the scripts can use it on its own.
"""

GPU_LABEL = " (GPU)"
GPU_NOTE = "Requires an NVIDIA GPU. "
GPU_TAG = "requires-gpu"

# Errors that mean "this model only runs on a CUDA GPU".
GPU_ERROR_PATTERNS = (
    "from the 'CUDA' backend",  # TorchScript exported with device=cuda
    "only supports the NHWC tensor format",  # TF channels-first conv on CPU
    "Torch not compiled with CUDA enabled",
    "Found no NVIDIA driver",
    "needs an NVIDIA GPU",  # the loader's own message, see check_gpu
)


def needs_gpu(output):
    """Return True if a test output shows that the model needs a GPU."""
    return any(pattern in (output or "") for pattern in GPU_ERROR_PATTERNS)


def requires_gpu(entry):
    """Return True if a filtered_models.json entry is marked GPU-only."""
    return bool((entry or {}).get("requires_gpu"))


def mark_requires_gpu(entry):
    """Mark a filtered_models.json entry as GPU-only (in place)."""
    entry["requires_gpu"] = True
    nickname = str(entry.get("nickname") or entry.get("id") or "")
    if nickname:
        entry["id"] = nickname + GPU_LABEL
    description = entry.get("description") or ""
    if not description.startswith(GPU_NOTE):
        entry["description"] = GPU_NOTE + description
    tags = list(entry.get("tags") or [])
    if GPU_TAG not in tags:
        entry["tags"] = tags + [GPU_TAG]
    return entry
