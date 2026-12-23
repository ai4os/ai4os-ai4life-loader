"""Package to create dataset, build training and prediction pipelines.

This file should define or import all the functions needed to operate the
methods defined at ai4life/api.py. Complete the TODOs
with your own code or replace them importing your own functions.
For example:
```py
from your_module import your_function as predict
from your_module import your_function as training
```
"""

# TODO: add your imports here
import functools
import importlib.abc
import importlib.util
import inspect
import copy
import glob
import json
import logging
import subprocess  # nosec B404 - only runs the bundled TF runner
import sys
import types
import numpy as np

# Registers torchvision's operators (e.g. torchvision::nms) so that
# TorchScript models using them can be loaded.
import torch
import torchvision  # noqa: F401
import os

from bioimageio.core import create_prediction_pipeline
from bioimageio.core import predict as predict_
import tempfile
from bioimageio.core import Tensor
from ai4life import gpu_models, utils
from bioimageio.spec.model import v0_5
from bioimageio.core.digest_spec import (
    get_member_ids,
    create_sample_for_model,
    get_test_input_sample,
)

from ai4life import config

logger = logging.getLogger(__name__)
logger.setLevel(config.LOG_LEVEL)


class _Cellpose3Compat(importlib.abc.MetaPathFinder):
    """Provide Cellpose modules missing from the installed Cellpose version.

    - ``cellpose.vit`` (Cellpose 4 only): Cellpose-SAM/-DINO models (e.g.
      idealistic-eagle) import ``CPSAM``/``CPDINO`` from it.
    - ``cellpose.resnet_torch`` (Cellpose 3 only): Cellpose 3 models (e.g.
      famous-fish) import ``CPnet`` from it.

    The environment uses Cellpose 3; the vendored copies make the models of
    the other version work too. This finder is added at the end of
    ``sys.meta_path``, so it is only used when the installed Cellpose does
    not have the module itself.
    """

    _here = os.path.dirname(__file__)
    _modules = {
        "cellpose.vit": os.path.join(_here, "cellpose4_vit.py"),
        "cellpose.resnet_torch": os.path.join(
            _here, "cellpose_resnet_torch.py"
        ),
    }

    def find_spec(self, fullname, path=None, target=None):
        vendored = self._modules.get(fullname)
        if vendored is None:
            return None
        return importlib.util.spec_from_file_location(fullname, vendored)


if not any(isinstance(f, _Cellpose3Compat) for f in sys.meta_path):
    sys.meta_path.append(_Cellpose3Compat())


def _patch_biapy_upblock(blocks):
    """Let BiaPy >= 3.7 ``UpBlock`` accept calls written for BiaPy <= 3.6.

    BiaPy 3.7 inserted ``yx_down`` after ``k_size`` in ``UpBlock.__init__``.
    Models built with older BiaPy (e.g. efficient-raccoon) pass ``act`` as
    the 9th positional argument, which then lands in ``yx_down``. Such
    old-style calls get the default ``yx_down=2`` inserted; the layers (and
    so the weights) are the same in both versions.
    """
    up_block = getattr(blocks, "UpBlock", None)
    if up_block is None or getattr(up_block, "_ai4os_compat", False):
        return
    if "yx_down" not in inspect.signature(up_block.__init__).parameters:
        return  # old BiaPy, nothing to adapt
    original_init = up_block.__init__

    @functools.wraps(original_init)
    def __init__(self, *args, **kwargs):
        # args[8] is yx_down (int or 2 ints) in new-style calls, but the
        # activation (str or None) in old-style calls
        if (
            len(args) > 8
            and "yx_down" not in kwargs
            and not isinstance(args[8], (int, tuple, list))
        ):
            args = args[:8] + (2,) + args[8:]
        original_init(self, *args, **kwargs)

    up_block.__init__ = __init__
    up_block._ai4os_compat = True


class _PatchingLoader(importlib.abc.Loader):
    """Run the real loader, then apply a compatibility patch."""

    def __init__(self, loader, patch):
        self._loader = loader
        self._patch = patch

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        self._patch(module)


def _accept_strict(model):
    """Let ``model.load_state_dict`` accept ``strict`` if it does not.

    bioimageio.core always calls ``load_state_dict(state, strict=...)``.
    Some models (e.g. patient-swan) override ``load_state_dict`` without
    that argument. Only such models are changed: the argument is dropped
    for them. Models whose method accepts ``strict`` are left as they are.
    """
    method = model.load_state_dict
    try:
        params = inspect.signature(method).parameters
    except (TypeError, ValueError):
        return
    if "strict" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    ):
        return

    def load_state_dict(state_dict, strict=True):
        return method(state_dict)

    model.load_state_dict = load_state_dict


def _patch_pytorch_backend(module):
    """Make bioimageio.core's state-dict loading use ``_accept_strict``."""
    original = module.load_torch_state_dict
    if getattr(original, "_ai4life_patched", False):
        return

    def load_torch_state_dict(model, *args, **kwargs):
        _accept_strict(model)
        return original(model, *args, **kwargs)

    load_torch_state_dict._ai4life_patched = True
    module.load_torch_state_dict = load_torch_state_dict


class _PostImportPatcher(importlib.abc.MetaPathFinder):
    """Patch library modules right after they are imported."""

    _patches = {
        "biapy.models.blocks": _patch_biapy_upblock,
        "bioimageio.core.backends.pytorch_backend": _patch_pytorch_backend,
    }

    def find_spec(self, fullname, path=None, target=None):
        patch = self._patches.get(fullname)
        if patch is None:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _PatchingLoader(spec.loader, patch)
                return spec
        return None


if not any(isinstance(f, _PostImportPatcher) for f in sys.meta_path):
    sys.meta_path.insert(0, _PostImportPatcher())
if "biapy.models.blocks" in sys.modules:  # imported before ai4life
    _patch_biapy_upblock(sys.modules["biapy.models.blocks"])
if "bioimageio.core.backends.pytorch_backend" in sys.modules:
    _patch_pytorch_backend(
        sys.modules["bioimageio.core.backends.pytorch_backend"]
    )


def _load_v0_5_model(model_name):
    """Load a supported model from the source in filtered_models.json."""
    return utils.load_model_description(model_name)


_TF_RUNNER = os.path.join(os.path.dirname(__file__), "tf_runner.py")


def _runtime_of(model_name):
    """Return the runtime of a model in filtered_models.json.

    ``"tf"`` models run in the separate TensorFlow environment; everything
    else (``"torch"``, ``"onnx"``, or no runtime in older catalogues) runs
    in this process.
    """
    _, entry = utils.get_model_entry(model_name)
    return (entry or {}).get("runtime") or "torch"


def _check_tf_environment():
    if not os.path.exists(config.TF_PYTHON):
        raise RuntimeError(
            "This model needs the TensorFlow environment, but its Python "
            f"was not found at {config.TF_PYTHON} (AI4LIFE_TF_PYTHON). "
            "Install requirements-tf.txt in a separate virtual environment."
        )


def _tf_subprocess_env():
    """Return the environment for the TensorFlow subprocess.

    ``tensorflow[and-cuda]`` installs the CUDA libraries as pip packages
    (``nvidia-*``) inside the TF environment, but TensorFlow only finds them
    on ``LD_LIBRARY_PATH``. Without them it silently runs on the CPU. Their
    ``lib`` folders are added here, for the TF subprocess only, so the
    PyTorch models in this process keep their own CUDA libraries.
    """
    env = dict(os.environ, TF_FORCE_GPU_ALLOW_GROWTH="true")
    # Not resolved: the venv's python is a symlink to the system python.
    venv = os.path.dirname(os.path.dirname(config.TF_PYTHON))
    pattern = os.path.join(
        venv, "lib", "python3*", "site-packages", "nvidia", "*", "lib"
    )
    cuda_libs = sorted(glob.glob(pattern))
    if cuda_libs:
        existing = env.get("LD_LIBRARY_PATH")
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            cuda_libs + ([existing] if existing else [])
        )
    return env


def _predict_in_tf_environment(model_name, sample, blocksize_parameter):
    """Run the prediction in the TensorFlow environment, in a child process.

    Returns an object with ``members`` (output id -> Tensor), as the API
    expects from ``bioimageio.core.predict``.
    """
    _check_tf_environment()
    _, entry = utils.get_model_entry(model_name)
    source = (entry or {}).get("source") or model_name.split(" ", 1)[0]

    with tempfile.TemporaryDirectory() as work_dir:
        members = {}
        for i, (member_id, tensor) in enumerate(sample.members.items()):
            file_name = f"input_{i}.npy"
            data = tensor.data
            np.save(
                os.path.join(work_dir, file_name),
                np.asarray(getattr(data, "values", data)),
                allow_pickle=False,
            )
            members[str(member_id)] = {
                "file": file_name,
                "dims": [str(dim) for dim in tensor.dims],
            }
        with open(os.path.join(work_dir, "inputs.json"), "w") as f:
            json.dump(
                {
                    "members": members,
                    "blocksize_parameter": blocksize_parameter,
                },
                f,
            )

        env = _tf_subprocess_env()
        # Fixed command (configured Python + bundled script), no shell.
        process = subprocess.run(  # nosec B603
            [config.TF_PYTHON, _TF_RUNNER, str(source), work_dir],
            env=env,
            capture_output=True,
            text=True,
        )
        if process.returncode != 0:
            logger.error(
                "TensorFlow runner output:\n%s", process.stderr[-5000:]
            )
            error_file = os.path.join(work_dir, "error.json")
            if os.path.exists(error_file):
                with open(error_file) as f:
                    error = json.load(f)
                # ValueError keeps the blocked-prediction fallback in
                # predict() working.
                if error["type"] == "ValueError":
                    raise ValueError(error["message"])
                raise RuntimeError(f"{error['type']}: {error['message']}")
            raise RuntimeError(
                "The TensorFlow runner failed (exit code "
                f"{process.returncode}): {process.stderr[-500:]}"
            )

        with open(os.path.join(work_dir, "outputs.json")) as f:
            outputs = json.load(f)["members"]
        return types.SimpleNamespace(
            members={
                member_id: Tensor.from_numpy(
                    np.load(os.path.join(work_dir, spec["file"])),
                    dims=spec["dims"],
                )
                for member_id, spec in outputs.items()
            }
        )


def _fill_missing_inputs(model, input_ids, input_data):
    """Give required inputs that the user did not provide a value.

    Some models need inputs besides the image (e.g. nice-peacock's
    ``t_for_conv`` and ``t_for_fc``), which the form cannot ask for. Their
    test tensors from the model description are used instead.
    """
    missing = [
        member_id
        for member_id, ipt in zip(input_ids, model.inputs)
        if member_id not in input_data and not getattr(ipt, "optional", False)
    ]
    if not missing:
        return
    test_sample = get_test_input_sample(model)
    for member_id in missing:
        logger.warning(
            "No value given for input '%s': using its test tensor.",
            member_id,
        )
        input_data[member_id] = test_sample.members[member_id]


# Weight formats of the main environment, in bioimageio.core's order.
TORCH_WEIGHT_FORMATS = ("pytorch_state_dict", "torchscript", "onnx")


def _weight_formats(model):
    """Return the main-environment weight formats the model provides."""
    weights = getattr(model, "weights", None)
    return [
        f for f in TORCH_WEIGHT_FORMATS
        if getattr(weights, f, None) is not None
    ]


def _predict_with(model, sample, blocksize_parameter, weights_format=None):
    """Predict, optionally with a given weight format.

    Preprocessing changes the sample in place, so each attempt gets
    its own copy.
    """
    sample = copy.deepcopy(sample)
    kwargs = {}
    if blocksize_parameter is not None:
        kwargs["blocksize_parameter"] = blocksize_parameter
    if weights_format is None:
        return predict_(model=model, inputs=sample, **kwargs)
    with create_prediction_pipeline(
        model, weights_format=weights_format
    ) as pipeline:
        return predict_(model=pipeline, inputs=sample, **kwargs)


# Models whose default weights fail but whose other weights pass
# BioImage.IO's own test: try that format first, for these models only.
PREFERRED_WEIGHT_FORMATS = {
    # pytorch_state_dict fails (tensor size mismatch, then a time-out);
    # `bioimageio test gorgeous-eagle --weight-format torchscript` passes.
    "gorgeous-eagle": "torchscript",
}


def _try_weight_formats(model, sample, blocksize_parameter, model_name=None):
    """Predict with the default weights, then with each other format.

    A format in ``PREFERRED_WEIGHT_FORMATS`` is tried first instead.
    """
    formats = _weight_formats(model)
    # The name may carry the model's icon, e.g. "gorgeous-eagle 🦅".
    nickname = str(model_name).split()[0] if model_name else None
    preferred = PREFERRED_WEIGHT_FORMATS.get(nickname)
    if preferred in formats:
        attempts = [preferred] + [f for f in formats if f != preferred]
    else:
        # None: bioimageio.core picks the format (normally formats[0]).
        attempts = [None] + formats[1:]
    first_error = None
    for weights_format in attempts:
        try:
            result = _predict_with(
                model, sample, blocksize_parameter, weights_format
            )
        except Exception as error:
            if len(attempts) < 2:
                raise
            if first_error is None:
                first_error = error
            logger.warning(
                "Prediction with %s weights failed (%s).",
                weights_format or "default",
                error,
            )
            continue
        if weights_format is not None:
            logger.info(
                "Prediction succeeded with %s weights.", weights_format
            )
        return result
    raise first_error


def _run_prediction(model_name, model, sample, blocksize_parameter=None):
    """Predict with ``bioimageio.core``, in the model's runtime.

    If prediction fails with the default weights, the model's other
    weight formats are tried in turn. If tiled prediction still fails,
    the whole image is predicted at once, without tiling.
    """
    if _runtime_of(model_name) == "tf":
        return _predict_in_tf_environment(
            model_name, sample, blocksize_parameter
        )
    try:
        return _try_weight_formats(
            model, sample, blocksize_parameter, model_name
        )
    except Exception as error:
        if blocksize_parameter is None:
            raise
        logger.warning(
            "Tiled prediction failed (%s); predicting without tiling.",
            error,
        )
        try:
            return _try_weight_formats(model, sample, None, model_name)
        except Exception:
            raise error


def check_gpu(model_name):
    """Raise a clear error if a GPU-only model runs without a CUDA GPU."""
    _, entry = utils.get_model_entry(model_name)
    if gpu_models.requires_gpu(entry) and not torch.cuda.is_available():
        raise RuntimeError(
            f"The model {model_name} needs an NVIDIA GPU (CUDA), but none "
            "is available. Please deploy it with a GPU."
        )


def warm(**kwargs):
    """Main/public method to start up the model"""
    check_gpu(config.MODEL_NAME)
    if _runtime_of(config.MODEL_NAME) == "tf":
        _check_tf_environment()
    utils.load_models(config.MODEL_NAME, perform_io_checks=True)


def predict(model_name, **options):
    """Main/public method to perform prediction"""
    check_gpu(model_name)
    model = _load_v0_5_model(model_name)
    input_output_info = utils.get_model_io_info(model)
    input_ids = list(get_member_ids(model.inputs))
    output_ids = set(get_member_ids(model.outputs))
    input_data = {}

    if len(input_ids) == 1:
        with tempfile.TemporaryDirectory() as tmpdir:
            id = input_ids[0]
            input_data[id], missing_axes = utils._copy_file_to_tmpdir(
                options["input_file"], tmpdir, input_output_info
            )
            # 3D models grow in z, y and x at once, so a large block size
            # quickly needs tens of GB of memory. Use the largest block that
            # stays under a size limit for them.
            has_z = any(str(a.id) == "z" for a in model.inputs[0].axes)
            blocksize_parameter = (
                _choose_3d_blocksize(model) if has_z else 10
            )
            input_block_shape = model.get_tensor_sizes(
                get_ns(blocksize_parameter, model), batch_size=1
            ).inputs
            print(f"the target_tensor is {input_block_shape}")
            if "z" in missing_axes:
                raise ValueError(
                    "This model needs a 3D image as input, but "
                    "a 2D image is given."
                )
            input_tensor = Tensor.from_numpy(
                input_data[id], dims=model.inputs[0].axes
            )
            print(f"the input_tensor is {input_tensor.shape_tuple}")

            padded_input = input_tensor.pad_to(input_block_shape[id])
            print(f"the pad input is {padded_input.shape_tuple}")
            input_data_pad = {}
            input_data_pad[id] = padded_input
            sample = create_sample_for_model(
                model, inputs=input_data_pad, sample_id="sample_"
            )

            # bioimageio.core 0.11 can produce empty blocks for the blocked
            # prediction of some models (e.g. Cellpose, empanada): with one
            # block the result is empty, with several blocks it raises
            # "block with members [] does not overlap with sample members".
            # In both cases, predict the whole image at once instead.
            try:
                result = _run_prediction(
                    model_name,
                    model,
                    sample,
                    blocksize_parameter=blocksize_parameter,
                )
                blocked_ok = bool(result.members)
            except ValueError as err:
                if "does not overlap" not in str(err):
                    raise
                blocked_ok = False
            if not blocked_ok:
                # A new sample is needed: preprocessing changes the sample
                # in place.
                logger.warning(
                    "Blocked prediction returned no outputs, "
                    "predicting without blocking."
                )
                sample = create_sample_for_model(
                    model, inputs=input_data_pad, sample_id="sample_"
                )
                result = _run_prediction(model_name, model, sample)
            return (result, output_ids, input_data[id])
    else:

        options_input = [
            "input_file",
            "box_prompts",
            "point_prompts",
            "point_labels",
            "mask_prompts",
            "embeddings",
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            for id, option in zip(input_ids, options_input):

                # The first input is always the uploaded file, whatever the
                # model calls it (SAM models call it "image").
                is_file = option == "input_file" or id in [
                    "image",
                    "mask_prompts",
                    "embeddings",
                ]
                if is_file and options.get(option):

                    input_data[id], _ = utils._copy_file_to_tmpdir(
                        options[option], tmpdir, input_output_info
                    )
                    input_data[id] = input_data[id].astype(np.float32)

                elif options.get(option) is not None:
                    input_data[id] = np.array(options[option])
                    print(f"the shape of array {id} is {input_data[id].shape}")

                if (
                    "box_prompts" in input_data
                    and "mask_prompts" in input_data
                ):
                    # Example input shapes
                    box_prompts = input_data[
                        "box_prompts"
                    ]  # Shape: (1, num_boxes, 4)
                    mask_prompts = input_data[
                        "mask_prompts"
                    ]  # Shape: (1, num_masks, height, width)

                    # Check if padding is needed
                    if mask_prompts.shape[1] < box_prompts.shape[1]:
                        num_boxes = box_prompts.shape[1]
                        num_masks = mask_prompts.shape[1]

                        # Calculate how many masks to pad
                        pad_size = num_boxes - num_masks

                        # Create a zero array to pad with
                        padding = np.zeros(
                            (
                                mask_prompts.shape[0],
                                pad_size,
                                mask_prompts.shape[2],
                                mask_prompts.shape[3],
                                mask_prompts.shape[4],
                            )
                        )
                        print("the pading shape is ", padding.shape)
                        # Concatenate the zero array to mask_prompts
                        print("the mask shape is ", mask_prompts.shape)
                        mask_prompts = np.concatenate(
                            (mask_prompts, padding), axis=1
                        )

                    # Update the input data
                    input_data["mask_prompts"] = mask_prompts
            _fill_missing_inputs(model, input_ids, input_data)
            sample = create_sample_for_model(
                model, inputs=input_data, sample_id="sample_"
            )
            input_data = sample.members[input_ids[0]].data
            print("input shape is", input_data.shape)

            axes = input_output_info["inputs"][0]["axis"]
            if len(axes) != len(input_data.shape):
                raise ValueError(
                    "This model supports input image with "
                    f"dimensions {len(axes)}, but you input an "
                    "image with dimensions {len(input_data.shape)}."
                )

            # blocksize_parameter is not working with sam model
            return (
                _run_prediction(model_name, model, sample),
                output_ids,
                input_data,
            )


def get_ns(n: int, model):
    return {
        (t.id, a.id): n
        for t in model.inputs
        for a in t.axes
        if isinstance(a.size, v0_5.ParameterizedSize)
    }


def _choose_3d_blocksize(model, max_voxels=2_500_000, max_n=10):
    """Largest block size whose input block stays under ``max_voxels``.

    Very small blocks are slow for models with a large halo (most of each
    block is border that is thrown away), very large blocks need too much
    memory. E.g. impartial-shrimp gets 1, loyal-ant gets 3.
    """
    input_id = model.inputs[0].id
    for n in range(max_n, 0, -1):
        sizes = model.get_tensor_sizes(get_ns(n, model), batch_size=1).inputs
        voxels = 1
        for axis_id, size in sizes[input_id].items():
            if str(axis_id) in ("z", "y", "x"):
                voxels *= size
        if voxels <= max_voxels:
            return n
    return 1


if __name__ == "__main__":
    from deepaas.model.v2.wrapper import UploadedFile

    model_name = "affectionate-cow \ud83d\udc04"
    options = {}
    path = "/home/se1131/ai4life_project/ai4life/data/affectionate-cow.npy"
    file_extension = os.path.splitext(path)[1]
    options["input_file"] = UploadedFile(
        "files",
        path,
        "application/octet-stream",
        f"files{file_extension}",
    )
    predict(model_name, **options)
