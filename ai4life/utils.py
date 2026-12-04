"""Package to create datasets, pipelines and other utilities.

You can use this module for example, to write all the functions needed to
operate the methods defined at `__init__.py` or in your scripts.

All functions here are optional and you can add or remove them as you need.
"""

import logging
from pathlib import Path
import numpy as np
from ai4life import config
import json
from bioimageio.spec.model import v0_5
from bioimageio.core import load_description
import os
from typing import List, Tuple
import shutil
import imghdr
from typing_extensions import assert_never
from bioimageio.core.io import load_image
from bioimageio.core.axis import AxisId
from imageio.v3 import imread

logger = logging.getLogger(__name__)
logger.setLevel(config.LOG_LEVEL)


class CustomEncoder(json.JSONEncoder):
    def default(self, obj):
        # Handle the case if the object type is unknown or non-serializable
        return str(obj)


FILTERED_MODELS_FILE = "filtered_models.json"


def read_filtered_models(path=None):
    """Return the supported models stored in filtered_models.json."""
    if path is None:
        path = os.path.join(config.MODELS_PATH, FILTERED_MODELS_FILE)
    with open(path, "r") as file:
        return json.load(file)


def get_model_entry(model_name, models=None):
    """Find a model in filtered_models.json.

    ``model_name`` can be the full key (``"affable-shark 🦈"``) or only the
    nickname (``"affable-shark"``). Returns ``(key, entry)``, or
    ``(None, None)`` if the model is not listed.
    """
    if models is None:
        models = read_filtered_models()
    if model_name in models:
        return model_name, models[model_name]
    nickname = model_name.split(" ", 1)[0]
    for key, entry in models.items():
        if nickname in (
            key.split(" ", 1)[0],
            entry.get("nickname"),
            entry.get("id"),
        ):
            return key, entry
    return None, None


# Load every description as v0.5: older (v0.4) ones are updated by
# bioimageio.spec, as in the filter (TARGET_FORMAT_VERSION there).
FORMAT_VERSION = "0.5"


def load_model_description(model_name, perform_io_checks=False, models=None):
    """Load the v0.5 description of a supported model.

    The model is loaded from the ``source`` URL stored in
    filtered_models.json. If the model is not listed there (or has no
    ``source``), it is loaded by its nickname instead. A v0.4 description
    is updated to v0.5.
    """
    _, entry = get_model_entry(model_name, models)
    source = (entry or {}).get("source") or model_name.split(" ", 1)[0]
    model = load_description(
        source,
        format_version=FORMAT_VERSION,
        perform_io_checks=perform_io_checks,
    )
    if not isinstance(model, v0_5.ModelDescr):
        logger.error(
            "Validation summary for %s:\n%s",
            model_name,
            getattr(model, "validation_summary", ""),
        )
        raise ValueError(
            f"Model '{model_name}' could not be loaded as a valid v0.5 "
            f"model from {source} (got {type(model).__name__})."
        )
    return model


def load_models(models_name, path=None, perform_io_checks=False):
    """Load a model and store its metadata in model_meta.json.

    ``path`` is the filtered_models.json to look the model up in
    (default: the one in ``config.MODELS_PATH``).
    Returns True if the model has a single input.
    """
    models = read_filtered_models(path)
    _, model_entry = get_model_entry(models_name, models)
    if model_entry is None:
        model_entry = {"id": models_name.split(" ", 1)[0]}

    model = load_model_description(
        models_name, perform_io_checks=perform_io_checks, models=models
    )
    model_io_info = get_model_io_info(model)

    # Convert non-serializable fields to serializable format
    serializable_io_info = {
        key: (value.__dict__ if hasattr(value, "__dict__") else value)
        for key, value in model_io_info.items()
    }

    combined_entry = {**model_entry, **serializable_io_info}
    print(f"The model '{model.name}' has been correctly loaded.")

    names_output_json = os.path.join(config.MODELS_PATH, "model_meta.json")
    with open(names_output_json, "w") as names_file:
        json.dump(
            combined_entry,
            names_file,
            indent=4,
            cls=CustomEncoder,
        )

    return len(model_io_info["inputs"]) == 1


def _referenced_size(size_ref, inputs_by_id, depth):
    """Return (min, step) of the axis a ``SizeReference`` points to.

    E.g. gorgeous-eagle sizes one input's z axis by the z axis of its
    ``raw`` input. The offset is added to the minimum. Returns
    ``(None, None)`` if the referenced axis is not an input axis.
    """
    tensor = (inputs_by_id or {}).get(str(size_ref.tensor_id))
    axis = next(
        (
            a
            for a in getattr(tensor, "axes", [])
            if str(a.id) == str(size_ref.axis_id)
        ),
        None,
    )
    if axis is None or depth > 5:
        return None, None
    ref_min, ref_step = _axis_min_step(axis, inputs_by_id, depth + 1)
    if ref_min is None:
        return None, None
    return ref_min + (size_ref.offset or 0), ref_step


def _axis_min_step(axis, inputs_by_id=None, depth=0):
    """Return (min, step) of one input axis."""
    axis_size = axis["size"] if isinstance(axis, dict) else axis.size

    if isinstance(axis_size, dict):
        if "min" in axis_size and "step" in axis_size:
            return axis_size["min"], axis_size["step"]
        raise NotImplementedError(f"Can't handle axes like '{axis}' yet")
    if isinstance(axis_size, v0_5.ParameterizedSize):
        return axis_size.min, axis_size.step
    if isinstance(axis_size, int):
        return axis_size, 0
    if axis_size is None:
        return 1, 0
    if isinstance(axis_size, v0_5.SizeReference):
        return _referenced_size(axis_size, inputs_by_id, depth)
    assert_never(axis_size)


def _process_v0_5_input(
    input_descr, inputs_by_id=None
) -> Tuple[List[int], List[int]]:
    """
    Process v0.5 input descriptor to extract shape information.

    Args:
        input_descr: Input descriptor object or dict
        inputs_by_id: all input descriptors of the model by id, to resolve
            axes whose size refers to another input's axis

    Returns:
        Tuple of (min_shape, step) lists
    """
    min_shape, step = [], []

    axes = (
        input_descr["axes"]
        if isinstance(input_descr, dict)
        else input_descr.axes
    )

    for axis in axes:
        axis_min, axis_step = _axis_min_step(axis, inputs_by_id)
        min_shape.append(axis_min)
        step.append(axis_step)

    return min_shape, step


def get_model_io_info(model):
    model_info = {
        "model name": model.name,
        "inputs": [],
        "outputs": [],
    }

    inputs_by_id = {str(ipt.id): ipt for ipt in model.inputs}
    for ipt in model.inputs:
        min_shape, step = _process_v0_5_input(ipt, inputs_by_id)
        input_info = {
            "id": getattr(ipt, "id", None) or getattr(ipt, "name", None),
            "axis": ipt.axes,
            "shape": "The input shape for the model requires a minimum "
            f"size of {min_shape} and can increase by {step}",
            "data_description": getattr(ipt, "data", None),
            "test_tensor": (
                getattr(ipt, "test_tensor", None).source.absolute()
                if getattr(ipt, "test_tensor", None)
                else None
            ),
        }
        model_info["inputs"].append(input_info)

    # Collect output information
    for out in model.outputs:
        output_info = {
            "id": getattr(out, "id", None) or getattr(out, "name", None),
            "axes": out.axes,
            "data_description": getattr(out, "data", None),
            "test_tensor": (
                getattr(out, "test_tensor", None).source.absolute()
                if getattr(out, "test_tensor", None)
                else None
            ),
            "postprocessing": (
                [p for p in out.postprocessing]
                if getattr(out, "postprocessing", None)
                and len(out.postprocessing) > 1
                else None
            ),
        }
        model_info["outputs"].append(output_info)

    return model_info


def _copy_file_to_tmpdir(file, tmpdir, input_output_info):
    """Helper function to copy a file to a temporary directory"""
    """ and return the file path or image array."""
    # Copy file to temporary directory
    file_path = Path(tmpdir) / file.original_filename
    shutil.copy(file.filename, file_path)

    array = load_image(file_path)
    print(f"the shape of the array is {array.shape}")
    image_type = check_image_type(file_path)

    array_dim = _interprete_array_wo_known_axes(array)
    print(f"the array_dim is {array_dim}")
    axes_dim = input_output_info["inputs"][0]["axis"]
    axes_ids = (axis.id for axis in axes_dim)
    missing_axes = tuple(a for a in axes_ids if a not in array_dim)
    print(f"the missing axes are {missing_axes}")
    info, position, num_ch = check_channel_position(
        input_output_info["inputs"]
    )
    if image_type:

        if num_ch == 1:
            array = imread(file_path, mode="L")
        elif info:
            array = np.moveaxis(array, -1, position - 1)
            print(f"input array has shape {array.shape}")

    return array, missing_axes


def check_image_type(filename):
    image_type = imghdr.what(filename)
    if image_type in ["jpeg", "jpg", "png"]:
        return True

    else:
        return False


def check_channel_position(input_info):
    """
    Check if 'channels' exists in axes and determine its position

    Args:
        input_info: Dictionary containing model input information

    Returns:
        tuple: (bool, str) - (whether channels exists, position description)
    """
    # print(input_info)
    axes = input_info[0]["axis"]

    # Check if any axis has 'channels' name
    has_channels = any("channel" in str(axis).lower() for axis in axes)

    if not has_channels:
        return False, None, 0

    # Find position of channels
    for idx, axis in enumerate(axes):
        if "channel" in str(axis).lower():
            print(f"the channel pisition is {idx}")
            if hasattr(axis, "channel_names"):
                channel_names = axis.channel_names
                num_channels = len(channel_names)
            return True, idx, num_channels

    return False, "channels not found"


def _interprete_array_wo_known_axes(array):
    ndim = array.ndim
    if ndim == 2:
        current_axes = (
            v0_5.SpaceInputAxis(id=AxisId("y"), size=array.shape[0]),
            v0_5.SpaceInputAxis(id=AxisId("x"), size=array.shape[1]),
        )
    elif ndim == 3 and any(s <= 3 for s in array.shape):
        current_axes = (
            v0_5.ChannelAxis(
                channel_names=[
                    v0_5.Identifier(f"channel{i}")
                    for i in range(array.shape[0])
                ]
            ),
            v0_5.SpaceInputAxis(id=AxisId("y"), size=array.shape[1]),
            v0_5.SpaceInputAxis(id=AxisId("x"), size=array.shape[2]),
        )
    elif ndim == 3:
        current_axes = (
            v0_5.SpaceInputAxis(id=AxisId("z"), size=array.shape[0]),
            v0_5.SpaceInputAxis(id=AxisId("y"), size=array.shape[1]),
            v0_5.SpaceInputAxis(id=AxisId("x"), size=array.shape[2]),
        )
    elif ndim == 4:
        current_axes = (
            v0_5.ChannelAxis(
                channel_names=[
                    v0_5.Identifier(f"channel{i}")
                    for i in range(array.shape[0])
                ]
            ),
            v0_5.SpaceInputAxis(id=AxisId("z"), size=array.shape[1]),
            v0_5.SpaceInputAxis(id=AxisId("y"), size=array.shape[2]),
            v0_5.SpaceInputAxis(id=AxisId("x"), size=array.shape[3]),
        )
    elif ndim == 5:
        current_axes = (
            v0_5.BatchAxis(),
            v0_5.ChannelAxis(
                channel_names=[
                    v0_5.Identifier(f"channel{i}")
                    for i in range(array.shape[1])
                ]
            ),
            v0_5.SpaceInputAxis(id=AxisId("z"), size=array.shape[2]),
            v0_5.SpaceInputAxis(id=AxisId("y"), size=array.shape[3]),
            v0_5.SpaceInputAxis(id=AxisId("x"), size=array.shape[4]),
        )
    else:
        raise ValueError(f"Could not guess an axis mapping for {array.shape}")

    return tuple(a.id for a in current_axes)


if __name__ == "__main__":

    model_name = "10.5281/zenodo.13219987"
    model = load_description(model_name)
    input_output_info = get_model_io_info(model)
    check_channel_position(input_output_info["inputs"])
    image_path = "/home/se1131/cat1.jpg"
    array = imread(image_path, mode="L")
    print(array.shape)
