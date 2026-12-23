"""
Worker that runs Hailo's SD 1.5 UNet and image decoder on a Hailo-10H for the hailo-image backend, over stdin and stdout.

It runs in its own Python 3.12 environment with HailoRT's hailo_platform, so it imports only numpy and hailo_platform.
Each message is a little-endian 8-byte length followed by an npz archive. After loading, the worker sends load_seconds,
then answers each request, which names its model under "kind" and holds one array per input with the frames on the first
axis, with the stacked outputs and the device seconds.
"""

import io
import struct
import sys
import time

import numpy as np

from pathlib import Path
from typing import Any

from hailo_platform import FormatType, HailoSchedulingAlgorithm, VDevice  # pyright: ignore[reportMissingImports]


TIMEOUT_MILLISECONDS = 60000  # Longest wait for one batch on the device
UNET_FILE = "sd_1_5_unet.hef"  # UNet with a batch of two, for the negative and positive prompts
DECODER_FILE = "ip_adapter_faces_sd1_5_decoder.hef"  # Image decoder from a 64x64x4 latent to 512x512 RGB


class DeviceModel:
    """
    One HEF configured on the device with float32 inputs and outputs, at a fixed batch size.
    """

    def __init__(self, vdevice: VDevice, hef: Path, batch: int) -> None:
        """
        Configure the HEF on the device, where it stays until the worker ends.
        """
        self._model = vdevice.create_infer_model(str(hef))
        self._model.set_batch_size(batch)
        for stream in (*self._model.inputs, *self._model.outputs):
            stream.set_format_type(FormatType.FLOAT32)
        self.inputs = [stream.name for stream in self._model.inputs]  # Input stream names, matched by their last part
        self._output_name = self._model.outputs[0].name
        self._output_shape = tuple(self._model.outputs[0].shape)
        self._context = self._model.configure()
        self._configured = self._context.__enter__()

    def run(self, frames: list[dict[str, np.ndarray]]) -> np.ndarray:
        """
        Run one frame per binding, each a dict from input name suffix to array, and return the stacked outputs.
        """
        bindings_list, outputs = [], []
        for frame in frames:
            output = np.empty(self._output_shape, np.float32)
            bindings = self._configured.create_bindings(output_buffers={self._output_name: output})
            for name in self.inputs:
                bindings.input(name).set_buffer(np.ascontiguousarray(frame[name.split("/")[-1]], np.float32))
            bindings_list.append(bindings)
            outputs.append(output)
        self._configured.run(bindings_list, TIMEOUT_MILLISECONDS)
        return np.stack(outputs)


def read_message() -> dict[str, np.ndarray] | None:
    """
    Read one length-prefixed npz message from stdin, or None once stdin closes.
    """
    header = sys.stdin.buffer.read(8)
    if len(header) < 8:
        return None

    (length,) = struct.unpack("<Q", header)
    with np.load(io.BytesIO(sys.stdin.buffer.read(length)), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def write_message(**arrays: Any) -> None:
    """
    Write one length-prefixed npz message to stdout.
    """
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    sys.stdout.buffer.write(struct.pack("<Q", buffer.tell()) + buffer.getvalue())
    sys.stdout.buffer.flush()


def main() -> None:
    """
    Configure the UNet and decoder from the HEF folder given as the only argument, then answer requests until stdin closes.
    """
    # Only the UNet and the decoder fit on the device together, so the text encoder runs on the host.
    folder = Path(sys.argv[1])
    params = VDevice.create_params()
    params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
    vdevice = VDevice(params)
    started = time.monotonic()
    models = {"unet": DeviceModel(vdevice, folder / UNET_FILE, 2), "decode": DeviceModel(vdevice, folder / DECODER_FILE, 1)}
    write_message(load_seconds=np.float64(time.monotonic() - started))

    # Each request names its model, with one array per input and the frames on the first axis.
    while (message := read_message()) is not None:
        kind = str(message.pop("kind"))
        count = next(iter(message.values())).shape[0]
        frames = [{key: value[index] for key, value in message.items()} for index in range(count)]
        started = time.monotonic()
        output = models[kind].run(frames)
        write_message(output=output, seconds=np.float64(time.monotonic() - started))


if __name__ == "__main__":
    main()
