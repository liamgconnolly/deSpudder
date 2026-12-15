"""An OpenVINO compiled model behind onnxruntime's InferenceSession interface (run, get_inputs, get_outputs), so bench
code that takes a session (gestures.Oracle, camera_probe.decode_faces on named outputs) runs on the NPU unchanged."""
import os
import types
from pathlib import Path

os.environ["OPENVINO_TELEMETRY_OPTOUT"] = "1"  # before openvino loads: no usage telemetry from the laptop

import numpy as np
import openvino as ov

CORE = ov.Core()


def compile_model(model: Path, device: str, cache_dir: Path | None = None) -> ov.CompiledModel:
    """FP16 latency-mode compile (the plan's fixed settings; CPU stays fp32). cache_dir None = no model cache."""
    config = {"PERFORMANCE_HINT": "LATENCY"} | ({} if device == "CPU" else {"INFERENCE_PRECISION_HINT": "f16"})
    if cache_dir is not None:
        config["CACHE_DIR"] = str(cache_dir)
    return CORE.compile_model(str(model), device, config)


def port_name(port) -> str:
    """The ONNX tensor name of a port: get_any_name() can return a numeric alias instead (e.g. '291' for 'cls_8')."""
    names = sorted(port.get_names(), key=lambda n: (n.isdigit(), n))
    return names[0] if names else port.get_any_name()


def execution_devices(compiled: ov.CompiledModel) -> list[str]:
    return list(compiled.get_property("EXECUTION_DEVICES"))


class OVSession:
    def __init__(self, model: Path, device: str, cache_dir: Path | None = None):
        self.compiled = compile_model(model, device, cache_dir)
        self.request = self.compiled.create_infer_request()
        self._inputs = [types.SimpleNamespace(name=port_name(p), shape=list(p.get_partial_shape().to_shape()))
                        for p in self.compiled.inputs]
        self._outputs = [types.SimpleNamespace(name=port_name(p)) for p in self.compiled.outputs]

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return self._outputs

    def run(self, output_names, feeds: dict) -> list[np.ndarray]:
        res = self.request.infer({k: np.ascontiguousarray(v, np.float32) for k, v in feeds.items()})
        outs = [np.array(res[p]) for p in self.compiled.outputs]
        if output_names is None:
            return outs
        names = [o.name for o in self._outputs]
        return [outs[names.index(n)] for n in output_names]
