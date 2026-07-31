"""ONNX Runtime and TensorRT inference backends for fixed-shape K1 models."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile
from typing import Protocol

import numpy as np


class ArrayRunner(Protocol):
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]

    def run(self, values: np.ndarray) -> np.ndarray:
        """Run one fixed batch and return a CPU float32 vector."""


class OnnxRuntimeRunner:
    """Reference backend used for numerical validation and development hosts."""

    def __init__(
        self,
        model_path: Path,
        expected_input_dim: int,
        expected_output_dim: int,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError(
                "onnxruntime backend requested but the Python package is unavailable"
            ) from error

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path.resolve()),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        model_input = self.session.get_inputs()[0]
        model_output = self.session.get_outputs()[0]
        self.input_name = model_input.name
        self.output_name = model_output.name
        self.input_shape = tuple(model_input.shape)
        self.output_shape = tuple(model_output.shape)
        _validate_shapes(
            model_path,
            self.input_shape,
            self.output_shape,
            expected_input_dim,
            expected_output_dim,
        )

    def run(self, values: np.ndarray) -> np.ndarray:
        values = _validate_input(values, self.input_shape[1])
        output = self.session.run(
            [self.output_name],
            {self.input_name: values[None, :]},
        )[0]
        return np.asarray(output[0], dtype=np.float32)


class TensorRTRunner:
    """Build, cache, and execute a fixed-shape ONNX model with TensorRT 10."""

    def __init__(
        self,
        model_path: Path,
        expected_input_dim: int,
        expected_output_dim: int,
        *,
        cache_dir: Path,
        precision: str = "fp32",
        workspace_bytes: int = 1 << 30,
    ) -> None:
        try:
            import tensorrt as trt
            import torch
        except ImportError as error:
            raise RuntimeError(
                "TensorRT backend requires both the tensorrt and torch Python packages"
            ) from error

        if not torch.cuda.is_available():
            raise RuntimeError("TensorRT backend requested but torch cannot access CUDA")
        if precision not in ("fp32", "fp16"):
            raise ValueError("TensorRT precision must be fp32 or fp16")
        if not hasattr(trt.IExecutionContext, "execute_async_v3"):
            raise RuntimeError("the K1 runtime requires the TensorRT 10 tensor API")

        self.trt = trt
        self.torch = torch
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.model_path = model_path.resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        engine_path = self._engine_path(cache_dir, precision)
        if engine_path.is_file():
            serialized = engine_path.read_bytes()
        else:
            serialized = self._build_engine(precision, workspace_bytes)
            _atomic_write(engine_path, serialized)

        self.engine = self.runtime.deserialize_cuda_engine(serialized)
        if self.engine is None:
            raise RuntimeError(f"failed to deserialize TensorRT engine: {engine_path}")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("failed to create a TensorRT execution context")

        inputs: list[str] = []
        outputs: list[str] = []
        for index in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(index)
            mode = self.engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                inputs.append(name)
            elif mode == trt.TensorIOMode.OUTPUT:
                outputs.append(name)
        if len(inputs) != 1 or len(outputs) != 1:
            raise RuntimeError(
                f"expected one TensorRT input/output, got {inputs=} {outputs=}"
            )
        self.input_name = inputs[0]
        self.output_name = outputs[0]
        self.input_shape = tuple(self.engine.get_tensor_shape(self.input_name))
        self.output_shape = tuple(self.engine.get_tensor_shape(self.output_name))
        _validate_shapes(
            self.model_path,
            self.input_shape,
            self.output_shape,
            expected_input_dim,
            expected_output_dim,
        )

        input_dtype = _torch_dtype(trt, torch, self.engine.get_tensor_dtype(self.input_name))
        output_dtype = _torch_dtype(
            trt,
            torch,
            self.engine.get_tensor_dtype(self.output_name),
        )
        self.input_tensor = torch.empty(self.input_shape, dtype=input_dtype, device="cuda")
        self.output_tensor = torch.empty(self.output_shape, dtype=output_dtype, device="cuda")
        self.context.set_tensor_address(self.input_name, self.input_tensor.data_ptr())
        self.context.set_tensor_address(self.output_name, self.output_tensor.data_ptr())

    def _engine_path(self, cache_dir: Path, precision: str) -> Path:
        digest = hashlib.sha256(self.model_path.read_bytes()).hexdigest()[:16]
        version = str(self.trt.__version__).replace(".", "_")
        return cache_dir / f"{self.model_path.stem}-{digest}-trt{version}-{precision}.plan"

    def _build_engine(self, precision: str, workspace_bytes: int) -> bytes:
        trt = self.trt
        builder = trt.Builder(self.logger)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        )
        parser = trt.OnnxParser(network, self.logger)
        if not parser.parse(self.model_path.read_bytes()):
            details = "; ".join(
                str(parser.get_error(index)) for index in range(parser.num_errors)
            )
            raise RuntimeError(f"TensorRT failed to parse {self.model_path}: {details}")

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_bytes))
        if precision == "fp16":
            if not builder.platform_has_fast_fp16:
                raise RuntimeError("FP16 was requested but this platform has no fast FP16")
            config.set_flag(trt.BuilderFlag.FP16)

        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError(f"TensorRT failed to build {self.model_path}")
        return bytes(serialized)

    def run(self, values: np.ndarray) -> np.ndarray:
        values = _validate_input(values, self.input_shape[1])
        source = self.torch.from_numpy(values).to(
            device=self.input_tensor.device,
            dtype=self.input_tensor.dtype,
        )
        self.input_tensor[0].copy_(source)
        stream = self.torch.cuda.current_stream()
        if not self.context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execute_async_v3 returned false")
        stream.synchronize()
        return (
            self.output_tensor[0]
            .detach()
            .to(device="cpu", dtype=self.torch.float32)
            .numpy()
            .copy()
        )


def create_runner(
    backend: str,
    model_path: Path,
    expected_input_dim: int,
    expected_output_dim: int,
    *,
    engine_cache_dir: Path,
    precision: str,
) -> ArrayRunner:
    if backend == "onnxruntime":
        return OnnxRuntimeRunner(
            model_path,
            expected_input_dim,
            expected_output_dim,
        )
    if backend == "tensorrt":
        return TensorRTRunner(
            model_path,
            expected_input_dim,
            expected_output_dim,
            cache_dir=engine_cache_dir,
            precision=precision,
        )
    raise ValueError(f"unsupported inference backend: {backend}")


def _validate_shapes(
    model_path: Path,
    input_shape: tuple[int, ...],
    output_shape: tuple[int, ...],
    expected_input_dim: int,
    expected_output_dim: int,
) -> None:
    if input_shape != (1, expected_input_dim):
        raise ValueError(f"{model_path} input shape {input_shape} is not (1, {expected_input_dim})")
    if output_shape != (1, expected_output_dim):
        raise ValueError(
            f"{model_path} output shape {output_shape} is not (1, {expected_output_dim})"
        )


def _validate_input(values: np.ndarray, expected_dim: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.shape != (expected_dim,):
        raise ValueError(f"inference input shape {values.shape} is not ({expected_dim},)")
    if not np.all(np.isfinite(values)):
        raise ValueError("inference input contains NaN or infinity")
    return np.ascontiguousarray(values)


def _torch_dtype(trt, torch, dtype):
    mapping = {
        trt.float32: torch.float32,
        trt.float16: torch.float16,
        trt.int32: torch.int32,
        trt.int8: torch.int8,
        trt.bool: torch.bool,
    }
    if dtype not in mapping:
        raise RuntimeError(f"unsupported TensorRT tensor dtype: {dtype}")
    return mapping[dtype]


def _atomic_write(path: Path, payload: bytes) -> None:
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=path.parent,
    )
    try:
        with os.fdopen(file_descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
