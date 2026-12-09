"""ML-trained per-iter latency predictor.

Loads a joblib pickle of a sklearn-compatible regressor and predicts forward latency
from batch composition features. Train one with `sglang-simulator-train`.

Two independent choices pick the regressor:

- By instance role, which bundle file is loaded. A PD prefill instance
  (``disaggregation_mode=prefill``) loads ``prefill_database_path`` when it is
  set; every other instance loads ``database_path``.
- By batch phase, which regressor inside the bundle runs. A bundle holds
  ordered ``features`` and either one ``model`` or separate ``prefill`` and
  ``decode`` regressors. A batch whose requests all extend by one token uses
  ``decode`` and is scaled by ``decode_scale_factor``; every other batch,
  including a mixed one, uses ``prefill`` and ``prefill_scale_factor``. Both
  are also scaled by ``latency_scale``.

sim_config.json usage:
    "predictor": {
        "name": "ml",
        "database_path": "/path/to/latency_model.pkl",
        "prefill_database_path": "/path/to/prefill_model.pkl"
    }
"""

import os
from contextlib import nullcontext
from typing import Optional

import joblib

try:
    from threadpoolctl import threadpool_limits as _threadpool_limits
except ImportError:  # pragma: no cover - optional runtime speedup
    _threadpool_limits = None
from sglang_simulator.simulation.types import SchedulerConfig
from sglang_simulator.spec.accelerator import AcceleratorInfo
from sglang_simulator.spec.model import ModelInfo
from sglang_simulator.time_predictor.base import InferTimePredictor, ScheduleBatch
from sglang_simulator.time_predictor.ml_features import (
    ML_FEATURE_NAMES,
    SUPPORTED_ML_FEATURE_SCHEMAS,
    extract_ml_features_for_schema,
)
from sglang_simulator.utils import get_logger

logger = get_logger("sgl_simulator")


def _load_ml_model(database_path: str):
    database_path = os.path.expandvars(os.path.expanduser(database_path))
    if not database_path or not os.path.exists(database_path):
        raise FileNotFoundError(
            f"MLTimePredictor database_path not found: {database_path}. "
            "Train one with `sglang-simulator-train` first."
        )

    bundle = joblib.load(database_path)
    if not isinstance(bundle, dict) or "features" not in bundle:
        raise ValueError(
            "MLTimePredictor requires a joblib bundle containing ordered "
            "'features' metadata"
        )
    if "prefill" in bundle and "decode" in bundle:
        prefill_model = bundle["prefill"]
        decode_model = bundle["decode"]
    elif "model" in bundle:
        prefill_model = decode_model = bundle["model"]
    else:
        raise ValueError(
            "MLTimePredictor bundle must contain 'model' or both "
            "'prefill' and 'decode'"
        )
    saved_features = tuple(bundle["features"])

    if saved_features not in SUPPORTED_ML_FEATURE_SCHEMAS:
        raise ValueError(
            "MLTimePredictor feature contract mismatch: "
            f"saved={list(saved_features)}, "
            f"supported={[list(s) for s in SUPPORTED_ML_FEATURE_SCHEMAS]}. "
            "Retrain or export the model with a supported feature ABI."
        )
    for regressor in (prefill_model, decode_model):
        if not callable(getattr(regressor, "predict", None)):
            raise TypeError(
                "MLTimePredictor model must expose a callable predict() method"
            )
    return (prefill_model, decode_model), saved_features, database_path


class MLTimePredictor(InferTimePredictor):
    """Predict forward latency using a validated v1/v2 batch feature schema."""

    # Default v1 feature order (18 features); v2 (24 features) is also accepted.
    FEATURE_NAMES = list(ML_FEATURE_NAMES)

    def __init__(
        self,
        model: ModelInfo,
        hw: AcceleratorInfo,
        config: SchedulerConfig,
        database_path: Optional[str] = None,
        latency_scale: float = 1.0,
        prefill_scale_factor: float = 1.0,
        decode_scale_factor: float = 1.0,
        decode_latency_scale: Optional[float] = None,
        extend_step_overhead_ms: float = 0.0,
        decode_step_overhead_ms: float = 0.0,
        stage_database_paths: Optional[list[str]] = None,
        **kwargs,
    ):
        super().__init__(model, hw, config, **kwargs)
        self._latency_scale = float(latency_scale)
        self._prefill_scale = self._latency_scale * float(prefill_scale_factor)
        decode_base = (
            float(decode_latency_scale)
            if decode_latency_scale is not None
            else self._latency_scale
        )
        self._decode_scale = decode_base * float(decode_scale_factor)
        self._extend_overhead_s = float(extend_step_overhead_ms) / 1e3
        self._decode_overhead_s = float(decode_step_overhead_ms) / 1e3
        self._models: Optional[tuple] = None
        self._model_features = None
        self._fallback_database_path: Optional[str] = None
        self._stage_models: Optional[list[tuple]] = None

        if stage_database_paths is not None:
            pp_size = int(getattr(config, "pp_size", 1) or 1)
            if len(stage_database_paths) != pp_size:
                raise ValueError(
                    f"MLTimePredictor stage_database_paths length "
                    f"{len(stage_database_paths)} != pp_size {pp_size}"
                )
            self._stage_models = []
            for stage_idx, stage_path in enumerate(stage_database_paths):
                stage_pair, stage_features, resolved_path = _load_ml_model(stage_path)
                self._stage_models.append((stage_pair, stage_features))
                logger.info(
                    "MLTimePredictor stage %d loaded from %s (prefill=%s, decode=%s, "
                    "n_features=%d, prefill_scale=%.4f, decode_scale=%.4f)",
                    stage_idx,
                    resolved_path,
                    type(stage_pair[0]).__name__,
                    type(stage_pair[1]).__name__,
                    len(stage_features),
                    self._prefill_scale,
                    self._decode_scale,
                )
            # Defer loading any shared fallback database_path until predict_infer_time
            # is actually called, so heterogeneous 1P1D roles using role-specific
            # stage_database_paths do not fail when another role's path is absent.
            self._fallback_database_path = database_path
        else:
            if not database_path:
                raise ValueError(
                    "MLTimePredictor requires database_path or stage_database_paths"
                )
            self._models, self._model_features, resolved_path = _load_ml_model(
                database_path
            )
            logger.info(
                "MLTimePredictor loaded from %s (prefill=%s, decode=%s, n_features=%d, "
                "prefill_scale=%.4f, decode_scale=%.4f)",
                resolved_path,
                type(self._models[0]).__name__,
                type(self._models[1]).__name__,
                len(self._model_features),
                self._prefill_scale,
                self._decode_scale,
            )

    def _predict_with_models(
        self, model_pair: tuple, feature_schema, batch: ScheduleBatch
    ) -> float:
        if batch.is_empty():
            return 0.0
        exts = [req.extend_length for req in batch.reqs]
        pasts = [req.past_kv_length for req in batch.reqs]
        feats = extract_ml_features_for_schema(
            exts, pasts, feature_schema, forward_mode=batch.forward_mode
        )
        prefill_model, decode_model = model_pair
        is_decode = batch.is_decode()
        regressor = decode_model if is_decode else prefill_model
        # Single-row tree inference suffers multi-millisecond OpenMP barrier
        # overhead on many-core hosts unless restricted to 1 thread.
        limit_ctx = (
            _threadpool_limits(limits=1)
            if _threadpool_limits is not None
            else nullcontext()
        )
        with limit_ctx:
            pred = float(regressor.predict([feats])[0])
        if is_decode:
            return max(0.0, pred * self._decode_scale + self._decode_overhead_s)
        return max(0.0, pred * self._prefill_scale + self._extend_overhead_s)

    def predict_infer_time(self, batch: ScheduleBatch) -> float:
        if batch.is_empty():
            return 0.0
        if self._models is None and self._fallback_database_path:
            self._models, self._model_features, _ = _load_ml_model(
                self._fallback_database_path
            )
        if self._models is not None:
            return self._predict_with_models(self._models, self._model_features, batch)
        assert self._stage_models is not None
        return sum(
            self._predict_with_models(m, f, batch) for m, f in self._stage_models
        )

    def predict_stage_time(
        self, batch: ScheduleBatch, pp_rank: int = 0, pp_size: int = 1
    ) -> float:
        if batch.is_empty():
            return 0.0
        if self._stage_models is not None:
            if not 0 <= pp_rank < len(self._stage_models):
                raise ValueError(
                    f"Invalid pp_rank={pp_rank} for {len(self._stage_models)} stage models"
                )
            model_pair, feature_schema = self._stage_models[pp_rank]
            return self._predict_with_models(model_pair, feature_schema, batch)
        return super().predict_stage_time(batch, pp_rank=pp_rank, pp_size=pp_size)
