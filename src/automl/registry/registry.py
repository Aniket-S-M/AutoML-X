"""Local, versioned model artifact registry backed by joblib and JSON."""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import joblib

from automl.config.settings import Settings
from automl.engine import PipelineResult
from automl.exceptions import ModelArtifactError
from automl.registry.bundle import ArtifactMetadata, ModelBundle, make_artifact_metadata


class ModelRegistry:
    """Save and load immutable model versions beneath configured directories."""

    INDEX_FILENAME = "registry.json"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.artifact_path = Path(settings.model.artifact_path)
        self.registry_path = Path(settings.registry.path)
        self.index_path = self.registry_path / self.INDEX_FILENAME

    def save(
        self,
        result: PipelineResult,
        *,
        version: str | None = None,
        model_name: str | None = None,
        set_active: bool = True,
    ) -> ModelBundle:
        """Persist the selected trained model and record a new registry version."""
        index = self._read_index()
        selected_version = version or self._next_version(index)
        self._validate_version(selected_version)
        if any(item["version"] == selected_version for item in index["versions"]):
            raise ModelArtifactError(f"Model version already exists: {selected_version}")

        selected_name = model_name or result.training.best_model_name
        self._validate_version(selected_name)
        metadata = make_artifact_metadata(
            fingerprint=result.validation.metadata.fingerprint,
            target_column=result.validation.metadata.target_column,
            task_type=self.settings.training.task_type,
            metric=self.settings.training.metric,
            validation_metrics={
                name: metrics.as_dict()
                for name, metrics in result.training.validation_results.items()
            },
            test_metrics=result.training.test_metrics.as_dict(),
        )
        bundle = ModelBundle(
            version=selected_version,
            model_name=selected_name,
            model=result.training.best_model,
            preprocessor=result.preprocessing.preprocessor,
            feature_metadata=result.preprocessing.feature_metadata,
            metadata=metadata,
        )

        model_directory = self.artifact_path / selected_name
        model_path = model_directory / f"{selected_version}.joblib"
        metadata_path = model_directory / f"{selected_version}.json"
        if model_path.exists() or metadata_path.exists():
            raise ModelArtifactError(f"Artifact file already exists for version {selected_version}")

        entry = {
            "version": selected_version,
            "model_name": selected_name,
            "model_path": os.path.relpath(model_path, self.registry_path),
            "metadata_path": os.path.relpath(metadata_path, self.registry_path),
            "fingerprint": metadata.fingerprint,
            "created_at": metadata.created_at,
        }
        index["versions"].append(entry)
        if set_active or not index.get("active_version"):
            index["active_version"] = selected_version

        try:
            model_directory.mkdir(parents=True, exist_ok=True)
            self._atomic_joblib_dump(bundle, model_path)
            self._atomic_json_dump(metadata.as_dict(), metadata_path)
            self._write_index(index)
        except Exception as exc:
            for path in (model_path, metadata_path):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
            if isinstance(exc, ModelArtifactError):
                raise
            raise ModelArtifactError(f"Could not save model version {selected_version}: {exc}") from exc
        return bundle

    def list_versions(self) -> list[dict[str, Any]]:
        """Return registry version entries in save order."""
        return [dict(item) for item in self._read_index()["versions"]]

    def set_active_version(self, version: str) -> None:
        """Set the active version, requiring it to exist in the registry."""
        index = self._read_index()
        if not any(item["version"] == version for item in index["versions"]):
            raise ModelArtifactError(f"Unknown model version: {version}")
        index["active_version"] = version
        self._write_index(index)

    def get_active_version(self) -> str:
        """Return the active version or raise when none has been selected."""
        active = self._read_index().get("active_version")
        if not active:
            raise ModelArtifactError("No active model version is set")
        return str(active)

    def load(self, version: str | None = None) -> ModelBundle:
        """Load a specific model version, or the active one when omitted."""
        index = self._read_index()
        selected_version = version or index.get("active_version")
        if not selected_version:
            raise ModelArtifactError("No active model version is set")
        entry = next(
            (item for item in index["versions"] if item["version"] == selected_version),
            None,
        )
        if entry is None:
            raise ModelArtifactError(f"Unknown model version: {selected_version}")

        model_path = self.registry_path / entry["model_path"]
        metadata_path = self.registry_path / entry["metadata_path"]
        if not model_path.is_file():
            raise ModelArtifactError(f"Model artifact does not exist for version {selected_version}")
        if not metadata_path.is_file():
            raise ModelArtifactError(f"Model metadata does not exist for version {selected_version}")
        try:
            bundle = joblib.load(model_path)
            sidecar = json.loads(metadata_path.read_text(encoding="utf-8"))
            if bundle.version != selected_version or bundle.metadata.as_dict() != sidecar:
                raise ModelArtifactError(f"Artifact metadata does not match version {selected_version}")
        except ModelArtifactError:
            raise
        except Exception as exc:
            raise ModelArtifactError(f"Could not load model version {selected_version}: {exc}") from exc
        return bundle

    def _read_index(self) -> dict[str, Any]:
        if not self.index_path.exists():
            return {"versions": [], "active_version": None}
        try:
            index = json.loads(self.index_path.read_text(encoding="utf-8"))
            if not isinstance(index.get("versions"), list):
                raise ValueError("versions must be a list")
            return index
        except Exception as exc:
            raise ModelArtifactError(f"Could not read model registry: {exc}") from exc

    def _write_index(self, index: dict[str, Any]) -> None:
        try:
            self.registry_path.mkdir(parents=True, exist_ok=True)
            self._atomic_json_dump(index, self.index_path)
        except Exception as exc:
            raise ModelArtifactError(f"Could not update model registry: {exc}") from exc

    @staticmethod
    def _atomic_json_dump(data: dict[str, Any], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
                temporary_path = Path(stream.name)
                json.dump(data, stream, indent=2, sort_keys=True)
                stream.write("\n")
            temporary_path.replace(path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @staticmethod
    def _atomic_joblib_dump(bundle: ModelBundle, path: Path) -> None:
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
                temporary_path = Path(stream.name)
            joblib.dump(bundle, temporary_path)
            temporary_path.replace(path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @staticmethod
    def _next_version(index: dict[str, Any]) -> str:
        numbers = [
            int(match.group(1))
            for item in index["versions"]
            if (match := re.fullmatch(r"v(\d+)", str(item["version"])))
        ]
        return f"v{max(numbers, default=0) + 1}"

    @staticmethod
    def _validate_version(version: str) -> None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", version):
            raise ModelArtifactError("Version must be a simple identifier without path separators")

