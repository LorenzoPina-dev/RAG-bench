"""Identificazione e persistenza delle run.

Ogni run ha un ID univoco, un manifest con configurazione e ambiente, e
risultati in JSON/JSONL. Le run precedenti non vengono sovrascritte; una run
completata può essere saltata (resume).
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from importlib import metadata
from typing import Any, Dict, Iterable, List, Optional

import config


def _git_commit() -> Optional[str]:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=os.path.dirname(os.path.abspath(__file__)),
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None


def _versioni() -> Dict[str, str]:
    pacchetti = [
        "llama-index",
        "llama-index-core",
        "datasets",
        "qdrant-client",
        "ragas",
        "sentence-transformers",
        "pandas",
        "numpy",
        "ir-measures",
    ]
    out = {}
    for nome in pacchetti:
        try:
            out[nome] = metadata.version(nome)
        except Exception:
            out[nome] = "not-installed"
    return out


@dataclass
class RunManifest:
    run_id: str
    experiment_name: str
    dataset: str
    dataset_subset: str
    split: str
    sampling_seed: int
    num_samples: Optional[int]
    timestamp: str
    git_commit: Optional[str]
    python_version: str
    platform: str
    library_versions: Dict[str, str]
    embedding_model: str
    llm: str
    chunker: str
    retriever: str
    reranker: Optional[str]
    config: Dict[str, Any] = field(default_factory=dict)
    config_hash: Optional[str] = None
    status: str = "running"
    reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RunStore:
    """Gestisce directory e file delle run."""

    def __init__(self, base_dir: Optional[str] = None):
        self.base_dir = base_dir or config.RUNS_DIR
        os.makedirs(self.base_dir, exist_ok=True)

    def nuovo_run_id(self, experiment_name: str) -> str:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        return f"{experiment_name}_{ts}_{uuid.uuid4().hex[:6]}"

    def percorso(self, run_id: str) -> str:
        return os.path.join(self.base_dir, run_id)

    @staticmethod
    def hash_config(config_dict: Dict[str, Any]) -> str:
        return hashlib.sha256(
            json.dumps(config_dict, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:16]

    def esiste(self, run_id: str) -> bool:
        return os.path.isdir(self.percorso(run_id))

    def completata(self, run_id: str) -> bool:
        manifest = self.carica_manifest(run_id)
        return bool(manifest and manifest.get("status") == "completed")

    def crea(
        self,
        experiment_name: str,
        dataset: str,
        dataset_subset: str,
        split: str,
        sampling_seed: int,
        num_samples: Optional[int],
        embedding_model: str,
        llm: str,
        chunker: str,
        retriever: str,
        reranker: Optional[str],
        config_dict: Dict[str, Any],
        run_id: Optional[str] = None,
    ) -> RunManifest:
        run_id = run_id or self.nuovo_run_id(experiment_name)
        directory = self.percorso(run_id)
        if os.path.exists(directory):
            raise FileExistsError(f"Run già esistente: {run_id}")
        os.makedirs(directory)
        config_hash = hashlib.sha256(
            json.dumps(config_dict, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:16]
        manifest = RunManifest(
            run_id=run_id,
            experiment_name=experiment_name,
            dataset=dataset,
            dataset_subset=dataset_subset,
            split=split,
            sampling_seed=sampling_seed,
            num_samples=num_samples,
            timestamp=datetime.now(timezone.utc).isoformat(),
            git_commit=_git_commit(),
            python_version=sys.version,
            platform=platform.platform(),
            library_versions=_versioni(),
            embedding_model=embedding_model,
            llm=llm,
            chunker=chunker,
            retriever=retriever,
            reranker=reranker,
            config=config_dict,
            config_hash=config_hash,
        )
        self.salva_manifest(run_id, manifest)
        return manifest

    def salva_manifest(self, run_id: str, manifest: RunManifest | Dict[str, Any]) -> None:
        directory = self.percorso(run_id)
        os.makedirs(directory, exist_ok=True)
        data = manifest.to_dict() if isinstance(manifest, RunManifest) else manifest
        with open(os.path.join(directory, "manifest.json"), "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2, default=str)

    def carica_manifest(self, run_id: str) -> Optional[Dict[str, Any]]:
        path = os.path.join(self.percorso(run_id), "manifest.json")
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def salva_risultati(
        self,
        run_id: str,
        risultato: Dict[str, Any],
        dettagli: Iterable[Dict[str, Any]],
        stato: str = "completed",
        motivo: Optional[str] = None,
    ) -> None:
        directory = self.percorso(run_id)
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, "results.json"), "w", encoding="utf-8") as fh:
            json.dump(risultato, fh, ensure_ascii=False, indent=2, default=str)
        with open(os.path.join(directory, "details.jsonl"), "w", encoding="utf-8") as fh:
            for riga in dettagli:
                fh.write(json.dumps(riga, ensure_ascii=False, default=str) + "\n")
        self._salva_csv(run_id, risultato)
        manifest = self.carica_manifest(run_id) or {"run_id": run_id}
        manifest["status"] = stato
        manifest["reason"] = motivo
        manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
        self.salva_manifest(run_id, manifest)

    def _salva_csv(self, run_id: str, risultato: Dict[str, Any]) -> None:
        path = os.path.join(self.percorso(run_id), "metrics.csv")
        riga = {"run_id": run_id}
        for livello in ("chunk", "sentence"):
            blocco = risultato.get("retrieval", {}).get(livello, {})
            for nome, stat in (blocco.get("metriche") or {}).items():
                riga[f"{livello}_{nome}_mean"] = stat.get("mean")
                riga[f"{livello}_{nome}_std"] = stat.get("std")
        for nome, valore in (risultato.get("ragas") or {}).items():
            riga[f"ragas_{nome}"] = valore
        for nome, valore in (risultato.get("performance") or {}).items():
            riga[f"perf_{nome}"] = valore
        with open(path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(riga.keys()))
            writer.writeheader()
            writer.writerow(riga)

    def salva_legacy(self, esperimento: str, risultato: Dict[str, Any], run_id: str) -> None:
        """Mantiene la compatibilità con i vecchi JSON/CSV, senza sovrascrivere."""
        os.makedirs(config.RESULTS_DIR, exist_ok=True)
        nome = risultato.get("config", {}).get("nome", "config")
        slug = "".join(c if c.isalnum() or c in "._-" else "_" for c in nome)
        path = os.path.join(
            config.RESULTS_DIR, f"{esperimento}__{slug}__{run_id}.json"
        )
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(risultato, fh, ensure_ascii=False, indent=2, default=str)

        csv_path = os.path.join(config.RESULTS_DIR, f"{esperimento}.csv")
        riga = {"run_id": run_id, "esperimento": esperimento}
        riga.update({f"config_{k}": v for k, v in risultato.get("config", {}).items()})
        for livello in ("chunk", "sentence"):
            for nome_m, stat in (
                risultato.get("retrieval", {}).get(livello, {}).get("metriche", {})
            ).items():
                riga[f"{livello}_{nome_m}_mean"] = stat.get("mean")
        riga.update(
            {f"ragas_{k}": v for k, v in (risultato.get("ragas") or {}).items()}
        )
        riga.update(
            {f"perf_{k}": v for k, v in (risultato.get("performance") or {}).items()}
        )
        scrivi_header = not os.path.exists(csv_path)
        with open(csv_path, "a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=list(riga.keys()), extrasaction="ignore"
            )
            if scrivi_header:
                writer.writeheader()
            writer.writerow(riga)

    def elenca(self) -> List[Dict[str, Any]]:
        run = []
        for nome in sorted(os.listdir(self.base_dir)):
            manifest = self.carica_manifest(nome)
            if manifest:
                run.append(manifest)
        return run

    def cerca_completata(
        self, experiment_name: str, config_hash: str
    ) -> Optional[str]:
        """Restituisce il run_id di una run completata con la stessa config."""
        for manifest in self.elenca():
            if (
                manifest.get("experiment_name") == experiment_name
                and manifest.get("config_hash") == config_hash
                and manifest.get("status") == "completed"
            ):
                return manifest.get("run_id")
        return None

    def carica_risultati(self, run_id: str) -> Optional[Dict[str, Any]]:
        path = os.path.join(self.percorso(run_id), "results.json")
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def confronta(self, run_ids: Iterable[str]) -> List[Dict[str, Any]]:
        out = []
        for run_id in run_ids:
            manifest = self.carica_manifest(run_id)
            risultati = self.carica_risultati(run_id)
            if not manifest or not risultati:
                continue
            out.append({"manifest": manifest, "results": risultati})
        return out
