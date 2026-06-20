import argparse
import csv
import json
import logging
import os
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, Iterable, List, Optional, Set, Tuple

from huggingface_hub import HfApi
from huggingface_hub.utils import HfHubHTTPError
from neo4j import GraphDatabase

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# Defaults aligned with current project scripts.
DEFAULT_NEO4J_URI = "bolt://localhost:7687"
DEFAULT_NEO4J_USER = "neo4j"
DEFAULT_NEO4J_PASSWORD = "01234567"
DEFAULT_INPUT_FILE = "C:\\Users\\laram\\Desktop\\HFSEKG-Graph-RAG\\HFSEKG\\new_anchestors.csv"
DEFAULT_MAX_DEPTH = 8

# Hugging Face base_model relation kinds to Neo4j relationship labels.
REL_KIND_TO_EDGE = {
    "adapter": "IS_ADAPTER_OF",
    "finetune": "IS_FINETUNED_FROM",
    "quantized": "IS_QUANTIZED_FROM",
    "merge": "IS_MERGE_OF",
}


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler()],
)
log = logging.getLogger(__name__)


def clean(value: object) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _pick_id_from_row(row: Dict[str, object]) -> Optional[str]:
    candidates = [
        "n.id",
        "id",
        "model_id",
        "modelId",
        "model",
    ]
    for key in candidates:
        if key in row:
            val = clean(row.get(key))
            if val:
                return val

    # Fallback: first non-empty string-looking value.
    for value in row.values():
        val = clean(value)
        if val:
            return val
    return None


def read_seed_model_ids(path: Path) -> Set[str]:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.lower()
    model_ids: Set[str] = set()

    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                model_id = _pick_id_from_row(row)
                if model_id:
                    model_ids.add(model_id)

    elif suffix in {".txt", ".lst"}:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                model_id = clean(line)
                if model_id and not model_id.startswith("#"):
                    model_ids.add(model_id)

    elif suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    model_id = _pick_id_from_row(obj)
                    if model_id:
                        model_ids.add(model_id)
                elif isinstance(obj, str):
                    model_id = clean(obj)
                    if model_id:
                        model_ids.add(model_id)

    elif suffix == ".json":
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, list):
            for item in obj:
                if isinstance(item, dict):
                    model_id = _pick_id_from_row(item)
                else:
                    model_id = clean(item)
                if model_id:
                    model_ids.add(model_id)
        elif isinstance(obj, dict):
            # Accept {"models": [...]} or a single row-like dict.
            if isinstance(obj.get("models"), list):
                for item in obj["models"]:
                    model_id = clean(item) if not isinstance(item, dict) else _pick_id_from_row(item)
                    if model_id:
                        model_ids.add(model_id)
            else:
                model_id = _pick_id_from_row(obj)
                if model_id:
                    model_ids.add(model_id)
    else:
        raise ValueError(f"Unsupported input type: {path.suffix}")

    return model_ids


def parse_lineage_from_tags(tags: Iterable[object]) -> List[Tuple[str, str]]:
    """
    Parse lineage tags from model tags.

    Supported patterns:
      - base_model:adapter:<base_id>
      - base_model:finetune:<base_id>
      - base_model:quantized:<base_id>
      - base_model:merge:<base_id>
    """
    lineage: List[Tuple[str, str]] = []

    for raw in tags or []:
        tag = clean(raw)
        if not tag or not tag.startswith("base_model:"):
            continue

        parts = tag.split(":", 2)
        if len(parts) != 3:
            continue

        _, kind, base_id_raw = parts
        base_id = clean(base_id_raw)
        if not base_id:
            continue

        if kind in REL_KIND_TO_EDGE:
            lineage.append((kind, base_id))

    return lineage


class LineageFinder:
    def __init__(
        self,
        neo4j_uri: str,
        neo4j_user: str,
        neo4j_password: str,
        hf_token: Optional[str] = None,
        max_depth: int = DEFAULT_MAX_DEPTH,
        max_retries: int = 5,
    ):
        self.driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
        self.hf_api = HfApi(token=hf_token) if hf_token else HfApi()
        self.max_depth = max_depth
        self.max_retries = max_retries

        self.processed_models: Set[str] = set()
        self.created_edges: Set[Tuple[str, str, str]] = set()
        self.not_found_models: Set[str] = set()

    def close(self) -> None:
        self.driver.close()

    def fetch_model_tags(self, model_id: str) -> Optional[List[str]]:
        for attempt in range(self.max_retries + 1):
            try:
                info = self.hf_api.model_info(model_id)
                return list(getattr(info, "tags", []) or [])
            except HfHubHTTPError as e:
                status = getattr(getattr(e, "response", None), "status_code", None)
                if status == 404:
                    self.not_found_models.add(model_id)
                    return None
                # Retry for transient API issues.
                if attempt < self.max_retries:
                    sleep_s = min(30, (2 ** attempt) + 0.25)
                    time.sleep(sleep_s)
                    continue
                raise
            except Exception:
                if attempt < self.max_retries:
                    sleep_s = min(30, (2 ** attempt) + 0.25)
                    time.sleep(sleep_s)
                    continue
                raise
        return None

    def _merge_model_stub(self, model_id: str) -> None:
        with self.driver.session() as session:
            session.run(
                """
                MERGE (m:Model {id: $model_id})
                SET m.name = coalesce(m.name, split($model_id, "/")[-1])
                """,
                model_id=model_id,
            )

    def _merge_lineage_edge(self, child_id: str, kind: str, base_id: str) -> None:
        edge_type = REL_KIND_TO_EDGE[kind]

        with self.driver.session() as session:
            if edge_type == "IS_ADAPTER_OF":
                query = """
                MERGE (m:Model {id: $child_id})
                SET m.name = coalesce(m.name, split($child_id, "/")[-1])
                MERGE (b:Model {id: $base_id})
                SET b.name = coalesce(b.name, split($base_id, "/")[-1])
                MERGE (m)-[:IS_ADAPTER_OF]->(b)
                """
            elif edge_type == "IS_FINETUNED_FROM":
                query = """
                MERGE (m:Model {id: $child_id})
                SET m.name = coalesce(m.name, split($child_id, "/")[-1])
                MERGE (b:Model {id: $base_id})
                SET b.name = coalesce(b.name, split($base_id, "/")[-1])
                MERGE (m)-[:IS_FINETUNED_FROM]->(b)
                """
            elif edge_type == "IS_QUANTIZED_FROM":
                query = """
                MERGE (m:Model {id: $child_id})
                SET m.name = coalesce(m.name, split($child_id, "/")[-1])
                MERGE (b:Model {id: $base_id})
                SET b.name = coalesce(b.name, split($base_id, "/")[-1])
                MERGE (m)-[:IS_QUANTIZED_FROM]->(b)
                """
            else:
                query = """
                MERGE (m:Model {id: $child_id})
                SET m.name = coalesce(m.name, split($child_id, "/")[-1])
                MERGE (b:Model {id: $base_id})
                SET b.name = coalesce(b.name, split($base_id, "/")[-1])
                MERGE (m)-[:IS_MERGE_OF]->(b)
                """

            session.run(query, child_id=child_id, base_id=base_id)

    def run_for_seeds(self, seed_model_ids: Iterable[str]) -> None:
        queue: Deque[Tuple[str, int]] = deque((seed, 0) for seed in seed_model_ids if clean(seed))

        while queue:
            model_id, depth = queue.popleft()
            model_id = clean(model_id)
            if not model_id:
                continue

            if model_id in self.processed_models:
                continue
            self.processed_models.add(model_id)

            self._merge_model_stub(model_id)

            tags = self.fetch_model_tags(model_id)
            if tags is None:
                log.warning("Model not found on HF: %s", model_id)
                continue

            lineage_edges = parse_lineage_from_tags(tags)
            if not lineage_edges:
                continue

            for kind, base_id in lineage_edges:
                edge_key = (model_id, kind, base_id)
                if edge_key not in self.created_edges:
                    self._merge_lineage_edge(model_id, kind, base_id)
                    self.created_edges.add(edge_key)

                # Traverse upward while respecting depth bound.
                if depth < self.max_depth:
                    queue.append((base_id, depth + 1))

        log.info("Lineage extraction complete.")
        log.info("Processed unique models: %d", len(self.processed_models))
        log.info("Created/ensured lineage edges: %d", len(self.created_edges))
        log.info("HF 404 model ids: %d", len(self.not_found_models))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read Hugging Face model IDs, crawl lineage ancestors, and write lineage edges to Neo4j.",
    )
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT_FILE,
        help="Input file with model IDs (.csv, .txt, .jsonl, .json). Default: allModels.csv",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=DEFAULT_MAX_DEPTH,
        help="Maximum ancestor traversal depth (default: 8).",
    )
    parser.add_argument(
        "--neo4j-uri",
        default=os.getenv("NEO4J_URI", DEFAULT_NEO4J_URI),
        help="Neo4j Bolt URI.",
    )
    parser.add_argument(
        "--neo4j-user",
        default=os.getenv("NEO4J_USER", DEFAULT_NEO4J_USER),
        help="Neo4j username.",
    )
    parser.add_argument(
        "--neo4j-password",
        default=os.getenv("NEO4J_PASSWORD", DEFAULT_NEO4J_PASSWORD),
        help="Neo4j password.",
    )
    parser.add_argument(
        "--hf-token",
        default=os.getenv("HF_TOKEN"),
        help="Optional Hugging Face token.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)

    if args.max_depth < 0:
        raise ValueError("--max-depth must be >= 0")

    seed_model_ids = read_seed_model_ids(input_path)
    if not seed_model_ids:
        log.warning("No model IDs found in input file: %s", input_path)
        return

    log.info("Loaded %d seed model IDs from %s", len(seed_model_ids), input_path)
    log.info("Using max traversal depth: %d", args.max_depth)

    finder = LineageFinder(
        neo4j_uri=args.neo4j_uri,
        neo4j_user=args.neo4j_user,
        neo4j_password=args.neo4j_password,
        hf_token=args.hf_token,
        max_depth=args.max_depth,
    )
    try:
        finder.run_for_seeds(seed_model_ids)
    finally:
        finder.close()


if __name__ == "__main__":
    main()
