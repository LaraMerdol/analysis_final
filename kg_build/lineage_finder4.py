import argparse
import csv
import json
import logging
import os
import re
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Set, Tuple

from huggingface_hub import HfApi
from huggingface_hub.utils import HfHubHTTPError, RepositoryNotFoundError
from neo4j import GraphDatabase

try:
    from openai import OpenAI
except Exception:
    OpenAI = None

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


DEFAULT_NEO4J_URI = "bolt://localhost:7687"
DEFAULT_NEO4J_USER = "neo4j"
DEFAULT_NEO4J_PASSWORD = "01234567"
DEFAULT_MAX_DEPTH = 30
DEFAULT_MIN_TRAVERSE_CONFIDENCE = "medium"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_INPUT_FILE = r"C:\Users\laram\Desktop\analysis_final\kg_build\AllSEmodels.csv"
DEFAULT_EDGES_OUTPUT_FILE = str(Path(__file__).resolve().with_name("lineage_results.csv"))
EDGES_CSV_HEADER = ["model_id", "base_id", "inference_type", "confidence", "inference_source"]

REL_KIND_TO_EDGE = {
    "adapter": "IS_ADAPTER_OF",
    "finetune": "IS_FINETUNED_FROM",
    "quantized": "IS_QUANTIZED_FROM",
    "merge": "IS_MERGE_OF",
}
VALID_REL_KINDS = set(REL_KIND_TO_EDGE.keys())
CONFIDENCE_ORDER = {"low": 1, "medium": 2, "high": 3}

NAME_PATTERNS = [
    (re.compile(r"^(?P<base>.+?)(?:[-_](?:int8|int4|4bit|8bit|gptq|awq|gguf|bnb-4bit|bnb-8bit))$", re.I), "quantized", "medium"),
    (re.compile(r"^(?P<base>.+?)(?:[-_](?:lora|qlora|adapter|peft))$", re.I), "adapter", "medium"),
    (re.compile(r"^(?P<base>.+?)(?:[-_](?:sft|instruct|chat|finetune|fine-tuned|finetuned))$", re.I), "finetune", "low"),
]

FAMILY_HINTS = {
    "t5_large": "google-t5/t5-large",
    "t5-base": "google-t5/t5-base",
    "t5-small": "google-t5/t5-small",
    "codet5-base": "Salesforce/codet5-base",
    "codet5-large": "Salesforce/codet5-large",
    "codegen-": "Salesforce/codegen-350M-multi",
    "starcoder": "bigcode/starcoderbase",
}

LINEAGE_REL_TYPES = "IS_FINETUNED_FROM|IS_ADAPTER_OF|IS_QUANTIZED_FROM|IS_MERGE_OF"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler()],
)
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LineageCandidate:
    child_id: str
    kind: str
    base_id: str
    source: str
    confidence: str
    evidence: str


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def clean(value: object) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def clean_lower(value: object) -> Optional[str]:
    text = clean(value)
    return text.lower() if text else None


def normalize_model_id(value: object) -> Optional[str]:
    text = clean(value)
    if not text:
        return None
    return text.strip("/")


def to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(v) for v in value]
    if hasattr(value, "to_dict") and callable(value.to_dict):
        try:
            return to_jsonable(value.to_dict())
        except Exception:
            pass
    if hasattr(value, "__dict__"):
        try:
            return to_jsonable(vars(value))
        except Exception:
            pass
    return str(value)


def extract_description_from_card_data(card_data: Any) -> Optional[str]:
    card_data = to_jsonable(card_data)
    if not isinstance(card_data, dict):
        return None
    description = card_data.get("description")
    if isinstance(description, str):
        description = description.strip()
        return description or None
    return clean(description)


def confidence_at_least(got: str, need: str) -> bool:
    return CONFIDENCE_ORDER.get(got, 0) >= CONFIDENCE_ORDER.get(need, 0)


def unique_preserve_order(items: Iterable[LineageCandidate]) -> List[LineageCandidate]:
    seen: Set[Tuple[str, str, str, str, str]] = set()
    out: List[LineageCandidate] = []
    for item in items:
        key = (item.child_id, item.kind, item.base_id, item.source, item.confidence)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def _pick_id_from_row(row: Dict[str, object]) -> Optional[str]:
    candidates = ["n.id", "id", "model_id", "modelId", "model"]
    for key in candidates:
        if key in row:
            val = normalize_model_id(row.get(key))
            if val:
                return val
    for value in row.values():
        val = normalize_model_id(value)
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
                model_id = normalize_model_id(line)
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
                    model_id = normalize_model_id(obj)
                    if model_id:
                        model_ids.add(model_id)
    elif suffix == ".json":
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, list):
            for item in obj:
                model_id = _pick_id_from_row(item) if isinstance(item, dict) else normalize_model_id(item)
                if model_id:
                    model_ids.add(model_id)
        elif isinstance(obj, dict):
            if isinstance(obj.get("models"), list):
                for item in obj["models"]:
                    model_id = _pick_id_from_row(item) if isinstance(item, dict) else normalize_model_id(item)
                    if model_id:
                        model_ids.add(model_id)
            else:
                model_id = _pick_id_from_row(obj)
                if model_id:
                    model_ids.add(model_id)
    else:
        raise ValueError(f"Unsupported input type: {path.suffix}")

    return model_ids


# ---------------------------------------------------------------------------
# Explicit / heuristic parsers (unchanged)
# ---------------------------------------------------------------------------

def parse_lineage_from_tags(model_id: str, tags: Iterable[object]) -> List[LineageCandidate]:
    out: List[LineageCandidate] = []
    for raw in tags or []:
        tag = clean(raw)
        if not tag or not tag.startswith("base_model:"):
            continue
        parts = tag.split(":", 2)
        if len(parts) != 3:
            continue
        _, kind, base_id_raw = parts
        kind = kind.strip().lower()
        base_id = normalize_model_id(base_id_raw)
        if base_id and kind in VALID_REL_KINDS:
            out.append(
                LineageCandidate(
                    child_id=model_id, kind=kind, base_id=base_id,
                    source="explicit_tag", confidence="high", evidence=tag,
                )
            )
    return out


def parse_lineage_from_card_data(model_id: str, card_data: Dict[str, Any]) -> List[LineageCandidate]:
    out: List[LineageCandidate] = []
    card_data = to_jsonable(card_data)
    if not isinstance(card_data, dict):
        return out

    rel = clean_lower(card_data.get("base_model_relation")) or "finetune"
    if rel not in VALID_REL_KINDS:
        rel = "finetune"

    base_model = card_data.get("base_model")
    base_ids: List[str] = []
    if isinstance(base_model, str):
        norm = normalize_model_id(base_model)
        if norm:
            base_ids.append(norm)
    elif isinstance(base_model, list):
        for item in base_model:
            norm = normalize_model_id(item)
            if norm:
                base_ids.append(norm)

    for base_id in base_ids:
        out.append(
            LineageCandidate(
                child_id=model_id, kind=rel, base_id=base_id,
                source="explicit_card", confidence="high",
                evidence=f"cardData.base_model={base_id}; cardData.base_model_relation={rel}",
            )
        )
    return out


def parse_lineage_from_base_models_field(model_id: str, base_models: Any) -> List[LineageCandidate]:
    out: List[LineageCandidate] = []
    if not base_models:
        return out

    if isinstance(base_models, list):
        for item in base_models:
            if isinstance(item, str):
                base_id = normalize_model_id(item)
                if base_id:
                    out.append(
                        LineageCandidate(
                            child_id=model_id, kind="finetune", base_id=base_id,
                            source="explicit_baseModels", confidence="high",
                            evidence=str(item),
                        )
                    )
            elif isinstance(item, dict):
                base_id = normalize_model_id(item.get("id") or item.get("modelId") or item.get("name"))
                rel = clean_lower(item.get("base_model_relation") or item.get("relation") or item.get("type")) or "finetune"
                if rel not in VALID_REL_KINDS:
                    rel = "finetune"
                if base_id:
                    out.append(
                        LineageCandidate(
                            child_id=model_id, kind=rel, base_id=base_id,
                            source="explicit_baseModels", confidence="high",
                            evidence=json.dumps(item, ensure_ascii=False),
                        )
                    )
    return out


def infer_lineage_heuristically(model_id: str, model_info: Dict[str, Any]) -> List[LineageCandidate]:
    out: List[LineageCandidate] = []
    repo_name = model_id.split("/")[-1].lower()
    tags = [str(t).lower() for t in (model_info.get("tags") or [])]
    config = model_info.get("config") or {}
    repo_name_normalized = repo_name.replace("-", "_")

    for pattern, kind, confidence in NAME_PATTERNS:
        m = pattern.match(repo_name)
        if m:
            guessed = normalize_model_id(m.group("base"))
            if guessed and guessed != model_id:
                out.append(
                    LineageCandidate(
                        child_id=model_id, kind=kind, base_id=guessed,
                        source="heuristic_name", confidence=confidence,
                        evidence=f"repo_name={repo_name}",
                    )
                )

    for family_hint, parent_id in FAMILY_HINTS.items():
        if family_hint in repo_name_normalized or family_hint in repo_name:
            out.append(
                LineageCandidate(
                    child_id=model_id, kind="finetune", base_id=parent_id,
                    source="heuristic_family_name", confidence="low",
                    evidence=f"family_hint={family_hint}",
                )
            )

    adapter_signals = {"peft", "lora", "qlora", "adapter"}
    if adapter_signals.intersection(set(tags)):
        for family_hint, parent_id in FAMILY_HINTS.items():
            if family_hint in repo_name_normalized or family_hint in repo_name:
                out.append(
                    LineageCandidate(
                        child_id=model_id, kind="adapter", base_id=parent_id,
                        source="heuristic_adapter_tags", confidence="low",
                        evidence="adapter-like tags + family hint",
                    )
                )
                break

    model_type = clean_lower(config.get("model_type")) if isinstance(config, dict) else None
    if model_type == "t5" and "t5" in repo_name:
        for family_hint, parent_id in FAMILY_HINTS.items():
            if family_hint in repo_name_normalized or family_hint in repo_name:
                out.append(
                    LineageCandidate(
                        child_id=model_id, kind="finetune", base_id=parent_id,
                        source="heuristic_config_name", confidence="low",
                        evidence=f"config.model_type={model_type}",
                    )
                )
                break

    out = [x for x in out if x.base_id != x.child_id and x.kind in VALID_REL_KINDS]
    return unique_preserve_order(out)


# ---------------------------------------------------------------------------
# OpenAI inference (unchanged)
# ---------------------------------------------------------------------------

class OpenAILineageInferer:
    def __init__(self, api_key: Optional[str], model: str):
        self.enabled = bool(api_key and OpenAI is not None)
        self.model = model
        self.client = OpenAI(api_key=api_key) if self.enabled else None

    def infer(self, model_id: str, model_info: Dict[str, Any]) -> List[LineageCandidate]:
        if not self.enabled:
            return []

        card_data = to_jsonable(model_info.get("cardData") or {})
        tags = list(model_info.get("tags") or [])
        description = clean(model_info.get("description"))

        card_summary: Dict[str, Any] = {}
        if isinstance(card_data, dict):
            for key in ("base_model", "base_model_relation", "model-index", "tags",
                        "datasets", "language", "license", "pipeline_tag",
                        "library_name", "widget", "inference"):
                if key in card_data:
                    card_summary[key] = card_data[key]

        payload = {
            "model_id": model_id,
            "description": description,
            "tags": tags,
            "card_summary": card_summary,
            "full_card_data": card_data,
        }

        schema = {
            "type": "object",
            "properties": {
                "candidates": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "kind": {"type": "string", "enum": sorted(list(VALID_REL_KINDS))},
                            "base_id": {"type": "string"},
                            "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                            "evidence": {"type": "string"},
                        },
                        "required": ["kind", "base_id", "confidence", "evidence"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["candidates"],
            "additionalProperties": False,
        }

        prompt = f"""
You are a Hugging Face model lineage expert. Your job is to determine the parent/base
model for a given model by carefully reading all available metadata.

WHAT TO LOOK FOR:
1. Tags: check for "base_model:finetune:<id>", "base_model:adapter:<id>",
   "base_model:quantized:<id>", "base_model:merge:<id>" patterns in the tags list.
2. Card data: look for "base_model" and "base_model_relation" fields in card_summary.
3. Description: scan for phrases like "fine-tuned from X", "based on X", "adapter of X",
   "quantized version of X", "merged from X and Y".
4. Model ID: the model id itself may encode the base.

RULES:
- Prefer no guess over a bad guess. Return empty candidates if unsure.
- Return at most 3 candidates, ranked best first.
- Allowed kinds: adapter, finetune, quantized, merge.
- Set confidence=high only when there is explicit direct evidence.
- base_id must be a valid Hugging Face model id (owner/repo-name format preferred).
- Never use external knowledge beyond what is in the input.

Input JSON:
{json.dumps(payload, ensure_ascii=False, indent=2)}
""".strip()

        try:
            response = self.client.responses.create(
                model=self.model,
                input=prompt,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "lineage_candidates",
                        "schema": schema,
                        "strict": True,
                    }
                },
            )
            data = json.loads(response.output_text)
        except Exception as e:
            log.warning("OpenAI inference failed for %s: %s", model_id, e)
            return []

        out: List[LineageCandidate] = []
        for item in data.get("candidates", []):
            kind = clean_lower(item.get("kind"))
            base_id = normalize_model_id(item.get("base_id"))
            confidence = clean_lower(item.get("confidence"))
            evidence = clean(item.get("evidence")) or "llm inference"
            if (kind in VALID_REL_KINDS and base_id
                    and confidence in CONFIDENCE_ORDER
                    and base_id != model_id):
                out.append(
                    LineageCandidate(
                        child_id=model_id, kind=kind, base_id=base_id,
                        source="openai_inference", confidence=confidence,
                        evidence=evidence,
                    )
                )
        return unique_preserve_order(out)


# ---------------------------------------------------------------------------
# Interactive override (unchanged)
# ---------------------------------------------------------------------------

def _prompt_user_override(candidate: LineageCandidate) -> Optional[LineageCandidate]:
    SEPARATOR = "-" * 60
    print(f"\n{SEPARATOR}")
    print(f"  Child   : {candidate.child_id}")
    print(f"  Base    : {candidate.base_id}")
    print(f"  Kind    : {candidate.kind}")
    print(f"  Conf    : {candidate.confidence}")
    print(f"  Source  : {candidate.source}")
    print(f"  Evidence: {candidate.evidence[:120]}")
    print(f"{SEPARATOR}")
    print("  /              -> accept as-is")
    print("  skip           -> discard this edge")
    print("  <model_id> <kind>  -> override")
    print(f"{SEPARATOR}")

    while True:
        try:
            raw = input("  Your choice: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[Interrupted - accepting candidate as-is]")
            return candidate

        if raw in ("", "/"):
            return candidate
        if raw.lower() == "skip":
            log.info("User skipped edge: %s -[%s]-> %s",
                     candidate.child_id, candidate.kind, candidate.base_id)
            return None

        parts = raw.split()
        if len(parts) == 2:
            override_base_id = normalize_model_id(parts[0])
            override_kind = parts[1].strip().lower()
            if override_kind not in VALID_REL_KINDS:
                print(f"  Unknown kind '{override_kind}'. Valid: {sorted(VALID_REL_KINDS)}")
                continue
            if not override_base_id:
                print("  Invalid model id.")
                continue
            overridden = LineageCandidate(
                child_id=candidate.child_id, kind=override_kind,
                base_id=override_base_id, source="user_override",
                confidence="high",
                evidence=f"manually set by user (was: {candidate.base_id} / {candidate.kind})",
            )
            log.info("User overrode edge: %s -[%s]-> %s",
                     overridden.child_id, overridden.kind, overridden.base_id)
            return overridden

        print("  Unrecognised input. Type '/', 'skip', or '<model_id> <kind>'.")


# ---------------------------------------------------------------------------
# LineageFinder
# ---------------------------------------------------------------------------

class LineageFinder:
    def __init__(
        self,
        neo4j_uri: str,
        neo4j_user: str,
        neo4j_password: str,
        hf_token: Optional[str] = None,
        max_depth: int = DEFAULT_MAX_DEPTH,
        max_retries: int = 5,
        min_traverse_confidence: str = DEFAULT_MIN_TRAVERSE_CONFIDENCE,
        openai_api_key: Optional[str] = None,
        openai_model: str = DEFAULT_OPENAI_MODEL,
        use_openai_inference: bool = True,
        interactive: bool = True,
        edges_output_path: str = DEFAULT_EDGES_OUTPUT_FILE,
        write_to_neo4j: bool = True,
    ):
        self.driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
        self.hf_api = HfApi(token=hf_token) if hf_token else HfApi()
        self.max_depth = max_depth
        self.max_retries = max_retries
        self.min_traverse_confidence = min_traverse_confidence
        self.interactive = interactive
        self.write_to_neo4j = write_to_neo4j

        self.processed_models: Set[str] = set()
        # Now tracks (child, kind, base) so we don't write the same edge twice.
        self.created_edges: Set[Tuple[str, str, str]] = set()
        self.not_found_models: Set[str] = set()

        # Per-run cache so we don't re-resolve the same base_id repeatedly.
        # Maps lowercased input id -> (resolved_id_or_None, status_note).
        self._resolution_cache: Dict[str, Tuple[Optional[str], str]] = {}

        self.openai_inferer = (
            OpenAILineageInferer(openai_api_key, openai_model)
            if use_openai_inference
            else None
        )

        # Open the edges CSV once and stream rows as we go, so a crash mid-run
        # doesn't cost us work.
        self.edges_output_path = Path(edges_output_path)
        self._edges_file = self.edges_output_path.open(
            "w", encoding="utf-8", newline=""
        )
        self._edges_writer = csv.writer(self._edges_file, quoting=csv.QUOTE_ALL)
        self._edges_writer.writerow(EDGES_CSV_HEADER)
        self._edges_file.flush()
        os.fsync(self._edges_file.fileno())
        self.edges_written: int = 0

    def close(self) -> None:
        try:
            if self._edges_file and not self._edges_file.closed:
                self._edges_file.flush()
                self._edges_file.close()
        finally:
            self.driver.close()

    # -- graph helpers ------------------------------------------------------

    def _get_model_description_from_graph(self, model_id: str) -> Optional[str]:
        with self.driver.session() as session:
            record = session.run(
                """
                MATCH (m:Model {id: $model_id})
                RETURN m.description AS description
                LIMIT 1
                """,
                model_id=model_id,
            ).single()
        if not record:
            return None
        return clean(record.get("description"))

    def _get_canonical_model_id_from_graph(self, model_id: str) -> Optional[str]:
        """Case-insensitive lookup; prefers exact-case match if present."""
        with self.driver.session() as session:
            rec = session.run(
                """
                MATCH (m:Model)
                WHERE toLower(m.id) = toLower($id)
                RETURN m.id AS id
                ORDER BY CASE WHEN m.id = $id THEN 0 ELSE 1 END
                LIMIT 1
                """,
                id=model_id,
            ).single()
        return rec["id"] if rec is not None else None

    def _find_models_by_name_suffix(self, name: str) -> List[str]:
        """Find Model nodes whose id ends with '/<name>' (case-insensitive)."""
        with self.driver.session() as session:
            rows = session.run(
                """
                MATCH (m:Model)
                WHERE toLower(m.id) ENDS WITH toLower($suffix)
                RETURN m.id AS id
                """,
                suffix=f"/{name}",
            )
            return [r["id"] for r in rows]

    # -- HF helpers ---------------------------------------------------------

    def _hf_try_model_info(self, repo_id: str) -> Optional[str]:
        try:
            info = self.hf_api.model_info(repo_id)
            return getattr(info, "id", None) or repo_id
        except RepositoryNotFoundError:
            return None
        except HfHubHTTPError as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status in (401, 403):
                # Exists but not readable.
                return repo_id
            log.warning("HF error for %s: %s", repo_id, e)
            return None
        except Exception as e:
            log.warning("HF unexpected error for %s: %s", repo_id, e)
            return None

    def _hf_resolve_repo_id(self, repo_id: str) -> Optional[str]:
        """Case-insensitive HF lookup: exact -> lowercase -> search."""
        hit = self._hf_try_model_info(repo_id)
        if hit:
            return hit

        lowered = repo_id.lower()
        if lowered != repo_id:
            hit = self._hf_try_model_info(lowered)
            if hit:
                return hit

        try:
            models = list(self.hf_api.list_models(search=repo_id, limit=50))
        except HfHubHTTPError as e:
            log.warning("HF search failed for %s: %s", repo_id, e)
            return None
        except Exception as e:
            log.warning("HF search unexpected error for %s: %s", repo_id, e)
            return None

        for m in models:
            if getattr(m, "id", "").lower() == lowered:
                return m.id
        return None

    def _hf_most_popular_with_name(self, name: str) -> Optional[str]:
        """Top-downloaded HF model whose last id segment matches `name`."""
        try:
            models = list(
                self.hf_api.list_models(
                    search=name, sort="downloads", direction=-1, limit=25
                )
            )
        except HfHubHTTPError as e:
            log.warning("HF search failed for %s: %s", name, e)
            return None
        except Exception as e:
            log.warning("HF search unexpected error for %s: %s", name, e)
            return None

        name_lower = name.lower()
        exact = [m for m in models
                 if getattr(m, "id", "").split("/")[-1].lower() == name_lower]
        candidates = exact or models
        if not candidates:
            return None
        return candidates[0].id

    # -- resolution pipeline (the key addition) -----------------------------

    def resolve_model_id(self, model_id: str) -> Tuple[Optional[str], str]:
        """
        Verify & canonicalize a model id before it's written to Neo4j.

        Order:
          1. Exact/case-insensitive match in Neo4j -> return canonical graph id.
          2. HF model_info (case-insensitive) -> return canonical HF id.
          3. Name-based recovery:
               3a. Unique Neo4j match on '/<name>'.
               3b. Most-downloaded HF model with matching last segment.

        Returns (resolved_id_or_None, status).  Status is short descriptive
        text like "in_neo4j", "hf_verified", "neo4j_name_match",
        "hf_name_search", or "unresolved: <reason>".
        """
        norm = normalize_model_id(model_id)
        if not norm:
            return None, "unresolved: empty id"

        cache_key = norm.lower()
        if cache_key in self._resolution_cache:
            return self._resolution_cache[cache_key]

        # 1. Neo4j (case-insensitive).
        graph_hit = self._get_canonical_model_id_from_graph(norm)
        if graph_hit:
            result = (graph_hit, "in_neo4j")
            self._resolution_cache[cache_key] = result
            return result

        # 2. HF direct.
        hf_hit = self._hf_resolve_repo_id(norm)
        if hf_hit:
            result = (hf_hit, "hf_verified")
            self._resolution_cache[cache_key] = result
            return result

        # 3. Name-based recovery.
        name = norm if "/" not in norm else norm.split("/", 1)[1]

        # 3a. Neo4j name match.
        matches = self._find_models_by_name_suffix(name)
        if len(matches) == 1:
            result = (matches[0], f"neo4j_name_match: unique match for '{name}'")
            self._resolution_cache[cache_key] = result
            return result
        if len(matches) > 1:
            log.info("Ambiguous Neo4j match for '%s': %s", name, matches)

        # 3b. HF popularity search.
        popular = self._hf_most_popular_with_name(name)
        if popular:
            matches_lower = {x.lower() for x in matches}
            if matches and popular.lower() in matches_lower:
                result = (popular,
                          f"neo4j_name_match: '{popular}' is top-downloaded among Neo4j hits")
            else:
                result = (popular,
                          f"hf_name_search: top-downloaded HF model for '{name}'")
            self._resolution_cache[cache_key] = result
            return result

        result = (None, f"unresolved: no HF repo and no Neo4j match for '{name}'")
        self._resolution_cache[cache_key] = result
        return result

    # -- seed + metadata --------------------------------------------------

    def filter_seeds_without_lineage(self, seed_model_ids: Iterable[str]) -> List[str]:
        seed_ids = [m for m in (normalize_model_id(x) for x in seed_model_ids) if m]
        if not seed_ids:
            return []

        query = f"""
        UNWIND $seed_ids AS model_id
        MERGE (m:Model {{id: model_id}})
        WITH m, model_id
        OPTIONAL MATCH (m)-[r:{LINEAGE_REL_TYPES}]->()
        WITH model_id, count(r) AS rel_count
        WHERE rel_count = 0
        RETURN model_id
        """

        with self.driver.session() as session:
            rows = session.run(query, seed_ids=seed_ids)
            return [record["model_id"] for record in rows]

    def fetch_model_metadata(self, model_id: str) -> Optional[Dict[str, Any]]:
        expand = [
            "baseModels", "cardData", "config", "siblings", "tags",
            "transformersInfo", "pipeline_tag", "library_name",
        ]

        graph_description = self._get_model_description_from_graph(model_id)

        def _build_info(info: Any) -> Dict[str, Any]:
            return {
                "id": clean(getattr(info, "id", None)) or model_id,
                "tags": list(getattr(info, "tags", []) or []),
                "cardData": getattr(info, "cardData", None),
                "description": (
                    graph_description
                    or extract_description_from_card_data(getattr(info, "cardData", None))
                    or clean(getattr(info, "description", None))
                ),
                "config": getattr(info, "config", None),
                "siblings": getattr(info, "siblings", None),
                "transformersInfo": getattr(info, "transformersInfo", None),
                "baseModels": getattr(info, "baseModels", None),
                "pipeline_tag": getattr(info, "pipeline_tag", None),
                "library_name": getattr(info, "library_name", None),
            }

        def _fallback_stub() -> Optional[Dict[str, Any]]:
            if graph_description is not None:
                return {
                    "id": model_id, "tags": [], "cardData": {},
                    "description": graph_description, "config": {},
                    "siblings": [], "transformersInfo": {},
                    "baseModels": None, "pipeline_tag": None, "library_name": None,
                }
            return None

        def _retry_delay_seconds(error: Exception, attempt: int) -> float:
            response = getattr(error, "response", None)
            retry_after = None
            if response is not None:
                headers = getattr(response, "headers", {}) or {}
                retry_after = headers.get("Retry-After")
                if retry_after is not None:
                    try:
                        return min(120.0, max(1.0, float(retry_after)))
                    except (TypeError, ValueError):
                        pass

            status = getattr(response, "status_code", None)
            if status in (429, 503, 504):
                return min(120.0, 5.0 * (attempt + 1))
            return min(30.0, (2 ** attempt) + 0.25)

        for attempt in range(self.max_retries + 1):
            try:
                try:
                    info = self.hf_api.model_info(model_id, expand=expand)
                except TypeError:
                    info = self.hf_api.model_info(model_id)
                return _build_info(info)

            except HfHubHTTPError as e:
                status = getattr(getattr(e, "response", None), "status_code", None)
                if status == 404:
                    self.not_found_models.add(model_id)
                    return _fallback_stub()
                if attempt < self.max_retries:
                    time.sleep(_retry_delay_seconds(e, attempt))
                    continue
                log.warning("HF request failed for %s after retries (status=%s): %s", model_id, status, e)
                return _fallback_stub()

            except Exception as e:
                if attempt < self.max_retries:
                    time.sleep(min(30, (2 ** attempt) + 0.25))
                    continue
                log.warning("HF request failed for %s after retries: %s", model_id, e)
                return _fallback_stub()

        return None

    # -- Neo4j writes -------------------------------------------------------

    def _merge_model_stub(self, model_id: str) -> None:
        with self.driver.session() as session:
            session.run(
                """
                MERGE (m:Model {id: $model_id})
                SET m.name = coalesce(m.name, split($model_id, "/")[-1])
                """,
                model_id=model_id,
            )

    def _merge_model_metadata(self, model_id: str, model_info: Dict[str, Any]) -> None:
        config = model_info.get("config") or {}
        with self.driver.session() as session:
            session.run(
                """
                MERGE (m:Model {id: $model_id})
                SET m.name = coalesce(m.name, split($model_id, "/")[-1]),
                    m.description = coalesce(m.description, $description),
                    m.pipeline_tag = coalesce(m.pipeline_tag, $pipeline_tag),
                    m.library_name = coalesce(m.library_name, $library_name),
                    m.model_type = coalesce(m.model_type, $model_type)
                """,
                model_id=model_id,
                description=clean(model_info.get("description")),
                pipeline_tag=clean(model_info.get("pipeline_tag")),
                library_name=clean(model_info.get("library_name")),
                model_type=clean(config.get("model_type")) if isinstance(config, dict) else None,
            )

    def _write_lineage_edge(self, candidate: LineageCandidate) -> None:
        """
        Append a validated edge to the edges CSV.

        Columns match the schema used by the reconciler:
            m1.id, m2.id, type(r), r.confidence, r.evidence
        where m1 is the child (the model being described) and m2 is the
        resolved base model.
        """
        edge_type = REL_KIND_TO_EDGE[candidate.kind]
        inference_source = candidate.source        if candidate.source == "openai_inference" else candidate.source + " | " + candidate.evidence
        self._edges_writer.writerow([
            candidate.child_id,
            candidate.base_id,
            candidate.kind,
            candidate.confidence,
            inference_source,
        ])
        self._edges_file.flush()
        os.fsync(self._edges_file.fileno())
        self.edges_written += 1

    # Kept for reference / future re-enable. Not called from run_for_seeds.
    def _merge_lineage_edge(self, candidate: LineageCandidate) -> None:
        edge_type = REL_KIND_TO_EDGE[candidate.kind]
        query = f"""
        MERGE (m:Model {{id: $child_id}})
        SET m.name = coalesce(m.name, split($child_id, "/")[-1])

        MERGE (b:Model {{id: $base_id}})
        SET b.name = coalesce(b.name, split($base_id, "/")[-1])

        MERGE (m)-[r:{edge_type}]->(b)
        ON CREATE SET
            r.source = $source,
            r.confidence = $confidence,
            r.evidence = $evidence,
            r.inferred = $inferred
        ON MATCH SET
            r.source = coalesce(r.source, $source),
            r.confidence = CASE
                WHEN r.confidence = "high" THEN "high"
                WHEN r.confidence = "medium" AND $confidence = "low" THEN "medium"
                ELSE $confidence
            END,
            r.evidence = coalesce(r.evidence, $evidence),
            r.inferred = coalesce(r.inferred, $inferred)
        """
        with self.driver.session() as session:
            session.run(
                query,
                child_id=candidate.child_id,
                base_id=candidate.base_id,
                source=candidate.source,
                confidence=candidate.confidence,
                evidence=candidate.evidence,
                inferred=not candidate.source.startswith("explicit_"),
            )

    # -- candidate assembly -------------------------------------------------

    def _all_high_confidence(self, candidates: List[LineageCandidate]) -> bool:
        return all(c.confidence == "high" for c in candidates)

    def extract_lineage_candidates(self, model_id: str, model_info: Dict[str, Any]) -> List[LineageCandidate]:
        explicit_candidates: List[LineageCandidate] = []
        explicit_candidates.extend(parse_lineage_from_card_data(model_id, model_info.get("cardData") or {}))
        explicit_candidates.extend(parse_lineage_from_tags(model_id, model_info.get("tags") or []))
        explicit_candidates.extend(parse_lineage_from_base_models_field(model_id, model_info.get("baseModels")))

        if explicit_candidates and self._all_high_confidence(explicit_candidates):
            candidates = explicit_candidates
        else:
            heuristic_candidates = infer_lineage_heuristically(model_id, model_info)
            candidates = explicit_candidates + heuristic_candidates

            needs_llm = (not candidates) or (not self._all_high_confidence(candidates))
            if needs_llm and self.openai_inferer is not None:
                llm_candidates = self.openai_inferer.infer(model_id, model_info)
                candidates.extend(llm_candidates)

        best: Dict[Tuple[str, str, str], LineageCandidate] = {}
        for c in candidates:
            key = (c.child_id, c.kind, c.base_id)
            prev = best.get(key)
            if prev is None or CONFIDENCE_ORDER[c.confidence] > CONFIDENCE_ORDER[prev.confidence]:
                best[key] = c
        return list(best.values())

    # -- validation before merge -------------------------------------------

    def _validate_candidate_for_merge(
        self, candidate: LineageCandidate
    ) -> Tuple[Optional[LineageCandidate], str]:
        """
        Resolve candidate.base_id (and child_id) through the Neo4j->HF->name
        pipeline. Returns (validated_candidate_or_None, status_note).
        """
        base_resolved, base_status = self.resolve_model_id(candidate.base_id)
        if not base_resolved:
            return None, f"base {base_status}"

        child_resolved, child_status = self.resolve_model_id(candidate.child_id)
        if not child_resolved:
            # Child should always resolve (we're crawling from it), but be safe.
            return None, f"child {child_status}"

        if child_resolved.lower() == base_resolved.lower():
            return None, "self-loop after resolution"

        # If resolution changed either id, annotate evidence so it's auditable.
        note_bits = []
        if base_resolved != candidate.base_id:
            note_bits.append(f"base_id '{candidate.base_id}' -> '{base_resolved}'")
        if child_resolved != candidate.child_id:
            note_bits.append(f"child_id '{candidate.child_id}' -> '{child_resolved}'")
        extra = ""
        if note_bits:
            extra = " | validated: " + "; ".join(note_bits)

        validated = replace(
            candidate,
            child_id=child_resolved,
            base_id=base_resolved,
            evidence=(candidate.evidence or "") + extra,
        )
        return validated, f"ok ({base_status})"

    # -- main loop ----------------------------------------------------------

    def run_for_seeds(self, seed_model_ids: Iterable[str]) -> None:
        #seed_model_ids = self.filter_seeds_without_lineage(seed_model_ids)
        log.info(
            "Running lineage extraction for %d seed models with no outgoing lineage edges",
            len(seed_model_ids),
        )
        if not seed_model_ids:
            return

        queue: Deque[Tuple[str, int]] = deque(
            (seed, 0) for seed in seed_model_ids if normalize_model_id(seed)
        )

        while queue:
            model_id, depth = queue.popleft()
            model_id = normalize_model_id(model_id)
            if not model_id:
                continue
            if model_id in self.processed_models:
                continue
            self.processed_models.add(model_id)

            model_info = self.fetch_model_metadata(model_id)
            if model_info is None:
                log.warning("Model not found on HF: %s", model_id)
                continue

            lineage_candidates = self.extract_lineage_candidates(model_id, model_info)
            if not lineage_candidates:
                continue

            for candidate in lineage_candidates:
                # --- Interactive override (unchanged) ---
                if self.interactive:
                    candidate = _prompt_user_override(candidate)
                    if candidate is None:
                        continue

                # --- Validate base_id / child_id BEFORE merging ---
                validated, status = self._validate_candidate_for_merge(candidate)
                if validated is None:
                    log.warning(
                        "Skipping edge %s -[%s]-> %s : %s",
                        candidate.child_id, candidate.kind, candidate.base_id, status,
                    )
                    continue
                if validated is not candidate:
                    log.info(
                        "Validated edge %s -[%s]-> %s (%s)",
                        validated.child_id, validated.kind, validated.base_id, status,
                    )
                candidate = validated

                edge_key = (
                    candidate.child_id.lower(),
                    candidate.kind,
                    candidate.base_id.lower(),
                )
                self._write_lineage_edge(candidate)
                if self.write_to_neo4j and candidate.confidence == "high":
                    self._merge_lineage_edge(candidate)
                self.created_edges.add(edge_key)

                if depth < self.max_depth and confidence_at_least(
                    candidate.confidence, self.min_traverse_confidence
                ):
                    queue.append((candidate.base_id, depth + 1))

        log.info("Lineage extraction complete.")
        log.info("Processed unique models: %d", len(self.processed_models))
        log.info("Edges written to %s: %d",
                 self.edges_output_path, self.edges_written)
        log.info("HF 404 model ids: %d", len(self.not_found_models))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read Hugging Face model IDs, crawl lineage ancestors, and write lineage edges to Neo4j."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT_FILE,
                        help="Input file with model IDs (.csv, .txt, .jsonl, .json).")
    parser.add_argument("--max-depth", type=int, default=DEFAULT_MAX_DEPTH,
                        help="Maximum ancestor traversal depth.")
    parser.add_argument("--min-traverse-confidence", choices=["low", "medium", "high"],
                        default=DEFAULT_MIN_TRAVERSE_CONFIDENCE,
                        help="Only traverse parents at or above this confidence.")
    parser.add_argument("--neo4j-uri", default=os.getenv("NEO4J_URI", DEFAULT_NEO4J_URI))
    parser.add_argument("--neo4j-user", default=os.getenv("NEO4J_USER", DEFAULT_NEO4J_USER))
    parser.add_argument("--neo4j-password", default=os.getenv("NEO4J_PASSWORD", DEFAULT_NEO4J_PASSWORD))
    parser.add_argument("--hf-token", default=os.getenv("HF_TOKEN"))
    parser.add_argument("--use-openai-inference", action="store_true", default=True,
                        help="Use LLM when HF explicit metadata is absent or below high confidence.")
    parser.add_argument("--openai-api-key", default=os.getenv("OPENAI_API_KEY"))
    parser.add_argument("--openai-model", default=os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL))
    parser.add_argument("--interactive", action="store_true", default=False,
                        help="Pause before each edge to accept, skip, or override.")
    parser.add_argument("--edges-output", default=DEFAULT_EDGES_OUTPUT_FILE,
                        help="CSV file to append found edges to (columns: model_id, base_id, inference_type, confidence, inference_source).")
    parser.add_argument("--csv-only", action="store_true", default=True,
                        help="Only write CSV output and skip Neo4j relationship writes.")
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

    finder = LineageFinder(
        neo4j_uri=args.neo4j_uri,
        neo4j_user=args.neo4j_user,
        neo4j_password=args.neo4j_password,
        hf_token=args.hf_token,
        max_depth=args.max_depth,
        min_traverse_confidence=args.min_traverse_confidence,
        openai_api_key=args.openai_api_key,
        openai_model=args.openai_model,
        use_openai_inference=args.use_openai_inference,
        interactive=args.interactive,
        edges_output_path=args.edges_output,
        write_to_neo4j=not args.csv_only,
    )
    try:
        finder.run_for_seeds(seed_model_ids)
    finally:
        finder.close()


if __name__ == "__main__":
    main()