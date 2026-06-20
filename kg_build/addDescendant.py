"""Discover descendants for all SEModel nodes using Hugging Face metadata.

The script does three things:
1. Reads all `:SEModel` nodes from Neo4j.
2. Uses the Hugging Face Hub API to search for likely descendant models.
3. Validates each candidate by checking whether its metadata points back to
   the current seed through a `base_model:*:<id>` relation.

The result is written as CSV rows with the discovered child model, its parent
seed, relation type, confidence, and evidence. Optionally, the rows can also
be merged back into Neo4j.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, Iterator, List, Optional, Set, Tuple

from huggingface_hub import HfApi
from huggingface_hub.utils import HfHubHTTPError, RepositoryNotFoundError
from neo4j import GraphDatabase


DEFAULT_NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
DEFAULT_NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
DEFAULT_NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", os.getenv("NEO4J_PASS", "01234567"))
DEFAULT_OUTPUT = "descendant_edges.csv"
DEFAULT_SEARCH_LIMIT = 50
DEFAULT_MAX_DEPTH = 4

REL_KIND_TO_EDGE = {
	"adapter": "IS_ADAPTER_OF",
	"finetune": "IS_FINETUNED_FROM",
	"quantized": "IS_QUANTIZED_FROM",
	"merge": "IS_MERGE_OF",
}
VALID_REL_KINDS = set(REL_KIND_TO_EDGE.keys())
RATE_LIMIT_MESSAGES = (
	"rate limit",
	"quota of 1000 api requests per 5 minutes period",
	"too many requests",
	"429",
)


logging.basicConfig(
	level=logging.INFO,
	format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DescendantEdge:
	seed_id: str
	child_id: str
	relation_kind: str
	confidence: str
	evidence: str
	depth: int


def clean(value: object) -> Optional[str]:
	if value is None:
		return None
	text = str(value).strip()
	return text if text else None


def normalize_model_id(value: object) -> Optional[str]:
	text = clean(value)
	if not text:
		return None
	return text.strip("/")


def ids_match(left: str, right: str) -> bool:
	left_id = normalize_model_id(left)
	right_id = normalize_model_id(right)
	if not left_id or not right_id:
		return False
	return left_id.lower() == right_id.lower()


def is_rate_limit_error(exc: BaseException) -> bool:
	message = str(exc).lower()
	return any(token in message for token in RATE_LIMIT_MESSAGES)


def sleep_for_rate_limit(attempt: int, retry_after: Optional[int] = None) -> None:
	if retry_after and retry_after > 0:
		wait_seconds = retry_after
	else:
		wait_seconds = min(300, max(5, 2 ** attempt * 5))
	log.warning("Hugging Face rate limit hit; waiting %s seconds before retrying.", wait_seconds)
	time.sleep(wait_seconds)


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


def parse_lineage_from_tags(tags: Iterable[object]) -> List[Tuple[str, str, str]]:
	out: List[Tuple[str, str, str]] = []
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
			out.append((kind, base_id, tag))
	return out


def parse_lineage_from_card_data(card_data: Any) -> List[Tuple[str, str, str]]:
	out: List[Tuple[str, str, str]] = []
	card_data = to_jsonable(card_data)
	if not isinstance(card_data, dict):
		return out

	rel = clean(card_data.get("base_model_relation"))
	rel = rel.lower() if rel else "finetune"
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
		out.append((rel, base_id, f"cardData.base_model={base_id}; cardData.base_model_relation={rel}"))
	return out


def parse_lineage_from_base_models(base_models: Any) -> List[Tuple[str, str, str]]:
	out: List[Tuple[str, str, str]] = []
	if not base_models:
		return out

	if isinstance(base_models, list):
		for item in base_models:
			if isinstance(item, str):
				base_id = normalize_model_id(item)
				if base_id:
					out.append(("finetune", base_id, str(item)))
			elif isinstance(item, dict):
				base_id = normalize_model_id(item.get("id") or item.get("modelId") or item.get("name"))
				rel = clean(item.get("base_model_relation") or item.get("relation") or item.get("type"))
				rel = rel.lower() if rel else "finetune"
				if rel not in VALID_REL_KINDS:
					rel = "finetune"
				if base_id:
					out.append((rel, base_id, json.dumps(item, ensure_ascii=True)))
	elif isinstance(base_models, dict):
		base_id = normalize_model_id(base_models.get("id") or base_models.get("modelId") or base_models.get("name"))
		rel = clean(base_models.get("base_model_relation") or base_models.get("relation") or base_models.get("type"))
		rel = rel.lower() if rel else "finetune"
		if rel not in VALID_REL_KINDS:
			rel = "finetune"
		if base_id:
			out.append((rel, base_id, json.dumps(base_models, ensure_ascii=True)))
	else:
		base_id = normalize_model_id(base_models)
		if base_id:
			out.append(("finetune", base_id, str(base_models)))

	return out


def parse_lineage_from_info(model_info: Any) -> List[Tuple[str, str, str]]:
	info = to_jsonable(model_info)
	if not isinstance(info, dict):
		return []

	candidates: List[Tuple[str, str, str]] = []
	candidates.extend(parse_lineage_from_tags(info.get("tags") or []))
	candidates.extend(parse_lineage_from_card_data(info.get("cardData") or info.get("card_data") or {}))
	candidates.extend(parse_lineage_from_base_models(info.get("baseModels") or info.get("base_models") or []))

	best: Dict[Tuple[str, str], Tuple[str, str, str]] = {}
	for kind, base_id, evidence in candidates:
		key = (kind, base_id.lower())
		best[key] = (kind, base_id, evidence)
	return list(best.values())


class Neo4jRepo:
	def __init__(self, driver):
		self.driver = driver

	def list_semodel_ids(self) -> List[str]:
		query = """
		MATCH (m:SEModel)
		RETURN DISTINCT m.id AS id
		ORDER BY m.id
		"""
		with self.driver.session() as session:
			return [row["id"] for row in session.run(query) if row["id"]]

	def merge_edge(self, edge: DescendantEdge) -> None:
		rel_type = REL_KIND_TO_EDGE[edge.relation_kind]
		query = f"""
		MERGE (seed:SEModel {{id: $seed_id}})
		MERGE (child:Model {{id: $child_id}})
		MERGE (child)-[r:{rel_type}]->(seed)
		SET r.confidence = $confidence,
			r.evidence = $evidence,
			r.source = 'huggingface',
			r.depth = $depth
		"""
		with self.driver.session() as session:
			session.run(
				query,
				seed_id=edge.seed_id,
				child_id=edge.child_id,
				confidence=edge.confidence,
				evidence=edge.evidence,
				depth=edge.depth,
			)


class HuggingFaceDescendantCrawler:
	def __init__(self, token: Optional[str] = None, search_limit: int = DEFAULT_SEARCH_LIMIT, max_depth: int = DEFAULT_MAX_DEPTH):
		self.api = HfApi(token=token)
		self.search_limit = search_limit
		self.max_depth = max_depth
		self._model_info_cache: Dict[str, Optional[Any]] = {}
		self._search_cache: Dict[str, List[str]] = {}

	def fetch_model_info(self, repo_id: str, retries: int = 3) -> Optional[Any]:
		repo_id = normalize_model_id(repo_id)
		if not repo_id:
			return None
		if repo_id in self._model_info_cache:
			return self._model_info_cache[repo_id]

		for attempt in range(retries + 1):
			try:
				info = self.api.model_info(repo_id)
				self._model_info_cache[repo_id] = info
				return info
			except RepositoryNotFoundError:
				self._model_info_cache[repo_id] = None
				return None
			except HfHubHTTPError as exc:
				status = getattr(getattr(exc, "response", None), "status_code", None)
				if status in (401, 403):
					self._model_info_cache[repo_id] = None
					return None
				if status == 429 or is_rate_limit_error(exc):
					retry_after = getattr(getattr(exc, "response", None), "headers", {}).get("Retry-After")
					try:
						retry_after_int = int(retry_after) if retry_after else None
					except (TypeError, ValueError):
						retry_after_int = None
					if attempt < retries:
						sleep_for_rate_limit(attempt, retry_after_int)
						continue
					log.warning("Skipping %s after repeated Hugging Face rate limits.", repo_id)
					self._model_info_cache[repo_id] = None
					return None
				if attempt < retries:
					time.sleep(min(10, 2 ** attempt))
					continue
				log.warning("Skipping %s after Hugging Face error: %s", repo_id, exc)
				self._model_info_cache[repo_id] = None
				return None
			except Exception as exc:
				if is_rate_limit_error(exc) and attempt < retries:
					sleep_for_rate_limit(attempt)
					continue
				if is_rate_limit_error(exc):
					log.warning("Skipping %s after Hugging Face rate limits.", repo_id)
					self._model_info_cache[repo_id] = None
					return None
				if attempt < retries:
					time.sleep(min(10, 2 ** attempt))
					continue
				log.warning("Skipping %s after Hugging Face error: %s", repo_id, exc)
				self._model_info_cache[repo_id] = None
				return None

		self._model_info_cache[repo_id] = None
		return None

	def search_candidates(self, query: str) -> List[str]:
		query = clean(query) or ""
		if not query:
			return []
		cached = self._search_cache.get(query)
		if cached is not None:
			return cached

		candidates: List[str] = []
		try:
			models = list(
				self.api.list_models(
					search=query,
					sort="downloads",
					direction=-1,
					limit=self.search_limit,
				)
			)
			for model in models:
				model_id = normalize_model_id(getattr(model, "id", None))
				if model_id and model_id not in candidates:
					candidates.append(model_id)
		except HfHubHTTPError as exc:
			if is_rate_limit_error(exc):
				log.warning("Hugging Face rate limit hit during search for %s; pausing and continuing.", query)
				sleep_for_rate_limit(0)
			else:
				log.warning("Hugging Face search failed for %s: %s", query, exc)
		except Exception as exc:
			if is_rate_limit_error(exc):
				log.warning("Hugging Face rate limit hit during search for %s; pausing and continuing.", query)
				sleep_for_rate_limit(0)
			else:
				log.warning("Hugging Face search failed for %s: %s", query, exc)

		self._search_cache[query] = candidates
		return candidates

	def descendant_edges_for_seed(self, seed_id: str) -> List[DescendantEdge]:
		seed_id = normalize_model_id(seed_id)
		if not seed_id:
			return []

		edges: List[DescendantEdge] = []
		seen: Set[str] = {seed_id.lower()}
		queue: Deque[Tuple[str, int]] = deque([(seed_id, 0)])

		while queue:
			current_id, depth = queue.popleft()
			if depth >= self.max_depth:
				continue

			search_terms = {
				current_id,
				current_id.split("/")[-1],
			}

			for term in search_terms:
				for candidate_id in self.search_candidates(term):
					candidate_key = candidate_id.lower()
					if candidate_key in seen:
						continue

					info = self.fetch_model_info(candidate_id)
					if info is None:
						continue

					relation_hits = []
					for kind, base_id, evidence in parse_lineage_from_info(info):
						if ids_match(base_id, current_id):
							relation_hits.append((kind, evidence))

					if not relation_hits:
						continue

					seen.add(candidate_key)
					for kind, evidence in relation_hits:
						edges.append(
							DescendantEdge(
								seed_id=seed_id,
								child_id=candidate_id,
								relation_kind=kind,
								confidence="high",
								evidence=evidence,
								depth=depth + 1,
							)
						)
					queue.append((candidate_id, depth + 1))

		return edges


class EdgeCsvSink:
	def __init__(self, path: Path):
		self.path = path
		self.path.parent.mkdir(parents=True, exist_ok=True)
		self.file = self.path.open("a", newline="", encoding="utf-8")
		self.writer = csv.writer(self.file)
		if self.file.tell() == 0:
			self.writer.writerow(["seed_id", "child_id", "relation_type", "confidence", "evidence", "depth"])
			self.file.flush()

	def write_edge(self, edge: DescendantEdge) -> None:
		self.writer.writerow([
			edge.seed_id,
			edge.child_id,
			REL_KIND_TO_EDGE[edge.relation_kind],
			edge.confidence,
			edge.evidence,
			edge.depth,
		])
		self.file.flush()

	def close(self) -> None:
		self.file.close()


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Match all SEModel nodes and discover Hugging Face descendant models and relations."
	)
	parser.add_argument("--neo4j-uri", default=DEFAULT_NEO4J_URI)
	parser.add_argument("--neo4j-user", default=DEFAULT_NEO4J_USER)
	parser.add_argument("--neo4j-password", default=DEFAULT_NEO4J_PASSWORD)
	parser.add_argument("--hf-token", default=os.getenv("HF_TOKEN"))
	parser.add_argument("--output", default=DEFAULT_OUTPUT)
	parser.add_argument("--search-limit", type=int, default=DEFAULT_SEARCH_LIMIT)
	parser.add_argument("--max-depth", type=int, default=DEFAULT_MAX_DEPTH)
	parser.add_argument("--merge", action="store_true", help="Also MERGE the discovered edges into Neo4j.")
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	if args.max_depth < 0:
		raise ValueError("--max-depth must be >= 0")

	driver = GraphDatabase.driver(args.neo4j_uri, auth=(args.neo4j_user, args.neo4j_password))
	repo = Neo4jRepo(driver)
	crawler = HuggingFaceDescendantCrawler(
		token=args.hf_token,
		search_limit=args.search_limit,
		max_depth=args.max_depth,
	)

	try:
		seed_ids = repo.list_semodel_ids()
		if not seed_ids:
			log.warning("No SEModel nodes found in Neo4j.")
			return

		log.info("Found %d SEModel seeds", len(seed_ids))
		sink = EdgeCsvSink(Path(args.output))
		for index, seed_id in enumerate(seed_ids, 1):
			log.info("[%d/%d] Crawling descendants for %s", index, len(seed_ids), seed_id)
			edges = crawler.descendant_edges_for_seed(seed_id)
			log.info("    discovered %d descendant edges", len(edges))

			if args.merge:
				for edge in edges:
					repo.merge_edge(edge)

			for edge in edges:
				sink.write_edge(edge)

		sink.close()
		log.info("Wrote descendant edges incrementally to %s", args.output)
	finally:
		driver.close()


if __name__ == "__main__":
	main()
