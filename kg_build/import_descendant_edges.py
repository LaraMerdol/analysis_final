"""Import descendant edges from CSV into Neo4j without duplicating existing relationships.

Expected CSV columns:
    seed_id, child_id, relation_type, confidence, evidence, depth

The relationship direction matches the current exporter:
    (child)-[:IS_*]->(seed)

The script checks whether that relationship already exists before creating it.
If the edge is already present, it is skipped.
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Set, Tuple

from neo4j import GraphDatabase


DEFAULT_INPUT = "descendant_edges.csv"
DEFAULT_NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
DEFAULT_NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
DEFAULT_NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", os.getenv("NEO4J_PASS", "01234567"))

ALLOWED_REL_TYPES = {
    "IS_ADAPTER_OF",
    "IS_FINETUNED_FROM",
    "IS_QUANTIZED_FROM",
    "IS_MERGE_OF",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class EdgeRow:
    seed_id: str
    child_id: str
    relation_type: str
    confidence: str
    evidence: str
    depth: str


def clean(value: object) -> str:
    return str(value).strip() if value is not None else ""


def normalize_relation_type(value: object) -> Optional[str]:
    rel = clean(value).upper()
    return rel if rel in ALLOWED_REL_TYPES else None


def load_edges(path: Path) -> Iterable[EdgeRow]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            seed_id = clean(row.get("seed_id"))
            child_id = clean(row.get("child_id"))
            relation_type = clean(row.get("relation_type"))
            confidence = clean(row.get("confidence"))
            evidence = clean(row.get("evidence"))
            depth = clean(row.get("depth"))

            if not seed_id or not child_id or not relation_type:
                log.warning("Skipping incomplete row: %s", row)
                continue

            rel = normalize_relation_type(relation_type)
            if not rel:
                log.warning("Skipping row with unsupported relation type %r: %s", relation_type, row)
                continue

            yield EdgeRow(
                seed_id=seed_id,
                child_id=child_id,
                relation_type=rel,
                confidence=confidence or "high",
                evidence=evidence,
                depth=depth,
            )


class Neo4jEdgeImporter:
    def __init__(self, uri: str, user: str, password: str):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self) -> None:
        self.driver.close()

    def edge_exists(self, seed_id: str, child_id: str, relation_type: str) -> bool:
        query = f"""
        MATCH (child {{id: $child_id}})-[r:{relation_type}]->(seed {{id: $seed_id}})
        RETURN count(r) AS edge_count
        """
        with self.driver.session() as session:
            record = session.run(query, seed_id=seed_id, child_id=child_id).single()
            return bool(record and record["edge_count"])

    def create_edge(self, edge: EdgeRow) -> None:
        query = f"""
        MATCH (child {{id: $child_id}})
        MATCH (seed {{id: $seed_id}})
        MERGE (child)-[r:{edge.relation_type}]->(seed)
        ON CREATE SET
            r.confidence = $confidence,
            r.evidence = $evidence,
            r.depth = $depth,
            r.source = 'csv_import'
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read descendant edges from CSV, check Neo4j, and create only missing relationships."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT, help="CSV file containing descendant edges.")
    parser.add_argument("--neo4j-uri", default=DEFAULT_NEO4J_URI)
    parser.add_argument("--neo4j-user", default=DEFAULT_NEO4J_USER)
    parser.add_argument("--neo4j-password", default=DEFAULT_NEO4J_PASSWORD)
    parser.add_argument("--dry-run", action="store_true", help="Check edges but do not create anything.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    importer = Neo4jEdgeImporter(args.neo4j_uri, args.neo4j_user, args.neo4j_password)
    seen: Set[Tuple[str, str, str]] = set()

    created = 0
    skipped_existing = 0
    skipped_duplicate_rows = 0

    try:
        for index, edge in enumerate(load_edges(input_path), 1):
            key = (edge.seed_id.lower(), edge.child_id.lower(), edge.relation_type)
            if key in seen:
                skipped_duplicate_rows += 1
                continue
            seen.add(key)

            if importer.edge_exists(edge.seed_id, edge.child_id, edge.relation_type):
                skipped_existing += 1
                continue

            if args.dry_run:
                log.info("[dry-run] would create %s -> %s (%s)", edge.child_id, edge.seed_id, edge.relation_type)
                created += 1
                continue

            importer.create_edge(edge)
            created += 1
            log.info("Created %s -> %s (%s)", edge.child_id, edge.seed_id, edge.relation_type)

        log.info(
            "Done. created=%d, skipped_existing=%d, skipped_duplicate_rows=%d",
            created,
            skipped_existing,
            skipped_duplicate_rows,
        )
    finally:
        importer.close()


if __name__ == "__main__":
    main()