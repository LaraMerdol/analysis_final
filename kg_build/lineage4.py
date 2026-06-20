"""
Resolve and reconcile model-derivation edges (IS_FINETUNED_FROM,
IS_QUANTIZED_FROM, IS_DISTILLED_FROM, ...) from a CSV against a Neo4j
graph and the Hugging Face Hub.

Pipeline for each row:
  1. Does m2.id exist in Neo4j as (:Model {id: m2.id})? Matching is
     case-insensitive; the canonical cased id from the graph wins.
       - If yes, we're done (optionally MERGE the edge).
  2. If not, save to `missing_in_neo4j.csv`, then ask Hugging Face.
  3. If HF knows the repo (case-insensitive), trust that id.
  4. If HF says it doesn't exist, try name-based recovery:
        a. Look for a Model in Neo4j whose id ends with "/<name>"
           (case-insensitive). Unique hit wins.
        b. Otherwise, search HF for repos whose last segment matches
           `<name>` (case-insensitive) and pick the most-downloaded one.
  5. Write the resolution to `resolutions.csv`. If --merge is passed, MERGE
     the (m1)-[:<REL>]->(m2_resolved) relationship using the rel-type from
     the CSV (whitelisted).

Usage:
    pip install neo4j huggingface_hub
    python resolve_base_models.py [--merge]
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

from huggingface_hub import HfApi
from huggingface_hub.utils import HfHubHTTPError, RepositoryNotFoundError
from neo4j import GraphDatabase, Driver


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("resolve")


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Row:
    m1_id: str
    m2_id: str
    rel_type: str
    confidence: str
    evidence: str


@dataclass
class Resolution:
    m1_id: str
    original_m2_id: str
    resolved_m2_id: Optional[str]
    status: str          # "in_neo4j" | "hf_verified" | "neo4j_name_match"
                         # | "hf_name_search" | "unresolved"
    note: str = ""


# ---------------------------------------------------------------------------
# Neo4j helpers
# ---------------------------------------------------------------------------

class Neo4jRepo:
    """
    Thin wrapper. We assume Model nodes use an `id` property that equals the
    Hugging Face repo id (e.g. "meta-llama/Llama-3.1-8B"). Adjust the label /
    property name if your graph differs. All id comparisons are
    case-insensitive; the canonical casing stored in Neo4j is always
    returned.
    """

    NODE_LABEL = "Model"
    ID_PROP = "id"

    # Relationship types we're willing to MERGE. Relationship types can't be
    # parameterized in Cypher, so we whitelist to block injection. Extend as
    # your schema grows.
    ALLOWED_REL_TYPES: set[str] = {
        "IS_FINETUNED_FROM",
        "IS_QUANTIZED_FROM",
        "IS_DISTILLED_FROM",
        "IS_ADAPTER_OF",
        "IS_MERGE_OF",
        "IS_VARIANT_OF",
        "IS_DERIVED_FROM",
        "TRAINED_ON",
    }

    def __init__(self, driver: Driver):
        self.driver = driver

    def get_canonical_model_id(self, model_id: str) -> Optional[str]:
        """Return canonical graph id for an exact-or-case-insensitive match."""
        cypher = (
            f"MATCH (m:{self.NODE_LABEL}) "
            f"WHERE toLower(m.{self.ID_PROP}) = toLower($id) "
            f"RETURN m.{self.ID_PROP} AS id "
            # Prefer exact-case match if one exists.
            f"ORDER BY CASE WHEN m.{self.ID_PROP} = $id THEN 0 ELSE 1 END "
            "LIMIT 1"
        )
        with self.driver.session() as s:
            rec = s.run(cypher, id=model_id).single()
            return rec["id"] if rec is not None else None

    def model_exists(self, model_id: str) -> bool:
        return self.get_canonical_model_id(model_id) is not None

    def find_by_name(self, name: str) -> list[str]:
        """Find Model nodes whose id ends with '/<name>' (case-insensitive)."""
        cypher = (
            f"MATCH (m:{self.NODE_LABEL}) "
            f"WHERE toLower(m.{self.ID_PROP}) ENDS WITH toLower($suffix) "
            f"RETURN m.{self.ID_PROP} AS id"
        )
        with self.driver.session() as s:
            return [r["id"] for r in s.run(cypher, suffix=f"/{name}")]

    def merge_relationship(
        self,
        m1_id: str,
        m2_id: str,
        rel_type: str,
        confidence: str,
        evidence: str,
    ) -> None:
        """MERGE (m1)-[r:<rel_type>]->(m2) with confidence/evidence props."""
        rel = (rel_type or "").strip().upper()
        if rel not in self.ALLOWED_REL_TYPES or confidence not in { "high"}:
            raise ValueError(
                f"Refusing to MERGE unknown relationship type {rel!r}. "
                f"Add it to Neo4jRepo.ALLOWED_REL_TYPES if it's legitimate."
            )
        cypher = f"""
        MERGE (a:{self.NODE_LABEL} {{{self.ID_PROP}: $m1}})
        MERGE (b:{self.NODE_LABEL} {{{self.ID_PROP}: $m2}})
        MERGE (a)-[r:{rel}]->(b)
        SET r.confidence = $confidence,
            r.evidence   = $evidence,
            r.updated_at = datetime()
        """
        with self.driver.session() as s:
            s.run(
                cypher,
                m1=m1_id,
                m2=m2_id,
                confidence=confidence,
                evidence=evidence,
            )


# ---------------------------------------------------------------------------
# Hugging Face helpers
# ---------------------------------------------------------------------------

class HFResolver:
    def __init__(self, token: Optional[str] = None):
        self.api = HfApi(token=token)

    # -- core lookups -------------------------------------------------------

    def _try_model_info(self, repo_id: str) -> Optional[str]:
        """Return canonical id if HF knows it; None on 404; None on error."""
        try:
            info = self.api.model_info(repo_id)
            return getattr(info, "id", None) or repo_id
        except RepositoryNotFoundError:
            return None
        except HfHubHTTPError as e:
            if e.response is not None and e.response.status_code in (401, 403):
                # Exists, just not readable by us.
                return repo_id
            log.warning("HF error for %s: %s", repo_id, e)
            return None

    def resolve_repo_id(self, repo_id: str) -> Optional[str]:
        """
        Resolve to the canonical HF repo id, case-insensitively.
        Tries exact, lowercase, then a bounded search.
        """
        # 1) Try as given.
        hit = self._try_model_info(repo_id)
        if hit:
            return hit

        # 2) Try lowercased — HF repo ids are case-sensitive on the server,
        #    but users frequently mis-case them.
        lowered = repo_id.lower()
        if lowered != repo_id:
            hit = self._try_model_info(lowered)
            if hit:
                return hit

        # 3) Search the index and look for a case-insensitive id match.
        try:
            models = list(self.api.list_models(search=repo_id, limit=50))
        except HfHubHTTPError as e:
            log.warning("HF search failed for %s: %s", repo_id, e)
            return None
        for m in models:
            if m.id.lower() == lowered:
                return m.id
        return None

    def repo_exists(self, repo_id: str) -> bool:
        return self.resolve_repo_id(repo_id) is not None

    # -- name-based recovery ------------------------------------------------

    def most_popular_with_name(self, name: str) -> Optional[str]:
        """
        Search HF for models whose id contains `name`, prefer ones whose last
        segment matches `name` case-insensitively, and pick the one with the
        highest download count.
        """
        try:
            models = list(
                self.api.list_models(
                    search=name,
                    sort="downloads",
                    direction=-1,
                    limit=25,
                )
            )
        except HfHubHTTPError as e:
            log.warning("HF search failed for %s: %s", name, e)
            return None

        name_lower = name.lower()
        exact = [
            m for m in models
            if m.id.split("/")[-1].lower() == name_lower
        ]
        candidates = exact or models
        if not candidates:
            return None
        # list_models already sorts by downloads desc when sort="downloads".
        return candidates[0].id


# ---------------------------------------------------------------------------
# Resolution logic
# ---------------------------------------------------------------------------

def resolve_row(
    row: Row,
    repo: Neo4jRepo,
    hf: HFResolver,
    missing_writer: csv.writer,
) -> Resolution:
    m2 = row.m2_id

    # 1. Already in Neo4j (case-insensitive).
    neo4j_canonical = repo.get_canonical_model_id(m2)
    if neo4j_canonical:
        note = "" if neo4j_canonical == m2 else f"case-normalized to '{neo4j_canonical}'"
        return Resolution(row.m1_id, m2, neo4j_canonical, "in_neo4j", note=note)

    # Save the miss.
    missing_writer.writerow([row.m1_id, m2, row.rel_type])

    # 2. Ask Hugging Face (case-insensitive).
    hf_canonical = hf.resolve_repo_id(m2)
    if hf_canonical:
        note = "exists on HF, not yet in Neo4j"
        if hf_canonical != m2:
            note += f" (canonicalized to '{hf_canonical}')"
        return Resolution(row.m1_id, m2, hf_canonical, "hf_verified", note=note)

    # 3. Name-based recovery.
    name = m2 if "/" not in m2 else m2.split("/", 1)[1]

    # 3a. Neo4j name match.
    matches = repo.find_by_name(name)
    if len(matches) == 1:
        return Resolution(
            row.m1_id, m2, matches[0], "neo4j_name_match",
            note=f"unique Neo4j match by name '{name}'",
        )
    if len(matches) > 1:
        log.info("Ambiguous Neo4j match for '%s': %s", name, matches)

    # 3b. HF popularity search.
    popular = hf.most_popular_with_name(name)
    if popular:
        # Case-insensitive membership check.
        popular_lower = popular.lower()
        matches_lower = {x.lower() for x in matches}
        if matches and popular_lower in matches_lower:
            return Resolution(
                row.m1_id, m2, popular, "neo4j_name_match",
                note=f"picked '{popular}' — most downloads among Neo4j matches",
            )
        return Resolution(
            row.m1_id, m2, popular, "hf_name_search",
            note=f"picked most-downloaded HF model for name '{name}'",
        )

    return Resolution(
        row.m1_id, m2, None, "unresolved",
        note=f"no HF repo, no Neo4j match for '{name}'",
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="C:\\Users\\laram\\Desktop\\analysis_final\\found_edges.csv",
                    help="Input CSV path")
    ap.add_argument("--neo4j-uri", default="bolt://localhost:7687")
    ap.add_argument("--neo4j-user", default="neo4j")
    ap.add_argument("--neo4j-password", default="01234567")
    ap.add_argument("--hf-token",
                    default="")
    ap.add_argument("--merge", action="store_true", default=True,
                    help="MERGE resolved relationships back into Neo4j.")
    ap.add_argument("--missing-file", default="missing_in_neo4j.csv")
    ap.add_argument("--out-file", default="resolutions.csv")
    ap.add_argument("--sleep", type=float, default=0.0,
                    help="Seconds to sleep between HF calls (rate limiting).")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        log.error("Input CSV not found: %s", csv_path)
        return 1

    driver = GraphDatabase.driver(
        args.neo4j_uri, auth=(args.neo4j_user, args.neo4j_password)
    )
    repo = Neo4jRepo(driver)
    hf = HFResolver(token=args.hf_token)

    resolutions: list[Resolution] = []

    # utf-8-sig transparently strips a BOM if present.
    with open(csv_path, newline="", encoding="utf-8-sig") as f_in, \
         open(args.missing_file, "w", newline="", encoding="utf-8") as f_miss, \
         open(args.out_file, "w", newline="", encoding="utf-8") as f_out:

        reader = csv.DictReader(f_in)
        miss_writer = csv.writer(f_miss)
        miss_writer.writerow(["m1.id", "m2.id", "type"])

        out_writer = csv.DictWriter(
            f_out,
            fieldnames=[
                "m1_id", "original_m2_id", "resolved_m2_id",
                "status", "note",
            ],
        )
        out_writer.writeheader()

        for i, raw in enumerate(reader, 1):
            row = Row(
                m1_id=raw["m1.id"],
                m2_id=raw["m2.id"],
                rel_type=raw["type(r)"],
                confidence=raw.get("r.confidence", ""),
                evidence=raw.get("r.evidence", ""),
            )
            try:
                res = resolve_row(row, repo, hf, miss_writer)
            except Exception as e:  # keep the batch going
                log.exception("Row %d failed (%s): %s", i, row.m2_id, e)
                res = Resolution(row.m1_id, row.m2_id, None, "unresolved",
                                 note=f"error: {e}")

            resolutions.append(res)
            out_writer.writerow(asdict(res))

            log.info("[%d] %s -[%s]-> %s (%s) %s",
                     i, row.m2_id, row.rel_type,
                     res.resolved_m2_id, res.status, res.note)

            if args.merge and res.resolved_m2_id:
                try:
                    repo.merge_relationship(
                        res.m1_id, res.resolved_m2_id,
                        row.rel_type,
                        row.confidence, row.evidence,
                    )
                except Exception as e:
                    log.exception("MERGE failed for %s -[%s]-> %s: %s",
                                  res.m1_id, row.rel_type,
                                  res.resolved_m2_id, e)

            if args.sleep:
                time.sleep(args.sleep)

    driver.close()

    # Summary
    by_status: dict[str, int] = {}
    for r in resolutions:
        by_status[r.status] = by_status.get(r.status, 0) + 1
    log.info("Done. Totals: %s", by_status)
    return 0


if __name__ == "__main__":
    sys.exit(main())