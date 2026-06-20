#!/usr/bin/env python3
"""
SE PTM Social Community Detection - Executable Version
Direct Neo4j Database Integration

This is the ACTUAL executable script to run against your Neo4j database.
Modify the connection details at the bottom and run it!

Usage:
    python execute_se_ptm_community_analysis.py
"""

import json
import pandas as pd
import numpy as np
import networkx as nx
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Set, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass, asdict
import os
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Neo4j imports
try:
    from neo4j import GraphDatabase
    NEO4J_AVAILABLE = True
except ImportError:
    NEO4J_AVAILABLE = False
    logger.error("neo4j package not installed. Install with: pip install neo4j")

# Community detection imports
try:
    import community as community_louvain
    LOUVAIN_AVAILABLE = True
except ImportError:
    LOUVAIN_AVAILABLE = False
    logger.warning("python-louvain not installed. Install with: pip install python-louvain")

try:
    from leidenalg import find_partition
    import igraph as ig
    LEIDEN_AVAILABLE = True
except ImportError:
    LEIDEN_AVAILABLE = False
    logger.warning("leidenalg not installed. Install with: pip install leidenalg igraph")


# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class CommunityMetrics:
    """Metrics for a detected community"""
    community_id: int
    members: List[str]
    size: int
    modularity: float
    conductance: float
    density: float
    avg_degree: float
    core_members: List[Tuple[str, float]]

    def to_dict(self):
        return {
            'community_id': self.community_id,
            'members': self.members,
            'size': self.size,
            'modularity': float(self.modularity),
            'conductance': float(self.conductance),
            'density': float(self.density),
            'avg_degree': float(self.avg_degree),
            'core_members': [(name, float(score)) for name, score in self.core_members]
        }


@dataclass
class SETaskAnalysis:
    """Complete analysis for a single SETask"""
    task_id: str
    task_label: str
    num_contributors: int
    num_models: int
    num_communities: int
    modularity_score: float
    bus_factor: float
    specialization_index: float
    network_density: float
    communities: List[Dict]

    def to_dict(self):
        return {
            'task_id': self.task_id,
            'task_label': self.task_label,
            'num_contributors': self.num_contributors,
            'num_models': self.num_models,
            'num_communities': self.num_communities,
            'modularity_score': float(self.modularity_score),
            'bus_factor': float(self.bus_factor),
            'specialization_index': float(self.specialization_index),
            'network_density': float(self.network_density),
            'communities': self.communities
        }


# ============================================================================
# NEO4J CONNECTOR
# ============================================================================

class Neo4jConnector:
    """Direct Neo4j database connector"""

    def __init__(self, uri: str, user: str, password: str):
        """
        Initialize Neo4j connection.
        
        Args:
            uri: Connection URI (e.g., 'bolt://localhost:7687')
            user: Neo4j username
            password: Neo4j password
        """
        self.uri = uri
        self.user = user
        self.password = password
        self.driver = None
        self.session = None

    def connect(self) -> bool:
        """Establish connection to Neo4j"""
        if not NEO4J_AVAILABLE:
            logger.error("neo4j package not available")
            return False

        try:
            self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
            # Test connection
            with self.driver.session() as session:
                session.run("RETURN 1")
            logger.info(f"✓ Connected to Neo4j: {self.uri}")
            return True
        except Exception as e:
            logger.error(f"✗ Failed to connect to Neo4j: {e}")
            return False

    def query(self, cypher: str, **params) -> List[Dict]:
        """Execute Cypher query and return results"""
        try:
            with self.driver.session() as session:
                result = session.run(cypher, **params)
                return [dict(record) for record in result]
        except Exception as e:
            logger.error(f"Query failed: {e}")
            logger.error(f"Cypher: {cypher}")
            return []

    def close(self):
        """Close connection"""
        if self.driver:
            self.driver.close()
            logger.info("Connection closed")


# ============================================================================
# MAIN ANALYZER
# ============================================================================

class Neo4jCommunityAnalyzer:
    """Analyze SE PTM social communities directly from Neo4j"""

    def __init__(self, neo4j: Neo4jConnector):
        """Initialize with Neo4j connector"""
        self.neo4j = neo4j
        self.setasks: Dict[str, Dict] = {}
        self.semodels: Dict[str, Dict] = {}
        self.users: Dict[str, Dict] = {}
        self.analyses: Dict[str, SETaskAnalysis] = {}
        self.bridges: Dict[str, Set[str]] = {}

    # ========================================================================
    # DATA LOADING FROM NEO4J
    # ========================================================================

    def load_setasks(self) -> bool:
        """Load all SETask nodes from Neo4j"""
        logger.info("Loading SETask nodes...")
        query = """
        MATCH (t:SETask)
        RETURN t.id as id, t.label as label, t.description as description
        ORDER BY t.label
        """
        results = self.neo4j.query(query)
        
        for row in results:
            self.setasks[row['id']] = {
                'id': row['id'],
                'label': row['label'],
                'description': row.get('description', '')
            }
        
        logger.info(f"  Loaded {len(self.setasks)} SETask nodes")
        return len(self.setasks) > 0

    def load_semodels_for_task(self, task_id: str) -> Set[str]:
        """Load all SEModels suitable for a task"""
        query = """
        MATCH (m:SEModel)-[:SUITABLE_FOR]->(t:SETask)
        WHERE t.id = $task_id
        RETURN DISTINCT m.id as id, m.name as name, m.downloads as downloads, m.likes as likes
        """
        results = self.neo4j.query(query, task_id=task_id)
        
        model_ids = set()
        for row in results:
            model_id = row['id']
            model_ids.add(model_id)
            self.semodels[model_id] = {
                'id': model_id,
                'name': row.get('name', ''),
                'downloads': row.get('downloads', 0),
                'likes': row.get('likes', 0)
            }
        
        return model_ids

    def load_contributors_for_models(self, model_ids: Set[str]) -> Dict[str, Set[str]]:
        """Load users (contributors) who published models"""
        if not model_ids:
            return {}
        
        model_list = list(model_ids)
        model_count = len(model_list)
        contributors_by_model = {}
        
        logger.info(f"  Loading contributors for {model_count} models...")
        
        # Process in batches to avoid query size issues
        batch_size = 50
        for i in range(0, model_count, batch_size):
            batch = model_list[i:i+batch_size]
            query = """
            UNWIND $model_ids as model_id
            MATCH (u:User)-[:PUBLISHED]->(m:SEModel)
            WHERE m.id = model_id
            RETURN m.id as model_id, 
                   u.username as user_id, 
                   u.username as username,
                   u.fullname as fullname,
                   u.numFollowers as followers
            """
            results = self.neo4j.query(query, model_ids=batch)
            
            for row in results:
                model_id = row['model_id']
                user_id = row['user_id']
                
                if model_id not in contributors_by_model:
                    contributors_by_model[model_id] = set()
                contributors_by_model[model_id].add(user_id)
                
                # Store user info
                if user_id not in self.users:
                    self.users[user_id] = {
                        'id': user_id,
                        'username': row.get('username', user_id),
                        'fullname': row.get('fullname', row.get('username', user_id)),
                        'followers': row.get('followers', 0)
                    }
        
        logger.info(f"    Loaded {len(self.users)} unique contributors")
        return contributors_by_model

    # ========================================================================
    # GRAPH CONSTRUCTION
    # ========================================================================

    def build_social_graph(self, task_id: str, 
                          model_ids: Set[str],
                          contributors_by_model: Dict[str, Set[str]]) -> nx.Graph:
        """
        Build collaboration network for a task.
        
        Nodes: Contributors (Users)
        Edges: Collaborations (co-authored models)
        Weights: Number of shared models
        """
        logger.info(f"  Building social graph for task {task_id}...")
        
        G = nx.Graph()
        
        # Get all contributors for this task
        all_contributors = set()
        for model_id in model_ids:
            contributors = contributors_by_model.get(model_id, set())
            all_contributors.update(contributors)
        
        if not all_contributors:
            logger.warning(f"    No contributors found for task {task_id}")
            return G
        
        # Add nodes
        for user_id in all_contributors:
            user_info = self.users.get(user_id, {})
            G.add_node(user_id, 
                      username=user_info.get('username', user_id),
                      followers=user_info.get('followers', 0))
        
        # Add edges for co-authored models
        collaboration_strength = defaultdict(lambda: defaultdict(int))
        
        for model_id in model_ids:
            contributors = list(contributors_by_model.get(model_id, set()))
            # Create edges between all pairs of contributors for this model
            for i, u1 in enumerate(contributors):
                for u2 in contributors[i+1:]:
                    collaboration_strength[u1][u2] += 1
                    collaboration_strength[u2][u1] += 1
        
        # Add weighted edges
        for u1, neighbors in collaboration_strength.items():
            for u2, weight in neighbors.items():
                G.add_edge(u1, u2, weight=weight)
        
        logger.info(f"    Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        return G

    # ========================================================================
    # COMMUNITY DETECTION
    # ========================================================================

    def detect_communities(self, G: nx.Graph) -> Tuple[Dict[str, int], float]:
        """Detect communities in graph using Leiden or Louvain"""
        if G.number_of_nodes() < 2:
            return {}, 0.0

        if LEIDEN_AVAILABLE and G.number_of_nodes() < 5000:
            logger.info("  Detecting communities (Leiden algorithm)...")
            return self._detect_leiden(G)
        elif LOUVAIN_AVAILABLE:
            logger.info("  Detecting communities (Louvain algorithm)...")
            return self._detect_louvain(G)
        else:
            logger.info("  Detecting communities (Greedy modularity)...")
            return self._detect_greedy(G)

    def _detect_leiden(self, G: nx.Graph) -> Tuple[Dict[str, int], float]:
        """Use Leiden algorithm"""
        try:
            # Convert to igraph
            g = ig.Graph()
            g.add_vertices(len(G.nodes()))
            node_to_idx = {node: i for i, node in enumerate(G.nodes())}
            
            # Add edges
            edges = [(node_to_idx[u], node_to_idx[v]) for u, v in G.edges()]
            g.add_edges(edges)
            
            # Get weights
            weights = [G[u][v]['weight'] for u, v in G.edges()]
            
            # Find partition
            partition_ig = find_partition(g, ig.community.ModularityOptimizer(), weights=weights)
            
            # Convert back to node IDs
            idx_to_node = {i: node for node, i in node_to_idx.items()}
            partition = {idx_to_node[i]: partition_ig.membership[i] 
                        for i in range(len(g.vs))}
            
            # Calculate modularity
            modularity = nx.algorithms.community.modularity(
                G, 
                [set(nodes) for nodes in partition_ig.communities()],
                weight='weight'
            )
            
            return partition, modularity
        except Exception as e:
            logger.warning(f"    Leiden failed: {e}, falling back to Louvain")
            return self._detect_louvain(G)

    def _detect_louvain(self, G: nx.Graph) -> Tuple[Dict[str, int], float]:
        """Use Louvain algorithm"""
        if not LOUVAIN_AVAILABLE:
            return self._detect_greedy(G)
        
        try:
            partition = community_louvain.best_partition(G, weight='weight')
            modularity = community_louvain.modularity(partition, G, weight='weight')
            return partition, modularity
        except Exception as e:
            logger.warning(f"    Louvain failed: {e}, falling back to greedy")
            return self._detect_greedy(G)

    def _detect_greedy(self, G: nx.Graph) -> Tuple[Dict[str, int], float]:
        """Use greedy modularity optimization"""
        try:
            communities = list(nx.algorithms.community.greedy_modularity_communities(
                G, weight='weight'))
            partition = {}
            for comm_id, nodes in enumerate(communities):
                for node in nodes:
                    partition[node] = comm_id
            
            modularity = nx.algorithms.community.modularity(
                G, communities, weight='weight')
            
            return partition, modularity
        except Exception as e:
            logger.error(f"    All community detection methods failed: {e}")
            return {}, 0.0

    # ========================================================================
    # METRICS COMPUTATION
    # ========================================================================

    def compute_community_metrics(self, G: nx.Graph, 
                                 partition: Dict[str, int]) -> List[CommunityMetrics]:
        """Compute metrics for each community"""
        communities_by_id = defaultdict(set)
        for node, comm_id in partition.items():
            communities_by_id[comm_id].add(node)
        
        metrics_list = []
        
        for comm_id, members in communities_by_id.items():
            size = len(members)
            subgraph = G.subgraph(members).copy()
            
            # Density
            density = nx.density(subgraph) if size > 1 else 0.0
            
            # Average degree
            degrees = [d for n, d in subgraph.degree(weight='weight')]
            avg_degree = np.mean(degrees) if degrees else 0.0
            
            # Betweenness centrality for core members
            if size > 2:
                betweenness = nx.betweenness_centrality(subgraph, weight='weight')
            else:
                betweenness = {node: 0.0 for node in members}
            
            core_members = sorted(betweenness.items(), key=lambda x: x[1], reverse=True)[:5]
            
            # Conductance
            edges_leaving = 0
            for node in members:
                for neighbor in G.neighbors(node):
                    if neighbor not in members:
                        weight = G[node][neighbor].get('weight', 1)
                        edges_leaving += weight
            
            community_volume = sum([d for n, d in subgraph.degree(weight='weight')]) / 2
            conductance = edges_leaving / (2 * community_volume + edges_leaving) if (2 * community_volume + edges_leaving) > 0 else 0.0
            
            metrics = CommunityMetrics(
                community_id=comm_id,
                members=list(members),
                size=size,
                modularity=0.0,
                conductance=conductance,
                density=density,
                avg_degree=avg_degree,
                core_members=core_members
            )
            metrics_list.append(metrics)
        
        return metrics_list

    def compute_bus_factor(self, partition: Dict[str, int]) -> float:
        """Compute bus factor (concentration index)"""
        if not partition:
            return 0.0
        
        total = len(partition)
        community_sizes = Counter(partition.values())
        
        hhi = sum((size / total) ** 2 for size in community_sizes.values())
        min_hhi = 1 / len(community_sizes) if community_sizes else 0
        
        normalized_hhi = (hhi - min_hhi) / (1.0 - min_hhi) if (1.0 - min_hhi) > 0 else 0.0
        return min(1.0, max(0.0, normalized_hhi))

    def compute_specialization(self, task_id: str, 
                              model_ids: Set[str],
                              contributors_by_model: Dict[str, Set[str]]) -> float:
        """Compute specialization index"""
        # Get contributors for this task
        task_contributors = set()
        for model_id in model_ids:
            task_contributors.update(contributors_by_model.get(model_id, set()))
        
        if not task_contributors:
            return 0.0
        
        # Count tasks for each contributor
        task_counts = []
        for user_id in task_contributors:
            query = """
            MATCH (m:SEModel)-[:SUITABLE_FOR]->(t:SETask),
                  (u:User)-[:PUBLISHED]->(m)
            WHERE u.id = $user_id
            RETURN COUNT(DISTINCT t) as num_tasks
            """
            result = self.neo4j.query(query, user_id=user_id)
            if result:
                task_counts.append(result[0]['num_tasks'])
        
        if not task_counts:
            return 0.0
        
        avg_tasks = np.mean(task_counts)
        total_tasks = len(self.setasks)
        
        specialization = 1.0 - (avg_tasks / total_tasks) if total_tasks > 0 else 0.0
        return max(0.0, min(1.0, specialization))

    # ========================================================================
    # ANALYSIS EXECUTION
    # ========================================================================

    def analyze_task(self, task_id: str) -> Optional[SETaskAnalysis]:
        """Complete analysis for one task"""
        task_label = self.setasks.get(task_id, {}).get('label', task_id)
        logger.info(f"\n{'='*60}")
        logger.info(f"Analyzing: {task_label}")
        logger.info(f"{'='*60}")
        
        # Load models
        logger.info("[1/6] Loading models...")
        model_ids = self.load_semodels_for_task(task_id)
        if not model_ids:
            logger.warning(f"  No models found for task {task_id}")
            return None
        logger.info(f"  Found {len(model_ids)} models")
        
        # Load contributors
        logger.info("[2/6] Loading contributors...")
        contributors_by_model = self.load_contributors_for_models(model_ids)
        
        # Build graph
        logger.info("[3/6] Building social graph...")
        G = self.build_social_graph(task_id, model_ids, contributors_by_model)
        
        if G.number_of_nodes() == 0:
            logger.warning(f"  Empty graph for task {task_id}")
            return None
        
        # Detect communities
        logger.info("[4/6] Detecting communities...")
        partition, modularity = self.detect_communities(G)
        num_communities = len(set(partition.values())) if partition else 0
        logger.info(f"  Found {num_communities} communities (modularity: {modularity:.4f})")
        
        # Compute metrics
        logger.info("[5/6] Computing metrics...")
        communities = self.compute_community_metrics(G, partition)
        bus_factor = self.compute_bus_factor(partition)
        specialization = self.compute_specialization(task_id, model_ids, contributors_by_model)
        
        logger.info(f"  Bus Factor: {bus_factor:.4f}")
        logger.info(f"  Specialization: {specialization:.4f}")
        logger.info(f"  Network Density: {nx.density(G):.4f}")
        
        # Create analysis object
        logger.info("[6/6] Finalizing...")
        analysis = SETaskAnalysis(
            task_id=task_id,
            task_label=task_label,
            num_contributors=G.number_of_nodes(),
            num_models=len(model_ids),
            num_communities=num_communities,
            modularity_score=modularity,
            bus_factor=bus_factor,
            specialization_index=specialization,
            network_density=nx.density(G),
            communities=[c.to_dict() for c in communities]
        )
        
        self.analyses[task_id] = analysis
        return analysis

    def analyze_all_tasks(self, limit: Optional[int] = None):
        """Analyze all tasks"""
        task_ids = list(self.setasks.keys())
        if limit:
            task_ids = task_ids[:limit]
        
        for i, task_id in enumerate(task_ids, 1):
            logger.info(f"\n>>> Task {i}/{len(task_ids)} <<<")
            self.analyze_task(task_id)

    def compute_bridges(self):
        """Identify inter-task bridge contributors"""
        logger.info(f"\n{'='*60}")
        logger.info("Computing Inter-Task Bridges")
        logger.info(f"{'='*60}")
        
        query = """
        MATCH (m:SEModel)-[:SUITABLE_FOR]->(t:SETask),
              (u:User)-[:PUBLISHED]->(m)
        WITH u, COLLECT(DISTINCT t.id) as task_ids
        WHERE SIZE(task_ids) > 1
        RETURN u.id as user_id, u.username as username, task_ids
        ORDER BY SIZE(task_ids) DESC
        LIMIT 50
        """
        
        results = self.neo4j.query(query)
        
        for row in results:
            user_id = row['user_id']
            task_ids = set(row['task_ids'])
            self.bridges[user_id] = task_ids
        
        logger.info(f"  Found {len(self.bridges)} bridge contributors")
        
        # Print top bridges
        sorted_bridges = sorted(self.bridges.items(), key=lambda x: len(x[1]), reverse=True)[:10]
        for user_id, tasks in sorted_bridges:
            username = self.users.get(user_id, {}).get('username', user_id)
            logger.info(f"    {username}: {len(tasks)} tasks")

    # ========================================================================
    # EXPORT & VISUALIZATION
    # ========================================================================

    def export_results(self, output_dir: str = './se_ptm_analysis_results'):
        """Export all results to files"""
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"\nExporting results to {output_dir}...")
        
        # Per-task analysis
        for task_id, analysis in self.analyses.items():
            output_file = f"{output_dir}/task_{task_id}_analysis.json"
            with open(output_file, 'w') as f:
                json.dump(analysis.to_dict(), f, indent=2)
        
        logger.info(f"  ✓ Exported {len(self.analyses)} task analyses")
        
        # Bridges
        bridges_file = f"{output_dir}/inter_task_bridges.json"
        bridges_data = {
            user_id: {
                'username': self.users.get(user_id, {}).get('username', user_id),
                'tasks': list(tasks)
            }
            for user_id, tasks in self.bridges.items()
        }
        
        with open(bridges_file, 'w') as f:
            json.dump(bridges_data, f, indent=2)
        
        logger.info(f"  ✓ Exported bridge analysis")
        
        # Summary
        summary_file = f"{output_dir}/summary.json"
        summary = self.generate_summary()
        
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"  ✓ Exported summary statistics")
        logger.info(f"\n✓ All results exported to {output_dir}")

    def generate_summary(self) -> Dict:
        """Generate summary statistics"""
        analyses = list(self.analyses.values())
        
        if not analyses:
            return {}
        
        bus_factors = [a.bus_factor for a in analyses]
        modularity_scores = [a.modularity_score for a in analyses]
        specializations = [a.specialization_index for a in analyses]
        densities = [a.network_density for a in analyses]
        
        summary = {
            'timestamp': datetime.now().isoformat(),
            'total_tasks_analyzed': len(analyses),
            'total_contributors': len(self.users),
            'total_communities': sum(a.num_communities for a in analyses),
            'bus_factor': {
                'mean': float(np.mean(bus_factors)),
                'std': float(np.std(bus_factors)),
                'min': float(np.min(bus_factors)),
                'max': float(np.max(bus_factors))
            },
            'modularity': {
                'mean': float(np.mean(modularity_scores)),
                'std': float(np.std(modularity_scores)),
                'min': float(np.min(modularity_scores)),
                'max': float(np.max(modularity_scores))
            },
            'specialization': {
                'mean': float(np.mean(specializations)),
                'std': float(np.std(specializations)),
                'min': float(np.min(specializations)),
                'max': float(np.max(specializations))
            },
            'network_density': {
                'mean': float(np.mean(densities)),
                'std': float(np.std(densities)),
                'min': float(np.min(densities)),
                'max': float(np.max(densities))
            }
        }
        
        logger.info(f"\n{'='*60}")
        logger.info("ECOSYSTEM SUMMARY")
        logger.info(f"{'='*60}")
        logger.info(f"Tasks Analyzed: {summary['total_tasks_analyzed']}")
        logger.info(f"Total Contributors: {summary['total_contributors']}")
        logger.info(f"Total Communities: {summary['total_communities']}")
        logger.info(f"\nBus Factor (mean): {summary['bus_factor']['mean']:.4f}")
        logger.info(f"Modularity (mean): {summary['modularity']['mean']:.4f}")
        logger.info(f"Specialization (mean): {summary['specialization']['mean']:.4f}")
        
        return summary

    def print_top_at_risk_tasks(self):
        """Identify high-risk tasks"""
        logger.info(f"\n{'='*60}")
        logger.info("HIGH-RISK TASKS (Bus Factor > 0.6)")
        logger.info(f"{'='*60}")
        
        at_risk = [(task_id, a) for task_id, a in self.analyses.items() 
                   if a.bus_factor > 0.6]
        
        if not at_risk:
            logger.info("  No high-risk tasks found!")
            return
        
        at_risk.sort(key=lambda x: x[1].bus_factor, reverse=True)
        
        for task_id, analysis in at_risk:
            logger.info(f"\n  {analysis.task_label}")
            logger.info(f"    Bus Factor: {analysis.bus_factor:.4f}")
            logger.info(f"    Contributors: {analysis.num_contributors}")
            logger.info(f"    Communities: {analysis.num_communities}")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function"""
    
    # ========================================================================
    # CONFIGURATION - MODIFY THESE FOR YOUR NEO4J DATABASE
    # ========================================================================
    
    NEO4J_URI = "bolt://localhost:7687"  # Your Neo4j connection URI
    NEO4J_USER = "neo4j"                 # Your Neo4j username
    NEO4J_PASSWORD = "01234567"          # Your Neo4j password
    OUTPUT_DIR = "./se_ptm_analysis_results"  # Output directory
    TASK_LIMIT = None                    # Set to limit number of tasks (e.g., 5 for testing)
    
    # ========================================================================
    # EXECUTION
    # ========================================================================
    
    logger.info("="*70)
    logger.info("  SE PTM Social Community Detection Analysis")
    logger.info("  Direct Neo4j Integration")
    logger.info("="*70)
    
    # Connect to Neo4j
    logger.info("\n[STEP 1] Connecting to Neo4j...")
    neo4j = Neo4jConnector(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
    
    if not neo4j.connect():
        logger.error("Failed to connect to Neo4j. Exiting.")
        return False
    
    # Initialize analyzer
    analyzer = Neo4jCommunityAnalyzer(neo4j)
    
    # Load tasks
    logger.info("\n[STEP 2] Loading SETask nodes...")
    if not analyzer.load_setasks():
        logger.error("No SETask nodes found. Exiting.")
        neo4j.close()
        return False
    
    # Analyze each task
    logger.info(f"\n[STEP 3] Analyzing {len(analyzer.setasks)} tasks...")
    analyzer.analyze_all_tasks(limit=TASK_LIMIT)
    
    # Find bridges
    logger.info("\n[STEP 4] Computing inter-task bridges...")
    analyzer.compute_bridges()
    
    # Generate summary
    logger.info("\n[STEP 5] Generating summary...")
    summary = analyzer.generate_summary()
    
    # Identify at-risk tasks
    analyzer.print_top_at_risk_tasks()
    
    # Export results
    logger.info("\n[STEP 6] Exporting results...")
    analyzer.export_results(OUTPUT_DIR)
    
    # Cleanup
    neo4j.close()
    
    logger.info("\n" + "="*70)
    logger.info("✓ ANALYSIS COMPLETE!")
    logger.info("="*70)
    logger.info(f"Results saved to: {OUTPUT_DIR}")
    
    return True


if __name__ == "__main__":
    import sys
    
    # Check requirements
    if not NEO4J_AVAILABLE:
        print("ERROR: neo4j package required. Install with: pip install neo4j")
        sys.exit(1)
    
    if not (LOUVAIN_AVAILABLE or LEIDEN_AVAILABLE):
        print("WARNING: No community detection algorithm available.")
        print("Install one of: pip install python-louvain")
        print("              or: pip install leidenalg igraph")
    
    # Run analysis
    success = main()
    sys.exit(0 if success else 1)