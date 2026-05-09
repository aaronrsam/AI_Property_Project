"""
Knowledge Graph module for the AI Property Investment Advisor.

Builds a NetworkX directed graph from Person 1's preprocessed CSV data,
enriches suburb nodes with computed statistics, adds hardcoded government
scheme nodes, and provides query functions for suburb eligibility and ranking.
"""

from __future__ import annotations

import math
import os
import statistics
import time
from collections import Counter
from typing import Callable, Dict, List, Optional

import networkx as nx
import pandas as pd

from .schemas import (
    GovernmentScheme,
    MacroIndicator,
    RankingCriteria,
    SchemeType,
    SuburbRecommendation,
    get_government_schemes,
)


class PropertyKnowledgeGraph:
    """NetworkX-based knowledge graph for Australian property data."""

    def __init__(self, data_dir: str = "data/processed"):
        self.graph: nx.DiGraph = nx.DiGraph()
        self.data_dir = data_dir
        self.kg_dir = os.path.join(data_dir, "kg")
        self.raw_dir = os.path.join(os.path.dirname(data_dir), "raw")

    # ================================================================
    # Graph Construction
    # ================================================================

    def build_graph(self) -> None:
        """Build the full knowledge graph from CSV data and hardcoded rules."""
        print("Building knowledge graph...")

        # Load nodes from Person 1's KG CSVs
        self._load_suburb_nodes()
        self._load_property_type_nodes()
        self._load_income_region_nodes()
        self._load_rental_nodes()

        # Add structural nodes
        self._load_state_nodes()
        self._load_scheme_nodes()
        self._load_macro_indicator_nodes()

        # Load edges from Person 1's KG CSVs
        self._load_edges_from_csv()

        # Enrich with computed data
        self._enrich_suburb_nodes()
        self._compute_rental_yields()

        # Add derived edges
        self._add_scheme_eligibility_edges()
        self._add_income_to_suburb_edges()
        self._add_macro_to_state_edges()

        print(f"Graph built: {self.graph.number_of_nodes()} nodes, "
              f"{self.graph.number_of_edges()} edges")

    # ----------------------------------------------------------------
    # Node Loaders
    # ----------------------------------------------------------------

    def _load_suburb_nodes(self) -> None:
        df = pd.read_csv(os.path.join(self.kg_dir, "kg_suburb_nodes.csv"))
        for _, row in df.iterrows():
            self.graph.add_node(
                row["suburb_id"],
                node_type="suburb",
                suburb=row["suburb"],
                state=row["state"],
                postcode=int(row["postcode"]),
            )
        print(f"  Loaded {len(df)} suburb nodes")

    def _load_property_type_nodes(self) -> None:
        df = pd.read_csv(
            os.path.join(self.kg_dir, "kg_property_type_nodes.csv")
        )
        for _, row in df.iterrows():
            self.graph.add_node(
                row["property_type_id"],
                node_type="property_type",
                property_type=row["property_type"],
            )
        print(f"  Loaded {len(df)} property type nodes")

    def _load_income_region_nodes(self) -> None:
        df = pd.read_csv(
            os.path.join(self.kg_dir, "kg_income_region_nodes.csv")
        )
        for _, row in df.iterrows():
            self.graph.add_node(
                f"REGION_{row['region_id']}",
                node_type="income_region",
                region_id=row["region_id"],
                region_name=row["region_name"],
                state=row["state"],
            )
        print(f"  Loaded {len(df)} income region nodes")

    def _load_rental_nodes(self) -> None:
        df = pd.read_csv(os.path.join(self.kg_dir, "kg_rental_nodes.csv"))
        for _, row in df.iterrows():
            self.graph.add_node(
                row["rental_id"],
                node_type="rental",
                suburb=row["suburb"],
                state=row["state"],
                postcode=int(row["postcode"]),
                avg_weekly_rent=row["avg_weekly_rent"],
                median_weekly_rent=row["median_weekly_rent"],
                avg_annual_rent=row["avg_annual_rent"],
                rental_listing_count=int(row["rental_listing_count"]),
            )
        print(f"  Loaded {len(df)} rental nodes")

    def _load_state_nodes(self) -> None:
        for state in ["NSW", "VIC", "WA"]:
            self.graph.add_node(state, node_type="state", name=state)
        print("  Added 3 state nodes")

    def _load_scheme_nodes(self) -> None:
        schemes = get_government_schemes()
        for scheme in schemes:
            self.graph.add_node(
                scheme.scheme_type.value,
                node_type="scheme",
                name=scheme.name,
                description=scheme.description,
                min_age=scheme.min_age,
                max_income_single=scheme.max_income_single,
                max_income_couple=scheme.max_income_couple,
                min_deposit_pct=scheme.min_deposit_pct,
                max_deposit_pct=scheme.max_deposit_pct,
                max_property_price=scheme.max_property_price,
                new_property_only=scheme.new_property_only,
                applicable_states=scheme.applicable_states,
                grant_amount=scheme.grant_amount,
                government_equity_pct=scheme.government_equity_pct,
            )
        print(f"  Added {len(schemes)} scheme nodes")

    def _load_macro_indicator_nodes(self) -> None:
        """Load RBA cash rate and CPI data as macro indicator nodes."""
        cash_count = self._load_rba_cash_rate()
        cpi_count = self._load_rba_cpi()
        print(f"  Added {cash_count} cash rate + {cpi_count} CPI indicator nodes")

    def _load_rba_cash_rate(self) -> int:
        """Parse RBA F1.1 CSV (cash rate target, monthly)."""
        path = os.path.join(self.raw_dir, "rba_cash_rate.csv")
        if not os.path.exists(path):
            print("  WARNING: rba_cash_rate.csv not found, skipping")
            return 0

        df = pd.read_csv(path, skiprows=10, header=None, low_memory=False)
        count = 0
        for _, row in df.iterrows():
            date_str = str(row.iloc[0]).strip()
            if not date_str or "/" not in date_str:
                continue
            try:
                value = float(row.iloc[1])
            except (ValueError, TypeError):
                continue

            parts = date_str.split("/")
            iso_date = f"{parts[2]}-{parts[1]}-{parts[0]}"
            node_id = f"CASH_RATE_{iso_date}"

            self.graph.add_node(
                node_id,
                node_type="macro_indicator",
                indicator_type="cash_rate",
                date=iso_date,
                value=value,
            )
            count += 1
        return count

    def _load_rba_cpi(self) -> int:
        """Parse RBA G1 CSV (CPI index, quarterly)."""
        path = os.path.join(self.raw_dir, "rba_cpi.csv")
        if not os.path.exists(path):
            print("  WARNING: rba_cpi.csv not found, skipping")
            return 0

        df = pd.read_csv(path, skiprows=10, header=None, low_memory=False)
        count = 0
        for _, row in df.iterrows():
            date_str = str(row.iloc[0]).strip()
            if not date_str or "/" not in date_str:
                continue
            try:
                cpi_index = float(row.iloc[1])
                if math.isnan(cpi_index):
                    continue
            except (ValueError, TypeError):
                continue

            # Year-ended inflation is column 2
            try:
                yoy_inflation = float(row.iloc[2])
            except (ValueError, TypeError):
                yoy_inflation = None

            parts = date_str.split("/")
            iso_date = f"{parts[2]}-{parts[1]}-{parts[0]}"
            node_id = f"CPI_{iso_date}"

            attrs = {
                "node_type": "macro_indicator",
                "indicator_type": "cpi",
                "date": iso_date,
                "value": cpi_index,
            }
            if yoy_inflation is not None:
                attrs["yoy_inflation"] = yoy_inflation

            self.graph.add_node(node_id, **attrs)
            count += 1
        return count

    # ----------------------------------------------------------------
    # Edge Loaders
    # ----------------------------------------------------------------

    def _load_edges_from_csv(self) -> None:
        """Load all edge CSVs from Person 1's KG directory."""
        edge_files = [
            "kg_suburb_located_in_state_edges.csv",
            "kg_suburb_has_property_type_edges.csv",
            "kg_suburb_has_rental_market_edges.csv",
            "kg_region_belongs_to_state_edges.csv",
        ]
        total = 0
        for fname in edge_files:
            path = os.path.join(self.kg_dir, fname)
            if not os.path.exists(path):
                print(f"  WARNING: {fname} not found, skipping")
                continue
            df = pd.read_csv(path)
            is_region_edge = "region" in fname

            for _, row in df.iterrows():
                source = row["source"]
                target = row["target"]
                # Region edges use raw IDs — prefix to match our node IDs
                if is_region_edge:
                    source = f"REGION_{source}"
                # Only add edges where both nodes already exist in the graph
                if source not in self.graph or target not in self.graph:
                    continue
                self.graph.add_edge(
                    source,
                    target,
                    relationship=row["relationship"],
                )
            total += len(df)
        print(f"  Loaded {total} edges from CSV")

    # ----------------------------------------------------------------
    # Enrichment
    # ----------------------------------------------------------------

    def _enrich_suburb_nodes(self) -> None:
        """Compute per-suburb price statistics from property_features.csv."""
        path = os.path.join(self.data_dir, "property_features.csv")
        print("  Enriching suburbs with price statistics...")
        prop_df = pd.read_csv(path, low_memory=False)

        suburb_stats = (
            prop_df.groupby(["state", "suburb", "postcode"])
            .agg(
                median_price=("price", "median"),
                mean_price=("price", "mean"),
                price_std=("price", "std"),
                sale_count=("price", "count"),
                min_price=("price", "min"),
                max_price=("price", "max"),
            )
            .reset_index()
        )

        suburb_stats["suburb_id"] = (
            suburb_stats["state"]
            + "_"
            + suburb_stats["suburb"].str.replace(" ", "_")
            + "_"
            + suburb_stats["postcode"].astype(str)
        )

        enriched = 0
        for _, row in suburb_stats.iterrows():
            sid = row["suburb_id"]
            if sid in self.graph:
                self.graph.nodes[sid].update(
                    {
                        "median_price": row["median_price"],
                        "mean_price": row["mean_price"],
                        "price_std": row["price_std"],
                        "sale_count": int(row["sale_count"]),
                        "min_price": row["min_price"],
                        "max_price": row["max_price"],
                    }
                )
                enriched += 1
        print(f"  Enriched {enriched} suburbs with price data")

    def _compute_rental_yields(self) -> None:
        """Compute rental yield for suburbs that have both price and rental data."""
        computed = 0
        for sid, data in self.graph.nodes(data=True):
            if data.get("node_type") != "suburb":
                continue
            median_price = data.get("median_price")
            if not median_price or median_price <= 0:
                continue

            for _, target, edge_data in self.graph.out_edges(sid, data=True):
                if edge_data.get("relationship") != "HAS_RENTAL_MARKET":
                    continue
                rental = self.graph.nodes[target]
                annual_rent = rental.get("avg_annual_rent", 0)
                if annual_rent > 0:
                    data["rental_yield_pct"] = round(
                        (annual_rent / median_price) * 100, 2
                    )
                    computed += 1
                break
        print(f"  Computed rental yield for {computed} suburbs")

    # ----------------------------------------------------------------
    # Derived Edges
    # ----------------------------------------------------------------

    def _add_scheme_eligibility_edges(self) -> None:
        """Connect suburbs to schemes they are eligible for based on median price."""
        schemes = get_government_schemes()
        added = 0
        for sid, data in self.graph.nodes(data=True):
            if data.get("node_type") != "suburb":
                continue
            state = data.get("state")
            median_price = data.get("median_price")
            if median_price is None:
                continue

            for scheme in schemes:
                if state not in scheme.applicable_states:
                    continue
                cap = scheme.max_property_price.get(state, float("inf"))
                if median_price <= cap:
                    self.graph.add_edge(
                        sid,
                        scheme.scheme_type.value,
                        relationship="ELIGIBLE_FOR",
                        price_cap=cap,
                    )
                    added += 1
        print(f"  Added {added} scheme eligibility edges")

    def _add_income_to_suburb_edges(self) -> None:
        """Link suburbs to their state-level income region node."""
        state_to_region: Dict[str, str] = {}
        for nid, data in self.graph.nodes(data=True):
            if data.get("node_type") == "income_region":
                state = data.get("state")
                # Use the top-level state aggregate (smallest region_id per state)
                if state not in state_to_region:
                    state_to_region[state] = nid

        added = 0
        for sid, data in self.graph.nodes(data=True):
            if data.get("node_type") != "suburb":
                continue
            region_id = state_to_region.get(data.get("state"))
            if region_id:
                self.graph.add_edge(
                    sid, region_id, relationship="IN_INCOME_REGION"
                )
                added += 1
        print(f"  Added {added} income region edges")

    def _add_macro_to_state_edges(self) -> None:
        """Link macro indicator nodes to all state nodes."""
        states = [n for n, d in self.graph.nodes(data=True)
                  if d.get("node_type") == "state"]
        indicators = [n for n, d in self.graph.nodes(data=True)
                      if d.get("node_type") == "macro_indicator"]
        added = 0
        for state in states:
            for ind in indicators:
                self.graph.add_edge(
                    state, ind, relationship="AFFECTED_BY"
                )
                added += 1
        print(f"  Added {added} macro indicator edges")

    # ================================================================
    # Query Functions
    # ================================================================

    def get_eligible_suburbs(
        self,
        scheme: SchemeType,
        state: Optional[str] = None,
        max_price: Optional[float] = None,
    ) -> List[SuburbRecommendation]:
        """Return suburbs eligible for a given government scheme."""
        results = []
        scheme_id = scheme.value

        for source, target, edge_data in self.graph.edges(data=True):
            if target != scheme_id:
                continue
            if edge_data.get("relationship") != "ELIGIBLE_FOR":
                continue

            node = self.graph.nodes[source]
            if node.get("node_type") != "suburb":
                continue
            if state and node.get("state") != state:
                continue
            if max_price and node.get("median_price", 0) > max_price:
                continue

            results.append(self._node_to_recommendation(source, node))

        results.sort(key=lambda r: r.median_price or float("inf"))
        return results

    def rank_suburbs(
        self, criteria: RankingCriteria
    ) -> List[SuburbRecommendation]:
        """Rank suburbs by weighted multi-criteria scoring."""
        candidates = []
        for sid, data in self.graph.nodes(data=True):
            if data.get("node_type") != "suburb":
                continue
            if data.get("median_price") is None:
                continue
            if criteria.states and data.get("state") not in criteria.states:
                continue
            if criteria.max_price and data["median_price"] > criteria.max_price:
                continue
            if criteria.property_types:
                prop_types = self._get_property_types(sid)
                if not any(pt in criteria.property_types for pt in prop_types):
                    continue
            if criteria.min_rental_yield:
                ry = data.get("rental_yield_pct", 0)
                if ry < criteria.min_rental_yield:
                    continue
            candidates.append((sid, data))

        if not candidates:
            return []

        # Collect raw values for normalization
        prices = [d["median_price"] for _, d in candidates]
        yields_ = [d.get("rental_yield_pct", 0) for _, d in candidates]
        volumes = [d.get("sale_count", 1) for _, d in candidates]

        max_price = max(prices) if prices else 1
        max_yield = max(yields_) if yields_ else 1
        max_volume = max(volumes) if volumes else 1

        # Get state-level income for affordability
        state_income = self._get_state_median_incomes()

        scored = []
        for sid, data in candidates:
            # Lower price → higher score
            price_score = 1 - (data["median_price"] / max_price) if max_price > 0 else 0

            # Higher rental yield → higher score
            yield_score = (
                data.get("rental_yield_pct", 0) / max_yield
                if max_yield > 0
                else 0
            )

            # Affordability: income / (annual mortgage approximation)
            state_inc = state_income.get(data.get("state"), 60_000)
            annual_repayment = data["median_price"] * 0.06  # ~6% rough annual cost
            afford_score = min(state_inc / annual_repayment, 1.0) if annual_repayment > 0 else 0

            # Sale volume (log-scaled liquidity)
            vol = data.get("sale_count", 1)
            volume_score = (
                math.log1p(vol) / math.log1p(max_volume)
                if max_volume > 0
                else 0
            )

            overall = (
                criteria.weight_price * price_score
                + criteria.weight_rental_yield * yield_score
                + criteria.weight_affordability * afford_score
                + criteria.weight_sale_volume * volume_score
            )

            rec = self._node_to_recommendation(sid, data)
            rec.overall_score = round(overall, 4)
            rec.affordability_score = round(afford_score, 4)
            scored.append(rec)

        scored.sort(key=lambda r: r.overall_score, reverse=True)

        for i, rec in enumerate(scored[: criteria.limit], 1):
            rec.rank = i

        return scored[: criteria.limit]

    def get_suburb_details(self, suburb_id: str) -> Optional[dict]:
        """Return all attributes and connections for a suburb node."""
        if suburb_id not in self.graph:
            return None

        node = dict(self.graph.nodes[suburb_id])
        node["suburb_id"] = suburb_id

        # Connected property types
        node["connected_property_types"] = self._get_property_types(suburb_id)

        # Rental market
        for _, target, edge_data in self.graph.out_edges(suburb_id, data=True):
            if edge_data.get("relationship") == "HAS_RENTAL_MARKET":
                node["rental_market"] = dict(self.graph.nodes[target])
                break

        # Eligible schemes
        node["eligible_schemes"] = []
        for _, target, edge_data in self.graph.out_edges(suburb_id, data=True):
            if edge_data.get("relationship") == "ELIGIBLE_FOR":
                node["eligible_schemes"].append(target)

        return node

    def get_suburbs_by_state(self, state: str) -> List[str]:
        """Return all suburb IDs in a given state."""
        return [
            sid
            for sid, data in self.graph.nodes(data=True)
            if data.get("node_type") == "suburb" and data.get("state") == state
        ]

    def search_suburbs(self, query: str) -> List[dict]:
        """Search suburbs by name (case-insensitive substring match)."""
        query_upper = query.upper()
        results = []
        for sid, data in self.graph.nodes(data=True):
            if data.get("node_type") != "suburb":
                continue
            if query_upper in data.get("suburb", ""):
                result = dict(data)
                result["suburb_id"] = sid
                results.append(result)
        return results

    def get_graph_stats(self) -> dict:
        """Return summary statistics of the knowledge graph."""
        node_types: Counter = Counter()
        edge_types: Counter = Counter()

        for _, data in self.graph.nodes(data=True):
            node_types[data.get("node_type", "unknown")] += 1

        for _, _, data in self.graph.edges(data=True):
            edge_types[data.get("relationship", "unknown")] += 1

        return {
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
            "nodes_by_type": dict(node_types),
            "edges_by_relationship": dict(edge_types),
        }

    def get_macro_indicators(
        self,
        indicator_type: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> List[dict]:
        """Return macro indicator data, optionally filtered by date range."""
        results = []
        for nid, data in self.graph.nodes(data=True):
            if data.get("node_type") != "macro_indicator":
                continue
            if data.get("indicator_type") != indicator_type:
                continue
            date = data.get("date", "")
            if start_date and date < start_date:
                continue
            if end_date and date > end_date:
                continue
            results.append({"id": nid, **data})
        results.sort(key=lambda r: r.get("date", ""))
        return results

    # ================================================================
    # Evaluation
    # ================================================================

    def evaluate_precision_recall(
        self,
        scheme: SchemeType,
        state: str,
        gold_standard_suburbs: List[str],
    ) -> dict:
        """Compare get_eligible_suburbs output against a gold-standard list."""
        predicted = set(
            s.suburb_id for s in self.get_eligible_suburbs(scheme, state)
        )
        gold = set(gold_standard_suburbs)

        tp = len(predicted & gold)
        precision = tp / len(predicted) if predicted else 0.0
        recall = tp / len(gold) if gold else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "true_positives": tp,
            "predicted_count": len(predicted),
            "gold_count": len(gold),
        }

    def benchmark_query(
        self, func: Callable, *args, n_runs: int = 10, **kwargs
    ) -> dict:
        """Time a query function over n_runs, return mean/std execution time."""
        times = []
        for _ in range(n_runs):
            start = time.perf_counter()
            func(*args, **kwargs)
            elapsed = time.perf_counter() - start
            times.append(elapsed)

        return {
            "mean_seconds": round(statistics.mean(times), 6),
            "std_seconds": round(statistics.stdev(times), 6) if len(times) > 1 else 0,
            "min_seconds": round(min(times), 6),
            "max_seconds": round(max(times), 6),
            "n_runs": n_runs,
        }

    # ================================================================
    # Internal Helpers
    # ================================================================

    def _node_to_recommendation(
        self, suburb_id: str, data: dict
    ) -> SuburbRecommendation:
        """Convert a graph node to a SuburbRecommendation dataclass."""
        # Get rental info
        avg_rent = None
        rental_yield = data.get("rental_yield_pct")
        for _, target, edge_data in self.graph.out_edges(suburb_id, data=True):
            if edge_data.get("relationship") == "HAS_RENTAL_MARKET":
                rental = self.graph.nodes[target]
                avg_rent = rental.get("avg_weekly_rent")
                break

        # Get eligible schemes
        eligible = []
        for _, target, edge_data in self.graph.out_edges(suburb_id, data=True):
            if edge_data.get("relationship") == "ELIGIBLE_FOR":
                try:
                    eligible.append(SchemeType(target))
                except ValueError:
                    pass

        return SuburbRecommendation(
            suburb_id=suburb_id,
            suburb=data.get("suburb", ""),
            state=data.get("state", ""),
            postcode=data.get("postcode", 0),
            median_price=data.get("median_price"),
            avg_weekly_rent=avg_rent,
            rental_yield_pct=rental_yield,
            available_property_types=self._get_property_types(suburb_id),
            eligible_schemes=eligible,
        )

    def _get_property_types(self, suburb_id: str) -> List[str]:
        """Get property types available in a suburb from graph edges."""
        types = []
        for _, target, edge_data in self.graph.out_edges(suburb_id, data=True):
            if edge_data.get("relationship") == "HAS_PROPERTY_TYPE":
                pt_node = self.graph.nodes.get(target, {})
                pt = pt_node.get("property_type")
                if pt:
                    types.append(pt)
        return types

    def _get_state_median_incomes(self) -> Dict[str, float]:
        """Get the most recent median income per state from income region nodes."""
        incomes: Dict[str, float] = {}
        income_path = os.path.join(self.data_dir, "income_features.csv")
        if not os.path.exists(income_path):
            return {"NSW": 60_000, "VIC": 55_000, "WA": 62_000}

        inc_df = pd.read_csv(income_path, low_memory=False)
        latest_year = inc_df["year"].max()
        latest = inc_df[inc_df["year"] == latest_year]

        state_inc = (
            latest.groupby("state")["median_income"].median().to_dict()
        )
        return state_inc


# ================================================================
# Main — Demo / Verification
# ================================================================

if __name__ == "__main__":
    kg = PropertyKnowledgeGraph(data_dir="data/processed")
    kg.build_graph()

    print("\n" + "=" * 60)
    print("GRAPH STATISTICS")
    print("=" * 60)
    stats = kg.get_graph_stats()
    print(f"Total nodes: {stats['total_nodes']}")
    print(f"Total edges: {stats['total_edges']}")
    print("\nNodes by type:")
    for ntype, count in sorted(stats["nodes_by_type"].items()):
        print(f"  {ntype}: {count}")
    print("\nEdges by relationship:")
    for rel, count in sorted(stats["edges_by_relationship"].items()):
        print(f"  {rel}: {count}")

    # Query: eligible suburbs for FHBG in NSW
    print("\n" + "=" * 60)
    print("QUERY: Suburbs eligible for FHBG in NSW (top 10)")
    print("=" * 60)
    fhbg_nsw = kg.get_eligible_suburbs(SchemeType.FHBG, state="NSW")
    for s in fhbg_nsw[:10]:
        print(
            f"  {s.suburb} ({s.state} {s.postcode}) — "
            f"median ${s.median_price:,.0f}"
            + (f", yield {s.rental_yield_pct:.1f}%" if s.rental_yield_pct else "")
        )
    print(f"  ... {len(fhbg_nsw)} total eligible suburbs")

    # Query: top ranked suburbs in NSW
    print("\n" + "=" * 60)
    print("QUERY: Top 10 ranked suburbs in NSW")
    print("=" * 60)
    ranked = kg.rank_suburbs(
        RankingCriteria(states=["NSW"], limit=10)
    )
    for s in ranked:
        print(
            f"  #{s.rank} {s.suburb} ({s.postcode}) — "
            f"score {s.overall_score:.4f}, "
            f"median ${s.median_price:,.0f}"
            + (f", yield {s.rental_yield_pct:.1f}%" if s.rental_yield_pct else "")
        )

    # Query: suburb details
    print("\n" + "=" * 60)
    print("QUERY: Suburb detail example")
    print("=" * 60)
    sample_suburbs = kg.get_suburbs_by_state("NSW")
    if sample_suburbs:
        details = kg.get_suburb_details(sample_suburbs[0])
        if details:
            print(f"  Suburb: {details.get('suburb')} ({details.get('state')})")
            print(f"  Median price: ${details.get('median_price', 0):,.0f}")
            print(f"  Property types: {details.get('connected_property_types')}")
            print(f"  Eligible schemes: {details.get('eligible_schemes')}")

    # Query: macro indicators
    print("\n" + "=" * 60)
    print("QUERY: Recent cash rate (last 6 entries)")
    print("=" * 60)
    cash_rates = kg.get_macro_indicators("cash_rate")
    for cr in cash_rates[-6:]:
        print(f"  {cr['date']}: {cr['value']}%")

    print("\n" + "=" * 60)
    print("QUERY: Recent CPI (last 6 entries)")
    print("=" * 60)
    cpi_data = kg.get_macro_indicators("cpi")
    for c in cpi_data[-6:]:
        yoy = c.get("yoy_inflation", "N/A")
        print(f"  {c['date']}: index={c['value']}, YoY={yoy}%")

    # Benchmark
    print("\n" + "=" * 60)
    print("BENCHMARK: get_eligible_suburbs timing")
    print("=" * 60)
    bench = kg.benchmark_query(
        kg.get_eligible_suburbs, SchemeType.FHBG, "NSW"
    )
    print(f"  Mean: {bench['mean_seconds']*1000:.2f}ms")
    print(f"  Std:  {bench['std_seconds']*1000:.2f}ms")
    print(f"  Min:  {bench['min_seconds']*1000:.2f}ms")
    print(f"  Max:  {bench['max_seconds']*1000:.2f}ms")

    bench2 = kg.benchmark_query(
        kg.rank_suburbs, RankingCriteria(states=["NSW"], limit=10)
    )
    print("\nBENCHMARK: rank_suburbs timing")
    print(f"  Mean: {bench2['mean_seconds']*1000:.2f}ms")
    print(f"  Std:  {bench2['std_seconds']*1000:.2f}ms")
