"""
Milvus vector store for entities, relations, and passages.

Adjacency model:
- Entity row: id + vector + text. Relation/passage neighbours live in a
  separate ``edges`` collection (row per edge, scalar-indexed on src_id/dst_id).
- Relation row: id + vector + text + (subject, predicate, object, entity_ids).
  ``entity_ids`` is always 2 elements (head, tail) so stays inline. Source
  passages live in ``edges``.
- Passage row: id + vector + text + (entity_ids, relation_ids). Both lists are
  bounded by the triplet count of a single chunk so they stay inline.

The edge collection is split out because storing variable-length adjacency
on the from-side row is bounded by Milvus's 64KB per-row dynamic-field cap —
a popular entity referenced across many passages blows through that quickly.
One row per edge, scalar INVERTED indexes on src_id and dst_id, paginated via
``query_iterator`` — unbounded by row size, fast lookups in either direction.

Note: Entity and Relation methods are private (prefixed with _) as they are internal.
Users should interact with passages through the Graph abstraction layer.
"""

import hashlib
import logging
import uuid
from collections import defaultdict
from typing import Any, Dict, List, Optional

from pymilvus import DataType, MilvusClient
from tqdm import tqdm

from vector_graph_rag.config import Settings, get_settings
from vector_graph_rag.storage.embeddings import EmbeddingModel

logger = logging.getLogger(__name__)

# Dummy vector planted on every edge row — the edge collection has no
# semantic vector but Milvus collections require at least one vector field.
# dim=2 (not 1) for broader backend compatibility; values irrelevant since we
# only query by scalar filter, never by ANN.
_EDGE_VECTOR_DIM = 2
_EDGE_VECTOR_PLACEHOLDER: List[float] = [0.0] * _EDGE_VECTOR_DIM


def generate_id() -> str:
    """Generate a unique ID using UUID4."""
    return str(uuid.uuid4())


def edge_id_for(src_type: str, src_id: str, dst_type: str, dst_id: str) -> str:
    """Deterministic edge id keyed on the four columns. Same (src, dst) pair
    across separate ingest calls maps to the same row so append-mode upsert
    dedups cleanly."""
    digest = hashlib.md5(f"{src_type}:{src_id}:{dst_type}:{dst_id}".encode("utf-8")).hexdigest()
    return "edge_" + digest[:16]


class MilvusStore:
    """
    Milvus vector store for Graph RAG data.

    Manages three collections:
    - Entity collection: Stores entities with their embeddings
    - Relation collection: Stores relations with their embeddings
    - Passage collection: Stores original passages with their embeddings

    Example:
        >>> store = MilvusStore()
        >>> store.create_collections()
        >>> store.insert_entities(["Einstein", "Relativity"], [[0.1]*1536, [0.2]*1536])
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        embedding_model: Optional[EmbeddingModel] = None,
    ):
        """
        Initialize the Milvus store.

        Args:
            settings: Configuration settings.
            embedding_model: Embedding model for generating vectors.
        """
        self.settings = settings or get_settings()
        self.embedding_model = embedding_model or EmbeddingModel(settings=self.settings)

        # Initialize Milvus client
        client_kwargs: Dict[str, Any] = {"uri": self.settings.milvus_uri}
        if self.settings.milvus_token:
            client_kwargs["token"] = self.settings.milvus_token
        if self.settings.milvus_db:
            client_kwargs["db_name"] = self.settings.milvus_db

        self.client = MilvusClient(**client_kwargs)

        # Collection names with optional prefix
        prefix = f"{self.settings.collection_prefix}_" if self.settings.collection_prefix else ""
        self.entity_collection = f"{prefix}{self.settings.entity_collection}"
        self.relation_collection = f"{prefix}{self.settings.relation_collection}"
        self.passage_collection = f"{prefix}{self.settings.passage_collection}"
        # Edge table — see module docstring. Suffix mirrors the existing
        # ``vgrag_<type>`` pattern so :meth:`list_graphs` discovery / external
        # tooling stays consistent.
        self.edge_collection = f"{prefix}{self.settings.edge_collection}"

    def _create_collection(
        self,
        collection_name: str,
        dimension: Optional[int] = None,
        drop_existing: bool = False,
        extra_fields: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Create a single collection with standard schema.

        ``extra_fields`` registers additional scalar fields on the schema (and
        optionally builds a scalar index on each). Each entry is a dict with
        ``name`` / ``datatype`` (``INT64``/``VARCHAR``/``BOOL``/``FLOAT``/
        ``DOUBLE``) and optional ``max_length`` (VARCHAR), ``nullable``
        (default True), ``index_type`` (e.g. ``STL_SORT``, ``INVERTED``).
        Promotes filter columns out of the dynamic-field JSON blob so they can
        be indexed for O(log n) range / equality lookups.
        """

        if self.client.has_collection(collection_name):
            if drop_existing:
                self.client.drop_collection(collection_name)
            else:
                return

        dim = dimension or self.embedding_model.dimension
        index_type = self.settings.milvus_index_type
        index_params_config = self.settings.milvus_index_params

        # Build schema using MilvusClient API (required for index_type to take effect)
        # Use VARCHAR for ID to support user-provided IDs or UUIDs
        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=True)
        schema.add_field(field_name="id", datatype=DataType.VARCHAR, max_length=64, is_primary=True)
        schema.add_field(field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=dim)
        schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=65535)

        # Build index params
        index_params = self.client.prepare_index_params()
        add_index_kwargs = {
            "field_name": "vector",
            "index_type": index_type,
            "metric_type": "IP",
        }
        if index_params_config:
            add_index_kwargs["params"] = index_params_config
        index_params.add_index(**add_index_kwargs)

        for f in extra_fields or []:
            dtype = getattr(DataType, f["datatype"])
            kwargs: Dict[str, Any] = {
                "field_name": f["name"],
                "datatype": dtype,
                "nullable": f.get("nullable", True),
            }
            if dtype == DataType.VARCHAR:
                kwargs["max_length"] = f.get("max_length", 256)
            schema.add_field(**kwargs)
            idx = f.get("index_type")
            if idx:
                index_params.add_index(field_name=f["name"], index_type=idx)

        self.client.create_collection(
            collection_name=collection_name,
            schema=schema,
            index_params=index_params,
            # consistency_level="Strong",  # Strong waits for all loads to complete
            consistency_level=self.settings.milvus_consistency_level,
        )

    def _create_edge_collection(self, drop_existing: bool = False) -> None:
        """Create the edge collection with INVERTED scalar indexes on src_id /
        dst_id.

        The edge table replaces the inline ``relation_ids``/``passage_ids`` lists
        that used to ride on entity rows — those lists are O(N_cases) for popular
        entities and trip Milvus's 64KB dynamic-field cap. One row per directed
        edge here; scalar lookups are O(log n) on either side.

        The schema carries a dummy 2-D vector because Milvus requires every
        collection to declare a vector field. We never search by it — every
        access goes through ``client.query`` on the scalar columns — so a FLAT
        index over the placeholder is the cheapest legal config.
        """
        if self.client.has_collection(self.edge_collection):
            if drop_existing:
                self.client.drop_collection(self.edge_collection)
            else:
                return

        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field(field_name="id", datatype=DataType.VARCHAR, max_length=32, is_primary=True)
        schema.add_field(
            field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=_EDGE_VECTOR_DIM
        )
        # max_length 96 covers any id we mint (entity/relation ids are 20 chars;
        # passage ids look like "PCT-12345:comments:0" — well under 96).
        schema.add_field(field_name="src_id", datatype=DataType.VARCHAR, max_length=96)
        schema.add_field(field_name="dst_id", datatype=DataType.VARCHAR, max_length=96)
        schema.add_field(field_name="src_type", datatype=DataType.VARCHAR, max_length=16)
        schema.add_field(field_name="dst_type", datatype=DataType.VARCHAR, max_length=16)

        index_params = self.client.prepare_index_params()
        index_params.add_index(field_name="vector", index_type="FLAT", metric_type="L2")
        # INVERTED on both sides so we can hit the edge table from src OR dst
        # without a full scan. ``src_type``/``dst_type`` are tiny enums; the
        # planner uses the id predicate first then filters by type in memory.
        index_params.add_index(field_name="src_id", index_type="INVERTED")
        index_params.add_index(field_name="dst_id", index_type="INVERTED")

        self.client.create_collection(
            collection_name=self.edge_collection,
            schema=schema,
            index_params=index_params,
            consistency_level=self.settings.milvus_consistency_level,
        )

    def create_collections(
        self,
        dimension: Optional[int] = None,
        drop_existing: bool = False,
    ) -> None:
        """
        Create all required collections.

        Args:
            dimension: Embedding dimension. Auto-detected if not provided.
            drop_existing: Whether to drop existing collections.
        """
        extra_passage = self.settings.passage_extra_scalar_fields or None
        for collection_name in [
            self.entity_collection,
            self.relation_collection,
            self.passage_collection,
        ]:
            self._create_collection(
                collection_name,
                dimension=dimension,
                drop_existing=drop_existing,
                extra_fields=(
                    extra_passage if collection_name == self.passage_collection else None
                ),
            )
        self._create_edge_collection(drop_existing=drop_existing)

    def drop_collections(self) -> None:
        """Drop all collections."""
        for collection_name in [
            self.entity_collection,
            self.relation_collection,
            self.passage_collection,
            self.edge_collection,
        ]:
            if self.client.has_collection(collection_name):
                self.client.drop_collection(collection_name)

    # ==================== Edge collection ====================

    def insert_edges(
        self,
        edges: List[Dict[str, str]],
        *,
        batch_size: Optional[int] = None,
        show_progress: bool = False,
        use_upsert: bool = False,
    ) -> None:
        """Bulk-insert (or upsert) edge rows.

        ``edges`` is a list of dicts with keys ``src_type``, ``src_id``,
        ``dst_type``, ``dst_id``. The row id is derived deterministically from
        the four columns so append-mode upsert collapses duplicates instead of
        spawning new rows for the same edge.

        Args:
            edges: List of edge specs (see above).
            batch_size: Per-insert batch size. Defaults to ``settings.batch_size``.
            show_progress: Render a tqdm bar.
            use_upsert: Use ``client.upsert`` instead of ``client.insert`` —
                required for append-mode ingest where the same (src, dst) pair
                may already exist from a prior ingest call.
        """
        if not edges:
            return

        batch_size = batch_size or self.settings.batch_size
        total_batches = (len(edges) + batch_size - 1) // batch_size
        iterator: Any = range(0, len(edges), batch_size)
        if show_progress:
            verb = "Upserting" if use_upsert else "Inserting"
            iterator = tqdm(iterator, total=total_batches, desc=f"{verb} to {self.edge_collection}")

        for start_idx in iterator:
            end_idx = min(start_idx + batch_size, len(edges))
            batch_data = []
            for i in range(start_idx, end_idx):
                e = edges[i]
                eid = edge_id_for(e["src_type"], e["src_id"], e["dst_type"], e["dst_id"])
                batch_data.append(
                    {
                        "id": eid,
                        "vector": _EDGE_VECTOR_PLACEHOLDER,
                        "src_id": e["src_id"],
                        "dst_id": e["dst_id"],
                        "src_type": e["src_type"],
                        "dst_type": e["dst_type"],
                    }
                )
            if use_upsert:
                self.client.upsert(collection_name=self.edge_collection, data=batch_data)
            else:
                self.client.insert(collection_name=self.edge_collection, data=batch_data)

    def _query_edges(self, filter_expr: str, output_fields: List[str]) -> List[Dict[str, Any]]:
        """Iterate all edge rows matching ``filter_expr``.

        Uses ``query_iterator`` so callers can read past the default ``query``
        page cap (16384 rows) without manual offset bookkeeping — a hot entity
        in a large corpus can easily have more relation edges than that.
        """
        rows: List[Dict[str, Any]] = []
        iterator = self.client.query_iterator(
            collection_name=self.edge_collection,
            batch_size=4096,
            filter=filter_expr,
            output_fields=output_fields,
        )
        try:
            while True:
                batch = iterator.next()
                if not batch:
                    break
                rows.extend(batch)
        finally:
            iterator.close()
        return rows

    def query_edges_by_src(
        self,
        src_ids: List[str],
        src_type: str,
        dst_type: str,
    ) -> Dict[str, List[str]]:
        """Return ``{src_id: [dst_id, ...]}`` for edges leaving any id in
        ``src_ids``. Single batched Milvus call regardless of ``len(src_ids)`` —
        a per-src loop would N+1 the retrieve path.

        Missing src_ids simply do not appear in the result; callers should
        treat absence as empty.
        """
        result: Dict[str, List[str]] = defaultdict(list)
        if not src_ids:
            return dict(result)
        ids_str = ", ".join(f'"{sid}"' for sid in src_ids)
        filter_expr = (
            f'src_id in [{ids_str}] and src_type == "{src_type}" and dst_type == "{dst_type}"'
        )
        for row in self._query_edges(filter_expr, output_fields=["src_id", "dst_id"]):
            result[row["src_id"]].append(row["dst_id"])
        return dict(result)

    def query_edges_by_dst(
        self,
        dst_ids: List[str],
        dst_type: str,
        src_type: str,
    ) -> Dict[str, List[str]]:
        """Reverse of :meth:`query_edges_by_src` — ``{dst_id: [src_id, ...]}``.

        Used by cascade-delete paths that need to know who points at a vertex
        before tearing it down.
        """
        result: Dict[str, List[str]] = defaultdict(list)
        if not dst_ids:
            return dict(result)
        ids_str = ", ".join(f'"{did}"' for did in dst_ids)
        filter_expr = (
            f'dst_id in [{ids_str}] and dst_type == "{dst_type}" and src_type == "{src_type}"'
        )
        for row in self._query_edges(filter_expr, output_fields=["src_id", "dst_id"]):
            result[row["dst_id"]].append(row["src_id"])
        return dict(result)

    def delete_edges_touching(self, vertex_id: str, vertex_type: str) -> None:
        """Remove every edge incident to ``vertex_id`` (either side). Used by
        cascade-delete in the Graph CRUD layer when a vertex disappears."""
        filter_expr = (
            f'(src_id == "{vertex_id}" and src_type == "{vertex_type}") or '
            f'(dst_id == "{vertex_id}" and dst_type == "{vertex_type}")'
        )
        self.client.delete(collection_name=self.edge_collection, filter=filter_expr)

    # ==================== Vertex collections ====================

    def _insert_data(
        self,
        collection_name: str,
        ids: List[str],
        texts: List[str],
        embeddings: List[List[float]],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        batch_size: Optional[int] = None,
        show_progress: bool = False,
        use_upsert: bool = False,
    ) -> None:
        """Insert data into a collection with optional metadata.

        Args:
            collection_name: Name of the collection.
            ids: List of string IDs (user-provided or UUIDs).
            texts: List of text content.
            embeddings: List of embedding vectors.
            metadatas: Optional list of metadata dicts.
            batch_size: Batch size for insertion.
            show_progress: Whether to show progress bar.
            use_upsert: If True, use ``client.upsert`` so duplicate primary keys
                overwrite the existing row instead of erroring/duplicating —
                used by append-mode ingest where deterministic IDs may collide
                with rows from a previous ingest call.
        """
        batch_size = batch_size or self.settings.batch_size

        total_batches = (len(ids) + batch_size - 1) // batch_size
        iterator = range(0, len(ids), batch_size)

        if show_progress:
            verb = "Upserting" if use_upsert else "Inserting"
            iterator = tqdm(iterator, total=total_batches, desc=f"{verb} to {collection_name}")

        for start_idx in iterator:
            end_idx = min(start_idx + batch_size, len(ids))
            batch_data = [
                {
                    "id": ids[i],
                    "text": texts[i],
                    "vector": embeddings[i],
                }
                for i in range(start_idx, end_idx)
            ]
            # Add metadata if provided
            if metadatas:
                for i, data in enumerate(batch_data):
                    idx = start_idx + i
                    if idx < len(metadatas):
                        data.update(metadatas[idx])

            if use_upsert:
                self.client.upsert(collection_name=collection_name, data=batch_data)
            else:
                self.client.insert(collection_name=collection_name, data=batch_data)

    def _insert_entities(
        self,
        entity_texts: List[str],
        ids: Optional[List[str]] = None,
        embeddings: Optional[List[List[float]]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None,
        show_progress: bool = False,
        use_upsert: bool = False,
    ) -> List[str]:
        """
        Insert entities into the entity collection.

        This is a private method. Users should use the Graph abstraction layer.

        Args:
            entity_texts: List of entity names/texts.
            ids: Optional list of string IDs. If not provided, UUIDs are generated.
            embeddings: Pre-computed embeddings. Generated if not provided.
            metadatas: List of metadata dicts, each containing:
                - relation_ids: List of directly connected relation IDs
                - passage_ids: List of source passage IDs (optional)
            show_progress: Whether to show progress bar.

        Returns:
            List of IDs (provided or generated).
        """
        if not entity_texts:
            return []

        if embeddings is None:
            embeddings = self.embedding_model.embed_batch(
                entity_texts, show_progress=show_progress, text_type="document"
            )

        # Generate UUIDs if IDs not provided
        if ids is None:
            ids = [generate_id() for _ in entity_texts]

        self._insert_data(
            self.entity_collection,
            ids,
            entity_texts,
            embeddings,
            metadatas=metadatas,
            show_progress=show_progress,
            use_upsert=use_upsert,
        )
        return ids

    def _insert_relations(
        self,
        relation_texts: List[str],
        ids: Optional[List[str]] = None,
        embeddings: Optional[List[List[float]]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None,
        show_progress: bool = False,
        use_upsert: bool = False,
    ) -> List[str]:
        """
        Insert relations into the relation collection.

        This is a private method. Users should use the Graph abstraction layer.

        Args:
            relation_texts: List of relation texts.
            ids: Optional list of string IDs. If not provided, UUIDs are generated.
            embeddings: Pre-computed embeddings. Generated if not provided.
            metadatas: List of metadata dicts, each containing:
                - entity_ids: List of connected entity IDs (head and tail)
                - passage_ids: List of source passage IDs
                - subject: Subject entity text (optional, for structured triplet)
                - predicate: Predicate text (optional, for structured triplet)
                - object: Object entity text (optional, for structured triplet)
            show_progress: Whether to show progress bar.

        Returns:
            List of IDs (provided or generated).
        """
        if not relation_texts:
            return []

        if embeddings is None:
            embeddings = self.embedding_model.embed_batch(
                relation_texts, show_progress=show_progress, text_type="document"
            )

        # Generate UUIDs if IDs not provided
        if ids is None:
            ids = [generate_id() for _ in relation_texts]

        self._insert_data(
            self.relation_collection,
            ids,
            relation_texts,
            embeddings,
            metadatas=metadatas,
            show_progress=show_progress,
            use_upsert=use_upsert,
        )
        return ids

    def insert_passages(
        self,
        passage_texts: List[str],
        ids: Optional[List[str]] = None,
        embeddings: Optional[List[List[float]]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None,
        show_progress: bool = False,
        use_upsert: bool = False,
    ) -> List[str]:
        """
        Insert passages into the passage collection.

        Args:
            passage_texts: List of passage texts.
            ids: Optional list of string IDs. If not provided, UUIDs are generated.
            embeddings: Pre-computed embeddings. Generated if not provided.
            metadatas: List of metadata dicts, each containing:
                - entity_ids: List of entity IDs in this passage
                - relation_ids: List of relation IDs in this passage
            show_progress: Whether to show progress bar.

        Returns:
            List of IDs (provided or generated).
        """
        if not passage_texts:
            return []

        if embeddings is None:
            embeddings = self.embedding_model.embed_batch(
                passage_texts, show_progress=show_progress, text_type="document"
            )

        # Generate UUIDs if IDs not provided
        if ids is None:
            ids = [generate_id() for _ in passage_texts]

        self._insert_data(
            self.passage_collection,
            ids,
            passage_texts,
            embeddings,
            metadatas=metadatas,
            show_progress=show_progress,
            use_upsert=use_upsert,
        )
        return ids

    def _search_entities(
        self,
        query_embeddings: List[List[float]],
        top_k: Optional[int] = None,
    ) -> List[List[Dict[str, Any]]]:
        """
        Search for similar entities.

        This is a private method. Users should use the Graph abstraction layer.

        Args:
            query_embeddings: Query embedding vectors.
            top_k: Number of results to return per query.

        Returns:
            List of search results per query, each result includes:
            - id (str), text, distance
            - relation_ids, passage_ids (if stored)
        """
        top_k = top_k or self.settings.entity_top_k

        # ``relation_ids``/``passage_ids`` live in the edge table now — callers
        # that need adjacency for a hit pull it via :meth:`query_edges_by_src`.
        results = self.client.search(
            collection_name=self.entity_collection,
            data=query_embeddings,
            limit=top_k,
            output_fields=["id", "text"],
        )
        return results

    def _search_relations(
        self,
        query_embedding: List[float],
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search for similar relations.

        This is a private method. Users should use the Graph abstraction layer.

        Args:
            query_embedding: Query embedding vector.
            top_k: Number of results to return.

        Returns:
            List of search results, each includes:
            - id (str), text, distance
            - entity_ids, passage_ids (if stored)
        """
        top_k = top_k or self.settings.relation_top_k

        # ``passage_ids`` is unbounded (a relation can appear in many passages)
        # so it moved to the edge table. ``entity_ids`` stays inline — head +
        # tail only, fixed at 2 elements.
        results = self.client.search(
            collection_name=self.relation_collection,
            data=[query_embedding],
            limit=top_k,
            output_fields=[
                "id",
                "text",
                "entity_ids",
                "subject",
                "predicate",
                "object",
            ],
        )
        return results[0] if results else []

    def search_passages(
        self,
        query_embedding: List[float],
        top_k: Optional[int] = None,
        filter_expr: Optional[str] = None,
        extra_output_fields: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search for similar passages (naive RAG).

        Args:
            query_embedding: Query embedding vector.
            top_k: Number of results to return.
            filter_expr: Optional Milvus boolean expression (e.g.
                ``"created_ts >= 1700000000"``). Applied as ``filter`` on
                ``client.search`` — indexed scalar fields filter server-side.
            extra_output_fields: Extra fields to return alongside the default
                ``id, text, entity_ids, relation_ids``. Used by callers that
                materialised promoted scalar fields (e.g. ``created_ts``).

        Returns:
            List of search results with id (str) and text.
        """
        top_k = top_k or self.settings.final_top_k

        output_fields = ["id", "text", "entity_ids", "relation_ids"]
        if extra_output_fields:
            output_fields = output_fields + list(extra_output_fields)

        search_kwargs: Dict[str, Any] = {
            "collection_name": self.passage_collection,
            "data": [query_embedding],
            "limit": top_k,
            "output_fields": output_fields,
        }
        if filter_expr:
            search_kwargs["filter"] = filter_expr

        results = self.client.search(**search_kwargs)
        return results[0] if results else []

    def _get_entities_by_ids(
        self,
        entity_ids: List[str],
    ) -> List[Dict[str, Any]]:
        """
        Get entities by their IDs.

        This is a private method. Users should use the Graph abstraction layer.

        Args:
            entity_ids: List of entity IDs (strings).

        Returns:
            List of entity data with id, text, relation_ids, and passage_ids.
        """
        if not entity_ids:
            return []

        # Format IDs as quoted strings for Milvus filter
        ids_str = ", ".join(f'"{eid}"' for eid in entity_ids)
        results = self.client.query(
            collection_name=self.entity_collection,
            filter=f"id in [{ids_str}]",
            output_fields=["id", "text"],
        )
        return results

    def _get_relations_by_ids(
        self,
        relation_ids: List[str],
    ) -> List[Dict[str, Any]]:
        """
        Get relations by their IDs.

        This is a private method. Users should use the Graph abstraction layer.

        Args:
            relation_ids: List of relation IDs (strings).

        Returns:
            List of relation data with id, text, entity_ids, passage_ids,
            and structured triplet fields (subject, predicate, object).
        """
        if not relation_ids:
            return []

        # Format IDs as quoted strings for Milvus filter
        ids_str = ", ".join(f'"{rid}"' for rid in relation_ids)
        results = self.client.query(
            collection_name=self.relation_collection,
            filter=f"id in [{ids_str}]",
            output_fields=[
                "id",
                "text",
                "entity_ids",
                "subject",
                "predicate",
                "object",
            ],
        )
        return results

    def get_passages_by_ids(
        self,
        passage_ids: List[str],
        filter_expr: Optional[str] = None,
        extra_output_fields: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Get passages by their IDs.

        Args:
            passage_ids: List of passage IDs (strings).
            filter_expr: Optional additional boolean expression ANDed onto the
                id-in filter (e.g. a date range). Lets callers fetch only the
                subset of the given ids that match a scalar predicate.
            extra_output_fields: Extra fields to return alongside the default
                ``id, text, entity_ids, relation_ids``.

        Returns:
            List of passage data with id, text, entity_ids, and relation_ids.
        """
        if not passage_ids:
            return []

        # Format IDs as quoted strings for Milvus filter
        ids_str = ", ".join(f'"{pid}"' for pid in passage_ids)
        expr = f"id in [{ids_str}]"
        if filter_expr:
            expr = f"({expr}) and ({filter_expr})"

        output_fields = ["id", "text", "entity_ids", "relation_ids"]
        if extra_output_fields:
            output_fields = output_fields + list(extra_output_fields)

        results = self.client.query(
            collection_name=self.passage_collection,
            filter=expr,
            output_fields=output_fields,
        )
        return results

    # ==================== Update Operations ====================

    def _update_entity(
        self,
        entity_id: str,
        text: Optional[str] = None,
        embedding: Optional[List[float]] = None,
    ) -> bool:
        """
        Update an entity's name/embedding by ID using upsert.

        Adjacency lists used to ride on this row; they live in the edge
        collection now, so callers maintain ``relation_ids`` / ``passage_ids``
        via :meth:`insert_edges` and :meth:`delete_edges_touching` instead.
        """
        existing = self._get_entities_by_ids([entity_id])
        if not existing:
            return False

        entity_data = existing[0]
        update_data: Dict[str, Any] = {"id": entity_id}

        if text is not None:
            update_data["text"] = text
            if embedding is None:
                embedding = self.embedding_model.embed(text)
        else:
            update_data["text"] = entity_data["text"]

        if embedding is not None:
            update_data["vector"] = embedding
        else:
            # query() doesn't return the vector; re-embed from the current text.
            update_data["vector"] = self.embedding_model.embed(update_data["text"])

        self.client.upsert(collection_name=self.entity_collection, data=[update_data])
        return True

    def _update_relation(
        self,
        relation_id: str,
        text: Optional[str] = None,
        embedding: Optional[List[float]] = None,
        entity_ids: Optional[List[str]] = None,
        subject: Optional[str] = None,
        predicate: Optional[str] = None,
        object_: Optional[str] = None,
    ) -> bool:
        """
        Update a relation by ID using upsert.

        ``passage_ids`` is no longer a column — relation→passage adjacency
        lives in the edge collection. ``entity_ids`` (head + tail, always 2
        elements) stays inline.
        """
        existing = self._get_relations_by_ids([relation_id])
        if not existing:
            return False

        relation_data = existing[0]
        update_data: Dict[str, Any] = {"id": relation_id}

        if text is not None:
            update_data["text"] = text
            if embedding is None:
                embedding = self.embedding_model.embed(text)
        else:
            update_data["text"] = relation_data["text"]

        if embedding is not None:
            update_data["vector"] = embedding
        else:
            update_data["vector"] = self.embedding_model.embed(update_data["text"])

        if entity_ids is not None:
            update_data["entity_ids"] = entity_ids
        elif "entity_ids" in relation_data:
            update_data["entity_ids"] = relation_data["entity_ids"]

        for field_name, new_value in (
            ("subject", subject),
            ("predicate", predicate),
            ("object", object_),
        ):
            if new_value is not None:
                update_data[field_name] = new_value
            elif field_name in relation_data:
                update_data[field_name] = relation_data[field_name]

        self.client.upsert(collection_name=self.relation_collection, data=[update_data])
        return True

    def update_passage(
        self,
        passage_id: str,
        text: Optional[str] = None,
        embedding: Optional[List[float]] = None,
        entity_ids: Optional[List[str]] = None,
        relation_ids: Optional[List[str]] = None,
    ) -> bool:
        """
        Update a passage by ID using upsert.

        Args:
            passage_id: The passage ID to update.
            text: New text (optional).
            embedding: New embedding (optional, auto-generated if text changes).
            entity_ids: New entity IDs (optional).
            relation_ids: New relation IDs (optional).

        Returns:
            True if update succeeded, False if passage not found.
        """
        existing = self.get_passages_by_ids([passage_id])
        if not existing:
            return False

        passage_data = existing[0]

        # Build update data
        update_data = {"id": passage_id}

        if text is not None:
            update_data["text"] = text
            if embedding is None:
                embedding = self.embedding_model.embed(text)
        else:
            update_data["text"] = passage_data["text"]

        if embedding is not None:
            update_data["vector"] = embedding
        else:
            update_data["vector"] = self.embedding_model.embed(update_data["text"])

        if entity_ids is not None:
            update_data["entity_ids"] = entity_ids
        elif "entity_ids" in passage_data:
            update_data["entity_ids"] = passage_data["entity_ids"]

        if relation_ids is not None:
            update_data["relation_ids"] = relation_ids
        elif "relation_ids" in passage_data:
            update_data["relation_ids"] = passage_data["relation_ids"]

        self.client.upsert(
            collection_name=self.passage_collection,
            data=[update_data],
        )
        return True

    # ==================== Delete Operations ====================

    def _delete_entity(self, entity_id: str) -> bool:
        """
        Delete an entity by ID.

        This is a private method. Users should use the Graph abstraction layer.

        Args:
            entity_id: The entity ID to delete.

        Returns:
            True if deletion succeeded, False if entity not found.
        """
        existing = self._get_entities_by_ids([entity_id])
        if not existing:
            return False

        self.client.delete(
            collection_name=self.entity_collection,
            filter=f'id == "{entity_id}"',
        )
        return True

    def _delete_relation(self, relation_id: str) -> bool:
        """
        Delete a relation by ID.

        This is a private method. Users should use the Graph abstraction layer.

        Args:
            relation_id: The relation ID to delete.

        Returns:
            True if deletion succeeded, False if relation not found.
        """
        existing = self._get_relations_by_ids([relation_id])
        if not existing:
            return False

        self.client.delete(
            collection_name=self.relation_collection,
            filter=f'id == "{relation_id}"',
        )
        return True

    def delete_passage(self, passage_id: str) -> bool:
        """
        Delete a passage by ID.

        Args:
            passage_id: The passage ID to delete.

        Returns:
            True if deletion succeeded, False if passage not found.
        """
        existing = self.get_passages_by_ids([passage_id])
        if not existing:
            return False

        self.client.delete(
            collection_name=self.passage_collection,
            filter=f'id == "{passage_id}"',
        )
        return True

    def _delete_entities(self, entity_ids: List[str]) -> int:
        """
        Delete multiple entities by IDs.

        This is a private method. Users should use the Graph abstraction layer.

        Args:
            entity_ids: List of entity IDs to delete.

        Returns:
            Number of entities deleted.
        """
        if not entity_ids:
            return 0

        ids_str = ", ".join(f'"{eid}"' for eid in entity_ids)
        self.client.delete(
            collection_name=self.entity_collection,
            filter=f"id in [{ids_str}]",
        )
        return len(entity_ids)

    def _delete_relations(self, relation_ids: List[str]) -> int:
        """
        Delete multiple relations by IDs.

        This is a private method. Users should use the Graph abstraction layer.

        Args:
            relation_ids: List of relation IDs to delete.

        Returns:
            Number of relations deleted.
        """
        if not relation_ids:
            return 0

        ids_str = ", ".join(f'"{rid}"' for rid in relation_ids)
        self.client.delete(
            collection_name=self.relation_collection,
            filter=f"id in [{ids_str}]",
        )
        return len(relation_ids)

    def delete_passages(self, passage_ids: List[str]) -> int:
        """
        Delete multiple passages by IDs.

        Args:
            passage_ids: List of passage IDs to delete.

        Returns:
            Number of passages deleted.
        """
        if not passage_ids:
            return 0

        ids_str = ", ".join(f'"{pid}"' for pid in passage_ids)
        self.client.delete(
            collection_name=self.passage_collection,
            filter=f"id in [{ids_str}]",
        )
        return len(passage_ids)

    # ==================== Utility Methods ====================

    @classmethod
    def list_graphs(
        cls,
        milvus_uri: str = "./vector_graph_rag.db",
        milvus_token: Optional[str] = None,
        milvus_db: Optional[str] = None,
        entity_suffix: str = "vgrag_entities",
        relation_suffix: str = "vgrag_relations",
        passage_suffix: str = "vgrag_passages",
    ) -> List[Dict[str, Any]]:
        """
        List all available graphs (datasets) in Milvus.

        Discovers graphs by finding collections that match the pattern:
        - {prefix}_{entity_suffix} (e.g., ds_2wikimultihopqa_vgrag_entities)
        - {prefix}_{relation_suffix}
        - {prefix}_{passage_suffix}

        The graph name is extracted from the prefix (e.g., "ds_2wikimultihopqa").

        Args:
            milvus_uri: Milvus connection URI.
            milvus_token: Milvus authentication token.
            milvus_db: Milvus database name.
            entity_suffix: Suffix for entity collections.
            relation_suffix: Suffix for relation collections.
            passage_suffix: Suffix for passage collections.

        Returns:
            List of graph info dicts with keys:
            - name: Graph name (collection prefix)
            - entity_collection: Entity collection name
            - relation_collection: Relation collection name
            - passage_collection: Passage collection name
            - has_all_collections: Whether all 3 collections exist
        """
        # Create a temporary client
        client_kwargs: Dict[str, Any] = {"uri": milvus_uri}
        if milvus_token:
            client_kwargs["token"] = milvus_token
        if milvus_db:
            client_kwargs["db_name"] = milvus_db

        client = MilvusClient(**client_kwargs)

        # List all collections
        all_collections = client.list_collections()

        # Find entity collections and extract prefixes
        graphs: List[Dict[str, Any]] = []
        entity_suffix_pattern = f"_{entity_suffix}"

        for collection in all_collections:
            if collection.endswith(entity_suffix_pattern):
                # Extract prefix (graph name)
                prefix = collection[: -len(entity_suffix_pattern)]

                # Check for corresponding relation and passage collections
                relation_col = f"{prefix}_{relation_suffix}"
                passage_col = f"{prefix}_{passage_suffix}"

                has_relations = relation_col in all_collections
                has_passages = passage_col in all_collections

                graphs.append(
                    {
                        "name": prefix,
                        "entity_collection": collection,
                        "relation_collection": relation_col,
                        "passage_collection": passage_col,
                        "has_all_collections": has_relations and has_passages,
                    }
                )

        # Sort by name
        graphs.sort(key=lambda g: g["name"])

        return graphs

    @classmethod
    def delete_graph(
        cls,
        graph_name: str,
        milvus_uri: str = "./vector_graph_rag.db",
        milvus_token: Optional[str] = None,
        milvus_db: Optional[str] = None,
        entity_suffix: str = "vgrag_entities",
        relation_suffix: str = "vgrag_relations",
        passage_suffix: str = "vgrag_passages",
    ) -> bool:
        """
        Delete a graph and all its collections.

        Args:
            graph_name: Name of the graph to delete (collection prefix).
            milvus_uri: Milvus connection URI.
            milvus_token: Milvus authentication token.
            milvus_db: Milvus database name.
            entity_suffix: Suffix for entity collections.
            relation_suffix: Suffix for relation collections.
            passage_suffix: Suffix for passage collections.

        Returns:
            True if at least one collection was deleted, False otherwise.
        """
        # Create a temporary client
        client_kwargs: Dict[str, Any] = {"uri": milvus_uri}
        if milvus_token:
            client_kwargs["token"] = milvus_token
        if milvus_db:
            client_kwargs["db_name"] = milvus_db

        client = MilvusClient(**client_kwargs)

        # Collection names for this graph
        entity_col = f"{graph_name}_{entity_suffix}"
        relation_col = f"{graph_name}_{relation_suffix}"
        passage_col = f"{graph_name}_{passage_suffix}"

        deleted = False

        # Delete each collection if it exists
        for collection_name in [entity_col, relation_col, passage_col]:
            try:
                if client.has_collection(collection_name):
                    client.drop_collection(collection_name)
                    deleted = True
            except Exception as e:
                # Log error but continue with other collections
                logger.error("Error deleting collection %s: %s", collection_name, e)

        return deleted

    def get_collection_stats(self) -> Dict[str, int]:
        """
        Get statistics for all collections.

        Returns:
            Dict with entity_count, relation_count, passage_count.
        """
        stats = {
            "entity_count": 0,
            "relation_count": 0,
            "passage_count": 0,
        }

        try:
            if self.client.has_collection(self.entity_collection):
                entity_stats = self.client.get_collection_stats(self.entity_collection)
                stats["entity_count"] = entity_stats.get("row_count", 0)
        except Exception:
            pass

        try:
            if self.client.has_collection(self.relation_collection):
                relation_stats = self.client.get_collection_stats(self.relation_collection)
                stats["relation_count"] = relation_stats.get("row_count", 0)
        except Exception:
            pass

        try:
            if self.client.has_collection(self.passage_collection):
                passage_stats = self.client.get_collection_stats(self.passage_collection)
                stats["passage_count"] = passage_stats.get("row_count", 0)
        except Exception:
            pass

        return stats
