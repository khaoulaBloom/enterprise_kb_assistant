from __future__ import annotations

from pathlib import Path

import chromadb


class ChromaVectorStore:
    """Small wrapper around ChromaDB for storing and searching chunks."""

    def __init__(self, persist_dir: str = "chroma_db", collection_name: str = "pdf_chunks") -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(name=self.collection_name)

    def reset_collection(self) -> None:
        """Start fresh for a new uploaded PDF."""
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(name=self.collection_name)

    def add_chunks(self, chunks: list[dict[str, object]], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")

        ids = [str(chunk["id"]) for chunk in chunks]
        documents = [str(chunk["text"]) for chunk in chunks]
        metadatas = [
            {
                "page": int(chunk["page"]),
                "chunk_index": int(chunk["chunk_index"]),
                "source": str(chunk["source"]),
                "source_name": str(chunk["source_name"]),
                "source_type": str(chunk["source_type"]),
                "page_number": int(chunk["page_number"]),
                "section_title": str(chunk.get("section_title") or ""),
                "document_id": str(chunk["document_id"]),
                "url": str(chunk.get("url") or ""),
                "page_title": str(chunk.get("page_title") or ""),
            }
            for chunk in chunks
        ]

        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )

    def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        metadata_filter: dict[str, object] | None = None,
    ) -> list[dict[str, object]]:
        where_clause: dict[str, object] | None = None
        if metadata_filter:
            # Chroma expects one operator at top-level for multi-field conditions.
            # Convert {"a": 1, "b": 2} -> {"$and": [{"a": 1}, {"b": 2}]}
            cleaned = {
                str(k): v
                for k, v in metadata_filter.items()
                if str(k).strip() and v is not None and str(v).strip() != ""
            }
            if cleaned:
                if len(cleaned) == 1:
                    where_clause = cleaned
                else:
                    where_clause = {"$and": [{k: v} for k, v in cleaned.items()]}

        query_kwargs: dict[str, object] = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where_clause:
            query_kwargs["where"] = where_clause

        result = self.collection.query(**query_kwargs)

        ids = result.get("ids", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        matches: list[dict[str, object]] = []
        for match_id, doc, metadata, distance in zip(ids, documents, metadatas, distances):
            matches.append(
                {
                    "id": match_id,
                    "text": doc,
                    "page": metadata.get("page"),
                    "chunk_index": metadata.get("chunk_index"),
                    "source": metadata.get("source"),
                    "source_name": metadata.get("source_name"),
                    "source_type": metadata.get("source_type"),
                    "page_number": metadata.get("page_number"),
                    "section_title": metadata.get("section_title"),
                    "document_id": metadata.get("document_id"),
                    "url": metadata.get("url"),
                    "page_title": metadata.get("page_title"),
                    "distance": distance,
                }
            )

        return matches

    def count(self) -> int:
        return self.collection.count()
