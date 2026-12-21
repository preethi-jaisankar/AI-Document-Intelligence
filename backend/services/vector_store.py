
import json
from pathlib import Path
from threading import RLock

import faiss

from backend.embeddings import generate_embeddings


class VectorStore:

    def __init__(self):

        self.storage_dir = Path("data/vector_store")
        self.storage_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.index_path = self.storage_dir / "index.faiss"
        self.metadata_path = self.storage_dir / "metadata.json"

        self.index = None
        self.chunks = []
        self.lock = RLock()

        self.load()


    def save(self):

        if self.index is not None:

            faiss.write_index(
                self.index,
                str(self.index_path)
            )

            with open(
                self.metadata_path,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    self.chunks,
                    file,
                    ensure_ascii=False,
                    indent=2
                )


    def load(self):

        if (
            self.index_path.exists()
            and self.metadata_path.exists()
        ):

            index = faiss.read_index(
                str(self.index_path)
            )

            with open(
                self.metadata_path,
                "r",
                encoding="utf-8"
            ) as file:

                chunks = json.load(file)

            if index.ntotal != len(chunks):
                raise ValueError(
                    "Vector index and metadata do not match."
                )

            self.index = index
            self.chunks = chunks

            print(
                f"Loaded {len(self.chunks)} saved chunks."
            )


    def add_documents(self, chunks):

        if not chunks:
            return

        with self.lock:

            existing = {
                (
                    chunk["filename"],
                    chunk["page"],
                    chunk["text"]
                )
                for chunk in self.chunks
            }

            new_chunks = []

            for chunk in chunks:

                key = (
                    chunk["filename"],
                    chunk["page"],
                    chunk["text"]
                )

                if key not in existing:
                    new_chunks.append(chunk)
                    existing.add(key)

            if not new_chunks:
                return

            embeddings = generate_embeddings(
                [chunk["text"] for chunk in new_chunks]
            )

            dimension = embeddings.shape[1]

            if self.index is None:
                self.index = faiss.IndexFlatIP(
                    dimension
                )

            self.index.add(embeddings)

            self.chunks.extend(new_chunks)

            self.save()


    def search(self, query, top_k=3):

        with self.lock:

            if self.index is None or not self.chunks:
                return []

            if not query.strip() or top_k <= 0:
                return []

            query_embedding = generate_embeddings(
                [query]
            )

            scores, indices = self.index.search(
                query_embedding,
                min(top_k, len(self.chunks))
            )

            results = []

            for score, index in zip(
                scores[0],
                indices[0]
            ):

                if index >= 0:

                    results.append({
                        **self.chunks[index],
                        "score": float(score)
                    })

            return results
    def list_documents(self):

        with self.lock:

            return sorted({
                chunk["filename"]
                for chunk in self.chunks
            })


    def search_by_document(self, query, filename, top_k=3):

        with self.lock:

            if self.index is None or not self.chunks:
                return []

            if not query.strip() or top_k <= 0:
                return []

            document_indices = [
                index
                for index, chunk in enumerate(self.chunks)
                if chunk["filename"] == filename
            ]

            if not document_indices:
                return []

            query_embedding = generate_embeddings([query])

            results = []

            for index in document_indices:

                vector = self.index.reconstruct(index)

                score = float(query_embedding[0] @ vector)

                results.append({
                    **self.chunks[index],
                    "score": score
                })

            results.sort(
                key=lambda item: item["score"],
                reverse=True
            )

            return results[:top_k]
