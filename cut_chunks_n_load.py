import os
import sys

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer


def chunk_text(text: str, chunk_size: int = 600, overlap: int = 100) -> list[str]:
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk:
            chunks.append(chunk)
    return chunks


def chunks_from_folder_files(path: str = "docs/txt"):
    all_chunks = []
    for filename in os.listdir(f"{path}"):
        if ".txt" != filename[-4:]:
            continue
        with open(f"{path}/{filename}", encoding="utf-8") as f:
            text = f.read()
        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            all_chunks.append(
                {"text": chunk, "source": filename, "chunk_id": f"{filename}_{i}"}
            )
    return all_chunks


all_chunks = chunks_from_folder_files()

embedder = SentenceTransformer("intfloat/multilingual-e5-large")
# альтернатива полегче: "paraphrase-multilingual-MiniLM-L12-v2" (быстрее, слабее качество)

qdrant = QdrantClient(url="http://localhost:6333")

COLLECTION = "bee_knowledge"
vector_size = embedder.get_embedding_dimension()
if vector_size is None:
    print("Vector-size не найден.")
    sys.exit()
if (
    input(
        'Если вы запускаете это в первый раз и ещё не создали коллекцию, то напишите "0": '
    )
    == "0"
):
    qdrant.recreate_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )

texts_for_embedding = [f"passage: {c['text']}" for c in all_chunks]
embeddings = embedder.encode(texts_for_embedding, show_progress_bar=True)

points = [
    PointStruct(
        id=i,
        vector=embeddings[i].tolist(),
        payload={"text": all_chunks[i]["text"], "source": all_chunks[i]["source"]},
    )
    for i in range(len(all_chunks))
]

qdrant.upsert(collection_name=COLLECTION, points=points)

print(f"Загружено {len(points)} чанков в Qdrant")
