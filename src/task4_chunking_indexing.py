"""
Task 4 — Chunking & Indexing vào Vector Store.

Pipeline:
Markdown files
    ↓
RecursiveCharacterTextSplitter
    ↓
BAAI/bge-m3 embeddings
    ↓
ChromaDB
"""


from pathlib import Path
import shutil


STANDARDIZED_DIR = (
    Path(__file__).parent.parent
    / "data"
    / "standardized"
)

CHROMA_DIR = (
    Path(__file__).parent.parent
    / "chroma_db"
)



# ==============================
# CONFIGURATION
# ==============================


# RecursiveCharacterTextSplitter:
# - Giữ được cấu trúc văn bản tốt
# - Phù hợp tài liệu pháp luật + thông báo
# - Không cần tính embedding khi split
CHUNK_SIZE = 800

CHUNK_OVERLAP = 100


CHUNKING_METHOD = "recursive"



# BAAI/bge-m3:
# - Multilingual
# - Hỗ trợ tiếng Việt tốt
# - 1024 chiều
# - Phù hợp semantic search

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

EMBEDDING_DIM = 384



VECTOR_STORE = "chromadb"

COLLECTION_NAME = "university_services_docs"



# ==============================
# LOAD DOCUMENTS
# ==============================


def load_documents() -> list[dict]:

    documents = []


    for md_file in STANDARDIZED_DIR.rglob("*.md"):

        content = md_file.read_text(
            encoding="utf-8"
        )


        doc_type = (
            "legal"
            if "legal" in str(md_file)
            else "news"
        )


        documents.append(
            {
                "content": content,

                "metadata": {
                    "source": md_file.name,
                    "path": str(md_file),
                    "type": doc_type
                }
            }
        )


    return documents



# ==============================
# CHUNKING
# ==============================


def chunk_documents(
    documents: list[dict]
) -> list[dict]:


    from langchain_text_splitters import (
        RecursiveCharacterTextSplitter
    )


    splitter = RecursiveCharacterTextSplitter(

        chunk_size=CHUNK_SIZE,

        chunk_overlap=CHUNK_OVERLAP,

        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )


    chunks = []


    for doc in documents:


        splits = splitter.split_text(
            doc["content"]
        )


        for index, text in enumerate(splits):

            chunks.append(
                {
                    "content": text,

                    "metadata": {
                        **doc["metadata"],

                        "chunk_index": index
                    }
                }
            )


    return chunks



# ==============================
# EMBEDDING
# ==============================


def embed_chunks(
    chunks: list[dict]
) -> list[dict]:


    from sentence_transformers import (
        SentenceTransformer
    )


    print(
        "Loading embedding model:",
        EMBEDDING_MODEL
    )


    model = SentenceTransformer(
        EMBEDDING_MODEL,
        local_files_only=True,
    )


    texts = [
        c["content"]
        for c in chunks
    ]


    embeddings = model.encode(

        texts,

        batch_size=16,

        show_progress_bar=True,

        normalize_embeddings=True
    )



    for chunk, emb in zip(
        chunks,
        embeddings
    ):

        chunk["embedding"] = (
            emb.tolist()
        )


    return chunks



# ==============================
# INDEX CHROMADB
# ==============================


def index_to_vectorstore(
    chunks: list[dict]
):


    import chromadb


    # Xóa DB cũ tránh trùng dữ liệu
    if CHROMA_DIR.exists():

        shutil.rmtree(
            CHROMA_DIR
        )


    CHROMA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    client = chromadb.PersistentClient(

        path=str(CHROMA_DIR)

    )


    collection = client.get_or_create_collection(

        name=COLLECTION_NAME,

        metadata={
            "hnsw:space": "cosine"
        }

    )


    ids = []

    documents = []

    embeddings = []

    metadatas = []



    for i, chunk in enumerate(chunks):


        ids.append(
            f"chunk_{i}"
        )


        documents.append(
            chunk["content"]
        )


        embeddings.append(
            chunk["embedding"]
        )


        metadatas.append(
            chunk["metadata"]
        )



    collection.upsert(

        ids=ids,

        documents=documents,

        embeddings=embeddings,

        metadatas=metadatas

    )


    print(
        "ChromaDB saved:",
        CHROMA_DIR
    )



# ==============================
# PIPELINE
# ==============================


def run_pipeline():

    print("="*50)

    print(
        "Task 4: Chunking & Indexing"
    )

    print(
        f"Chunking: {CHUNKING_METHOD}"
    )

    print(
        f"Size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}"
    )

    print(
        f"Embedding={EMBEDDING_MODEL}"
    )

    print("="*50)



    docs = load_documents()

    print(
        f"✓ Loaded {len(docs)} documents"
    )


    chunks = chunk_documents(
        docs
    )

    print(
        f"✓ Created {len(chunks)} chunks"
    )


    chunks = embed_chunks(
        chunks
    )

    print(
        f"✓ Embedded {len(chunks)} chunks"
    )


    index_to_vectorstore(
        chunks
    )


    print(
        "✓ Indexed successfully"
    )



if __name__ == "__main__":

    run_pipeline()
