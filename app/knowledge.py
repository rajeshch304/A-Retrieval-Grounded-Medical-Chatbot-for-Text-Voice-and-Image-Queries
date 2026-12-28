
from functools import lru_cache

from pinecone import Pinecone, ServerlessSpec
from groq import Groq
from sentence_transformers import SentenceTransformer

from app.config import settings


# --------------------------------------------------
# 1. LOAD GROQ AND PINECONE CLIENTS
# --------------------------------------------------

@lru_cache(maxsize=1)
def clients():

    if not settings.groq_api_key or not settings.pinecone_api_key:
        raise ValueError(
            "GROQ_API_KEY and PINECONE_API_KEY "
            "must be set in your environment variables."
        )

    groq_client = Groq(api_key=settings.groq_api_key)

    pinecone_client = Pinecone(
        api_key=settings.pinecone_api_key
    )

    return groq_client, pinecone_client


# --------------------------------------------------
# 2. LOAD SENTENCE TRANSFORMER MODEL
# --------------------------------------------------

@lru_cache(maxsize=1)
def embedding_model():

    return SentenceTransformer(settings.EMBEDDING_MODEL)


# --------------------------------------------------
# 3. CREATE OR CONNECT TO PINECONE INDEX
# --------------------------------------------------

def ensure_index():

    _, pc = clients()

    if not pc.has_index(settings.pinecone_index):

        pc.create_index(
            name=settings.pinecone_index,
            dimension=384,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )

    return pc.Index(settings.pinecone_index)


# --------------------------------------------------
# 4. CONVERT TEXT INTO EMBEDDINGS
# --------------------------------------------------

def embed(texts):

    """
    Convert a list of text chunks into vectors.

    all-MiniLM-L6-v2 creates 384-dimensional vectors.
    """

    model = embedding_model()

    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    return vectors.tolist()


# --------------------------------------------------
# 5. SEARCH THE MEDICAL KNOWLEDGE BASE
# --------------------------------------------------

def search_kb(query, top_k=3):

    index = ensure_index()

    # Convert the user's question into a vector
    query_vector = embed([query])[0]

    # Search Pinecone for similar chunks
    result = index.query(
        vector=query_vector,
        top_k=top_k,
        include_metadata=True
    )

    # Return the matching medical text
    return [
        {
            "page": match.metadata.get("page"),
            "article": match.metadata.get("article"),
            "section": match.metadata.get("section"),
            "text": match.metadata.get("text", ""),
            "score": round(match.score, 3),
            "source": match.metadata.get(
                "source", "Gale Encyclopedia"
            )
        }
        for match in result.matches
        if match.score >= 0.30
    ]
