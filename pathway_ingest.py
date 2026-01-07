import json
import pandas as pd
import pathway as pw

class BookChunkSchema(pw.Schema):
    chunk_id: str
    book_name: str
    text: str
    token_start: int
    token_end: int
    chapter: str | None

with open("enriched_chunks.json", "r", encoding="utf-8") as f:
    enriched_chunks = json.load(f)

assert isinstance(enriched_chunks, list)
assert len(enriched_chunks) > 0

# Convert JSON to pandas DataFrame
df = pd.DataFrame(enriched_chunks)

# Create Pathway table from pandas DataFrame
book_table = pw.debug.table_from_pandas(df, schema=BookChunkSchema)

print(f"✅ Ingested {len(enriched_chunks)} chunks into Pathway")

# Print first few rows to verify
pw.debug.compute_and_print(book_table.select(pw.this.chunk_id, pw.this.book_name))

import numpy as np

def embed_text(text: str) -> list[float]:
    """
    Embeds a text chunk into a vector.
    Replace implementation later with real model.
    """
    # PLACEHOLDER — do NOT use random in final version
    # This is only to validate Pathway indexing
    return np.zeros(768).tolist()




from openai import OpenAI

client = OpenAI()

EMBEDDING_MODEL = "text-embedding-3-large"

def embed_text_openai(text: str) -> list[float]:
    """
    Generate an embedding for a chunk of text using OpenAI.
    """
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    )
    return response.data[0].embedding


# book_table_with_embeddings = book_table.with_columns(
#     embedding=pw.apply(embed_text, pw.this.text)
# )

# book_vector_index = pw.ml.index.KNNIndex(
#     book_table_with_embeddings.embedding,
#     book_table_with_embeddings,
# )
book_table_with_embeddings = book_table.with_columns(
    embedding=pw.apply(embed_text_openai, pw.this.text)
)

from pathway.ml.index import KNNIndex

book_vector_index = KNNIndex(
    book_table_with_embeddings.embedding,
    book_table_with_embeddings
)
