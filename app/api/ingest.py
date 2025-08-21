# app/api/ingest.py
from fastapi import APIRouter, UploadFile, File, Form, BackgroundTasks, HTTPException
from typing import Optional
import uuid
import os
from app.utils.pdf_parser import extract_text_from_pdf
from app.core.chunking import chunk_by_fixed, chunk_by_sentences
from app.core.embeddings import EmbeddingProviderImpl
from app.core.vector_store import VectorStoreImpl
from app.core.db import AsyncSessionLocal
from app.models import schemas
from app.models.orm_models import Document
from sqlalchemy.ext.asyncio import AsyncSession

router = APIRouter()

EMBEDDER = EmbeddingProviderImpl()
VSTORE = VectorStoreImpl(collection_name="documents")
@router.post("/upload", response_model=schemas.IngestResponse)
async def upload_document(file: UploadFile = File(...), title: Optional[str] = Form(None),
                          source: Optional[str] = Form(None),
                          chunk_method: str = Form("fixed"),
                          max_chars: int = Form(1000),
                          overlap: int = Form(200)):
    
    import tempfile

    # save uploaded file to a temp directory (cross-platform)
    ext = os.path.splitext(file.filename)[1].lower()
    tmp_dir = tempfile.gettempdir()  # automatically handles Windows/Linux paths
    tmp_path = os.path.join(tmp_dir, f"{uuid.uuid4().hex}{ext}")

    contents = await file.read()
    with open(tmp_path, "wb") as f:
        f.write(contents)

    # extract text
    if ext == ".pdf":
        text = extract_text_from_pdf(tmp_path)
    elif ext == ".txt":
        text = contents.decode("utf-8")
    else:
        raise HTTPException(status_code=400, detail="Unsupported file type.")

    # chunk
    if chunk_method == "fixed":
        chunks = chunk_by_fixed(text, max_chars=max_chars, overlap=overlap)
    elif chunk_method == "sentences":
        chunks = chunk_by_sentences(text, max_chars=max_chars)
    else:
        raise HTTPException(status_code=400, detail="Unknown chunk method")

    # create embeddings
    embeddings = EMBEDDER.embed_texts_sync(chunks)  # sync for simplicity; can use async
    # prepare vectors for upsert
    vectors = []
    doc_id = uuid.uuid4().hex
    for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
        vec_id = f"{doc_id}::{i}"
        meta = {"doc_id": doc_id, "chunk_index": i, "text": chunk[:1000], "title": title, "source": source}
        vectors.append((vec_id, emb, meta))

    # upsert
    await VSTORE.upsert(vectors)

    # store metadata in SQL
    async with AsyncSessionLocal() as session:
        doc = Document(id=doc_id, title=title, source=source, metadata={"num_chunks": len(chunks)})
        session.add(doc)
        await session.commit()
        print("DB commit done")

    return schemas.IngestResponse(doc_id=doc_id, num_chunks=len(chunks))

