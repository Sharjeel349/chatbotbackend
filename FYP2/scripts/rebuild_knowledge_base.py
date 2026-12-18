"""Refresh the chatbot and LangChain indexes from local Markdown files."""

import hashlib
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from FYP2.core.config import BASE_DIR, CHROMA_DIR, EMBED_MODEL, KNOWLEDGE_DIR, LOCAL_OLLAMA
from FYP2.core.ollama import local_models
from FYP2.services.chatbot.knowledge_service import get_chroma_collection

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings


def load_documents():
    documents = []
    ids = []
    for path in sorted(KNOWLEDGE_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        sections = [section.strip() for section in text.split("\n## ") if section.strip()]
        for index, section in enumerate(sections):
            content = section if index == 0 else f"## {section}"
            source = str(path.relative_to(BASE_DIR))
            documents.append(
                Document(page_content=content, metadata={"source": source})
            )
            ids.append(
                hashlib.sha256(f"{source}:{index}".encode("utf-8")).hexdigest()
            )
    return documents, ids


def main():
    documents, ids = load_documents()
    if not documents:
        raise SystemExit("No Markdown files found in FYP2/knowledge")

    if EMBED_MODEL not in local_models():
        raise SystemExit(f"Missing local embedding model {EMBED_MODEL}")

    if get_chroma_collection() is None:
        raise SystemExit("Could not update the chatbot policy index")

    vectorstore = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=OllamaEmbeddings(
            model=EMBED_MODEL,
            base_url=LOCAL_OLLAMA,
            client_kwargs={"trust_env": False, "follow_redirects": False},
        ),
    )
    vectorstore.add_documents(documents=documents, ids=ids)
    print(f"Indexed {len(documents)} university knowledge sections.")


if __name__ == "__main__":
    main()
