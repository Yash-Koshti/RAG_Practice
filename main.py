from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.rag_practice import create_vector_index

load_dotenv()


directory = Path("./data")


def collect_documents(dir: Path) -> list[Document]:
    documents: list[Document] = []

    for file_path in dir.rglob("*"):
        if file_path.is_file():
            content = file_path.read_text(encoding="utf-8")
            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "file_name": str(file_path).split("\\")[-1],
                        "path": str(file_path),
                    },
                )
            )

    print(f"Found {len(documents)} documents.")
    return documents


def separate_chunks(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150, strip_whitespace=True
    )
    all_splits = splitter.split_documents(docs)

    print(f"Created {len(all_splits)} chunks of {len(docs)} documents")

    return all_splits


def main():
    documents = collect_documents(directory)
    doc_chunks = separate_chunks(documents)
    vector_store = create_vector_index()

    vector_store.add_documents(doc_chunks)

    print(f"Indexed {len(doc_chunks)} chunks.")


if __name__ == "__main__":
    main()
