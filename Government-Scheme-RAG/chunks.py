from langchain_text_splitters import RecursiveCharacterTextSplitter
from ingestion import documents

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1200,
    chunk_overlap = 200
)

chunks = text_splitter.split_documents(documents)

