import os
from dotenv import load_dotenv
import uuid

from langchain_docling.loader import DoclingLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores.utils import filter_complex_metadata

from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk

load_dotenv()


class ResumeElasticIndexer:
    def __init__(
        self,
        elastic_url: str,
        index_name: str,
        embedding_model: str = "text-embedding-3-small",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ):
        self.elastic_url = elastic_url
        self.index_name = index_name

        self.es = Elasticsearch(elastic_url)

        self.embedder = OpenAIEmbeddings(model=embedding_model)
        self.embedding_dims = 1536 

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

    def load_pdf(self, file_path: str):
        loader = DoclingLoader(file_path=file_path)
        docs = loader.load()
        print(f"Loaded {len(docs)} pages from {file_path}")
        return docs


    def chunk_documents(self, docs):
        chunks = self.splitter.split_documents(docs)
        chunks = filter_complex_metadata(chunks)
        print(f"Created {len(chunks)} chunks")
        return chunks


    def create_index(self):
        if self.es.indices.exists(index=self.index_name):
            print(f"Index `{self.index_name}` already exists")
            return

        mapping = {
            "mappings": {
                "properties": {
                    "text": { "type": "text" },

                    "vector": {
                        "type": "dense_vector",
                        "dims": 1536,
                        "index": True,
                        "similarity": "cosine"
                    },

                    "metadata": {
                        "properties": {
                            "resume_id": {
                                "type": "keyword"
                            },
                            "chunk_id": {
                                "type": "integer"
                            },
                            "source": {
                                "type": "keyword"
                            }
                        }
                    }
                }
            }
        }

        self.es.indices.create(index=self.index_name, body=mapping)
        print(f"Created index `{self.index_name}`")



    def embed_chunks(self, chunks):
        texts = [doc.page_content for doc in chunks]
        vectors = self.embedder.embed_documents(texts)
        print("Embeddings generated")
        return vectors

  
    def index_chunks(self, chunks, vectors, source_file: str):
        resume_id = os.path.basename(source_file)
        run_id = str(uuid.uuid4())[:8]

        actions = []

        for i, (doc, vector) in enumerate(zip(chunks, vectors)):
            actions.append({
                "_index": self.index_name,
                "_id": f"{resume_id}_{run_id}_{i}",
                "_source": {
                    "text": doc.page_content,
                    "vector": vector,
                    "metadata": {
                        "resume_id": resume_id,
                        "chunk_id": i,
                        "run_id": run_id,
                        "source": source_file
                    }
                }
            })

        bulk(self.es, actions)
        self.es.indices.refresh(index=self.index_name)
        print(f"Indexed {len(actions)} chunks for {resume_id}")



    def verify(self):
        count = self.es.count(index=self.index_name)["count"]
        print(f"Total documents in ES: {count}")

        sample = self.es.search(
            index=self.index_name,
            body={"size": 1, "query": {"match_all": {}}}
        )

        if sample["hits"]["hits"]:
            print("Sample document fields:",
                  sample["hits"]["hits"][0]["_source"].keys())

  
    def ingest_pdf(self, file_path: str):
        docs = self.load_pdf(file_path)
        chunks = self.chunk_documents(docs)
        vectors = self.embed_chunks(chunks)
        self.index_chunks(chunks, vectors, source_file=file_path)
        self.verify()


indexer = ResumeElasticIndexer(
    elastic_url=os.getenv('ELASTIC_URL'),
    index_name=os.getenv('ELASTIC_INDEX')
)

indexer.create_index()
indexer.ingest_pdf("data/resumes/piyush_agarwal.pdf")
indexer.ingest_pdf("data/resumes/arjit_singh.pdf")
indexer.ingest_pdf("data/resumes/mohit_kothari.pdf")

