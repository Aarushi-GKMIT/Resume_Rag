import os
import re
from dotenv import load_dotenv
from elasticsearch import Elasticsearch
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from pydantic import BaseModel, Field
import cohere

load_dotenv()


class NameExtraction(BaseModel):
    full_name: str | None = Field(
        None,
        description="Full name of the person mentioned in the query, or null if none"
    )


class ResumeRetriever:
    def __init__(
        self,
        elastic_url: str,
        index_name: str,
        embedding_model: str = "text-embedding-3-small",
        top_k: int = 10,
        rerank_top_n: int = 7,
    ):
        self.es = Elasticsearch(elastic_url)
        self.index_name = index_name

        self.embedder = OpenAIEmbeddings(model=embedding_model)

        self.name_llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0
        )

        self.cohere = cohere.Client(os.getenv("COHERE_API_KEY"))

        self.top_k = top_k
        self.rerank_top_n = rerank_top_n


    def embed_query(self, query: str):
        return self.embedder.embed_query(query)

    def extract_filename_from_query(self, query: str):
        prompt = f"""
        Extract the full name of a person from the query below.
        If no person name is mentioned, return null.

        Query: "{query}"
        """

        structured_llm = self.name_llm.with_structured_output(NameExtraction)
        result = structured_llm.invoke(prompt)

        if not result or not result.full_name:
            return None

        name = result.full_name.lower().strip()
        name = re.sub(r"[^a-z\s]", "", name)
        name = "_".join(name.split())

        return f"{name}.pdf"

    def cosine_search(self, query_vector, resume_id=None):
        bool_query = {
            "must": [{"match_all": {}}]
        }

        if resume_id:
            bool_query["filter"] = [{
                "term": {
                    "metadata.resume_id": resume_id  
                }
            }]

        search_query = {
            "size": self.top_k,
            "query": {
                "script_score": {
                    "query": {
                        "bool": bool_query
                    },
                    "script": {
                        "source": "cosineSimilarity(params.q, 'vector') + 1.0",
                        "params": {"q": query_vector},
                    }
                }
            }
        }

        response = self.es.search(
            index=self.index_name,
            body=search_query
        )

        return [
            {
                "text": hit["_source"]["text"],
                "metadata": hit["_source"]["metadata"],
                "score": hit["_score"],
            }
            for hit in response["hits"]["hits"]
        ]



    def rerank(self, query: str, docs):
        if not docs:
            print("No documents to rerank")
            return []

        documents = [d["text"] for d in docs]

        reranked = self.cohere.rerank(
            query=query,
            documents=documents,
            top_n=min(self.rerank_top_n, len(documents)),
            model="rerank-english-v3.0",
        )

        return [
            {
                "text": documents[r.index],
                "relevance_score": r.relevance_score,
            }
            for r in reranked.results
        ]


    def retrieve(self, query: str):
        query_vector = self.embed_query(query)

        resume_id = self.extract_filename_from_query(query)
        print("Extracted resume_id:", resume_id)


        candidates = self.cosine_search(
            query_vector=query_vector,
            resume_id=resume_id
        )

        if not candidates:
            print("Falling back to vector-only search")
            candidates = self.cosine_search(
                query_vector=query_vector,
                resume_id=None
            )

        return self.rerank(query, candidates)


retriever = ResumeRetriever(
    elastic_url=os.getenv("ELASTIC_URL"),
    index_name=os.getenv("ELASTIC_INDEX"),
)
