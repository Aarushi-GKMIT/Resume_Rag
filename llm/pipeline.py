import os
from dotenv import load_dotenv

from llm.retrieval.retriever import ResumeRetriever
from llm.generator.answer_generator import ResumeGenerator

load_dotenv()


class ResumeRAGPipeline:

    def __init__(
        self,
        elastic_url: str,
        index_name: str,
        embedding_model: str = "text-embedding-3-small",
        top_k: int = 10,
        rerank_top_n: int = 3,
        llm_model: str = "gpt-4o-mini",
    ):
        self.retriever = ResumeRetriever(
            elastic_url=elastic_url,
            index_name=index_name,
            embedding_model=embedding_model,
            top_k=top_k,
            rerank_top_n=rerank_top_n,
        )

        self.generator = ResumeGenerator(
            model_name=llm_model,
            temperature=0.2,
        )

    def run(self, query: str):
        
        retrieved_docs = self.retriever.retrieve(query)

        if not retrieved_docs:
            return "No relevant information found in the resumes."

        answer = self.generator.generate(
            query=query,
            contexts=retrieved_docs
        )

        return answer


if __name__ == "__main__":
    pipeline = ResumeRAGPipeline(
        elastic_url=os.getenv("ELASTIC_URL"),
        index_name=os.getenv("ELASTIC_INDEX"),
    )

    while True:
        query = input("\nEnter your query (or type 'exit'): ")

        if query.lower() == "exit":
            break

        response = pipeline.run(query)

        print("\nANSWER")
        print(response)
