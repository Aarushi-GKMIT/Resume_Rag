from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

class ResumeGenerator:
    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        temperature: float = 0.2,
    ):
        self.llm = ChatOpenAI(
            model=model_name,
            temperature=temperature
        )

        self.prompt = ChatPromptTemplate.from_template(
            """
            You are a resume analysis assistant.

            Answer the question ONLY using the context provided.

            Context:
            {context}

            Question:
            {question}

            Answer:
            """
        )

    def generate(self, query: str, contexts):

        chain = self.prompt | self.llm

        response = chain.invoke({
            "context": contexts,
            "question": query
        })

        return response.content

