from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


class RAGChatbot:
    def __init__(self, llm, retriever):
        self.llm = llm
        self.retriever = retriever
        self.chat_history = []

        # Chain to convert follow-up questions into standalone questions
        contextualize_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """
                Given the conversation history and the latest user question,
                reformulate the question into a standalone question.

                Do not answer the question.
                If the question is already standalone, return it unchanged.
                """,
                ),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{input}"),
            ]
        )

        self.contextualize_chain = contextualize_prompt | self.llm | StrOutputParser()

        # Chain to generate answers using retrieved context
        answer_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """
                You are a helpful assistant answering questions
                using the provided context.

                Context:
                {context}

                Instructions:
                - Answer using the provided context.
                - Do not make up information.
                - If the answer is not available in the context,
                  explicitly say that you don't know.
                - Maintain a natural conversational tone.
                """,
                ),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{input}"),
            ]
        )

        self.answer_chain = answer_prompt | self.llm | StrOutputParser()

    def ask(self, question: str) -> str:

        # Step 1: Contextualize the question if history exists
        if self.chat_history:
            search_query = self.contextualize_chain.invoke(
                {
                    "input": question,
                    "chat_history": self.chat_history,
                }
            )
        else:
            search_query = question

        # Step 2: Retrieve relevant documents
        documents = self.retriever.invoke(search_query)

        # Step 3: Combine retrieved documents into context
        context = "\n\n".join(doc.page_content for doc in documents)

        # Step 4: Generate the answer
        answer = self.answer_chain.invoke(
            {
                "input": question,
                "context": context,
                "chat_history": self.chat_history,
            }
        )

        # Step 5: Update conversation history
        self.chat_history.extend(
            [
                HumanMessage(content=question),
                AIMessage(content=answer),
            ]
        )

        return answer
