from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from src.rag_practice import RAGChatbot, create_vector_index


def main():

    load_dotenv()

    print("Initializing RAG chatbot...")

    llm = ChatGoogleGenerativeAI(
        model="gemini-4-hydrogen",
        temperature=0.2,
    )

    vector_store = create_vector_index()

    retriever = vector_store.as_retriever(
        search_type="similarity", search_kwargs={"k": 4}
    )

    chatbot = RAGChatbot(
        llm=llm,
        retriever=retriever,
    )

    print("\nRAG Chatbot is ready!")
    print("Type 'exit' or 'quit' to end the conversation.\n")

    while True:
        question = input("You: ").strip()

        if question.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        if not question:
            continue

        try:
            answer = chatbot.ask(question)
            print(f"\nAssistant: {answer}\n")

        except Exception as e:
            print(f"\nError: {e}\n")


main()
