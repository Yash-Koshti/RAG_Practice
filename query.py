from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI

from src.rag_practice import create_vector_index

load_dotenv()

vector_store = create_vector_index()
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})


def basic_query():

    documents = retriever.invoke("What is malaria?")

    for doc in documents:
        print(doc.page_content)

    print(f"Documents found {len(documents)}")


def basic_conversation():
    # 1. Initialize the LLM
    llm = ChatGoogleGenerativeAI(model="gemini-4-hydrogen")

    # 2. Define the prompt
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
            You are a helpful assistant.
            Answer questions using the provided context.

            Context:
            {context}
        """,
            ),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}"),
        ]
    )

    # 3. Maintain conversation history
    chat_history = []

    while True:
        question = input("You: ")

        if question.lower() == "exit":
            break

        # 4. Retrieve relevant documents from Pinecone
        documents = retriever.invoke(question)

        context = "\n\n".join(doc.page_content for doc in documents)

        # 5. Prepare the prompt with context and history
        messages = prompt.format_messages(
            context=context, chat_history=chat_history, question=question
        )

        # 6. Get the answer from the LLM
        response = llm.invoke(messages)

        print("Bot:", response.content[0]["text"])

        # 7. Update conversation history
        chat_history.append(HumanMessage(content=question))
        chat_history.append(AIMessage(content=response.content))


# basic_query()
basic_conversation()
