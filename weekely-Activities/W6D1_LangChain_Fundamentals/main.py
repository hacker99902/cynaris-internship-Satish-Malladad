
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
from langchain_classic.memory import ConversationBufferMemory


MODEL_NAME = "llama3.2:3b"


# 1. LangChain Prompt and Chain
def run_chain(llm):

    prompt = PromptTemplate.from_template(
        "You are a helpful AI tutor. Answer clearly in 2-4 sentences.\n"
        "Question: {question}\n"
        "Answer:"
    )

    chain = prompt | llm | StrOutputParser()

    questions = [
        "What is Artificial Intelligence?",
        "What is Machine Learning?"
    ]

    print("\n=== LangChain: Prompt -> Ollama -> OutputParser ===")

    for number, question in enumerate(questions, 1):
        answer = chain.invoke({"question": question})

        print(f"\nQuestion {number}: {question}")
        print(f"Answer: {answer}")


# 2. Conversation Memory
def run_memory(llm):

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        input_key="question",
        output_key="answer",
        return_messages=False
    )

    prompt = PromptTemplate.from_template(
        "You are a friendly assistant. Use the conversation history when useful.\n"
        "Conversation history:\n{chat_history}\n\n"
        "User: {question}\n"
        "Assistant:"
    )

    chain = prompt | llm | StrOutputParser()

    questions = [
        "My name is Satish.",
        "I am learning LangChain.",
        "What is my name?"
    ]

    print("\n=== ConversationBufferMemory: 5 turns ===")

    for number, question in enumerate(questions, 1):

        history = memory.load_memory_variables({})

        answer = chain.invoke({
            "chat_history": history["chat_history"],
            "question": question
        })

        memory.save_context(
            {"question": question},
            {"answer": answer}
        )

        print(f"\nTurn {number}")
        print(f"You: {question}")
        print(f"Assistant: {answer}")

    print("\n=== Saved Conversation History ===")
    print(memory.load_memory_variables({})["chat_history"])


# Main Function
def main():

    print("========================================")
    print(" W6D1: LangChain Fundamentals")
    print("========================================")

    print(f"Chat Model: {MODEL_NAME}")

    llm = ChatOllama(
        model=MODEL_NAME,
        temperature=0.2
    )

    while True:

        print("\nChoose a task:")
        print("1. PromptTemplate and Chain")
        print("2. ConversationBufferMemory")
        print("3. Run Both Tasks")
        print("0. Exit")

        choice = input("\nEnter choice: ").strip()

        if choice == "1":
            run_chain(llm)

        elif choice == "2":
            run_memory(llm)

        elif choice == "3":
            run_chain(llm)
            run_memory(llm)

        elif choice == "0":
            print("Goodbye!")
            break

        else:
            print("Invalid choice. Try again.")


if __name__ == "__main__":
    main()
