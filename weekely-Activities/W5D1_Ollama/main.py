
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

SYSTEM_PROMPT = (
    "You are a helpful AI assistant. Answer clearly and simply. "
    "If you are unsure, say so instead of inventing information."
)

def main():
    model = ChatOllama(
        model="llama3.2:3b",
        temperature=0.2
    )

    # Keep conversation history
    history = [SystemMessage(content=SYSTEM_PROMPT)]

    print("\n===================================")
    print("       LOCAL AI ASSISTANT")
    print("===================================")
    print("Model: llama3.2:3b")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("You: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("\nAssistant: Goodbye!")
            break

        if not question:
            continue

        history.append(HumanMessage(content=question))

        try:
            response = model.invoke(history)

            print("\nAssistant:", response.content, "\n")

            history.append(AIMessage(content=response.content))

        except Exception as error:
            print("\nError:", error)
            print("Check whether Ollama is running.\n")
            history.pop()


if __name__ == "__main__":
    main()
