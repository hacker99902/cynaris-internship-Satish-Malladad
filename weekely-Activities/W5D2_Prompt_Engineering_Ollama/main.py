"""W5D2: Prompt Engineering with Ollama."""

from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

def main():
    model = ChatOllama(model="llama3.2:3b", temperature=0.2)

    system_prompt = (
        "You are a helpful AI/ML tutor. "
        "Explain concepts in simple language with examples."
    )

    history = [SystemMessage(content=system_prompt)]

    print("\n=== W5D2: Prompt Engineering Assistant ===")
    print("Ask your questions. Type 'exit' to quit.\n")

    while True:
        question = input("You: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("Assistant: Goodbye!")
            break

        if not question:
            continue

        history.append(HumanMessage(content=question))

        try:
            response = model.invoke(history)
            print("\nAssistant:", response.content, "\n")
            history.append(AIMessage(content=response.content))

        except Exception as error:
            print("Error:", error)
            history.pop()

if __name__ == "__main__":
    main()