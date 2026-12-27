
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_classic.memory import ConversationBufferMemory


MODEL_NAME = "llama3.2:3b"


def main():

    print("===================================")
    print(" W6D2: Conversational AI Chatbot")
    print("===================================")
    print("Type 'exit' to stop the conversation.\n")

    # Connect to Ollama
    llm = ChatOllama(
        model=MODEL_NAME,
        temperature=0.2
    )

    # Create conversation memory
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        input_key="question",
        output_key="answer"
    )

    # Create prompt
    prompt = PromptTemplate.from_template(
        """You are a helpful AI assistant.

Use the conversation history to remember information
shared by the user and answer follow-up questions.

Conversation History:
{chat_history}

User: {question}

Assistant:"""
    )

    # Create LangChain chain
    chain = prompt | llm | StrOutputParser()

    # Interactive conversation
    while True:

        question = input("\nYou: ")

        if question.lower() == "exit":
            print("Chat ended.")
            break

        # Get previous conversation
        history = memory.load_memory_variables({})

        # Generate response
        answer = chain.invoke({
            "chat_history": history["chat_history"],
            "question": question
        })

        print("\nAI:", answer)

        # Save conversation
        memory.save_context(
            {"question": question},
            {"answer": answer}
        )


if __name__ == "__main__":
    main()
