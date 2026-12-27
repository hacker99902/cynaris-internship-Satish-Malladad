
import ast
import operator
import re

from langchain_core.tools import tool
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama


MODEL_NAME = "llama3.2:3b"


# Safe arithmetic operations
OPERATIONS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def calculate(expression):

    tree = ast.parse(expression, mode="eval")

    def evaluate(node):

        if isinstance(node, ast.Expression):
            return evaluate(node.body)

        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value

        if isinstance(node, ast.BinOp) and type(node.op) in OPERATIONS:
            left = evaluate(node.left)
            right = evaluate(node.right)
            return OPERATIONS[type(node.op)](left, right)

        raise ValueError("Invalid mathematical expression")

    return evaluate(tree)


# Tool 1: Calculator
@tool
def calculator(expression: str) -> str:
    """Calculate a mathematical expression."""
    return str(calculate(expression))


# Tool 2: Simulated web search
@tool
def web_search(query: str) -> str:
    """Search for general information. This is a simulated search."""
    return (
        f"Demo search result for {query}: "
        "LangChain is a framework for building applications "
        "using language models. This is not live web data."
    )


def main():

    print("======================================")
    print(" W6D3: LangChain Tools and Agents")
    print("======================================")
    print("Type 'exit' to stop.\n")

    llm = ChatOllama(
        model=MODEL_NAME,
        temperature=0
    )

    # Convert natural-language maths into an expression
    math_prompt = PromptTemplate.from_template(
        """Convert the user's mathematical request into one
valid arithmetic expression.

Use only numbers and +, -, *, / operators.
Return only the expression. No explanation.

User request: {question}

Expression:"""
    )

    math_chain = math_prompt | llm | StrOutputParser()

    while True:

        question = input("\nYou: ").strip()

        if question.lower() == "exit":
            print("Goodbye!")
            break

        if not question:
            continue

        try:

            # Select calculator for mathematical requests
            if re.search(
                r"\b(add|subtract|multiply|divide|calculate|sum|plus|minus|times|product|math|arithmetic)\b|[0-9]+\s*[\+\-\*/]",
                question,
                re.IGNORECASE
            ):

                print("\nSelected tool: calculator")

                expression = math_chain.invoke({
                    "question": question
                }).strip()

                # Remove optional Markdown formatting
                expression = expression.replace("`", "").strip()

                print("Expression:", expression)

                result = calculator.invoke({
                    "expression": expression
                })

                print("AI:", result)

            # Select web search for information requests
            elif re.search(
                r"\b(search|find|look up|latest|information about|tell me about)\b",
                question,
                re.IGNORECASE
            ):

                print("\nSelected tool: web_search")

                result = web_search.invoke({
                    "query": question
                })

                print("AI:", result)

            else:

                print("\nSelected tool: None (normal chat)")

                answer = llm.invoke(question)
                print("AI:", answer.content)

        except Exception as error:
            print("\nError:", error)


if __name__ == "__main__":
    main()
