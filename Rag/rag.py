from groq import Groq
from question_vector import get_answer
import os

# Groq API Key
client = Groq(
    api_key=os.environ.get("GROQ_API_KEY")
)

def chat_rag():

    if not os.environ.get("GROQ_API_KEY"):
        raise RuntimeError("Set GROQ_API_KEY before running rag.py")

    print("RAG Chat Started!")

    while True:

        query = input("\nAsk Question: ")

        if query.lower() in ["quit", "exit", "bye"]:
            break

        # Retrieve Context
        context = get_answer(query)

        prompt = f"""
You are a helpful AI assistant.

Answer ONLY from the provided context.

Context:
{context}

Question:
{query}
"""
        # Groq LLM Call
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0
        )

        answer = response.choices[0].message.content

        print("\nAnswer:\n")
        print(answer)

if __name__ == "__main__":
    chat_rag()
