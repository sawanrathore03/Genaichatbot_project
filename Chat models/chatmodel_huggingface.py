
from langchain_ollama import ChatOllama

# Initialize the local LLM
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0.7
)

# Invoke the model
result = llm.invoke("Hello, how are you?")

# Print response
print(result.content)
