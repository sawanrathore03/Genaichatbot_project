
import os

from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage


# --------------------------------
# 1. Load API Key
# --------------------------------

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError(
        "GOOGLE_API_KEY not found. Check your .env file."
    )


MODEL_LIST = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.5-flash",
]




models = []

for model_name in MODEL_LIST:

    try:
        model = ChatGoogleGenerativeAI(
            model=model_name,
            api_key=api_key,
            max_retries=1,
            timeout=30
        )

        models.append((model_name, model))

    except Exception as e:
        print(f"Could not initialize {model_name}: {e}")


if not models:
    raise RuntimeError("No Gemini models could be initialized.")


# --------------------------------
# 4. Create Prompt Template
# --------------------------------

prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
        You are a helpful AI assistant.

        Answer questions clearly and accurately.
        Explain technical concepts in simple language.
        Maintain conversation context.
        If you do not know something, say so honestly.
        """
    ),

    MessagesPlaceholder(variable_name="chat_history"),

    ("human", "{question}")

])




chat_history = []



active_model = None
active_model_name = None


def get_response(question):

    global active_model, active_model_name

    # Try the current working model first
    ordered_models = []

    if active_model:
        ordered_models.append(
            (active_model_name, active_model)
        )

    # Add remaining fallback models
    ordered_models.extend([
        (name, model)
        for name, model in models
        if name != active_model_name
    ])

    for model_name, model in ordered_models:

        try:

            chain = prompt | model

            response = chain.invoke({
                "question": question,
                "chat_history": chat_history
            })

            # Remember the working model
            active_model = model
            active_model_name = model_name

            return response

        except Exception as e:

            print(
                f"\n[Warning] {model_name} failed."
            )

            print(f"Reason: {str(e)[:250]}")

            print("Trying another available model...\n")

    raise RuntimeError(
        "All Gemini models failed. "
        "Check API key, quota, internet connection "
        "and model availability."
    )


# --------------------------------
# 7. Test Models at Startup
# --------------------------------

def initialize_chatbot():

    global active_model, active_model_name

    print("\nChecking available Gemini models...")

    for model_name, model in models:

        try:

            test_response = model.invoke(
                "Reply with exactly: READY"
            )

            if test_response:

                active_model = model
                active_model_name = model_name

                print(
                    f"\nConnected successfully!"
                    f"\nActive model: {active_model_name}"
                )

                return True

        except Exception as e:

            print(f"{model_name} unavailable: {str(e)[:200]}")

    print("\nCould not connect to any configured model.")

    return False


# --------------------------------
# 8. Terminal Chatbot
# --------------------------------

def chatbot():

    print("\n===================================")
    print("       GEMINI AI CHATBOT")
    print("===================================")

    if not initialize_chatbot():
        print("Please check your API key and model access.")
        return

    print("\nType 'exit' to quit.")
    print("Type 'clear' to clear chat history.")
    print("Type 'model' to see active model.\n")

    while True:

        try:

            user_input = input("You: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ["exit", "quit"]:

                print("\nBot: Goodbye!")
                break

            if user_input.lower() == "clear":

                chat_history.clear()

                print("\nBot: Chat history cleared.\n")
                continue

            if user_input.lower() == "model":

                print(
                    f"\nActive model: {active_model_name}\n"
                )
                continue

            response = get_response(user_input)

            answer = response.content

            # Display response
            if isinstance(answer, str):

                print(f"\nBot: {answer}\n")

            else:

                print("\nBot:")

                for block in answer:

                    if isinstance(block, dict):
                        if block.get("type") == "text":
                            print(block.get("text", ""))

                print()

            # Save conversation history
            chat_history.append(
                HumanMessage(content=user_input)
            )

            chat_history.append(
                AIMessage(content=answer)
            )

        except KeyboardInterrupt:

            print("\n\nBot: Chatbot stopped.")
            break

        except Exception as e:

            print(f"\nChatbot Error: {e}\n")


# --------------------------------
# 9. Run Application
# --------------------------------

if __name__ == "__main__":
    chatbot()
