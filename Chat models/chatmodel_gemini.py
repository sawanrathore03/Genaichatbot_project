
import os
from dotenv import load_dotenv
from google import genai
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

API_KEY = os.getenv("GOOGLE_API_KEY")

if not API_KEY:
    raise ValueError("GOOGLE_API_KEY is missing in .env file")


def get_available_models():
    """Fetch Gemini models that support content generation."""

    client = genai.Client(api_key=API_KEY)

    print("\nFetching available Gemini models...\n")

    available_models = []

    try:
        for item in client.models.list():

            name = item.name or ""
            supported_actions = item.supported_actions or []

            # Only select Gemini models supporting generateContent
            if (
                "gemini" in name.lower()
                and "generateContent" in supported_actions
            ):
                model_name = name.replace("models/", "")

                available_models.append(model_name)
                print(f"[AVAILABLE] {model_name}")

    except Exception as e:
        print(f"Could not fetch models: {e}")
        raise

    if not available_models:
        raise RuntimeError(
            "No Gemini models supporting generateContent were found."
        )

    return available_models


def select_working_model(models):
    """Test available models and return the first working LangChain model."""

    # Prefer Flash models for general chat applications
    models.sort(
        key=lambda name: (
            "flash" not in name.lower(),
            "lite" in name.lower(),
            name
        )
    )

    for model_name in models:

        print(f"\nTesting model: {model_name}")

        try:
            llm = ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=API_KEY,
                temperature=0.7,
                max_retries=0,
                timeout=30,
            )

            # Test actual generation, not just model visibility
            response = llm.invoke("Reply with exactly: Model working")

            if response and response.content:
                print(f"\n[SUCCESS] Selected model: {model_name}")
                return llm

        except Exception as e:
            print(f"[FAILED] {model_name}: {e}")

    raise RuntimeError(
        "No available Gemini model passed the generation test. "
        "Check API quota, billing and model access."
    )


if __name__ == "__main__":

    models = get_available_models()

    print(f"\nTotal compatible models found: {len(models)}")

    model = select_working_model(models)

    print("\n--- Chat Started ---")

    while True:

        user_input = input("\nYou: ").strip()

        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        if not user_input:
            continue

        try:
            result = model.invoke(user_input)
            print("\nGemini:", result.content)

        except Exception as e:
            print("\nGeneration error:", e)



            response = model.invoke(user_input)

if isinstance(response.content, list):
    print("\nGemini:", "".join(
        block["text"]
        for block in response.content
        if block.get("type") == "text"
    ))
else:
    print("\nGemini:", response.content)
