import os
import re
import requests
from dotenv import load_dotenv
from agents import Agent, Runner,AsyncOpenAI, OpenAIChatCompletionsModel
from agents.run import RunConfig

load_dotenv()
gemini_api_key = os.getenv("GEMINI_API_KEY")
if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY is not set in the environment variables!.")

# Initialize the Gemini API As OpenAI- compatible client
external_client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai",
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=external_client
)

# Run configuration
config = RunConfig(
    model=model,
    model_provider=external_client,
    tracing_disabled=True

)

#Product API serch Logic
def search_products(keyword: str) -> str:
    try:
        url = "https://hackathon-apis.vercel.app/api/products"
        response = requests.get(url)
        products = response.json()
        word = re.findall(r'\b\w+\b', keyword.lower())
        stopwords = {"the", "a", "an", "and", "or", "is", "are", "to", "of", "in", "for", "on", "with","under","above","with"}
        filtered_words = [w for w in word if w not in stopwords]

        filtered = []
        for p in products:
            title = p.get("title", "").lower()
            price = p.get("price",  None)
            if not title or not price:
                continue
            if all(word in title for word in filtered_words):
                filtered.append(f" -{p['title']} - Price: {p['price']}")
        if filtered:
            return "\n".join(filtered[:5])
        else:
            return "No products found."
    except Exception as e:
        return f"API Error: {str(e)}"
    
    #CLI Entry Point
def main():
    print("Welcome to the Shopping Agent!")
    user_question = input("What products are you looking for? ")
    agent = Agent(
        name="Shopping Agent",
        instructions="An agent that helps you find products online.",
        model=model,
    )

    result = Runner.run_sync(agent, user_question)
    result = result.final_output

    # API matching results
    product_results = search_products(user_question)
    print("\nAgent Answer:\n", result)
    print("\nHere are some products that match your query:")
    print(product_results)

# Entry point should not be indented
if __name__ == "__main__":
    main()
