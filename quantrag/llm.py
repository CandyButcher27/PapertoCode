import os

from langchain.chat_models import init_chat_model


def chat():
    model = os.environ["QUANTRAG_MODEL"]
    if model.startswith("deepinfra:"):
        return init_chat_model(model.removeprefix("deepinfra:"), model_provider="openai", temperature=0, max_tokens=16000,
                               base_url="https://api.deepinfra.com/v1/openai", api_key=os.environ["DEEPINFRA_API_KEY"])
    return init_chat_model(model, temperature=0, max_tokens=16000)
