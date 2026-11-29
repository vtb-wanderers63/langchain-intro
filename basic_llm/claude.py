from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

model = init_chat_model(
    model="claude-sonnet-4-6",
    temperature=1.0
)

response = model.invoke(
    "What's the capital of South Africa, and what's it's radiius?")

print('LLM Response:')
print(response.content)

print('LLM Response Metadata:')
print(response.response_metadata)
