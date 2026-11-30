from langchain.messages import HumanMessage
from langchain.agents import create_agent
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
import base64
from pathlib import Path

load_dotenv()

model = init_chat_model(
    model="claude-sonnet-4-6",
    temperature=1.0
)

agent = create_agent(model=model)


def image_to_base64(file_path):
    with open(file_path, "rb") as image_file:
        encoded_bytes = base64.b64encode(image_file.read())
        return encoded_bytes.decode("utf-8")


script_folder = Path(__file__).resolve().parent

image_path = script_folder.joinpath(
    "supporting_content",
    "Ghost_Elephants_film_poster.jpg",
)


img_b64 = image_to_base64(image_path)

multimodal_question = HumanMessage(content=[
    {"type": "text", "text": "Can you please analyse this picture, and let me know what it's communicating."},
    {"type": "image", "base64": img_b64, "mime_type": "image/jpeg"}
])

response = agent.invoke(
    {"messages": [multimodal_question]}
)

final_message = response["messages"][-1]

print('Agent Response:')
print(final_message.content)

print('Agent Response Metadata:')
print(final_message.response_metadata)

print('Agent Response Usage Metadata:')
print(final_message.usage_metadata)
