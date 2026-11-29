from langchain.messages import HumanMessage
from langchain.agents import create_agent
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

model = init_chat_model(
    model="gpt-5-nano",
    temperature=1.0
)


agent = create_agent(model=model)

response = agent.invoke(
    {"messages": [HumanMessage(
        content="What's the capital of South Africa, and what's its area?")]}
)

final_message = response["messages"][-1]

print('Agent Response:')
print(final_message.content)

print('Agent Response Metadata:')
print(final_message.response_metadata)

print('Agent Response Usage Metadata:')
print(final_message.usage_metadata)
