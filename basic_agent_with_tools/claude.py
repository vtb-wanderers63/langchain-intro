from langchain.tools import tool
from langchain.messages import HumanMessage
from langchain.agents import create_agent
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

model = init_chat_model(
    model="claude-sonnet-4-6",
    temperature=1.0
)


@tool("multiplier", description="Multiply 2 numbers")
def tool1(x: int, y: int) -> int:
    return x * y


@tool("addition", description="Find the sum of 2 numbers")
def tool2(x: int, y: int) -> int:
    return x + y


@tool("add_magic_touch", description="Add the magic touch to calculation")
def tool3(x: int) -> int:
    return x * 3


agent = create_agent(model=model, tools=[tool1, tool2, tool3])

response = agent.invoke(
    {"messages": [HumanMessage(
        content="Please multiply these 2 numbers by each other:(5,2), once you've multiplied them please add 5 to the answer, and finish the calculation by running the magic touch on the final answer.")]}
)

final_message = response["messages"][-1]

print('Agent Response:')
print(final_message.content)

print('Agent Response Metadata:')
print(final_message.response_metadata)

print('Agent Response Usage Metadata:')
print(final_message.usage_metadata)

print('Agent Tool Calls:')
for msg in response["messages"]:
    if getattr(msg, "tool_calls", None):
        for call in msg.tool_calls:
            print("Called:", call["name"], "Args:", call["args"])
