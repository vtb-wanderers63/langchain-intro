from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langchain.chat_models import init_chat_model

load_dotenv()

model = init_chat_model(
    model="gpt-5-nano",
    temperature=1.0
)

agent = create_agent(model=model, checkpointer=InMemorySaver())

agent = create_agent(model=model, checkpointer=InMemorySaver())

lerato_message = HumanMessage(
    content="Hi, I’m Lerato! I matriculated in 2013, and I’m now in my second year of studying Computer Science at the University of Botlokwa. I’m really enjoying it!")
lerato_follow_up_message_1 = HumanMessage(
    content="In which year did Lerato matriculate, and what year of university is she currently in?")
lerato_follow_up_message_2 = HumanMessage(
    content="What is Lerato studying, and which university does she attend?")
lerato_config = {"configurable": {"thread_id": "lerato-thread-1"}}

tshepo_message = HumanMessage(content="Hey, I’m Tshepo! I’m a first-year medical student at the University of Soutpansberg. So far, I haven’t enjoyed studying medicine, and I’d like to switch to AI engineering. I’m still looking for a university where I can pursue it, and I think Machaka University of Technology could be a good fit.")
tshepo_follow_up_message_1 = HumanMessage(
    content="Which university does Tshepo currently attend, and which university is he considering moving to?")
tshepo_follow_up_message_2 = HumanMessage(
    content="What is Tshepo studying in his first year, and what field would he like to switch to?")
tshepo_config = {"configurable": {"thread_id": "tshepo-thread-1"}}


lerato_init_response = agent.invoke(
    {"messages": [lerato_message]},
    lerato_config,
)

tshepo_init_response = agent.invoke(
    {"messages": [tshepo_message]},
    tshepo_config,
)

lerato_follow_1_response = agent.invoke(
    {"messages": [lerato_follow_up_message_1]},
    lerato_config,
)

tshepo_follow_1_response = agent.invoke(
    {"messages": [tshepo_follow_up_message_1]},
    tshepo_config,
)

lerato_follow_2_response = agent.invoke(
    {"messages": [lerato_follow_up_message_2]},
    lerato_config,
)

tshepo_follow_2_response = agent.invoke(
    {"messages": [tshepo_follow_up_message_2]},
    tshepo_config,
)


print("Tshepo's message: ", tshepo_message.content)
final_message = tshepo_init_response["messages"][-1]
print("Agent reply: ", final_message.content)
print('####')

print("Tshepo's message: ", tshepo_follow_up_message_1.content)
final_message = tshepo_follow_1_response["messages"][-1]
print("Agent reply: ", final_message.content)
print('####')

print("Tshepo's message: ", tshepo_follow_up_message_2)
final_message = tshepo_follow_2_response["messages"][-1]
print("Agent reply: ", final_message.content)
print('####')

print('=========#########===========#######=========')

print("Lerato's message: ", lerato_message.content)
final_message = lerato_init_response["messages"][-1]
print("Agent reply: ", final_message.content)
print('####')

print("Lerato's message: ", lerato_follow_up_message_1)
final_message = lerato_follow_1_response["messages"][-1]
print("Agent reply: ", final_message.content)
print('####')

print("Lerato's message: ", lerato_follow_up_message_2)
final_message = lerato_follow_2_response["messages"][-1]
print("Agent reply: ", final_message.content)
print('####')
