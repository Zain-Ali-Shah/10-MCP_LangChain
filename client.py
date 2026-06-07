from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import asyncio

load_dotenv()

async def main():
    client = MultiServerMCPClient(
        {
            "math": {
                "command": "python",
                "args": ["math_server.py"],
                "transport": "stdio"
            },
            "weather": {
                "url": "http://localhost:8000/mcp",
                "transport": "streamable-http"
            }
        }
    )
    
    tools = await client.get_tools()
    model = ChatGroq(model="qwen/qwen3-32b")
    agent = create_agent(model=model, tools=tools)
    
    math_response = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "What is (3 + 5) * 12?"}]}
    )
    
    print("Math Response:", math_response["messages"][-1].content)
    
    weather_response = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "What is the current weather in Bhatti Gujar?"}]}
    )
    
    print("Weather Response:", weather_response["messages"][-1].content)
    
asyncio.run(main())
