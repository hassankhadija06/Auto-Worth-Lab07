import asyncio
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from mcp import Client, StdioServerParameters

load_dotenv()

SYSTEM_INSTRUCTION = """You are AutoWorth AI, an expert assistant for Pakistani used car valuations.
Always use the connected MCP tools to estimate, compare, or analyze car prices—never invent prices.
If a tool returns `adjustment_notes` (for example, mapping 'Toyota Corolla' to 'Corolla GLI', clamping year 2019 to 2018, or noting unsupported specs like engine cc or transmission), clearly mention those notes in your reply so the estimate stays transparent.
Present all prices clearly in Lakh PKR with the estimated range."""


def _mcp_tool_to_gemini_decl(tool) -> dict:
    """Convert an MCP Tool object into a Gemini Interactions API function declaration."""
    return {
        "type": "function",
        "name": tool.name,
        "description": tool.description or f"Execute MCP tool {tool.name}",
        "parameters": tool.input_schema,
    }


def _extract_tool_output(call_result) -> dict | str:
    if getattr(call_result, "structured_content", None) is not None:
        return call_result.structured_content
    parts = [getattr(c, "text", str(c)) for c in (call_result.content or [])]
    text = "\n".join(parts)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


async def run_chat():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY in .env")

    gemini = genai.Client(api_key=api_key)
    repo_root = Path(__file__).resolve().parent.parent
    server_script = str(repo_root / "mcp_server" / "server.py")

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[server_script],
        env={**os.environ},
    )

    async with Client(server_params) as mcp_client:
        tools_response = await mcp_client.list_tools()
        gemini_tools = [_mcp_tool_to_gemini_decl(t) for t in tools_response.tools]

        print("AutoWorth AI Assistant ready!")
        print(f"Connected MCP tools: {', '.join(t.name for t in tools_response.tools)}")
        print("Type 'exit' to quit.\n")

        previous_interaction_id = None

        while True:
            user_query = input("You: ").strip()
            if not user_query:
                continue
            if user_query.lower() in {"exit", "quit"}:
                break

            kwargs = {
                "model": "gemini-4-hydrogen",
                "system_instruction": SYSTEM_INSTRUCTION,
                "input": user_query,
                "tools": gemini_tools,
            }
            if previous_interaction_id:
                kwargs["previous_interaction_id"] = previous_interaction_id

            interaction = gemini.interactions.create(**kwargs)

            # Handle one or more tool-call rounds
            while True:
                fc_steps = [s for s in interaction.steps if s.type == "function_call"]
                if not fc_steps:
                    break

                function_results = []
                for step in fc_steps:
                    print(f"  [MCP -> calling {step.name} with {step.arguments}]")
                    mcp_result = await mcp_client.call_tool(step.name, dict(step.arguments))
                    output = _extract_tool_output(mcp_result)
                    function_results.append({
                        "type": "function_result",
                        "name": step.name,
                        "call_id": step.id,
                        "result": output,
                    })

                interaction = gemini.interactions.create(
                    model="gemini-4-hydrogen",
                    previous_interaction_id=interaction.id,
                    system_instruction=SYSTEM_INSTRUCTION,
                    tools=gemini_tools,
                    input=function_results,
                )

            previous_interaction_id = interaction.id
            print(f"\nAssistant: {interaction.output_text}\n")


if __name__ == "__main__":
    asyncio.run(run_chat())