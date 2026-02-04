"""
REAL-TIME CHATBOT TEST (CLI)

Purpose:
- End-to-end test of LangGraph agent
- Tests planner, tools, RAG, retries, grounding
- Uses the SAME runner as the API

Run:
    python backend/tests/test_realtime_chatbot.py
"""

import uuid
import time
from pprint import pprint

from app.agents.runner import run_chatbot
from app.database import get_conversation_messages, save_message, create_conversation


import asyncio

def print_header():
    print("\n" + "=" * 80)
    print("LANGGRAPH REAL-TIME CHATBOT TEST")
    print("=" * 80)
    print("Type 'exit' to quit\n")


def print_agent_output(result: dict, duration: float):
    print("\nAgent Intent:", result.get("intent"))
    print("\nPlan:")
    for i, step in enumerate(result.get("plan", []), 1):
        print(f"  {i}. {step.get('tool')} -> {step.get('args')}")

    print("\nTool Metrics:")
    for metric in result.get("tool_metrics", []):
        status = "OK" if metric["success"] else "FAIL"
        print(
            f"  - {metric['tool']:15} "
            f"{metric['duration_ms']:7} ms "
            f"{status}"
        )

    print("\nAssistant:")
    print(result["final_response"])

    print(f"\nTotal time: {duration:.2f}s")
    print("-" * 80)


async def main():
    # Create thread in DB to satisfy FK constraints
    thread_id = create_conversation(title="CLI Test Chat")
    print_header()
    print(f"Thread ID: {thread_id}")

    while True:
        user_input = input("\nYou: ").strip()
        if not user_input:
            continue

        if user_input.lower() in {"exit", "quit"}:
            print("\nExiting chatbot test.")
            break

        # Load conversation history (same as API)
        messages = get_conversation_messages(thread_id)
        chat_history = [
            {"role": m["role"], "content": m["content"]}
            for m in messages
        ]

        # Save user message (DB parity with API)
        save_message(
            conversation_id=thread_id,
            role="user",
            content=user_input,
        )

        print("\nRunning agent...\n")

        start = time.time()

        # REAL AGENT EXECUTION
        result = await run_chatbot(
            user_message=user_input,
            thread_id=thread_id,
            chat_history=chat_history,
        )

        duration = time.time() - start

        # Save assistant message (DB parity)
        save_message(
            conversation_id=thread_id,
            role="assistant",
            content=result["final_response"],
            metadata={
                "intent": result.get("intent"),
                "plan": result.get("plan"),
                "tool_metrics": result.get("tool_metrics"),
                "execution_time": round(duration, 2),
            },
        )

        print_agent_output(result, duration)


if __name__ == "__main__":
    asyncio.run(main())
