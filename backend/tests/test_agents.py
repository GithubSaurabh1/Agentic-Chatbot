"""
Interactive chat test for the full LangGraph chatbot.

Run:
    python -m tests.test_chat_loop
"""

from app.agents import run_chatbot_sync
import uuid


def main():
    print("=" * 70)
    print("🤖 AGENTIC CHATBOT — INTERACTIVE MODE")
    print("Type 'exit' or 'quit' to stop")
    print("=" * 70)

    # One thread ID = one conversation
    thread_id = f"test-thread-{uuid.uuid4().hex[:8]}"

    chat_history = []

    while True:
        user_input = input("\n🧑 You: ").strip()

        if user_input.lower() in {"exit", "quit"}:
            print("\n👋 Exiting chat. Goodbye!")
            break

        # Run chatbot
        result = run_chatbot_sync(
            user_message=user_input,
            thread_id=thread_id,
            chat_history=chat_history,
        )

        assistant_reply = result["response"]

        print(f"\n🤖 Assistant: {assistant_reply}")

        # Persist history
        chat_history.append({"role": "user", "content": user_input})
        chat_history.append({"role": "assistant", "content": assistant_reply})

        # Optional debug info
        print("\n--- DEBUG ---")
        print("Intent:", result.get("intent"))
        print("Plan:", result.get("metadata", {}).get("plan"))
        print("---------------")


if __name__ == "__main__":
    main()
