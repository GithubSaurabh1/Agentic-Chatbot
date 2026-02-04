"""Quick test for sick leave query."""

from app.agents import run_chatbot_sync
from app.rag.document_processor import load_document
from app.rag.retriever import delete_thread_chunks
import tempfile
import os

thread_id = 'test-sick-leave'

test_doc = '''COMPANY POLICY
Leave Policy:
Employees receive 20 days of paid vacation annually.
Sick leave is 10 days per year.
Parental leave is 12 weeks fully paid.
'''

# Clean up first
print("Cleaning up...")
try:
    deleted = delete_thread_chunks(thread_id)
    print(f"Deleted {deleted} chunks")
except Exception as e:
    print(f"Cleanup skipped: {e}")

# Create temp file
with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
    f.write(test_doc)
    temp_path = f.name

# Index it
print(f"Indexing document...")
success, message = load_document(file_path=temp_path, thread_id=thread_id)
print(f"Result: {message}")
os.unlink(temp_path)

# Now test the RAG
print("\n" + "="*60)
print("Testing: How many days of sick leave do employees get?")
print("="*60 + "\n")

result = run_chatbot_sync(
    user_message='How many days of sick leave do employees get?',
    thread_id=thread_id
)

print("\n" + "="*60)
print("FINAL ANSWER:")
print("="*60)
print(result["response"])
print(f"\nIntent: {result['intent']}")

# Check if answer is correct
if "10" in result["response"] and "sick" in result["response"].lower():
    print("\n✅ PASS: Correctly identified 10 days sick leave")
else:
    print("\n❌ FAIL: Did not find '10 days' in response")
