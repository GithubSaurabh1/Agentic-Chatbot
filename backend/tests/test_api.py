TEST_API_SCRIPT = '''
"""
API Testing Script

Run with: python test_api.py
Requires: FastAPI server running on localhost:8000
"""

import requests
import json

BASE_URL = "http://localhost:8000/api"


def test_chat():
    """Test chat endpoint."""
    print("\\n" + "="*70)
    print("TESTING CHAT ENDPOINT")
    print("="*70)
    
    # Test 1: Simple chat
    response = requests.post(
        f"{BASE_URL}/chat/",
        json={"message": "What is 25% of 500?"}
    )
    
    print(f"\\nStatus: {response.status_code}")
    data = response.json()
    print(f"Response: {data['response'][:200]}...")
    print(f"Intent: {data['intent']}")
    print(f"Thread ID: {data['thread_id']}")
    
    return data['thread_id']


def test_documents(thread_id):
    """Test document upload."""
    print("\\n" + "="*70)
    print("TESTING DOCUMENT ENDPOINT")
    print("="*70)
    
    # Create test file
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write("Machine learning is awesome!")
        temp_path = f.name
    
    # Upload
    with open(temp_path, 'rb') as f:
        response = requests.post(
            f"{BASE_URL}/documents/upload",
            files={"file": ("test.txt", f, "text/plain")},
            data={"thread_id": thread_id}
        )
    
    print(f"\\nStatus: {response.status_code}")
    data = response.json()
    print(f"Message: {data['message']}")
    print(f"Chunks: {data['chunks']}")
    
    # List documents
    response = requests.get(f"{BASE_URL}/documents/list/{thread_id}")
    data = response.json()
    print(f"\\nDocuments in thread: {data['total']}")


def test_threads():
    """Test thread endpoints."""
    print("\\n" + "="*70)
    print("TESTING THREAD ENDPOINTS")
    print("="*70)
    
    # List threads
    response = requests.get(f"{BASE_URL}/threads/")
    data = response.json()
    print(f"\\nTotal threads: {data['total']}")
    
    if data['threads']:
        thread = data['threads'][0]
        print(f"First thread: {thread['title']} ({thread['message_count']} messages)")


if __name__ == "__main__":
    try:
        thread_id = test_chat()
        test_documents(thread_id)
        test_threads()
        
        print("\\n" + "="*70)
        print("✅ ALL API TESTS PASSED")
        print("="*70)
    
    except Exception as e:
        print(f"\\n❌ TEST FAILED: {e}")
'''


if __name__ == "__main__":
    print("=" * 70)
    print("API & MODELS IMPLEMENTATION COMPLETE")
    print("=" * 70)
    print("\n📁 Files to create/update:\n")
    print("Models:")
    print("  ✓ app/models/chat.py")
    print("  ✓ app/models/document.py")
    print("  ✓ app/models/thread.py")
    print("\nAPI:")
    print("  ✓ app/api/chat.py")
    print("  ✓ app/api/documents.py")
    print("  ✓ app/api/threads.py")
    print("\nTest:")
    print("  ✓ test_api.py")
    print("\n" + "=" * 70)