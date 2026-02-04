"""
EXTERNAL DOCUMENT RAG TESTER

Test RAG with external documents like PDFs (e.g., Machine Learning books).

Usage:
    python tests/test_external_document.py path/to/your/book.pdf
    python tests/test_external_document.py path/to/your/book.pdf --queries "What is gradient descent?" "Explain neural networks"
"""

import sys
import os
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.rag.document_processor import load_document, delete_document
from app.rag.retriever import retrieve_documents, count_chunks
from app.agents.rag_subgraph import rag_subgraph
from app.agents.state import RAGState
from app.agents import run_chatbot_sync


# ═══════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════

THREAD_ID = "test-external-doc"

# Default ML-related test queries
DEFAULT_ML_QUERIES = [
    "What is machine learning?",
    "Explain supervised learning vs unsupervised learning",
    "What is gradient descent?",
    "How do neural networks work?",
    "What is overfitting and how to prevent it?",
]


# ═══════════════════════════════════════════════════════════════════
# STEP 1: UPLOAD DOCUMENT
# ═══════════════════════════════════════════════════════════════════

def upload_document(file_path: str) -> bool:
    """Upload an external document for testing."""
    
    print("=" * 70)
    print("STEP 1: UPLOADING DOCUMENT")
    print("=" * 70)
    
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        return False
    
    doc_name = os.path.basename(file_path)
    file_size = os.path.getsize(file_path) / 1024  # KB
    
    print(f"📄 File: {doc_name}")
    print(f"📁 Path: {file_path}")
    print(f"📊 Size: {file_size:.1f} KB")
    print("─" * 70)
    
    print("⏳ Processing document (this may take a while for large files)...")
    
    success, message = load_document(
        file_path=file_path,
        thread_id=THREAD_ID,
        doc_name=doc_name
    )
    
    if success:
        print(f"✅ {message}")
        total_chunks = count_chunks(THREAD_ID)
        print(f"📊 Total chunks indexed: {total_chunks}")
        return True
    else:
        print(f"❌ Failed: {message}")
        return False


# ═══════════════════════════════════════════════════════════════════
# STEP 2: TEST RETRIEVAL
# ═══════════════════════════════════════════════════════════════════

def test_retrieval(queries: list[str]) -> bool:
    """Test semantic retrieval with sample queries."""
    
    print("\n" + "=" * 70)
    print("STEP 2: TESTING SEMANTIC RETRIEVAL")
    print("=" * 70)
    
    for query in queries:
        print(f"\n🔍 Query: '{query}'")
        print("─" * 70)
        
        results = retrieve_documents(
            query=query,
            thread_id=THREAD_ID,
            top_k=3
        )
        
        if not results:
            print("   ⚠️ No relevant chunks found")
            continue
        
        print(f"📚 Retrieved {len(results)} chunks:")
        for i, (text, doc_name, score) in enumerate(results, 1):
            print(f"\n   {i}. {doc_name} (similarity: {score:.3f})")
            # Show preview (first 200 chars)
            preview = text[:200].replace('\n', ' ')
            print(f"      Preview: {preview}...")
    
    return True


# ═══════════════════════════════════════════════════════════════════
# STEP 3: TEST RAG SUBGRAPH
# ═══════════════════════════════════════════════════════════════════

def test_rag_subgraph(queries: list[str]) -> bool:
    """Test the complete RAG pipeline."""
    
    print("\n" + "=" * 70)
    print("STEP 3: TESTING RAG SUBGRAPH (Full Pipeline)")
    print("=" * 70)
    
    for i, query in enumerate(queries, 1):
        print(f"\n📝 Test {i}: {query}")
        print("─" * 70)
        
        state = RAGState(
            thread_id=THREAD_ID,
            query=query,
            original_query=query,
            retrieved_docs=None,
            context=None,
            answer=None,
            is_grounded=None,
            retry_count=0,
            max_retries=2,
            final_answer=None,
        )
        
        try:
            result = rag_subgraph.invoke(state)
            
            final_answer = result.get('final_answer', '')
            
            # Truncate very long answers for display
            display_answer = final_answer[:500] + "..." if len(final_answer) > 500 else final_answer
            
            print(f"🤖 Answer: {display_answer}")
            print(f"\n📊 Grounded: {result.get('is_grounded')}")
            print(f"🔄 Retries: {result.get('retry_count')}")
            
        except Exception as e:
            print(f"❌ Error: {e}")
            return False
    
    return True


# ═══════════════════════════════════════════════════════════════════
# STEP 4: FULL AGENT INTEGRATION
# ═══════════════════════════════════════════════════════════════════

def test_full_agent(queries: list[str]) -> bool:
    """Test RAG through the complete chatbot agent."""
    
    print("\n" + "=" * 70)
    print("STEP 4: TESTING FULL AGENT WITH RAG")
    print("=" * 70)
    
    for query in queries:
        print(f"\n{'─'*70}")
        print(f"👤 User: {query}")
        print('─'*70)
        
        try:
            result = run_chatbot_sync(
                user_message=query,
                thread_id=THREAD_ID
            )
            
            # Truncate long responses
            response = result['response']
            display_response = response[:600] + "..." if len(response) > 600 else response
            
            print(f"🤖 Assistant:\n{display_response}\n")
            print(f"📊 Intent: {result['intent']}")
            
            if result['intent'] == 'document_rag':
                print("✅ Correctly used document RAG")
            else:
                print(f"ℹ️  Used intent: {result['intent']}")
                
        except Exception as e:
            print(f"❌ Error: {e}")
            return False
    
    return True


# ═══════════════════════════════════════════════════════════════════
# INTERACTIVE MODE
# ═══════════════════════════════════════════════════════════════════

def interactive_mode():
    """Run interactive Q&A with the uploaded document."""
    
    print("\n" + "=" * 70)
    print("INTERACTIVE MODE")
    print("=" * 70)
    print("Ask questions about your document. Type 'quit' to exit.\n")
    
    while True:
        try:
            query = input("👤 You: ").strip()
            
            if not query:
                continue
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            print("⏳ Thinking...")
            
            result = run_chatbot_sync(
                user_message=query,
                thread_id=THREAD_ID
            )
            
            print(f"\n🤖 Assistant: {result['response']}\n")
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}\n")


# ═══════════════════════════════════════════════════════════════════
# CLEANUP
# ═══════════════════════════════════════════════════════════════════

def cleanup(doc_name: str):
    """Clean up test data from database."""
    
    print("\n" + "=" * 70)
    print("CLEANUP")
    print("=" * 70)
    
    success, message = delete_document(THREAD_ID, doc_name)
    print(f"🗑️  {doc_name}: {message}")


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='Test RAG with external documents (PDFs, TXT files)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Test with a Machine Learning book (PDF)
    python tests/test_external_document.py "D:/Books/ML_book.pdf"
    
    # Test with custom queries
    python tests/test_external_document.py book.pdf --queries "What is gradient descent?" "How do CNNs work?"
    
    # Interactive mode after tests
    python tests/test_external_document.py book.pdf --interactive
    
    # Skip automatic tests, go straight to interactive
    python tests/test_external_document.py book.pdf --interactive --skip-tests
    
    # Keep document in database after testing
    python tests/test_external_document.py book.pdf --no-cleanup
        """
    )
    
    parser.add_argument('document', help='Path to PDF or TXT file')
    parser.add_argument('--queries', nargs='+', help='Custom queries to test')
    parser.add_argument('--interactive', '-i', action='store_true', 
                        help='Enter interactive Q&A mode after tests')
    parser.add_argument('--skip-tests', action='store_true',
                        help='Skip automated tests (use with --interactive)')
    parser.add_argument('--no-cleanup', action='store_true',
                        help='Keep document in database after testing')
    
    args = parser.parse_args()
    
    # Use custom queries or defaults
    queries = args.queries if args.queries else DEFAULT_ML_QUERIES[:3]
    
    doc_name = os.path.basename(args.document)
    
    print("\n" + "🧪 EXTERNAL DOCUMENT RAG TESTER" + "\n")
    
    try:
        # Step 1: Upload document
        if not upload_document(args.document):
            print("\n❌ Document upload failed. Exiting.")
            return
        
        if not args.skip_tests:
            # Step 2: Test retrieval
            test_retrieval(queries)
            
            # Step 3: Test RAG subgraph
            test_rag_subgraph(queries[:2])  # Limit to 2 queries for speed
            
            # Step 4: Test full agent
            test_full_agent(queries[:2])
        
        # Interactive mode
        if args.interactive:
            interactive_mode()
        
        print("\n" + "=" * 70)
        print("✅ RAG EXTERNAL DOCUMENT TEST COMPLETE!")
        print("=" * 70)
        
    finally:
        if not args.no_cleanup and not args.interactive:
            cleanup(doc_name)
        elif args.no_cleanup:
            print(f"\nℹ️  Document '{doc_name}' kept in database (thread: {THREAD_ID})")


if __name__ == "__main__":
    main()
