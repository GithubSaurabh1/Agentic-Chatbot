#!/usr/bin/env python3
"""
Interactive RAG System Test

This script provides an interactive CLI to:
1. Upload and process documents (PDF/TXT)
2. Ask questions about the uploaded documents
3. Test the complete RAG pipeline with LangGraph

Features:
- Real document upload and chunking
- Semantic retrieval with pgvector
- Thread-isolated conversations
- Grounding verification
- Retry logic for better answers

Usage:
    python test_rag_interactive.py
"""

import os
import sys
import tempfile
from pathlib import Path
from typing import Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from app.config import settings
from app.database import init_database, get_db
from app.rag.document_processor import load_document, delete_document
from app.rag.retriever import retrieve_documents, count_chunks
from app.agents import run_chatbot_sync
from app.agents.state import RAGState
from app.agents.rag_subgraph import rag_subgraph

import uuid
from datetime import datetime


# ═══════════════════════════════════════════════════════════════════
# COLORS FOR TERMINAL OUTPUT
# ═══════════════════════════════════════════════════════════════════

class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'


def print_header(text: str):
    print(f"\n{Colors.HEADER}{Colors.BOLD}{'='*70}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}{text.center(70)}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}{'='*70}{Colors.ENDC}\n")


def print_success(text: str):
    print(f"{Colors.GREEN}✓ {text}{Colors.ENDC}")


def print_error(text: str):
    print(f"{Colors.RED}✗ {text}{Colors.ENDC}")


def print_info(text: str):
    print(f"{Colors.CYAN}ℹ {text}{Colors.ENDC}")


def print_warning(text: str):
    print(f"{Colors.YELLOW}⚠ {text}{Colors.ENDC}")


# ═══════════════════════════════════════════════════════════════════
# RAG TEST SESSION
# ═══════════════════════════════════════════════════════════════════

class RAGTestSession:
    """
    Interactive RAG testing session.
    """
    
    def __init__(self):
        self.thread_id = f"test-session-{uuid.uuid4()}"
        self.documents = []
        self.chat_history = []
        
    def upload_document(self, file_path: str) -> bool:
        """Upload and process a document."""
        
        if not os.path.exists(file_path):
            print_error(f"File not found: {file_path}")
            return False
        
        # Check file type
        ext = os.path.splitext(file_path)[1].lower()
        if ext not in ['.pdf', '.txt']:
            print_error(f"Unsupported file type: {ext}")
            print_info("Only PDF and TXT files are supported")
            return False
        
        # Get file name
        doc_name = os.path.basename(file_path)
        
        print_info(f"Processing document: {doc_name}")
        print_info(f"Thread ID: {self.thread_id}")
        
        # Load and process
        success, message = load_document(
            file_path=file_path,
            thread_id=self.thread_id,
            doc_name=doc_name
        )
        
        if success:
            print_success(message)
            self.documents.append(doc_name)
            
            # Show chunk count
            total_chunks = count_chunks(self.thread_id)
            print_info(f"Total chunks in thread: {total_chunks}")
            
            return True
        else:
            print_error(f"Failed to process document: {message}")
            return False
    
    def create_sample_document(self, topic: str = "machine_learning") -> Optional[str]:
        """Create a sample document for testing."""
        
        samples = {
            "machine_learning": """
Machine Learning: A Comprehensive Introduction

What is Machine Learning?
Machine learning is a subset of artificial intelligence that focuses on building systems 
that learn from data. Instead of being explicitly programmed, these systems improve their 
performance on tasks through experience.

Types of Machine Learning

1. Supervised Learning
In supervised learning, the algorithm learns from labeled training data. The system is 
provided with input-output pairs and learns to map inputs to outputs. Common applications 
include:
- Image classification
- Email spam detection
- House price prediction
- Medical diagnosis

2. Unsupervised Learning
Unsupervised learning works with unlabeled data. The algorithm tries to find patterns 
and structure in the data without predefined labels. Examples include:
- Customer segmentation
- Anomaly detection
- Data compression
- Recommendation systems

3. Reinforcement Learning
Reinforcement learning involves training agents to make sequences of decisions. The agent 
learns by interacting with an environment and receiving rewards or penalties. Applications:
- Game playing (Chess, Go)
- Robotics control
- Autonomous vehicles
- Resource optimization

Deep Learning
Deep learning is a specialized subset of machine learning that uses artificial neural 
networks with multiple layers. These deep neural networks can learn hierarchical 
representations of data. Key architectures include:
- Convolutional Neural Networks (CNNs) for image processing
- Recurrent Neural Networks (RNNs) for sequence data
- Transformers for natural language processing

Natural Language Processing
NLP enables computers to understand, interpret, and generate human language. Modern NLP 
systems use deep learning models called transformers, which power applications like:
- Machine translation
- Chatbots and virtual assistants
- Text summarization
- Sentiment analysis

Computer Vision
Computer vision allows machines to interpret and understand visual information from the 
world. Applications include:
- Object detection and recognition
- Facial recognition
- Medical image analysis
- Autonomous navigation

Challenges in Machine Learning
Despite its success, machine learning faces several challenges:
- Data quality and quantity requirements
- Model interpretability and explainability
- Bias and fairness issues
- Computational resource demands
- Overfitting and generalization

The Future
Machine learning continues to evolve rapidly. Emerging trends include:
- Few-shot and zero-shot learning
- Federated learning for privacy
- Neural architecture search
- Quantum machine learning
- Ethical AI and responsible deployment
""",
            
            "climate_change": """
Climate Change: Understanding the Global Challenge

Introduction
Climate change refers to long-term shifts in global temperatures and weather patterns. 
While climate change is a natural phenomenon, scientific evidence shows that human 
activities have accelerated these changes dramatically since the Industrial Revolution.

Causes of Climate Change

Greenhouse Gas Emissions
The primary driver of modern climate change is the increase in greenhouse gases in the 
atmosphere. Key contributors include:
- Carbon dioxide (CO2) from burning fossil fuels
- Methane from agriculture and waste
- Nitrous oxide from fertilizers
- Fluorinated gases from industrial processes

Deforestation
Forests act as carbon sinks, absorbing CO2 from the atmosphere. Widespread deforestation, 
particularly in tropical regions, reduces the planet's capacity to absorb carbon dioxide 
while releasing stored carbon back into the atmosphere.

Industrial Activities
Manufacturing, energy production, and transportation sectors are major sources of 
greenhouse gas emissions. The global economy's reliance on fossil fuels continues to 
drive emissions upward.

Effects of Climate Change

Rising Temperatures
Global average temperatures have increased by approximately 1.1°C since pre-industrial 
times. This warming leads to:
- More frequent and intense heatwaves
- Changes in seasonal patterns
- Disruption of ecosystems
- Health impacts on vulnerable populations

Sea Level Rise
Thermal expansion of water and melting ice sheets contribute to rising sea levels. 
Consequences include:
- Coastal erosion and flooding
- Saltwater intrusion into freshwater sources
- Displacement of coastal communities
- Loss of coastal ecosystems

Extreme Weather Events
Climate change intensifies weather patterns, resulting in:
- More powerful hurricanes and typhoons
- Prolonged droughts in some regions
- Increased flooding in others
- Unpredictable precipitation patterns

Solutions and Mitigation

Renewable Energy
Transitioning to clean energy sources is crucial:
- Solar power
- Wind energy
- Hydroelectric power
- Geothermal energy
- Nuclear power (debated)

Energy Efficiency
Reducing energy consumption through:
- Better building insulation
- Efficient appliances
- Smart grid technology
- LED lighting
- Energy-efficient transportation

Carbon Capture
Technologies to remove CO2 from the atmosphere:
- Direct air capture
- Enhanced weathering
- Ocean fertilization
- Afforestation and reforestation

Adaptation Strategies
Preparing for unavoidable changes:
- Resilient infrastructure
- Climate-smart agriculture
- Water management systems
- Early warning systems for extreme weather

Individual Actions
Everyone can contribute to fighting climate change:
- Reduce energy consumption
- Use public transportation or electric vehicles
- Adopt plant-based diets
- Reduce waste and recycle
- Support climate-friendly policies

International Cooperation
Global efforts include:
- Paris Agreement targets
- UN Climate Change Conferences
- Carbon pricing mechanisms
- Technology transfer to developing nations

The Path Forward
Addressing climate change requires urgent, coordinated action at all levels - individual, 
corporate, and governmental. While the challenge is immense, technological innovations 
and growing awareness provide hope for a sustainable future.
""",
            
            "python_programming": """
Python Programming: From Basics to Advanced

Introduction to Python
Python is a high-level, interpreted programming language known for its simplicity and 
readability. Created by Guido van Rossum and first released in 1991, Python has become 
one of the most popular programming languages worldwide.

Why Python?

Readability
Python's syntax emphasizes code readability, making it easier to learn and maintain. 
The language uses indentation to define code blocks, forcing clean and consistent code 
structure.

Versatility
Python is used across many domains:
- Web development (Django, Flask)
- Data science and analytics
- Machine learning and AI
- Automation and scripting
- Scientific computing
- Game development

Large Ecosystem
Python Package Index (PyPI) hosts hundreds of thousands of packages for various purposes, 
from web frameworks to scientific libraries.

Basic Python Concepts

Variables and Data Types
Python supports multiple data types:
- Integers: whole numbers (e.g., 42)
- Floats: decimal numbers (e.g., 3.14)
- Strings: text data (e.g., "Hello, World!")
- Booleans: True or False
- Lists: ordered collections [1, 2, 3]
- Dictionaries: key-value pairs {"name": "Alice"}
- Tuples: immutable sequences (1, 2, 3)
- Sets: unique unordered collections {1, 2, 3}

Control Flow
Python provides standard control structures:
- if/elif/else for conditional execution
- for loops for iteration
- while loops for repeated execution
- break and continue for loop control

Functions
Functions in Python are defined using the def keyword. They can accept parameters, 
return values, and include default arguments. Lambda functions provide anonymous, 
inline function definitions.

Object-Oriented Programming

Classes and Objects
Python supports OOP with classes defining blueprints for objects. Key concepts include:
- Encapsulation: bundling data and methods
- Inheritance: creating specialized classes
- Polymorphism: method overriding
- Abstraction: hiding implementation details

Advanced Features

List Comprehensions
Concise syntax for creating lists:
[x**2 for x in range(10) if x % 2 == 0]

Decorators
Functions that modify other functions' behavior, useful for logging, timing, and 
access control.

Generators
Memory-efficient iterators that yield values on-demand rather than storing entire 
sequences in memory.

Context Managers
Manage resources using the 'with' statement, ensuring proper setup and cleanup.

Popular Python Libraries

Data Science Stack
- NumPy: numerical computing
- Pandas: data manipulation
- Matplotlib/Seaborn: data visualization
- SciPy: scientific computing

Machine Learning
- Scikit-learn: traditional ML algorithms
- TensorFlow: deep learning framework
- PyTorch: neural network library
- Keras: high-level neural networks API

Web Development
- Django: full-featured web framework
- Flask: lightweight web framework
- FastAPI: modern API framework
- Requests: HTTP library

Best Practices

Code Style
Follow PEP 8 style guide:
- Use 4 spaces for indentation
- Limit lines to 79 characters
- Use meaningful variable names
- Add docstrings to functions and classes

Error Handling
Use try/except blocks to handle exceptions gracefully. Catch specific exceptions 
rather than using bare except clauses.

Testing
Write unit tests using unittest or pytest. Test-driven development (TDD) improves 
code quality and maintainability.

Virtual Environments
Use venv or conda to create isolated environments for different projects, avoiding 
dependency conflicts.

Python in Industry

Web Applications
Companies like Instagram, Spotify, and Netflix use Python for backend services and 
data processing pipelines.

Data Analysis
Python dominates data science with tools like Jupyter notebooks enabling interactive 
analysis and visualization.

Automation
System administrators use Python for automating repetitive tasks, configuration 
management, and deployment scripts.

Scientific Research
Researchers across fields use Python for simulations, data analysis, and visualization 
due to its powerful scientific libraries.

The Future of Python
Python continues to evolve with annual releases adding new features. Python 3.12 brings 
performance improvements, better error messages, and enhanced typing capabilities. The 
language's future looks bright with strong community support and growing adoption in 
emerging fields like quantum computing and edge AI.
"""
        }
        
        content = samples.get(topic)
        if not content:
            print_error(f"Unknown topic: {topic}")
            print_info(f"Available topics: {', '.join(samples.keys())}")
            return None
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(
            mode='w',
            suffix='.txt',
            delete=False,
            encoding='utf-8',
            prefix=f'{topic}_'
        ) as f:
            f.write(content.strip())
            temp_path = f.name
        
        print_info(f"Created sample document: {topic}")
        return temp_path
    
    def ask_question(self, question: str) -> str:
        """Ask a question about the uploaded documents."""
        
        if not self.documents:
            print_warning("No documents uploaded. Upload a document first!")
            return ""
        
        print_info(f"Thread ID: {self.thread_id}")
        print_info(f"Documents available: {', '.join(self.documents)}")
        print_info(f"Processing question: {question}")
        
        # Use RAG subgraph directly for detailed testing
        initial_state = RAGState(
            thread_id=self.thread_id,
            query=question,
            original_query=question,
            retrieved_docs=None,
            context=None,
            answer=None,
            is_grounded=None,
            retry_count=0,
            max_retries=settings.MAX_RAG_RETRIES,
            final_answer=None,
        )
        
        print_info("Running RAG pipeline...")
        result = rag_subgraph.invoke(initial_state)
        
        # Show retrieval details
        if result.get("retrieved_docs"):
            print_success(f"Retrieved {len(result['retrieved_docs'])} document chunks")
            print_info("\nTop retrieved chunks:")
            for i, (text, doc, score) in enumerate(result['retrieved_docs'][:3], 1):
                print(f"\n{Colors.CYAN}Chunk {i} (similarity: {score:.3f}){Colors.ENDC}")
                print(f"Source: {doc}")
                print(f"Preview: {text[:150]}...")
        else:
            print_warning("No relevant documents found")
        
        # Show grounding status
        is_grounded = result.get("is_grounded", False)
        if is_grounded:
            print_success("Answer is grounded in documents")
        else:
            print_warning("Answer may not be fully grounded")
        
        # Show retry info
        retry_count = result.get("retry_count", 0)
        if retry_count > 0:
            print_info(f"Required {retry_count} retry(ies) to find answer")
        
        answer = result.get("final_answer", "No answer generated")
        
        # Add to chat history
        self.chat_history.append({
            "role": "user",
            "content": question
        })
        self.chat_history.append({
            "role": "assistant",
            "content": answer
        })
        
        return answer
    
    def show_stats(self):
        """Show session statistics."""
        print_header("SESSION STATISTICS")
        print(f"Thread ID: {Colors.CYAN}{self.thread_id}{Colors.ENDC}")
        print(f"Documents uploaded: {Colors.GREEN}{len(self.documents)}{Colors.ENDC}")
        if self.documents:
            for i, doc in enumerate(self.documents, 1):
                print(f"  {i}. {doc}")
        
        total_chunks = count_chunks(self.thread_id)
        print(f"Total chunks: {Colors.GREEN}{total_chunks}{Colors.ENDC}")
        print(f"Questions asked: {Colors.GREEN}{len([m for m in self.chat_history if m['role'] == 'user'])}{Colors.ENDC}")
    
    def cleanup(self):
        """Clean up test data."""
        print_info("Cleaning up test data...")
        
        for doc in self.documents:
            delete_document(self.thread_id, doc)
        
        print_success("Cleanup complete")


# ═══════════════════════════════════════════════════════════════════
# INTERACTIVE MENU
# ═══════════════════════════════════════════════════════════════════

def show_menu():
    """Display the main menu."""
    print(f"\n{Colors.BOLD}{'─'*70}{Colors.ENDC}")
    print(f"{Colors.BOLD}MENU:{Colors.ENDC}")
    print(f"  {Colors.GREEN}1{Colors.ENDC} - Upload a document (PDF/TXT)")
    print(f"  {Colors.GREEN}2{Colors.ENDC} - Create sample document")
    print(f"  {Colors.GREEN}3{Colors.ENDC} - Ask a question")
    print(f"  {Colors.GREEN}4{Colors.ENDC} - Show statistics")
    print(f"  {Colors.GREEN}5{Colors.ENDC} - View chat history")
    print(f"  {Colors.GREEN}6{Colors.ENDC} - Clear session")
    print(f"  {Colors.RED}0{Colors.ENDC} - Exit")
    print(f"{Colors.BOLD}{'─'*70}{Colors.ENDC}")


def main():
    """Main interactive loop."""
    
    print_header("RAG SYSTEM INTERACTIVE TEST")
    
    # Initialize database
    print_info("Initializing database...")
    try:
        init_database()
        print_success("Database ready")
    except Exception as e:
        print_error(f"Database initialization failed: {e}")
        return
    
    # Check configuration
    print_info("Checking configuration...")
    print(f"  Embedding model: {Colors.CYAN}{settings.EMBEDDING_MODEL}{Colors.ENDC}")
    print(f"  Chunk size: {Colors.CYAN}{settings.CHUNK_SIZE}{Colors.ENDC}")
    print(f"  Top-K retrieval: {Colors.CYAN}{settings.TOP_K_RETRIEVAL}{Colors.ENDC}")
    print(f"  Max retries: {Colors.CYAN}{settings.MAX_RAG_RETRIES}{Colors.ENDC}")
    
    if not settings.GROQ_API_KEY:
        print_error("GROQ_API_KEY not set!")
        print_info("Please set GROQ_API_KEY in your .env file")
        return
    
    print_success("Configuration OK")
    
    # Create session
    session = RAGTestSession()
    print_success(f"Test session created: {session.thread_id}")
    
    # Main loop
    while True:
        show_menu()
        
        try:
            choice = input(f"\n{Colors.BOLD}Enter choice: {Colors.ENDC}").strip()
            
            if choice == "0":
                print_info("Exiting...")
                session.cleanup()
                print_success("Goodbye!")
                break
            
            elif choice == "1":
                # Upload document
                print(f"\n{Colors.BOLD}Upload Document{Colors.ENDC}")
                file_path = input("Enter file path: ").strip()
                if file_path:
                    session.upload_document(file_path)
            
            elif choice == "2":
                # Create sample
                print(f"\n{Colors.BOLD}Create Sample Document{Colors.ENDC}")
                print("Available topics:")
                print("  1. machine_learning")
                print("  2. climate_change")
                print("  3. python_programming")
                
                topic_choice = input("Choose topic (1-3): ").strip()
                topic_map = {
                    "1": "machine_learning",
                    "2": "climate_change",
                    "3": "python_programming"
                }
                
                topic = topic_map.get(topic_choice)
                if topic:
                    temp_path = session.create_sample_document(topic)
                    if temp_path:
                        session.upload_document(temp_path)
                        os.unlink(temp_path)  # Delete temp file
                else:
                    print_error("Invalid choice")
            
            elif choice == "3":
                # Ask question
                if not session.documents:
                    print_warning("No documents uploaded. Upload a document first!")
                    continue
                
                print(f"\n{Colors.BOLD}Ask a Question{Colors.ENDC}")
                question = input("Your question: ").strip()
                
                if question:
                    print()  # Blank line
                    answer = session.ask_question(question)
                    
                    print(f"\n{Colors.BOLD}{'─'*70}{Colors.ENDC}")
                    print(f"{Colors.GREEN}{Colors.BOLD}ANSWER:{Colors.ENDC}")
                    print(f"{Colors.BOLD}{'─'*70}{Colors.ENDC}")
                    print(answer)
                    print(f"{Colors.BOLD}{'─'*70}{Colors.ENDC}")
            
            elif choice == "4":
                # Show stats
                session.show_stats()
            
            elif choice == "5":
                # View history
                print_header("CHAT HISTORY")
                if not session.chat_history:
                    print_info("No chat history yet")
                else:
                    for i, msg in enumerate(session.chat_history, 1):
                        if msg["role"] == "user":
                            print(f"\n{Colors.BLUE}User:{Colors.ENDC} {msg['content']}")
                        else:
                            print(f"{Colors.GREEN}Assistant:{Colors.ENDC} {msg['content'][:200]}...")
            
            elif choice == "6":
                # Clear session
                confirm = input("Are you sure? This will delete all documents (y/n): ").strip().lower()
                if confirm == 'y':
                    session.cleanup()
                    session = RAGTestSession()
                    print_success("New session created")
            
            else:
                print_error("Invalid choice")
        
        except KeyboardInterrupt:
            print(f"\n\n{Colors.YELLOW}Interrupted by user{Colors.ENDC}")
            session.cleanup()
            break
        except Exception as e:
            print_error(f"Error: {e}")
            import traceback
            traceback.print_exc()


# ═══════════════════════════════════════════════════════════════════
# QUICK TEST MODE
# ═══════════════════════════════════════════════════════════════════

def quick_test():
    """Run a quick automated test."""
    
    print_header("QUICK RAG TEST")
    
    # Initialize
    init_database()
    session = RAGTestSession()
    
    # Create sample document
    print_info("Creating sample document on machine learning...")
    temp_path = session.create_sample_document("machine_learning")
    
    if not temp_path:
        print_error("Failed to create sample document")
        return
    
    # Upload
    session.upload_document(temp_path)
    os.unlink(temp_path)
    
    # Test questions
    questions = [
        "What is machine learning?",
        "Explain the types of machine learning",
        "What is deep learning?",
        "What are some challenges in machine learning?",
    ]
    
    for question in questions:
        print(f"\n{Colors.BOLD}{'='*70}{Colors.ENDC}")
        print(f"{Colors.BLUE}Q: {question}{Colors.ENDC}")
        print(f"{Colors.BOLD}{'='*70}{Colors.ENDC}")
        
        answer = session.ask_question(question)
        
        print(f"\n{Colors.GREEN}A:{Colors.ENDC} {answer}")
    
    # Stats
    session.show_stats()
    
    # Cleanup
    session.cleanup()
    print_success("Quick test complete!")


# ═══════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--quick":
        quick_test()
    else:
        main()