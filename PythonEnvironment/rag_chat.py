#!/usr/bin/env python3
"""
Interactive RAG Chat - Ask questions and get answers from your knowledge base!

Usage:
    python rag_chat.py

Commands:
    - Type your question and press Enter
    - Type 'add' to add new documents
    - Type 'list' to see all documents
    - Type 'quit' or 'exit' to stop
"""

import os
import requests
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

# Load environment variables
load_dotenv()

# ============================================
# Configuration
# ============================================
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2:1b"
COLLECTION_NAME = "knowledge_base"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# Initialize Qdrant (in-memory)
client = QdrantClient(":memory:")

# ============================================
# Knowledge Base Documents - Girlfriend 101
# ============================================
documents = [
    "Active listening is essential in any relationship. When your partner speaks, give them your full attention—put away your phone, maintain eye contact, and respond thoughtfully. Repeat back what you heard to show you understand. This builds trust and makes your partner feel valued and heard.",
    "Quality time matters more than quantity. Plan regular date nights, even if it's just cooking dinner together or watching a movie at home. The key is being fully present—no distractions. Small moments of connection throughout the day, like morning coffee together or a goodnight kiss, strengthen your bond.",
    "Learn your partner's love language. The five love languages are: Words of Affirmation, Acts of Service, Receiving Gifts, Quality Time, and Physical Touch. Understanding how your partner gives and receives love helps you express affection in ways that truly resonate with them.",
    "Communication during conflicts is crucial. Use 'I' statements instead of 'you' accusations—say 'I feel hurt when...' rather than 'You always...'. Take breaks if emotions run high, but always come back to resolve the issue. Never go to bed angry, and always fight the problem, not each other.",
    "Small gestures of appreciation go a long way. Leave sweet notes, send good morning texts, compliment them genuinely, or surprise them with their favorite snack. Regularly saying 'thank you' for everyday things shows you don't take them for granted.",
    "Support your partner's dreams and personal growth. Encourage their hobbies, celebrate their achievements, and be their biggest cheerleader. A healthy relationship allows both people to grow individually while growing together as a couple.",
    "Physical affection beyond intimacy strengthens connection. Hold hands, give hugs, cuddle on the couch, or simply touch their arm when talking. These small physical connections release oxytocin and maintain emotional closeness throughout the day.",
    "Remember important dates and details. Keep track of anniversaries, their family members' names, their favorite foods, and stories they've shared. When you remember the little things, it shows you truly care and pay attention to who they are as a person.",
]


def setup_collection():
    """Create collection and upload documents."""
    print("🔧 Setting up knowledge base...")
    
    # Create collection
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE)
    )
    
    # Upload documents
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            models.PointStruct(
                id=idx,
                vector=models.Document(text=doc, model=EMBEDDING_MODEL),
                payload={"document": doc},
            )
            for idx, doc in enumerate(documents)
        ],
    )
    print(f"✅ Loaded {len(documents)} documents into knowledge base\n")


def query_llm(prompt: str) -> str:
    """Query Ollama for a response."""
    try:
        response = requests.post(
            OLLAMA_URL,
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
            timeout=60
        )
        if response.ok:
            return response.json()["response"]
        else:
            return f"❌ LLM Error: {response.status_code}"
    except requests.exceptions.ConnectionError:
        return "❌ Cannot connect to Ollama. Make sure it's running: brew services start ollama"


def rag(question: str, n_results: int = 3) -> str:
    """RAG: Retrieve relevant context and generate answer."""
    # Search for relevant documents
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=models.Document(text=question, model=EMBEDDING_MODEL),
        limit=n_results,
    )
    
    # Build context from results
    context = "\n".join(r.payload["document"] for r in results.points)
    
    # Create augmented prompt
    prompt = f"""You are a warm and supportive relationship advisor. Answer the question using ONLY the provided context.
If the answer is not in the context, say "I don't have specific advice for that in my knowledge base."

Context:
{context}

Question: {question}

Answer:"""
    
    return query_llm(prompt)


def add_document(text: str):
    """Add a new document to the knowledge base."""
    global documents
    new_id = len(documents)
    documents.append(text)
    
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            models.PointStruct(
                id=new_id,
                vector=models.Document(text=text, model=EMBEDDING_MODEL),
                payload={"document": text},
            )
        ],
    )
    print(f"✅ Added document #{new_id}")


def list_documents():
    """List all documents in the knowledge base."""
    print("\n📚 Knowledge Base Documents:")
    print("-" * 50)
    for i, doc in enumerate(documents):
        preview = doc[:80] + "..." if len(doc) > 80 else doc
        print(f"  [{i}] {preview}")
    print("-" * 50)
    print(f"Total: {len(documents)} documents\n")


def main():
    """Interactive chat loop."""
    print("=" * 60)
    print("🤖 RAG Chat - Powered by Qdrant + Ollama")
    print("=" * 60)
    print("Commands: 'add', 'list', 'quit'")
    print("Or just type your question!\n")
    
    # Setup
    setup_collection()
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
            
            # Handle commands
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            elif user_input.lower() == 'list':
                list_documents()
                continue
            
            elif user_input.lower() == 'add':
                print("Enter the document text (or 'cancel'):")
                doc_text = input("> ").strip()
                if doc_text.lower() != 'cancel' and doc_text:
                    add_document(doc_text)
                continue
            
            # Regular question - use RAG
            print("\n🔍 Searching knowledge base...")
            answer = rag(user_input)
            print(f"\n🤖 Assistant: {answer}\n")
            
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break


if __name__ == "__main__":
    main()
