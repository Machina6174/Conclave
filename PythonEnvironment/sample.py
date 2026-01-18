import os
import requests
import json
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

# Load environment variables from .env file
load_dotenv()

# Get API keys from environment variables
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

# ============================================
# Setup Qdrant (using in-memory mode for development)
# ============================================
# Note: For production, use Qdrant Cloud with proper SSL setup
# client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

# Using in-memory Qdrant for this demo (avoids SSL/network issues)
client = QdrantClient(":memory:")

collection_name = "knowledge_base"
model_name = "BAAI/bge-small-en-v1.5"

# Create collection (will fail if already exists - that's okay for demos)
try:
    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE)
    )
    print(f"✅ Created collection: {collection_name}")
except Exception as e:
    print(f"ℹ️ Collection might already exist: {e}")

# ============================================
# Building the knowledge base - Girlfriend 101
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

print(f"📚 Uploading {len(documents)} documents to Qdrant...")
client.upsert(
    collection_name=collection_name,
    points=[
        models.PointStruct(
            id=idx,
            vector=models.Document(text=document, model=model_name),
            payload={"document": document},
        )
        for idx, document in enumerate(documents)
    ],
)
print("✅ Documents uploaded successfully!")

# ============================================
# Setup LLM (using Ollama for local inference)
# ============================================
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2:1b"  # Fast, lightweight model


def query_llm(prompt):
    """Call Ollama API for local LLM inference."""
    data = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
    }

    response = requests.post(OLLAMA_URL, json=data)

    if response.ok:
        result = response.json()
        return result["response"]
    else:
        raise Exception(f"Error {response.status_code}: {response.text}")


# ============================================
# RAG Function
# ============================================
def rag(question: str, n_points: int = 3) -> str:
    """
    Retrieval-Augmented Generation pipeline.
    1. Query Qdrant for relevant documents
    2. Build an enriched prompt with context
    3. Send to Ollama for answer
    """
    results = client.query_points(
        collection_name=collection_name,
        query=models.Document(text=question, model=model_name),
        limit=n_points,
    )
    
    context = "\n".join(r.payload["document"] for r in results.points)
    
    metaprompt = f"""
You are a warm and supportive relationship advisor. Answer the following question using the provided context.
If you can't find the answer, do not pretend you know it, but only answer "I don't have specific advice for that."

Question: {question.strip()}

Context:
{context.strip()}

Answer:
"""
    return query_llm(metaprompt)


# ============================================
# Test the RAG Pipeline
# ============================================
if __name__ == "__main__":
    print("\n" + "="*60)
    print("🧪 Testing RAG Pipeline")
    print("="*60)
    
    # Test question 1
    question1 = "How can I be a better listener to my partner?"
    print(f"\n📝 Question: {question1}")
    print(f"\n🤖 Answer: {rag(question1)}")
    
    print("\n" + "-"*60)
    
    # Test question 2
    question2 = "What are the five love languages?"
    print(f"\n📝 Question: {question2}")
    print(f"\n🤖 Answer: {rag(question2)}")
    
    print("\n" + "-"*60)
    
    # Test question 3 (should say "I don't know")
    question3 = "What's the best restaurant for a first date?"
    print(f"\n📝 Question: {question3}")
    print(f"\n🤖 Answer: {rag(question3)}")