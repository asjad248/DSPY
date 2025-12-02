"""
Module 4: Building a RAG System with DSPy
==========================================

Learn to build a Retrieval-Augmented Generation (RAG) system.

This file covers:
- What is RAG
- Setting up a simple retriever
- Creating a RAG pipeline with DSPy
- Optimizing RAG systems

Run this file: python 02_rag_system.py
"""

import os
from dotenv import load_dotenv
import dspy

# Setup
load_dotenv()
lm = dspy.OpenAI(model=os.getenv("OPENAI_MODEL", "gpt-3.5-turbo"), 
                 api_key=os.getenv("OPENAI_API_KEY"))
dspy.settings.configure(lm=lm)

print("="*70)
print("Building RAG Systems with DSPy")
print("="*70)

# ============================================================================
# PART 1: What is RAG?
# ============================================================================

print("\n📌 What is RAG (Retrieval-Augmented Generation)?")
print("-"*70)

print("""
RAG enhances LLM responses by:

1. **Retrieve**: Find relevant information from a knowledge base
2. **Augment**: Add retrieved info to the prompt  
3. **Generate**: LLM generates answer using retrieved context

Benefits:
✅ Reduces hallucinations
✅ Grounds answers in facts
✅ Can use private/current data
✅ More accurate than pure LLM

Workflow:
User Question → Retrieve Docs → Generate Answer with Context
""")

# ============================================================================
# PART 2: Simple Knowledge Base
# ============================================================================

print("\n📌 Creating a Simple Knowledge Base")
print("-"*70)

# Simple in-memory knowledge base
KNOWLEDGE_BASE = [
    "DSPy is a framework for programming language models, not prompting them.",
    "DSPy was created at Stanford University by Omar Khattab and collaborators.",
    "Chain of Thought in DSPy adds reasoning steps before the final answer.",
    "DSPy optimizers like BootstrapFewShot can automatically generate few-shot examples.",
    "Signatures in DSPy define the input and output structure of LM operations.",
]

class SimpleRetriever:
    """Simple keyword-based retriever."""
    
    def __init__(self, knowledge_base):
        self.kb = knowledge_base
    
    def __call__(self, query, k=2):
        """Retrieve top k most relevant documents."""
        # Simple keyword matching (in production, use embeddings!)
        query_lower = query.lower()
        
        # Score each document
        scored_docs = []
        for doc in self.kb:
            # Count matching words
            score = sum(1 for word in query_lower.split() if word in doc.lower())
            scored_docs.append((score, doc))
        
        # Sort by score and return top k
        scored_docs.sort(reverse=True, key=lambda x: x[0])
        return [doc for _, doc in scored_docs[:k]]

retriever = SimpleRetriever(KNOWLEDGE_BASE)

# Test retriever
query = "What is DSPy?"
docs = retriever(query, k=2)
print(f"\nQuery: {query}")
print(f"Retrieved {len(docs)} documents:")
for i, doc in enumerate(docs, 1):
    print(f"{i}. {doc}")

# ============================================================================
# PART 3: RAG Pipeline with DSPy
# ============================================================================

print("\n\n📌 Building a RAG Pipeline")
print("-"*70)

class GenerateAnswer(dspy.Signature):
    """Answer questions based on provided context."""
    context = dspy.InputField(desc="relevant background information")
    question = dspy.InputField()
    answer = dspy.OutputField(desc="answer based on the context")

class RAG(dspy.Module):
    """Simple RAG system."""
    
    def __init__(self, retriever, k=2):
        super().__init__()
        self.retriever = retriever
        self.k = k
        self.generator = dspy.ChainOfThought(GenerateAnswer)
    
    def forward(self, question):
        # Step 1: Retrieve relevant documents
        docs = self.retriever(question, k=self.k)
        context = "\n\n".join(docs)
        
        # Step 2: Generate answer using context
        result = self.generator(context=context, question=question)
        
        return dspy.Prediction(
            answer=result.answer,
            context=context,
            rationale=result.rationale
        )

# Create RAG system
rag_system = RAG(retriever=retriever, k=2)

# Test RAG system
questions = [
    "What is DSPy?",
    "Who created DSPy?",
    "What can optimizers do in DSPy?",
]

for q in questions:
    print(f"\n{'='*70}")
    print(f"Question: {q}")
    print(f"{'='*70}")
    
    result = rag_system(question=q)
    
    print(f"\n📚 Retrieved Context:")
    print(result.context)
    print(f"\n🧠 Reasoning:")
    print(result.rationale)
    print(f"\n✅ Answer:")
    print(result.answer)

# ============================================================================
# PART 4: RAG Best Practices
# ============================================================================

print("\n\n" + "="*70)
print("🎓 RAG Best Practices")
print("="*70)

print("""
1. **Use Semantic Search**
   - Embeddings (sentence-transformers)
   - Vector databases (ChromaDB, Pinecone)
   - Not just keyword matching

2. **Chunk Your Documents**
   - Split long docs into paragraphs
   - Overlap between chunks
   - Optimal chunk size: 200-400 tokens

3. **Retrieve More, Use Best**
   - Retrieve 5-10 candidates
   - Re-rank and use top 2-3
   - Balance context length vs quality

4. **Optimize Retrieval and Generation**
   - Use DSPy optimizers on both steps
   - Learn optimal k and prompts
   - Validate on your domain

5. **Handle No-Context Cases**
   - Detect when context isn't helpful
   - Fallback to pure LLM
   - Be explicit about uncertainty

6. **Monitor and Update**
   - Track answer quality
   - Update knowledge base regularly
   - A/B test improvements
""")

# ============================================================================
# PART 5: Production RAG Architecture
# ============================================================================

print("\n📌 Production RAG Architecture")
print("-"*70)

print("""
For production, you'd typically use:

```python
from sentence_transformers import SentenceTransformer
import chromadb

# 1. Setup embeddings
encoder = SentenceTransformer('all-MiniLM-L6-v2')

# 2. Vector database
chroma_client = chromadb.Client()
collection = chroma_client.create_collection("knowledge_base")

# 3.  Add documents with embeddings
for doc in documents:
    collection.add(
        embeddings=[encoder.encode(doc)],
        documents=[doc],
        ids=[f"doc_{i}"]
    )

# 4. Semantic retriever
class SemanticRetriever:
    def __call__(self, query, k=3):
        results = collection.query(
            query_embeddings=[encoder.encode(query)],
            n_results=k
        )
        return results['documents'][0]

# 5. Use in RAG
rag = RAG(retriever=SemanticRetriever(), k=3)
```
""")

print("\n✨ Next: 03_multi_hop_reasoning.py or 04_agents.py")
print("="*70)
