"""
Module 1: Understanding DSPy Signatures
========================================

Deep dive into DSPy Signatures - the foundation of DSPy programming.

In this file, you'll learn:
- Different ways to define Signatures
- Field types and descriptions
- Input and Output fields
- Best practices for Signatures

Run this file: python 03_signatures_basics.py
"""

import os
from dotenv import load_dotenv
import dspy
from typing import Optional

# Setup
load_dotenv()
lm = dspy.OpenAI(model=os.getenv("OPENAI_MODEL", "gpt-3.5-turbo"), 
                 api_key=os.getenv("OPENAI_API_KEY"))
dspy.settings.configure(lm=lm)

print("="*70)
print("DSPy Signatures - Deep Dive")
print("="*70)

# ============================================================================
# METHOD 1: Inline String Signatures (Quick & Simple)
# ============================================================================

print("\n📌 Method 1: Inline String Signatures")
print("-" * 70)

# The simplest way: "input_fields -> output_fields"
predictor1 = dspy.Predict("question -> answer")

question = "What is Python?"
response = predictor1(question=question)
print(f"\nQuestion: {question}")
print(f"Answer: {response.answer}")

print("\n💡 Use inline signatures for:")
print("   - Quick prototyping")
print("   - Simple transformations")
print("   - When you don't need descriptions")

# ============================================================================
# METHOD 2: Class-Based Signatures (Recommended)
# ============================================================================

print("\n\n📌 Method 2: Class-Based Signatures (Recommended)")
print("-" * 70)

class DetailedQA(dspy.Signature):
    """Answer questions with detailed explanations."""
    
    question = dspy.InputField(desc="the question to answer")
    answer = dspy.OutputField(desc="a detailed answer in 2-3 sentences")

predictor2 = dspy.Predict(DetailedQA)

question = "What is machine learning?"
response = predictor2(question=question)
print(f"\nQuestion: {question}")
print(f"Answer: {response.answer}")

print("\n💡 Use class-based signatures for:")
print("   - Production code")
print("   - When you need field descriptions")
print("   - Complex multi-field signatures")

# ============================================================================
# FIELD DESCRIPTIONS: Guiding the LM
# ============================================================================

print("\n\n📌 Field Descriptions - Guiding the Language Model")
print("-" * 70)

class GuidedQA(dspy.Signature):
    """Answer questions following specific guidelines."""
    
    question = dspy.InputField()
    answer = dspy.OutputField(
        desc="answer in exactly one sentence, using simple language suitable for a 10-year-old"
    )

predictor3 = dspy.Predict(GuidedQA)

question = "How does photosynthesis work?"
response = predictor3(question=question)
print(f"\nQuestion: {question}")
print(f"Answer: {response.answer}")

print("\n💡 Good descriptions:")
print("   ✅ Be specific about format, length, style")
print("   ✅ Mention target audience if relevant")
print("   ✅ Include constraints (e.g., 'in one sentence')")

# ============================================================================
# MULTIPLE INPUT FIELDS
# ============================================================================

print("\n\n📌 Multiple Input Fields")
print("-" * 70)

class ContextualQA(dspy.Signature):
    """Answer questions using provided context."""
    
    context = dspy.InputField(desc="background information")
    question = dspy.InputField(desc="the question to answer")
    answer = dspy.OutputField(desc="answer based on the context")

predictor4 = dspy.Predict(ContextualQA)

context = "Paris is the capital and largest city of France. It is known for the Eiffel Tower."
question = "What is Paris known for?"
response = predictor4(context=context, question=question)

print(f"\nContext: {context}")
print(f"Question: {question}")
print(f"Answer: {response.answer}")

# ============================================================================
# MULTIPLE OUTPUT FIELDS
# ============================================================================

print("\n\n📌 Multiple Output Fields")
print("-" * 70)

class SentimentAnalysis(dspy.Signature):
    """Analyze the sentiment of text."""
    
    text = dspy.InputField()
    sentiment = dspy.OutputField(desc="either 'positive', 'negative', or 'neutral'")
    confidence = dspy.OutputField(desc="confidence score between 0 and 1")
    reasoning = dspy.OutputField(desc="brief explanation of the sentiment")

predictor5 = dspy.Predict(SentimentAnalysis)

text = "I absolutely loved this movie! The acting was superb."
response = predictor5(text=text)

print(f"\nText: {text}")
print(f"Sentiment: {response.sentiment}")
print(f"Confidence: {response.confidence}")
print(f"Reasoning: {response.reasoning}")

# ============================================================================
# SIGNATURES WITH TYPE HINTS (Advanced)
# ============================================================================

print("\n\n📌 Signatures with Type Hints (Advanced)")
print("-" * 70)

class TypedSignature(dspy.Signature):
    """Extract structured information from text."""
    
    text: str = dspy.InputField()
    entities: list[str] = dspy.OutputField(desc="list of named entities found")
    summary: str = dspy.OutputField(desc="one-sentence summary")

predictor6 = dspy.Predict(TypedSignature)

text = "Apple Inc. announced that Tim Cook will speak at the conference in San Francisco."
response = predictor6(text=text)

print(f"\nText: {text}")
print(f"Entities: {response.entities}")
print(f"Summary: {response.summary}")

print("\n💡 Type hints help with:")
print("   - Code clarity and documentation")
print("   - IDE autocomplete")
print("   - Static type checking")

# ============================================================================
# SIGNATURE DOCSTRINGS: The System Prompt
# ============================================================================

print("\n\n📌 Signature Docstrings - The Secret Sauce")
print("-" * 70)

class ExpertQA(dspy.Signature):
    """You are an expert educator. Answer questions accurately and pedagogically, 
    using examples where appropriate. Focus on clarity and correctness."""
    
    question = dspy.InputField()
    answer = dspy.OutputField(desc="clear, educational answer with examples")

class CasualQA(dspy.Signature):
    """You are a friendly assistant. Answer questions in a casual, conversational tone.
    Keep it simple and fun!"""
    
    question = dspy.InputField()
    answer = dspy.OutputField(desc="friendly, casual answer")

expert_predictor = dspy.Predict(ExpertQA)
casual_predictor = dspy.Predict(CasualQA)

question = "What is recursion?"

print(f"\nQuestion: {question}\n")

expert_response = expert_predictor(question=question)
print("🎓 Expert Answer:")
print(f"   {expert_response.answer}\n")

casual_response = casual_predictor(question=question)
print("😊 Casual Answer:")
print(f"   {casual_response.answer}")

print("\n💡 The docstring becomes the system prompt!")
print("   - Sets the tone and behavior")
print("   - Guides the LM's persona")
print("   - Very important for quality outputs")

# ============================================================================
# BEST PRACTICES
# ============================================================================

print("\n\n" + "="*70)
print("🎓 Signature Best Practices")
print("="*70)

print("""
1. **Use Descriptive Names**
   ✅ class SentimentAnalysis(dspy.Signature)
   ❌ class Task1(dspy.Signature)

2. **Write Clear Docstrings**
   - Define the task clearly
   - Set expectations for quality
   - Specify tone/persona if needed

3. **Add Field Descriptions**
   - Guide the LM on format
   - Specify constraints (length, type, etc.)
   - Be specific about what you want

4. **Keep Signatures Focused**
   - One signature = one clear task
   - Don't try to do too much in one signature
   - Compose multiple signatures for complex tasks

5. **Iterate on Quality**
   - Test your signatures
   - Refine descriptions based on results
   - Let DSPy optimize later with compilers

6. **Use Multiple Outputs When Needed**
   - Extract multiple pieces of information
   - Get reasoning + answer
   - Return confidence + prediction
""")

# ============================================================================
# COMMON PATTERNS
# ============================================================================

print("\n" + "="*70)
print("📚 Common Signature Patterns")
print("="*70)

print("""
**1. Question Answering**
   question -> answer

**2. Classification**
   text -> category, confidence

**3. Generation with Context**
   context, query -> response

**4. Extraction**
   document -> entities, summary

**5. Reasoning**
   problem -> reasoning, solution

**6. Comparison**
   item1, item2 -> comparison, winner

**7. Transformation**
   input_text, target_style -> output_text
""")

# ============================================================================
# EXERCISE PREVIEW
# ============================================================================

print("\n" + "="*70)
print("🏋️ Ready to Practice?")
print("="*70)

print("""
Check out exercises.md for hands-on practice:
- Create your own signatures
- Experiment with different descriptions
- Build multi-field signatures
- Compare different approaches

Next: Learn about different DSPy Modules in Module 2!
""")

print("="*70)
