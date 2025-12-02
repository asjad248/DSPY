"""
Module 1: Your First DSPy Program
==================================

This is your introduction to writing DSPy programs!

In this file, you'll learn:
- How to configure DSPy with OpenAI
- How to create a simple Signature
- How to use dspy.Predict
- How to handle responses

Run this file: python 02_first_program.py
"""

import os
from dotenv import load_dotenv
import dspy

# ============================================================================
# STEP 1: Setup and Configuration
# ============================================================================

print("=" * 60)
print("DSPy First Program - Question Answering System")
print("=" * 60)

# Load environment variables from .env file
load_dotenv()

# Get configuration from environment
api_key = os.getenv("OPENAI_API_KEY")
model = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")

if not api_key:
    print("\n❌ ERROR: OPENAI_API_KEY not found!")
    print("Please create a .env file with your OpenAI API key.")
    print("See .env.example for template.")
    exit(1)

# Initialize OpenAI language model
lm = dspy.OpenAI(
    model=model,
    api_key=api_key,
    max_tokens=250,  # Limit response length
    temperature=0.7  # Control randomness (0.0 = deterministic, 1.0 = creative)
)

# Configure DSPy to use this language model
dspy.settings.configure(lm=lm)

print(f"\n✅ Configured DSPy with OpenAI model: {model}")

# ============================================================================
# STEP 2: Define a Signature
# ============================================================================

# A Signature defines what the LLM should do
# It's like a type signature for an LLM operation

class BasicQA(dspy.Signature):
    """Answer questions with short factual answers."""
    
    # Input field - what we provide to the LM
    question = dspy.InputField()
    
    # Output field - what we expect from the LM
    # The 'desc' helps the LM understand what kind of answer we want
    answer = dspy.OutputField(desc="often between 1 and 5 words")

print("\n📝 Signature defined: BasicQA")
print("   Input: question")
print("   Output: answer (1-5 words)")

# ============================================================================
# STEP 3: Create a Predictor
# ============================================================================

# dspy.Predict is the simplest module
# It takes a Signature and creates a predictor
predictor = dspy.Predict(BasicQA)

print("\n🔧 Created predictor using dspy.Predict")

# ============================================================================
# STEP 4: Use the Predictor
# ============================================================================

# Now we can use our predictor like a function!
# It takes the input fields defined in the Signature

print("\n" + "=" * 60)
print("Example 1: Simple Question")
print("=" * 60)

question1 = "What is the capital of France?"
print(f"\n❓ Question: {question1}")

response1 = predictor(question=question1)
print(f"✅ Answer: {response1.answer}")

# ============================================================================
# STEP 5: Try More Examples
# ============================================================================

print("\n" + "=" * 60)
print("Example 2: Math Question")
print("=" * 60)

question2 = "What is 15 multiplied by 8?"
print(f"\n❓ Question: {question2}")

response2 = predictor(question=question2)
print(f"✅ Answer: {response2.answer}")

print("\n" + "=" * 60)
print("Example 3: Knowledge Question")
print("=" * 60)

question3 = "Who wrote Romeo and Juliet?"
print(f"\n❓ Question: {question3}")

response3 = predictor(question=question3)
print(f"✅ Answer: {response3.answer}")

# ============================================================================
# STEP 6: Understanding the Response Object
# ============================================================================

print("\n" + "=" * 60)
print("Understanding the Response")
print("=" * 60)

# The response object contains all fields defined in the Signature
print(f"\nResponse object type: {type(response3)}")
print(f"Answer field: {response3.answer}")

# You can also access the raw completion
print(f"\nFull response data: {response3}")

# ============================================================================
# STEP 7: Interactive Mode (Optional)
# ============================================================================

def interactive_qa():
    """Interactive question-answering loop."""
    print("\n" + "=" * 60)
    print("Interactive Mode - Ask Your Questions!")
    print("=" * 60)
    print("(Type 'quit' to exit)\n")
    
    while True:
        user_question = input("❓ Your question: ").strip()
        
        if user_question.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Goodbye!")
            break
        
        if not user_question:
            print("Please enter a question.\n")
            continue
        
        try:
            response = predictor(question=user_question)
            print(f"✅ Answer: {response.answer}\n")
        except Exception as e:
            print(f"❌ Error: {e}\n")

# ============================================================================
# KEY TAKEAWAYS
# ============================================================================

print("\n" + "=" * 60)
print("🎓 What You Learned")
print("=" * 60)

print("""
1. **Configuration**: Configure DSPy with `dspy.settings.configure(lm=...)`

2. **Signatures**: Define input/output with `dspy.Signature`
   - Use InputField() for inputs
   - Use OutputField() for outputs
   - Add descriptions to guide the LM

3. **Modules**: Use `dspy.Predict(Signature)` for basic prediction

4. **Execution**: Call predictor like a function with keyword arguments

5. **Response**: Access output fields directly on the response object
""")

print("\n📚 Next Steps:")
print("   - Run: python 03_signatures_basics.py")
print("   - Learn more about Signatures and field types")
print("   - Try the exercises in exercises.md")

# ============================================================================
# Uncomment to run interactive mode
# ============================================================================

if __name__ == "__main__":
    # Uncomment the line below to try interactive mode
    # interactive_qa()
    pass
