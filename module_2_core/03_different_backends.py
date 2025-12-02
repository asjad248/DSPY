"""
Module 2: Working with Different LM Backends
============================================

Learn how to configure DSPy with different language models.

In this file, you'll learn:
- Configuring different OpenAI models (GPT-3.5, GPT-4)
- Switching between models
- Model-specific parameters
- Cost and performance trade-offs

Run this file: python 03_different_backends.py
"""

import os
from dotenv import load_dotenv
import dspy

load_dotenv()

print("="*70)
print("DSPy with Different Language Models")
print("="*70)

# ============================================================================
# PART 1: OpenAI Models - GPT-3.5 vs GPT-4
# ============================================================================

print("\n📌 Part 1: Configuring Different OpenAI Models")
print("-"*70)

api_key = os.getenv("OPENAI_API_KEY")

# GPT-3.5-turbo (faster, cheaper)
gpt35 = dspy.OpenAI(
    model="gpt-3.5-turbo",
    api_key=api_key,
    max_tokens=300,
    temperature=0.7
)

# GPT-4 (slower, more capable, more expensive)
# Uncomment if you have GPT-4 access
# gpt4 = dspy.OpenAI(
#     model="gpt-4",
#     api_key=api_key,
#     max_tokens=300,
#     temperature=0.7
# )

print("\n✅ Configured OpenAI models:")
print("   - GPT-3.5-turbo: Fast and economical")
# print("   - GPT-4: More capable but slower/expensive")

# ============================================================================
# PART 2: Model Parameters Explained
# ============================================================================

print("\n\n📌 Part 2: Understanding Model Parameters")
print("-"*70)

print("""
**temperature** (0.0 to 2.0)
- 0.0: Deterministic, always same output
- 0.7: Balanced creativity and consistency (default)
- 1.5+: High creativity, more random

**max_tokens** 
- Maximum length of response
- Includes both input and output
- Higher = more expensive

**top_p** (0.0 to 1.0)
- Nucleus sampling
- Alternative to temperature
- 0.9 common default

**frequency_penalty** (-2.0 to 2.0)
- Penalize repeated tokens
- Higher = less repetition

**presence_penalty** (-2.0 to 2.0)
- Encourage new topics
- Higher = more diverse topics
""")

# ============================================================================
# PART 3: Switching Models Mid-Program
# ============================================================================

print("\n📌 Part 3: Dynamically Switching Models")
print("-"*70)

class QuestionType(dspy.Signature):
    """Classify question complexity."""
    question = dspy.InputField()
    complexity = dspy.OutputField(desc="'simple' or 'complex'")

class Answer(dspy.Signature):
    """Answer the question."""
    question = dspy.InputField()
    answer = dspy.OutputField()

# Classifier uses GPT-3.5 (fast, cheap)
dspy.settings.configure(lm=gpt35)
classifier = dspy.Predict(QuestionType)

questions = [
    "What is 2+2?",
    "Explain the philosophical implications of quantum entanglement",
]

for question in questions:
    # Classify
    classification = classifier(question=question)
    print(f"\n❓ Question: {question}")
    print(f"   Complexity: {classification.complexity}")
    
    # Use appropriate model
    if classification.complexity == "simple":
        dspy.settings.configure(lm=gpt35)
        print("   🔹 Using GPT-3.5-turbo")
    else:
        # Would use GPT-4 for complex questions
        dspy.settings.configure(lm=gpt35)  # Fallback to 3.5
        print("   🔹 Using GPT-3.5-turbo (GPT-4 commented out)")
    
    answerer = dspy.ChainOfThought(Answer)
    result = answerer(question=question)
    print(f"   ✅ Answer: {result.answer}")

# ============================================================================
# PART 4: Temperature Effects
# ============================================================================

print("\n\n📌 Part 4: Temperature Effects on Output")
print("-"*70)

class CreativeWriter(dspy.Signature):
    """Write a creative story opening."""
    theme = dspy.InputField()
    opening = dspy.OutputField(desc="first paragraph of a story")

theme = "a mysterious door"

print(f"\nTheme: {theme}\n")

# Low temperature (deterministic)
low_temp = dspy.OpenAI(model="gpt-3.5-turbo", api_key=api_key, temperature=0.2)
dspy.settings.configure(lm=low_temp)
deterministic = dspy.Predict(CreativeWriter)

print("🔹 Temperature 0.2 (Deterministic):")
result1 = deterministic(theme=theme)
print(f"{result1.opening}\n")

# High temperature (creative)
high_temp = dspy.OpenAI(model="gpt-3.5-turbo", api_key=api_key, temperature=1.5)
dspy.settings.configure(lm=high_temp)
creative = dspy.Predict(CreativeWriter)

print("🔹 Temperature 1.5 (Creative):")
result2 = creative(theme=theme)
print(f"{result2.opening}")

# ============================================================================
# PART 5: Cost Optimization Strategies
# ============================================================================

print("\n\n📌 Part 5: Cost Optimization")
print("-"*70)

print("""
**Strategy 1: Use Cheaper Models for Simple Tasks**
- Classification: GPT-3.5
- Routing: GPT-3.5
- Final answer: GPT-4 (if needed)

**Strategy 2: Reduce max_tokens**
- Set based on expected output length
- Don't use default if short outputs expected

**Strategy 3: Batch Similar Queries**
- Group questions together
- Process in batches

**Strategy 4: Cache Results**
- Store responses for common queries
- Reuse when possible

**Strategy 5: Use Optimizers Wisely**
- Optimize on small validation set
- Deploy optimized prompts (fewer tokens)

**Approximate Costs (as of 2024)**
- GPT-3.5-turbo: $0.001 / 1K tokens (~$0.50 per 1M words)
- GPT-4: $0.03 / 1K tokens (~$15 per 1M words)
- GPT-4-turbo: $0.01 / 1K tokens (~$5 per 1M words)
""")

# ============================================================================
# PART 6: Model Selection Guide
# ============================================================================

print("\n" + "="*70)
print("🎯 Model Selection Guide")
print("="*70)

guide = """
┌──────────────────────┬──────────────┬──────────────────────┐
│ Use Case             │ Model        │ Why                  │
├──────────────────────┼──────────────┼──────────────────────┤
│ Classification       │ GPT-3.5      │ Fast, cheap, accurate│
│ Simple Q&A           │ GPT-3.5      │ Sufficient quality   │
│ Summarization        │ GPT-3.5      │ Good enough          │
│ Complex Reasoning    │ GPT-4        │ Better logic         │
│ Code Generation      │ GPT-4        │ More reliable        │
│ Creative Writing     │ GPT-4        │ Higher quality       │
│ Bulk Processing      │ GPT-3.5      │ Cost effective       │
│ Critical Accuracy    │ GPT-4        │ Worth the cost       │
└──────────────────────┴──────────────┴──────────────────────┘
"""
print(guide)

# ============================================================================
# PART 7: Configuration Best Practices
# ============================================================================

print("\n" + "="*70)
print("🎓 Configuration Best Practices")
print("="*70)

print("""
1. **Environment Variables**
   - Store API keys in .env files
   - Never hard-code API keys
   - Use different keys for dev/prod

2. **Global vs Local Configuration**
   - Use dspy.settings.configure() for global LM
   - Can override per-module if needed

3. **Error Handling**
   - Wrap LM calls in try-except
   - Handle rate limits gracefully
   - Implement retries for transient errors

4. **Monitoring**
   - Track token usage
   - Monitor costs
   - Log model performance

5. **Testing**
   - Test with different models
   - Validate outputs are consistent
   - Use smaller models for unit tests

Example Configuration Pattern:
""")

# Example: Robust configuration
class ProductionConfig:
    """Production-ready configuration."""
    
    @staticmethod
    def get_lm(model_type="default"):
        api_key = os.getenv("OPENAI_API_KEY")
        
        configs = {
            "default": {
                "model": "gpt-3.5-turbo",
                "temperature": 0.7,
                "max_tokens": 250
            },
            "fast": {
                "model": "gpt-3.5-turbo",
                "temperature": 0.3,
                "max_tokens": 100
            },
            "quality": {
                "model": "gpt-3.5-turbo",  # would be gpt-4 if available
                "temperature": 0.7,
                "max_tokens": 500
            }
        }
        
        config = configs.get(model_type, configs["default"])
        return dspy.OpenAI(api_key=api_key, **config)

print("\nExample usage:")
print("  lm = ProductionConfig.get_lm('fast')")
print("  dspy.settings.configure(lm=lm)")

# ============================================================================
# Summary
# ============================================================================

print("\n" + "="*70)
print("📚 Key Takeaways")
print("="*70)

print("""
✅ Different models have different trade-offs
✅ Temperature controls randomness/creativity
✅ max_tokens affects cost and response length
✅ Switch models dynamically based on task complexity
✅ Monitor costs and optimize for production
✅ Use environment variables for configuration

Next: 04_custom_modules.py - Build your own modules!
""")

print("="*70)
