"""
Module 3: DSPy Optimizers - Automatic Improvement
=================================================

Learn how DSPy optimizers automatically improve your programs.

This file covers:
- What optimizers do
- BootstrapFewShot optimizer
- Compiling programs
- Measuring improvement

Run this file: python 02_optimizers_intro.py
"""

import os
from dotenv import load_dotenv
import dspy
from dspy.teleprompt import BootstrapFewShot

# Setup
load_dotenv()
lm = dspy.OpenAI(model=os.getenv("OPENAI_MODEL", "gpt-3.5-turbo"), 
                 api_key=os.getenv("OPENAI_API_KEY"))
dspy.settings.configure(lm=lm)

print("="*70)
print("DSPy Optimizers - Automatic Program Improvement")
print("="*70)

# ============================================================================
# PART 1: Understanding Optimizers
# ============================================================================

print("\n📌 What Do Optimizers Do?")
print("-"*70)

print("""
DSPy Optimizers automatically improve your programs by:

1. **Generating Better Prompts**
   - Optimize instruction text
   - Add helpful context
   
2. **Creating Few-Shot Examples**
   - Find effective demonstrations
   - Select diverse, high-quality examples
   
3. **Tuning Parameters**
   - Adjust temperature, top_p, etc.
   - Find optimal configurations

Common Optimizers:
- BootstrapFewShot: Generate few-shot examples
- MIPROv2: Optimize instructions + examples
- BayesianOptimizer: Hyperparameter tuning
- SignatureOptimizer: Improve signature descriptions
""")

# ============================================================================
# PART 2: Basic Example - Question Answering
# ============================================================================

print("\n📌 Example: Optimizing a QA System")
print("-"*70)

class QuestionAnswer(dspy.Signature):
    """Answer questions accurately."""
    question = dspy.InputField()
    answer = dspy.OutputField(desc="short accurate answer")

# Basic program (before optimization)
basic_qa = dspy.Predict(QuestionAnswer)

# Create training data
trainset = [
    dspy.Example(question="What is the capital of France?", answer="Paris").with_inputs("question"),
    dspy.Example(question="Who wrote Romeo and Juliet?", answer="William Shakespeare").with_inputs("question"),
    dspy.Example(question="What is 2+2?", answer="4").with_inputs("question"),
    dspy.Example(question="What is the largest planet?", answer="Jupiter").with_inputs("question"),
]

# Define a metric
def exact_match_metric(example, pred, trace=None):
    """Check if prediction matches expected answer."""
    return example.answer.strip().lower() == pred.answer.strip().lower()

# Create optimizer
print("\n🔧 Creating BootstrapFewShot optimizer...")
optimizer = BootstrapFewShot(
    metric=exact_match_metric,
    max_bootstrapped_demos=2  # Number of examples to generate
)

# Optimize the program
print("🚀 Optimizing program...")
print("   This will run the program on training data and learn from it...")

optimized_qa = optimizer.compile(
    student=dspy.Predict(QuestionAnswer),
    trainset=trainset
)

print("✅ Optimization complete!")

# Test both versions
test_question = "What is the smallest prime number?"

print(f"\n📝 Test Question: {test_question}")

result_basic = basic_qa(question=test_question)
print(f"\n🔹 Basic version: {result_basic.answer}")

result_optimized = optimized_qa(question=test_question)
print(f"🔹 Optimized version: {result_optimized.answer}")

# ============================================================================
# PART 3: How Optimization Works
# ============================================================================

print("\n\n📌 How BootstrapFewShot Works")
print("-"*70)

print("""
Step-by-step process:

1. **Bootstrap**: Run program on training examples
   - Collect successful executions
   - Keep traces that pass the metric
   
2. **Select Demos**: Choose best examples
   - Diverse examples preferred
   - High-quality outputs only
   
3. **Create Few-Shot Prompts**: Add demos to program
   - Automatically format examples
   - Insert at appropriate locations
   
4. **Return Optimized Program**: 
   - Same interface, better performance
   - Can be saved and reused
""")

# ============================================================================
# PART 4: Measuring Improvement
# ============================================================================

print("\n📌 Measuring Improvement")
print("-"*70)

# Create a validation set (different from training)
valset = [
    dspy.Example(question="What is the capital of Japan?", answer="Tokyo").with_inputs("question"),
    dspy.Example(question="Who painted the Mona Lisa?", answer="Leonardo da Vinci").with_inputs("question"),
]

def evaluate(program, dataset, metric):
    """Evaluate program on dataset."""
    total = 0
    correct = 0
    
    for example in dataset:
        pred = program(question=example.question)
        if metric(example, pred):
            correct += 1
        total += 1
    
    return correct / total if total > 0 else 0

print("\nEvaluating on validation set...")
basic_score = evaluate(basic_qa, valset, exact_match_metric)
optimized_score = evaluate(optimized_qa, valset, exact_match_metric)

print(f"\n📊 Results:")
print(f"   Basic version: {basic_score*100:.1f}% accuracy")
print(f"   Optimized version: {optimized_score*100:.1f}% accuracy")
print(f"   Improvement: {(optimized_score - basic_score)*100:.1f} percentage points")

# ============================================================================
# PART 5: Saving and Loading Optimized Programs
# ============================================================================

print("\n\n📌 Saving Optimized Programs")
print("-"*70)

print("""
You can save optimized programs to reuse later:

```python
# Save
optimized_qa.save("optimized_qa.json")

# Load
loaded_qa = dspy.Predict(QuestionAnswer)
loaded_qa.load("optimized_qa.json")
```

This saves:
- Optimized prompts
- Few-shot examples
- All learned parameters

Benefits:
- No need to re-optimize
- Deploy to production
- Version control for prompts
""")

# ============================================================================
# Summary
# ============================================================================

print("\n" + "="*70)
print("📚 Key Takeaways")
print("="*70)

print("""
✅ Optimizers automatically improve DSPy programs
✅ BootstrapFewShot generates few-shot examples
✅ Metrics guide the optimization process
✅ Optimized programs can be saved and reused
✅ Always evaluate on held-out validation data

Next: 03_few_shot_learning.py - Deep dive into few-shot learning!
""")

print("="*70)
