"""
Module 2: Chain of Thought - Think Before You Answer
=====================================================

Learn how ChainOfThought improves accuracy through step-by-step reasoning.

In this file, you'll learn:
- How ChainOfThought works
- When to use it vs simple Predict
- How to access reasoning traces
- ChainOfThoughtWithHint for guided reasoning

Run this file: python 02_chain_of_thought.py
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
print("Chain of Thought - Teaching LLMs to Think")
print("="*70)

# ============================================================================
# PART 1: Simple Predict vs Chain of Thought
# ============================================================================

print("\n📌 Part 1: Predict vs ChainOfThought Comparison")
print("-"*70)

class MathProblem(dspy.Signature):
    """Solve math word problems."""
    problem = dspy.InputField()
    answer = dspy.OutputField(desc="numerical answer")

# Create both versions
simple_predictor = dspy.Predict(MathProblem)
cot_predictor = dspy.ChainOfThought(MathProblem)

# Test with a problem that benefits from reasoning
problem = "Sarah has 3 times as many apples as Tom. Tom has 8 apples. How many apples does Sarah have?"

print(f"\nProblem: {problem}\n")

# Simple predict - no reasoning shown
print("🔹 Using dspy.Predict (no reasoning):")
simple_result = simple_predictor(problem=problem)
print(f"   Answer: {simple_result.answer}")

# Chain of Thought - shows reasoning
print("\n🔹 Using dspy.ChainOfThought (with reasoning):")
cot_result = cot_predictor(problem=problem)
print(f"   Reasoning: {cot_result.rationale}")
print(f"   Answer: {cot_result.answer}")

print("\n💡 Notice how CoT shows its work!")

# ============================================================================
# PART 2: Complex Reasoning Benefits
# ============================================================================

print("\n\n📌 Part 2: Where ChainOfThought Shines")
print("-"*70)

class LogicPuzzle(dspy.Signature):
    """Solve logic puzzles step by step."""
    puzzle = dspy.InputField()
    solution = dspy.OutputField(desc="the answer with explanation")

cot_logic = dspy.ChainOfThought(LogicPuzzle)

puzzle = """
Three friends - Alice, Bob, and Carol - each have a different pet: a dog, a cat, and a bird.
- Alice doesn't have the bird
- Bob is allergic to cats
- Carol doesn't have the dog
Who has which pet?
"""

print(f"Puzzle:\n{puzzle}")
result = cot_logic(puzzle=puzzle)
print(f"\nReasoning:\n{result.rationale}")
print(f"\nSolution:\n{result.solution}")

# ============================================================================
# PART 3: Accessing Reasoning Traces
# ============================================================================

print("\n\n📌 Part 3: Working with Reasoning Traces")
print("-"*70)

class FactCheck(dspy.Signature):
    """Verify if a statement is true or false."""
    statement = dspy.InputField()
    verdict = dspy.OutputField(desc="'True' or 'False'")
    explanation = dspy.OutputField(desc="why this verdict was reached")

fact_checker = dspy.ChainOfThought(FactCheck)

statements = [
    "The Earth is flat",
    "Python was created in the 1990s",
    "The Eiffel Tower is in London",
]

for statement in statements:
    result = fact_checker(statement=statement)
    print(f"\n📝 Statement: {statement}")
    print(f"   Reasoning: {result.rationale}")
    print(f"   Verdict: {result.verdict}")
    print(f"   Explanation: {result.explanation}")

# ============================================================================
# PART 4: ChainOfThoughtWithHint - Guided Reasoning
# ============================================================================

print("\n\n📌 Part 4: ChainOfThoughtWithHint - Guided Reasoning")
print("-"*70)

class TrickyQuestion(dspy.Signature):
    """Answer tricky questions that often have misleading obvious answers."""
    question = dspy.InputField()
    answer = dspy.OutputField()

# Without hint
cot_no_hint = dspy.ChainOfThought(TrickyQuestion)

# With hint
cot_with_hint = dspy.ChainOfThoughtWithHint(TrickyQuestion)

tricky_q = "What is the capital of Australia?"

print(f"\nQuestion: {tricky_q}")

print("\n🔹 Without Hint:")
result_no_hint = cot_no_hint(question=tricky_q)
print(f"   Answer: {result_no_hint.answer}")

print("\n🔹 With Hint ('It's not Sydney'):")
result_with_hint = cot_with_hint(
    question=tricky_q, 
    hint="It's not Sydney or Melbourne"
)
print(f"   Reasoning: {result_with_hint.rationale}")
print(f"   Answer: {result_with_hint.answer}")

# ============================================================================
# PART 5: Multi-Signature: The "rationale" Field
# ============================================================================

print("\n\n📌 Part 5: Understanding the 'rationale' Field")
print("-"*70)

# When you use ChainOfThought, it automatically adds a 'rationale' field
# You can also manually add it to your Signature

class ExplainedQA(dspy.Signature):
    """Answer questions with explanation."""
    question = dspy.InputField()
    rationale = dspy.OutputField(desc="step-by-step reasoning")
    answer = dspy.OutputField(desc="final answer")

# Even with Predict, the rationale field will be filled
explained = dspy.Predict(ExplainedQA)

question = "Why is the sky blue?"
result = explained(question=question)
print(f"\nQuestion: {question}")
print(f"Rationale: {result.rationale}")
print(f"Answer: {result.answer}")

print("\n💡 You can manually include 'rationale' in any Signature!")

# ============================================================================
# PART 6: Performance Comparison
# ============================================================================

print("\n\n📌 Part 6: When to Use Each Approach")
print("-"*70)

comparison_table = """
┌─────────────────────┬──────────┬──────────┬──────────────┐
│ Task Type           │ Predict  │ CoT      │ Recommended  │
├─────────────────────┼──────────┼──────────┼──────────────┤
│ Simple Q&A          │ ⚡Fast  │ ⚡Slow  │ Predict      │
│ Classification      │ ⚡Fast  │ ⚡Slow  │ Predict      │
│ Math Problems       │ ❌Poor  │ ✅Good  │ CoT          │
│ Logic Puzzles       │ ❌Poor  │ ✅Good  │ CoT          │
│ Multi-step Tasks    │ ❌Poor  │ ✅Good  │ CoT          │
│ Requires Debugging  │ ❌Hard  │ ✅Easy  │ CoT          │
└─────────────────────┴──────────┴──────────┴──────────────┘
"""
print(comparison_table)

# ============================================================================
# PART 7: Best Practices
# ============================================================================

print("\n" + "="*70)
print("🎓 ChainOfThought Best Practices")
print("="*70)

print("""
1. **Use CoT for Complex Reasoning**
   - Math, logic, multi-step problems
   - When you need to debug the LM's thinking
   
2. **Use Predict for Simple Tasks**
   - Direct Q&A, classification
   - When speed matters more than precision
   
3. **Leverage the Rationale**
   - Debug incorrect answers by reading reasoning
   - Use rationale to build few-shot examples
   - Filter bad outputs based on reasoning quality
   
4. **Use Hints Wisely**
   - Guide away from common mistakes
   - Provide domain-specific context
   - Don't over-constrain creativity
   
5. **Compose with Other Modules**
   - Use CoT for critical reasoning steps
   - Use Predict for simple auxiliary tasks
   - Build pipelines mixing both
""")

# ============================================================================
# Example: Building a Two-Step Pipeline
# ============================================================================

print("\n" + "="*70)
print("Example: Two-Step Pipeline")
print("="*70)

class ProblemAnalysis(dspy.Signature):
    """Analyze what type of problem this is."""
    problem = dspy.InputField()
    problem_type = dspy.OutputField(desc="'math', 'logic', 'factual', or 'creative'")

class SolveWithStrategy(dspy.Signature):
    """Solve the problem using the appropriate strategy."""
    problem = dspy.InputField()
    problem_type = dspy.InputField()
    solution = dspy.OutputField()

# Step 1: Quick classification (Predict)
classifier = dspy.Predict(ProblemAnalysis)

# Step 2: Thoughtful solving (CoT)
solver = dspy.ChainOfThought(SolveWithStrategy)

problem = "If a train leaves Chicago at 2 PM traveling 60 mph, and another leaves New York at 3 PM traveling 80 mph, when will they meet?"

print(f"\nProblem: {problem}\n")

# Classification
classification = classifier(problem=problem)
print(f"📊 Classification: {classification.problem_type}")

# Solving
solution = solver(problem=problem, problem_type=classification.problem_type)
print(f"\n🧠 Reasoning:\n{solution.rationale}")
print(f"\n✅ Solution:\n{solution.solution}")

print("\n" + "="*70)
print("\n✨ Ready for more? Continue to 03_different_backends.py")
print("="*70)
