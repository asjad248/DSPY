"""
Module 6: Fine-Tuning Language Models with DSPy
===============================================

Learn how to fine-tune smaller language models using DSPy optimizers.

In this file, you'll learn:
- Why fine-tune instead of just prompting
- DSPy optimizers that support fine-tuning
- Fine-tuning smaller models for specific tasks
- Comparing prompt optimization vs fine-tuning
- When to use each approach

Run this file: python 02_fine_tuning.py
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
print("Fine-Tuning Language Models with DSPy")
print("="*70)

# ============================================================================
# PART 1: Why Fine-Tune?
# ============================================================================

print("\n📌 Why Fine-Tune Language Models?")
print("-"*70)

print("""
**Prompt Engineering vs Fine-Tuning**

┌─────────────────┬────────────────┬─────────────────┐
│ Aspect          │ Prompting      │ Fine-Tuning     │
├─────────────────┼────────────────┼─────────────────┤
│ Cost/Query      │ Higher         │ Lower           │
│ Latency         │ Slower         │ Faster          │
│ Setup Time      │ Minutes        │ Hours/Days      │
│ Customization   │ Limited        │ Deep            │
│ Model Size      │ Any            │ Need access     │
│ Data Required   │ Few examples   │ 100s-1000s      │
└─────────────────┴────────────────┴─────────────────┘

**When to Fine-Tune:**
✅ High-volume production use cases
✅ Need faster responses
✅ Want to use smaller/cheaper models
✅ Have quality training data (100+ examples)
✅ Task-specific performance is critical
✅ Need to distill knowledge from larger models

**When to Stick with Prompting:**
✅ Low-volume use cases
✅ Rapid prototyping
✅ Limited training data
✅ Requirements change frequently
✅ Using closed-source models (GPT-4, Claude)
""")

# ============================================================================
# PART 2: DSPy's Approach to Fine-Tuning
# ============================================================================

print("\n\n📌 DSPy's Fine-Tuning Philosophy")
print("-"*70)

print("""
DSPy optimizers can work in THREE modes:

1. **Prompt Optimization** (BootstrapFewShot, MIPRO)
   - Improves prompts/instructions
   - Works with any model (including closed-source)
   - Fast to run

2. **Fine-Tuning** (BootstrapFinetune)
   - Updates model weights
   - Requires access to model for training
   - Slower but better long-term performance

3. **Hybrid** (MIPRO + Fine-tuning)
   - Optimize prompts first
   - Then fine-tune with optimized prompts
   - Best of both worlds

DSPy treats fine-tuning as just another optimizer!
""")

# ============================================================================
# PART 3: Example - Task Setup
# ============================================================================

print("\n📌 Example Task: Sentiment Classification")
print("-"*70)

# Define our task
class SentimentAnalysis(dspy.Signature):
    """Classify the sentiment of text."""
    text = dspy.InputField()
    sentiment = dspy.OutputField(desc="'positive', 'negative', or 'neutral'")

# Create training data
trainset = [
    dspy.Example(text="I absolutely love this product!", sentiment="positive").with_inputs("text"),
    dspy.Example(text="This is the worst experience ever.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="It's okay, nothing special.", sentiment="neutral").with_inputs("text"),
    dspy.Example(text="Fantastic! Highly recommend!", sentiment="positive").with_inputs("text"),
    dspy.Example(text="Terrible quality, waste of money.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="Average product, does the job.", sentiment="neutral").with_inputs("text"),
    dspy.Example(text="Best purchase I've ever made!", sentiment="positive").with_inputs("text"),
    dspy.Example(text="Disappointed and frustrated.", sentiment="negative").with_inputs("text"),
]

print(f"\n✅ Created {len(trainset)} training examples")

# ============================================================================
# PART 4: Approach 1 - Prompt Optimization
# ============================================================================

print("\n\n📌 Approach 1: Prompt Optimization (BootstrapFewShot)")
print("-"*70)

from dspy.teleprompt import BootstrapFewShot

# Define metric
def sentiment_metric(example, pred, trace=None):
    """Check if predicted sentiment matches expected."""
    return example.sentiment.lower() == pred.sentiment.lower()

# Create program
sentiment_program = dspy.Predict(SentimentAnalysis)

# Optimize with BootstrapFewShot
print("\n🔧 Optimizing prompts with BootstrapFewShot...")
optimizer = BootstrapFewShot(
    metric=sentiment_metric,
    max_bootstrapped_demos=3,
    max_labeled_demos=3
)

optimized_program = optimizer.compile(
    student=sentiment_program,
    trainset=trainset[:6],  # Use first 6 for training
)

print("✅ Prompt optimization complete!")

# Test it
test_texts = [
    "Amazing experience, will buy again!",
    "Not worth the price at all.",
]

print("\n📊 Testing Optimized Prompt Version:")
for text in test_texts:
    result = optimized_program(text=text)
    print(f"   '{text}' → {result.sentiment}")

# ============================================================================
# PART 5: Approach 2 - Conceptual Fine-Tuning
# ============================================================================

print("\n\n📌 Approach 2: Fine-Tuning (Conceptual)")
print("-"*70)

print("""
**Note**: Actual fine-tuning requires:
- Access to a trainable model (open-source like Llama, Mistral)
- GPU resources for training
- Larger training dataset (100+ examples)

**Conceptual Code** (requires open-source model setup):

```python
from dspy.teleprompt import BootstrapFinetune

# Setup trainable model
trainable_lm = dspy.HFModel(
    model='meta-llama/Llama-2-7b-hf',  # Open-source model
    device='cuda'  # Requires GPU
)
dspy.settings.configure(lm=trainable_lm)

# Create fine-tuning optimizer
finetuner = BootstrapFinetune(
    metric=sentiment_metric,
    num_threads=4
)

# This trains the model weights
finetuned_program = finetuner.compile(
    student=sentiment_program,
    trainset=large_trainset,  # Need many examples
    teacher=None,  # Or use a better model as teacher
)

# Save the fine-tuned model
finetuned_program.save('sentiment_finetuned.json')
```

**What happens during fine-tuning:**
1. Generate training examples from your dataset
2. Convert to fine-tuning format (input-output pairs)
3. Train model weights using those examples
4. Save the updated model
""")

# ============================================================================
# PART 6: Distillation - Learning from Larger Models
# ============================================================================

print("\n📌 Distillation: Smaller Models Learning from Larger Ones")
print("-"*70)

print("""
**Knowledge Distillation Pattern:**

┌──────────────┐
│   GPT-4      │  (Teacher - expensive, smart)
│  (Teacher)   │
└──────┬───────┘
       │ Generate high-quality examples
       ▼
┌──────────────┐
│  Training    │  Collect GPT-4's responses
│  Data        │
└──────┬───────┘
       │ Use to train
       ▼
┌──────────────┐
│  Llama-2-7B  │  (Student - cheap, fast)
│  (Student)   │
└──────────────┘

**Benefits:**
✅ Student runs faster and cheaper
✅ Student learns teacher's capabilities
✅ Can deploy student for production
✅ Keep teacher for edge cases

**DSPy makes this easy:**

```python
# Teacher (expensive, smart)
teacher_lm = dspy.OpenAI(model='gpt-4')
dspy.settings.configure(lm=teacher_lm)
teacher_program = dspy.ChainOfThought(ComplexTask)

# Generate training data with teacher
teacher_outputs = []
for example in unlabeled_data:
    output = teacher_program(**example.inputs())
    teacher_outputs.append(output)

# Student (cheap, fast - needs fine-tuning)
student_lm = dspy.HFModel('llama-2-7b')
dspy.settings.configure(lm=student_lm)

# Fine-tune student on teacher's outputs
finetuner = BootstrapFinetune(metric=my_metric)
student_program = finetuner.compile(
    student=dspy.Predict(ComplexTask),
    trainset=teacher_outputs
)
```
""")

# ============================================================================
# PART 7: Practical Comparison
# ============================================================================

print("\n📌 Practical Comparison")
print("-"*70)

comparison = """
**Scenario: Sentiment Analysis at Scale**

Option A: GPT-3.5 with Prompting
  - Cost: $0.001 per request = $1,000 for 1M requests
  - Latency: ~800ms per request
  - Setup: 1 hour
  - Quality: Good

Option B: Fine-tuned Llama-2-7B
  - Cost: $0.0001 per request = $100 for 1M requests
  - Latency: ~150ms per request
  - Setup: 2 days (data + training)
  - Quality: Excellent (specialized)
  - Initial cost: $50-100 for fine-tuning

**ROI Calculation:**
At 1M+ requests/month: Fine-tuning pays off
At <100K requests/month: Prompting is better
"""
print(comparison)

# ============================================================================
# PART 8: Common Fine-Tuning Patterns
# ============================================================================

print("\n" + "="*70)
print("🎓 Common Fine-Tuning Patterns")
print("="*70)

print("""
**Pattern 1: Task Specialization**
- Take general model
- Fine-tune for specific task (legal docs, medical, code)
- Deploy specialized model

**Pattern 2: Style Transfer**
- Teach model to write in specific style
- Corporate tone, casual, technical, etc.
- Consistent brand voice

**Pattern 3: Domain Adaptation**
- General model doesn't know domain terms
- Fine-tune on domain-specific data
- Better performance on specialized vocabulary

**Pattern 4: Efficiency Optimization**
- Start with large model (GPT-4)
- Collect quality outputs
- Fine-tune small model to mimic
- Deploy small model for cost savings

**Pattern 5: Multilingual Transfer**
- Model weak in target language
- Fine-tune on translated examples
- Improve non-English performance
""")

# ============================================================================
# PART 9: DSPy Optimizers Summary
# ============================================================================

print("\n" + "="*70)
print("📚 DSPy Optimizers Overview")
print("="*70)

print("""
**Optimizer Types:**

1. **BootstrapFewShot**
   - Generates few-shot examples
   - Improves prompts
   - Works with any model
   - Fast (<1 hour)

2. **MIPRO** (Multi-prompt Instruction Proposal)
   - Optimizes instructions AND examples
   - Best prompt optimizer
   - Works with any model
   - Medium speed (1-4 hours)

3. **BootstrapFinetune**
   - Fine-tunes model weights
   - Needs trainable model
   - Best quality
   - Slow (hours to days)

4. **Ensemble**
   - Combines multiple programs
   - Better accuracy through diversity
   - Higher cost per request

5. **SignatureOptimizer**
   - Optimizes signature descriptions
   - Automatic instruction generation
   - Quick wins
""")

# ============================================================================
# Summary
# ============================================================================

print("\n" + "="*70)
print("📚 Key Takeaways")
print("="*70)

print("""
✅ Fine-tuning = Better performance + Lower costs at scale
✅ Prompting = Faster iteration + Works with any model
✅ DSPy treats both as optimization problems
✅ Use BootstrapFewShot for prompt optimization
✅ Use BootstrapFinetune for model weight optimization
✅ Distillation: Train small models from large ones
✅ ROI matters: Fine-tune only if request volume justifies it

**Decision Tree:**
- High volume (>100K/month) + Have data → Fine-tune
- Low volume or rapid changes → Prompt engineering
- Need best quality → GPT-4 with prompting
- Need best efficiency → Fine-tuned small model

Next: 03_human_feedback.py - Learn about HITL optimization!
""")

print("="*70)
