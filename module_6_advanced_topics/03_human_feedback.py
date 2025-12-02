"""
Module 6: Human-in-the-Loop and Feedback Optimization
=====================================================

Learn how to incorporate human feedback into DSPy systems.

In this file, you'll learn:
- Human-in-the-Loop (HITL) patterns
- Collecting and using human feedback
- Iterative improvement with feedback loops
- Building feedback-driven optimizers
- Production HITL workflows

Run this file: python 03_human_feedback.py
"""

import os
from dotenv import load_dotenv
import dspy
from typing import List, Dict
import json

# Setup
load_dotenv()
lm = dspy.OpenAI(model=os.getenv("OPENAI_MODEL", "gpt-3.5-turbo"), 
                 api_key=os.getenv("OPENAI_API_KEY"))
dspy.settings.configure(lm=lm)

print("="*70)
print("Human-in-the-Loop with DSPy")
print("="*70)

# ============================================================================
# PART 1: What is HITL?
# ============================================================================

print("\n📌 Human-in-the-Loop (HITL)")
print("-"*70)

print("""
**Human-in-the-Loop** means humans actively participate in the AI system:

┌─────────────┐
│    Input    │
└──────┬──────┘
       ▼
┌─────────────┐
│  AI System  │
└──────┬──────┘
       ▼
┌─────────────┐
│   Output    │
└──────┬──────┘
       ▼
┌─────────────┐
│   HUMAN     │ ← Reviews, approves, or corrects
│  FEEDBACK   │
└──────┬──────┘
       ▼
┌─────────────┐
│  Improved   │
│   System    │
└─────────────┘

**Types of HITL:**

1. **Real-time Intervention**
   - Human approves before action taken
   - Used for high-stakes decisions

2. **Feedback Collection**
   - Thumbs up/down on responses
   - Annotations and corrections
   - Used to improve model

3. **Active Learning**
   - System asks human for help on uncertain cases
   - Efficient use of human time

4. **Quality Assurance**
   - Sample checking
   - A/B testing with human judges
""")

# ============================================================================
# PART 2: Simple Feedback Collection
# ============================================================================

print("\n📌 Pattern 1: Simple Feedback Collection")
print("-"*70)

class FeedbackStore:
    """Store for collecting user feedback."""
    
    def __init__(self, filepath="feedback.json"):
        self.filepath = filepath
        self.feedback = []
        self._load()
    
    def _load(self):
        """Load existing feedback."""
        try:
            with open(self.filepath, 'r') as f:
                self.feedback = json.load(f)
        except FileNotFoundError:
            self.feedback = []
    
    def _save(self):
        """Save feedback to file."""
        with open(self.filepath, 'w') as f:
            json.dump(self.feedback, f, indent=2)
    
    def add_feedback(self, query, response, rating, correction=None):
        """Add feedback entry."""
        entry = {
            "query": query,
            "response": response,
            "rating": rating,  # 1-5 or thumbs up/down
            "correction": correction,
        }
        self.feedback.append(entry)
        self._save()
        print(f"✅ Feedback recorded (rating: {rating})")
    
    def get_positive_examples(self):
        """Get examples with good ratings."""
        return [f for f in self.feedback if f['rating'] >= 4]
    
    def get_corrections(self):
        """Get examples where user provided corrections."""
        return [f for f in self.feedback if f['correction'] is not None]

# Create feedback store
feedback_store = FeedbackStore()

# Example: QA system with feedback
class QA(dspy.Signature):
    """Answer questions accurately."""
    question = dspy.InputField()
    answer = dspy.OutputField()

qa_system = dspy.Predict(QA)

# Simulate user interaction
print("\n🎯 Example: QA with Feedback")

question = "What is DSPy?"
answer = qa_system(question=question).answer
print(f"Q: {question}")
print(f"A: {answer}")

# Simulate user feedback
print("\n👤 User feedback: Rating 5/5, helpful answer")
feedback_store.add_feedback(
    query=question,
    response=answer,
    rating=5,
    correction=None
)

# Example with correction
question2 = "What year was Python created?"
answer2 = qa_system(question=question2).answer
print(f"\nQ: {question2}")
print(f"A: {answer2}")

print("\n👤 User feedback: Rating 3/5, corrected to '1991'")
feedback_store.add_feedback(
    query=question2,
    response=answer2,
    rating=3,
    correction="Python was created in 1991 by Guido van Rossum"
)

# ============================================================================
# PART 3: Using Feedback for Optimization
# ============================================================================

print("\n\n📌 Pattern 2: Using Feedback to Improve")
print("-"*70)

print("""
**Feedback → Training Data Pipeline:**

1. Collect user feedback (thumbs up/down)
2. Filter for high-quality examples (rating >= 4)
3. Add user corrections as gold standard
4. Use as training data for optimizer

This creates a **feedback loop** where the system improves over time!
""")

def feedback_to_training_data(feedback_store):
    """Convert feedback into DSPy training examples."""
    trainset = []
    
    # Get positive examples
    for entry in feedback_store.get_positive_examples():
        example = dspy.Example(
            question=entry['query'],
            answer=entry['response']
        ).with_inputs('question')
        trainset.append(example)
    
    # Get corrections (highest quality!)
    for entry in feedback_store.get_corrections():
        if entry['correction']:
            example = dspy.Example(
                question=entry['query'],
                answer=entry['correction']  # Use correction as gold standard
            ).with_inputs('question')
            trainset.append(example)
    
    return trainset

# Convert feedback to training data
trainset = feedback_to_training_data(feedback_store)
print(f"\n✅ Created {len(trainset)} training examples from feedback")

# Use it with an optimizer (conceptual)
print("\n💡 Conceptual: Using feedback for optimization")
print("""
from dspy.teleprompt import BootstrapFewShot

# Define metric based on feedback
def feedback_metric(example, pred):
    # Could use more sophisticated matching
    return example.answer.lower() in pred.answer.lower()

# Optimize using feedback as training data
optimizer = BootstrapFewShot(metric=feedback_metric)
improved_system = optimizer.compile(
    student=qa_system,
    trainset=trainset  # From user feedback!
)
""")

# ============================================================================
# PART 4: Active Learning Pattern
# ============================================================================

print("\n\n📌 Pattern 3: Active Learning")
print("-"*70)

print("""
**Active Learning**: System asks for help on uncertain cases

Instead of labeling everything, humans focus on:
- Low confidence predictions
- Disagreements between models
- Novel/unusual queries
""")

class ActiveLearningQA(dspy.Module):
    """QA system that asks for human help when uncertain."""
    
    def __init__(self, confidence_threshold=0.7):
        super().__init__()
        self.qa = dspy.ChainOfThought(QA)
        self.confidence_threshold = confidence_threshold
    
    def forward(self, question):
        result = self.qa(question=question)
        
        # Simulate confidence (in reality, use multiple models or calibration)
        # For demo, assume short answers are less confident
        confidence = min(0.9, len(result.answer.split()) / 20.0)
        
        if confidence < self.confidence_threshold:
            # Request human input
            print(f"\n   🤔 Low confidence ({confidence:.2f})")
            print(f"   ❓ Suggested answer: {result.answer}")
            print(f"   👤 [Would request human verification here]")
            
            # In production: send to human review queue
            # For now, use original answer
        
        return dspy.Prediction(
            answer=result.answer,
            confidence=confidence,
            needs_review=confidence < self.confidence_threshold
        )

active_qa = ActiveLearningQA(confidence_threshold=0.7)

# Test with questions of varying difficulty
test_questions = [
    "What is 2+2?",  # Easy, short answer
    "Explain the philosophical implications of quantum mechanics on free will",  # Hard, long answer
]

print("\n🧪 Active Learning Demo:")
for q in test_questions:
    print(f"\nQ: {q}")
    result = active_qa(question=q)
    print(f"A: {result.answer}")
    if result.needs_review:
        print("   ⚠️  Flagged for human review")

# ============================================================================
# PART 5: Real-time Approval Pattern
# ============================================================================

print("\n\n📌 Pattern 4: Real-time Human Approval")
print("-"*70)

class HumanApprovedAgent(dspy.Module):
    """Agent that requires human approval before taking action."""
    
    def __init__(self):
        super().__init__()
        self.planner = dspy.ChainOfThought("task -> action_plan")
    
    def forward(self, task, auto_approve=False):
        # Generate plan
        plan = self.planner(task=task)
        
        print(f"\n📋 Proposed Plan:")
        print(f"{plan.action_plan}")
        
        if not auto_approve:
            # In production: wait for human approval via UI
            print("\n👤 [Waiting for human approval...]")
            # approval = get_human_approval()  # Would be async in real system
            approval = True  # Simulated
            
            if not approval:
                return dspy.Prediction(
                    executed=False,
                    result="Plan rejected by human"
                )
        
        print("✅ Plan approved, executing...")
        
        # Execute (simulated)
        return dspy.Prediction(
            executed=True,
            result=f"Executed: {plan.action_plan}"
        )

agent = HumanApprovedAgent()

print("\n🤖 Agent Demo (simulated):")
task = "Send email to all customers about the new product"
result = agent(task=task, auto_approve=True)  # auto_approve for demo
print(f"\nResult: {result.result}")

# ============================================================================
# PART 6: Feedback-Driven Metrics
# ============================================================================

print("\n\n📌 Pattern 5: Using Feedback as Metrics")
print("-"*70)

print("""
**Human Feedback as Optimization Signal:**

Instead of hard-coded metrics, use human judgments:

```python
class HumanFeedbackMetric:
    def __init__(self, feedback_store):
        self.feedback_store = feedback_store
    
    def __call__(self, example, prediction):
        # Look up human feedback for this example
        feedback = self.feedback_store.get_feedback(
            query=example.question
        )
        
        if feedback:
            return feedback['rating'] / 5.0  # Normalize to 0-1
        
        # No feedback yet, return neutral
        return 0.5

# Use in optimizer
metric = HumanFeedbackMetric(feedback_store)
optimizer = BootstrapFewShot(metric=metric)
```

This creates a **direct feedback loop**: 
Human ratings → Metric → Optimization → Better responses
""")

# ============================================================================
# PART 7: Production HITL Workflow
# ============================================================================

print("\n" + "="*70)
print("🎓 Production HITL Workflow")
print("="*70)

print("""
**Best Practice Production Setup:**

1. **Deploy AI System**
   ├─ Serve predictions to users
   └─ Log all inputs/outputs

2. **Collect Feedback**
   ├─ Thumbs up/down buttons
   ├─ Correction interface
   ├─ Report problem button
   └─ Periodic surveys

3. **Review Queue**
   ├─ Low confidence predictions
   ├─ Flagged by users
   ├─ Random sampling (QA)
   └─ Human reviewers label/correct

4. **Weekly Optimization**
   ├─ Aggregate feedback from past week
   ├─ Convert to training examples 
   ├─ Run optimizer
   ├─ Evaluate on test set
   └─ Deploy if better

5. **Monitoring**
   ├─ Track feedback rates
   ├─ Monitor rejection rates
   ├─ A/B test improvements
   └─ Alert on quality drops

**Tools to Use:**
- Database for feedback storage (PostgreSQL)
- Review interface (Internal tool or Label Studio)
- Metrics dashboard (Grafana, Metabase)
- A/B testing framework
- Continuous training pipeline
""")

# ============================================================================
# PART 8: RLHF in DSPy Context
# ============================================================================

print("\n📌 RLHF (Reinforcement Learning from Human Feedback)")
print("-"*70)

print("""
**Traditional RLHF** (like ChatGPT):
1. Pre-train base model
2. Collect human preference data (A vs B ranking)
3. Train reward model to predict human preferences
4. Use RL (PPO) to optimize model based on reward

**DSPy's Approach** (simpler, more practical):
1. Collect human feedback on outputs
2. Use feedback to create training data
3. Optimize prompts or fine-tune with that data
4. Iterate based on continued feedback

DSPy doesn't require:
❌ Training a separate reward model
❌ Complex RL algorithms (PPO, etc.)
❌ Extensive compute infrastructure

DSPy provides:
✅ Simple feedback collection patterns
✅ Direct use of feedback in optimizers
✅ Iterative improvement loops
✅ Works with any model (even APIs)

**When to use traditional RLHF:**
- Training foundation models
- Need fine-grained preference learning
- Have ML infrastructure + team

**When to use DSPy's approach:**
- Application-level optimization
- Quick iteration cycles
- Limited ML infrastructure
- Using API-based models
""")

# ============================================================================
# Summary
# ============================================================================

print("\n" + "="*70)
print("📚 Key Takeaways")
print("="*70)

print("""
✅ HITL = Humans actively improve AI systems
✅ Feedback collection → Training data → Optimization
✅ Active learning focuses human effort efficiently
✅ Real-time approval for high-stakes decisions
✅ Use human feedback as optimization metrics
✅ Weekly optimization cycles work well in production
✅ DSPy's HITL is simpler than traditional RLHF
✅ Continuous improvement through feedback loops

**Practical Workflow:**
1. Deploy system with feedback UI
2. Collect ratings + corrections
3. Weekly: convert feedback to training data
4. Optimize system with new data
5. Deploy improved version
6. Repeat!

This completes Module 6! You now know:
- Building AI agents with ReAct
- Fine-tuning vs prompt optimization
- Human-in-the-loop patterns
""")

print("="*70)
