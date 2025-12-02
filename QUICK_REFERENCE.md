# DSPy Quick Reference Guide

A quick reference for common DSPy patterns and syntax.

## 🚀 Setup

```python
import os
from dotenv import load_dotenv
import dspy

load_dotenv()
lm = dspy.OpenAI(
    model="gpt-3.5-turbo",
    api_key=os.getenv("OPENAI_API_KEY"),
    max_tokens=250
)
dspy.settings.configure(lm=lm)
```

## 📝 Signatures

### Inline Signature
```python
predictor = dspy.Predict("question -> answer")
```

### Class-Based Signature
```python
class QA(dspy.Signature):
    """Answer questions accurately."""
    question = dspy.InputField()
    answer = dspy.OutputField(desc="short answer")

predictor = dspy.Predict(QA)
```

### Multiple Fields
```python
class Sentiment(dspy.Signature):
    text = dspy.InputField()
    sentiment = dspy.OutputField()
    confidence = dspy.OutputField()
    reasoning = dspy.OutputField()
```

## 🔧 Modules

### Predict (Simple)
```python
simple = dspy.Predict(QA)
result = simple(question="What is Python?")
```

### ChainOfThought
```python
cot = dspy.ChainOfThought(QA)
result = cot(question="Explain recursion")
# Access: result.rationale, result.answer
```

### Custom Module
```python
class MyModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.step1 = dspy.Predict(Signature1)
        self.step2 = dspy.ChainOfThought(Signature2)
    
    def forward(self, **kwargs):
        result1 = self.step1(**kwargs)
        result2 = self.step2(input=result1.output)
        return result2
```

## 🎯 Optimization

### Define Metric
```python
def exact_match(example, pred, trace=None):
    return example.answer == pred.answer
```

### Create Training Data
```python
trainset = [
    dspy.Example(question="Q1", answer="A1").with_inputs("question"),
    dspy.Example(question="Q2", answer="A2").with_inputs("question"),
]
```

### Optimize
```python
from dspy.teleprompt import BootstrapFewShot

optimizer = BootstrapFewShot(metric=exact_match, max_bootstrapped_demos=3)
optimized = optimizer.compile(student=my_program, trainset=trainset)
```

## 📚 RAG Pattern

```python
class RAG(dspy.Module):
    def __init__(self, retriever):
        super().__init__()
        self.retriever = retriever
        self.generator = dspy.ChainOfThought("context, question -> answer")
    
    def forward(self, question):
        context = self.retriever(question)
        return self.generator(context=context, question=question)
```

## 💡 Common Patterns

### Error Handling
```python
try:
    result = predictor(question=q)
except Exception as e:
    # Handle error
    result = fallback_predictor(question=q)
```

### Model Switching
```python
# Use cheaper model for simple tasks
dspy.settings.configure(lm=gpt35)
classification = classifier(text=text)

# Use better model for complex tasks
if classification.complexity == "high":
    dspy.settings.configure(lm=gpt4)
```

### Validation
```python
result = predictor(question=q)
if not result.answer or len(result.answer) < 5:
    # Retry or handle
    result = predictor(question=q)
```

## 🎨 Field Types

```python
# Basic types
answer: str = dspy.OutputField()
count: int = dspy.OutputField()
is_valid: bool = dspy.OutputField()

# Lists
items: list[str] = dspy.OutputField()

# Descriptions
answer = dspy.OutputField(desc="concise answer in 1-2 sentences")
```

## 🔑 Key Commands

| Task | Command |
|------|---------|
| Install | `pip install dspy-ai` |
| Run example | `python module_1_basics/02_first_program.py` |
| Configure LM | `dspy.settings.configure(lm=my_lm)` |
| Save program | `program.save("program.json")` |
| Load program | `program.load("program.json")` |

---

**Keep this handy while coding with DSPy!** 📌
