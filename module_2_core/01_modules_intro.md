# Module 2: DSPy Modules - Core Components

Welcome to Module 2! Now that you understand Signatures, it's time to explore DSPy **Modules** - the different ways to execute signatures.

## 🎯 Learning Objectives

After completing this module, you will:

- ✅ Understand what DSPy Modules are and why they matter
- ✅ Know when to use Predict vs ChainOfThought vs other modules
- ✅ Create custom modules for specialized tasks
- ✅ Compose multiple modules into pipelines
- ✅ Work with different language model backends

## 📖 What Are DSPy Modules?

**Signatures** define **WHAT** you want (the input→output transformation).

**Modules** define **HOW** to achieve it (the prompting strategy).

Think of it this way:
- **Signature**: "Translate English to Spanish"
- **Module**: The strategy (simple prompt vs. think-step-by-step vs. validate-then-answer)

## 🔧 Built-in DSPy Modules

### 1. `dspy.Predict` - Simple Prediction

The most basic module. Directly prompts the LM for outputs.

```python
class QA(dspy.Signature):
    question = dspy.InputField()
    answer = dspy.OutputField()

predictor = dspy.Predict(QA)
response = predictor(question="What is 2+2?")
```

**Use when**:
- Simple, straightforward tasks
- You don't need reasoning traces
- Speed is important

### 2. `dspy.ChainOfThought` - Think Before Answering

Adds an intermediate reasoning step. The LM thinks through the problem before providing the final answer.

```python
cot = dspy.ChainOfThought(QA)
response = cot(question="If I have 5 apples and buy 3 more, how many apples do I have?")
# response.rationale contains the reasoning
# response.answer contains the final answer
```

**Use when**:
- Complex reasoning is needed
- You want to see the LM's thought process
- Accuracy is more important than speed

### 3. `dspy.ChainOfThoughtWithHint` - Guided Reasoning

Like ChainOfThought but with hints to guide the reasoning.

```python
cot_hint = dspy.ChainOfThoughtWithHint(QA)
response = cot_hint(
    question="What's the capital of Australia?",
    hint="It's not Sydney"
)
```

**Use when**:
- You want to provide additional context
- Guiding the reasoning process
- Avoiding common mistakes

### 4. `dspy.ReAct` - Reasoning and Acting

Iteratively reasons and takes actions (like tool use or retrieval).

```python
react = dspy.ReAct(signature)
# Alternates between reasoning and action steps
```

**Use when**:
- Multi-step problems requiring tool use
- Need to retrieve information dynamically
- Building agents

### 5. `dspy.ProgramOfThought` - Code-Based Reasoning

Generates and executes Python code to solve problems.

```python
pot = dspy.ProgramOfThought(MathProblem)
# Generates code to compute the answer
```

**Use when**:
- Mathematical computations
- Symbolic reasoning
- You want deterministic calculation steps

## 🎨 Comparison: When to Use What?

| Module | Speed | Accuracy | Reasoning Visible | Use Case |
|--------|-------|----------|-------------------|----------|
| `Predict` | ⚡⚡⚡ | ⭐⭐ | ❌ | Simple Q&A, classification |
| `ChainOfThought` | ⚡⚡ | ⭐⭐⭐ | ✅ | Complex reasoning, math |
| `ChainOfThoughtWithHint` | ⚡⚡ | ⭐⭐⭐⭐ | ✅ | Guided problem-solving |
| `ReAct` | ⚡ | ⭐⭐⭐⭐ | ✅ | Multi-step with tools |
| `ProgramOfThought` | ⚡⚡ | ⭐⭐⭐⭐⭐ | ✅ | Math, symbolic problems |

## 🏗️ Creating Custom Modules

You can create your own modules by inheriting from `dspy.Module`:

```python
class CustomModule(dspy.Module):
    def __init__(self):
        super().__init__()
        # Initialize sub-modules
        self.step1 = dspy.ChainOfThought(Signature1)
        self.step2 = dspy.Predict(Signature2)
    
    def forward(self, **kwargs):
        # Define your logic
        result1 = self.step1(**kwargs)
        result2 = self.step2(input=result1.output)
        return result2
```

**Use custom modules when**:
- You need multi-step pipelines
- Combining different strategies
- Reusable components across projects

## 🔄 Module Composition

Modules can be composed to create complex pipelines:

```python
class RAGPipeline(dspy.Module):
    def __init__(self, retriever):
        super().__init__()
        self.retrieve = retriever
        self.generate = dspy.ChainOfThought(GenerateAnswer)
    
    def forward(self, question):
        # Step 1: Retrieve relevant context
        context = self.retrieve(question)
        
        # Step 2: Generate answer from context
        answer = self.generate(question=question, context=context)
        
        return answer
```

## 💡 Key Concepts

### 1. **The `forward` Method**

Every module has a `forward()` method that defines its behavior. When you call a module, you're actually calling its `forward()` method.

```python
# These are equivalent:
response = module(question="What is Python?")
response = module.forward(question="What is Python?")
```

### 2. **Automatic Prompt Construction**

DSPy modules automatically construct prompts from your Signatures. You never write prompt strings manually!

### 3. **Optimization Ready**

All DSPy modules can be optimized with compilers. The module structure stays the same, but DSPy can improve the underlying prompts.

## 🎯 Best Practices

1. **Start Simple**: Begin with `dspy.Predict`, upgrade to `ChainOfThought` if needed
2. **Composition Over Complexity**: Build complex systems from simple modules
3. **Name Your Modules**: Give custom modules descriptive class names
4. **Document Behavior**: Add docstrings to custom modules
5. **Test Incrementally**: Test each module separately before composing

## 📚 What's Next?

Now let's see these modules in action!

Continue to:
- [02_chain_of_thought.py](02_chain_of_thought.py) - Deep dive into CoT
- [03_different_backends.py](03_different_backends.py) - Using different LLMs
- [04_custom_modules.py](04_custom_modules.py) - Building custom modules
- [exercises.md](exercises.md) - Practice exercises

---

**Ready to explore modules?** Let's go! 🚀
