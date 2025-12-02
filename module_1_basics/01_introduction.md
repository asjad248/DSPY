# Module 1: Introduction to DSPy

Welcome to Module 1! This is where your DSPy journey begins. By the end of this module, you'll understand the core philosophy of DSPy and write your first programs.

## 🎯 Learning Objectives

After completing this module, you will be able to:

- ✅ Explain what DSPy is and how it differs from traditional prompting
- ✅ Understand the core components: Signatures, Modules, and Optimizers
- ✅ Write a basic DSPy program
- ✅ Create and use DSPy Signatures
- ✅ Configure different language models

## 📖 What is DSPy?

### The Problem with Traditional Prompting

When building LLM applications traditionally, you:

1. **Craft prompts manually** - Time-consuming and error-prone
2. **Hard-code examples** - Brittle when requirements change
3. **Trial and error** - No systematic way to improve
4. **Copy-paste everywhere** - Hard to maintain

```python
# Traditional approach - fragile and hard to maintain
prompt = """
You are a helpful assistant. Answer the question concisely.

Question: What is the capital of France?
Answer: Paris

Question: {user_question}
Answer:
"""
```

### The DSPy Solution: Programming, Not Prompting

DSPy changes the paradigm:

1. **Declare what you want** - Use Signatures to specify input/output
2. **Compose modules** - Build with reusable components
3. **Optimize automatically** - Let DSPy improve prompts and examples
4. **Easy to iterate** - Change requirements without rewriting prompts

```python
# DSPy approach - declarative and maintainable
class BasicQA(dspy.Signature):
    """Answer questions with short factual answers."""
    question = dspy.InputField()
    answer = dspy.OutputField(desc="often between 1 and 5 words")

# Use it
predictor = dspy.Predict(BasicQA)
response = predictor(question="What is the capital of France?")
```

## 🏗️ Core Components

### 1. **Signatures** - The "What"

Signatures define **what** a transformation should do, not **how**.

Think of them as type signatures for LLM operations:

```python
# Signature: question -> answer
class QA(dspy.Signature):
    question = dspy.InputField()
    answer = dspy.OutputField()
```

### 2. **Modules** - The "How"

Modules define **how** to execute a signature. They're like different prompting strategies:

- `dspy.Predict` - Simple prediction
- `dspy.ChainOfThought` - Think step-by-step before answering
- `dspy.ReAct` - Reason and act in a loop
- Custom modules you create

```python
# Different modules for the same signature
simple = dspy.Predict(QA)
thoughtful = dspy.ChainOfThought(QA)
```

### 3. **Optimizers** - The "Better"

Optimizers automatically improve your program's performance:

- `BootstrapFewShot` - Generate few-shot examples
- `MIPRO` - Optimize instructions and examples
- `BayesianOptimizer` - Systematic hyperparameter tuning

```python
# Optimizer improves performance automatically
optimizer = dspy.BootstrapFewShot(metric=my_metric)
optimized_program = optimizer.compile(program, trainset=data)
```

## 🎨 The DSPy Philosophy

### Traditional ML vs. DSPy

| Aspect | Traditional Prompting | DSPy |
|--------|---------------------|------|
| **Definition** | Write and tweak prompts | Define signatures |
| **Examples** | Hard-code few-shots | Auto-generate optimal examples |
| **Iteration** | Manual rewriting | Recompile with new metrics |
| **Composition** | Copy-paste prompts | Compose modules |
| **Maintenance** | High - fragile | Low - declarative |

### When to Use DSPy

DSPy excels when you need:

- ✅ **Multiple steps** - Complex pipelines with many LLM calls
- ✅ **Optimization** - Systematic improvement of performance
- ✅ **Maintainability** - Long-term projects that evolve
- ✅ **Composability** - Reusable components across projects

DSPy might be overkill for:

- ❌ One-off simple prompts
- ❌ Prototype/demo with no optimization needs
- ❌ Fixed requirements with no iteration

## 🔄 The DSPy Workflow

```mermaid
graph TD
    A[Define Signature] --> B[Choose Module]
    B --> C[Create Program]
    C --> D[Test on Examples]
    D --> E{Good Enough?}
    E -->|Yes| F[Deploy]
    E -->|No| G[Define Metric]
    G --> H[Optimize with Compiler]
    H --> D
```

1. **Define Signatures** - What should each step do?
2. **Choose Modules** - How should it be executed?
3. **Build Program** - Compose modules together
4. **Test** - Try it on examples
5. **Optimize** - Define metrics and compile
6. **Deploy** - Use the optimized program

## 💡 Key Concepts

### Declarative Programming

Instead of telling the LM exactly what to say, you declare:
- What inputs it receives
- What outputs it should produce
- What quality metrics matter

DSPy figures out the optimal prompts and examples.

### Automatic Optimization

DSPy can:
- Generate effective few-shot examples from your data
- Optimize instruction prompts
- Tune hyperparameters
- Even fine-tune model weights

### Modularity & Composition

Build complex AI systems from simple, reusable pieces:

```python
# Compose multiple steps
class MultiStepQA(dspy.Module):
    def __init__(self):
        self.retrieve = dspy.Retrieve(k=3)
        self.generate = dspy.ChainOfThought(QA)
    
    def forward(self, question):
        context = self.retrieve(question)
        return self.generate(question=question, context=context)
```

## 📚 Further Reading

- [DSPy Official Documentation](https://dspy-docs.vercel.app/)
- [DSPy Paper](https://arxiv.org/abs/2310.03714)
- [Why DSPy? Blog Post](https://learnbybuilding.ai/tutorials/dspy)

## ✨ What's Next?

Now that you understand the philosophy, let's write some code!

Continue to:
- [02_first_program.py](02_first_program.py) - Your first DSPy program
- [03_signatures_basics.py](03_signatures_basics.py) - Deep dive into Signatures
- [exercises.md](exercises.md) - Practice what you've learned

---

**Ready to start coding?** Head to `02_first_program.py`! 🚀
