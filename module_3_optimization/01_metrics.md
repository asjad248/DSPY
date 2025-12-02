# Module 3: Metrics and Evaluation

Understanding how to measure and improve your DSPy programs.

## 🎯 What Are Metrics?

In DSPy, a **metric** is a function that evaluates the quality of your program's output. Metrics are crucial for:

- Measuring program performance
- Guiding optimization algorithms
- Comparing different approaches
- Validating improvements

## 📊 Metric Function Structure

A metric function has this signature:

```python
def my_metric(example, prediction, trace=None):
    """
    Args:
        example: The input example (includes expected output if available)
        prediction: The model's prediction
        trace: Optional execution trace
    
    Returns:
        float or bool: Score (higher is better)
    """
    # Your evaluation logic
    return score
```

## 🎨 Common Metric Types

### 1. **Exact Match**

Check if answer exactly matches expected:

```python
def exact_match(example, prediction):
    return example.answer.strip().lower() == prediction.answer.strip().lower()
```

### 2. **Contains Answer**

Check if the answer is contained in the response:

```python
def contains_answer(example, prediction):
    return example.answer.lower() in prediction.answer.lower()
```

### 3. **Semantic Similarity**

Use embeddings or another LLM to judge similarity:

```python
def semantic_similarity(example, prediction):
    # Use an LLM to judge if answers are semantically equivalent
    judge = dspy.Predict("answer1, answer2 -> are_similar: bool")
    result = judge(answer1=example.answer, answer2=prediction.answer)
    return "yes" in result.are_similar.lower() or "true" in result.are_similar.lower()
```

### 4. **Custom Scoring**

Define domain-specific criteria:

```python
def quality_score(example, prediction):
    score = 0
    # Check length
    if 10 < len(prediction.answer.split()) < 100:
        score += 0.3
    # Check contains key terms
    if any(term in prediction.answer.lower() for term in example.key_terms):
        score += 0.4
    # Check sentiment matches
    if example.sentiment in prediction.answer:
        score += 0.3
    return score
```

## 🔧 Using Metrics with Optimizers

Metrics guide DSPy's optimization algorithms:

```python
# Define your metric
def answer_correctness(example, prediction):
    return example.answer.lower() in prediction.answer.lower()

# Use with an optimizer
from dspy.teleprompt import BootstrapFewShot

optimizer = BootstrapFewShot(
    metric=answer_correctness,
    max_bootstrapped_demos=3
)

# Optimize your program
optimized_program = optimizer.compile(
    student=my_program,
    trainset=training_data
)
```

## 💡 Best Practices

1. **Start Simple**: Begin with exact match, refine later
2. **Multiple Metrics**: Track several aspects of quality
3. **Real Use Cases**: Design metrics that reflect actual needs
4. **Balanced Scoring**: Consider precision vs recall
5. **Validate Metrics**: Ensure they correlate with human judgment

## 📚 Next Steps

- [02_optimizers_intro.py](02_optimizers_intro.py) - Learn about DSPy optimizers
- [03_few_shot_learning.py](03_few_shot_learning.py) - Automatic example generation
- [04_compile_and_optimize.py](04_compile_and_optimize.py) - Putting it all together
