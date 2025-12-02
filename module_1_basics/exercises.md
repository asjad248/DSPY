# Module 1: Exercises

Practice what you've learned about DSPy basics! Complete these exercises to solidify your understanding.

## 🎯 Exercise 1: Build a Translator

**Goal**: Create a DSPy program that translates text to different languages.

**Requirements**:
- Create a `Translation` signature with fields: `text`, `target_language`, `translation`
- Use appropriate field descriptions
- Test with at least 3 different languages

**Starter Code**:
```python
import dspy
# Your code here
```

<details>
<summary>💡 Hint</summary>

Your signature should look something like:
```python
class Translation(dspy.Signature):
    """Translate text to the target language."""
    text = dspy.InputField(desc="text to translate")
    target_language = dspy.InputField(desc="target language name")
    translation = dspy.OutputField(desc="translated text")
```
</details>

<details>
<summary>✅ Solution</summary>

```python
import os
from dotenv import load_dotenv
import dspy

load_dotenv()
lm = dspy.OpenAI(model="gpt-3.5-turbo", api_key=os.getenv("OPENAI_API_KEY"))
dspy.settings.configure(lm=lm)

class Translation(dspy.Signature):
    """Translate text accurately to the target language."""
    text = dspy.InputField(desc="text to translate")
    target_language = dspy.InputField(desc="target language name (e.g., 'Spanish', 'French')")
    translation = dspy.OutputField(desc="accurate translation in the target language")

translator = dspy.Predict(Translation)

# Test cases
tests = [
    ("Hello, how are you?", "Spanish"),
    ("Good morning", "French"),
    ("Thank you very much", "German"),
]

for text, language in tests:
    result = translator(text=text, target_language=language)
    print(f"{text} → [{language}] {result.translation}")
```
</details>

---

## 🎯 Exercise 2: Sentiment Classifier

**Goal**: Build a sentiment analysis system that provides detailed output.

**Requirements**:
- Input: A piece of text
- Outputs: sentiment (positive/negative/neutral), confidence (0-1), and a brief explanation
- Test with movie reviews or product feedback

**Starter Code**:
```python
import dspy

class SentimentAnalysis(dspy.Signature):
    # Your signature here
    pass
```

<details>
<summary>💡 Hint</summary>

You need 3 output fields:
- `sentiment`: The classification
- `confidence`: A score between 0 and 1
- `explanation`: Why this sentiment was chosen
</details>

<details>
<summary>✅ Solution</summary>

```python
import os
from dotenv import load_dotenv
import dspy

load_dotenv()
lm = dspy.OpenAI(model="gpt-3.5-turbo", api_key=os.getenv("OPENAI_API_KEY"))
dspy.settings.configure(lm=lm)

class SentimentAnalysis(dspy.Signature):
    """Analyze the sentiment of the given text."""
    text = dspy.InputField()
    sentiment = dspy.OutputField(desc="one of: 'positive', 'negative', or 'neutral'")
    confidence = dspy.OutputField(desc="confidence score between 0.0 and 1.0")
    explanation = dspy.OutputField(desc="brief explanation for the sentiment")

analyzer = dspy.Predict(SentimentAnalysis)

# Test cases
reviews = [
    "This movie was absolutely terrible. I walked out halfway through.",
    "It was okay, nothing special but not bad either.",
    "Best film I've seen all year! The acting was phenomenal!",
]

for review in reviews:
    result = analyzer(text=review)
    print(f"\nReview: {review}")
    print(f"Sentiment: {result.sentiment} (confidence: {result.confidence})")
    print(f"Explanation: {result.explanation}")
```
</details>

---

## 🎯 Exercise 3: Text Summarizer with Style

**Goal**: Create a summarizer that adapts to different styles.

**Requirements**:
- Two signatures: `TechnicalSummary` and `CasualSummary`
- Use docstrings to set different personas
- Same input (long text), different output styles

**Challenge**: How does the docstring affect the output?

<details>
<summary>✅ Solution</summary>

```python
import os
from dotenv import load_dotenv
import dspy

load_dotenv()
lm = dspy.OpenAI(model="gpt-3.5-turbo", api_key=os.getenv("OPENAI_API_KEY"))
dspy.settings.configure(lm=lm)

class TechnicalSummary(dspy.Signature):
    """You are a technical writer. Summarize text using precise, formal language 
    with technical terminology where appropriate."""
    text = dspy.InputField()
    summary = dspy.OutputField(desc="technical summary in 2-3 sentences")

class CasualSummary(dspy.Signature):
    """You are a friendly blogger. Summarize text in a casual, conversational way 
    that anyone can understand. Use simple words and a fun tone!"""
    text = dspy.InputField()
    summary = dspy.OutputField(desc="casual, friendly summary in 2-3 sentences")

technical_summarizer = dspy.Predict(TechnicalSummary)
casual_summarizer = dspy.Predict(CasualSummary)

long_text = """
Machine learning is a subset of artificial intelligence that focuses on developing 
algorithms and statistical models that enable computer systems to improve their 
performance on a specific task through experience. Instead of being explicitly 
programmed, these systems learn patterns from data and make decisions with minimal 
human intervention.
"""

print("Original Text:")
print(long_text)

tech_result = technical_summarizer(text=long_text)
print("\n📊 Technical Summary:")
print(tech_result.summary)

casual_result = casual_summarizer(text=long_text)
print("\n😊 Casual Summary:")
print(casual_result.summary)
```
</details>

---

## 🎯 Exercise 4: Multi-Input Context QA

**Goal**: Answer questions using provided context (like a simple RAG system).

**Requirements**:
- Two input fields: `context` and `question`
- Output: `answer` based only on the context
- Add a constraint that the answer must be grounded in the context

<details>
<summary>💡 Hint</summary>

Your field description should explicitly tell the model to only use information from the context.
</details>

<details>
<summary>✅ Solution</summary>

```python
import os
from dotenv import load_dotenv
import dspy

load_dotenv()
lm = dspy.OpenAI(model="gpt-3.5-turbo", api_key=os.getenv("OPENAI_API_KEY"))
dspy.settings.configure(lm=lm)

class ContextualQA(dspy.Signature):
    """Answer questions strictly based on the provided context. 
    Do not use external knowledge."""
    context = dspy.InputField(desc="relevant background information")
    question = dspy.InputField(desc="question to answer")
    answer = dspy.OutputField(desc="answer based solely on the context provided")

qa_system = dspy.Predict(ContextualQA)

# Test with context
context = """
The Eiffel Tower is a wrought-iron lattice tower located in Paris, France. 
It was constructed from 1887 to 1889 as the  entrance arch to the 1889 World's Fair. 
The tower is 330 meters (1,083 ft) tall and was the tallest man-made structure 
in the world until the completion of the Chrysler Building in New York in 1930.
"""

questions = [
    "How tall is the Eiffel Tower?",
    "Why was the Eiffel Tower built?",
    "Where is the Eiffel Tower located?",
]

for question in questions:
    result = qa_system(context=context, question=question)
    print(f"\nQ: {question}")
    print(f"A: {result.answer}")
```
</details>

---

## 🎯 Exercise 5: Creative Challenge - Build Your Own!

**Goal**: Apply what you've learned to create something unique.

**Ideas**:
- Code explainer (code → explanation)
- Email tone adjuster (email, desired_tone → adjusted_email)
- Recipe simplifier (recipe → simplified_version)
- Meeting note taker (transcript → key_points, action_items)
- Product name generator (description → creative_names)

**Requirements**:
- Design your own signature
- Use meaningful field descriptions
- Test with real examples
- Bonus: Use multiple output fields

---

## 🎓 What You've Learned

After completing these exercises, you should be comfortable with:

- ✅ Creating different types of Signatures
- ✅ Using InputField and OutputField effectively
- ✅ Writing helpful field descriptions
- ✅ Understanding how docstrings affect behavior
- ✅ Working with multi-field signatures
- ✅ Testing and iterating on your designs

## 📚 Next Steps

When you're ready:
1. Review your solutions - could they be improved?
2. Move to [Module 2: Core Components](../module_2_core/01_modules_intro.md)
3. Learn about ChainOfThought and other DSPy modules!

---

**Great work! 🎉 You've completed Module 1!**
