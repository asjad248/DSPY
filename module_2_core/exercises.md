# Module 2: Exercises

Practice building DSPy modules! These exercises will solidify your understanding of modules and composition.

## 🎯 Exercise 1: Build a Two-Step Analyzer

**Goal**: Create a module that first extracts key points, then summarizes them.

**Requirements**:
- Two signatures: `ExtractKeyPoints` and `SummarizePoints`
- Custom module that chains them together
- Test with a multi-paragraph text

<details>
<summary>✅ Solution</summary>

```python
import os
from dotenv import load_dotenv
import dspy

load_dotenv()
lm = dspy.OpenAI(model="gpt-3.5-turbo", api_key=os.getenv("OPENAI_API_KEY"))
dspy.settings.configure(lm=lm)

class ExtractKeyPoints(dspy.Signature):
    """Extract key points from text."""
    text = dspy.InputField()
    key_points = dspy.OutputField(desc="list of 3-5 key points")

class SummarizePoints(dspy.Signature):
    """Summarize key points into one paragraph."""
    points = dspy.InputField()
    summary = dspy.OutputField()

class TwoStepSummarizer(dspy.Module):
    def __init__(self):
        super().__init__()
        self.extractor = dspy.ChainOfThought(ExtractKeyPoints)
        self.summarizer = dspy.Predict(SummarizePoints)
    
    def forward(self, text):
        points = self.extractor(text=text)
        summary = self.summarizer(points=points.key_points)
        return summary

summarizer = TwoStepSummarizer()
result = summarizer(text="Your long text here...")
print(result.summary)
```
</details>

---

## 🎯 Exercise 2: Build a Fact Checker

**Goal**: Create a module that makes a claim, then fact-checks it.

**Requirements**:
- Generate a factual claim about a topic
- Verify if the claim is accurate
- Return claim, verdict, and reasoning

<details>
<summary>✅ Solution</summary>

```python
import dspy

class GenerateClaim(dspy.Signature):
    """Generate a factual claim about a topic."""
    topic = dspy.InputField()
    claim = dspy.OutputField()

class VerifyClaim(dspy.Signature):
    """Verify if a claim is accurate."""
    claim = dspy.InputField()
    verdict = dspy.OutputField(desc="'True', 'False', or 'Uncertain'")
    reasoning = dspy.OutputField()

class FactChecker(dspy.Module):
    def __init__(self):
        super().__init__()
        self.claim_generator = dspy.Predict(GenerateClaim)
        self.verifier = dspy.ChainOfThought(VerifyClaim)
    
    def forward(self, topic):
        claim_result = self.claim_generator(topic=topic)
        verification = self.verifier(claim=claim_result.claim)
        
        return dspy.Prediction(
            claim=claim_result.claim,
            verdict=verification.verdict,
            reasoning=verification.reasoning
        )

checker = FactChecker()
result = checker(topic="Python programming language")
print(f"Claim: {result.claim}")
print(f"Verdict: {result.verdict}")
print(f"Reasoning: {result.reasoning}")
```
</details>

---

## 🎯 Exercise 3: Adaptive Translation

**Goal**: Build a translator that detects the language first, then translates.

**Requirements**:
- Auto-detect source language
- Translate to target language
- Return source language, translation, and confidence

<details>
<summary>✅ Solution</summary>

```python
import dspy

class DetectLanguage(dspy.Signature):
    """Detect the language of the text."""
    text = dspy.InputField()
    language = dspy.OutputField()
    confidence = dspy.OutputField()

class Translate(dspy.Signature):
    """Translate text to target language."""
    text = dspy.InputField()
    source_language = dspy.InputField()
    target_language = dspy.InputField()
    translation = dspy.OutputField()

class SmartTranslator(dspy.Module):
    def __init__(self):
        super().__init__()
        self.detector = dspy.Predict(DetectLanguage)
        self.translator = dspy.Predict(Translate)
    
    def forward(self, text, target_language="English"):
        detection = self.detector(text=text)
        translation = self.translator(
            text=text,
            source_language=detection.language,
            target_language=target_language
        )
        
        return dspy.Prediction(
            source_language=detection.language,
            translation=translation.translation,
            confidence=detection.confidence
        )
```
</details>

---

## 📚 Completed Module 2!

You now understand:
- ✅ Different DSPy modules (Predict, ChainOfThought, etc.)
- ✅ Building custom modules
- ✅ Composing modules into pipelines
- ✅ Conditional logic in modules

**Next**: [Module 3: Optimization](../module_3_optimization/01_metrics.md) - Learn how to optimize your modules!
