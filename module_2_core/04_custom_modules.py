"""
Module 2: Creating Custom DSPy Modules
======================================

Learn how to build your own custom modules by composing existing ones.

In this file, you'll learn:
- How to create custom DSPy modules
- Composing multiple modules into pipelines
- The forward() method
- Building reusable components

Run this file: python 04_custom_modules.py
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
print("Building Custom DSPy Modules")
print("="*70)

# ============================================================================
# PART 1: Basic Custom Module
# ============================================================================

print("\n📌 Part 1: Your First Custom Module")
print("-"*70)

class Summarize(dspy.Signature):
    """Summarize text concisely."""
    text = dspy.InputField()
    summary = dspy.OutputField(desc="one sentence summary")

class Simplify(dspy.Signature):
    """Simplify text for a general audience."""
    text = dspy.InputField()
    simplified = dspy.OutputField(desc="simplified version")

# Custom module that chains summarize -> simplify
class SummarizeAndSimplify(dspy.Module):
    """Custom module that summarizes then simplifies text."""
    
    def __init__(self):
        super().__init__()
        # Initialize sub-modules
        self.summarizer = dspy.Predict(Summarize)
        self.simplifier = dspy.Predict(Simplify)
    
    def forward(self, text):
        """Forward method defines the module's behavior."""
        # Step 1: Summarize
        summary_result = self.summarizer(text=text)
        
        # Step 2: Simplify the summary
        simplified_result = self.simplifier(text=summary_result.summary)
        
        # Return final result
        return simplified_result

# Use the custom module
processor = SummarizeAndSimplify()

complex_text = """
Quantum entanglement is a physical phenomenon that occurs when a group of particles 
are generated, interact, or share spatial proximity in a way such that the quantum 
state of each particle of the group cannot be described independently of the state 
of the others, including when the particles are separated by a large distance.
"""

print(f"\nOriginal text:\n{complex_text}")
result = processor(text=complex_text)
print(f"\nProcessed output:\n{result.simplified}")

# ============================================================================
# PART 2: Module with Multiple Outputs
# ============================================================================

print("\n\n📌 Part 2: Module with Multiple Outputs")
print("-"*70)

class Analyze(dspy.Signature):
    """Analyze text sentiment."""
    text = dspy.InputField()
    sentiment = dspy.OutputField()
    confidence = dspy.OutputField()

class GenerateResponse(dspy.Signature):
    """Generate appropriate response based on sentiment."""
    text = dspy.InputField()
    sentiment = dspy.InputField()
    response = dspy.OutputField()

class SmartResponder(dspy.Module):
    """Analyzes sentiment and generates appropriate response."""
    
    def __init__(self):
        super().__init__()
        self.analyzer = dspy.Predict(Analyze)
        self.responder = dspy.ChainOfThought(GenerateResponse)
    
    def forward(self, text):
        # Analyze sentiment
        analysis = self.analyzer(text=text)
        
        # Generate response
        response = self.responder(
            text=text,
            sentiment=analysis.sentiment
        )
        
        # Return dspy.Prediction with multiple fields
        return dspy.Prediction(
            sentiment=analysis.sentiment,
            confidence=analysis.confidence,
            response=response.response
        )

responder = SmartResponder()
customer_message = "I'm really frustrated with this product. It never works!"

print(f"\nCustomer message: {customer_message}")
result = responder(text=customer_message)
print(f"\nSentiment: {result.sentiment} (confidence: {result.confidence})")
print(f"Response: {result.response}")

# ============================================================================
# PART 3: Conditional Logic in Modules
# ============================================================================

print("\n\n📌 Part 3: Conditional Logic in Modules")
print("-"*70)

class ClassifyComplexity(dspy.Signature):
    """Classify question complexity."""
    question = dspy.InputField()
    complexity = dspy.OutputField(desc="'simple' or 'complex'")

class SimpleAnswer(dspy.Signature):
    """Answer simple questions directly."""
    question = dspy.InputField()
    answer = dspy.OutputField()

class ComplexAnswer(dspy.Signature):
    """Answer complex questions with reasoning."""
    question = dspy.InputField()
    answer = dspy.OutputField()

class AdaptiveQA(dspy.Module):
    """Adapts strategy based on question complexity."""
    
    def __init__(self):
        super().__init__()
        self.classifier = dspy.Predict(ClassifyComplexity)
        self.simple_qa = dspy.Predict(SimpleAnswer)
        self.complex_qa = dspy.ChainOfThought(ComplexAnswer)
    
    def forward(self, question):
        # Classify the question
        classification = self.classifier(question=question)
        
        # Route to appropriate strategy
        if "simple" in classification.complexity.lower():
            result = self.simple_qa(question=question)
            strategy = "Simple Predict"
        else:
            result = self.complex_qa(question=question)
            strategy = "Chain of Thought"
        
        return dspy.Prediction(
            answer=result.answer,
            strategy=strategy,
            complexity=classification.complexity
        )

adaptive = AdaptiveQA()

questions = [
    "What is 5 + 5?",
    "Explain the trolley problem and its ethical implications",
]

for q in questions:
    result = adaptive(question=q)
    print(f"\nQuestion: {q}")
    print(f"Complexity: {result.complexity}")
    print(f"Strategy: {result.strategy}")
    print(f"Answer: {result.answer}")

# ============================================================================
# PART 4: Reusable Module Pattern
# ============================================================================

print("\n\n📌 Part 4: Building Reusable Components")
print("-"*70)

class ValidateAnswer(dspy.Signature):
    """Validate if answer is correct."""
    question = dspy.InputField()
    answer = dspy.InputField()
    is_valid = dspy.OutputField(desc="'yes' or 'no'")
    reason = dspy.OutputField()

class SelfValidatingQA(dspy.Module):
    """QA system that validates its own answers."""
    
    def __init__(self, max_attempts=2):
        super().__init__()
        self.max_attempts = max_attempts
        self.qa = dspy.ChainOfThought("question -> answer")
        self.validator = dspy.Predict(ValidateAnswer)
    
    def forward(self, question):
        for attempt in range(self.max_attempts):
            # Generate answer
            result = self.qa(question=question)
            
            # Validate
            validation = self.validator(
                question=question,
                answer=result.answer
            )
            
            if "yes" in validation.is_valid.lower():
                return dspy.Prediction(
                    answer=result.answer,
                    attempts=attempt + 1,
                    validated=True
                )
        
        # Return best attempt even if not validated
        return dspy.Prediction(
            answer=result.answer,
            attempts=self.max_attempts,
            validated=False
        )

qa_system = SelfValidatingQA(max_attempts=2)
result = qa_system(question="What is the capital of Canada?")
print(f"\nQuestion: What is the capital of Canada?")
print(f"Answer: {result.answer}")
print(f"Validated: {result.validated}")
print(f"Attempts: {result.attempts}")

# ============================================================================
# Best Practices
# ============================================================================

print("\n\n" + "="*70)
print("🎓 Custom Module Best Practices")
print("="*70)

print("""
1. **Always inherit from dspy.Module**
   - Enables optimization and compilation
   - Provides standard interface
   
2. **Initialize sub-modules in __init__**
   - All DSPy modules should be instance variables
   - Makes them accessible to optimizers
   
3. **Implement forward() method**
   - This is called when you use the module
   - Define module logic here
   
4. **Return dspy.Prediction objects**
   - Standardized output format
   - Can include multiple fields
   
5. **Make modules composable**
   - Small, focused modules
   - Combine into larger pipelines
   
6. **Add docstrings**
   - Document what the module does
   - Helps with maintenance
   
7. **Consider parameterization**
   - Allow configuration through __init__
   - Makes modules more reusable
""")

print("\n✨ Next: Module 2 exercises and then Module 3!")
print("="*70)
