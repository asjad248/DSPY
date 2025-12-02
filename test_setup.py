"""
Simple Test Script - Verify Your DSPy Setup
===========================================

Run this script to verify everything is working correctly.

Usage: python test_setup.py
"""

import os
import sys
from dotenv import load_dotenv

print("="*70)
print("DSPy Setup Verification")
print("="*70)

# Check 1: Environment variables
print("\n✓ Checking environment variables...")
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    print("❌ OPENAI_API_KEY not found in .env file")
    print("   Please create a .env file with your OpenAI API key")
    sys.exit(1)
else:
    print(f"✅ API key found: {api_key[:10]}...")

# Check 2: Import DSPy
print("\n✓ Checking DSPy installation...")
try:
    import dspy
    print(f"✅ DSPy imported successfully (version: {dspy.__version__ if hasattr(dspy, '__version__') else 'unknown'})")
except ImportError as e:
    print(f"❌ Failed to import DSPy: {e}")
    print("   Run: pip install -r requirements.txt")
    sys.exit(1)

# Check 3: Configure LM
print("\n✓ Configuring language model...")
try:
    lm = dspy.OpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-3.5-turbo"),
        api_key=api_key,
        max_tokens=100
    )
    dspy.settings.configure(lm=lm)
    print("✅ Language model configured")
except Exception as e:
    print(f"❌ Failed to configure LM: {e}")
    sys.exit(1)

# Check 4: Simple prediction test
print("\n✓ Testing simple prediction...")
try:
    class SimpleQA(dspy.Signature):
        """Answer questions."""
        question = dspy.InputField()
        answer = dspy.OutputField()
    
    predictor = dspy.Predict(SimpleQA)
    result = predictor(question="What is 2+2?")
    
    print(f"✅ Prediction successful!")
    print(f"   Question: What is 2+2?")
    print(f"   Answer: {result.answer}")
    
except Exception as e:
    print(f"❌ Prediction failed: {e}")
    sys.exit(1)

# All checks passed!
print("\n" + "="*70)
print("🎉 All checks passed! Your DSPy setup is ready!")
print("="*70)
print("\nNext steps:")
print("  1. Start with: cd module_1_basics")
print("  2. Read: 01_introduction.md")
print("  3. Run: python 02_first_program.py")
print("\nHappy learning! 🚀")
print("="*70)
