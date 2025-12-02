# DSPy Setup Guide

This guide will help you set up your environment for learning DSPy with OpenAI.

## Prerequisites

Before you begin, ensure you have:

- **Python 3.9 or higher** installed ([Download Python](https://www.python.org/downloads/))
- **OpenAI API key** ([Get your key](https://platform.openai.com/api-keys))
- Basic familiarity with Python programming
- A code editor (VS Code, PyCharm, or any text editor)

## Step 1: Verify Python Installation

Open your terminal/command prompt and verify Python is installed:

```bash
python --version
```

You should see something like `Python 3.9.x` or higher.

## Step 2: Create a Virtual Environment (Recommended)

Using a virtual environment keeps your DSPy dependencies isolated.

### On Windows:
```bash
# Navigate to your DSPY directory
cd d:\Learning\DSPY

# Create virtual environment
python -m venv venv

# Activate it
venv\Scripts\activate
```

### On macOS/Linux:
```bash
# Navigate to your DSPY directory
cd ~/Learning/DSPY

# Create virtual environment
python -m venv venv

# Activate it
source venv/bin/activate
```

You should see `(venv)` in your terminal prompt when activated.

## Step 3: Install Dependencies

With your virtual environment activated:

```bash
pip install -r requirements.txt
```

This will install:
- `dspy-ai` - The DSPy framework
- `openai` - OpenAI API client
- `pandas` - For data handling
- `sentence-transformers` - For embeddings
- `chromadb` - For vector storage
- `python-dotenv` - For environment variables
- `jupyter` - For interactive notebooks (optional)

## Step 4: Get Your OpenAI API Key

1. Go to [OpenAI Platform](https://platform.openai.com/api-keys)
2. Sign in or create an account
3. Click "Create new secret key"
4. Copy your API key (you won't be able to see it again!)

> [!IMPORTANT]
> Keep your API key secure! Never commit it to version control.

## Step 5: Configure Environment Variables

Create a `.env` file in the root of your DSPY directory:

```bash
# In the DSPY directory
# On Windows, use: type nul > .env
# On macOS/Linux, use: touch .env
```

Open `.env` in your text editor and add:

```bash
OPENAI_API_KEY=sk-your-actual-api-key-here
OPENAI_MODEL=gpt-3.5-turbo  # or gpt-4 if you have access
```

Replace `sk-your-actual-api-key-here` with your actual OpenAI API key.

## Step 6: Test Your Setup

Create a test file called `test_setup.py`:

```python
import os
from dotenv import load_dotenv
import dspy

# Load environment variables
load_dotenv()

# Configure DSPy with OpenAI
api_key = os.getenv("OPENAI_API_KEY")
model = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")

if not api_key:
    print("❌ ERROR: OPENAI_API_KEY not found in .env file")
    exit(1)

# Initialize the LM
lm = dspy.OpenAI(model=model, api_key=api_key, max_tokens=250)
dspy.settings.configure(lm=lm)

# Test with a simple signature
class BasicQA(dspy.Signature):
    """Answer questions with short factual answers."""
    question = dspy.InputField()
    answer = dspy.OutputField(desc="often between 1 and 5 words")

# Create a predictor
predictor = dspy.Predict(BasicQA)

# Test it
response = predictor(question="What is the capital of France?")
print(f"✅ Setup successful!")
print(f"Question: What is the capital of France?")
print(f"Answer: {response.answer}")
```

Run it:

```bash
python test_setup.py
```

If you see `✅ Setup successful!` and an answer, you're ready to go!

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'dspy'"

**Solution**: Make sure your virtual environment is activated and you've run `pip install -r requirements.txt`

### Issue: "AuthenticationError: Invalid API key"

**Solution**: 
1. Check that your `.env` file exists in the correct directory
2. Verify your API key is correct (no extra spaces)
3. Make sure you're calling `load_dotenv()` before accessing the key

### Issue: "RateLimitError"

**Solution**: 
1. Check your OpenAI account has credits
2. You may need to add billing information at [OpenAI Billing](https://platform.openai.com/account/billing)

### Issue: Python version too old

**Solution**: Download and install Python 3.9 or higher from [python.org](https://www.python.org/downloads/)

## Understanding Costs

DSPy uses OpenAI's API, which has associated costs:

- **GPT-3.5-turbo**: ~$0.001 per 1K tokens (very affordable for learning)
- **GPT-4**: ~$0.03 per 1K tokens (more expensive but more capable)

For learning purposes, GPT-3.5-turbo is recommended. The examples in this course will cost less than $1 total.

> [!TIP]
> Set up usage limits in your OpenAI account to avoid unexpected charges.

## IDE Configuration (Optional)

### VS Code
1. Install the Python extension
2. Select your virtual environment as the Python interpreter
3. Install Pylance for better autocomplete

### Jupyter Notebook
If you prefer notebooks:

```bash
pip install jupyter
jupyter notebook
```

## Next Steps

Now that your environment is set up:

1. ✅ You have Python installed
2. ✅ You have DSPy and dependencies installed
3. ✅ You have your OpenAI API key configured
4. ✅ You've tested the setup

**You're ready to start learning!** 

Head to [Module 1: Basics](module_1_basics/01_introduction.md) to begin your journey.

## Additional Resources

- [DSPy Official Docs](https://dspy-docs.vercel.app/)
- [OpenAI API Reference](https://platform.openai.com/docs/api-reference)
- [Python Virtual Environments Guide](https://docs.python.org/3/tutorial/venv.html)

---

Having issues? Check the troubleshooting section or consult the DSPy community on [GitHub](https://github.com/stanfordnlp/dspy/discussions).
