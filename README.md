# DSPy Framework - Step-by-Step Learning Guide

Welcome to your comprehensive DSPy learning journey! This repository contains everything you need to master the DSPy framework, from basics to advanced production deployment.

## 🎯 What is DSPy?

**DSPy (Declarative Self-improving Python)** is a framework for **programming language models** instead of prompting them. It shifts the paradigm from manual prompt engineering to structured, declarative programming with automatic optimization.

### Key Benefits
- ✅ **Modular & Composable**: Build AI systems with reusable components
- ✅ **Self-Optimizing**: Automatically improve prompts and few-shot examples
- ✅ **Maintainable**: Change requirements without rewriting prompts
- ✅ **Type-Safe**: Define clear input/output contracts with Signatures

## 📚 Learning Path

This curriculum is organized into 5 progressive modules:

### **Module 1: DSPy Basics** 
Learn core concepts, write your first DSPy program, and understand Signatures.

### **Module 2: Core Components**
Master DSPy Modules, Chain of Thought reasoning, and custom components.

### **Module 3: Optimization & Evaluation**
Learn how to optimize your programs with metrics and automatic few-shot learning.

### **Module 4: Advanced Topics**
Build RAG systems, implement ReAct patterns, and create AI agents.

### **Module 5: Production Best Practices**
Error handling, deployment strategies, and performance optimization.

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.9 or higher
- OpenAI API key ([Get one here](https://platform.openai.com/api-keys))

### 2. Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

### 3. Setup Environment

Create a `.env` file in the root directory:

```bash
OPENAI_API_KEY=your_api_key_here
```

### 4. Run Your First Program

```bash
cd module_1_basics
python 02_first_program.py
```

## 📖 How to Use This Guide

1. **Follow in Order**: Each module builds on previous concepts
2. **Read Theory First**: Start with the `.md` files in each module
3. **Run Examples**: Execute the `.py` files to see concepts in action
4. **Do Exercises**: Complete the `exercises.md` in each module
5. **Experiment**: Modify examples and test your understanding

## 🗂️ Repository Structure

```
DSPY/
├── README.md                   # This file
├── requirements.txt            # Python dependencies
├── setup_guide.md             # Detailed setup instructions
├── .env.example               # Environment variables template
│
├── module_1_basics/           # Introduction to DSPy
│   ├── 01_introduction.md
│   ├── 02_first_program.py
│   ├── 03_signatures_basics.py
│   └── exercises.md
│
├── module_2_core/             # Core components
│   ├── 01_modules_intro.md
│   ├── 02_chain_of_thought.py
│   ├── 03_different_backends.py
│   ├── 04_custom_modules.py
│   └── exercises.md
│
├── module_3_optimization/     # Optimization techniques
│   ├── 01_metrics.md
│   ├── 02_optimizers_intro.py
│   ├── 03_few_shot_learning.py
│   ├── 04_compile_and_optimize.py
│   └── exercises.md
│
├── module_4_advanced/         # Advanced patterns
│   ├── 01_react_pattern.py
│   ├── 02_rag_system.py
│   ├── 03_multi_hop_reasoning.py
│   ├── 04_agents.py
│   └── project/               # Real-world project
│
├── module_5_production/       # Production best practices
│   ├── 01_error_handling.md
│   ├── 02_production_tips.md
│   ├── 03_common_patterns.md
│   └── 04_optimization_guide.md
│
└── module_6_advanced_topics/  # AI Agents, Fine-tuning, HITL
    ├── README.md              # Module overview
    ├── 01_react_agents.py     # Building AI agents
    ├── 02_fine_tuning.py      # Fine-tuning strategies
    └── 03_human_feedback.py   # Human-in-the-loop
```

## 💡 Learning Tips

- **Take Notes**: Write down insights as you learn
- **Experiment**: Modify examples to test your understanding
- **Build Projects**: Apply concepts to your own use cases
- **Join Community**: Engage with the [DSPy community](https://github.com/stanfordnlp/dspy)

## 🔗 Resources

- [Official DSPy Documentation](https://dspy-docs.vercel.app/)
- [DSPy GitHub Repository](https://github.com/stanfordnlp/dspy)
- [OpenAI API Documentation](https://platform.openai.com/docs)

## 📝 Next Steps

1. Complete the [setup guide](setup_guide.md)
2. Start with [Module 1: Basics](module_1_basics/01_introduction.md)
3. Build your first DSPy program!

---

**Ready to transform how you build with LLMs? Let's dive in! 🚀**
