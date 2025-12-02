# Module 6: Advanced Topics

Welcome to the advanced module! This module covers cutting-edge DSPy concepts.

## 🎯 What You'll Learn

- **AI Agents with ReAct** - Building autonomous agents that reason and act
- **Fine-Tuning** - Optimizing smaller models vs prompt engineering
- **Human-in-the-Loop** - Incorporating human feedback to improve systems

## 📚 Module Contents

### [01_react_agents.py](01_react_agents.py) - AI Agents

**Topics Covered:**
- Understanding the ReAct pattern (Reasoning + Acting)
- Creating tools for agents
- Multi-step reasoning with tool use
- Real-world customer service agent example
- Best practices for agent design

**Key Concepts:**
```python
# ReAct agent with tools
agent = dspy.ReAct(
    AgentSignature,
    tools=[search, calculate, lookup],
    max_iters=5
)
```

**Run it:**
```bash
python 01_react_agents.py
```

---

### [02_fine_tuning.py](02_fine_tuning.py) - Fine-Tuning

**Topics Covered:**
- When to fine-tune vs prompt engineer
- DSPy's optimization approaches
- Knowledge distillation (large → small models)
- Cost/benefit analysis
- Different DSPy optimizers explained

**Key Decision:**
```
High volume (100K+ req/month) + Good data → Fine-tune
Low volume or rapid iteration → Prompt optimization
```

**Run it:**
```bash
python 02_fine_tuning.py
```

---

### [03_human_feedback.py](03_human_feedback.py) - Human-in-the-Loop

**Topics Covered:**
- Human-in-the-Loop (HITL) patterns
- Collecting and using feedback
- Active learning (ask humans for help on hard cases)
- Real-time approval workflows
- RLHF vs DSPy's feedback approach
- Production HITL workflows

**Feedback Loop:**
```
User Feedback → Training Data → Optimizer → Better System
```

**Run it:**
```bash
python 03_human_feedback.py
```

---

## 🎨 Real-World Applications

### **AI Agents** - When to Use
- ✅ Customer service chatbots
- ✅ Research assistants
- ✅ Automated data analysis
- ✅ Multi-step workflows
- ❌ Simple Q&A (use ChainOfThought instead)

### **Fine-Tuning** - When to Use
- ✅ High-volume production (>100K requests/month)
- ✅ Need faster/cheaper inference
- ✅ Domain-specific language (medical, legal)
- ❌ Rapid prototyping
- ❌ Limited training data

### **Human Feedback** - When to Use
- ✅ All production systems (collect feedback!)
- ✅ High-stakes decisions (require approval)
- ✅ Continuous improvement goals
- ✅ Quality assurance workflows

---

## 💡 Practical Examples

### Example 1: E-commerce Agent
```python
# Agent with product lookup + order creation tools
tools = [search_products, check_inventory, create_order]
agent = dspy.ReAct(EcommerceSignature, tools=tools)

query = "Find me a laptop under $1000 and create an order"
result = agent(query=query)
```

### Example 2: Distilling GPT-4 → Llama
```python
# Use expensive GPT-4 to generate training data
teacher = dspy.OpenAI(model='gpt-4')
outputs = [teacher(q) for q in questions]

# Train cheaper Llama on GPT-4's outputs
student = dspy.HFModel('llama-2-7b')
finetuner = BootstrapFinetune(metric=quality_metric)
optimized = finetuner.compile(student, trainset=outputs)
```

### Example 3: Feedback Loop
```python
# Collect user feedback
feedback_store.add_feedback(
    query=question,
    response=answer,
    rating=5,
    correction=None
)

# Weekly: convert to training data
trainset = feedback_to_training_data(feedback_store)

# Optimize system
optimizer = BootstrapFewShot(metric=user_satisfaction)
improved = optimizer.compile(system, trainset=trainset)
```

---

## 🏆 Best Practices

### Agent Design
1. **Keep tools focused** - One tool = one task
2. **Clear docstrings** - LLM reads them!
3. **Return strings** - Easy to parse
4. **Set max_iters** - Prevent infinite loops
5. **Handle errors gracefully** - Tools shouldn't crash

### Fine-Tuning Decisions
1. **Calculate ROI** - Does volume justify setup time?
2. **Start with prompts** - Faster iteration
3. **Collect data first** - Need 100+ examples
4. **Use distillation** - Learn from better models
5. **Monitor performance** - Continuous evaluation

### Feedback Collection
1. **Make it easy** - Thumbs up/down is enough
2. **Focus active learning** - Ask about uncertain cases
3. **Weekly optimization** - Regular improvement cycles
4. **Track metrics** - Measure feedback impact
5. **Close the loop** - Show users their impact

---

## 🚀 Getting Started

1. **Start with agents**:
   ```bash
   python 01_react_agents.py
   ```

2. **Understand fine-tuning trade-offs**:
   ```bash
   python 02_fine_tuning.py
   ```

3. **Learn feedback patterns**:
   ```bash
   python 03_human_feedback.py
   ```

---

## 📊 Comparison Table

| Technique | Setup Time | Cost/Request | Quality | Best For |
|-----------|-----------|--------------|---------|----------|
| **Prompt Engineering** | Hours | $$$ | Good | Low volume, rapid iteration |
| **Fine-Tuning** | Days | $ | Excellent | High volume, specialized |
| **Agents** | Hours | $$$ | Variable | Multi-step tasks |
| **HITL** | Weeks | $$ | Improving | Production systems |

---

## 📚 Further Reading

- [DSPy ReAct Documentation](https://dspy-docs.vercel.app/docs/building-blocks/solving_your_task#example-3-using-tools-with-react)
- [Fine-Tuning vs Prompting](https://dspy-docs.vercel.app/)
- [Active Learning Patterns](https://en.wikipedia.org/wiki/Active_learning_(machine_learning))

---

## ✨ What's Next?

After completing this module, you'll be able to:
- Build production-grade AI agents
- Make informed fine-tuning decisions
- Implement feedback-driven improvement cycles
- Deploy and maintain DSPy systems at scale

**Congratulations on completing the advanced module!** 🎉

Head back to the main [README](../README.md) to review the complete learning path.
