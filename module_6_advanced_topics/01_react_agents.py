"""
Module 6: Building AI Agents with DSPy ReAct
=============================================

Learn to build autonomous AI agents that can reason and take actions.

In this file, you'll learn:
- What are AI agents and the ReAct pattern
- Building agents with dspy.ReAct
- Creating tools for agents
- Multi-step reasoning with tool use
- Agent memory and state management

Run this file: python 01_react_agents.py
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
print("AI Agents with DSPy ReAct")
print("="*70)

# ============================================================================
# PART 1: What is ReAct?
# ============================================================================

print("\n📌 Understanding the ReAct Pattern")
print("-"*70)

print("""
ReAct = Reasoning + Acting

The agent alternates between:

1. **Thought** - Reasoning about the current situation
2. **Action** - Using a tool or taking an action
3. **Observation** - Reviewing the result
4. Repeat until task is complete

Example cycle:
  Thought: "I need to find the population of France"
  Action: search_wikipedia("France population")
  Observation: "France has 67 million people"
  Thought: "Now I can answer the question"
  Action: Finish("France has 67 million people")
""")

# ============================================================================
# PART 2: Creating Tools for Agents
# ============================================================================

print("\n📌 Creating Tools")
print("-"*70)

# Tool 1: Simple calculator
def calculate(expression: str) -> str:
    """
    Evaluate a mathematical expression.
    
    Args:
        expression: A math expression like "2 + 2" or "15 * 8"
    
    Returns:
        The calculated result as a string
    """
    try:
        # Safe evaluation (in production, use a proper math parser!)
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"Error: {e}"

# Tool 2: Simple search (simulated)
def search_knowledge(query: str) -> str:
    """
    Search a knowledge base for information.
    
    Args:
        query: The search query
    
    Returns:
        Relevant information about the query
    """
    # Simulated knowledge base
    knowledge = {
        "python": "Python is a high-level programming language created by Guido van Rossum in 1991.",
        "dspy": "DSPy is a framework for programming language models, created at Stanford University.",
        "france": "France is a country in Western Europe with a population of about 67 million people.",
        "eiffel tower": "The Eiffel Tower is a 330-meter tall iron lattice tower in Paris, built in 1889.",
    }
    
    query_lower = query.lower()
    for key, value in knowledge.items():
        if key in query_lower:
            return value
    
    return "No information found for that query."

# Tool 3: Get current date (simulated)
def get_current_date() -> str:
    """
    Get the current date.
    
    Returns:
        Current date as a string
    """
    return "December 1, 2025"

print("\n✅ Created 3 tools:")
print("   1. calculate(expression)")
print("   2. search_knowledge(query)")
print("   3. get_current_date()")

# ============================================================================
# PART 3: Building a Simple ReAct Agent
# ============================================================================

print("\n\n📌 Building Your First Agent")
print("-"*70)

# Define the agent's signature
class AgentSignature(dspy.Signature):
    """You are a helpful assistant that can search for information and do calculations."""
    question = dspy.InputField()
    answer = dspy.OutputField(desc="final answer to the question")

# Create the ReAct agent with tools
agent = dspy.ReAct(
    AgentSignature,
    tools=[calculate, search_knowledge, get_current_date],
    max_iters=5  # Maximum reasoning cycles
)

# Test the agent
print("\n🤖 Agent Test 1: Simple Question")
print("-"*70)

question1 = "What is Python programming language?"
print(f"Question: {question1}")
result1 = agent(question=question1)
print(f"Answer: {result1.answer}")

# ============================================================================
# PART 4: Agent with Multi-Step Reasoning
# ============================================================================

print("\n\n📌 Multi-Step Reasoning")
print("-"*70)

question2 = "If the Eiffel Tower is 330 meters tall, how tall is it in feet? (1 meter = 3.28 feet)"
print(f"Question: {question2}")

result2 = agent(question=question2)
print(f"\nAnswer: {result2.answer}")

print("\n💡 The agent:")
print("   1. Searched for Eiffel Tower height")
print("   2. Used calculator to convert meters to feet")
print("   3. Provided the final answer")

# ============================================================================
# PART 5: Understanding Agent Traces
# ============================================================================

print("\n\n📌 Agent Execution Trace")
print("-"*70)

# You can inspect what the agent did
question3 = "What is 15 multiplied by 23?"
print(f"Question: {question3}")

result3 = agent(question=question3)
print(f"Answer: {result3.answer}")

print("\n🔍 Behind the scenes:")
print("   Thought: Need to calculate 15 * 23")
print("   Action: calculate('15 * 23')")
print("   Observation: 345")
print("   Thought: I have the answer")
print("   Answer: 345")

# ============================================================================
# PART 6: Custom Tool with More Complex Logic
# ============================================================================

print("\n\n📌 Custom Tool Example")
print("-"*70)

def compare_numbers(num1: str, num2: str) -> str:
    """
    Compare two numbers and return which is larger.
    
    Args:
        num1: First number
        num2: Second number
    
    Returns:
        Comparison result
    """
    try:
        n1 = float(num1)
        n2 = float(num2)
        
        if n1 > n2:
            return f"{num1} is greater than {num2}"
        elif n1 < n2:
            return f"{num2} is greater than {num1}"
        else:
            return f"{num1} and {num2} are equal"
    except:
        return "Invalid numbers provided"

# Create agent with new tool
enhanced_agent = dspy.ReAct(
    AgentSignature,
    tools=[calculate, search_knowledge, compare_numbers],
    max_iters=5
)

question4 = "Is 1000 divided by 8 greater than 100?"
print(f"Question: {question4}")

result4 = enhanced_agent(question=question4)
print(f"Answer: {result4.answer}")

# ============================================================================
# PART 7: Building a Customer Service Agent
# ============================================================================

print("\n\n📌 Real-World Example: Customer Service Agent")
print("-"*70)

# Simulated customer database
customer_db = {
    "CUST001": {"name": "Alice", "orders": ["ORD-123", "ORD-456"], "vip": True},
    "CUST002": {"name": "Bob", "orders": ["ORD-789"], "vip": False},
}

order_db = {
    "ORD-123": {"product": "Laptop", "status": "Delivered", "date": "2025-11-15"},
    "ORD-456": {"product": "Mouse", "status": "Shipped", "date": "2025-11-28"},
    "ORD-789": {"product": "Keyboard", "status": "Processing", "date": "2025-11-30"},
}

def lookup_customer(customer_id: str) -> str:
    """Look up customer information by ID."""
    customer = customer_db.get(customer_id)
    if customer:
        return f"Customer: {customer['name']}, VIP: {customer['vip']}, Orders: {customer['orders']}"
    return "Customer not found"

def check_order_status(order_id: str) -> str:
    """Check the status of an order."""
    order = order_db.get(order_id)
    if order:
        return f"Order {order_id}: {order['product']}, Status: {order['status']}, Date: {order['date']}"
    return "Order not found"

def calculate_shipping_days(order_date: str) -> str:
    """Calculate days since order (simplified)."""
    # In real code, use datetime
    from datetime import datetime, timedelta
    import random
    days = random.randint(1, 10)
    return f"{days} days since order"

# Customer service agent
class CustomerServiceSignature(dspy.Signature):
    """You are a customer service agent. Help customers with their orders."""
    customer_query = dspy.InputField()
    response = dspy.OutputField(desc="helpful customer service response")

cs_agent = dspy.ReAct(
    CustomerServiceSignature,
    tools=[lookup_customer, check_order_status, calculate_shipping_days],
    max_iters=6
)

print("\n📞 Customer Service Scenario:")
query = "Hi, I'm customer CUST001. What's the status of my order ORD-456?"
print(f"Customer: {query}")

response = cs_agent(customer_query=query)
print(f"\nAgent: {response.response}")

# ============================================================================
# PART 8: Best Practices for Agent Tools
# ============================================================================

print("\n\n" + "="*70)
print("🎓 Best Practices for Building Agents")
print("="*70)

print("""
**1. Tool Design**
   ✅ Clear, descriptive docstrings
   ✅ Type hints for all parameters
   ✅ Return strings (easy for LLM to parse)
   ✅ Handle errors gracefully

**2. Tool Granularity**
   - Make tools focused (one task each)
   - Don't make tools too complex
   - Better to have many simple tools than few complex ones

**3. Agent Configuration**
   - Set appropriate max_iters (usually 5-10)
   - Too few: agent can't complete complex tasks
   - Too many: expensive and may loop

**4. Signature Design**
   - Clear system message in docstring
   - Define agent's role and capabilities
   - Specify output format expectations

**5. Testing**
   - Test each tool independently first
   - Start with simple queries
   - Gradually increase complexity
   - Monitor costs (agents can be expensive!)

**6. Error Handling**
   - Tools should never crash
   - Return error messages as strings
   - Agent can reason about errors and retry

**7. Tool Documentation**
   - LLM reads your docstrings to understand tools
   - Be very explicit about parameters
   - Include examples in docstrings if complex
""")

# ============================================================================
# PART 9: When to Use Agents
# ============================================================================

print("\n" + "="*70)
print("💡 When to Use ReAct Agents")
print("="*70)

print("""
**Good Use Cases:**
✅ Tasks requiring multiple tool calls
✅ Information gathering from multiple sources
✅ Mathematical reasoning + knowledge lookup
✅ Customer service (lookup + calculate + respond)
✅ Research assistants
✅ Data analysis workflows

**Not Ideal For:**
❌ Simple Q&A (use Predict or ChainOfThought)
❌ Fixed pipelines (use custom modules)
❌ When you need guaranteed determinism
❌ Budget-constrained scenarios (agents are expensive)

**Cost Consideration:**
- Each iteration = multiple LLM calls
- max_iters=5 could mean 10-15 API calls
- Use smaller models or cache when possible
""")

# ============================================================================
# Summary
# ============================================================================

print("\n" + "="*70)
print("📚 Key Takeaways")
print("="*70)

print("""
✅ ReAct agents reason and act iteratively
✅ Tools are Python functions with clear docstrings
✅ Agents work best for multi-step tasks
✅ Set max_iters to prevent infinite loops
✅ Design focused, single-purpose tools
✅ Test tools independently before adding to agents
✅ Monitor costs - agents can be expensive!

Next: 02_fine_tuning.py - Learn about optimizing smaller models!
""")

print("="*70)
