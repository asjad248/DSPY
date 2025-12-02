"""
Practical Example: IT Application Support Agent
================================================

A real-world scenario showing how to build an intelligent support system
for application troubleshooting and ticket resolution.

This example demonstrates:
- Multi-tool agent for support operations
- Knowledge base integration
- Ticket management
- Escalation logic
- Common support workflows

Run this file: python practical_support_agent.py
"""

import os
from dotenv import load_dotenv
import dspy
from datetime import datetime
from typing import Dict, List

# Setup
load_dotenv()
lm = dspy.OpenAI(model=os.getenv("OPENAI_MODEL", "gpt-3.5-turbo"), 
                 api_key=os.getenv("OPENAI_API_KEY"))
dspy.settings.configure(lm=lm)

print("="*70)
print("IT Application Support Agent - Practical Example")
print("="*70)

# ============================================================================
# PART 1: Simulated Support System (Real-world structure)
# ============================================================================

print("\n📌 Support System Components")
print("-"*70)

# Simulated knowledge base (in production, this would be a database/vector DB)
KNOWLEDGE_BASE = {
    "login_failed": {
        "issue": "User cannot login to the application",
        "solutions": [
            "1. Check if Caps Lock is on",
            "2. Verify username format (should be email address)",
            "3. Reset password using 'Forgot Password' link",
            "4. Clear browser cache and cookies",
            "5. Check if account is locked (after 5 failed attempts)",
        ],
        "escalate_if": "Account locked or password reset doesn't work",
    },
    "slow_performance": {
        "issue": "Application is running slowly",
        "solutions": [
            "1. Check system requirements (8GB RAM minimum)",
            "2. Close unnecessary browser tabs",
            "3. Clear application cache",
            "4. Check internet connection speed (minimum 10 Mbps)",
            "5. Try different browser (Chrome/Edge recommended)",
        ],
        "escalate_if": "Performance issues persist after clearing cache",
    },
    "error_500": {
        "issue": "Internal Server Error (500)",
        "solutions": [
            "1. Refresh the page",
            "2. Clear browser cache",
            "3. Try in incognito/private mode",
            "4. Log out and log back in",
            "5. Check system status page",
        ],
        "escalate_if": "Error persists for more than 5 minutes",
    },
    "data_not_saving": {
        "issue": "Changes are not being saved",
        "solutions": [
            "1. Check internet connection",
            "2. Verify you clicked 'Save' button",
            "3. Check for validation errors (red highlights)",
            "4. Try saving again after refreshing",
            "5. Check if you have edit permissions",
        ],
        "escalate_if": "Data loss confirmed or permissions issue",
    },
    "report_not_generating": {
        "issue": "Reports are not generating or downloading",
        "solutions": [
            "1. Check date range (max 90 days)",
            "2. Disable popup blocker",
            "3. Try different file format (PDF/Excel/CSV)",
            "4. Check if data exists for selected filters",
            "5. Clear browser downloads folder",
        ],
        "escalate_if": "Report functionality broken for all users",
    },
}

# Simulated ticket database
TICKET_DB = {}
ticket_counter = 1000

# User database (simplified)
USER_DB = {
    "user001": {
        "name": "Alice Johnson",
        "email": "alice@company.com",
        "role": "Manager",
        "department": "Sales",
        "previous_tickets": ["TKT-995", "TKT-987"],
    },
    "user002": {
        "name": "Bob Smith", 
        "email": "bob@company.com",
        "role": "Analyst",
        "department": "Finance",
        "previous_tickets": [],
    },
}

print("\n✅ Support System Initialized:")
print(f"   - Knowledge Base: {len(KNOWLEDGE_BASE)} issue types")
print(f"   - User Database: {len(USER_DB)} users")
print(f"   - Ticket System: Ready")

# ============================================================================
# PART 2: Support Agent Tools
# ============================================================================

print("\n\n📌 Creating Support Tools")
print("-"*70)

def search_knowledge_base(issue_type: str) -> str:
    """
    Search knowledge base for solutions to common issues.
    
    Args:
        issue_type: Type of issue (e.g., 'login_failed', 'slow_performance')
    
    Returns:
        Solutions and troubleshooting steps
    """
    issue_type = issue_type.lower().replace(" ", "_")
    
    if issue_type in KNOWLEDGE_BASE:
        kb_entry = KNOWLEDGE_BASE[issue_type]
        solutions = "\n".join(kb_entry["solutions"])
        return f"""
Issue: {kb_entry['issue']}

Troubleshooting Steps:
{solutions}

Escalate if: {kb_entry['escalate_if']}
"""
    
    return "Issue type not found in knowledge base. Recommend escalation to L2 support."


def lookup_user(user_id: str) -> str:
    """
    Look up user information and history.
    
    Args:
        user_id: User identifier
    
    Returns:
        User information and ticket history
    """
    user = USER_DB.get(user_id)
    
    if user:
        history = ", ".join(user['previous_tickets']) if user['previous_tickets'] else "No previous tickets"
        return f"""
User Information:
- Name: {user['name']}
- Email: {user['email']}
- Role: {user['role']}
- Department: {user['department']}
- Previous Tickets: {history}
"""
    
    return f"User {user_id} not found in system."


def create_ticket(user_id: str, issue_summary: str, severity: str = "Medium") -> str:
    """
    Create a support ticket.
    
    Args:
        user_id: User identifier
        issue_summary: Brief description of the issue
        severity: Low, Medium, High, or Critical
    
    Returns:
        Ticket confirmation with ticket number
    """
    global ticket_counter
    
    ticket_id = f"TKT-{ticket_counter}"
    ticket_counter += 1
    
    user = USER_DB.get(user_id, {})
    
    ticket = {
        "ticket_id": ticket_id,
        "user_id": user_id,
        "user_name": user.get('name', 'Unknown'),
        "issue": issue_summary,
        "severity": severity,
        "status": "Open",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "assigned_to": "L2 Support" if severity in ["High", "Critical"] else "L1 Support",
    }
    
    TICKET_DB[ticket_id] = ticket
    
    return f"""
✅ Ticket Created Successfully

Ticket ID: {ticket_id}
User: {ticket['user_name']} ({user_id})
Issue: {issue_summary}
Severity: {severity}
Assigned To: {ticket['assigned_to']}
Status: Open
Created: {ticket['created_at']}

The support team will respond within:
- Critical: 1 hour
- High: 4 hours
- Medium: 24 hours
- Low: 48 hours
"""


def check_system_status(component: str = "all") -> str:
    """
    Check system status and known outages.
    
    Args:
        component: System component to check (all, auth, database, api)
    
    Returns:
        Current system status
    """
    # Simulated system status (in production, query monitoring system)
    status = {
        "auth": "Operational",
        "database": "Operational", 
        "api": "Operational",
        "web": "Operational",
        "reports": "Degraded Performance - investigating",
    }
    
    if component == "all":
        status_text = "\n".join([f"- {k.upper()}: {v}" for k, v in status.items()])
        return f"System Status:\n{status_text}"
    else:
        comp_status = status.get(component.lower(), "Unknown component")
        return f"{component.upper()} Status: {comp_status}"


def escalate_to_development(ticket_id: str, reason: str) -> str:
    """
    Escalate issue to development team.
    
    Args:
        ticket_id: Ticket identifier
        reason: Reason for escalation
    
    Returns:
        Escalation confirmation
    """
    if ticket_id in TICKET_DB:
        TICKET_DB[ticket_id]['assigned_to'] = "Development Team"
        TICKET_DB[ticket_id]['status'] = "Escalated"
        return f"""
⚠️ Escalated to Development Team

Ticket: {ticket_id}
Reason: {reason}
New Assignment: Development Team
Priority: High

Development team will investigate and provide updates.
"""
    
    return f"Ticket {ticket_id} not found."


print("\n✅ Created 5 Support Tools:")
print("   1. search_knowledge_base(issue_type)")
print("   2. lookup_user(user_id)")
print("   3. create_ticket(user_id, issue, severity)")
print("   4. check_system_status(component)")
print("   5. escalate_to_development(ticket_id, reason)")

# ============================================================================
# PART 3: Build Support Agent
# ============================================================================

print("\n\n📌 Building Support Agent")
print("-"*70)

class SupportAgentSignature(dspy.Signature):
    """You are an IT application support agent. Help users resolve technical issues efficiently.
    
    Use available tools to:
    - Search knowledge base for solutions
    - Look up user information
    - Create support tickets
    - Check system status
    - Escalate complex issues
    
    Be professional, empathetic, and solution-oriented.
    """
    
    support_request = dspy.InputField(desc="user's support request or issue description")
    user_id = dspy.InputField(desc="user identifier")
    response = dspy.OutputField(desc="helpful support response with resolution or next steps")

# Create the agent
support_agent = dspy.ReAct(
    SupportAgentSignature,
    tools=[
        search_knowledge_base,
        lookup_user,
        create_ticket,
        check_system_status,
        escalate_to_development,
    ],
    max_iters=7
)

print("✅ Support Agent Created with ReAct pattern")

# ============================================================================
# PART 4: Realistic Support Scenarios
# ============================================================================

print("\n\n" + "="*70)
print("Support Scenarios - Real-World Examples")
print("="*70)

# Scenario 1: Common Login Issue
print("\n📞 Scenario 1: Login Problem (Common Issue)")
print("-"*70)

request1 = """
Hi, I'm trying to log into the application but keep getting 
'Invalid credentials' error. I'm 100% sure my password is correct.
This started happening this morning.
"""

print(f"User ID: user001")
print(f"Request: {request1}")
print("\n🤖 Agent Processing...")

result1 = support_agent(
    support_request=request1,
    user_id="user001"
)

print(f"\n💬 Agent Response:")
print(result1.response)

# Scenario 2: Performance Issue  
print("\n\n📞 Scenario 2: Performance Complaint")
print("-"*70)

request2 = """
The application has been extremely slow today. Pages take forever to load
and sometimes I get timeout errors. Is there a system issue?
"""

print(f"User ID: user002")
print(f"Request: {request2}")
print("\n🤖 Agent Processing...")

result2 = support_agent(
    support_request=request2,
    user_id="user002"
)

print(f"\n💬 Agent Response:")
print(result2.response)

# Scenario 3: Complex Issue Needing Escalation
print("\n\n📞 Scenario 3: Complex Data Issue (Requires Escalation)")
print("-"*70)

request3 = """
I saved a critical report 2 hours ago, but now when I try to open it,
I get an error 500. The data is very important for today's presentation.
I tried refreshing and logging out but nothing works.
"""

print(f"User ID: user001")
print(f"Request: {request3}")
print("\n🤖 Agent Processing...")

result3 = support_agent(
    support_request=request3,
    user_id="user001"
)

print(f"\n💬 Agent Response:")
print(result3.response)

# ============================================================================
# PART 5: Metrics and Improvement
# ============================================================================

print("\n\n" + "="*70)
print("Support Agent Metrics & Improvement")
print("="*70)

print("""
**Key Performance Indicators:**

1. **First Contact Resolution (FCR)**
   - Target: >70% of issues resolved without escalation
   - Measure: Track tickets not escalated

2. **Average Handle Time (AHT)**
   - Target: <10 minutes per request
   - Measure: Agent iterations and response time

3. **Customer Satisfaction (CSAT)**
   - Target: >4.5/5.0 rating
   - Collect via feedback after resolution

4. **Knowledge Base Effectiveness**
   - Track which KB articles are most used
   - Update based on unresolved issues

**Improvement Strategy:**

Week 1-2: Deploy agent, collect data
  ↓
Week 3: Analyze common failures
  ↓
Week 4: Update knowledge base with new solutions
  ↓
Week 5: Re-train agent with real support tickets
  ↓
Week 6: Optimize prompts using BootstrapFewShot
  ↓
Deploy improved version
""")

# ============================================================================
# PART 6: Fine-Tuning for Support Domain
# ============================================================================

print("\n\n📌 Fine-Tuning Strategy for Support Agent")
print("-"*70)

print("""
**Phase 1: Collect Real Data (Month 1)**
- Log all support conversations
- Track successful vs failed resolutions
- Collect user feedback ratings

**Phase 2: Create Training Dataset (Month 2)**
- Extract high-rated conversations (CSAT >= 4)
- Include various issue types
- Add domain-specific terminology
- Minimum 200 examples needed

**Phase 3: Optimize (Month 3)**

Option A: Prompt Optimization (Faster)
```python
from dspy.teleprompt import BootstrapFewShot

# Define success metric
def support_quality_metric(example, pred):
    # Check if resolution was provided
    has_solution = any(word in pred.response.lower() 
                      for word in ['try', 'check', 'solution', 'ticket'])
    
    # Check if appropriate tool was used
    used_kb = 'knowledge' in str(pred).lower()
    
    return has_solution and used_kb

# Optimize
optimizer = BootstrapFewShot(metric=support_quality_metric)
optimized_agent = optimizer.compile(
    student=support_agent,
    trainset=support_conversations
)
```

Option B: Fine-Tune Small Model (Better Long-term)
```python
# Use GPT-4 to generate high-quality responses
teacher = dspy.OpenAI(model='gpt-4')
teacher_agent = dspy.ReAct(SupportAgentSignature, tools=tools)

# Generate training data
training_data = []
for request in unlabeled_requests:
    response = teacher_agent(support_request=request)
    training_data.append(response)

# Fine-tune smaller, faster model
student = dspy.HFModel('llama-2-7b')  # Much cheaper
finetuner = BootstrapFinetune(metric=support_quality_metric)
production_agent = finetuner.compile(student, trainset=training_data)

# Result: 10x cheaper, 3x faster!
```

**Expected ROI:**

Current: GPT-3.5 at 1000 requests/day
- Cost: $30/month
- Latency: 800ms average

After Fine-tuning: Llama-2-7B
- Cost: $3/month (hosted on your server)
- Latency: 200ms average
- Savings: $324/year

Breakeven: ~2 months
""")

# ============================================================================
# PART 7: Production Deployment
# ============================================================================

print("\n" + "="*70)
print("Production Deployment Checklist")
print("="*70)

print("""
**Pre-Deployment:**
☐ Test agent with 100+ real support scenarios
☐ Set up monitoring (response time, resolution rate)
☐ Configure fallback to human agent
☐ Prepare knowledge base for common issues
☐ Train support team on agent oversight

**Deployment Strategy:**
☐ Week 1: 10% of tickets route to agent (shadow mode)
☐ Week 2: 25% of tickets if FCR > 60%
☐ Week 3: 50% of tickets if FCR > 70%
☐ Week 4: 75% of low-priority tickets
☐ Week 5+: 90% of L1 support, humans handle escalations

**Monitoring & Alerts:**
☐ FCR drops below 65% → Alert support manager
☐ Error rate > 5% → Fallback to human agents
☐ Average handle time > 15 min → Review workflows
☐ CSAT < 4.0 → Emergency review

**Integration Points:**
- Ticketing System: Jira, ServiceNow, Zendesk
- Knowledge Base: Confluence, SharePoint
- User Directory: Active Directory, Okta
- Monitoring: DataDog, New Relic, Grafana
- Chat Interface: Slack, MS Teams, Web Chat
""")

# ============================================================================
# Summary
# ============================================================================

print("\n" + "="*70)
print("📚 Key Takeaways - Practical Support Agent")
print("="*70)

print("""
✅ **Multi-Tool Integration**
   - Knowledge base search
   - User lookup
   - Ticket management
   - System status checks
   - Smart escalation

✅ **Real-World Workflows**
   - Common issue resolution (70%+ cases)
   - Automatic ticket creation
   - Escalation when needed
   - System-aware responses

✅ **Production Metrics**
   - First Contact Resolution
   - Average Handle Time
   - Customer Satisfaction
   - Knowledge Base effectiveness

✅ **Optimization Path**
   - Start with GPT-3.5 + prompting
   - Collect real support data
   - Fine-tune for cost savings
   - Continuous improvement

✅ **ROI Focus**
   - Reduce support costs 60-80%
   - Improve response times 5x
   - 24/7 availability
   - Consistent quality

**This pattern works for:**
- IT Application Support
- Customer Service
- Help Desk Operations
- Technical Support
- Product Support

**Next Steps:**
1. Adapt tools to your support system
2. Build knowledge base from real tickets
3. Deploy in shadow mode
4. Collect feedback and optimize
5. Scale gradually with monitoring
""")

print("="*70)
print("\n✨ Practical support agent example complete!")
print("   Adapt this pattern for your organization's needs.")
print("="*70)
