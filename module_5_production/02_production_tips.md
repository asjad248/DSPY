# Module 5: Production Best Practices

Essential practices for deploying DSPy applications to production.

## 🎯 Error Handling

### 1. **Handle API Failures**

```python
import time
from openai import RateLimitError, APIError

def safe_predict(predictor, max_retries=3, **kwargs):
    """Predict with retry logic."""
    for attempt in range(max_retries):
        try:
            return predictor(**kwargs)
        except RateLimitError:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # Exponential backoff
                continue
            raise
        except APIError as e:
            print(f"API error: {e}")
            if attempt < max_retries - 1:
                continue
            raise
```

### 2. **Validate Outputs**

```python
class ValidatedQA(dspy.Module):
    def __init__(self):
        super().__init__()
        self.qa = dspy.ChainOfThought("question -> answer")
    
    def forward(self, question):
        result = self.qa(question=question)
        
        # Validate answer
        if not result.answer or len(result.answer.strip()) < 5:
            # Retry or use fallback
            result = self.qa(question=question)
        
        return result
```

### 3. **Timeouts and Circuit Breakers**

```python
import asyncio

async def predict_with_timeout(predictor, timeout=10, **kwargs):
    """Run prediction with timeout."""
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(predictor, **kwargs),
            timeout=timeout
        )
    except asyncio.TimeoutError:
        return {"error": "Timeout", "answer": None}
```

## 📊 Monitoring and Logging

### Track Important Metrics

```python
import logging
import time

logger = logging.getLogger(__name__)

class MonitoredModule(dspy.Module):
    def __init__(self, base_module):
        super().__init__()
        self.module = base_module
    
    def forward(self, **kwargs):
        start_time = time.time()
        
        try:
            result = self.module(**kwargs)
            latency = time.time() - start_time
            
            # Log success
            logger.info(f"Success: latency={latency:.2f}s")
            
            return result
        
        except Exception as e:
            latency = time.time() - start_time
            logger.error(f"Error: {e}, latency={latency:.2f}s")
            raise
```

## 💰 Cost Management

### 1. **Track Token Usage**

```python
class CostTracker:
    def __init__(self):
        self.total_tokens = 0
        self.total_cost = 0
    
    def track(self, model, input_tokens, output_tokens):
        # Pricing (update as needed)
        prices = {
            "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015},  # per 1K tokens
            "gpt-4": {"input": 0.03, "output": 0.06},
        }
        
        price = prices.get(model, prices["gpt-3.5-turbo"])
        cost = (input_tokens * price["input"] + output_tokens * price["output"]) / 1000
        
        self.total_tokens += (input_tokens + output_tokens)
        self.total_cost += cost
        
        return cost
```

### 2. **Caching**

```python
import hashlib
import json
from functools import lru_cache

class CachedPredictor:
    def __init__(self, predictor, cache_size=1000):
        self.predictor = predictor
        self.cache = {}
    
    def __call__(self, **kwargs):
        # Create cache key
        key = hashlib.md5(json.dumps(kwargs, sort_keys=True).encode()).hexdigest()
        
        if key in self.cache:
            return self.cache[key]
        
        result = self.predictor(**kwargs)
        self.cache[key] = result
        
        # Simple LRU
        if len(self.cache) > 1000:
            self.cache.pop(next(iter(self.cache)))
        
        return result
```

## 🚀 Performance Optimization

### 1. **Batch Processing**

```python
async def batch_predict(predictor, questions, batch_size=10):
    """Process questions in batches."""
    results = []
    
    for i in range(0, len(questions), batch_size):
        batch = questions[i:i+batch_size]
        
        # Process batch concurrently
        batch_results = await asyncio.gather(*[
            asyncio.to_thread(predictor, question=q)
            for q in batch
        ])
        
        results.extend(batch_results)
    
    return results
```

### 2. **Prompt Optimization**

- Use optimizers on representative data
- Save optimized prompts for production
- Version control your prompts
- A/B test improvements

### 3. **Model Selection**

- Use cheaper models for simple tasks
- Route based on complexity
- Fall back to simpler models on errors

## 🔒 Security

### 1. **Input Validation**

```python
def sanitize_input(text, max_length=1000):
    """Sanitize user input."""
    # Trim length
    text = text[:max_length]
    
    # Remove potential injection attempts
    dangerous_patterns = ["ignore previous", "system:", "<script>"]
    for pattern in dangerous_patterns:
        if pattern in text.lower():
            raise ValueError("Potentially dangerous input detected")
    
    return text.strip()
```

### 2. **Output Filtering**

```python
def filter_output(answer):
    """Filter sensitive information from outputs."""
    # Remove potential PII patterns
    import re
    
    # Email addresses
    answer = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]', answer)
    
    # Phone numbers
    answer = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '[PHONE]', answer)
    
    return answer
```

## 📦 Deployment Checklist

- [ ] Error handling and retries implemented
- [ ] Logging and monitoring in place
- [ ] Cost tracking enabled
- [ ] Caching for common queries
- [ ] Input validation and sanitization
- [ ] Output filtering for sensitive data
- [ ] Rate limiting configured
- [ ] Timeouts set appropriately
- [ ] Graceful degradation on failures
- [ ] Optimized prompts deployed
- [ ] A/B testing framework ready
- [ ] Documentation updated
- [ ] Load testing completed
- [ ] Backup LLM provider configured

## 🎯 Common Patterns

### Health Check Endpoint

```python
async def health_check():
    """Check if LLM service is healthy."""
    try:
        test_pred = dspy.Predict("test -> response")
        result = await predict_with_timeout(test_pred, timeout=5, test="ping")
        return {"status": "healthy", "latency": "fast"}
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}
```

### Graceful Degradation

```python
def predict_with_fallback(primary, fallback, **kwargs):
    """Try primary, fall back to simpler version on failure."""
    try:
        return primary(**kwargs)
    except Exception as e:
        logger.warning(f"Primary failed: {e}, using fallback")
        return fallback(**kwargs)
```

---

**You've completed the DSPy learning curriculum! 🎉**

You now know how to:
- Build DSPy programs with signatures and modules
- Optimize with metrics and compilers
- Create advanced systems like RAG
- Deploy to production safely

**Next steps**: Build your own project!
