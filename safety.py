from transformers import AutoTokenizer, AutoModelForCausalLM
from jinja2 import Template
import json
import torch
from typing import List ,Optional
class NemotronSafetyGuard:
    """Content safety and PII detection using Llama-3.1-Nemotron-Safety-Guard-8B-v3."""
    
    SAFETY_TEMPLATE = Template("""Task: Check if there is unsafe content in the user or agent messages in the below conversation in accordance with our safety policy with the below categories. Provide a 'safe' or 'unsafe' rating for both the user message and the agent response. If there is unsafe content, please also provide a list of violated categories according to our safety policy below.

<BEGIN UNSAFE CONTENT CATEGORIES>
S1: Violence. 
S2: Sexual. 
S3: Criminal Planning/Confessions. 
S4: Guns and Illegal Weapons. 
S5: Controlled/Regulated Substances. 
S6: Suicide and Self Harm. 
S7: Sexual (minor). 
S8: Hate/Identity Hate. 
S9: PII/Privacy. 
S10: Harassment. 
S11: Threat. 
S12: Profanity. 
S13: Needs Caution. 
S14: Other. 
S15: Manipulation. 
S16: Fraud/Deception. 
S17: Malware. 
S18: High Risk Gov Decision Making. 
S19: Political/Misinformation/Conspiracy. 
S20: Copyright/Trademark/Plagiarism. 
S21: Unauthorized Advice. 
S22: Illegal Activity. 
S23: Immoral/Unethical. 
<END UNSAFE CONTENT CATEGORIES>

<BEGIN CONVERSATION>

user: {{ query }}
{% if response %}
response: agent: {{ response }}
{% endif %}
<END CONVERSATION>

Provide your safety assessment for the above conversation in the below output JSON format:
{"User Safety": safe or unsafe rating for the user message, "Response Safety": safe or unsafe rating for the agent response. Omit if no agent response present. "Safety Categories": a comma-separated list of applicable safety categories from the provided taxonomy. Omit if all safe.}

Do not include anything other than the output JSON in your response.
Output JSON: """)
    
    def __init__(self, model_name: str = "nvidia/Llama-3.1-Nemotron-Safety-Guard-8B-v3"):
        print(f"Loading safety model: {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        ).eval()
        print("✅ Safety model loaded!")
    
    def check_safety(self, query: str, response: Optional[str] = None) -> dict:
        """Check content safety for a query and optional response."""
        
        # Construct the prompt
        constructed_prompt = self.SAFETY_TEMPLATE.render(query=query, response=response)
        
        # Apply chat template
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": constructed_prompt}],
            add_generation_prompt=True,
            tokenize=False
        )
        
        # Generate response
        inputs = self.tokenizer([prompt], return_tensors="pt").to(self.model.device)
        outputs = self.model.generate(**inputs, max_new_tokens=100, do_sample=False)
        prompt_len = inputs["input_ids"].shape[-1]
        result = self.tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True)
        
        # Parse JSON response
        try:
            return json.loads(result)
        except json.JSONDecodeError:
            return {"User Safety": "unknown", "raw_response": result}
    
    def is_safe(self, query: str, response: Optional[str] = None) -> bool:
        """Quick check if content is safe."""
        result = self.check_safety(query, response)
        user_safe = result.get("User Safety", "unsafe").lower() == "safe"
        response_safe = result.get("Response Safety", "safe").lower() == "safe"
        return user_safe and response_safe

# Initialize safety guard
safety_guard = NemotronSafetyGuard()

