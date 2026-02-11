from openai import OpenAI
import base64
from PIL import Image
from app.config import settings
class NemotronLLM:
    """Wrapper for Nemotron models via NVIDIA API."""
    
    def __init__(self, api_key: str):
        self.client = OpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=api_key
        )
    
    def generate(
        self,
        prompt: str,
        model: str = "nvidia/nemotron-3-nano-30b-a3b",
        enable_thinking: bool = True,
        max_tokens: int = 4096
    ) -> str:
        """Generate a response using Nemotron 3 Nano."""
        
        extra_body = {}
        if enable_thinking:
            extra_body = {
                "reasoning_budget": 4096,
                "chat_template_kwargs": {"enable_thinking": True}
            }
        
        completion = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            top_p=0.95,
            max_tokens=max_tokens,
            extra_body=extra_body if extra_body else None,
            stream=False
        )
        
        return completion.choices[0].message.content
    
    def describe_image(
        self,
        image: Image.Image,
        query: str = "Describe this image in detail."
    ) -> str:
        """Describe an image using Nemotron Nano VL."""
        
        # Convert image to base64
        from io import BytesIO
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        base64_image = base64.b64encode(buffer.getvalue()).decode("utf-8")
        
        completion = self.client.chat.completions.create(
            model="nvidia/nemotron-nano-12b-v2-vl",
            messages=[
                {
                    "role": "system",
                    "content": "/no_think"  # Fast mode without extended reasoning
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": query},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{base64_image}"
                            }
                        }
                    ]
                }
            ],
            max_tokens=1024,
            temperature=0.7
        )
        
        return completion.choices[0].message.content

# Initialize LLM

llm = NemotronLLM(settings.NVIDIA_API_KEY)
print("✅ Nemotron LLM initialized!")
