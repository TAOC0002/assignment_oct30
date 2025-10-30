import google.generativeai as genai

class GeminiModel:

    def __init__(self, api_key: str, model_name: str = "gemini-2.0-flash", temperature: float = 0):

        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)
        self.temperature = temperature

    def __call__(self, prompt: str, max_output_tokens: int = 512) -> str:

        response = self.model.generate_content(
            prompt,
            generation_config={
                "temperature": self.temperature,
                "max_output_tokens": max_output_tokens
            }
        )
        return response.text.strip()