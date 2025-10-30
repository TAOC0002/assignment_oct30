from typing import List, Dict, Optional

default_template = """
You are an expert information extraction model.
Given the following demonstrations, extract entities and relations.
Relations can be one of the following: (person)admires(person), (person)dislikes(person), (person)friend_of(person), (person)lives_in(country), (country)has_city(city)
Entity types can be one of the following: person, country, city
If the entity is a person, categorize its personality into one of the four temperaments: sanguine, choleric, phlegmatic, melancholic, neutral
{demonstrations}

Now process the following text:
Input: {inputs}

Expected output format:
{output_format}
"""

default_output_format = 'A list of JSON, e.g [ { "entity": "...", "type": "...", "relations": [ {"relation": "...", "target": "..."} ], "personality_traits": ["..."] } ]'

class PromptTemplate:

    def __init__(self, template: str = None, output_format: str = None):

        self.template = template if template else default_template
        self.demonstrations: List[Dict[str, str]] = []
        self.output_format = output_format if output_format else default_output_format

    def load_demonstrations(self, demos: List[Dict[str, str]]):

        demo_text = ""
        for demo in demos:
            demo_text += f"Input: {demo['input']}\nOutput: {demo['output']}\n\n"
        self.demonstrations = demo_text

    def format_prompt(self, user_input: str) -> str:

        formatted_prompt = self.template.format(
            demonstrations=self.demonstrations.strip(),
            inputs=user_input.strip(),
            output_format=self.output_format
        )
        return formatted_prompt.strip()