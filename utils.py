import json
import re
import html
from typing import List, Dict
import nltk
nltk.download('punkt')
from nltk.tokenize import sent_tokenize
from fastcoref import FCoref


def load_demos_from_json(file_path: str) -> List[Dict[str, str]]:

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            demos = json.load(f)

        for i, demo in enumerate(demos):
            if not isinstance(demo, dict) or "input" not in demo or "output" not in demo:
                raise ValueError(f"Invalid format at index {i}: each entry must contain 'input' and 'output' keys.")

        print(f"✅ Loaded {len(demos)} demonstrations from {file_path}")
        return demos

    except FileNotFoundError:
        raise FileNotFoundError(f"❌ File not found: {file_path}")
    
    except json.JSONDecodeError as e:
        raise ValueError(f"❌ JSON decoding error: {e}")


def load_ground_truths_from_json(file_path: str) -> List[Dict[str, str]]:

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            gt = json.load(f)

        print(f"✅ Loaded ground truths from {file_path}")
        return gt

    except FileNotFoundError:
        raise FileNotFoundError(f"❌ File not found: {file_path}")
    
    except json.JSONDecodeError as e:
        raise ValueError(f"❌ JSON decoding error: {e}")


def load_inputs_from_txt(file_path: str) -> str:

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            inputs = f.read()

        print(f"✅ Successfully loaded {file_path} ({len(inputs)} characters)")
        return inputs

    except FileNotFoundError:
        raise FileNotFoundError(f"❌ File not found: {file_path}")


def split_into_paragraphs(text: str, sentences_per_paragraph: int = 3) -> List[str]:
    """
    Split raw text input into paragraphs of three sentences each
    """
    sentences = sent_tokenize(text)
    sentences = [s.strip() for s in sentences if s.strip()]

    # Group into paragraphs
    paragraphs = []
    for i in range(0, len(sentences), sentences_per_paragraph):
        para = ' '.join(sentences[i:i + sentences_per_paragraph])
        paragraphs.append(para)

    return paragraphs


def merge_and_deduplicate(outputs: List[str]) -> List[Dict]:
    """
    Merge multiple model outputs (JSON strings) by entity, 
    combining and deduplicating their relations and traits.

    Args:
        outputs (List[str]): A list of JSON strings, each representing extracted entities.

    Returns:
        List[Dict]: A merged, deduplicated list of entity dictionaries.
    """
    merged = {}

    for output_str in outputs:
        try:
            output_str = output_str.replace("```json", "")
            output_str = output_str.replace("```", "")
            entities = json.loads(output_str)
        except json.JSONDecodeError:
            print(f"⚠️ Skipping invalid JSON: {output_str[:80]}...")
            continue

        for entity in entities:
            name = entity.get("entity")
            if not name:
                continue

            # Initialize entry if not exists
            if name not in merged:
                merged[name] = {
                    "entity": name,
                    "type": entity.get("type", "Unknown"),
                    "relations": set(),
                    "personality_traits": set()
                }

            # Merge relations as tuples (relation, target)
            for r in entity.get("relations", []):
                rel_tuple = (r.get("relation"), r.get("target"))
                if all(rel_tuple):
                    merged[name]["relations"].add(rel_tuple)

            # Merge traits (case-insensitive)
            for trait in entity.get("personality_traits", []):
                merged[name]["personality_traits"].add(trait.strip().capitalize())

    # Convert sets back to JSON-friendly lists
    merged_list = []
    for ent in merged.values():
        merged_list.append({
            "entity": ent["entity"],
            "type": ent["type"],
            "relations": [
                {"relation": r[0], "target": r[1]} for r in sorted(ent["relations"])
            ],
            "personality_traits": sorted(ent["personality_traits"])
        })

    return merged_list


def resolve_coref(texts: str) -> str:
    """
    Resolve coreferences by replacing pronouns to its reference
    """

    model = FCoref(device='cpu')
    preds = model.predict(texts=texts)

    for idx in range(len(texts)):
        clusters = preds[idx].get_clusters(as_strings=False)
        text = texts[idx]

        flat_spans = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            first_start, first_end = cluster[0]
            main_word = text[first_start:first_end]
            for span in cluster:
                flat_spans.append((span, main_word))
        
        # Sort spans in reverse order of start index to preserve offsets
        flat_spans.sort(key=lambda x: x[0][0], reverse=True)

        # Perform replacements
        for (start, end), main_word in flat_spans:
            text = text[:start] + main_word + text[end:]
        
        texts[idx] = text

    return texts, preds


def clean_text(text: str) -> str:
    """
    Clean a text string by removing emojis, URLs, emails, HTML tags,
    non-ASCII characters, and extra whitespaces, then lowercasing it.
    """

    # 1. Unescape HTML entities (e.g., &amp; → &)
    text = html.unescape(text)

    # 2. Remove HTML tags
    text = re.sub(r'<[^>]+>', '', text)

    # 3. Remove URLs
    text = re.sub(r'http\S+|www\.\S+', '', text)

    # 4. Remove email addresses
    text = re.sub(r'\S+@\S+\.\S+', '', text)

    # 5. Remove emojis and other pictographic symbols
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"  # emoticons
        "\U0001F300-\U0001F5FF"  # symbols & pictographs
        "\U0001F680-\U0001F6FF"  # transport & map symbols
        "\U0001F1E0-\U0001F1FF"  # flags
        "\U00002500-\U00002BEF"  # Chinese characters
        "\U00002702-\U000027B0"
        "\U00002702-\U000027B0"
        "\U000024C2-\U0001F251"
        "]+",
        flags=re.UNICODE,
    )
    text = emoji_pattern.sub(r'', text)

    # 6. Remove non-ASCII characters
    text = re.sub(r'[^\x00-\x7f]', r'', text)

    # 7. Convert to lowercase
    text = text.lower()

    # 8. Remove extra whitespace (spaces, tabs, newlines)
    text = re.sub(r'\s+', ' ', text).strip()

    return text