import json
from typing import Dict, List, Tuple

def precision_recall_f1(pred_data: List[Dict], gold_data: List[Dict]) -> Dict[str, float]:
    """
    Compute precision, recall, and F1 across entity, relation, and personality levels.
    Each entity is matched by name before comparing internal fields.
    """

    # Build lookup tables by entity name
    gold_lookup = {item["entity"]: item for item in gold_data}
    pred_lookup = {item["entity"]: item for item in pred_data}

    # ENTITY-LEVEL COMPARISON
    gold_entities = set(gold_lookup.keys())
    pred_entities = set(pred_lookup.keys())

    correct_entities = gold_entities & pred_entities
    entity_precision = len(correct_entities) / len(pred_entities) if pred_entities else 0
    entity_recall = len(correct_entities) / len(gold_entities) if gold_entities else 0

    # RELATION & TRAIT COMPARISON
    correct_rel, total_pred_rel, total_gold_rel = 0, 0, 0
    correct_traits, total_pred_traits, total_gold_traits = 0, 0, 0

    for entity in correct_entities:
        gold_item = gold_lookup[entity]
        pred_item = pred_lookup[entity]

        # Compare relations as (relation, target) tuples
        gold_rels = {(r["relation"], r["target"]) for r in gold_item.get("relations", [])}
        pred_rels = {(r["relation"], r["target"]) for r in pred_item.get("relations", [])}
        total_gold_rel += len(gold_rels)
        total_pred_rel += len(pred_rels)
        correct_rel += len(gold_rels & pred_rels)

        # Compare traits (case-insensitive)
        gold_traits = {t.lower() for t in gold_item.get("personality_traits", [])}
        pred_traits = {t.lower() for t in pred_item.get("personality_traits", [])}
        total_gold_traits += len(gold_traits)
        total_pred_traits += len(pred_traits)
        correct_traits += len(gold_traits & pred_traits)

    # Compute precision, recall, F1 for relations and traits
    rel_precision = correct_rel / total_pred_rel if total_pred_rel else 0
    rel_recall = correct_rel / total_gold_rel if total_gold_rel else 0
    rel_f1 = (
        2 * rel_precision * rel_recall / (rel_precision + rel_recall + 1e-8)
        if rel_precision + rel_recall > 0
        else 0
    )

    trait_precision = correct_traits / total_pred_traits if total_pred_traits else 0
    trait_recall = correct_traits / total_gold_traits if total_gold_traits else 0
    trait_f1 = (
        2 * trait_precision * trait_recall / (trait_precision + trait_recall + 1e-8)
        if trait_precision + trait_recall > 0
        else 0
    )

    return {
        "entity_precision": round(entity_precision, 3),
        "entity_recall": round(entity_recall, 3),
        "relation_precision": round(rel_precision, 3),
        "relation_recall": round(rel_recall, 3),
        "relation_f1": round(rel_f1, 3),
        "trait_precision": round(trait_precision, 3),
        "trait_recall": round(trait_recall, 3),
        "trait_f1": round(trait_f1, 3),
    }