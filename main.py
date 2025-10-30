
from dotenv import load_dotenv
import os
import argparse

from model import GeminiModel
from template import PromptTemplate
from utils import *
from metrics import precision_recall_f1
from db import Neo4jConnector

parser = argparse.ArgumentParser()
parser.add_argument("--input", type=str, required=True, help="Path to the input file")
parser.add_argument("--verbose", action="store_true", help="Enable verbose mode")
parser.add_argument("--save_to_output", action="store_true", help="Save results to output folder")
parser.add_argument("--write_to_db", action="store_true", help="Write results to a neo4j database")
parser.add_argument("--do_eval", action="store_true", help="Evaluate results with gold standards")
parser.add_argument("--enable_coref", action="store_true", help="Enable to resolve coreference")
parser.add_argument("--demo_file", type=str, default="test/demo.json", help="Path to demonstations for in-context learning")
parser.add_argument("--output_folder", type=str, default="test/output", help="Output folder")
parser.add_argument("--ground_truths", type=str, default="test/ground_truths.json", help="Ground truths of the input paragraph")
parser.add_argument("--sentences_per_paragraph", type=int, default=3, help="Sentence per paragraph for splitting")

if __name__ == "__main__":

    # 0. Argument parsing
    args = parser.parse_args()
    input_file = args.input
    demo_file = args.demo_file
    assert input_file != None
    assert demo_file != None

    if args.do_eval:
        ground_truths = load_ground_truths_from_json(args.ground_truths)

    if args.save_to_output:
        if not os.path.exists(args.output_folder):
            os.makedirs(args.output_folder)
            print(f"Folder created: {args.output_folder}")
        print(f"Outputs will be saved to: {args.output_folder}")


    # 1. Load model
    load_dotenv()
    api_key = os.getenv("API_KEY")
    gemini = GeminiModel(api_key=api_key)


    # 2. Load demonstrations
    demonstrations = load_demos_from_json(demo_file)
    prompt_builder = PromptTemplate()
    prompt_builder.load_demonstrations(demonstrations)


    # 3. Preprocess input document
    inputs = load_inputs_from_txt(input_file)   # Read in text document
    inputs = clean_text(inputs)                 # Text cleaning
    paragraphs = split_into_paragraphs(inputs, sentences_per_paragraph=args.sentences_per_paragraph)  # Split into paragraphs
    if args.enable_coref:
        paragraphs = resolve_coref(paragraphs)  # Resolve coreference


    # 4. Construct final prompt and run inference
    results = []
    for paragraph in paragraphs:
        full_prompt = prompt_builder.format_prompt(paragraph)
        result = gemini(full_prompt)
        results.append(result)
        if args.verbose:
            print("=== Input Paragraph ===")
            print(paragraph)
            print("\n=== Model Output ===")
            print(result)
    

    # 5. Merge and deduplication
    aggregated_results = merge_and_deduplicate(results)
    if args.verbose:
        print(aggregated_results)
    if args.save_to_output:
        output_path = os.path.join(args.output_folder, "output.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(aggregated_results, f, indent=4)
        print(f'Model outputs saved to {output_path}')
    

    # 6. Calculate metrics
    if args.do_eval:
        eval_results = precision_recall_f1(aggregated_results, ground_truths)
        if args.save_to_output:
            output_path = os.path.join(args.output_folder, "scores.json")
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(eval_results, f, indent=4)
            print(f'Evaluation outputs saved to {output_path}')

        for key, value in eval_results.items():
            print(f"{key:20}: {value:.3f}")
        

    # 7. Write KG to Neo4j for visualization
    if args.write_to_db:
        # Initialize connector
        passwd = os.getenv("DB_PASSWD")
        neo4j = Neo4jConnector("bolt://localhost:7687", "neo4j", passwd)

        # Insert data: First insert all entities and then all relations
        for item in aggregated_results:
            neo4j.add_entity(item["entity"], item["type"], item["personality_traits"])
        
        for item in aggregated_results:
            for rel in item["relations"]:
                neo4j.add_relation(item["entity"], rel["target"], rel["relation"])

        neo4j.close()