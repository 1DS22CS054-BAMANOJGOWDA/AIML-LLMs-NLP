from utils.rag_pipeline import RFPExtractor
import json, os

def process_bid(folder, output):
    print(f"\nProcessing folder: {folder}")
    extractor = RFPExtractor(folder)
    data = extractor.extract_fields()
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    print(f"✅ Extraction complete! Output saved to {output}")

if __name__ == "__main__":
    for bid in ["bid1", "bid2"]:
        process_bid(f"data/{bid}", f"output/{bid}_output.json")
