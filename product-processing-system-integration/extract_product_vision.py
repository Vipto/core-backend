import sys
import os
import json
import argparse
from io import BytesIO
from pathlib import Path
from PIL import Image
from ollama import chat

def extract_with_vision(image_path: str, model_name: str = "gemma3:4b") -> dict:
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at: {image_path}")

    print("\n[1/2] Loading image bytes...")
    # Normalize formats such as AVIF to JPEG, which Ollama can decode reliably.
    with Image.open(image_path) as image:
        image_bytes_buffer = BytesIO()
        image.convert("RGB").save(image_bytes_buffer, format="JPEG", quality=95)
        image_bytes = image_bytes_buffer.getvalue()

    print(f"[2/2] Running vision inference via local Ollama ({model_name})...")

    prompt = """Analyze this product photograph in detail.
Extract complete e-commerce product catalog metadata.

Guidelines:
- Read any visible text, brand names, or model names on the product/packaging.
- Determine the actual physical color of the product (e.g. Pink, White, Black, Navy).
- Provide clean e-commerce search tags.
- Also provide 'booru_tags' (comma-separated visual style keywords) for image generation.

Respond ONLY with a valid JSON object matching this schema:
{
  "name": "Full product title including brand name and model/flavor",
  "category": "E-commerce category (e.g. Beverages, Footwear, Apparel, Electronics)",
  "color": "Actual physical product color",
  "tags": ["search", "keywords", "for", "catalog"],
  "description": "Clean 1-2 sentence marketing description for customers",
  "booru_tags": ["visual", "style", "keywords", "for", "background", "generation"]
}"""

    try:
        response = chat(
            model=model_name,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                    "images": [image_bytes], # Pass raw image bytes
                }
            ],
            format="json",
            options={"temperature": 0}
        )
        return json.loads(response.message.content)
    except Exception as e:
        print(f"\n[!] Error during vision inference: {e}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Extract product metadata using local Vision LLM")
    parser.add_argument("image", help="Path to input product image")
    parser.add_argument("--model", default="gemma3:4b", help="Vision model in Ollama (default: gemma3:4b)")
    args = parser.parse_args()

    data = extract_with_vision(args.image, model_name=args.model)

    print("\n" + "=" * 50)
    print("VISION MODEL E-COMMERCE EXTRACTION")
    print("=" * 50)
    print(json.dumps(data, indent=2))
    print("=" * 50 + "\n")

if __name__ == "__main__":
    main()