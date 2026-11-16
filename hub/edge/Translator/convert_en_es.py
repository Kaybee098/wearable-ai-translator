from pathlib import Path

import ctranslate2
from transformers import AutoTokenizer

MODEL_NAME = "Helsinki-NLP/opus-mt-en-es"
OUTPUT_DIR = Path(__file__).resolve().parent / "opus-mt-en-es-int8"

print(f"Downloading and converting {MODEL_NAME} to INT8...")
converter = ctranslate2.converters.TransformersConverter(MODEL_NAME)
converter.convert(
    output_dir=str(OUTPUT_DIR),
    quantization="int8",
    force=True,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"English-to-Spanish model saved to {OUTPUT_DIR}.")
