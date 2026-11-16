from pathlib import Path

import ctranslate2
from transformers import AutoTokenizer

MODEL_DIR = Path(__file__).resolve().parent / "opus-mt-en-es-int8"
_translator = None
_tokenizer = None


def setup_translation_model(
    model_dir: Path = MODEL_DIR,
    inter_threads: int = 1,
    intra_threads: int = 0,
) -> None:
    global _translator, _tokenizer

    model_file = model_dir / "model.bin"
    if not model_file.is_file():
        raise FileNotFoundError(
            f"CTranslate2 model weights not found at {model_file}. "
            "Run convert_en_es.py to install them."
        )

    try:
        _tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir),
            local_files_only=True,
        )
    except (OSError, ValueError) as error:
        raise FileNotFoundError(
            f"Tokenizer files are missing from {model_dir}. "
            "Run convert_en_es.py to install them."
        ) from error

    _translator = ctranslate2.Translator(
        str(model_dir),
        device="cpu",
        inter_threads=inter_threads,
        intra_threads=intra_threads,
    )


def translate_text(text: str, beam_size: int = 2) -> str:
    global _translator, _tokenizer

    if not text or not text.strip():
        return ""
    if _translator is None or _tokenizer is None:
        setup_translation_model()

    source_tokens = _tokenizer.convert_ids_to_tokens(
        _tokenizer.encode(text.strip(), add_special_tokens=True)
    )
    results = _translator.translate_batch(
        [source_tokens],
        beam_size=beam_size,
        max_decoding_length=256,
        repetition_penalty=1.1,
    )
    target_tokens = results[0].hypotheses[0]
    return _tokenizer.decode(
        _tokenizer.convert_tokens_to_ids(target_tokens),
        skip_special_tokens=True,
    ).strip()
