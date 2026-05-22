# load_model.py
import nemo.collections.asr as nemo_asr

print("Loading Nemotron ASR Streaming model...")
# Load from HF directly (uses local cache, no re-download)
asr_model = nemo_asr.models.ASRModel.from_pretrained(
    model_name="nvidia/nemotron-speech-streaming-en-0.6b"
)
asr_model.eval()

# Save locally now
asr_model.save_to("./nemotron_streaming.nemo")
print("Saved to ./nemotron_streaming.nemo")

# Correct vocab access for RNNT BPE model
tokenizer = asr_model.tokenizer
print(f"Vocabulary size: {tokenizer.vocab_size}")

test_words = ["English", "Hinglish", "Mumbai", "invoice", "Nemotron"]
print("\nTokenization check:")
for word in test_words:
    tokens = tokenizer.text_to_tokens(" " + word)
    ids    = tokenizer.text_to_ids(" " + word)
    print(f"  '{word}' → tokens={tokens}, ids={ids}")

print("\nDone.")