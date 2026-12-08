# answer key: where the gpt-2 weights live, and what's inside them.
from huggingface_hub import hf_hub_download
from safetensors import safe_open

path = hf_hub_download("openai-community/gpt2", "model.safetensors")
print("weights file:", path)

with open(path, "rb") as f:
    n = int.from_bytes(f.read(8), "little")
print("header length (first 8 bytes, little-endian u64):", n)

with safe_open(path, "pt") as f:
    names = list(f.keys())
    print("tensors:", len(names))
    for name in names[:10]:
        t = f.get_tensor(name)
        print(f"  {name:32s} {str(tuple(t.shape)):16s} {t.dtype}  first3={t.flatten()[:3].tolist()}")
