# Custom TripoSR

This repository is a modified implementation of the [TripoSR](https://github.com/VAST-AI-Research/TripoSR) model by Stability AI and Tripo AI.

## Key Modifications

*   **Native Transformer Architecture:** Replaced the Hugging Face `transformers` library dependency with a native PyTorch implementation of the transformer blocks (`transformer/`).
*   **Direct Weight Loading:** Repurposed model loading to utilize standard `torch.load()` directly from local checkpoints (`checkpoint/model.ckpt` and `checkpoint/config.yaml`), bypassing Hugging Face weight loading utilities.


## Usage

Ensure the prerequisite dependencies (`torch`, `numpy`, `Pillow`, `rembg`, `xatlas`) are installed. 

Place the model weights and configuration within the `checkpoint/` directory:
```text
TripoSR/
├── checkpoint/
│   ├── config.yaml
│   └── model.ckpt
```

Execute inference using the provided script:
```bash
python run.py path/to/image.png --output-dir output/
```
