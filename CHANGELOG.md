# AI-LAB Changelog

## ResearchGPT v3 — GPU Training Milestone

### Added

- ResearchGPT v1 checkpoint resumption.
- Interactive language model inference.
- Byte Pair Encoding tokenizer training.
- ResearchGPT v2 experiment.
- ResearchGPT v3 Transformer architecture.
- Kaggle GPU training notebook.
- Optimized scaled dot-product attention.
- Mixed-precision training.
- Learning rate warmup and cosine decay.
- Gradient clipping and early stopping.
- Best-model and latest-model checkpoint management.
- Local CPU inference for ResearchGPT v3.
- Temperature, top-k and top-p sampling.
- Training history and performance visualizations.
- Updated project documentation.

### Recorded GPU Benchmark

- Training steps: 100
- Training time: 19.68 seconds
- Throughput: 41,619 tokens per second
- Training loss: 7.508966
- Validation loss: 7.509631

### Lessons Learned

- Small character-level models struggle to produce coherent scientific text.
- BPE tokenization improves token efficiency.
- GPU acceleration enables larger training experiments.
- Validation loss is essential for detecting overfitting.
- Checkpoint management allows interrupted training to resume.
- Training from scratch requires substantially more language data than adapting pretrained models.

### Next Milestone

ResearchGPT v4 will explore pretrained language models, transfer learning and parameter-efficient fine-tuning using LoRA.