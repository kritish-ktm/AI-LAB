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

### ResearchGPT v3 — Recorded Training Results

- Completed 1,000 recorded GPU training steps.
- Processed approximately 8.19 million token positions.
- Achieved a training loss of 4.639385.
- Achieved a best validation loss of 4.709069.
- Reduced validation loss by 37.29% compared with the initial smoke test.
- Achieved a validation perplexity of approximately 110.95.
- Exported the trained model, tokenizer, training history and loss visualization.
- Prepared local CPU inference.

Extended training remains available for future experiments.

### Next Milestone

ResearchGPT v4 will explore pretrained language models, transfer learning and parameter-efficient fine-tuning using LoRA.