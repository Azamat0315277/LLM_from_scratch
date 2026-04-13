# LLM from Scratch

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11+-green.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8+-red.svg)](https://pytorch.org/)

[Қазақша](README.kk.md) | **English** | [Русский](README.ru.md)  

## 📖 About

> **This is a simplified, beginner-friendly adaptation of Sebastian Raschka's book [Build a Large Language Model (From Scratch)](https://amzn.to/4fqvn0D), translated into Kazakh and Russian.**
>
> - Original repository: [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)
> - Video tutorials: [Sebastian Raschka on YouTube](https://www.youtube.com/@SebastianRaschka)
> - Book: [Build a Large Language Model (From Scratch)](https://amzn.to/4fqvn0D)

**LLM from Scratch** is an educational, hands-on project demonstrating how to build Large Language Models (LLMs) from first principles. This project provides a complete, step-by-step implementation of a GPT-like architecture, progressing from basic text processing to model training and fine-tuning.

This project helps understand the inner workings of modern language models by building a GPT-like architecture from the ground up. The content is intentionally simplified and restructured to make it more accessible to beginners, with explanations in Kazakh and Russian.

## 🎯 Key Goals

- ✅ Learn the fundamentals of tokenization and text preprocessing
- ✅ Assemble a transformer architecture from basic components
- ✅ Implement a GPT model from scratch
- ✅ Train the model and generate text
- ✅ Fine-tune pre-trained models through LoRA
- ✅ Work with production-grade tools (tiktoken, Unsloth)

## 📚 Table of Contents

- [About](#-about)
- [Key Goals](#-key-goals)
- [Repository Structure](#-repository-structure)
- [Chapter Guide](#-chapter-guide)
  - [Chapter 1: Text Data Processing](#chapter-1-text-data-processing)
  - [Chapter 2: Token Embeddings & Data Pipeline](#chapter-2-token-embeddings--data-pipeline)
  - [Chapter 3: GPT Model Architecture](#chapter-3-gpt-model-architecture)
  - [Chapter 4: Model Training](#chapter-4-model-training)
  - [Chapter 5: Fine-Tuning & LoRA](#chapter-5-fine-tuning--lora)
- [Requirements](#-requirements)
- [Installation](#-installation)
- [Usage](#-usage)
- [Technologies](#-technologies)
- [License](#-license)

## 🗂️ Repository Structure

```
LLM_from_scratch/
├── ch01/                      # Chapter 1: Text Data Processing
│   ├── ch01.ipynb            # Tokenization and preprocessing
│   └── time_machine.txt      # Training corpus (H.G. Wells "Time Machine")
├── ch02/                      # Chapter 2: Token Embeddings
│   └── ch02.ipynb            # Embeddings and data loading
├── ch03/                      # Chapter 3: GPT Architecture
│   ├── ch03.ipynb            # Core GPT implementation
│   ├── ch03-gpt-llama.ipynb  # Llama variant
│   ├── ch03-qwen.ipynb       # Qwen variant
│   ├── gemma3.ipynb          # Gemma-3 variant
│   └── previous_chapters.py  # Reusable code
├── ch04/                      # Chapter 4: Model Training
│   ├── ch04.ipynb            # Training process
│   ├── gpt_download.py       # Pre-trained model utilities
│   ├── previous_chapters.py
│   └── time_machine.txt
├── ch05/                      # Chapter 5: Fine-tuning
│   ├── ch05.ipynb            # LoRA and Unsloth
│   └── image.png             # LoRA illustration
├── pyproject.toml            # Python package configuration
├── requirements.txt          # Dependencies
├── uv.lock                   # Locked dependency versions
└── LICENSE                   # Apache 2.0 license
```

## 📖 Chapter Guide

### Chapter 1: Text Data Processing

**Key Topics:**
- Text preprocessing and splitting
- Simple tokenizer implementation (`SimpleTokenizerV1` and `V2`)
- Regular expression-based token splitting
- Special tokens (`<|endoftext|>`, `<|unk|>`)
- Building vocabulary dictionaries
- Token ID conversion and decoding

**Sample Data:** H.G. Wells' "Time Machine"

**Skills Learned:**
```python
# Tokenization example
tokenizer = SimpleTokenizerV2(vocab)
text = "Hello, this is a test text!"
ids = tokenizer.encode(text)
decoded = tokenizer.decode(ids)
```

### Chapter 2: Token Embeddings & Data Pipeline

**Key Topics:**
- **Token Embeddings:** Converting discrete tokens to continuous vectors
- **BytePair Encoding (BPE):** Using tiktoken library
  - Handles out-of-vocabulary words gracefully
  - Used by GPT-2 and modern LLMs
- **Positional Embeddings:** Adding position information
  - Absolute positional encoding (GPT-2 style)
- **Data Loading:** Sliding window approach
  - `GPTDatasetV1` class: handles batching and sequence preparation
  - `create_dataloader_v1` function: sets up PyTorch DataLoaders

**Configuration Parameters:**
- `max_length`: Context window size (e.g., 256, 1024)
- `stride`: Sliding window step size
- `batch_size`: Number of sequences per batch
- Vocabulary size: 50,257 tokens
- Embedding dimension: Variable (e.g., 256, 768)

**Output:** PyTorch tensors ready for model training

### Chapter 3: GPT Model Architecture

**Major Components Implemented:**

1. **Layer Normalization (LayerNorm)**
   - Normalizes activations to mean=0, variance=1
   - Learnable scale and shift parameters
   - Stabilizes training

2. **GELU Activation Function**
   - Smooth, non-linear activation
   - Better gradient flow during backpropagation
   - Used in modern LLMs

3. **Feed-Forward Networks**
   - Linear → GELU → Linear
   - Expands to 4× embedding dimension, then contracts back

4. **Residual/Skip Connections**
   - Prevents vanishing gradients in deep networks
   - Adds layer input to layer output

5. **Transformer Block**
   - Combines: Self-Attention + Feed-Forward + Layer Normalization + Skip Connections
   - Applied sequentially (12 times for 124M model)

6. **Complete GPT Model**
   - Token Embedding (vocab_size → emb_dim)
   - Positional Embedding (context_length → emb_dim)
   - Stack of N Transformer Blocks
   - Layer Norm + Output Projection (emb_dim → vocab_size)

7. **Text Generation**
   - `generate_text_simple()`: Greedy decoding (selects highest probability token)
   - Iterative generation one token at a time
   - Maintains context window

**GPT-2 Small (124M) Configuration:**
```python
GPT_CONFIG_124M = {
    "vocab_size": 50257,        # Vocabulary size
    "context_length": 1024,     # Context window
    "emb_dim": 768,             # Embedding dimension
    "n_heads": 12,              # Number of attention heads
    "n_layers": 12,             # Number of transformer layers
    "drop_rate": 0.1,           # Dropout rate
    "qkv_bias": False           # Bias for Q, K, V
}
```

**Other Available Sizes:**
- GPT2-medium: 1024 emb_dim, 24 layers, 16 heads
- GPT2-large: 1280 emb_dim, 36 layers, 20 heads
- GPT2-XL: 1600 emb_dim, 48 layers, 25 heads

**Memory Requirements:** ~622 MB for 163M parameters

### Chapter 4: Model Training

**Topics Covered:**
- Downloading pre-trained GPT-2 weights
- Training the model on corpus
- Managing model checkpoints
- Training and validation processes

**Key Functions:**
- `calc_loss_batch()`: Calculate loss for a batch
- `calc_loss_loader()`: Average loss for DataLoader
- `train_model_simple()`: Simple training loop
- `evaluate_model()`: Model evaluation

### Chapter 5: Fine-Tuning & LoRA

**Key Techniques:**

1. **Fine-Tuning Concepts**
   - Updating model weights on domain-specific data
   - Examples: ChatGPT (fine-tuned GPT-4), DeepSeek-R1 (fine-tuned Llama)

2. **LoRA (Low-Rank Adaptation)**
   - **Purpose:** Fine-tune without updating all parameters
   - **Mechanism:** Adds small trainable matrices (A, B) to existing layers
   - **Benefits:**
     - Reduces GPU memory requirements
     - Faster training (hours vs. days)
     - Maintains original weights frozen
   - **Math:** `x_i = W @ input + (B @ A) @ input`

3. **Unsloth Library Integration**
   - High-level API for efficient fine-tuning
   - Supports quantization (4-bit, 8-bit)
   - Integrates with HuggingFace models

4. **Example Implementation**
   - **Model:** Gemma-3-4B (instruction-tuned)
   - **Dataset:** FineTome-100k from HuggingFace
   - **Training Configuration:**
     - LoRA rank (r): 8
     - Batch size: 2
     - Learning rate: 2e-4
     - Optimizer: AdamW 8-bit
   - **Training Type:** SFT (Supervised Fine-Tuning)

5. **Chat Template Integration**
   - Format for multi-turn conversations
   - Example (Gemma-3):
     ```
     <bos><start_of_turn>user
     Question<end_of_turn>
     <start_of_turn>model
     Answer<end_of_turn>
     ```

6. **Model Inference**
   - Greedy decoding (deterministic)
   - Sampling with temperature, top-p, top-k parameters
   - Text streaming for real-time output

7. **Model Saving Options**
   - **Native format:** Save as merged weights
   - **GGUF format:** Quantized format for CPU inference (Q8_0, BF16, F16)

## 🔧 Requirements

- Python 3.11 or higher
- CUDA-capable GPU (recommended, but not required)
- 8GB+ RAM (16GB+ recommended)
- ~10GB disk space (for models and data)

## 📦 Installation

### 1. Clone the repository

```bash
git clone https://github.com/Azamat0315277/LLM_from_scratch.git
cd LLM_from_scratch
```

### 2. Install dependencies

**Method 1: Using pip**
```bash
pip install -r requirements.txt
```

**Method 2: Using uv (faster)**
```bash
pip install uv
uv sync
```

### 3. Launch JupyterLab

```bash
jupyter lab
```

## 🚀 Usage

### Starting with Chapter 1

1. Open `ch01/ch01.ipynb` in JupyterLab
2. Execute cells sequentially (Shift + Enter)
3. Experiment with tokenization concepts

### Progress through each chapter in order

Each chapter builds on the previous one, so sequential progression is recommended:

```
ch01 → ch02 → ch03 → ch04 → ch05
```

### Text Generation Example (Chapter 3)

```python
from previous_chapters import GPTModel, generate_text_simple
import tiktoken

# Load model
model = GPTModel(GPT_CONFIG_124M)
model.eval()

# Tokenizer
tokenizer = tiktoken.get_encoding("gpt2")

# Generate text
start_context = "Once upon a time"
token_ids = generate_text_simple(
    model=model,
    idx=text_to_token_ids(start_context, tokenizer),
    max_new_tokens=50,
    context_size=GPT_CONFIG_124M["context_length"]
)

print(token_ids_to_text(token_ids, tokenizer))
```

### Fine-Tuning with LoRA (Chapter 5)

```python
from unsloth import FastLanguageModel

# Load model
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/gemma-2-2b-it",
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)

# Add LoRA
model = FastLanguageModel.get_peft_model(
    model,
    r=8,  # LoRA rank
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
)

# Training...
```

## 🛠️ Technologies

### Core ML Frameworks
- **PyTorch** (≥2.8.0) - Deep learning framework
- **TensorFlow** (≥2.20.0) - Alternative framework

### Data & Utilities
- **NumPy** (≥2.3.3) - Numerical computing
- **Pandas** (≥2.3.3) - Data manipulation
- **Matplotlib** (≥3.10.7) - Visualization
- **tqdm** (≥4.67.1) - Progress bars

### NLP/LLM Specific
- **tiktoken** (≥0.12.0) - OpenAI's BPE tokenizer
- **transformers** - HuggingFace model hub
- **unsloth** - Efficient fine-tuning library
- **trl** - Training & RL utilities
- **peft** - Parameter-Efficient Fine-Tuning (LoRA)

### Development
- **JupyterLab** (≥4.4.9) - Interactive notebook environment

## 📈 Learning Path

1. **Understanding Fundamentals** (Chapters 1-2)
   - Learn tokenization and embeddings
   - Prepare data pipeline

2. **Implementing Architecture** (Chapter 3)
   - Build individual components
   - Assemble complete GPT model

3. **Training & Inference** (Chapter 4)
   - Understand training procedures
   - Generate text from trained models

4. **Practical Application** (Chapter 5)
   - Fine-tune for specific tasks
   - Optimize for efficiency

## 🤝 Contributing

If you'd like to contribute:

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is distributed under the Apache 2.0 License. See [LICENSE](LICENSE) file for more information.

## 🙏 Acknowledgments

- **Sebastian Raschka** — original book [Build a Large Language Model (From Scratch)](https://amzn.to/4fqvn0D), [GitHub repo](https://github.com/rasbt/LLMs-from-scratch), and [video tutorials](https://www.youtube.com/@SebastianRaschka) that this project is based on
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) for the transformer architecture
- OpenAI for the GPT architecture
- Microsoft Research for the LoRA technique
- Unsloth AI for the Unsloth library
- The community for educational resources

---

**If you like the project, give it a ⭐!**

Have questions? Open an Issue or join the [discussions](https://github.com/Azamat0315277/LLM_from_scratch/discussions)!
