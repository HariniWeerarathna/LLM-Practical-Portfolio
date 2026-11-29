# Lab 3 - Building a Transformer for TinyStories

## Laboratory Session

**Laboratory number:** 3  
**Title:** Building a Transformer Language Model for TinyStories

## Objective

The objective of this practical was to build and train a small decoder-only Transformer language model from scratch using the TinyStories dataset. The workflow covered loading and inspecting stories, training a Byte-Pair Encoding (BPE) tokenizer, preparing next-token training sequences, implementing causal self-attention and Transformer blocks, training and evaluating the model, and generating stories with different prompts and temperature settings.

The implementation also compared small model architectures and saved the final model, tokenizer, and configuration for reuse.

## Tasks and Implementation

Main implementation: [`notebooks/TinyStories_Transformer - Lab 03.ipynb`](./notebooks/TinyStories_Transformer%20-%20Lab%2003.ipynb).

### 1. Load and inspect the TinyStories dataset

The notebook loads the `roneneldan/TinyStories` dataset from the Hugging Face Datasets library.

The saved run contains:

| Split | Number of samples |
|---|---:|
| Training | 2,119,719 |
| Validation | 21,990 |

For practical training, the notebook selects 50,000 training stories and 1,000 validation stories. Unicode normalization is applied during preprocessing and empty stories are removed. The saved cleaned splits contain **49,988 training stories** and **1,000 validation stories**.

The notebook also plots the character lengths of 1,000 training stories. This shows the general story-length distribution and helps explain the choice of a 256-token context length.

**Files and Evidence:** `Screenshots/1.1 - Load dataset.png`

![Loading and inspecting the TinyStories dataset](Screenshots/1.1%20-%20Load%20dataset.png)

The notebook displays several sample stories and plots the story-length distribution for 1,000 training stories. It also checks the dataset structure and text characteristics.

**Files and Evidence:** `Screenshots/1.2 - Display and Examine stories.png`

![Displaying and examining sample stories](Screenshots/1.2%20-%20Display%20and%20Examine%20stories.png)

### 2. Train a Byte-Pair Encoding tokenizer

In my previous experiment, character-level tokenization caused spelling errors, incomplete words, and meaningless sentences. I now use Byte-Pair Encoding (BPE), which represents common character sequences as subwords and helps the model learn word patterns more effectively.

The tokenizer configuration is:

| Setting | Value |
|---|---:|
| Tokenization model | Byte-Pair Encoding |
| Vocabulary size | 8,000 |
| Minimum token frequency | 2 |
| Unknown token | `<|unk|>` |
| End-of-story token | `<|eos|>` |

The saved tokenizer has exactly **8,000 vocabulary entries**, with EOS token ID `1` and unknown-token ID `0`. Each story is tokenized and receives an EOS token.

Before tokenization, the notebook inspects non-ASCII characters and found 17 unusual character patterns, including corrupted or mixed-encoding symbols. NFKC normalization is applied when cleaning each story to standardize the text.

**Files and Evidence:** `Screenshots/2 - Train and Test BPE Tokenizer.png`

![Training and testing the BPE tokenizer](Screenshots/2%20-%20Train%20and%20Test%20BPE%20Tokenizer.png)

Encoding and decoding a sample story confirm that the learned tokenizer can reconstruct the original text.

### 3. Prepare training data

The expected batch shape is **[32, 256]** for both inputs and targets, and this experiment increases the previous 64- and 128-token contexts to 256 while keeping the batch size at 32. This longer context helps the model consider more text when predicting the next token, with each target shifted one token to the right.

```python
block_size = 256
batch_size = 32

x = story[start:start + sequence_length]
y = story[start + 1:start + sequence_length + 1]
```

The target sequence is shifted one token to the right, because a decoder-only language model is trained to predict the next token.

**Files and Evidence:** `Screenshots/3 - Prepare training data.png`

![Preparing next-token training data](Screenshots/3%20-%20Prepare%20training%20data.png)

### 4. Define and test the Transformer architecture

The model configuration is:

| Parameter | Value |
|---|---:|
| Vocabulary size | 8,000 |
| Context length | 256 |
| Embedding dimension | 256 |
| Attention heads | 4 |
| Transformer layers | 4 |
| Dropout | 0.1 |

**Files and Evidence:** `Screenshots/4.1 - Define transformer configuration.png`

![Defining the Transformer configuration](Screenshots/4.1%20-%20Define%20transformer%20configuration.png)

The implementation includes:

- Learned token embeddings
- Learned positional embeddings
- Causal masked multi-head self-attention
- Feed-forward networks with GELU activation
- Residual connections
- Pre-attention and pre-feed-forward layer normalization
- A final language-model projection
- Top-k sampling during story generation

The input and output embedding weights are shared. The architecture test confirms a `[2, 10]` input produces logits of shape `[2, 10, 8000]`.

The test uses random input and target sequences and reports a loss of `0.0`, but this is only a shape-and-forward-pass sanity check. It is not a real training or validation result.

**Files and Evidence:** `Screenshots/4.2 - Test transformer architecture.png`

![Testing the Transformer architecture](Screenshots/4.2%20-%20Test%20transformer%20architecture.png)

### 5. Initialize the model

The notebook initializes the model on CUDA when available. The saved run used a Tesla T4 GPU.

The initialized model contains **5,273,088 trainable parameters**. Training uses:

| Setting | Value |
|---|---:|
| Optimizer | AdamW |
| Learning rate | `3e-4` |
| Weight decay | 0.01 |
| Loss | Cross-entropy |
| Gradient clipping | 1.0 |

**Files and Evidence:** `Screenshots/5 - Initialize Model.png`

![Initializing the Transformer model](Screenshots/5%20-%20Initialize%20Model.png)

### 6. Train the Transformer

The notebook estimates training and validation loss every 1,000 updates using 50 batches per split. It trains the initial model for 20,000 optimizer updates and continues training for another 20,000 updates with a fresh optimizer.

The training loop:

- Uses mixed precision on CUDA
- Clips gradients
- Estimates validation loss
- Saves the best checkpoint
- Reloads the best model before generation

The initial run reduced validation loss from `165.5875` at step 1 to `2.8125` at step 20,000. Continued training improved the best validation loss to **2.4876**.

After the first 20,000 updates, I load the saved best checkpoint and create a fresh AdamW optimizer for the additional training phase. I continue with another 20,000 updates, evaluate every 1,000 steps, save a new checkpoint whenever validation loss improves, and finally use `model.eval()` before loading the best checkpoint and generating stories.

**Files and Evidence:**

- `Screenshots/6.1 - Transformer Model Training.png`
- `Screenshots/6.2 - Transformer Model Training.png`

![Initial 20,000 training steps](Screenshots/6.1%20-%20Transformer%20Model%20Training.png)

![Additional 20,000 training steps](Screenshots/6.2%20-%20Transformer%20Model%20Training.png)

### 7. Monitor training and validation loss

The notebook plots estimated training and validation loss across the training updates.

**Files and Evidence:** `Screenshots/7 - Plot Training and Validation Loss.png`

![Training and validation loss plot](Screenshots/7%20-%20Plot%20Training%20and%20Validation%20Loss.png)

Both losses decreased substantially, and the final saved losses remained close. This indicates that the model learned the next-token task without an obvious validation-loss increase in the saved run.

### 8. Evaluate the best checkpoint

The notebook reloads the checkpoint with the lowest validation loss and calculates a final loss estimate over the validation split.

| Metric | Result |
|---|---:|
| Training loss estimate | 2.4447 |
| Validation loss | 2.5305 |
| Perplexity | 12.5595 |

Perplexity is the exponential of cross-entropy loss. Lower perplexity indicates better next-token prediction, but it should only be compared with models evaluated using the same tokenizer and data procedure.

**Files and Evidence:** `Screenshots/8 - Best Checkpoint Validation Loss.png`

![Best checkpoint validation loss and perplexity](Screenshots/8%20-%20Best%20Checkpoint%20Validation%20Loss.png)

### 9. Compare story generation temperatures

The generation function uses top-k sampling with `top_k=50` and supports configurable maximum length and temperature.

The notebook generated stories from the prompt “Once upon a time” using temperatures 0.6, 0.7, 0.8, and 0.9. It also generated stories from five different prompts.

I use the same starting prompt to compare different temperature values and observe their effects on the generated stories. Temperature controls randomness, with lower values producing more predictable text and higher values producing more varied output.

**Files and Evidence:** `Screenshots/9 - Compare temperature settings.png`

![Comparing generated stories at different temperatures](Screenshots/9%20-%20Compare%20temperature%20settings.png)

Lower temperatures produce more predictable token choices, while higher temperatures increase output variability. In the saved examples, higher temperature did not necessarily produce the most coherent story.

### 10. Compare Transformer architectures

The notebook tested:

| Layers | Heads | Parameters | Validation loss |
|---:|---:|---:|---:|
| 2 | 2 | 3,693,568 | 5.029861 |
| 4 | 4 | 5,273,088 | 4.941968 |
| 6 | 4 | 6,852,608 | **4.817347** |

Each configuration was trained for 1,000 short experiment updates. The six-layer model obtained the lowest validation loss, but this was a limited architecture experiment rather than a full retraining of every configuration.

**Files and Evidence:** `Screenshots/10 -  Architecture experiment results.png`

![Comparing Transformer architecture results](Screenshots/10%20-%20%20Architecture%20experiment%20results.png)

### 11. Save the trained model

The notebook saves the final model and supporting files under `saved_model/`:

- `transformer_model.pth`
- `tokenizer.json`
- `config.json`

The configuration file stores the model parameters, EOS token ID, and unknown-token ID.

**Files and Evidence:** `Screenshots/11 - Generate stories and Build chat interface.png`

![Saving the model and preparing story generation](Screenshots/11%20-%20Generate%20stories%20and%20Build%20chat%20interface.png)

### 12. Test the saved model and Gradio interface

The notebook reloads the saved configuration, tokenizer, and model weights, then generates a story from the loaded model. This verifies that the saved artifacts can be reused outside the original training run.

An optional Gradio interface provides:

- A starting prompt
- Maximum story length
- Temperature
- Top-k sampling
- Generated story output

**Files and Evidence:** `Screenshots/12 - Test gradio chat interface.png`

![Testing the Gradio story-generation interface](Screenshots/12%20-%20Test%20gradio%20chat%20interface.png)

The saved run also showed an expired/invalid certificate while attempting to create a public Colab share link. The local interface launch was detected even though the public share-link service could not complete.

## Results and Evidence

### Final model results

| Check | Result |
|---|---:|
| Training stories used | 49,988 |
| Validation stories used | 1,000 |
| BPE vocabulary size | 8,000 |
| Context length | 256 |
| Model parameters | 5,273,088 |
| Initial training updates | 20,000 |
| Additional training updates | 20,000 |
| Best validation loss | 2.4876 |
| Final validation loss estimate | 2.5305 |
| Final perplexity | 12.5595 |

### Architecture comparison

The 6-layer / 4-head model achieved the lowest validation loss in the architecture experiment: **4.817347**. It was not the main 40,000-update model, so the result is not directly equivalent to the checkpoint reported above.

## Repository Files

```text
Lab 3 - Tiny Stories Transformer/
├── README.md
├── notebooks/
│   └── TinyStories_Transformer - Lab 03.ipynb
├── saved_model/
│   ├── transformer_model.pth
│   ├── tokenizer.json
│   └── config.json
└── Screenshots/
    ├── 1.1 - Load dataset.png
    ├── 1.2 - Display and Examine stories.png
    ├── 2 - Train and Test BPE Tokenizer.png
    ├── 3 - Prepare training data.png
    ├── 4.1 - Define transformer configuration.png
    ├── 4.2 - Test transformer architecture.png
    ├── 5 - Initialize Model.png
    ├── 6.1 - Transformer Model Training.png
    ├── 6.2 - Transformer Model Training.png
    ├── 7 - Plot Training and Validation Loss.png
    ├── 8 - Best Checkpoint Validation Loss.png
    ├── 9 - Compare temperature settings.png
    ├── 10 -  Architecture experiment results.png
    ├── 11 - Generate stories and Build chat interface.png
    └── 12 - Test gradio chat interface.png
```

Run the notebook in Google Colab or another environment with PyTorch and CUDA support. The full workflow requires the Hugging Face `datasets` and `tokenizers` packages, PyTorch, pandas, NumPy, matplotlib, tqdm, and optional Gradio support.

```bash
pip install torch datasets tokenizers numpy pandas matplotlib tqdm gradio
jupyter notebook
```

## Observations

- BPE subword tokenization improves the representation compared with character-level tokenization and supports a fixed 8,000-token vocabulary.
- Training on a random 256-token context from stories teaches next-token prediction across several story styles.
- Causal attention prevents each token from seeing future tokens, so training matches autoregressive story generation.
- Validation loss decreased across both training stages and reached a best saved value of **2.4876**.
- Perplexity in the final checkpoint was **12.5595**, but the result depends on the selected tokenizer and evaluation data.
- The generated stories are broadly child-oriented, but some saved examples repeat words or contain inconsistent details.
- Temperature changes diversity but can reduce coherence at higher values.
- The 6-layer architecture performed best in the short architecture experiment, though full controlled retraining would be needed to confirm that it is the best design.

## Learning Outcomes

Through this laboratory, I learned how to:

- Load and inspect a large Hugging Face text dataset.
- Select and clean a practical training subset.
- Train and test a BPE tokenizer with special tokens.
- Encode stories and prepare shifted next-token targets.
- Implement token and positional embeddings.
- Implement causal multi-head self-attention and Transformer blocks.
- Use residual connections and layer normalization in a language model.
- Configure AdamW, mixed precision, gradient clipping, and checkpoint selection.
- Track training and validation loss and interpret perplexity.
- Generate text using top-k sampling and temperature.
- Compare model architectures using parameter count and validation loss.
- Save and reload a PyTorch model, tokenizer, and configuration.
- Build a simple Gradio interface for interactive story generation.