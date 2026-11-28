# Lab 4 - Fine Tuning an LLM using LoRA/QLoRA

## Laboratory Session

**Laboratory number:** 4  
**Title:** Fine-Tuning an LLM using LoRA/QLoRA

## Objective

The objective of this practical was to adapt a pretrained instruction-tuned language model to answer questions about a fictional computer shop. The activity covered creating a small question-and-answer dataset, preparing chat-formatted examples, applying Low-Rank Adaptation (LoRA), training and saving an adapter, and comparing responses from the base and fine-tuned models.

The notebook title mentions both LoRA and QLoRA. The saved implementation uses LoRA with the base model loaded in FP32. It does not configure 4-bit or 8-bit quantization, so this run should be described as **LoRA fine-tuning**, not QLoRA.

## Tasks and Implementation

Main implementation: [`notebooks/LLM Fine Tuning - LoRA_QLoRA.ipynb`](./notebooks/LLM%20Fine%20Tuning%20-%20LoRA_QLoRA.ipynb).

### 1. Set up the environment and check available hardware

The notebook imports PyTorch, Transformers, Datasets, PEFT, TRL, pandas, and psutil. It sets random seeds to 42, creates paths for the generated dataset, adapter, checkpoints, and results, and checks whether CUDA is available.

It uses the pretrained model `Qwen/Qwen2.5-0.5B-Instruct`. The notebook loads the model with `torch_dtype=torch.float32` and sets `model.config.use_cache = False` before training.

The notebook can be run in Google Colab or another Python environment with compatible PyTorch and CUDA support. The main additional packages are Transformers, Datasets, PEFT, TRL, pandas, and psutil.

##### Record(Q): What GPU is available? Why is a GPU useful for LLM fine-tuning?

The saved training run detected an **NVIDIA Tesla T4 with 14.56 GB of GPU memory**, and CUDA was available. A GPU is useful because it can perform many tensor operations in parallel, which can accelerate the matrix calculations used in model training compared with CPU-only execution.

The Record(Q) answer is based on the saved Colab execution used for this practical.

**Files and Evidence:** `Screenshots/1 - Check GPU Availablity.png`

![GPU availability and runtime output](Screenshots/1%20-%20Check%20GPU%20Availablity.png)

### 2. Create the computer-shop Q&A dataset

The notebook creates a small demonstration dataset of **40 question-and-answer pairs** about a fictional computer shop. Topics include products, accessories, payment, reservations, warranties, repairs, technical support, delivery, and computer recommendations.

Each record has two fields:

```python
{
    "question": "Does the shop sell laptops?",
    "answer": "Yes. The shop sells laptops for students, office workers, professionals, and gaming users."
}
```

The code checks that each row has a question and answer, then saves the data as JSON. These are synthetic examples for the exercise and do not describe verified stock, policies, or services for a real shop.

**Files and Evidence:** `Screenshots/2 - Create computer-shop Q&A dataset.png`

![Creating the computer-shop Q&A dataset](Screenshots/2%20-%20Create%20computer-shop%20Q%26A%20dataset.png)

### 3. Split the dataset

The notebook converts the records into a Hugging Face `Dataset` and creates a reproducible 90/10 split using seed 42.

```python
split_dataset = dataset.train_test_split(
    test_size=0.10,
    seed=42
)
```

The saved run contains **36 training examples** and **4 evaluation examples**. The evaluation subset is used to calculate evaluation loss during training and is not used for gradient updates.

**Files and Evidence:** `Screenshots/3 - Prepare and Split the dataset.png`

![Preparing and splitting the dataset](Screenshots/3%20-%20Prepare%20and%20Split%20the%20dataset.png)

### 4. Load the tokenizer and pretrained model

The notebook loads the tokenizer and causal language model from Hugging Face. It sets the tokenizer's padding token to its end-of-sequence token if one is not already set, and uses right-side padding. The model weights are loaded in FP32.

This base model already understands general language and instruction patterns. Fine-tuning is intended to adapt its response behaviour to the computer-shop Q&A examples rather than train a language model from scratch.

**Files and Evidence:** `Screenshots/4 - Load Tokenizer and Pretrained model.png`

![Loading the tokenizer and pretrained model](Screenshots/4%20-%20Load%20Tokenizer%20and%20Pretrained%20model.png)

### 5. Format examples with the chat template

Each example is formatted as a conversation with three roles:

1. **System:** Sets the assistant's role as a helper for a fictional computer shop and asks it not to invent specific prices, stock quantities, contact details, or policies.
2. **User:** Supplies the question.
3. **Assistant:** Supplies the answer used as the training target.

The tokenizer's chat template converts these messages into the special format expected by Qwen. Using the model's chat template helps the model learn the role boundaries and response style during supervised fine-tuning.

**Files and Evidence:** `Screenshots/5 - Format dataset using Chat template.png`

![Formatting data with the chat template](Screenshots/5%20-%20Format%20dataset%20using%20Chat%20template.png)

### 6. Configure LoRA

LoRA freezes the original model weights and adds smaller trainable low-rank adapter matrices to selected layers. In this practical the adapter targets the attention `q_proj` and `v_proj` modules.

The saved configuration is:

| Parameter | Value |
|---|---:|
| Rank (`r`) | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| Bias | `none` |
| Task type | Causal language modeling |
| Target modules | `q_proj`, `v_proj` |

This reduces the number of updated parameters compared with full fine-tuning. The trainer reports **540,672 trainable parameters** out of **494,573,440 total parameters**, or approximately **0.1093%**.

The notebook does not load the model through a quantization configuration and does not use a 4-bit quantized base model. Therefore this configuration is LoRA rather than QLoRA.

**Files and Evidence:** `Screenshots/6 - Configure LoRA and Training parameters.png`

![LoRA configuration and training parameters](Screenshots/6%20-%20Configure%20LoRA%20and%20Training%20parameters.png)

### 7. Configure supervised fine-tuning

The notebook uses TRL's `SFTConfig` and `SFTTrainer` for supervised fine-tuning. Important training settings include:

| Setting | Value |
|---|---:|
| Epochs | 3 |
| Per-device training batch size | 1 |
| Per-device evaluation batch size | 1 |
| Gradient accumulation steps | 4 |
| Learning rate | 0.0002 |
| Optimizer | AdamW |
| Evaluation strategy | At each epoch |
| Checkpoint save strategy | At each epoch |
| Maximum sequence length | 256 tokens |
| Random seed | 42 |
| FP16 / BF16 | Disabled |

The SFT trainer applies the chat-formatting function, tokenizes the formatted examples, builds labels, and trains the LoRA adapter.

**Files and Evidence:** `Screenshots/7 - Create SFTTrainer and Check parameters.png`

![SFTTrainer setup and trainable parameter count](Screenshots/7%20-%20Create%20SFTTrainer%20and%20Check%20parameters.png)

### 8. Train and save the adapter

The trainer runs for three epochs, logs training statistics, and evaluates on the four held-out examples at each epoch. The notebook saves the trained adapter and tokenizer to `results/lora_adapter`, and records metrics in `results/training_metrics.json`. It also saves training checkpoints under `results/training_checkpoints/`.

**Files and Evidence:** `Screenshots/8 - Train LoRA adapter.png`

![LoRA training logs and loss values](Screenshots/8%20-%20Train%20LoRA%20adapter.png)

### 9. Compare base-model and fine-tuned responses

The notebook tests eight questions:

- Four **Seen** questions also occur in the training dataset.
- Four **Unseen** questions are new questions used to qualitatively check generalization.

The same question set and generation function are used to produce responses from the base model and from the model with the saved adapter attached. The comparison is saved to `results/comparison_results.csv`.

**Files and Evidence:** `Screenshots/9 - Prepare test questions and Generate responses.png`

![Preparing test questions and generating responses](Screenshots/9%20-%20Prepare%20test%20questions%20and%20Generate%20responses.png)

The Seen questions show behaviour on examples the model trained on. They are not independent generalization tests. The Unseen questions offer a small qualitative check, but four questions are not enough to establish reliable generalization.

One evaluation detail to note is that the training examples use a more specific system instruction about not inventing details, while the response-generation function uses a shorter system prompt. The prompts are therefore not identical between training and inference.

**Files and Evidence:** `Screenshots/10 - Compare Original and Fine-Tuned Model Responses.png`

![Comparing original and fine-tuned responses](Screenshots/10%20-%20Compare%20Original%20and%20Fine-Tuned%20Model%20Responses.png)

## Results and Evidence

### Training metrics

Training completed for **3 epochs** and **27 steps**. The saved metrics report a training runtime of approximately **33.05 seconds** and aggregate training loss of **3.3551**.

| Epoch | Training loss | Evaluation loss | Evaluation mean token accuracy |
|---:|---:|---:|---:|
| 1 | 3.5472 | 3.2899 | 0.4242 |
| 2 | 2.8223 | 2.8421 | 0.5101 |
| 3 | 2.7792 | 2.6796 | 0.5256 |

The final evaluation loss was lower than the first epoch's evaluation loss. These are language-model training metrics, not classification accuracy. The four-example evaluation set is very small, so the loss and token-accuracy figures are limited indicators rather than robust performance estimates.

**Files and Evidence:** `Screenshots/11 - Training vs Evaluation Loss.png`

![Training and evaluation loss plot](Screenshots/11%20-%20Training%20vs%20Evaluation%20Loss.png)

### Response comparison

The saved comparison contains **8 questions**, with four Seen and four Unseen examples. For the Seen question “Does the shop sell laptops?”, the fine-tuned model responds directly with “Yes, we do sell laptops.” The base model gives a longer generic response to the same question.

The results are mixed. For some questions the fine-tuned model gives a shorter or more relevant answer. For other questions it adds details that are not established by the dataset. For example, its answer to the shop-products question lists items and services beyond the supplied answer. Its technical-support response claims 24/7 support and phone or email contact details that were not specified in the training answer. The fine-tuning did not reliably prevent unsupported details.

This is a qualitative comparison of generated text, not a scored benchmark. The CSV preserves the question category and both model responses for review.

### Saved files

- `notebooks/LLM Fine Tuning - LoRA_QLoRA.ipynb` contains the complete workflow and saved cell outputs.
- `results/lora_adapter/` contains the adapter weights, configuration, and tokenizer files.
- `results/training_checkpoints/` contains epoch checkpoints and trainer state.
- `results/training_metrics.json` contains training and evaluation logs.
- `results/comparison_results.csv` contains the eight base and fine-tuned response comparisons.
- `Screenshots/` contains the practical evidence shown above.

## Observations

- LoRA updates a small fraction of the base model's parameters. The reported trainable fraction is approximately 0.1093%.
- Training and evaluation loss both decreased overall across the three epochs. The evaluation subset contains only four examples, so these metrics should be interpreted cautiously.
- The fine-tuned model answers some seen questions more directly, but it can also produce lengthy or unsupported claims.
- The synthetic dataset contains only 40 Q&A pairs. That is sufficient to demonstrate the fine-tuning workflow but not enough to support production use or broad claims about model quality.
- The inference prompt differs from the training prompt. This may affect whether the model follows the original constraints during evaluation.
- The saved Colab run detected a Tesla T4 with 14.56 GB of GPU memory and used CUDA for training.
- Although the notebook title mentions QLoRA, the saved training configuration uses FP32 and does not configure quantization. This practical run demonstrates LoRA.

## Learning Outcomes

Through this laboratory, I learned how to:

- Build a small instruction dataset from question-and-answer records.
- Split examples into training and evaluation sets with a fixed seed.
- Load a pretrained causal language model and its tokenizer.
- Format system, user, and assistant messages using the model's chat template.
- Configure LoRA adapters for selected attention projections.
- Use TRL's `SFTTrainer` to supervise fine-tune a language model.
- Configure epoch count, batch size, gradient accumulation, learning rate, checkpointing, and evaluation.
- Track training and evaluation loss and understand that token-level metrics are not equivalent to task-level accuracy.
- Save and reload a PEFT adapter for inference.
- Compare base and adapted model responses on Seen and Unseen prompts.
- Identify limitations caused by small synthetic datasets, small evaluation sets, prompt differences, and unsupported generated details.
- Distinguish standard LoRA from QLoRA, which requires a quantized base-model setup.

