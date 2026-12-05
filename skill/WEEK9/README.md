# WEEK 9 – Visualizing Attention Weights in BERT and GPT-2

## Problem
Visualize real attention weights in pretrained BERT and GPT-2 models.

## Files
- `bert_attention.py` – loads BERT, extracts attention weights, prints an attention matrix, and displays a heatmap for the first layer and first head.
- `gpt2_attention.py` – performs the same attention visualization using GPT-2.
- `attentionheads.py` – lets the user select BERT or GPT-2, enter a sentence and layer, visualize all 12 attention heads for that layer, inspect one selected head, and view the highest-attention token relationships and row-wise sums.
- `requirements.txt` – Python dependencies.

## Setup
Create and activate a virtual environment if desired, then install dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Run the programs
Run each script from this folder:

```powershell
python bert_attention.py
python gpt2_attention.py
python attentionheads.py
```

The first run downloads the selected pretrained model and tokenizer from Hugging Face. An internet connection is required for this initial download.

## What to observe
- BERT uses bidirectional self-attention; its heatmap displays token-to-token attention for the selected layer and head.
- GPT-2 uses causal self-attention; each token can attend only to itself and earlier tokens, producing a lower-triangular attention pattern.
- The attention-head script displays all heads in the selected layer and prints the strongest attention relationship for each token.
- Attention weights for each query token sum to approximately 1.

## Notes
The scripts use `attn_implementation="eager"` so Transformers returns attention weights for visualization. The sample sentence and layer/head selections follow the Week 9 practical instructions.
