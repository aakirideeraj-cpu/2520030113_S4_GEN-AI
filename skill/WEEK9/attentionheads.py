import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModel

# Step 1: Select model
print("1. BERT")
print("2. GPT-2")
choice = input("Select model (1 or 2): ").strip()

if choice == "1":
    model_name = "bert-base-uncased"
elif choice == "2":
    model_name = "gpt2"
else:
    raise ValueError("Please select 1 for BERT or 2 for GPT-2.")

# Step 2: Load tokenizer and pretrained model
print(f"Loading {model_name}...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(
    model_name,
    attn_implementation="eager"
)
model.eval()

# Step 3: Read input sentence
text = input("Enter a sentence: ").strip()
if not text:
    raise ValueError("The input sentence cannot be empty.")

inputs = tokenizer(text, return_tensors="pt")
raw_tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
tokens = [token.replace("Ġ", " ") for token in raw_tokens]
print("\nTokens:", tokens)

# Step 4: Extract attention weights
with torch.no_grad():
    outputs = model(**inputs, output_attentions=True)

attentions = outputs.attentions
num_layers = len(attentions)
num_heads = attentions[0].shape[1]

print("Number of layers:", num_layers)
print("Heads per layer:", num_heads)
print("Total heads:", num_layers * num_heads)

# Step 5: Select a layer (user enters 1-based layer number)
layer_number = int(input(f"Enter layer (1-{num_layers}): "))
if not 1 <= layer_number <= num_layers:
    raise ValueError(f"Invalid layer number. Choose 1 to {num_layers}.")
layer = layer_number - 1

# Step 6: Plot all attention heads for the selected layer
fig, axes = plt.subplots(3, 4, figsize=(18, 12))
for head in range(num_heads):
    ax = axes[head // 4, head % 4]
    attention = attentions[layer][0, head].cpu().numpy()
    ax.imshow(attention, cmap="viridis", vmin=0, vmax=1)
    ax.set_title(f"Head {head + 1}")
    ax.set_xticks(range(len(tokens)))
    ax.set_yticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=90)
    ax.set_yticklabels(tokens)

fig.suptitle(f"{model_name} - Layer {layer_number}", fontsize=16)
plt.tight_layout()
plt.show()

# Step 7: Inspect a particular attention head
head_number = int(input(f"Enter head (1-{num_heads}): "))
if not 1 <= head_number <= num_heads:
    raise ValueError(f"Invalid head number. Choose 1 to {num_heads}.")
head = head_number - 1
weights = attentions[layer][0, head].cpu()

print("\nSelected Attention Matrix:\n", weights)

# Step 8: Identify maximum attention for each token
print("\nHighest Attention Relationships:")
for index, token in enumerate(tokens):
    max_index = torch.argmax(weights[index]).item()
    max_weight = weights[index, max_index].item()
    print(f"{token} --> {tokens[max_index]} : {max_weight:.4f}")

# Step 9: Verify row-wise attention sum
print("\nSum of attention weights per token:")
print(weights.sum(dim=-1))
