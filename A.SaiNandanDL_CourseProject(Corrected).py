# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.18.1
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown] id="4KnxpzozCVW4"
# Importing

# %% id="9k2kerWrCdVq" executionInfo={"status": "ok", "timestamp": 1766909670641, "user_tz": -330, "elapsed": 23569, "user": {"displayName": "Pokemon Master", "userId": "18362346931664919500"}}
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import reuters
from tensorflow.keras.preprocessing.sequence import pad_sequences

from sklearn.metrics import confusion_matrix, f1_score
import matplotlib.pyplot as plt
import seaborn as sns

# %% [markdown] id="s5JsW4qiCgel"
# Load and Preprocess Reuters Dataset
#

# %% colab={"base_uri": "https://localhost:8080/"} id="zADIEmEUCs-T" executionInfo={"status": "ok", "timestamp": 1766909672694, "user_tz": -330, "elapsed": 2051, "user": {"displayName": "Pokemon Master", "userId": "18362346931664919500"}} outputId="c5ca868c-2d82-4c2f-c4cb-a8e02dad1425"
# Parameters
vocab_size = 10000
maxlen = 200

embed_dim = 32
num_heads = 4

ff_dim1 = 32   # First & Last encoder blocks
ff_dim2 = 64   # Intermediate encoder blocks

batch_size = 32
epochs = 10

# Load dataset
(x_train, y_train), (x_test, y_test) = reuters.load_data(num_words=vocab_size)

# Pad sequences
x_train = pad_sequences(x_train, maxlen=maxlen)
x_test = pad_sequences(x_test, maxlen=maxlen)

num_classes = np.max(y_train) + 1

print("Training samples:", x_train.shape)
print("Test samples:", x_test.shape)
print("Number of classes:", num_classes)


# %% [markdown] id="cU9gLrjcCwGJ"
# Positional Embedding Layer

# %% id="_mNWsGDYC5PU" executionInfo={"status": "ok", "timestamp": 1766909672715, "user_tz": -330, "elapsed": 8, "user": {"displayName": "Pokemon Master", "userId": "18362346931664919500"}}
class PositionalEmbedding(layers.Layer):
    def __init__(self, maxlen, vocab_size, embed_dim):
        super().__init__()
        self.token_emb = layers.Embedding(
            input_dim=vocab_size, output_dim=embed_dim
        )
        self.pos_emb = layers.Embedding(
            input_dim=maxlen, output_dim=embed_dim
        )

    def call(self, x):
        positions = tf.range(start=0, limit=tf.shape(x)[-1], delta=1)
        positions = self.pos_emb(positions)
        x = self.token_emb(x)
        return x + positions



# %% [markdown] id="ubX__SVtC_Sz"
# Transformer Encoder Block (Encoder Only)

# %% id="A5rSKV7yDBHj" executionInfo={"status": "ok", "timestamp": 1766909672770, "user_tz": -330, "elapsed": 48, "user": {"displayName": "Pokemon Master", "userId": "18362346931664919500"}}
class TransformerEncoder(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):
        super().__init__()
        self.att = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim
        )
        self.ffn = models.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(embed_dim),
        ])
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)

    def call(self, inputs, training=False):
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)

        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)



# %% [markdown] id="6U_CwhymDCql"
# Transformer Model

# %% id="vBpjY1_mDHSO" executionInfo={"status": "ok", "timestamp": 1766909672782, "user_tz": -330, "elapsed": 9, "user": {"displayName": "Pokemon Master", "userId": "18362346931664919500"}}
def build_transformer_model(num_transformer_layers):

    assert num_transformer_layers >= 3, "Minimum 3 encoder layers required"

    print("\n--------------------------------------------")
    print(f"Building Transformer with {num_transformer_layers} Encoder Layers")
    print("--------------------------------------------")

    inputs = layers.Input(shape=(maxlen,))
    x = PositionalEmbedding(maxlen, vocab_size, embed_dim)(inputs)

    # ----- First Encoder Block -----
    print(f"Adding FIRST encoder block (ff_dim = {ff_dim1})")
    x = TransformerEncoder(embed_dim, num_heads, ff_dim1)(x)

    # ----- Intermediate Encoder Blocks -----
    num_intermediate = num_transformer_layers - 2

    for i in range(num_intermediate):
        print(
            f"Adding INTERMEDIATE encoder block "
            f"{i + 1} of {num_intermediate} (ff_dim = {ff_dim2})"
        )
        x = TransformerEncoder(embed_dim, num_heads, ff_dim2)(x)

    # ----- Last Encoder Block -----
    print(f"Adding LAST encoder block (ff_dim = {ff_dim1})")
    x = TransformerEncoder(embed_dim, num_heads, ff_dim1)(x)

    # ----- Classification Head -----
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    return model



# %% [markdown] id="t_llUkMYDJAG"
# Training and Evaluation Function

# %% id="RA-dbfGODLdQ" executionInfo={"status": "ok", "timestamp": 1766909672823, "user_tz": -330, "elapsed": 34, "user": {"displayName": "Pokemon Master", "userId": "18362346931664919500"}}
def train_and_evaluate(num_layers):
    print(f"\nTraining Transformer with {num_layers} Encoder Layers")

    model = build_transformer_model(num_layers)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(
        x_train, y_train,
        epochs=10,
        batch_size=64,
        validation_split=0.2,
        verbose=1
    )

    y_pred = np.argmax(model.predict(x_test), axis=1)

    f1 = f1_score(y_test, y_pred, average="macro")
    cm = confusion_matrix(y_test, y_pred)

    return f1, cm



# %% [markdown] id="ZTJkAhzbDPNz"
#  Experiments (3, 5, 7 Layers)

# %% colab={"base_uri": "https://localhost:8080/"} id="foxOwXwlDR8k" executionInfo={"status": "ok", "timestamp": 1766916230968, "user_tz": -330, "elapsed": 6558143, "user": {"displayName": "Pokemon Master", "userId": "18362346931664919500"}} outputId="051b2598-89c6-4b55-8727-4308ddb02e3c"
results = {}

for n_layers in [3, 5, 7]:
    f1, cm = train_and_evaluate(n_layers)
    results[n_layers] = {"f1": f1, "cm": cm}


# %% [markdown] id="P_Kzi8rCDT-k"
# Confusion Matrices

# %% colab={"base_uri": "https://localhost:8080/", "height": 1000} id="TS6uavOwDVj0" executionInfo={"status": "ok", "timestamp": 1766916232214, "user_tz": -330, "elapsed": 1231, "user": {"displayName": "Pokemon Master", "userId": "18362346931664919500"}} outputId="23971c3e-f586-4896-c740-862255a961ca"
for n_layers, data in results.items():
    plt.figure(figsize=(8, 6))
    sns.heatmap(data["cm"], cmap="Blues", cbar=False)
    plt.title(f"Confusion Matrix – {n_layers} Transformer Layers")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.show()


# %% [markdown] id="YOv1qbibDXUu"
# Best Transformer Depth

# %% colab={"base_uri": "https://localhost:8080/"} id="_9vg75OsDZHK" executionInfo={"status": "ok", "timestamp": 1766916232223, "user_tz": -330, "elapsed": 6, "user": {"displayName": "Pokemon Master", "userId": "18362346931664919500"}} outputId="2ead1dee-23c3-4a37-d2f6-3524f27f6480"
best_layers = max(results, key=lambda x: results[x]["f1"])
print("Best performing num_transformer_layers:", best_layers)


# %% [markdown] id="NGozbuhYDbCO"
# F1 Score Bar Chart (Macro f1 scores from 6 models used in assignment
# + 3 Transformer Models)

# %% colab={"base_uri": "https://localhost:8080/", "height": 609} id="V_RCo4ESDdUs" executionInfo={"status": "ok", "timestamp": 1766919842016, "user_tz": -330, "elapsed": 510, "user": {"displayName": "Pokemon Master", "userId": "18362346931664919500"}} outputId="5e417277-15f4-4a01-e260-9778afc0c4bb"

assignment_f1_scores = {
    "SimpleRNN": 0.16,
    "LSTM": 0.05,
    "GRU": 0.09,
    "BiSimpleRNN": 0.16,
    "BiLSTM": 0.14,
    "BiGRU": 0.09
}

transformer_f1_scores = {
    f"Transformer-{k}": v["f1"]
    for k, v in results.items()
}

all_models = {**assignment_f1_scores, **transformer_f1_scores}

plt.figure(figsize=(12, 6))
bars = plt.bar(all_models.keys(), all_models.values())
plt.xticks(rotation=45)
plt.ylabel("F1-Score")
plt.title("Macro F1-Scores from Assignment and Transformer Models")

for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.3f}",
        ha="center",
        va="bottom"
    )

plt.show()


# %% [markdown] id="xpOQ55a6hZEY"
# Used ChatGPT and Gemini to understand the logic and code behind the Transformer Encoder Block and the Positional Embedding layer. Also used ChatGPT to understand how and why the transformer models are better than the models used in assignment 1.
#
#
