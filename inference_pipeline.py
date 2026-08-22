import os
import io
import re
import json
import random
import numpy as np
import pandas as pd
import joblib
import faiss
import requests
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sentence_transformers import SentenceTransformer
from transformers import AutoImageProcessor, AutoModel

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

ARTIFACT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "artifacts",
)

ARTIFACTS = {
    "structured_scaler":
        "structured_scaler.pkl",

    "neighbor_scaler":
        "neighbor_scaler.pkl",

    "faiss_index":
        "retrieval_faiss.index",

    "reference_prices":
        "retrieval_reference_prices.npy",

    "reference_sample_ids":
        "retrieval_reference_sample_ids.npy",

    "config":
        "model_config.json",

    "model_zip":
        "gated_multimodal_retrieval_model.pt",
}

for name, filename in ARTIFACTS.items():
    path = os.path.join(
        ARTIFACT_DIR,
        filename
    )

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing artifact: {name}\n"
            f"Expected path: {path}"
        )

print("All required artifacts found.")

with open(os.path.join(ARTIFACT_DIR, "model_config.json")) as f:
    config = json.load(f)

structured_scaler = joblib.load(
    os.path.join(ARTIFACT_DIR, "structured_scaler.pkl")
)

neighbor_scaler = joblib.load(
    os.path.join(ARTIFACT_DIR, "neighbor_scaler.pkl")
)

faiss_index = faiss.read_index(
    os.path.join(ARTIFACT_DIR, "retrieval_faiss.index")
)

#Load Retrieval Reference Artifacts
reference_prices = np.load(
    os.path.join(
        ARTIFACT_DIR,
        "retrieval_reference_prices.npy"
    )
).astype(np.float32)

reference_sample_ids = np.load(
    os.path.join(
        ARTIFACT_DIR,
        "retrieval_reference_sample_ids.npy"
    )
)

print("Reference prices shape:", reference_prices.shape)
print("Reference sample IDs shape:", reference_sample_ids.shape)
print("FAISS vectors:", faiss_index.ntotal)

assert len(reference_prices) == len(reference_sample_ids)

print(
    "Number of retrieval references:",
    len(reference_prices)
)


# Preprocessing

def clean_catalog_text(text):
    if pd.isna(text):
        return ""
        
    text = str(text)
    text = text.lower()
    
    # Remove HTML tags
    text = re.sub(
        r'<.*?>',
        ' ',
        text
    )
    # Remove URLs
    text = re.sub(
        r'http\S+',
        ' ',
        text
    )
    # a-z, 0-9, whitespace, ., -, %
    text = re.sub(
        r'[^a-z0-9\s\.\-\%]',
        ' ',
        text
    )

    # Normalize whitespace
    text = re.sub(
        r'\s+',
        ' ',
        text
    ).strip()

    return text


# 5. BGE-M3 Text Encoder
TEXT_MODEL_NAME = "BAAI/bge-m3"

text_encoder = SentenceTransformer(
    TEXT_MODEL_NAME,
    device=str(device)
)

TEXT_DIM = text_encoder.get_sentence_embedding_dimension()

def generate_text_embedding(cleaned_text):
    cleaned_text = "" if cleaned_text is None else str(cleaned_text)

    emb = text_encoder.encode(
        [cleaned_text],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    return emb[0].astype(np.float32)


# 6. DINOv2-base Image Encoder

IMAGE_MODEL_NAME = "facebook/dinov2-base"

image_processor = AutoImageProcessor.from_pretrained(
    IMAGE_MODEL_NAME
)

image_encoder = AutoModel.from_pretrained(
    IMAGE_MODEL_NAME
).to(device)

image_encoder.eval()

for p in image_encoder.parameters():
    p.requires_grad = False

IMAGE_DIM = image_encoder.config.hidden_size

session = requests.Session()

def load_image_from_url(url, timeout=10):
    if not isinstance(url, str):
        raise ValueError("image_url must be a string")

    if not (url.startswith("http://") or url.startswith("https://")):
        raise ValueError("Invalid image URL")

    response = session.get(url, timeout=timeout)
    response.raise_for_status()

    return Image.open(
        io.BytesIO(response.content)
    ).convert("RGB")


def generate_image_embedding(image):
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL.Image.Image")

    inputs = image_processor(
        images=image.convert("RGB"),
        return_tensors="pt"
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = image_encoder(**inputs)

    emb = outputs.last_hidden_state[:, 0]
    emb = F.normalize(emb, p=2, dim=1)

    return emb[0].cpu().numpy().astype(np.float32)


# Structured Feature Extraction

WEIGHT_UNITS = {
    "mg": 0.001, "milligram": 0.001, "milligrams": 0.001,
    "g": 1.0, "gram": 1.0, "grams": 1.0,
    "kg": 1000.0, "kilogram": 1000.0, "kilograms": 1000.0,
    "oz": 28.3495, "ounce": 28.3495, "ounces": 28.3495,
    "lb": 453.592, "lbs": 453.592,
    "pound": 453.592, "pounds": 453.592,
}

VOLUME_UNITS = {
    "ml": 1.0, "milliliter": 1.0, "milliliters": 1.0,
    "millilitre": 1.0, "millilitres": 1.0,
    "l": 1000.0, "liter": 1000.0, "liters": 1000.0,
    "litre": 1000.0, "litres": 1000.0,
    "fl oz": 29.5735,
    "fluid ounce": 29.5735,
    "fluid ounces": 29.5735,
}

COUNT_UNITS = {
    "count", "ct", "piece", "pieces", "pc", "pcs",
    "pack", "packs", "pk", "bottle", "bottles",
    "can", "cans", "bag", "bags", "packet", "packets",
    "pouch", "pouches", "pod", "pods", "stick", "sticks"
}


def normalize_for_extraction(text):
    if pd.isna(text):
        return ""

    text = str(text).lower()
    text = text.replace("×", "x")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


WEIGHT_PATTERN = "|".join(
    re.escape(x) for x in sorted(WEIGHT_UNITS, key=len, reverse=True)
)

VOLUME_PATTERN = "|".join(
    re.escape(x) for x in sorted(VOLUME_UNITS, key=len, reverse=True)
)

COUNT_PATTERN = "|".join(
    re.escape(x) for x in sorted(COUNT_UNITS, key=len, reverse=True)
)

MULTIPACK_PATTERN = re.compile(
    rf"(?P<count>\d+(?:\.\d+)?)\s*x\s*"
    rf"(?P<quantity>\d+(?:\.\d+)?)\s*"
    rf"(?P<unit>{WEIGHT_PATTERN}|{VOLUME_PATTERN})\b",
    flags=re.IGNORECASE
)

QUANTITY_UNIT_PATTERN = re.compile(
    rf"(?P<quantity>\d+(?:\.\d+)?)\s*"
    rf"(?P<unit>{WEIGHT_PATTERN}|{VOLUME_PATTERN})\b",
    flags=re.IGNORECASE
)

PACK_OF_PATTERN = re.compile(
    r"\bpack\s+of\s+(?P<count>\d+(?:\.\d+)?)\b",
    flags=re.IGNORECASE
)

SET_OF_PATTERN = re.compile(
    r"\bset\s+of\s+(?P<count>\d+(?:\.\d+)?)\b",
    flags=re.IGNORECASE
)

COUNT_PATTERN_RE = re.compile(
    rf"(?P<count>\d+(?:\.\d+)?)\s*"
    rf"(?P<unit>{COUNT_PATTERN})\b",
    flags=re.IGNORECASE
)


def convert_quantity(quantity, unit):
    unit = unit.lower().strip()

    if unit in WEIGHT_UNITS:
        return {
            "category": "weight",
            "standardized_quantity": quantity * WEIGHT_UNITS[unit],
            "standardized_unit": "g"
        }

    if unit in VOLUME_UNITS:
        return {
            "category": "volume",
            "standardized_quantity": quantity * VOLUME_UNITS[unit],
            "standardized_unit": "ml"
        }

    return {
        "category": "other",
        "standardized_quantity": np.nan,
        "standardized_unit": "none"
    }


def extract_structured_features(text):
    text = normalize_for_extraction(text)

    features = {
        "quantity": np.nan,
        "unit": "none",
        "per_item_weight_g": np.nan,
        "per_item_volume_ml": np.nan,
        "pack_count": np.nan,
        "total_weight_g": np.nan,
        "total_volume_ml": np.nan,
        "item_count": np.nan,
        "has_weight": 0,
        "has_volume": 0,
        "has_count": 0,
        "has_multipack": 0,
        "has_pack_of": 0,
        "num_quantity_mentions": 0,
    }

    matches = list(QUANTITY_UNIT_PATTERN.finditer(text))
    features["num_quantity_mentions"] = len(matches)

    multipack = MULTIPACK_PATTERN.search(text)

    if multipack:
        pack_count = float(multipack.group("count"))
        quantity = float(multipack.group("quantity"))
        unit = multipack.group("unit").lower().strip()

        features["quantity"] = quantity
        features["unit"] = unit
        features["pack_count"] = pack_count
        features["has_multipack"] = 1

        converted = convert_quantity(quantity, unit)

        if converted["category"] == "weight":
            per_item = converted["standardized_quantity"]
            features["per_item_weight_g"] = per_item
            features["total_weight_g"] = per_item * pack_count
            features["has_weight"] = 1

        elif converted["category"] == "volume":
            per_item = converted["standardized_quantity"]
            features["per_item_volume_ml"] = per_item
            features["total_volume_ml"] = per_item * pack_count
            features["has_volume"] = 1

        return features

    pack_match = PACK_OF_PATTERN.search(text)
    if pack_match:
        features["pack_count"] = float(pack_match.group("count"))
        features["has_pack_of"] = 1

    set_match = SET_OF_PATTERN.search(text)
    if set_match and pd.isna(features["pack_count"]):
        features["pack_count"] = float(set_match.group("count"))

    if matches:
        match = matches[0]
        quantity = float(match.group("quantity"))
        unit = match.group("unit").lower().strip()

        features["quantity"] = quantity
        features["unit"] = unit

        converted = convert_quantity(quantity, unit)

        if converted["category"] == "weight":
            per_item = converted["standardized_quantity"]
            features["per_item_weight_g"] = per_item
            features["has_weight"] = 1

            if pd.notna(features["pack_count"]):
                features["total_weight_g"] = (
                    per_item * features["pack_count"]
                )
            else:
                features["total_weight_g"] = per_item

        elif converted["category"] == "volume":
            per_item = converted["standardized_quantity"]
            features["per_item_volume_ml"] = per_item
            features["has_volume"] = 1

            if pd.notna(features["pack_count"]):
                features["total_volume_ml"] = (
                    per_item * features["pack_count"]
                )
            else:
                features["total_volume_ml"] = per_item

    count_match = COUNT_PATTERN_RE.search(text)

    if count_match:
        features["item_count"] = float(count_match.group("count"))
        features["has_count"] = 1

    return features

# Recreate the Final Structured Vector

NUMERIC_STRUCTURED_COLUMNS = [
    "quantity",
    "pack_count",
    "per_item_weight_g",
    "per_item_volume_ml",
    "total_weight_g",
    "total_volume_ml",
    "item_count",
    "num_quantity_mentions",
]

DROP_STRUCTURED_COLUMNS = ["sample_id", "unit"]

STRUCTURED_FEATURE_COLUMNS = [
    "quantity",
    "per_item_weight_g",
    "per_item_volume_ml",
    "pack_count",
    "total_weight_g",
    "total_volume_ml",
    "item_count",
    "has_weight",
    "has_volume",
    "has_count",
    "has_multipack",
    "has_pack_of",
    "num_quantity_mentions",
    "log_quantity",
    "log_pack_count",
    "log_per_item_weight_g",
    "log_per_item_volume_ml",
    "log_total_weight_g",
    "log_total_volume_ml",
    "log_item_count",
    "log_num_quantity_mentions",
]

def add_structured_log_features(df):
    df = df.copy()
    for col in NUMERIC_STRUCTURED_COLUMNS:
        df[f"log_{col}"] = np.log1p(df[col].fillna(0))
    return df

def build_structured_vector(catalog_content):
    raw = pd.DataFrame([
        extract_structured_features(catalog_content)
    ])

    raw = add_structured_log_features(raw)

    raw = raw.drop(
        columns=DROP_STRUCTURED_COLUMNS,
        errors="ignore"
    )

    raw = raw.reindex(columns=STRUCTURED_FEATURE_COLUMNS)

    raw = raw.replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0)

    scaled = structured_scaler.transform(raw)

    return scaled[0].astype(np.float32), raw

# Build the Retrieval Representation

RETRIEVAL_TEXT_WEIGHT = float(
    config.get("retrieval_text_weight", 0.6)
)

RETRIEVAL_IMAGE_WEIGHT = float(
    config.get("retrieval_image_weight", 0.4)
)

RETRIEVAL_K = int(
    config.get("retrieval_k", 10)
)

def build_retrieval_embedding(text_embedding, image_embedding):
    text_embedding = np.asarray(text_embedding, dtype=np.float32)
    image_embedding = np.asarray(image_embedding, dtype=np.float32)

    text_embedding /= np.linalg.norm(text_embedding) + 1e-12
    image_embedding /= np.linalg.norm(image_embedding) + 1e-12

    retrieval = np.concatenate([
        RETRIEVAL_TEXT_WEIGHT * text_embedding,
        RETRIEVAL_IMAGE_WEIGHT * image_embedding,
    ])

    retrieval /= np.linalg.norm(retrieval) + 1e-12

    return retrieval.astype(np.float32)


# FAISS Retrieval and Six Neighbor Features

def build_neighbor_features(
    similarities,
    neighbor_indices,
    reference_prices
):
    features = []

    for sims, indices in zip(similarities, neighbor_indices):
        neighbor_prices = reference_prices[indices]

        mean_price = np.mean(neighbor_prices)
        median_price = np.median(neighbor_prices)
        min_price = np.min(neighbor_prices)
        max_price = np.max(neighbor_prices)
        std_price = np.std(neighbor_prices)

        weights = np.maximum(sims, 0)

        if weights.sum() > 1e-8:
            weighted_mean = (
                np.sum(weights * neighbor_prices)
                / weights.sum()
            )
        else:
            weighted_mean = mean_price

        features.append([
            mean_price,
            median_price,
            min_price,
            max_price,
            std_price,
            weighted_mean,
        ])

    return np.asarray(features, dtype=np.float32)

def retrieve_neighbor_features(
    retrieval_embedding,
    return_neighbors=False
):
    query = np.asarray(
        retrieval_embedding,
        dtype=np.float32
    ).reshape(1, -1)

    similarities, neighbor_indices = faiss_index.search(
        query,
        RETRIEVAL_K
    )

    raw_features = build_neighbor_features(
        similarities,
        neighbor_indices,
        reference_prices
    )

    scaled_features = neighbor_scaler.transform(
        np.log1p(raw_features)
    )

    if return_neighbors:
        return (
            scaled_features[0].astype(np.float32),
            raw_features[0],
            similarities[0],
            neighbor_indices[0],
        )

    return scaled_features[0].astype(np.float32)


# Final Gated Multimodal + Retrieval Model

class GatedMultimodalFusionRetrieval(nn.Module):
    def __init__(
        self,
        text_dim=1024,
        image_dim=768,
        struct_dim=20,
        retrieval_dim=6,
        hidden_dim=256,
    ):
        super().__init__()

        self.text_projection = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
        )

        self.image_projection = nn.Sequential(
            nn.Linear(image_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
        )

        self.struct_projection = nn.Sequential(
            nn.Linear(struct_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
        )

        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 3, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 3),
        )

        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

        self.retrieval_projection = nn.Sequential(
            nn.Linear(retrieval_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(0.1),
        )

        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim * 3 + 32, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(
            self,
            text,
            image,
            structured,
            retrieval,
            force_gates=None,
            return_gates=False,
        ):
            text_feat = self.text_projection(text)
            image_feat = self.image_projection(image)
            struct_feat = self.struct_projection(structured)
    
            combined = torch.cat(
                [text_feat, image_feat, struct_feat],
                dim=1,
            )
    
            if force_gates is not None:
                forced = torch.tensor(
                    force_gates,
                    dtype=combined.dtype,
                    device=combined.device,
                )
                gates = forced.unsqueeze(0).expand(
                    combined.size(0), -1
                )
            else:
                gate_logits = self.gate(combined)
                gates = torch.softmax(gate_logits, dim=1)
    
            text_feat = text_feat * gates[:, 0:1]
            image_feat = image_feat * gates[:, 1:2]
            struct_feat = struct_feat * gates[:, 2:3]
    
            fused = torch.cat(
                [text_feat, image_feat, struct_feat],
                dim=1,
            )
    
            retrieval_feat = self.retrieval_projection(
                retrieval
            )
    
            fused = torch.cat(
                [fused, retrieval_feat],
                dim=1,
            )
    
            output = self.regressor(fused)
            output = F.softplus(output)
    
            return output.squeeze(1), gates


# Load the Trained Model

checkpoint = torch.load(
    os.path.join(ARTIFACT_DIR, ARTIFACTS["model_zip"]),
    map_location=device
)

print("Checkpoint type:", type(checkpoint))
print("Checkpoint keys:", checkpoint.keys())

model = GatedMultimodalFusionRetrieval(
    text_dim=int(config["text_embedding_dim"]),
    image_dim=int(config["image_embedding_dim"]),
    struct_dim=int(config["structured_dim"]),
    retrieval_dim=int(config["retrieval_feature_dim"]),
    hidden_dim=int(config["hidden_dim"]),
).to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Model loaded successfully.")
print("Stored validation SMAPE:", checkpoint.get("best_val_smape"))


# End-to-End `predict_price()`

def predict_price(
    catalog_content,
    image=None,
    image_url=None,
):
    if catalog_content is None:
        raise ValueError(
            "catalog_content cannot be None."
        )
    catalog_content = str(
        catalog_content
    ).strip()
    
    if len(catalog_content) == 0:
        raise ValueError(
            "catalog_content cannot be empty."
        )

    if image is None and image_url is None:
        raise ValueError(
            "Please provide an image or a valid image URL."
        )

    if image is not None and image_url is not None:
        raise ValueError(
            "Provide either image or image_url, not both."
        )

    if image_url is not None:
        if not isinstance(image_url, str):
            raise ValueError(
                "image_url must be a string."
            )
        image_url = image_url.strip()
        
        if not image_url.startswith(
            ("http://", "https://")
        ):
            raise ValueError(
                "image_url must start with "
                "http:// or https://"
            )
    
    # Text preprocessing
    cleaned_text = clean_catalog_text(
        catalog_content
    )

    # Load image
    if image is None:

        if image_url is None:
            raise ValueError(
                "Provide either image or image_url."
            )

        image = load_image_from_url(
            image_url
        )

    # Text embedding
    text_embedding = generate_text_embedding(
        cleaned_text
    )

    # Image embedding
    image_embedding = generate_image_embedding(
        image
    )

    # Structured features
    structured_vector, structured_raw = (
        build_structured_vector(
            catalog_content
        )
    )

    # Multimodal retrieval embedding
    retrieval_embedding = build_retrieval_embedding(
        text_embedding,
        image_embedding
    )

    # FAISS retrieval
    (
        retrieval_vector,
        neighbor_raw_features,
        similarities,
        neighbor_indices,
    ) = retrieve_neighbor_features(
        retrieval_embedding,
        return_neighbors=True
    )

    # Convert to tensors
    text_tensor = torch.from_numpy(
        text_embedding
    ).unsqueeze(0).to(device)

    image_tensor = torch.from_numpy(
        image_embedding
    ).unsqueeze(0).to(device)

    struct_tensor = torch.from_numpy(
        structured_vector
    ).unsqueeze(0).to(device)

    retrieval_tensor = torch.from_numpy(
        retrieval_vector
    ).unsqueeze(0).to(device)

    # Model prediction
    with torch.no_grad():

        pred_log, gates = model(
            text_tensor,
            image_tensor,
            struct_tensor,
            retrieval_tensor
        )

    # Convert log-price → original price
    pred_log = torch.clamp(
        pred_log.view(-1),
        min=-20.0,
        max=20.0
    )

    predicted_price = torch.expm1(
        pred_log
    ).item()

    gates = gates[0].cpu().numpy()

    # Neighbor information
    neighbor_sample_ids = (
        reference_sample_ids[
            neighbor_indices
        ]
    )

    return {
        "predicted_price": float(
            predicted_price
        ),

        "predicted_log_price": float(
            pred_log.item()
        ),

        "text_gate": float(
            gates[0]
        ),

        "image_gate": float(
            gates[1]
        ),

        "structured_gate": float(
            gates[2]
        ),

        "neighbor_sample_ids":
            neighbor_sample_ids.tolist(),

        "neighbor_prices":
            reference_prices[
                neighbor_indices
            ].tolist(),

        "neighbor_similarities":
            similarities.tolist(),

        "neighbor_features":
            neighbor_raw_features.tolist(),

        "structured_features":
            structured_raw.iloc[
                0
            ].to_dict(),

        "cleaned_text":
            cleaned_text,
    }

def format_prediction_response(result):
    return {
        "predicted_price":
            result["predicted_price"],

        "gates": {
            "text":
                result["text_gate"],

            "image":
                result["image_gate"],

            "structured":
                result["structured_gate"],
        },

        "neighbors": [
            {
                "sample_id": sid,
                "price": price,
                "similarity": similarity
            }

            for sid, price, similarity
            in zip(
                result["neighbor_sample_ids"],
                result["neighbor_prices"],
                result["neighbor_similarities"]
            )
        ]
    }
