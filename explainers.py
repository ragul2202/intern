import shap
import numpy as np

# Human-friendly feature explanations — edit to match your domain wording
FEATURE_EXPLANATIONS = {
    "FileEntropy": "high file entropy (indicates likely encrypted or packed files)",
    "EncryptionAlgorithm": "use of a strong encryption algorithm",
    "RansomNote": "ransom note presence",
    "ProcessInjection": "process injection behavior",
    "Persistence": "persistence mechanisms (registry/service installation)",
    "NetworkActivity": "high network activity",
    "NumImports": "number of imported libraries",
    "NumSections": "number of PE sections",
    "SectionEntropy": "variation/entropy across sections",
    "NumDlls": "number of DLLs referenced",
    "NumFunctions": "number of functions exported/used",
    "UsesCryptoAPI": "calls to crypto APIs",
    "HasNetworkFunction": "network-related functions observed",
    "HasFileIO": "file I/O operations"
}

def build_shap_explainer(model, X_train_t, feature_names):
    """
    Build SHAP explainer. Returns an explainer object.
    """
    try:
        explainer = shap.Explainer(model, X_train_t, feature_names=feature_names)
    except Exception:
        # fallback (generic explainer)
        explainer = shap.Explainer(model.predict, X_train_t)
    return explainer


def explain_sample_with_shap_text(explainer, X_sample, feature_names, top_k=6):
    """
    Generate a human-readable textual explanation for a prediction.

    Returns:
      {
        "top_features": [ (feature_name, shap_value), ... ],
        "narrative": "Human readable explanation string",
        "feature_details": [ {"feature":..., "value":..., "shap":..., "role":...}, ... ]
      }
    """

    # Ensure numpy array and 2D shape
    X = np.array(X_sample)
    if X.ndim == 1:
        X = X.reshape(1, -1)

    # Compute SHAP values
    vals = explainer(X)
    # Extract numerical SHAP values robustly
    shap_vals = getattr(vals, "values", vals)
    shap_vals = np.array(shap_vals)

    # If shap_vals has extra dims (ensemble), average across model outputs
    if shap_vals.ndim > 2:
        # average across extra axes to end up with (n_samples, n_features)
        shap_vals = shap_vals.mean(axis=tuple(range(1, shap_vals.ndim - 1)))

    # take first sample
    sv = shap_vals[0] if shap_vals.ndim == 2 else np.array([shap_vals]).flatten()

    # Compute absolute importance and pick top_k
    abs_vals = np.abs(sv)
    idx_sorted = np.argsort(abs_vals)[::-1]
    top_idx = idx_sorted[:top_k]

    top_features = []
    feature_details = []

    for i in top_idx:
        fname = feature_names[i] if i < len(feature_names) else f"feature_{i}"
        shap_value = float(sv[i])
        top_features.append((fname, shap_value))

        # Determine role: increases or decreases predicted probability
        direction = "increases" if shap_value > 0 else "decreases"
        readable = FEATURE_EXPLANATIONS.get(fname, fname.replace("_", " ").lower())
        feature_details.append({
            "feature": fname,
            "shap": shap_value,
            "abs_shap": abs(shap_value),
            "role": direction,
            "readable": readable
        })

    # Compose a plain-language narrative
    # Example sentence structure:
    # "Top contributors: X (increases likelihood), Y (decreases likelihood), ... Overall the model predicted ... because ..."
    parts = []
    for d in feature_details:
        sign = "increases" if d["shap"] > 0 else "decreases"
        parts.append(f"{d['readable']} ({sign} likelihood)")

    narrative = "Top contributing factors: " + "; ".join(parts) + "."

    # Optional: a summary sentence about the strongest factor
    strongest = feature_details[0]
    strong_summary = f"The strongest factor was {strongest['readable']}, which {strongest['role']} the model's prediction most."

    # Combine
    narrative_full = narrative + " " + strong_summary

    return {
        "top_features": top_features,
        "narrative": narrative_full,
        "feature_details": feature_details
    }
