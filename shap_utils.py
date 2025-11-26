# ...new file...
import os
import traceback
import joblib
import numpy as np
import pandas as pd

# matplotlib headless
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    shap = None
    SHAP_AVAILABLE = False

from flask import current_app

def _get_preprocessor_and_model(model):
    """If model is a Pipeline(model.named_steps['preprocessor'], model.named_steps['model']) return (preprocessor, core_model)."""
    pre = None
    core = model
    try:
        if hasattr(model, "named_steps"):
            pre = model.named_steps.get("preprocessor", None)
            core = model.named_steps.get("model", model)
    except Exception:
        pass
    return pre, core

def _get_feature_names_from_preprocessor(preprocessor, input_columns):
    """Try scikit-learn get_feature_names_out, else fallback to input_columns."""
    try:
        return list(preprocessor.get_feature_names_out(input_columns))
    except Exception:
        # ColumnTransformer older sklearn: try manual extraction
        try:
            # some transformers expose transformers_ with column specs
            names = []
            for name, trans, cols in getattr(preprocessor, "transformers_", []):
                if isinstance(cols, (list, tuple)):
                    for c in cols:
                        if isinstance(c, str):
                            names.append(c)
                        else:
                            names.append(str(c))
            if names:
                return names
        except Exception:
            pass
    return list(input_columns)

def _transform_with_preprocessor(preprocessor, X_df):
    """Return transformed numpy array and feature names if possible."""
    if preprocessor is None:
        # no preprocessing; just return values and original column names
        return X_df.values, list(X_df.columns)
    # ensure DataFrame input for ColumnTransformer
    if not isinstance(X_df, pd.DataFrame):
        X_df = pd.DataFrame(X_df)
    X_trans = preprocessor.transform(X_df)
    # try to get feature names
    fnames = _get_feature_names_from_preprocessor(preprocessor, list(X_df.columns))
    # if transformer returns sparse matrix convert to array
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()
    return np.asarray(X_trans, dtype=float), fnames

def _explain_voting_core(core_model, X_bg, X_row):
    """
    core_model is e.g., VotingClassifier. X_bg and X_row are transformed numeric arrays.
    Returns aggregated contribution array (n_features,) for the first sample in X_row.
    """
    n_features = X_row.shape[1]
    agg = np.zeros(n_features, dtype=float)
    total_w = 0.0

    # handle VotingClassifier with named_estimators_ or estimators_
    estimators = {}
    weights = None
    if hasattr(core_model, "named_estimators_"):
        estimators = core_model.named_estimators_
    elif hasattr(core_model, "estimators_"):
        # estimators_ is a list of (name, estimator) or list of estimators
        try:
            for item in core_model.estimators_:
                if isinstance(item, tuple):
                    estimators[item[0]] = item[1]
        except Exception:
            pass

    if hasattr(core_model, "weights_") and core_model.weights_ is not None:
        weights = list(core_model.weights_)

    names = list(estimators.keys())
    for idx, name in enumerate(names):
        est = estimators[name]
        weight = 1.0
        if weights:
            try:
                weight = float(weights[idx]) if weights[idx] is not None else 1.0
            except Exception:
                weight = 1.0
        try:
            # Tree models -> TreeExplainer
            if hasattr(est, "feature_importances_") or est.__class__.__name__.lower().find("forest") != -1 or "gradient" in est.__class__.__name__.lower():
                expl = shap.TreeExplainer(est, X_bg)
                sv = expl.shap_values(X_row)
                # shap_values can be list (classes) or array
                if isinstance(sv, list):
                    # pick positive class if binary else sum absolute across classes
                    if len(sv) == 2:
                        vals = np.asarray(sv[1])[0]
                    else:
                        vals = np.sum(np.abs(np.asarray(sv)), axis=0)[0]
                else:
                    vals = np.asarray(sv)[0]
            else:
                # Linear-like models -> LinearExplainer if available, else KernelExplainer
                try:
                    expl = shap.LinearExplainer(est, X_bg, feature_dependence="independent")
                    sv = expl.shap_values(X_row)
                    vals = np.asarray(sv)[0] if hasattr(sv, "__len__") else np.asarray(sv)
                except Exception:
                    expl = shap.KernelExplainer(lambda x: est.predict_proba(x), X_bg)
                    sv = expl.shap_values(X_row)
                    if isinstance(sv, list):
                        if len(sv) == 2:
                            vals = np.asarray(sv[1])[0]
                        else:
                            vals = np.sum(np.abs(np.asarray(sv)), axis=0)[0]
                    else:
                        vals = np.asarray(sv)[0]
            # ensure length matches
            if vals.shape[0] != n_features:
                # try to pad/truncate
                if vals.shape[0] < n_features:
                    vals = np.concatenate([vals, np.zeros(n_features - vals.shape[0])])
                else:
                    vals = vals[:n_features]
            agg += weight * vals
            total_w += weight
        except Exception:
            # skip estimator on failure but continue
            traceback.print_exc()
            continue

    if total_w > 0:
        agg = agg / total_w
    return agg

def generate_shap_image(model_or_path, X_df, out_rel_path):
    """
    Generate a SHAP explanation image for X_df (DataFrame, single-row recommended).
    - model_or_path: loaded model object or path to joblib model
    - X_df: pandas DataFrame (one or few rows)
    - out_rel_path: relative path under static/, e.g. "images/shap_123.png"
    Returns absolute path to saved image or None.
    """
    if not SHAP_AVAILABLE:
        print("SHAP not installed; skip shap image generation")
        return None

    try:
        model = joblib.load(model_or_path) if isinstance(model_or_path, str) else model_or_path

        pre, core = _get_preprocessor_and_model(model)

        # ensure DataFrame input
        if not isinstance(X_df, pd.DataFrame):
            X_df = pd.DataFrame(X_df)

        # prepare background (use X_df itself or up to 50 samples if available)
        try:
            bg = X_df.sample(min(50, max(1, len(X_df))))
        except Exception:
            bg = X_df

        # transform background and row with preprocessor if present
        X_bg_trans, feature_names = _transform_with_preprocessor(pre, bg)
        X_row_trans, _ = _transform_with_preprocessor(pre, X_df.iloc[[0]])

        # Aggregate contributions depending on core model type
        if hasattr(core, "predict_proba") and hasattr(core, "named_estimators_"):
            # VotingClassifier or ensemble -> explain base estimators
            contributions = _explain_voting_core(core, X_bg_trans, X_row_trans)
        else:
            # try to explain core directly (e.g., single estimator)
            try:
                # prefer TreeExplainer for tree models
                if hasattr(core, "feature_importances_"):
                    expl = shap.TreeExplainer(core, X_bg_trans)
                    sv = expl.shap_values(X_row_trans)
                    if isinstance(sv, list):
                        if len(sv) == 2:
                            contributions = np.asarray(sv[1])[0]
                        else:
                            contributions = np.sum(np.abs(np.asarray(sv)), axis=0)[0]
                    else:
                        contributions = np.asarray(sv)[0]
                else:
                    # try LinearExplainer then KernelExplainer
                    try:
                        expl = shap.LinearExplainer(core, X_bg_trans, feature_dependence="independent")
                        sv = expl.shap_values(X_row_trans)
                        contributions = np.asarray(sv)[0] if hasattr(sv, "__len__") else np.asarray(sv)
                    except Exception:
                        expl = shap.KernelExplainer(lambda x: core.predict_proba(x), X_bg_trans)
                        sv = expl.shap_values(X_row_trans)
                        if isinstance(sv, list):
                            if len(sv) == 2:
                                contributions = np.asarray(sv[1])[0]
                            else:
                                contributions = np.sum(np.abs(np.asarray(sv)), axis=0)[0]
                        else:
                            contributions = np.asarray(sv)[0]
            except Exception:
                traceback.print_exc()
                print("Could not create SHAP explainer for model")
                return None

        # ensure contributions is 1D array matching feature_names
        contributions = np.asarray(contributions, dtype=float).flatten()
        if len(contributions) != len(feature_names):
            # try to align lengths
            if len(contributions) < len(feature_names):
                contributions = np.concatenate([contributions, np.zeros(len(feature_names) - len(contributions))])
            else:
                contributions = contributions[: len(feature_names)]

        # create bar plot of top-k features by absolute impact
        k = min(20, len(feature_names))
        idx = np.argsort(-np.abs(contributions))[:k]
        labels = [feature_names[i] for i in idx]
        vals = contributions[idx]

        fig, ax = plt.subplots(figsize=(8, max(4, 0.3 * k)))
        colors = ["#d9534f" if v < 0 else "#5cb85c" for v in vals]
        ax.barh(range(len(vals))[::-1], vals[::-1], color=colors[::-1])
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels(labels[::-1])
        ax.set_xlabel("SHAP contribution (signed)")
        ax.set_title("Top feature contributions (SHAP)")

        plt.tight_layout()

        out_path = os.path.join(current_app.root_path, "static", out_rel_path)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path

    except Exception as e:
        traceback.print_exc()
        print("Error generating SHAP image:", e)
        return None