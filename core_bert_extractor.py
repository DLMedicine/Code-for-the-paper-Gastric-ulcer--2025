"""
Core BERT Text Feature Extraction Architecture
- Clinical text embedding using BERT transformer
- PCA dimensionality reduction
- Privacy-safe implementation without real patient data
"""

import numpy as np
import pandas as pd
import torch
from transformers import BertModel, BertTokenizer
from sklearn.decomposition import PCA
from tqdm import tqdm


# ============================================================================
# BERT Feature Extractor
# ============================================================================
class ClinicalTextExtractor:
    """
    BERT-based feature extractor for clinical text

    Architecture:
    - BERT tokenizer with max_length=512
    - BERT model for contextualized embeddings
    - [CLS] token extraction as document representation
    - Optional PCA dimensionality reduction
    """

    def __init__(self, model_path=None, max_length=512, use_cuda=True):
        """
        Initialize BERT model and tokenizer

        Args:
            model_path: Path to pre-trained BERT model (if None, uses 'bert-base-uncased')
            max_length: Maximum sequence length for tokenization
            use_cuda: Whether to use GPU if available
        """
        self.max_length = max_length
        self.device = torch.device('cuda' if use_cuda and torch.cuda.is_available() else 'cpu')

        # Load model and tokenizer
        if model_path:
            self.tokenizer = BertTokenizer.from_pretrained(model_path)
            self.model = BertModel.from_pretrained(model_path)
        else:
            # Fallback to base BERT model
            self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
            self.model = BertModel.from_pretrained('bert-base-uncased')

        self.model.to(self.device)
        self.model.eval()
        print(f"BERT model loaded on device: {self.device}")

    def extract_features(self, texts, batch_size=8):
        """
        Extract BERT features from clinical texts

        Args:
            texts: List of clinical text strings
            batch_size: Batch size for processing

        Returns:
            features: numpy array of shape [N, 768] where N is number of texts
        """
        features = []

        # Process texts in batches
        for i in tqdm(range(0, len(texts), batch_size), desc="Extracting BERT features"):
            batch_texts = texts[i:i+batch_size]
            batch_features = self._process_batch(batch_texts)
            features.extend(batch_features)

        return np.array(features)

    def _process_batch(self, texts):
        """Process a batch of texts through BERT"""
        # Tokenize batch
        inputs = self.tokenizer(
            texts,
            return_tensors='pt',
            truncation=True,
            padding=True,
            max_length=self.max_length
        ).to(self.device)

        # Extract features
        with torch.no_grad():
            outputs = self.model(**inputs)
            # Use [CLS] token embeddings as document representation
            cls_features = outputs.last_hidden_state[:, 0, :].cpu().numpy()

        return cls_features.tolist()


# ============================================================================
# PCA Dimensionality Reducer
# ============================================================================
class FeatureReducer:
    """PCA-based dimensionality reduction for BERT features"""

    def __init__(self, n_components=50):
        """
        Initialize PCA reducer

        Args:
            n_components: Number of principal components to retain
        """
        self.n_components = n_components
        self.pca = PCA(n_components=n_components)
        self.is_fitted = False

    def fit_transform(self, features):
        """
        Fit PCA and transform features

        Args:
            features: Input features of shape [N, D]

        Returns:
            reduced_features: Reduced features of shape [N, n_components]
        """
        reduced_features = self.pca.fit_transform(features)
        self.is_fitted = True

        # Print explained variance
        explained_variance = self.pca.explained_variance_ratio_
        total_variance = np.sum(explained_variance)
        print(f"PCA: {self.n_components} components explain {total_variance:.3f} of total variance")

        return reduced_features

    def transform(self, features):
        """Transform new features using fitted PCA"""
        if not self.is_fitted:
            raise ValueError("PCA must be fitted before transform")
        return self.pca.transform(features)

    def get_component_importance(self, feature_names=None, top_k=10):
        """
        Get most important features for each principal component

        Args:
            feature_names: Names of original features
            top_k: Number of top features to return per component

        Returns:
            component_info: Dictionary with component importance information
        """
        if not self.is_fitted:
            raise ValueError("PCA must be fitted first")

        components = self.pca.components_
        explained_variance = self.pca.explained_variance_ratio_

        component_info = {}
        for i in range(self.n_components):
            component_weights = np.abs(components[i])
            top_indices = np.argsort(component_weights)[-top_k:][::-1]

            if feature_names:
                top_features = [(feature_names[idx], component_weights[idx])
                               for idx in top_indices]
            else:
                top_features = [(f"feature_{idx}", component_weights[idx])
                               for idx in top_indices]

            component_info[f"PC{i+1}"] = {
                'explained_variance': explained_variance[i],
                'top_features': top_features
            }

        return component_info


# ============================================================================
# Complete Pipeline
# ============================================================================
class ClinicalTextPipeline:
    """Complete pipeline for clinical text feature extraction"""

    def __init__(self, model_path=None, pca_components=50, max_length=512):
        """
        Initialize complete pipeline

        Args:
            model_path: Path to BERT model
            pca_components: Number of PCA components
            max_length: Maximum text length
        """
        self.extractor = ClinicalTextExtractor(model_path, max_length)
        self.reducer = FeatureReducer(pca_components) if pca_components else None

    def fit_transform(self, texts, ids=None):
        """
        Complete pipeline: extract BERT features and apply PCA

        Args:
            texts: List of clinical texts
            ids: Optional list of patient/document IDs

        Returns:
            features_df: DataFrame with features and optional IDs
        """
        print(f"Processing {len(texts)} clinical texts...")

        # Extract BERT features
        bert_features = self.extractor.extract_features(texts)
        print(f"BERT features shape: {bert_features.shape}")

        # Apply PCA if configured
        if self.reducer:
            features = self.reducer.fit_transform(bert_features)
            feature_names = [f'PC{i+1}' for i in range(features.shape[1])]
        else:
            features = bert_features
            feature_names = [f'bert_feature_{i+1}' for i in range(features.shape[1])]

        # Create DataFrame
        features_df = pd.DataFrame(features, columns=feature_names)

        if ids is not None:
            features_df['id'] = ids

        return features_df

    def transform(self, texts, ids=None):
        """Transform new texts using fitted pipeline"""
        if self.reducer and not self.reducer.is_fitted:
            raise ValueError("Pipeline must be fitted before transform")

        # Extract BERT features
        bert_features = self.extractor.extract_features(texts)

        # Apply PCA if configured
        if self.reducer:
            features = self.reducer.transform(bert_features)
            feature_names = [f'PC{i+1}' for i in range(features.shape[1])]
        else:
            features = bert_features
            feature_names = [f'bert_feature_{i+1}' for i in range(features.shape[1])]

        # Create DataFrame
        features_df = pd.DataFrame(features, columns=feature_names)

        if ids is not None:
            features_df['id'] = ids

        return features_df


# ============================================================================
# Utility Functions
# ============================================================================
def generate_synthetic_clinical_texts(n_samples=100):
    """
    Generate synthetic clinical text data for testing
    (Replace with real clinical texts in actual use)
    """

    # Clinical text templates
    templates = [
        "Patient presents with {symptom} and {condition}. {treatment} was administered. Patient showed {outcome}.",
        "History of {condition}. Current symptoms include {symptom}. {treatment} recommended. {outcome} observed.",
        "Clinical findings: {symptom} with {condition}. Treatment plan: {treatment}. Response: {outcome}.",
        "Admission for {condition}. Patient reports {symptom}. {treatment} initiated. {outcome} at discharge.",
    ]

    symptoms = ['chest pain', 'shortness of breath', 'nausea', 'vomiting', 'abdominal pain',
                'headache', 'dizziness', 'fatigue', 'fever', 'cough']
    conditions = ['gastric ulcer', 'peptic ulcer', 'gastritis', 'GERD', 'dyspepsia',
                  'esophagitis', 'gastroenteritis', 'ulcerative colitis', 'Crohns disease', 'IBS']
    treatments = ['proton pump inhibitor', 'H2 blocker', 'antibiotic therapy', 'antacid',
                  'lifestyle modification', 'dietary changes', 'stress management', 'medication']
    outcomes = ['improvement', 'stable condition', 'symptom resolution', 'partial response',
                'complete recovery', 'ongoing monitoring needed', 'follow-up required']

    texts = []
    for i in range(n_samples):
        template = np.random.choice(templates)
        text = template.format(
            symptom=np.random.choice(symptoms),
            condition=np.random.choice(conditions),
            treatment=np.random.choice(treatments),
            outcome=np.random.choice(outcomes)
        )
        texts.append(text)

    # Generate synthetic IDs
    ids = [f"patient_{i+1:04d}" for i in range(n_samples)]

    return texts, ids


# ============================================================================
# Example Usage
# ============================================================================
if __name__ == "__main__":
    # Generate synthetic clinical texts for demonstration
    print("Generating synthetic clinical texts...")
    texts, patient_ids = generate_synthetic_clinical_texts(n_samples=50)

    print(f"Sample text: {texts[0]}")

    # Initialize pipeline (using base BERT since custom model path not available)
    pipeline = ClinicalTextPipeline(
        model_path=None,  # Uses 'bert-base-uncased'
        pca_components=25,  # Reduce from 768 to 25 dimensions
        max_length=512
    )

    # Extract features
    features_df = pipeline.fit_transform(texts, patient_ids)

    print(f"\nFeatures shape: {features_df.shape}")
    print(f"Features columns: {features_df.columns.tolist()[:10]}...")  # Show first 10 columns

    # Show PCA component information
    if pipeline.reducer:
        component_info = pipeline.reducer.get_component_importance()
        print(f"\nTop principal component (PC1) explains {component_info['PC1']['explained_variance']:.3f} of variance")

    # Save results
    output_path = "/mnt/k/小川的数据/论文/消化/胃溃疡/code-胃溃疡/synthetic_text_features.csv"
    features_df.to_csv(output_path, index=False)
    print(f"\nFeatures saved to: {output_path}")