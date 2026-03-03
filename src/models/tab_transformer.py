"""
TabTransformer Model
====================
Transformer-based model for tabular data churn prediction.
Implements self-attention mechanism for feature interactions.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import logging
import joblib
import os

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

logger = logging.getLogger(__name__)


if TORCH_AVAILABLE:
    class TabularDataset(Dataset):
        """PyTorch Dataset for tabular data."""
        
        def __init__(
            self,
            categorical_data: np.ndarray,
            numerical_data: np.ndarray,
            labels: Optional[np.ndarray] = None
        ):
            self.categorical = torch.LongTensor(categorical_data)
            self.numerical = torch.FloatTensor(numerical_data)
            self.labels = torch.FloatTensor(labels) if labels is not None else None
        
        def __len__(self):
            return len(self.categorical)
        
        def __getitem__(self, idx):
            if self.labels is not None:
                return self.categorical[idx], self.numerical[idx], self.labels[idx]
            return self.categorical[idx], self.numerical[idx]
    
    
    class MultiHeadAttention(nn.Module):
        """Multi-head self-attention layer."""
        
        def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
            super().__init__()
            self.attention = nn.MultiheadAttention(
                embed_dim=embed_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True
            )
            self.norm = nn.LayerNorm(embed_dim)
            self.dropout = nn.Dropout(dropout)
        
        def forward(self, x):
            attn_out, _ = self.attention(x, x, x)
            x = self.norm(x + self.dropout(attn_out))
            return x
    
    
    class TransformerBlock(nn.Module):
        """Single transformer block with attention and feedforward."""
        
        def __init__(
            self,
            embed_dim: int,
            num_heads: int,
            ff_dim: int,
            dropout: float = 0.1
        ):
            super().__init__()
            self.attention = MultiHeadAttention(embed_dim, num_heads, dropout)
            
            self.ff = nn.Sequential(
                nn.Linear(embed_dim, ff_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(ff_dim, embed_dim),
                nn.Dropout(dropout)
            )
            self.norm = nn.LayerNorm(embed_dim)
        
        def forward(self, x):
            x = self.attention(x)
            x = self.norm(x + self.ff(x))
            return x
    
    
    class TabTransformerModel(nn.Module):
        """
        TabTransformer: Transformer-based model for tabular data.
        
        Uses embeddings for categorical features and processes them
        through transformer layers for learning feature interactions.
        """
        
        def __init__(
            self,
            num_categories: List[int],
            num_numerical: int,
            embed_dim: int = 32,
            num_heads: int = 4,
            num_layers: int = 4,
            ff_dim: int = 128,
            dropout: float = 0.1,
            output_dim: int = 1
        ):
            super().__init__()
            
            self.num_categorical = len(num_categories)
            self.num_numerical = num_numerical
            self.embed_dim = embed_dim
            
            # Categorical embeddings
            self.cat_embeddings = nn.ModuleList([
                nn.Embedding(num_cat + 1, embed_dim)  # +1 for unknown
                for num_cat in num_categories
            ])
            
            # Column embeddings (learnable positional embeddings for features)
            self.col_embeddings = nn.Parameter(
                torch.randn(self.num_categorical, embed_dim)
            )
            
            # Transformer layers for categorical features
            self.transformer = nn.Sequential(*[
                TransformerBlock(embed_dim, num_heads, ff_dim, dropout)
                for _ in range(num_layers)
            ])
            
            # Numerical feature processing
            self.num_linear = nn.Sequential(
                nn.Linear(num_numerical, ff_dim),
                nn.ReLU(),
                nn.BatchNorm1d(ff_dim),
                nn.Dropout(dropout),
                nn.Linear(ff_dim, embed_dim * 2),
                nn.ReLU()
            )
            
            # Final classification head
            total_dim = (self.num_categorical * embed_dim) + (embed_dim * 2)
            self.classifier = nn.Sequential(
                nn.Linear(total_dim, ff_dim),
                nn.ReLU(),
                nn.BatchNorm1d(ff_dim),
                nn.Dropout(dropout),
                nn.Linear(ff_dim, ff_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(ff_dim // 2, output_dim)
            )
        
        def forward(self, categorical: torch.Tensor, numerical: torch.Tensor):
            # Process categorical features
            cat_embeds = []
            for i, embedding in enumerate(self.cat_embeddings):
                cat_embeds.append(embedding(categorical[:, i]))
            
            # Stack and add column embeddings
            x_cat = torch.stack(cat_embeds, dim=1)  # (batch, num_cat, embed_dim)
            x_cat = x_cat + self.col_embeddings
            
            # Apply transformer
            x_cat = self.transformer(x_cat)
            
            # Flatten categorical output
            x_cat = x_cat.flatten(start_dim=1)  # (batch, num_cat * embed_dim)
            
            # Process numerical features
            x_num = self.num_linear(numerical)
            
            # Concatenate and classify
            x = torch.cat([x_cat, x_num], dim=1)
            logits = self.classifier(x)
            
            return logits


class TabTransformer:
    """
    High-level TabTransformer wrapper for churn prediction.
    
    Handles data preprocessing, training, and inference.
    """
    
    def __init__(
        self,
        categorical_features: List[str],
        numerical_features: List[str],
        embed_dim: int = 32,
        num_heads: int = 4,
        num_layers: int = 4,
        ff_dim: int = 128,
        dropout: float = 0.1,
        learning_rate: float = 0.001,
        batch_size: int = 64,
        epochs: int = 50,
        device: Optional[str] = None
    ):
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for TabTransformer. Install with: pip install torch")
        
        self.categorical_features = categorical_features
        self.numerical_features = numerical_features
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.ff_dim = ff_dim
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        
        # Determine device
        if device:
            self.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        
        self.model: Optional[TabTransformerModel] = None
        self.category_encoders: Dict[str, Dict[Any, int]] = {}
        self.numerical_stats: Dict[str, Tuple[float, float]] = {}
        self.num_categories: List[int] = []
        self.is_fitted = False
    
    def _encode_categorical(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        """Encode categorical features."""
        encoded = []
        
        for col in self.categorical_features:
            if fit:
                unique_vals = df[col].unique()
                self.category_encoders[col] = {
                    val: idx for idx, val in enumerate(unique_vals)
                }
                self.num_categories.append(len(unique_vals))
            
            encoder = self.category_encoders[col]
            encoded.append(df[col].map(
                lambda x: encoder.get(x, len(encoder))  # Unknown = last index
            ).values)
        
        return np.column_stack(encoded)
    
    def _normalize_numerical(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        """Normalize numerical features."""
        normalized = []
        
        for col in self.numerical_features:
            values = df[col].values.astype(float)
            
            if fit:
                mean, std = values.mean(), values.std()
                if std == 0:
                    std = 1
                self.numerical_stats[col] = (mean, std)
            
            mean, std = self.numerical_stats[col]
            normalized.append((values - mean) / std)
        
        return np.column_stack(normalized)
    
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        validation_split: float = 0.2,
        early_stopping_patience: int = 5,
        verbose: bool = True
    ) -> Dict[str, List[float]]:
        """
        Train the TabTransformer model.
        
        Args:
            X: Feature DataFrame
            y: Target Series
            validation_split: Fraction for validation
            early_stopping_patience: Patience for early stopping
            verbose: Print progress
            
        Returns:
            Training history with losses and metrics
        """
        # Prepare data
        cat_data = self._encode_categorical(X, fit=True)
        num_data = self._normalize_numerical(X, fit=True)
        labels = y.values
        
        # Train/validation split
        n_val = int(len(X) * validation_split)
        indices = np.random.permutation(len(X))
        train_idx, val_idx = indices[n_val:], indices[:n_val]
        
        train_dataset = TabularDataset(
            cat_data[train_idx],
            num_data[train_idx],
            labels[train_idx]
        )
        val_dataset = TabularDataset(
            cat_data[val_idx],
            num_data[val_idx],
            labels[val_idx]
        )
        
        train_loader = DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=self.batch_size
        )
        
        # Initialize model
        self.model = TabTransformerModel(
            num_categories=self.num_categories,
            num_numerical=len(self.numerical_features),
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            num_layers=self.num_layers,
            ff_dim=self.ff_dim,
            dropout=self.dropout
        ).to(self.device)
        
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=0.01
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', patience=3, factor=0.5
        )
        criterion = nn.BCEWithLogitsLoss()
        
        # Training history
        history = {
            'train_loss': [],
            'val_loss': [],
            'val_accuracy': [],
            'val_auc': []
        }
        
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None
        
        for epoch in range(self.epochs):
            # Training
            self.model.train()
            train_losses = []
            
            for cat, num, y_batch in train_loader:
                cat = cat.to(self.device)
                num = num.to(self.device)
                y_batch = y_batch.to(self.device).unsqueeze(1)
                
                optimizer.zero_grad()
                logits = self.model(cat, num)
                loss = criterion(logits, y_batch)
                loss.backward()
                optimizer.step()
                
                train_losses.append(loss.item())
            
            avg_train_loss = np.mean(train_losses)
            history['train_loss'].append(avg_train_loss)
            
            # Validation
            self.model.eval()
            val_losses = []
            val_preds = []
            val_labels = []
            
            with torch.no_grad():
                for cat, num, y_batch in val_loader:
                    cat = cat.to(self.device)
                    num = num.to(self.device)
                    y_batch = y_batch.to(self.device).unsqueeze(1)
                    
                    logits = self.model(cat, num)
                    loss = criterion(logits, y_batch)
                    val_losses.append(loss.item())
                    
                    probs = torch.sigmoid(logits)
                    val_preds.extend(probs.cpu().numpy().flatten())
                    val_labels.extend(y_batch.cpu().numpy().flatten())
            
            avg_val_loss = np.mean(val_losses)
            val_preds = np.array(val_preds)
            val_labels = np.array(val_labels)
            
            accuracy = ((val_preds >= 0.5) == val_labels).mean()
            
            # Calculate AUC
            try:
                from sklearn.metrics import roc_auc_score
                auc = roc_auc_score(val_labels, val_preds)
            except:
                auc = 0.5
            
            history['val_loss'].append(avg_val_loss)
            history['val_accuracy'].append(accuracy)
            history['val_auc'].append(auc)
            
            scheduler.step(avg_val_loss)
            
            if verbose:
                logger.info(
                    f"Epoch {epoch+1}/{self.epochs} - "
                    f"Train Loss: {avg_train_loss:.4f}, "
                    f"Val Loss: {avg_val_loss:.4f}, "
                    f"Val Acc: {accuracy:.4f}, "
                    f"Val AUC: {auc:.4f}"
                )
            
            # Early stopping
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                best_model_state = self.model.state_dict().copy()
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break
        
        # Restore best model
        if best_model_state:
            self.model.load_state_dict(best_model_state)
        
        self.is_fitted = True
        return history
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict churn probabilities."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        cat_data = self._encode_categorical(X, fit=False)
        num_data = self._normalize_numerical(X, fit=False)
        
        dataset = TabularDataset(cat_data, num_data)
        loader = DataLoader(dataset, batch_size=self.batch_size)
        
        self.model.eval()
        all_probs = []
        
        with torch.no_grad():
            for cat, num in loader:
                cat = cat.to(self.device)
                num = num.to(self.device)
                
                logits = self.model(cat, num)
                probs = torch.sigmoid(logits)
                all_probs.extend(probs.cpu().numpy().flatten())
        
        probs = np.array(all_probs)
        return np.column_stack([1 - probs, probs])
    
    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Predict churn (0 or 1)."""
        proba = self.predict_proba(X)[:, 1]
        return (proba >= threshold).astype(int)
    
    def save(self, path: str):
        """Save model to file."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        state = {
            'model_state': self.model.state_dict() if self.model else None,
            'categorical_features': self.categorical_features,
            'numerical_features': self.numerical_features,
            'category_encoders': self.category_encoders,
            'numerical_stats': self.numerical_stats,
            'num_categories': self.num_categories,
            'config': {
                'embed_dim': self.embed_dim,
                'num_heads': self.num_heads,
                'num_layers': self.num_layers,
                'ff_dim': self.ff_dim,
                'dropout': self.dropout
            },
            'is_fitted': self.is_fitted
        }
        
        joblib.dump(state, path)
        logger.info(f"TabTransformer saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'TabTransformer':
        """Load model from file."""
        state = joblib.load(path)
        
        model = cls(
            categorical_features=state['categorical_features'],
            numerical_features=state['numerical_features'],
            **state['config']
        )
        
        model.category_encoders = state['category_encoders']
        model.numerical_stats = state['numerical_stats']
        model.num_categories = state['num_categories']
        model.is_fitted = state['is_fitted']
        
        if state['model_state']:
            model.model = TabTransformerModel(
                num_categories=model.num_categories,
                num_numerical=len(model.numerical_features),
                **state['config']
            ).to(model.device)
            model.model.load_state_dict(state['model_state'])
        
        logger.info(f"TabTransformer loaded from {path}")
        return model
