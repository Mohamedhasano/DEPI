"""
Deep Learning Model for Churn Prediction
=========================================
PyTorch neural network for customer churn prediction.

Features:
- Multi-layer perceptron with dropout regularization
- Early stopping and learning rate scheduling
- GPU acceleration support
- Model checkpointing
"""

import os
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple, List
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score
)


class ChurnNet(nn.Module):
    """
    Neural network architecture for churn prediction.
    
    Architecture:
        Input -> Dense(128) -> ReLU -> Dropout -> 
        Dense(64) -> ReLU -> Dropout ->
        Dense(32) -> ReLU -> Dropout ->
        Dense(1) -> Sigmoid
    """
    
    def __init__(self, input_dim: int, dropout_rate: float = 0.3):
        """
        Initialize the neural network.
        
        Args:
            input_dim: Number of input features
            dropout_rate: Dropout probability for regularization
        """
        super(ChurnNet, self).__init__()
        
        self.network = nn.Sequential(
            # First hidden layer
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            
            # Second hidden layer
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            
            # Third hidden layer
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            
            # Output layer
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights using Xavier initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        return self.network(x)


class EarlyStopping:
    """
    Early stopping to prevent overfitting.
    
    Monitors validation loss and stops training when it stops improving.
    """
    
    def __init__(self, patience: int = 10, min_delta: float = 0.001, 
                 restore_best_weights: bool = True):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
            restore_best_weights: Whether to restore best model weights
        """
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.counter = 0
        self.best_loss = None
        self.best_weights = None
        self.early_stop = False
    
    def __call__(self, val_loss: float, model: nn.Module) -> bool:
        """
        Check if training should stop.
        
        Args:
            val_loss: Current validation loss
            model: Neural network model
            
        Returns:
            True if training should stop
        """
        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_weights = model.state_dict().copy()
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_weights = model.state_dict().copy()
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                if self.restore_best_weights:
                    model.load_state_dict(self.best_weights)
        
        return self.early_stop


class DeepLearningTrainer:
    """
    Trainer class for deep learning churn prediction model.
    
    Features:
        - Automatic GPU detection
        - Learning rate scheduling
        - Early stopping
        - Model checkpointing
        - Training history logging
    """
    
    def __init__(self, model_dir: Optional[str] = None):
        """
        Initialize the trainer.
        
        Args:
            model_dir: Directory to save models
        """
        if model_dir is None:
            self.model_dir = os.path.join(
                os.path.dirname(__file__), '..', '..', 'data', 'processed'
            )
        else:
            self.model_dir = model_dir
        
        os.makedirs(self.model_dir, exist_ok=True)
        
        # Device configuration
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        self.model: Optional[ChurnNet] = None
        self.scaler: Optional[StandardScaler] = None
        self.feature_names: List[str] = []
        self.training_history: Dict[str, List[float]] = {
            'train_loss': [], 'val_loss': [], 
            'train_acc': [], 'val_acc': []
        }
        self.training_metrics: Dict[str, float] = {}
    
    def _prepare_data(self, X: pd.DataFrame, y: pd.Series,
                      batch_size: int = 32, 
                      validation_split: float = 0.2) -> Tuple[DataLoader, DataLoader]:
        """
        Prepare data for training.
        
        Args:
            X: Feature matrix
            y: Target vector
            batch_size: Training batch size
            validation_split: Fraction of data for validation
            
        Returns:
            Train and validation data loaders
        """
        # Scale features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # Split into train/validation
        n_samples = len(X)
        n_val = int(n_samples * validation_split)
        indices = np.random.permutation(n_samples)
        
        train_idx = indices[n_val:]
        val_idx = indices[:n_val]
        
        X_train = X_scaled[train_idx]
        y_train = y.values[train_idx]
        X_val = X_scaled[val_idx]
        y_val = y.values[val_idx]
        
        # Convert to tensors
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1)
        X_val_tensor = torch.FloatTensor(X_val)
        y_val_tensor = torch.FloatTensor(y_val).unsqueeze(1)
        
        # Create data loaders
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        return train_loader, val_loader
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
              epochs: int = 100, batch_size: int = 32,
              learning_rate: float = 0.001, dropout_rate: float = 0.3,
              patience: int = 15, validation_split: float = 0.2) -> ChurnNet:
        """
        Train the deep learning model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            epochs: Maximum number of epochs
            batch_size: Training batch size
            learning_rate: Initial learning rate
            dropout_rate: Dropout probability
            patience: Early stopping patience
            validation_split: Validation data fraction
            
        Returns:
            Trained model
        """
        print("=" * 60)
        print("DEEP LEARNING MODEL TRAINING")
        print("=" * 60)
        
        self.feature_names = X_train.columns.tolist()
        input_dim = X_train.shape[1]
        
        print(f"\nInput features: {input_dim}")
        print(f"Training samples: {len(X_train)}")
        print(f"Epochs: {epochs}, Batch size: {batch_size}")
        print(f"Learning rate: {learning_rate}, Dropout: {dropout_rate}")
        
        # Prepare data
        train_loader, val_loader = self._prepare_data(
            X_train, y_train, batch_size, validation_split
        )
        
        # Initialize model
        self.model = ChurnNet(input_dim, dropout_rate).to(self.device)
        
        # Loss and optimizer
        criterion = nn.BCELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, 
                               weight_decay=1e-5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )
        
        # Early stopping
        early_stopping = EarlyStopping(patience=patience)
        
        # Training loop
        print("\nTraining started...")
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item() * batch_X.size(0)
                predicted = (outputs >= 0.5).float()
                train_correct += (predicted == batch_y).sum().item()
                train_total += batch_y.size(0)
            
            train_loss /= train_total
            train_acc = train_correct / train_total
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X = batch_X.to(self.device)
                    batch_y = batch_y.to(self.device)
                    
                    outputs = self.model(batch_X)
                    loss = criterion(outputs, batch_y)
                    
                    val_loss += loss.item() * batch_X.size(0)
                    predicted = (outputs >= 0.5).float()
                    val_correct += (predicted == batch_y).sum().item()
                    val_total += batch_y.size(0)
            
            val_loss /= val_total
            val_acc = val_correct / val_total
            
            # Record history
            self.training_history['train_loss'].append(train_loss)
            self.training_history['val_loss'].append(val_loss)
            self.training_history['train_acc'].append(train_acc)
            self.training_history['val_acc'].append(val_acc)
            
            # Learning rate scheduling
            scheduler.step(val_loss)
            
            # Print progress every 10 epochs
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch [{epoch+1}/{epochs}] "
                      f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
                      f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            
            # Early stopping check
            if early_stopping(val_loss, self.model):
                print(f"\nEarly stopping triggered at epoch {epoch+1}")
                break
        
        # Calculate final metrics
        self._calculate_training_metrics(X_train, y_train)
        
        return self.model
    
    def _calculate_training_metrics(self, X: pd.DataFrame, 
                                    y: pd.Series) -> Dict[str, float]:
        """Calculate training metrics on full training set."""
        y_pred, y_proba = self._predict_internal(X)
        
        self.training_metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred, zero_division=0),
            'recall': recall_score(y, y_pred, zero_division=0),
            'f1': f1_score(y, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y, y_proba) if len(np.unique(y)) > 1 else 0.5
        }
        
        print("\nTraining Metrics (Deep Learning):")
        for metric, value in self.training_metrics.items():
            print(f"  {metric}: {value:.4f}")
        
        return self.training_metrics
    
    def _predict_internal(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Internal prediction method."""
        self.model.eval()
        X_scaled = self.scaler.transform(X)
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        
        with torch.no_grad():
            y_proba = self.model(X_tensor).cpu().numpy().flatten()
        
        y_pred = (y_proba >= 0.5).astype(int)
        return y_pred, y_proba
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predicted labels
        """
        y_pred, _ = self._predict_internal(X)
        return y_pred
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Get prediction probabilities.
        
        Args:
            X: Feature matrix
            
        Returns:
            Prediction probabilities
        """
        _, y_proba = self._predict_internal(X)
        return y_proba
    
    def save_model(self, filename: str = 'deep_learning_model.pt') -> str:
        """
        Save the trained model.
        
        Args:
            filename: Output filename
            
        Returns:
            Path to saved model
        """
        if self.model is None:
            raise ValueError("No model to save")
        
        filepath = os.path.join(self.model_dir, filename)
        
        model_data = {
            'model_state_dict': self.model.state_dict(),
            'input_dim': self.model.network[0].in_features,
            'scaler_mean': self.scaler.mean_.tolist(),
            'scaler_scale': self.scaler.scale_.tolist(),
            'feature_names': self.feature_names,
            'training_metrics': self.training_metrics,
            'training_history': self.training_history,
            'saved_at': datetime.now().isoformat()
        }
        
        torch.save(model_data, filepath)
        print(f"\nDeep learning model saved to {filepath}")
        
        # Save metadata
        metadata_path = os.path.join(self.model_dir, 'deep_learning_metadata.json')
        metadata = {
            'feature_names': self.feature_names,
            'training_metrics': self.training_metrics,
            'model_type': 'PyTorch_MLP',
            'saved_at': datetime.now().isoformat()
        }
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        return filepath
    
    @classmethod
    def load_model(cls, filepath: str) -> 'DeepLearningTrainer':
        """
        Load a trained model.
        
        Args:
            filepath: Path to saved model
            
        Returns:
            DeepLearningTrainer with loaded model
        """
        instance = cls()
        model_data = torch.load(filepath, map_location=instance.device)
        
        # Reconstruct model
        input_dim = model_data['input_dim']
        instance.model = ChurnNet(input_dim).to(instance.device)
        instance.model.load_state_dict(model_data['model_state_dict'])
        instance.model.eval()
        
        # Reconstruct scaler
        instance.scaler = StandardScaler()
        instance.scaler.mean_ = np.array(model_data['scaler_mean'])
        instance.scaler.scale_ = np.array(model_data['scaler_scale'])
        
        instance.feature_names = model_data['feature_names']
        instance.training_metrics = model_data.get('training_metrics', {})
        instance.training_history = model_data.get('training_history', {})
        
        return instance


def main():
    """Main entry point for deep learning model training."""
    print("=" * 60)
    print("TELECOM CHURN - DEEP LEARNING TRAINING")
    print("=" * 60)
    
    # Load preprocessed data
    data_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'data')
    processed_dir = os.path.join(data_dir, 'processed')
    train_path = os.path.join(processed_dir, 'train_data.csv')
    
    if not os.path.exists(train_path):
        print("Error: Preprocessed data not found. Run preprocessing first.")
        return
    
    train_df = pd.read_csv(train_path)
    
    # Prepare features
    exclude_cols = ['customer_id', 'churn', 'tenure_group', 'charges_category']
    feature_cols = [col for col in train_df.columns 
                   if col not in exclude_cols 
                   and train_df[col].dtype in ['int64', 'float64', 'int32', 'float32']]
    
    X_train = train_df[feature_cols]
    y_train = train_df['churn']
    
    print(f"\nTraining data shape: {X_train.shape}")
    print(f"Features: {len(feature_cols)}")
    print(f"Churn rate: {y_train.mean():.2%}")
    
    # Train deep learning model
    trainer = DeepLearningTrainer()
    trainer.train(
        X_train, y_train,
        epochs=100,
        batch_size=32,
        learning_rate=0.001,
        dropout_rate=0.3,
        patience=15
    )
    
    # Save model
    trainer.save_model()
    
    print("\n" + "=" * 60)
    print("DEEP LEARNING TRAINING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
