#!/usr/bin/env python
"""
api/models/calibration.py
--------------------------
Gold standard calibration system for TorchXRayVision models based on the official
model calibration approach from mlmed/torchxrayvision.

This implements:
1. Operating Point (OP) thresholds for optimal classification
2. Temperature scaling for probability calibration
3. PPV80 thresholds for high precision predictions
4. Official TorchXRayVision op_norm function
"""

import numpy as np
import torch
import torchxrayvision as xrv
from typing import Dict, List, Optional, Union

# Official operating point thresholds for densenet121-res224-all from TorchXRayVision
OFFICIAL_OP_THRESHOLDS = {
    'Atelectasis': 0.07422872,
    'Consolidation': 0.038290843,
    'Infiltration': 0.09814756,
    'Pneumothorax': 0.0098118475,
    'Edema': 0.023601074,
    'Emphysema': 0.0022490358,
    'Fibrosis': 0.010060724,
    'Effusion': 0.103246614,
    'Pneumonia': 0.056810737,
    'Pleural_Thickening': 0.026791653,
    'Cardiomegaly': 0.050318155,
    'Nodule': 0.023985857,
    'Mass': 0.01939503,
    'Hernia': 0.042889766,
    'Lung Lesion': 0.053369623,
    'Fracture': 0.035975814,
    'Lung Opacity': 0.20204692,
    'Enlarged Cardiomediastinum': 0.05015312
}

# PPV80 thresholds (80% positive predictive value) from official calibration
OFFICIAL_PPV80_THRESHOLDS = {
    'Atelectasis': 0.72715247,
    'Consolidation': 0.8885005,
    'Infiltration': 0.92493945,
    'Pneumothorax': 0.6527224,
    'Edema': 0.68707734,
    'Emphysema': 0.46127197,
    'Fibrosis': 0.7272054,
    'Effusion': 0.6127343,
    'Pneumonia': 0.9878492,
    'Pleural_Thickening': 0.61979693,
    'Cardiomegaly': 0.66309816,
    'Nodule': 0.7853459,
    'Mass': 0.930661,
    'Hernia': 0.93645346,
    'Lung Lesion': 0.6788558,
    'Fracture': 0.6547198,
    'Lung Opacity': 0.61614525,
    'Enlarged Cardiomediastinum': 0.8489876
}

class TorchXRayVisionCalibration:
    """
    Gold standard calibration system for TorchXRayVision models.
    
    This class implements the official calibration methods from the TorchXRayVision
    repository, including operating point normalization and threshold-based predictions.
    """
    
    def __init__(self, pathologies: List[str]):
        """
        Initialize calibration with model pathologies.
        
        Args:
            pathologies: List of pathology names from the model
        """
        self.pathologies = pathologies
        self.op_thresholds = self._get_op_thresholds()
        self.ppv80_thresholds = self._get_ppv80_thresholds()
        
    def _get_op_thresholds(self) -> torch.Tensor:
        """Get operating point thresholds as tensor."""
        thresholds = []
        for pathology in self.pathologies:
            if pathology in OFFICIAL_OP_THRESHOLDS:
                thresholds.append(OFFICIAL_OP_THRESHOLDS[pathology])
            else:
                thresholds.append(np.nan)
        return torch.tensor(thresholds, dtype=torch.float32)
    
    def _get_ppv80_thresholds(self) -> torch.Tensor:
        """Get PPV80 thresholds as tensor."""
        thresholds = []
        for pathology in self.pathologies:
            if pathology in OFFICIAL_PPV80_THRESHOLDS:
                thresholds.append(OFFICIAL_PPV80_THRESHOLDS[pathology])
            else:
                thresholds.append(np.nan)
        return torch.tensor(thresholds, dtype=torch.float32)
    
    def apply_op_normalization(self, outputs: torch.Tensor) -> torch.Tensor:
        """
        Apply operating point normalization using the official TorchXRayVision op_norm function.
        
        This rescales model outputs based on optimal operating points to improve calibration.
        
        Args:
            outputs: Raw model outputs (probabilities), shape (batch_size, num_pathologies)
            
        Returns:
            Calibrated outputs, shape (batch_size, num_pathologies)
        """
        # Ensure consistent dtypes to avoid runtime errors
        outputs = outputs.float()  # Ensure float32
        op_thresholds = self.op_thresholds.float()  # Ensure float32
        
        return xrv.models.op_norm(outputs, op_thresholds)
    
    def get_binary_predictions(self, probabilities: torch.Tensor, 
                             threshold_type: str = "op") -> torch.Tensor:
        """
        Get binary predictions using calibrated thresholds.
        
        Args:
            probabilities: Model probabilities, shape (batch_size, num_pathologies)
            threshold_type: "op" for operating point thresholds, "ppv80" for PPV80 thresholds
            
        Returns:
            Binary predictions, shape (batch_size, num_pathologies)
        """
        if threshold_type == "op":
            thresholds = self.op_thresholds
        elif threshold_type == "ppv80":
            thresholds = self.ppv80_thresholds
        else:
            raise ValueError(f"Unknown threshold type: {threshold_type}")
        
        # Expand thresholds to match batch size
        thresholds_expanded = thresholds.unsqueeze(0).expand(probabilities.shape[0], -1)
        
        # Apply thresholds (NaN values remain as 0)
        predictions = (probabilities > thresholds_expanded).float()
        
        # Set NaN threshold predictions to NaN
        nan_mask = torch.isnan(thresholds_expanded)
        predictions[nan_mask] = float('nan')
        
        return predictions
    
    def calibrate_probabilities(self, raw_outputs: torch.Tensor, 
                              apply_op_norm: bool = True) -> Dict[str, torch.Tensor]:
        """
        Apply full calibration pipeline to raw model outputs.
        
        Args:
            raw_outputs: Raw model outputs (logits or probabilities)
            apply_op_norm: Whether to apply operating point normalization
            
        Returns:
            Dictionary containing:
                - 'probabilities': Calibrated probabilities
                - 'op_predictions': Binary predictions using OP thresholds on UNCALIBRATED probabilities
                - 'ppv80_predictions': Binary predictions using PPV80 thresholds on UNCALIBRATED probabilities
        """
        # Ensure probabilities are in [0, 1] range and float32 dtype
        if raw_outputs.min() < 0 or raw_outputs.max() > 1:
            # Assume logits, apply sigmoid
            uncalibrated_probabilities = torch.sigmoid(raw_outputs).float()
        else:
            uncalibrated_probabilities = raw_outputs.float()
        
        # Apply operating point normalization if requested
        if apply_op_norm:
            calibrated_probs = self.apply_op_normalization(uncalibrated_probabilities)
        else:
            calibrated_probs = uncalibrated_probabilities
        
        # IMPORTANT: Apply thresholds to UNCALIBRATED probabilities (as per official TXRV methodology)
        # This is because OP thresholds were computed on uncalibrated model outputs
        op_predictions = self.get_binary_predictions(uncalibrated_probabilities, "op")
        ppv80_predictions = self.get_binary_predictions(uncalibrated_probabilities, "ppv80")
        
        return {
            'probabilities': calibrated_probs,
            'op_predictions': op_predictions,
            'ppv80_predictions': ppv80_predictions
        }

def create_calibration_for_model(model: torch.nn.Module) -> TorchXRayVisionCalibration:
    """
    Create calibration instance for a TorchXRayVision model.
    
    Args:
        model: TorchXRayVision model with pathologies attribute
        
    Returns:
        Calibration instance
    """
    return TorchXRayVisionCalibration(model.pathologies)

# Temperature scaling implementation for additional calibration
class TemperatureScaling:
    """
    Temperature scaling for probability calibration.
    
    This is an additional calibration method that can be applied after
    operating point normalization for further improvement.
    """
    
    def __init__(self, temperature: float = 1.0):
        """
        Initialize temperature scaling.
        
        Args:
            temperature: Temperature parameter (> 0). 
                        T > 1 makes probabilities more uniform (less confident)
                        T < 1 makes probabilities more extreme (more confident)
        """
        self.temperature = temperature
    
    def calibrate(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Apply temperature scaling to logits.
        
        Args:
            logits: Model logits (before sigmoid)
            
        Returns:
            Temperature-scaled probabilities
        """
        scaled_logits = logits / self.temperature
        return torch.sigmoid(scaled_logits)
    
    def fit_temperature(self, logits: torch.Tensor, targets: torch.Tensor, 
                       max_iter: int = 50) -> float:
        """
        Find optimal temperature using validation data.
        
        Args:
            logits: Model logits on validation data
            targets: True labels
            max_iter: Maximum optimization iterations
            
        Returns:
            Optimal temperature value
        """
        # Simple grid search for temperature
        best_temp = 1.0
        best_loss = float('inf')
        
        for temp in np.logspace(-1, 1, 50):  # Temperature range [0.1, 10]
            scaled_probs = torch.sigmoid(logits / temp)
            # Use cross-entropy loss as calibration metric
            loss = torch.nn.functional.binary_cross_entropy(scaled_probs, targets)
            
            if loss < best_loss:
                best_loss = loss
                best_temp = temp
        
        self.temperature = best_temp
        return best_temp
