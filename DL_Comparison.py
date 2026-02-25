import numpy as np
import os
import torch
import torch.nn as nn
import torch.optim as optim
import time
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from scipy.stats import pearsonr
import warnings

# Import custom deep learning models
from DL_model import CBHFF, Conformer_Transformer, SETE, Swin1D_Transformer

# Suppress warning messages to keep output clean
warnings.filterwarnings('ignore')

# ===================== 1. Basic Configuration (Consistent with original code, added model selection) =====================
ROOT_PATH = r"D:\PyCharm_project\pythonProject"
PROCESS_DATA_SAVE = os.path.join(ROOT_PATH, "ppg_spo2_processed")
MODEL_SAVE_DIR = os.path.join(ROOT_PATH, "ppg_spo2_sota_models")
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)  # Create directory if not exists

# Model selection entry: ['1DCNN' (baseline), 'CNN_LSTM_ATT' (attention), 'PPG_Transformer', 'CNN_Transformer']
MODEL_NAME = "Conformer_Transformer"  # One-click model switching
INPUT_CHANNELS = 2  # IR + Red dual channels
SEQ_LEN = 200  # 200 time steps (1 second)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(
    f"Using device: {DEVICE} | Selected model: {MODEL_NAME} | Input spec: {INPUT_CHANNELS} channels × {SEQ_LEN} time steps")

# ===================== 2. Data Loading (Fully consistent with original code, reusable) =====================
# Load pre-processed k-fold dataset
kfold_data = np.load(os.path.join(PROCESS_DATA_SAVE, "ppg_spo2_kfold_dataset.npz"), allow_pickle=True)
fold_info = kfold_data['fold_info_with_test']
kfold_datasets = kfold_data['kfold_datasets'].item()
X_test, y_test = kfold_data['X_test'], kfold_data['y_test']


# Custom Dataset class for PPG-SpO2 data
class PPGSPO2Dataset(Dataset):
    def __init__(self, ppg_data, spo2_labels):
        """
        Initialize PPG-SpO2 Dataset
        Args:
            ppg_data (np.array): PPG signal data with shape (N, 200, 2)
            spo2_labels (np.array): Corresponding SpO2 labels with shape (N,)
        """
        # Reshape to (N, channels, seq_len) for PyTorch CNN input format
        self.ppg = torch.from_numpy(ppg_data).float().permute(0, 2, 1)
        self.spo2 = torch.from_numpy(spo2_labels).float().unsqueeze(1)  # Reshape to (N, 1)

    def __len__(self):
        """Return total number of samples"""
        return len(self.ppg)

    def __getitem__(self, idx):
        """Get single sample by index"""
        return self.ppg[idx], self.spo2[idx]


# ===================== 3. Evaluation Functions (Fully consistent with original code, reusable) =====================
def evaluate_model(y_true, y_pred):
    """
    Calculate comprehensive regression metrics
    Args:
        y_true (np.array/torch.Tensor): Ground truth values
        y_pred (np.array/torch.Tensor): Predicted values
    Returns:
        dict: MAE, RMSE, R2, PCC metrics (rounded to 4 decimal places)
    """
    # Convert tensor to numpy array if needed
    if torch.is_tensor(y_true):
        y_true = y_true.cpu().numpy().flatten()
    if torch.is_tensor(y_pred):
        y_pred = y_pred.cpu().numpy().flatten()

    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    # Calculate R2 score (avoid division by zero with 1e-8)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / (ss_tot + 1e-8))
    # Calculate Pearson Correlation Coefficient (PCC)
    pcc, _ = pearsonr(y_true, y_pred)

    return {
        'MAE': round(mae, 4),
        'RMSE': round(rmse, 4),
        'R2': round(r2, 4),
        'PCC': round(pcc, 4)
    }


def evaluate_by_spo2_interval(y_true, y_pred):
    """
    Evaluate metrics by SpO2 clinical intervals (for stratified analysis)
    Args:
        y_true (np.array/torch.Tensor): Ground truth values
        y_pred (np.array/torch.Tensor): Predicted values
    Returns:
        dict: Metrics for different SpO2 intervals
    """
    if torch.is_tensor(y_true):
        y_true = y_true.cpu().numpy().flatten()
    if torch.is_tensor(y_pred):
        y_pred = y_pred.cpu().numpy().flatten()

    # Define clinical SpO2 intervals
    intervals = {
        'Hypoxemia (70-90)': (y_true >= 70) & (y_true < 90),
        'Sub-normal (90-95)': (y_true >= 90) & (y_true < 95),
        'Normoxia (95-100)': (y_true >= 95) & (y_true <= 100)
    }

    interval_metrics = {}
    for name, mask in intervals.items():
        if np.sum(mask) >= 1:  # Only calculate if there are samples in interval
            interval_metrics[name] = evaluate_model(y_true[mask], y_pred[mask])
        else:
            interval_metrics[name] = {'MAE': 0.0, 'RMSE': 0.0, 'R2': 0.0, 'PCC': 0.0}

    return interval_metrics


# ===================== 4. Model Efficiency Metrics (Core for clinical efficiency comparison) =====================
def count_model_params(model):
    """
    Count trainable parameters of the model (in Millions, 3 decimal places)
    Args:
        model (torch.nn.Module): Target model
    Returns:
        float: Number of trainable parameters (M)
    """
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return round(total_params / 1e6, 3)  # Convert to Millions for clinical small model adaptation


def measure_inference_time(model, input_shape, device, repeat=100):
    """
    Measure single-sample inference time (in ms, average value)
    Simulate clinical real-time inference scenario
    Args:
        model (torch.nn.Module): Target model
        input_shape (tuple): Input shape (channels, seq_len)
        device (torch.device): Inference device (CPU/GPU)
        repeat (int): Number of inference repetitions
    Returns:
        float: Average inference time (ms)
    """
    model.eval()
    # Create dummy input for inference (single sample)
    dummy_input = torch.randn(1, *input_shape).to(device)

    # Warm-up (avoid high initial inference time)
    with torch.no_grad():
        for _ in range(10):
            model(dummy_input)

    # Formal measurement
    start_time = time.time()
    with torch.no_grad():
        for _ in range(repeat):
            model(dummy_input)
    avg_time = (time.time() - start_time) / repeat * 1000  # Convert to ms

    return round(avg_time, 3)


def measure_peak_memory(model, input_shape, device):
    """
    Measure peak GPU memory usage during inference (in MB)
    Adapt to clinical edge device memory constraints
    Args:
        model (torch.nn.Module): Target model
        input_shape (tuple): Input shape (channels, seq_len)
        device (torch.device): Inference device (GPU only)
    Returns:
        float: Peak memory usage (MB)
    """
    model.eval()
    torch.cuda.empty_cache()  # Clear GPU cache
    # Create batch input to simulate actual usage
    dummy_input = torch.randn(32, *input_shape).to(device)

    with torch.no_grad():
        model(dummy_input)

    # Calculate peak memory usage
    peak_mem = torch.cuda.max_memory_allocated(device) / 1e6  # Convert to MB
    torch.cuda.empty_cache()  # Clear cache after measurement

    return round(peak_mem, 2)


# ===================== 5. Model Instantiation (One-click switching, unified interface) =====================
def get_model(model_name, in_channels=2, seq_len=200):
    """
    Model factory function for one-click model switching
    Args:
        model_name (str): Name of the model to instantiate
        in_channels (int): Number of input channels (default: 2)
        seq_len (int): Length of input sequence (default: 200)
    Returns:
        torch.nn.Module: Instantiated model
    Raises:
        ValueError: If model name is invalid
    """
    if model_name == "1DCNN":
        return Simple1DCNN(in_channels, seq_len)
    elif model_name == "CBHFF":
        return CBHFF(in_channels, seq_len)
    elif model_name == "Conformer_Transformer":
        return Conformer_Transformer(in_channels, seq_len)
    elif model_name == "SETE":
        return SETE(in_channels, seq_len)
    elif model_name == "Swin1D_Transformer":
        return Swin1D_Transformer(in_channels, seq_len)
    else:
        raise ValueError(f"Invalid model name: {model_name}")


# ===================== 6. 5-Fold Cross Validation Training (Added efficiency metrics) =====================
# Training hyperparameters
BATCH_SIZE = 32
EPOCHS = 100
EARLY_STOPPING_PATIENCE = 100

# Storage for cross-validation metrics
fold_metrics = {
    'overall': [],
    'Hypoxemia (70-90)': [],
    'Sub-normal (90-95)': [],
    'Normoxia (95-100)': []
}
# Storage for model efficiency metrics (newly added)
fold_efficiency = []

# Initialize model and count base parameters
model = get_model(MODEL_NAME, INPUT_CHANNELS, SEQ_LEN).to(DEVICE)
base_params = count_model_params(model)
print(f"Model basic info: Trainable parameters = {base_params} M")

# 5-Fold cross validation loop
for fold_idx in range(1, 6):
    print(f"\n===================== Start Training Fold {fold_idx} =====================")

    # Load fold-specific training/validation data
    X_train, y_train, X_val, y_val = kfold_datasets[fold_idx]
    train_dataset = PPGSPO2Dataset(X_train, y_train)
    val_dataset = PPGSPO2Dataset(X_val, y_val)

    # Create DataLoader
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Re-initialize model for each fold (avoid weight leakage)
    model = get_model(MODEL_NAME, INPUT_CHANNELS, SEQ_LEN).to(DEVICE)
    criterion = nn.MSELoss()  # Regression loss function
    # Optimizer with weight decay (prevent overfitting)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    # Early stopping initialization
    best_val_loss = float('inf')
    early_stopping_counter = 0
    best_val_pred, best_val_true = None, None

    # Training loop
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0

        # Training step with progress bar
        for ppg, spo2 in tqdm(train_loader, desc=f"Fold{fold_idx} Epoch{epoch + 1} Train", leave=False):
            ppg, spo2 = ppg.to(DEVICE), spo2.to(DEVICE)

            # Forward pass
            optimizer.zero_grad()
            pred = model(ppg)
            loss = criterion(pred, spo2)

            # Backward pass and optimization
            loss.backward()
            optimizer.step()

            # Accumulate training loss
            train_loss += loss.item() * ppg.size(0)

        # Calculate average training loss
        train_loss /= len(train_dataset)

        # Validation step
        model.eval()
        val_loss = 0.0
        val_pred_list, val_true_list = [], []

        with torch.no_grad():  # Disable gradient computation for validation
            for ppg, spo2 in val_loader:
                ppg, spo2 = ppg.to(DEVICE), spo2.to(DEVICE)
                pred = model(ppg)

                # Accumulate validation loss
                val_loss += criterion(pred, spo2).item() * ppg.size(0)

                # Collect predictions and ground truth
                val_pred_list.append(pred)
                val_true_list.append(spo2)

        # Concatenate validation results
        val_pred = torch.cat(val_pred_list, dim=0)
        val_true = torch.cat(val_true_list, dim=0)
        # Calculate average validation loss
        val_loss /= len(val_dataset)

        # Early stopping logic
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            early_stopping_counter = 0
            best_val_pred, best_val_true = val_pred, val_true
            # Save best model for current fold
            torch.save(
                model.state_dict(),
                os.path.join(MODEL_SAVE_DIR, f"{MODEL_NAME}_fold{fold_idx}_best_model.pth")
            )
        else:
            early_stopping_counter += 1

        # Early stopping trigger
        if early_stopping_counter >= EARLY_STOPPING_PATIENCE:
            print(f"Fold{fold_idx} Early stopping triggered, Best Val Loss: {best_val_loss:.4f}")
            break

    # -------------------------- Fold-specific Metrics Collection --------------------------
    # Performance metrics
    fold_overall = evaluate_model(best_val_true, best_val_pred)
    fold_interval = evaluate_by_spo2_interval(best_val_true, best_val_pred)

    # Update fold metrics
    fold_metrics['overall'].append(fold_overall)
    for interval in fold_interval.keys():
        fold_metrics[interval].append(fold_interval[interval])

    # Efficiency metrics
    inf_time = measure_inference_time(model, (INPUT_CHANNELS, SEQ_LEN), DEVICE)
    peak_mem = measure_peak_memory(model, (INPUT_CHANNELS, SEQ_LEN), DEVICE) if torch.cuda.is_available() else 0.0

    # Update efficiency metrics
    fold_efficiency.append({
        'fold': fold_idx,
        'params_M': base_params,
        'infer_time_ms': inf_time,
        'peak_mem_MB': peak_mem
    })

    # Print fold results
    print(f"\nFold {fold_idx} - Overall Performance: {fold_overall}")
    for interval, metrics in fold_interval.items():
        print(f"Fold {fold_idx} - {interval}: {metrics}")
    print(
        f"Fold {fold_idx} - Efficiency: Params={base_params}M | Inference Time={inf_time}ms | Peak Memory={peak_mem}MB")

# ===================== 7. 5-Fold CV Results Summary (Performance + Efficiency) =====================
print(f"\n--- 5-Fold CV Statistics ({MODEL_NAME}) - Mean ± Std ---")

# Performance statistics
for metric_type, metrics_list in fold_metrics.items():
    if len(metrics_list) == 0:
        continue

    # Calculate mean and standard deviation for each metric
    mae_mean = round(np.mean([m['MAE'] for m in metrics_list]), 3)
    mae_std = round(np.std([m['MAE'] for m in metrics_list]), 3)
    rmse_mean = round(np.mean([m['RMSE'] for m in metrics_list]), 3)
    rmse_std = round(np.std([m['RMSE'] for m in metrics_list]), 3)
    r2_mean = round(np.mean([m['R2'] for m in metrics_list]), 3)
    r2_std = round(np.std([m['R2'] for m in metrics_list]), 3)
    pcc_mean = round(np.mean([m['PCC'] for m in metrics_list]), 3)
    pcc_std = round(np.std([m['PCC'] for m in metrics_list]), 3)

    # Print statistics
    print(f"{metric_type}:")
    print(f"  MAE: {mae_mean} ± {mae_std} | RMSE: {rmse_mean} ± {rmse_std}")
    print(f"  R2: {r2_mean} ± {r2_std} | PCC: {pcc_mean} ± {pcc_std}")

# Efficiency statistics (critical for clinical use)
eff_params = [e['params_M'] for e in fold_efficiency]
eff_infer = [e['infer_time_ms'] for e in fold_efficiency]
eff_mem = [e['peak_mem_MB'] for e in fold_efficiency if e['peak_mem_MB'] > 0]

print(f"\n--- Clinical Efficiency Statistics ({MODEL_NAME}) - Mean ± Std ---")
print(f"  Trainable Parameters: {np.mean(eff_params):.3f} M (Fixed)")
print(f"  Single-sample Inference Time: {round(np.mean(eff_infer), 3)} ± {round(np.std(eff_infer), 3)} ms")
if len(eff_mem) > 0:
    print(f"  Peak Memory Usage: {round(np.mean(eff_mem), 2)} ± {round(np.std(eff_mem), 2)} MB")
else:
    print(f"  Peak Memory Usage: CPU training, no GPU memory statistics")

# 5-Fold CV summary
cv_mae = round(np.mean([m['MAE'] for m in fold_metrics['overall']]), 3)
cv_rmse = round(np.mean([m['RMSE'] for m in fold_metrics['overall']]), 3)
cv_r2 = round(np.mean([m['R2'] for m in fold_metrics['overall']]), 3)
print(f"\n5-Fold CV Summary ({MODEL_NAME}) - MAE: {cv_mae:.3f}, RMSE: {cv_rmse:.3f}, R2: {cv_r2:.3f}")

# ===================== 8. Independent Test Set Evaluation =====================
# Select best fold (minimum validation MAE)
val_maes = [m['MAE'] for m in fold_metrics['overall']]
best_fold_idx = np.argmin(val_maes) + 1
best_model_path = os.path.join(MODEL_SAVE_DIR, f"{MODEL_NAME}_fold{best_fold_idx}_best_model.pth")

# Load best model for test set evaluation
model = get_model(MODEL_NAME, INPUT_CHANNELS, SEQ_LEN).to(DEVICE)
model.load_state_dict(torch.load(best_model_path))
model.eval()

# Test set prediction
test_dataset = PPGSPO2Dataset(X_test, y_test)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

test_pred_list, test_true_list = [], []
with torch.no_grad():
    for ppg, spo2 in test_loader:
        ppg, spo2 = ppg.to(DEVICE), spo2.to(DEVICE)
        pred = model(ppg)
        test_pred_list.append(pred)
        test_true_list.append(spo2)

# Concatenate test results
test_pred = torch.cat(test_pred_list, dim=0)
test_true = torch.cat(test_true_list, dim=0)

# Calculate test set metrics
test_overall = evaluate_model(test_true, test_pred)
test_interval = evaluate_by_spo2_interval(test_true, test_pred)
test_inf_time = measure_inference_time(model, (INPUT_CHANNELS, SEQ_LEN), DEVICE)
test_peak_mem = measure_peak_memory(model, (INPUT_CHANNELS, SEQ_LEN), DEVICE) if torch.cuda.is_available() else 0.0

# Print test set results
print(f"\n--- Test Set Evaluation ({MODEL_NAME}) ---")
print(f"Test Set Overall Metrics: {test_overall}")
print("Test Set Metrics by SpO2 Interval:")
for interval, metrics in test_interval.items():
    print(f"  {interval}: {metrics}")
print(f"Test Set Efficiency: Inference Time={test_inf_time}ms | Peak Memory={test_peak_mem}MB")
print(
    f"\nExperiment Completed! Best fold for {MODEL_NAME} is Fold {best_fold_idx}, Test Set MAE={test_overall['MAE']:.4f}")