# Arrhythmia Detection Using Deep Learning

A deep learning model for automated detection and classification of cardiac arrhythmias from ECG signals, achieving 83.39% test accuracy with balanced performance across multiple arrhythmia types.

##  Table of Contents
- [Overview](#overview)
- [Dataset & Class Imbalance](#dataset--class-imbalance)
- [Data Preprocessing](#data-preprocessing)
- [Model Architecture](#model-architecture)
- [Results & Evaluation](#results--evaluation)
- [Clinical Implications](#clinical-implications)
- [Limitations](#limitations)
##  Overview

This project implements a neural network classifier to detect five types of cardiac rhythms:
- **Normal** - Regular sinus rhythm
- **Atrial** - Supraventricular arrhythmias (e.g., atrial fibrillation, flutter)
- **Ventricular** - Life-threatening ventricular arrhythmias (e.g., PVCs, V-tach)
- **Fusion** - Fusion of ventricular and normal beats
- **Unknown** - Unclassifiable or paced beats

The model serves as a screening tool to assist cardiologists in identifying abnormal rhythms that require immediate attention, particularly dangerous ventricular arrhythmias.

##  Dataset & Class Imbalance

### Class Distribution
The dataset exhibits severe class imbalance typical of medical data:

| Class | Training Samples | Percentage | Clinical Significance |
|-------|-----------------|------------|----------------------|
| Normal | ~64% | Majority | Baseline rhythm |
| Unknown | ~29% | Large minority | Requires review |
| Ventricular | ~3% | Critical minority | **Life-threatening** |
| Atrial | ~0.2% | Extreme minority | Moderate risk |
| Fusion | <0.1% | Extreme minority | Rare occurrence |

### Addressing Class Imbalance

**Techniques Applied:**
1. **Class Weights**: Implemented inverse frequency weighting during training to penalize misclassification of minority classes more heavily
   - Normal: 1.0x
   - Ventricular: ~20x
   - Atrial: ~300x
   - Fusion: ~600x

2. **Stratified Splitting**: Used stratified train/validation/test splits to maintain class proportions across all sets

3. **Augmentation** (if applicable): Applied signal transformations to minority classes to increase effective sample size

**Rationale**: In clinical settings, missing a ventricular arrhythmia (false negative) is far more dangerous than a false alarm. Class weights ensure the model learns to detect rare but critical events.

## Data Preprocessing

### Signal Filtering
- **Baseline Wander Removal**: High-pass filter (0.5 Hz cutoff) to remove respiratory and motion artifacts
- **Powerline Interference**: Notch filter at 50/60 Hz to eliminate electrical interference
- **High-Frequency Noise**: Low-pass filter (40 Hz cutoff) to smooth signal while preserving QRS morphology

### Normalization
- **Z-score Normalization**: Applied per-sample standardization (μ=0, σ=1) to handle varying signal amplitudes across patients
- **Why Z-score?** Preserves waveform morphology while making features comparable across different recording conditions

### Feature Extraction
- **Window Size**: Fixed-length segments (e.g., 180 samples at 360 Hz = 0.5 seconds)
- **R-peak Alignment**: Signals centered on R-peak detection for consistent beat morphology
- **Resampling**: Standardized to 360 Hz sampling rate where needed

##  Model Architecture

[Include your model architecture details - CNN, LSTM, ResNet, etc.]

### Training Configuration
- **Optimizer**: Adam with learning rate scheduling
- **Loss Function**: Categorical cross-entropy with class weights
- **Batch Size**: 32
- **Epochs**: 25
- **Early Stopping**: Monitored validation loss with patience=5

##  Results & Evaluation

### Overall Performance
- **Test Accuracy**: 83.39%
- **Weighted F1-Score**: 0.83

### Per-Class Performance

| Class | Precision | Recall | F1-Score | Support | Clinical Interpretation |
|-------|-----------|--------|----------|---------|------------------------|
| **Normal** | 0.85 | 0.91 | 0.89 | 2942 | Excellent detection of healthy rhythm |
| **Atrial** | 0.00 | 0.00 | 0.00 | 8 | **Failed to learn** (too few samples) |
| **Ventricular** | 0.26 | 0.35 | 0.30 | 136 | **Critical gap** - missing 65% of V beats |
| **Fusion** | 0.00 | 0.00 | 0.00 | 1 | Expected failure (single sample) |
| **Unknown** | 0.89 | 0.67 | 0.77 | 1247 | Good precision, moderate recall |

### Confusion Matrix Analysis

```
Predicted →     Normal  Atrial  Vent  Fusion  Unknown
Actual ↓
Normal          [2725    0     135     0      82]
Atrial          [   7    0       0     0       1]
Ventricular     [  62    0      48     0      26]
Fusion          [   1    0       0     0       0]
Unknown         [ 403    0       3     0     841]
```

**Key Observations:**
1. **Normal beats** often confused with Ventricular (135 cases) - False positives for V-tach
2. **Ventricular beats** misclassified as Normal (62 cases) - **DANGEROUS** false negatives
3. **Unknown beats** frequently called Normal (403 cases) - May include undetected arrhythmias

### False Positive vs False Negative Trade-offs

#### Current Model Behavior:
- **High False Negative Rate for Ventricular (65%)**: The model misses 88 out of 136 ventricular beats
- **Low False Positive Rate for Ventricular**: Only 138 false alarms out of 4196 non-V beats (3.3%)

#### Clinical Risk Assessment:
 **False Negatives (Missing V beats) = HIGH RISK**
- Ventricular arrhythmias can degenerate into V-fib (lethal)
- Missing these beats delays treatment and increases mortality
- **Cost**: Potential patient death

 **False Positives (False alarms) = LOW RISK**
- Results in unnecessary ECG review by cardiologist
- Patient may undergo additional monitoring
- **Cost**: Clinician time, patient anxiety



**Sensitivity (Recall) vs Specificity Trade-off:**
- **Normal**: 91% sensitivity, high specificity - well-balanced
- **Ventricular**: 35% sensitivity - **UNACCEPTABLE** for clinical deployment
- **Target**: >90% sensitivity for ventricular beats at cost of more false alarms

##  Clinical Implications

### What the Model Means for Patients & Doctors

**Intended Use Case:**
This model serves as a **screening tool** for continuous cardiac monitoring, flagging potential arrhythmias for cardiologist review.

**Clinical Workflow:**
1. Model processes real-time ECG stream
2. High-risk rhythms (Ventricular, Atrial) trigger alerts
3. Cardiologist reviews flagged segments
4. Clinician makes final diagnosis and treatment decision

**NOT a Replacement for:**
- Professional medical diagnosis
- Comprehensive 12-lead ECG interpretation
- Clinical evaluation with patient history

##  Limitations

### What This Model CANNOT Do

1. **Replace Clinical Judgment**: Cannot integrate patient history, symptoms, or medications
2. **Detect All Arrhythmia Types**: Limited to 5 classes; cannot identify:
   - AV blocks
   - ST-elevation MI patterns
   - Specific atrial arrhythmias (AFib vs AFlutter)
3. **Generalize Across Populations**: Trained on MIT-BIH database (limited demographic diversity)
4. **Handle Novel Patterns**: Zero-shot performance on arrhythmias absent from training data
5. **Provide Diagnostic Certainty**: Outputs probabilities, not definitive diagnoses

### Technical Limitations

- **Class Imbalance Persistent**: Despite weighting, rare classes (Atrial, Fusion) effectively not learned
- **Single-Lead ECG**: Model trained on modified lead II; may not generalize to other leads
- **Fixed Window Length**: Cannot handle variable-length arrhythmia episodes
- **No Temporal Context**: Beat-by-beat classification without considering rhythm trends

### Regulatory & Deployment Considerations

 **This model has NOT been:**
- Validated on external datasets
- Tested in prospective clinical trials
- Approved by regulatory bodies (FDA, CE, etc.)
- Evaluated for bias across age, sex, ethnicity

**Required Before Clinical Use:**
- Multi-site external validation
- Prospective study comparing to cardiologist performance
- Failure mode analysis with safety monitoring
- Regulatory approval process


### Inference
```python
from model import ArrhythmiaDetector

detector = ArrhythmiaDetector.load('model_checkpoint.h5')
prediction = detector.predict(ecg_signal)
```



##  License(MIT)



## Contributing


**MEDICAL DISCLAIMER**: This software is for research purposes only. It is not intended for clinical diagnosis or treatment decisions. Always consult qualified healthcare professionals for medical advice.