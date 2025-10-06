# ================================================================================
# BRAIN TUMOR MRI CLASSIFICATION - COMPLETE IMPLEMENTATION WITH OPTIMIZED MODELS
# ================================================================================

# Import all required libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

# Scikit-learn imports
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder, LabelBinarizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                             accuracy_score, precision_score, recall_score, f1_score,
                             roc_curve, auc, roc_auc_score)
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.multiclass import OneVsRestClassifier

# Image processing imports
from skimage import feature, measure, morphology, io, filters
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.filters import threshold_otsu
from skimage.transform import resize
from skimage.color import rgb2gray
from scipy import ndimage

print("✓ All libraries imported successfully!")

# ================================================================================
# STEP 1: DATASET DOWNLOAD USING KAGGLEHUB
# ================================================================================

def download_dataset():
    """Download the brain tumor dataset using kagglehub"""
    try:
        import kagglehub
        
        print("Downloading brain tumor MRI dataset...")
        path = kagglehub.dataset_download("masoudnickparvar/brain-tumor-mri-dataset")
        print(f"✓ Dataset downloaded to: {path}")
        return path
    except ImportError:
        print("❌ Please install kagglehub first: pip install kagglehub")
        return None
    except Exception as e:
        print(f"❌ Error downloading dataset: {e}")
        return None

# ================================================================================
# STEP 2: FEATURE EXTRACTION FUNCTIONS
# ================================================================================

def extract_glcm_features(image):
    """Extract GLCM (Gray Level Co-occurrence Matrix) texture features"""
    if len(image.shape) == 3:
        gray = rgb2gray(image)
    else:
        gray = image
    
    gray = (gray * 255).astype(np.uint8)
    gray = (gray // 32) * 32
    
    try:
        distances = [1]
        angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
        glcm = graycomatrix(gray, distances, angles, levels=256, symmetric=True, normed=True)
        
        contrast = graycoprops(glcm, 'contrast')[0, 0]
        dissimilarity = graycoprops(glcm, 'dissimilarity')[0, 0]
        homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
        energy = graycoprops(glcm, 'energy')[0, 0]
        correlation = graycoprops(glcm, 'correlation')[0, 0]
        
        return [contrast, dissimilarity, homogeneity, energy, correlation]
    except:
        return [0.5, 0.5, 0.5, 0.5, 0.5]

def extract_lbp_features(image, radius=3, n_points=24):
    """Extract Local Binary Pattern (LBP) features"""
    if len(image.shape) == 3:
        gray = rgb2gray(image)
    else:
        gray = image
    
    gray = (gray * 255).astype(np.uint8)
    
    try:
        lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
        hist, _ = np.histogram(lbp.ravel(), bins=n_points + 2, range=(0, n_points + 2))
        hist = hist.astype(float)
        hist /= (hist.sum() + 1e-7)
        return hist[:10].tolist()
    except:
        return [0.1] * 10

def extract_shape_features(image):
    """Extract shape-based features"""
    if len(image.shape) == 3:
        gray = rgb2gray(image)
    else:
        gray = image
    
    try:
        thresh = threshold_otsu(gray)
        binary = gray > thresh
        area = np.sum(binary)
        total_pixels = binary.shape[0] * binary.shape[1]
        aspect_ratio = binary.shape[0] / binary.shape[1]
        compactness = area / total_pixels
        return [area, aspect_ratio, compactness]
    except:
        return [1000, 1.0, 0.5]

def extract_fractal_features(image):
    """Extract fractal dimension using box-counting method"""
    if len(image.shape) == 3:
        gray = rgb2gray(image)
    else:
        gray = image
    
    try:
        thresh = threshold_otsu(gray)
        binary = (gray > thresh).astype(int)
        scales = [2, 4, 8, 16, 32]
        counts = []
        for scale in scales:
            h, w = binary.shape
            new_h, new_w = h // scale, w // scale
            if new_h > 0 and new_w > 0:
                downsampled = binary[:new_h*scale, :new_w*scale].reshape(new_h, scale, new_w, scale)
                downsampled = np.sum(downsampled, axis=(1, 3)) > 0
                counts.append(np.sum(downsampled))
            else:
                counts.append(1)
        
        counts = np.array(counts)
        scales = np.array(scales[:len(counts)])
        valid_idx = (counts > 0) & (scales > 0)
        if np.sum(valid_idx) > 1:
            coeffs = np.polyfit(np.log(scales[valid_idx]), np.log(counts[valid_idx]), 1)
            fractal_dim = -coeffs[0]
        else:
            fractal_dim = 1.5
        return [fractal_dim]
    except:
        return [1.5]

def extract_all_features(image):
    """Extract all features from an image"""
    try:
        features = []
        glcm_feat = extract_glcm_features(image)
        features.extend(glcm_feat)
        lbp_feat = extract_lbp_features(image)
        features.extend(lbp_feat)
        shape_feat = extract_shape_features(image)
        features.extend(shape_feat)
        fractal_feat = extract_fractal_features(image)
        features.extend(fractal_feat)
        return features
    except Exception as e:
        print(f"Error extracting features: {e}")
        return [0.5] * 5 + [0.1] * 10 + [1000, 1.0, 0.5] + [1.5]

# ================================================================================
# STEP 3: DATA LOADING AND PREPROCESSING
# ================================================================================

def load_and_preprocess_dataset(dataset_path):
    """Load and preprocess the brain tumor dataset"""
    print("Loading brain tumor MRI dataset...")
    
    class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']
    images = []
    labels = []
    file_paths = []
    
    if not os.path.exists(dataset_path):
        print(f"❌ Dataset path not found: {dataset_path}")
        return None, None, None, None
    
    possible_paths = [
        dataset_path,
        os.path.join(dataset_path, 'Training'),
        os.path.join(dataset_path, 'train'),
        os.path.join(dataset_path, 'data')
    ]
    
    dataset_root = None
    for path in possible_paths:
        if os.path.exists(path) and any(os.path.exists(os.path.join(path, cls)) for cls in class_names):
            dataset_root = path
            break
    
    if dataset_root is None:
        print(f"❌ Could not find dataset structure in {dataset_path}")
        print("Looking for folders:", class_names)
        return None, None, None, None
    
    print(f"✓ Found dataset at: {dataset_root}")
    
    for class_idx, class_name in enumerate(class_names):
        class_path = os.path.join(dataset_root, class_name)
        if not os.path.exists(class_path):
            print(f"⚠️ Class folder not found: {class_path}")
            continue
        
        print(f"Loading {class_name} images...")
        class_count = 0
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        image_files = [f for f in os.listdir(class_path) if any(f.lower().endswith(ext) for ext in image_extensions)]
        
        for filename in image_files:
            try:
                img_path = os.path.join(class_path, filename)
                image = Image.open(img_path).convert('RGB')
                image_array = np.array(image)
                image_resized = resize(image_array, (224, 224), anti_aliasing=True)
                
                images.append(image_resized)
                labels.append(class_idx)
                file_paths.append(img_path)
                class_count += 1
            except Exception as e:
                print(f"⚠️ Error loading {img_path}: {e}")
                continue
        print(f"✓ Loaded {class_count} {class_name} images")
    
    print(f"\n✓ Total images loaded: {len(images)}")
    print(f"Class distribution:")
    class_counts = pd.Series(labels).value_counts().sort_index()
    for i, count in class_counts.items():
        print(f"  {class_names[i]}: {count} images")

    return np.array(images), np.array(labels), class_names, file_paths

def extract_features_from_dataset(images, labels):
    """Extract features from all images in the dataset"""
    print("\nExtracting features from all images...")
    all_features = []
    valid_labels = []
    total_images = len(images)
    
    for i, image in enumerate(images):
        if i % 50 == 0 or i == total_images - 1:
            print(f"Progress: {i+1}/{total_images} images processed")
        
        features = extract_all_features(image)
        
        if len(features) == 19:
            all_features.append(features)
            valid_labels.append(labels[i])
        else:
            print(f"⚠️ Incorrect feature count for image {i}: {len(features)} (expected 19)")
    
    features_array = np.array(all_features)
    labels_array = np.array(valid_labels)
    
    print(f"✓ Feature extraction completed!")
    print(f"Features shape: {features_array.shape}")
    print(f"Labels shape: {labels_array.shape}")
    
    return features_array, labels_array

# ================================================================================
# STEP 4: MODEL TRAINING AND EVALUATION
# ================================================================================

def tune_model_hyperparameters(model_name, model, X_train, y_train):
    """Performs GridSearchCV to find the best hyperparameters for a model."""
    print(f"--- Hyperparameter Tuning for {model_name} ---")
    if model_name == 'Random Forest':
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [5, 10, 15],
            'min_samples_leaf': [1, 2, 4]
        }
    elif model_name == 'SVM':
        param_grid = {
            'C': [0.1, 1, 10],
            'gamma': ['scale', 'auto', 0.1]
        }
    elif model_name == 'Neural Network':
        param_grid = {
            'hidden_layer_sizes': [(100,), (100, 50), (150, 100)],
            'activation': ['relu', 'tanh'],
            'alpha': [0.0001, 0.001, 0.01]
        }
    else:
        # No tuning for other models for demonstration purposes
        print("Skipping hyperparameter tuning for this model.")
        return model
    
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    print(f"✓ Best parameters for {model_name}: {grid_search.best_params_}")
    return grid_search.best_estimator_

def train_and_evaluate_models(X, y, class_names):
    """Train and evaluate multiple ML models"""
    print("\n" + "="*60)
    print("MODEL TRAINING AND EVALUATION")
    print("="*60)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    selector = SelectKBest(score_func=f_classif, k=15)
    X_train_selected = selector.fit_transform(X_train_scaled, y_train)
    X_test_selected = selector.transform(X_test_scaled)
    
    print("✓ Data preprocessing completed")
    
    models = {
        'Random Forest': RandomForestClassifier(random_state=42, class_weight='balanced', n_jobs=-1),
        'SVM': SVC(random_state=42, class_weight='balanced', probability=True),
        'Neural Network': MLPClassifier(max_iter=1000, random_state=42, early_stopping=True, validation_fraction=0.1),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=10, random_state=42, class_weight='balanced')
    }
    
    results = {}
    all_labels = list(range(len(class_names)))
    
    for model_name, model in models.items():
        print(f"\n--- Training {model_name} ---")
        
        # Hyperparameter tuning for selected models
        if model_name in ['Random Forest', 'SVM', 'Neural Network']:
            tuned_model = tune_model_hyperparameters(model_name, model, X_train_selected, y_train)
            final_model = tuned_model
        else:
            final_model = model
            final_model.fit(X_train_selected, y_train)
        
        y_pred = final_model.predict(X_test_selected)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        cv_scores = cross_val_score(
            final_model, X_train_selected, y_train, 
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42), 
            scoring='accuracy'
        )
        
        y_score = None
        try:
            if hasattr(final_model, "predict_proba"):
                y_score = final_model.predict_proba(X_test_selected)
            elif hasattr(final_model, "decision_function"):
                y_score = final_model.decision_function(X_test_selected)
            else:
                print(f"⚠️ {model_name} does not support probability scores.")
        except Exception as e:
            print(f"Error getting probability scores for {model_name}: {e}")

        results[model_name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'cv_scores': cv_scores,
            'predictions': y_pred,
            'probabilities': y_score,
            'model': final_model
        }
        
        print(f"Test Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        print(f"CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        print(f"\nClassification Report for {model_name}:")
        print(classification_report(y_test, y_pred, labels=all_labels, target_names=class_names, zero_division=0))
        
        cm = confusion_matrix(y_test, y_pred, labels=all_labels)
        print(f"\nConfusion Matrix for {model_name}:")
        print("Predicted ->")
        header = "Actual".ljust(12)
        for name in class_names:
            header += name[:8].ljust(10)
        print(header)
        print("-" * len(header))
        
        for i, actual_class in enumerate(class_names):
            row = actual_class[:10].ljust(12)
            for j in range(len(class_names)):
                row += str(cm[i, j]).ljust(10)
            print(row)
    
    return results, X_test, y_test, scaler, selector, class_names

# ================================================================================
# STEP 5: RESULTS ANALYSIS AND VISUALIZATION
# ================================================================================

def analyze_and_export_results(results, class_names):
    """Analyze results and export to CSV files"""
    print("\n" + "="*60)
    print("RESULTS ANALYSIS AND EXPORT")
    print("="*60)
    
    summary_data = []
    for model_name, result in results.items():
        summary_data.append({
            'Model': model_name,
            'Test_Accuracy': result['accuracy'],
            'Test_Precision': result['precision'],
            'Test_Recall': result['recall'],
            'Test_F1_Score': result['f1_score'],
            'CV_Mean_Accuracy': result['cv_mean'],
            'CV_Std_Accuracy': result['cv_std'],
            'CV_Min_Accuracy': result['cv_scores'].min(),
            'CV_Max_Accuracy': result['cv_scores'].max(),
            'Stability_Rating': "High" if result['cv_std'] < 0.05 else "Medium" if result['cv_std'] < 0.1 else "Low"
        })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv('brain_tumor_model_results.csv', index=False)
    print("✓ Results exported to 'brain_tumor_model_results.csv'")
    
    print("\nMODEL PERFORMANCE SUMMARY:")
    print("="*50)
    print(summary_df.round(4).to_string(index=False))
    
    best_model_idx = summary_df['Test_Accuracy'].idxmax()
    best_model_name = summary_df.loc[best_model_idx, 'Model']
    best_accuracy = summary_df.loc[best_model_idx, 'Test_Accuracy']
    
    print(f"\n🏆 BEST PERFORMING MODEL: {best_model_name}")
    print(f"Best Test Accuracy: {best_accuracy:.4f}")
    
    if 'Random Forest' in results:
        rf_model = results['Random Forest']['model']
        if hasattr(rf_model, 'feature_importances_'):
            print(f"\nTop 10 Most Important Features (Random Forest):")
            importance_scores = rf_model.feature_importances_
            feature_names = (
                ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation'] +
                [f'lbp_{i}' for i in range(10)] +
                ['area', 'aspect_ratio', 'compactness'] +
                ['fractal_dimension']
            )
            
            selected_indices = np.where(selector.get_support())[0] if 'selector' in locals() else range(len(importance_scores))
            
            feature_importance_pairs = []
            for i, importance in enumerate(importance_scores):
                if i < len(selected_indices) and selected_indices[i] < len(feature_names):
                    original_idx = selected_indices[i]
                    feature_importance_pairs.append((feature_names[original_idx], importance))
                else:
                    feature_importance_pairs.append((f'Feature_{i}', importance))
            
            feature_importance_pairs.sort(key=lambda x: x[1], reverse=True)
            
            for i, (feature_name, importance) in enumerate(feature_importance_pairs[:10]):
                print(f"{i+1:2d}. {feature_name:<20}: {importance:.4f}")
    
    return summary_df, best_model_name

def plot_performance_bar_chart(summary_df):
    """Plot a bar chart comparing model performance metrics."""
    print("\nGenerating model performance bar chart...")
    fig, ax = plt.subplots(figsize=(15, 8))
    metrics = ['Test_Accuracy', 'Test_Precision', 'Test_Recall', 'Test_F1_Score']
    model_names = summary_df['Model']
    
    x = np.arange(len(model_names))
    bar_width = 0.15
    
    for i, metric in enumerate(metrics):
        ax.bar(x + i * bar_width, summary_df[metric], bar_width, label=metric.replace('_', ' '))
    
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Comparison')
    ax.set_xticks(x + bar_width * 1.5)
    ax.set_xticklabels(model_names, rotation=45, ha='right')
    ax.legend(loc='lower right')
    ax.set_ylim(0, 1)
    
    for container in ax.containers:
        ax.bar_label(container, fmt='%.2f', label_type='edge', padding=3)

    plt.tight_layout()
    plt.savefig('model_performance_bar_chart.png')
    plt.show()
    print("✓ Bar chart saved as 'model_performance_bar_chart.png'")

def plot_class_distribution_pie_chart(labels, class_names):
    """Plot a pie chart showing the distribution of classes."""
    print("\nGenerating class distribution pie chart...")
    class_counts = pd.Series(labels).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 8))
    
    ax.pie(class_counts, labels=class_names, autopct='%1.1f%%', startangle=90, colors=sns.color_palette("viridis", len(class_names)))
    ax.set_title('Class Distribution in Dataset')
    ax.axis('equal')
    
    plt.tight_layout()
    plt.savefig('class_distribution_pie_chart.png')
    plt.show()
    print("✓ Pie chart saved as 'class_distribution_pie_chart.png'")

def plot_roc_curves(results, y_test, class_names):
    """Plot ROC curves for each model and class."""
    print("\nGenerating ROC curves...")
    
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Chance (AUC = 0.50)')
    
    y_test_binarized = LabelBinarizer().fit_transform(y_test)
    n_classes = len(class_names)
    
    colors = plt.cm.get_cmap('tab10', len(results)).colors
    
    for i, (model_name, result) in enumerate(results.items()):
        y_score = result['probabilities']
        
        if y_score is None:
            continue

        fpr_micro, tpr_micro, _ = roc_curve(y_test_binarized.ravel(), y_score.ravel())
        auc_micro = auc(fpr_micro, tpr_micro)
        ax.plot(
            fpr_micro, tpr_micro,
            label=f'Micro-avg {model_name} (AUC = {auc_micro:.2f})',
            color=colors[i], linestyle=':', linewidth=4
        )
        
        fpr, tpr, roc_auc = dict(), dict(), dict()
        try:
            for j in range(n_classes):
                fpr[j], tpr[j], _ = roc_curve(y_test_binarized[:, j], y_score[:, j])
                roc_auc[j] = auc(fpr[j], tpr[j])
        except ValueError:
            print(f"⚠️ Could not compute ROC for all classes for {model_name}. Skipping macro-average.")
            continue
        
        all_fpr = np.unique(np.concatenate([fpr[j] for j in range(n_classes)]))
        mean_tpr = np.zeros_like(all_fpr)
        for j in range(n_classes):
            mean_tpr += np.interp(all_fpr, fpr[j], tpr[j])
        mean_tpr /= n_classes
        
        fpr["macro"] = all_fpr
        tpr["macro"] = mean_tpr
        roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])
        
        ax.plot(
            fpr["macro"], tpr["macro"],
            label=f'Macro-avg {model_name} (AUC = {roc_auc["macro"]:.2f})',
            color=colors[i], linestyle='--', linewidth=2
        )

    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('Receiver Operating Characteristic (ROC) Curves')
    ax.legend(loc='lower right', fontsize='small')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('roc_curves.png')
    plt.show()
    print("✓ ROC curves saved as 'roc_curves.png'")

# ================================================================================
# MAIN EXECUTION FUNCTION
# ================================================================================

def main():
    """Main execution function"""
    print("BRAIN TUMOR MRI CLASSIFICATION - STARTING EXECUTION")
    print("="*60)
    
    # Step 1: Download dataset
    print("Step 1: Downloading dataset...")
    dataset_path = download_dataset()
    
    if dataset_path is None:
        print("❌ Dataset download failed. Please install kagglehub and try again.")
        print("Command: pip install kagglehub")
        return
    
    # Step 2: Load and preprocess data
    print("\nStep 2: Loading and preprocessing data...")
    images, labels, class_names, file_paths = load_and_preprocess_dataset(dataset_path)
    
    if images is None:
        print("❌ Data loading failed.")
        return
    
    plot_class_distribution_pie_chart(labels, class_names)
    
    # Step 3: Extract features
    print("\nStep 3: Extracting features...")
    X, y = extract_features_from_dataset(images, labels)
    
    if len(X) == 0:
        print("❌ Feature extraction failed.")
        return
    
    # Step 4: Train and evaluate models
    print("\nStep 4: Training and evaluating models...")
    results, X_test, y_test, scaler, selector, class_names = train_and_evaluate_models(X, y, class_names)
    
    # Step 5: Analyze and export results
    print("\nStep 5: Analyzing and exporting results...")
    summary_df, best_model = analyze_and_export_results(results, class_names)
    
    # Step 6: Generate visualizations
    print("\nStep 6: Generating visualizations...")
    plot_performance_bar_chart(summary_df)
    plot_roc_curves(results, y_test, class_names)
    
    print("\n" + "="*60)
    print("✅ BRAIN TUMOR CLASSIFICATION COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("Files generated:")
    print("- brain_tumor_model_results.csv")
    print("- model_performance_bar_chart.png")
    print("- class_distribution_pie_chart.png")
    print("- roc_curves.png")
    print("\nRecommendations:")
    print(f"- Use {best_model} for best performance")
    print("- Consider hyperparameter tuning for further improvement")
    print("- Implement data augmentation for better generalization")
    
    return results, summary_df

# ================================================================================
# ALTERNATIVE DATASET PATH SETUP (if kagglehub doesn't work)
# ================================================================================

def setup_manual_dataset(manual_path):
    """
    Use this function if you manually download the dataset
    
    Args:
        manual_path (str): Path to manually downloaded dataset
    
    Expected structure:
    dataset/
    ├── glioma/
    │   ├── image1.jpg
    │   └── ...
    ├── meningioma/
    │   ├── image1.jpg
    │   └── ...
    ├── notumor/
    │   ├── image1.jpg
    │   └── ...
    └── pituitary/
        ├── image1.jpg
        └── ...
    """
    print(f"Using manual dataset path: {manual_path}")
    
    images, labels, class_names, file_paths = load_and_preprocess_dataset(manual_path)
    
    if images is None:
        return None
    
    plot_class_distribution_pie_chart(labels, class_names)
    
    X, y = extract_features_from_dataset(images, labels)
    
    results, X_test, y_test, scaler, selector, class_names = train_and_evaluate_models(X, y, class_names)
    
    summary_df, best_model = analyze_and_export_results(results, class_names)
    
    plot_performance_bar_chart(summary_df)
    plot_roc_curves(results, y_test, class_names)
    
    return results, summary_df

# ================================================================================
# EXECUTION INSTRUCTIONS
# ================================================================================

if __name__ == "__main__":
    print("\nTo run this script:")
    print("1. Ensure all required libraries are installed")
    print("2. Install kagglehub: pip install kagglehub")
    print("3. Run: python brain_tumor.py")
    print("4. Or call main() function directly")
    
    main()

print("\n✅ Complete brain tumor classification model code ready!")
print("Save this as 'brain_tumor.py' and run it!")