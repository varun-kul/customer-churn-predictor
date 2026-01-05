import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, roc_curve, confusion_matrix,
                             classification_report)
import warnings
warnings.filterwarnings('ignore')

# Deep Learning Libraries
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.layers import (Dense, Dropout, BatchNormalization, 
                                     Conv1D, MaxPooling1D, Flatten, LSTM,
                                     MultiHeadAttention, LayerNormalization,
                                     GlobalAveragePooling1D, Concatenate, Input)

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# ========================
# 1. DATA LOADING & EDA
# ========================

def load_and_explore_data(filepath):
    """Load dataset and perform initial exploration"""
    df = pd.read_csv(filepath)
    
    print("=" * 80)
    print("DATASET OVERVIEW")
    print("=" * 80)
    print(f"Shape: {df.shape}")
    print(f"\nColumn Names:\n{df.columns.tolist()}")
    print(f"\nData Types:\n{df.dtypes}")
    print(f"\nMissing Values:\n{df.isnull().sum()}")
    print(f"\nChurn Distribution:\n{df['Churn'].value_counts()}")
    print(f"\nChurn Rate: {df['Churn'].value_counts(normalize=True)['Yes']:.2%}")
    
    return df

def perform_eda(df):
    """Comprehensive Exploratory Data Analysis"""
    
    # Visualizations
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. Churn distribution
    df['Churn'].value_counts().plot(kind='bar', ax=axes[0,0], color=['green', 'red'])
    axes[0,0].set_title('Churn Distribution', fontsize=14, fontweight='bold')
    axes[0,0].set_xlabel('Churn')
    axes[0,0].set_ylabel('Count')
    
    # 2. Tenure distribution by churn
    df.boxplot(column='tenure', by='Churn', ax=axes[0,1])
    axes[0,1].set_title('Tenure by Churn Status', fontsize=14, fontweight='bold')
    axes[0,1].set_xlabel('Churn')
    axes[0,1].set_ylabel('Tenure (months)')
    
    # 3. Monthly charges distribution
    df.boxplot(column='MonthlyCharges', by='Churn', ax=axes[1,0])
    axes[1,0].set_title('Monthly Charges by Churn', fontsize=14, fontweight='bold')
    axes[1,0].set_xlabel('Churn')
    axes[1,0].set_ylabel('Monthly Charges ($)')
    
    # 4. Contract type vs churn
    pd.crosstab(df['Contract'], df['Churn'], normalize='index').plot(
        kind='bar', stacked=True, ax=axes[1,1], color=['green', 'red']
    )
    axes[1,1].set_title('Churn Rate by Contract Type', fontsize=14, fontweight='bold')
    axes[1,1].set_xlabel('Contract Type')
    axes[1,1].set_ylabel('Proportion')
    axes[1,1].legend(['No Churn', 'Churn'])
    
    plt.tight_layout()
    plt.savefig('eda_visualizations.png', dpi=300, bbox_inches='tight')
    print("\n✓ EDA visualizations saved as 'eda_visualizations.png'")
    plt.close()
    
    # Correlation heatmap
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    plt.figure(figsize=(12, 8))
    sns.heatmap(df[numeric_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0)
    plt.title('Correlation Heatmap', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
    print("✓ Correlation heatmap saved as 'correlation_heatmap.png'")
    plt.close()

# ========================
# 2. DATA PREPROCESSING
# ========================

def preprocess_data(df):
    """Advanced preprocessing pipeline"""
    
    df = df.copy()
    
    # Remove customer ID
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)
    
    # Handle TotalCharges (sometimes stored as string with spaces)
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)
    
    # Encode target variable first
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    
    # Feature Engineering
    print("\n" + "=" * 80)
    print("FEATURE ENGINEERING")
    print("=" * 80)
    
    # 1. Tenure groups (as numeric bins)
    df['tenure_group'] = pd.cut(df['tenure'], bins=[0, 12, 24, 48, 72], 
                                 labels=[0, 1, 2, 3])
    df['tenure_group'] = df['tenure_group'].astype(float)
    
    # 2. Average monthly spending
    df['avg_monthly_charges'] = df['TotalCharges'] / (df['tenure'] + 1)
    
    # 3. Service usage count
    service_cols = ['PhoneService', 'InternetService', 'OnlineSecurity', 
                    'OnlineBackup', 'DeviceProtection', 'TechSupport', 
                    'StreamingTV', 'StreamingMovies']
    df['num_services'] = sum([df[col].apply(lambda x: 1 if x == 'Yes' else 0) 
                              for col in service_cols if col in df.columns])
    
    # 4. Has partner or dependents
    if 'Partner' in df.columns and 'Dependents' in df.columns:
        df['has_family'] = ((df['Partner'] == 'Yes') | (df['Dependents'] == 'Yes')).astype(int)
    
    print(f"✓ Created 4 new features")
    
    # Separate features and target
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    # Encode categorical variables
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns
    label_encoders = {}
    
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le
    
    # Convert all columns to numeric
    X = X.apply(pd.to_numeric, errors='coerce')
    
    # Handle any remaining NaN values
    X = X.fillna(X.median())
    
    print(f"✓ Encoded {len(categorical_cols)} categorical features")
    print(f"✓ Final feature set: {X.shape[1]} features")
    
    return X, y, label_encoders

# ========================
# 3. DEEP LEARNING MODELS
# ========================

def create_dnn_model(input_dim, name="DNN"):
    """Deep Neural Network with advanced regularization"""
    model = models.Sequential(name=name)
    
    # Input layer
    model.add(Dense(256, input_dim=input_dim))
    model.add(BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(Dropout(0.4))
    
    # Hidden layers
    model.add(Dense(128))
    model.add(BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(Dropout(0.3))
    
    model.add(Dense(64))
    model.add(BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(Dropout(0.2))
    
    model.add(Dense(32, activation='relu'))
    model.add(Dropout(0.1))
    
    # Output layer
    model.add(Dense(1, activation='sigmoid'))
    
    return model

def create_cnn_model(input_dim, name="CNN"):
    """1D CNN for feature extraction"""
    model = models.Sequential(name=name)
    
    # Reshape for CNN
    model.add(layers.Reshape((input_dim, 1), input_shape=(input_dim,)))
    
    # Conv blocks
    model.add(Conv1D(64, 3, padding='same'))
    model.add(BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(MaxPooling1D(2))
    model.add(Dropout(0.3))
    
    model.add(Conv1D(128, 3, padding='same'))
    model.add(BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(MaxPooling1D(2))
    model.add(Dropout(0.3))
    
    model.add(Flatten())
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(1, activation='sigmoid'))
    
    return model

def create_lstm_model(input_dim, name="LSTM"):
    """LSTM network for sequential patterns"""
    model = models.Sequential(name=name)
    
    # Reshape for LSTM
    model.add(layers.Reshape((input_dim, 1), input_shape=(input_dim,)))
    
    # LSTM layers
    model.add(LSTM(128, return_sequences=True))
    model.add(Dropout(0.3))
    model.add(LSTM(64))
    model.add(Dropout(0.2))
    
    # Dense layers
    model.add(Dense(32, activation='relu'))
    model.add(Dropout(0.1))
    model.add(Dense(1, activation='sigmoid'))
    
    return model

def create_attention_model(input_dim, name="Attention"):
    """Transformer-based model with multi-head attention"""
    inputs = Input(shape=(input_dim,))
    
    # Reshape and project
    x = layers.Reshape((input_dim, 1))(inputs)
    x = Dense(64)(x)
    
    # Multi-head attention
    attention_output = MultiHeadAttention(num_heads=4, key_dim=16)(x, x)
    x = LayerNormalization()(attention_output + x)
    x = Dropout(0.2)(x)
    
    # Feed-forward network
    ff = Dense(128, activation='relu')(x)
    ff = Dropout(0.2)(ff)
    ff = Dense(64)(ff)
    x = LayerNormalization()(ff + x)
    
    # Global pooling and output
    x = GlobalAveragePooling1D()(x)
    x = Dense(32, activation='relu')(x)
    x = Dropout(0.1)(x)
    outputs = Dense(1, activation='sigmoid')(x)
    
    model = models.Model(inputs=inputs, outputs=outputs, name=name)
    return model

def create_ensemble_model(input_dim, name="Ensemble"):
    """Ensemble of multiple architectures"""
    inputs = Input(shape=(input_dim,))
    
    # Branch 1: Dense
    dense_branch = Dense(128, activation='relu')(inputs)
    dense_branch = Dropout(0.3)(dense_branch)
    dense_branch = Dense(64, activation='relu')(dense_branch)
    
    # Branch 2: CNN
    cnn_branch = layers.Reshape((input_dim, 1))(inputs)
    cnn_branch = Conv1D(64, 3, padding='same', activation='relu')(cnn_branch)
    cnn_branch = MaxPooling1D(2)(cnn_branch)
    cnn_branch = Flatten()(cnn_branch)
    
    # Branch 3: LSTM
    lstm_branch = layers.Reshape((input_dim, 1))(inputs)
    lstm_branch = LSTM(64)(lstm_branch)
    
    # Concatenate all branches
    combined = Concatenate()([dense_branch, cnn_branch, lstm_branch])
    x = Dense(64, activation='relu')(combined)
    x = Dropout(0.2)(x)
    outputs = Dense(1, activation='sigmoid')(x)
    
    model = models.Model(inputs=inputs, outputs=outputs, name=name)
    return model

# ========================
# 4. TRAINING & EVALUATION
# ========================

def train_model(model, X_train, y_train, X_val, y_val, epochs=50):
    """Train model with callbacks"""
    
    # Compile model
    model.compile(
        optimizer=optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )
    
    # Callbacks
    early_stop = callbacks.EarlyStopping(
        monitor='val_loss', patience=10, restore_best_weights=True, verbose=0
    )
    
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7, verbose=0
    )
    
    # Train
    print(f"\n{'='*60}")
    print(f"Training {model.name}")
    print(f"{'='*60}")
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=32,
        callbacks=[early_stop, reduce_lr],
        verbose=0
    )
    
    return history

def evaluate_model(model, X_test, y_test):
    """Comprehensive model evaluation"""
    
    # Predictions
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = (y_pred_proba > 0.5).astype(int)
    
    # Metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_pred_proba)
    }
    
    return metrics, y_pred, y_pred_proba

def plot_training_history(histories, model_names):
    """Plot training curves for all models"""
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss curves
    for history, name in zip(histories, model_names):
        axes[0].plot(history.history['loss'], label=f'{name} - Train', alpha=0.7)
        axes[0].plot(history.history['val_loss'], label=f'{name} - Val', 
                    linestyle='--', alpha=0.7)
    
    axes[0].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend(loc='upper right')
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy curves
    for history, name in zip(histories, model_names):
        axes[1].plot(history.history['accuracy'], label=f'{name} - Train', alpha=0.7)
        axes[1].plot(history.history['val_accuracy'], label=f'{name} - Val', 
                    linestyle='--', alpha=0.7)
    
    axes[1].set_title('Model Accuracy', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend(loc='lower right')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    print("\n✓ Training history saved as 'training_history.png'")
    plt.close()

def plot_roc_curves(models_data, X_test, y_test):
    """Plot ROC curves for all models"""
    
    plt.figure(figsize=(10, 8))
    
    for model, name in models_data:
        y_pred_proba = model.predict(X_test, verbose=0)
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        auc = roc_auc_score(y_test, y_pred_proba)
        plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.3f})', linewidth=2)
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random (AUC = 0.500)')
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves - All Models', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
    print("✓ ROC curves saved as 'roc_curves.png'")
    plt.close()

def create_results_summary(results_df):
    """Create comprehensive results visualization"""
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Metrics comparison - bar chart
    metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
    results_df[metrics_to_plot].plot(kind='bar', ax=axes[0,0], width=0.8)
    axes[0,0].set_title('Performance Metrics Comparison', fontsize=14, fontweight='bold')
    axes[0,0].set_xlabel('Model', fontsize=11)
    axes[0,0].set_ylabel('Score', fontsize=11)
    axes[0,0].legend(title='Metrics', bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[0,0].set_xticklabels(results_df.index, rotation=45, ha='right')
    axes[0,0].grid(axis='y', alpha=0.3)
    axes[0,0].set_ylim([0.5, 1.0])
    
    # 2. Heatmap of metrics
    sns.heatmap(results_df[metrics_to_plot].T, annot=True, fmt='.3f', 
                cmap='RdYlGn', ax=axes[0,1], vmin=0.5, vmax=1.0,
                cbar_kws={'label': 'Score'})
    axes[0,1].set_title('Performance Heatmap', fontsize=14, fontweight='bold')
    axes[0,1].set_xlabel('Model', fontsize=11)
    axes[0,1].set_ylabel('Metric', fontsize=11)
    
    # 3. ROC-AUC comparison
    colors = plt.cm.Set3(np.linspace(0, 1, len(results_df)))
    axes[1,0].barh(results_df.index, results_df['roc_auc'], color=colors)
    axes[1,0].set_title('ROC-AUC Score by Model', fontsize=14, fontweight='bold')
    axes[1,0].set_xlabel('ROC-AUC Score', fontsize=11)
    axes[1,0].set_xlim([0.5, 1.0])
    axes[1,0].grid(axis='x', alpha=0.3)
    for i, v in enumerate(results_df['roc_auc']):
        axes[1,0].text(v + 0.01, i, f'{v:.3f}', va='center', fontweight='bold')
    
    # 4. F1-Score comparison
    axes[1,1].barh(results_df.index, results_df['f1_score'], color=colors)
    axes[1,1].set_title('F1-Score by Model', fontsize=14, fontweight='bold')
    axes[1,1].set_xlabel('F1-Score', fontsize=11)
    axes[1,1].set_xlim([0.5, 1.0])
    axes[1,1].grid(axis='x', alpha=0.3)
    for i, v in enumerate(results_df['f1_score']):
        axes[1,1].text(v + 0.01, i, f'{v:.3f}', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('results_summary.png', dpi=300, bbox_inches='tight')
    print("✓ Results summary saved as 'results_summary.png'")
    plt.close()

# ========================
# 5. MAIN EXECUTION
# ========================

def main(filepath):
    """Main execution pipeline"""
    
    print("\n" + "="*80)
    print("CUSTOMER CHURN PREDICTION - DEEP LEARNING PROJECT")
    print("="*80)
    
    # 1. Load and explore data
    df = load_and_explore_data(filepath)
    perform_eda(df)
    
    # 2. Preprocess data
    X, y, label_encoders = preprocess_data(df)
    
    # 3. Split data
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp
    )
    
    # 4. Scale features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    
    print(f"\n✓ Data split - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # 5. Create models
    input_dim = X_train.shape[1]
    models_list = [
        (create_dnn_model(input_dim, "DNN"), "Deep Neural Network"),
        (create_cnn_model(input_dim, "CNN"), "1D CNN"),
        (create_lstm_model(input_dim, "LSTM"), "LSTM Network"),
        (create_attention_model(input_dim, "Attention"), "Attention Model"),
        (create_ensemble_model(input_dim, "Ensemble"), "Ensemble Model")
    ]
    
    # 6. Train and evaluate models
    results = []
    histories = []
    trained_models = []
    
    for model, name in models_list:
        # Train
        history = train_model(model, X_train, y_train, X_val, y_val, epochs=50)
        histories.append(history)
        
        # Evaluate
        metrics, y_pred, y_pred_proba = evaluate_model(model, X_test, y_test)
        metrics['model'] = name
        results.append(metrics)
        trained_models.append((model, name))
        
        # Print results
        print(f"\n{name} Results:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1_score']:.4f}")
        print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
    
    # 7. Create visualizations
    results_df = pd.DataFrame(results).set_index('model')
    
    plot_training_history(histories, [name for _, name in models_list])
    plot_roc_curves(trained_models, X_test, y_test)
    create_results_summary(results_df)
    
    # 8. Save results
    results_df.to_csv('model_results.csv')
    print("\n✓ Results saved as 'model_results.csv'")
    
    # 9. Best model summary
    print("\n" + "="*80)
    print("BEST MODEL")
    print("="*80)
    best_model_idx = results_df['roc_auc'].idxmax()
    print(f"Best Model: {best_model_idx}")
    print(f"\nPerformance Metrics:")
    print(results_df.loc[best_model_idx])
    
    print("\n" + "="*80)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("="*80)
    print("\nGenerated files:")
    print("  1. eda_visualizations.png - Exploratory data analysis")
    print("  2. correlation_heatmap.png - Feature correlations")
    print("  3. training_history.png - Training curves")
    print("  4. roc_curves.png - ROC curves comparison")
    print("  5. results_summary.png - Comprehensive results")
    print("  6. model_results.csv - Detailed metrics")
    
    return trained_models, results_df, scaler, label_encoders

# ========================
# EXECUTION
# ========================

if __name__ == "__main__":
    # Run the complete pipeline
    # Replace 'WA_Fn-UseC_-Telco-Customer-Churn.csv' with your dataset path
    filepath = 'WA_Fn-UseC_-Telco-Customer-Churn.csv'
    
    trained_models, results_df, scaler, label_encoders = main(filepath)
    
    print("\n✅ All models trained and evaluated successfully!")
    print("📊 Check the generated visualizations for insights.")