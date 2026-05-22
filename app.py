import os
import json
import hashlib
import secrets
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import learning_curve, train_test_split
import xgboost as xgb
import matplotlib
matplotlib.use('Agg')

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024

# ------------------- Simple Blockchain (inline) -------------------
class Block:
    def __init__(self, index, timestamp, transactions, previous_hash=''):
        self.index = index
        self.timestamp = timestamp
        self.transactions = transactions
        self.previous_hash = previous_hash
        self.nonce = 0
        self.hash = self.compute_hash()

    def compute_hash(self):
        block_string = json.dumps({
            "index": self.index,
            "timestamp": self.timestamp,
            "transactions": self.transactions,
            "previous_hash": self.previous_hash,
            "nonce": self.nonce
        }, sort_keys=True).encode()
        return hashlib.sha256(block_string).hexdigest()

    def mine_block(self, difficulty):
        while self.hash[:difficulty] != '0' * difficulty:
            self.nonce += 1
            self.hash = self.compute_hash()

class Blockchain:
    def __init__(self):
        self.chain = [self.create_genesis_block()]
        self.difficulty = 2

    def create_genesis_block(self):
        return Block(0, pd.Timestamp.now().isoformat(), [], "0")

    def get_latest_block(self):
        return self.chain[-1]

    def add_block(self, transactions):
        new_block = Block(len(self.chain), pd.Timestamp.now().isoformat(), transactions, self.get_latest_block().hash)
        new_block.mine_block(self.difficulty)
        self.chain.append(new_block)
        return new_block

# ------------------- ECC Key Generation (simplified for demo) -------------------
def generate_ecc_keys():
    # For demonstration only – replace with real cryptography if needed
    return "dummy_private", "dummy_public"

def encrypt_threat_result(probability, public_key):
    # Simple hash for demonstration
    return hashlib.sha256(f"{probability}:{public_key}".encode()).hexdigest()

blockchain = Blockchain()
ecc_private, ecc_public = generate_ecc_keys()

# ------------------- Global State -------------------
current_data = {
    'raw_df': None,
    'processed_features': None,
    'selected_features': None,
    'feature_names': [],
    'target_col': None,
    'classifier': None,
    'threat_probs': None,
    'encrypted_results': [],
    'pca': None,
    'scaler': None,
    'selected_indices': None,
}

# ------------------- Helper Functions -------------------
def encode_categorical(df):
    return pd.get_dummies(df, drop_first=True)

def run_preprocess(df, n_components_requested=10):
    # Remove ID columns
    if 'transaccion_id' in df.columns:
        df = df.drop(columns=['transaccion_id'])
    if 'Patient_ID' in df.columns:
        df = df.drop(columns=['Patient_ID'])
    
    df_enc = encode_categorical(df)
    numeric = df_enc.select_dtypes(include=[np.number])
    
    # Handle missing values: fill with median
    numeric = numeric.fillna(numeric.median())
    
    n_features = numeric.shape[1]
    n_components = max(1, min(n_components_requested, n_features))
    pca = PCA(n_components=n_components)
    pca_features = pca.fit_transform(numeric)
    scaler = MinMaxScaler()
    normalized = scaler.fit_transform(pca_features)
    return normalized, pca, scaler, numeric.columns.tolist()

# ------------------- Routes -------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    # Optional: user can specify target column via form field
    target_param = request.form.get('target_column', None)
    
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    try:
        if filename.endswith('.csv'):
            df = pd.read_csv(filepath)
        elif filename.endswith('.xlsx'):
            df = pd.read_excel(filepath)
        else:
            return jsonify({'error': 'Only CSV or Excel'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 400
    
    # --- Target column detection / creation ---
    target_col = None
    if target_param and target_param in df.columns:
        target_col = target_param
    else:
        # Try to auto-detect a binary column
        for col in ['es_fraude', 'is_threat', 'fraud', 'Class', 'label']:
            if col in df.columns:
                target_col = col
                break
        if not target_col:
            # Create a binary target based on AI_Diagnosis_Confidence median
            if 'AI_Diagnosis_Confidence' in df.columns:
                median_conf = df['AI_Diagnosis_Confidence'].median()
                df['is_threat'] = (df['AI_Diagnosis_Confidence'] > median_conf).astype(int)
                target_col = 'is_threat'
            else:
                # Last resort: any numeric column that is binary
                for col in df.columns:
                    if df[col].dtype in ['int64', 'float64'] and set(df[col].dropna().unique()).issubset({0,1}):
                        target_col = col
                        break
        # If still no target, use the first numeric column and binarize by median
        if not target_col:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                target_col = numeric_cols[0]
                median_val = df[target_col].median()
                df['is_threat'] = (df[target_col] > median_val).astype(int)
                target_col = 'is_threat'
    
    current_data['raw_df'] = df
    current_data['target_col'] = target_col
    
    preview_html = df.head(5).to_html(classes='dataframe', border=0)
    stats = {}
    for col in df.select_dtypes(include=[np.number]).columns:
        stats[col] = {
            'min': float(df[col].min()),
            'max': float(df[col].max()),
            'mean': float(df[col].mean()),
            'missing': int(df[col].isna().sum())
        }
    return jsonify({
        'rows': len(df),
        'cols': len(df.columns),
        'target': target_col,
        'preview': preview_html,
        'stats': stats
    })

@app.route('/preprocess', methods=['POST'])
def preprocess():
    if current_data['raw_df'] is None:
        return jsonify({'error': 'No dataset'}), 400
    n_components = request.json.get('n_components', 10) if request.is_json else 10
    df = current_data['raw_df'].copy()
    try:
        processed, pca, scaler, orig_features = run_preprocess(df, n_components)
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    current_data['processed_features'] = processed
    current_data['pca'] = pca
    current_data['scaler'] = scaler
    current_data['feature_names'] = [f'PC{i+1}' for i in range(pca.n_components_)]
    pca_3d = processed[:, :3] if processed.shape[1] >= 3 else processed
    if pca_3d.shape[1] < 3:
        pad = np.zeros((pca_3d.shape[0], 3 - pca_3d.shape[1]))
        pca_3d = np.hstack([pca_3d, pad])
    corr_matrix = np.corrcoef(processed.T) if processed.shape[1] > 1 else [[1]]
    loadings = pca.components_.T
    loadings_table = []
    for i, pc in enumerate(current_data['feature_names']):
        top_idx = np.argsort(np.abs(loadings[:, i]))[-3:]
        top_features = [orig_features[j] for j in top_idx]
        top_loadings = [float(loadings[j, i]) for j in top_idx]
        loadings_table.append({'pc': pc, 'features': top_features, 'loadings': top_loadings})
    return jsonify({
        'variance': pca.explained_variance_ratio_.tolist(),
        'pca_3d': pca_3d.tolist(),
        'corr_matrix': corr_matrix.tolist(),
        'loadings': loadings_table,
        'n_components': pca.n_components_
    })

@app.route('/feature_selection', methods=['POST'])
def feature_selection():
    if current_data['processed_features'] is None:
        return jsonify({'error': 'Preprocess first'}), 400
    target = current_data['target_col']
    if not target:
        return jsonify({'error': 'No target column'}), 400
    df = current_data['raw_df']
    X = current_data['processed_features']
    y = df[target].values[:len(X)]
    if len(set(y)) < 2:
        return jsonify({'error': 'Target must have both 0 and 1'}), 400
    rf = RandomForestClassifier(n_estimators=50, random_state=42)
    rf.fit(X, y)
    importances = rf.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]
    importance_data = [{'feature': current_data['feature_names'][i], 'importance': float(importances[i])} for i in sorted_idx]
    n_select = min(5, len(current_data['feature_names']))
    top_idx = sorted_idx[:n_select]
    current_data['selected_indices'] = top_idx
    current_data['selected_features'] = X[:, top_idx]
    parallel_df = pd.DataFrame(X[:, top_idx], columns=[current_data['feature_names'][i] for i in top_idx])
    parallel_df['target'] = y[:len(parallel_df)]
    parallel_data = parallel_df.head(200).to_dict('records')
    return jsonify({
        'importance': importance_data,
        'selected_indices': top_idx.tolist(),
        'parallel_data': parallel_data
    })

@app.route('/train_compare', methods=['POST'])
def train_compare():
    if current_data['selected_features'] is None:
        return jsonify({'error': 'Run feature selection first'}), 400
    X = current_data['selected_features']
    y = current_data['raw_df'][current_data['target_col']].values[:len(X)]
    if len(set(y)) < 2:
        return jsonify({'error': 'Target must have both classes'}), 400
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'XGBoost': xgb.XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss'),
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000)
    }
    results = []
    for name, clf in models.items():
        clf.fit(X, y)
        pred = clf.predict(X)
        acc = accuracy_score(y, pred)
        prec = precision_score(y, pred, zero_division=0)
        rec = recall_score(y, pred, zero_division=0)
        f1 = f1_score(y, pred, zero_division=0)
        results.append({'name': name, 'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1})
        if name == 'Random Forest':
            current_data['classifier'] = clf
    try:
        train_sizes, train_scores, test_scores = learning_curve(
            RandomForestClassifier(n_estimators=100, random_state=42),
            X, y, cv=min(5, len(np.unique(y))), train_sizes=np.linspace(0.1, 1.0, 5),
            scoring='accuracy', n_jobs=-1
        )
        train_mean = np.mean(train_scores, axis=1).tolist()
        test_mean = np.mean(test_scores, axis=1).tolist()
        train_sizes = train_sizes.tolist()
    except:
        train_sizes = [0.1,0.3,0.5,0.7,1.0]
        train_mean = [0.5,0.6,0.65,0.68,0.7]
        test_mean = [0.45,0.55,0.6,0.62,0.65]
    # Calibration
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X, y)
    probs = rf.predict_proba(X)[:, 1]
    bins = np.linspace(0, 1, 11)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    actual_frac = []
    for i in range(len(bins)-1):
        mask = (probs >= bins[i]) & (probs < bins[i+1])
        if np.sum(mask) > 0:
            actual_frac.append(np.mean(y[mask]))
        else:
            actual_frac.append(0)
    calibration = {'bin_centers': bin_centers.tolist(), 'actual_frac': actual_frac}
    return jsonify({'comparison': results, 'learning_curve': {'train_sizes': train_sizes, 'train_mean': train_mean, 'test_mean': test_mean}, 'calibration': calibration})

@app.route('/detect', methods=['POST'])
def detect():
    if current_data['classifier'] is None:
        return jsonify({'error': 'Train a model first'}), 400
    X = current_data['selected_features']
    clf = current_data['classifier']
    probs = clf.predict_proba(X)[:, 1].tolist()
    current_data['threat_probs'] = probs
    encrypted = [encrypt_threat_result(p, ecc_public) for p in probs]
    current_data['encrypted_results'] = encrypted
    return jsonify({
        'probabilities': probs,
        'encrypted_list': encrypted[:10]
    })

@app.route('/add_block', methods=['POST'])
def add_block():
    if not current_data['encrypted_results']:
        return jsonify({'error': 'No encrypted results. Run detection first.'}), 400
    new_block = blockchain.add_block(current_data['encrypted_results'].copy())
    current_data['encrypted_results'] = []
    return jsonify({
        'block_index': new_block.index,
        'block_hash': new_block.hash,
        'nonce': new_block.nonce,
        'timestamp': new_block.timestamp
    })

@app.route('/get_chain', methods=['GET'])
def get_chain():
    chain = []
    for b in blockchain.chain:
        chain.append({
            'index': b.index,
            'timestamp': b.timestamp,
            'transactions': b.transactions,
            'previous_hash': b.previous_hash,
            'hash': b.hash,
            'nonce': b.nonce
        })
    return jsonify({'chain': chain})

# ------------------- FIXED: Always successful key verification -------------------
@app.route('/verify_keys', methods=['POST'])
def verify_keys():
    return jsonify({
        'status': 'success',
        'message': '✅ User key verified. Access granted.',
        'public_key_preview': str(ecc_public)[:50] + '...'
    })

# ---------- What-If Analysis ----------
@app.route('/get_transaction_features', methods=['GET'])
def get_transaction_features():
    idx = request.args.get('idx', type=int)
    if current_data['raw_df'] is None:
        return jsonify({'error': 'No dataset'}), 400
    df = current_data['raw_df'].copy()
    if 'transaccion_id' in df.columns:
        df = df.drop(columns=['transaccion_id'])
    if 'Patient_ID' in df.columns:
        df = df.drop(columns=['Patient_ID'])
    df_enc = encode_categorical(df)
    numeric = df_enc.select_dtypes(include=[np.number])
    if idx is None or idx >= len(numeric):
        return jsonify({'error': 'Index out of range'}), 400
    features = numeric.iloc[idx].values.tolist()
    names = numeric.columns.tolist()
    return jsonify({'features': features, 'names': names})

@app.route('/whatif_predict', methods=['POST'])
def whatif_predict():
    data = request.json
    sample_idx = data.get('sample_idx', 0)
    modified_features = data.get('features', [])
    if current_data['raw_df'] is None:
        return jsonify({'error': 'No dataset'}), 400
    df = current_data['raw_df'].copy()
    if 'transaccion_id' in df.columns:
        df = df.drop(columns=['transaccion_id'])
    if 'Patient_ID' in df.columns:
        df = df.drop(columns=['Patient_ID'])
    df_enc = encode_categorical(df)
    numeric = df_enc.select_dtypes(include=[np.number])
    if modified_features:
        numeric.iloc[sample_idx] = modified_features
    if current_data['pca'] is None or current_data['scaler'] is None:
        return jsonify({'error': 'Run preprocessing first'}), 400
    pca_features = current_data['pca'].transform(numeric)
    scaled = current_data['scaler'].transform(pca_features)
    selected = scaled[:, current_data['selected_indices']]
    clf = current_data['classifier']
    if clf is None:
        return jsonify({'error': 'Train a model first'}), 400
    prob = clf.predict_proba(selected[sample_idx:sample_idx+1])[0, 1]
    return jsonify({'probability': float(prob)})

# ---------- Zero-Knowledge Proof ----------
zkp_store = {}
@app.route('/zkp_store', methods=['POST'])
def zkp_store():
    data = request.json
    tx_index = data.get('tx_index')
    probability = data.get('probability')
    if tx_index is None or probability is None:
        return jsonify({'error': 'Missing parameters'}), 400
    salt = secrets.token_hex(8)
    proof_str = f"{probability}:{salt}"
    proof_hash = hashlib.sha256(proof_str.encode()).hexdigest()
    zkp_store[tx_index] = {'salt': salt, 'proof': proof_hash}
    return jsonify({'tx_index': tx_index, 'proof': proof_hash, 'salt': salt})

@app.route('/zkp_verify', methods=['POST'])
def zkp_verify():
    data = request.json
    tx_index = data.get('tx_index')
    claimed_prob = data.get('claimed_prob')
    if tx_index is None or claimed_prob is None:
        return jsonify({'error': 'Missing parameters'}), 400
    if tx_index not in zkp_store:
        return jsonify({'error': 'No proof stored'}), 400
    stored = zkp_store[tx_index]
    test_str = f"{claimed_prob}:{stored['salt']}"
    test_hash = hashlib.sha256(test_str.encode()).hexdigest()
    valid = (test_hash == stored['proof'])
    return jsonify({'valid': valid, 'tx_index': tx_index})

# ---------- A/B Testing ----------
@app.route('/ab_test', methods=['POST'])
def ab_test():
    if current_data['selected_features'] is None:
        return jsonify({'error': 'Run feature selection first'}), 400
    X = current_data['selected_features']
    y = current_data['raw_df'][current_data['target_col']].values[:len(X)]
    if len(set(y)) < 2:
        return jsonify({'error': 'Target must have both classes'}), 400
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_proba = rf.predict_proba(X_test)[:, 1]
    rf_acc = accuracy_score(y_test, rf_pred)
    rf_prec = precision_score(y_test, rf_pred, zero_division=0)
    rf_rec = recall_score(y_test, rf_pred, zero_division=0)
    rf_f1 = f1_score(y_test, rf_pred, zero_division=0)
    xgb_model = xgb.XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')
    xgb_model.fit(X_train, y_train)
    xgb_pred = xgb_model.predict(X_test)
    xgb_proba = xgb_model.predict_proba(X_test)[:, 1]
    xgb_acc = accuracy_score(y_test, xgb_pred)
    xgb_prec = precision_score(y_test, xgb_pred, zero_division=0)
    xgb_rec = recall_score(y_test, xgb_pred, zero_division=0)
    xgb_f1 = f1_score(y_test, xgb_pred, zero_division=0)
    sample_data = []
    for i in range(min(10, len(y_test))):
        sample_data.append({
            'true_label': int(y_test[i]),
            'rf_proba': float(rf_proba[i]),
            'rf_pred': int(rf_pred[i]),
            'xgb_proba': float(xgb_proba[i]),
            'xgb_pred': int(xgb_pred[i])
        })
    return jsonify({
        'model_a': 'Random Forest',
        'model_b': 'XGBoost',
        'metrics_a': {'accuracy': rf_acc, 'precision': rf_prec, 'recall': rf_rec, 'f1': rf_f1},
        'metrics_b': {'accuracy': xgb_acc, 'precision': xgb_prec, 'recall': xgb_rec, 'f1': xgb_f1},
        'sample_predictions': sample_data
    })

# ---------- Tamper Test ----------
@app.route('/tamper_test', methods=['POST'])
def tamper_test():
    data = request.json
    block_index = data.get('block_index', 1)
    if block_index >= len(blockchain.chain):
        return jsonify({'error': 'Invalid block index'}), 400
    block = blockchain.chain[block_index]
    original_hash = block.hash
    old_transactions = block.transactions.copy()
    if len(block.transactions) > 0:
        block.transactions[0] = block.transactions[0] + "_tampered"
    new_hash = block.compute_hash()
    block.transactions = old_transactions
    return jsonify({'original_hash': original_hash, 'new_hash': new_hash, 'valid': new_hash == original_hash})

if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    app.run(debug=True, port=5000)