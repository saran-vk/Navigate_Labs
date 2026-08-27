import streamlit as st
import pandas as pd
import numpy as np
import time
import os
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, silhouette_score
)

st.set_page_config(page_title='Power Grid Risk Dashboard', page_icon='\u26a1', layout='wide')

RESULTS_FILE = 'risk_predictions.csv'


@st.cache_resource
def load_data():
    df_parts = []
    for i in range(1, 4):
        part = pd.read_csv(f'powerplantdatabases/global_power_plant_database_{i}.csv', low_memory=False)
        if 'primary_fuel' in part.columns and 'fuel1' not in part.columns:
            part.rename(columns={'primary_fuel': 'fuel1', 'other_fuel1': 'fuel2', 'other_fuel2': 'fuel3', 'other_fuel3': 'fuel4'}, inplace=True)
        est_cols = [c for c in part.columns if c.startswith('estimated_generation_gwh_20')]
        if est_cols and 'estimated_generation_gwh' not in part.columns:
            part['estimated_generation_gwh'] = part[est_cols].mean(axis=1)
        df_parts.append(part)

    df_global = pd.concat(df_parts, ignore_index=True)
    df = df_global[df_global['country'] == 'IND'].reset_index(drop=True)

    generation_cols = ['generation_gwh_2013', 'generation_gwh_2014', 'generation_gwh_2015', 'generation_gwh_2016']
    for col in generation_cols:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = df[col].fillna(df.get('estimated_generation_gwh', pd.Series(dtype=float)))

    df = df.dropna(subset=generation_cols, how='all').reset_index(drop=True)
    df = df.dropna(subset=['latitude', 'longitude', 'capacity_mw']).reset_index(drop=True)

    current_year = 2026
    df['plant_age'] = df['commissioning_year'].apply(lambda x: current_year - x if pd.notna(x) else np.nan)
    df['plant_age'] = df['plant_age'].fillna(df['plant_age'].median())
    df['generation_volatility'] = df[generation_cols].std(axis=1) / (df[generation_cols].mean(axis=1) + 1e-6)
    df['avg_generation'] = df[generation_cols].mean(axis=1)

    HIGH_RISK_FUELS = {'Coal', 'Oil', 'Gas'}
    LOW_RISK_FUELS = {'Solar', 'Wind', 'Hydro'}

    def assign_risk(row):
        fuel = row.get('fuel1', 'Unknown')
        fuel_risk = 2 if fuel in HIGH_RISK_FUELS else (0 if fuel in LOW_RISK_FUELS else 1)
        age_risk = 2 if row['plant_age'] > 30 else (1 if row['plant_age'] > 15 else 0)
        cap_risk = 2 if row['capacity_mw'] < 100 else (1 if row['capacity_mw'] < 500 else 0)
        vol_risk = 2 if row['generation_volatility'] > 1.0 else (1 if row['generation_volatility'] > 0.3 else 0)
        gen_ratio = row['avg_generation'] / (row['capacity_mw'] + 1e-6)
        util_risk = 2 if gen_ratio < 0.5 else (1 if gen_ratio < 1.5 else 0)
        total = fuel_risk + age_risk + cap_risk + vol_risk + util_risk
        if total >= 6:
            return 'High'
        elif total >= 3:
            return 'Medium'
        else:
            return 'Low'

    df['risk_label'] = df.apply(assign_risk, axis=1)

    scaler = StandardScaler()
    X_geo = scaler.fit_transform(df[['latitude', 'longitude']])
    kmeans = KMeans(n_clusters=6, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(X_geo)

    le_fuel = LabelEncoder()
    df['fuel1_encoded'] = le_fuel.fit_transform(df['fuel1'].fillna('Unknown'))

    feature_cols = ['cluster', 'capacity_mw', 'plant_age', 'generation_volatility', 'avg_generation', 'fuel1_encoded']
    X = df[feature_cols].copy()
    y = df['risk_label'].copy()

    le_risk = LabelEncoder()
    y_encoded = le_risk.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
    train_median = X_train.median()
    X_train = X_train.fillna(train_median)
    X_test = X_test.fillna(train_median)

    model = RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=5, min_samples_leaf=2, random_state=42, n_jobs=-1, class_weight='balanced')
    model.fit(X_train, y_train)

    return model, kmeans, scaler, le_fuel, le_risk, feature_cols, train_median, df, X_test, y_test, X_train, y_train


model, kmeans, scaler_geo, le_fuel, le_risk, feature_cols, train_median, df_full, X_test, y_test, X_train, y_train = load_data()


st.sidebar.title('Navigation')
page = st.sidebar.radio('Go to', ['Dashboard', 'Predict Risk', 'Bulk Analysis', 'Model Metrics', 'Model Comparison'])


if page == 'Dashboard':
    st.title('Power Grid Supply Risk Dashboard')
    st.markdown('**Regional Power Grid Risk Analysis for Indian Power Plants**')

    st.divider()

    risk_counts = df_full['risk_label'].value_counts()
    fuel_counts = df_full['fuel1'].value_counts()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Total Plants', f'{len(df_full):,}')
    c2.metric('High Risk', f'{risk_counts.get("High", 0)}', delta=None, delta_color='inverse')
    c3.metric('Medium Risk', f'{risk_counts.get("Medium", 0)}')
    c4.metric('Low Risk', f'{risk_counts.get("Low", 0)}', delta=None)

    st.divider()

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader('Risk Distribution')
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        colors = {'High': '#e74c3c', 'Medium': '#f39c12', 'Low': '#2ecc71'}
        labels = ['High', 'Medium', 'Low']
        sizes = [risk_counts.get(l, 0) for l in labels]
        clrs = [colors[l] for l in labels]
        ax1.pie(sizes, labels=labels, colors=clrs, autopct='%1.1f%%', startangle=90, textprops={'fontsize': 11})
        ax1.set_title('Risk Level Distribution', fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig1)

    with col_right:
        st.subheader('Fuel Type Distribution')
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        top_fuels = fuel_counts.head(8)
        ax2.barh(top_fuels.index, top_fuels.values, color='steelblue', edgecolor='black', linewidth=0.5)
        ax2.set_xlabel('Number of Plants')
        ax2.set_title('Top Fuel Types', fontweight='bold')
        ax2.invert_yaxis()
        for i, v in enumerate(top_fuels.values):
            ax2.text(v + 5, i, str(v), va='center', fontsize=9)
        plt.tight_layout()
        st.pyplot(fig2)

    st.divider()

    col_map, col_stats = st.columns([3, 2])

    with col_map:
        st.subheader('Geographic Distribution')

        risk_color_map = {'High': '#e74c3c', 'Medium': '#f39c12', 'Low': '#2ecc71'}
        df_map = df_full.copy()
        df_map['risk_color'] = df_map['risk_label'].map(risk_color_map)
        df_map['hover_text'] = df_map.apply(
            lambda r: f"<b>{r.get('name', 'N/A')}</b><br>"
                      f"Fuel: {r['fuel1']}<br>"
                      f"Capacity: {r['capacity_mw']:.1f} MW<br>"
                      f"Age: {r['plant_age']:.0f} yrs<br>"
                      f"Risk: {r['risk_label']}", axis=1
        )

        fig_map = px.scatter_map(
            df_map,
            lat='latitude',
            lon='longitude',
            color='risk_label',
            color_discrete_map=risk_color_map,
            category_orders={'risk_label': ['Low', 'Medium', 'High']},
            size='capacity_mw',
            size_max=14,
            hover_name='fuel1',
            hover_data={
                'capacity_mw': ':.1f',
                'plant_age': ':.0f',
                'avg_generation': ':.1f',
                'risk_label': True,
                'latitude': ':.3f',
                'longitude': ':.3f',
            },
            zoom=4,
            center={'lat': 22.5, 'lon': 78.5},
            map_style='carto-positron',
            opacity=0.75,
            title='Indian Power Plants — Risk & Capacity'
        )

        fig_map.update_layout(
            margin=dict(l=0, r=0, t=40, b=0),
            legend_title_text='Risk Level',
            legend=dict(
                orientation='h', yanchor='bottom', y=-0.02, xanchor='center', x=0.5,
                font=dict(size=12),
                bgcolor='rgba(255,255,255,0.85)'
            ),
            height=540,
            font=dict(family='Segoe UI, sans-serif')
        )

        st.plotly_chart(fig_map, use_container_width=True)

    with col_stats:
        st.subheader('Key Statistics')
        st.markdown(f"""
        | Metric | Value |
        |--------|-------|
        | Total Plants | {len(df_full):,} |
        | Avg Capacity | {df_full['capacity_mw'].mean():.1f} MW |
        | Avg Plant Age | {df_full['plant_age'].mean():.1f} years |
        | Geographic Clusters | 6 |
        | Fuel Types | {df_full['fuel1'].nunique()} |
        """)

        st.subheader('Risk by Fuel Type')
        risk_fuel = df_full.groupby('fuel1')['risk_label'].apply(lambda x: (x == 'High').mean() * 100).sort_values(ascending=False).head(6)
        fig4, ax4 = plt.subplots(figsize=(6, 3))
        ax4.bar(risk_fuel.index, risk_fuel.values, color='#e74c3c', edgecolor='black', linewidth=0.5)
        ax4.set_ylabel('% High Risk')
        ax4.set_title('High Risk Rate by Fuel', fontweight='bold')
        ax4.tick_params(axis='x', rotation=45)
        plt.tight_layout()
        st.pyplot(fig4)

    if os.path.exists(RESULTS_FILE):
        st.divider()
        st.subheader('Recent Predictions')
        hist = pd.read_csv(RESULTS_FILE)
        st.dataframe(hist.tail(10), use_container_width=True)


elif page == 'Predict Risk':
    st.title('Predict Plant Risk')
    st.markdown('Enter plant parameters to get a risk prediction.')

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        fuel_type = st.selectbox('Fuel Type', sorted(le_fuel.classes_))
        capacity_mw = st.number_input('Capacity (MW)', min_value=0.1, max_value=10000.0, value=100.0, step=10.0)
        commissioning_year = st.number_input('Commissioning Year', min_value=1900, max_value=2026, value=2005, step=1)

    with col2:
        latitude = st.number_input('Latitude', min_value=0.0, max_value=40.0, value=22.0, step=0.1)
        longitude = st.number_input('Longitude', min_value=60.0, max_value=100.0, value=78.0, step=0.1)
        avg_generation = st.number_input('Avg Generation (GWh)', min_value=0.0, max_value=50000.0, value=500.0, step=50.0)

    generation_volatility = st.slider('Generation Volatility', min_value=0.0, max_value=5.0, value=0.5, step=0.05)

    st.divider()

    if st.button('Predict Risk Level', type='primary', use_container_width=True):
        plant_age = 2026 - commissioning_year
        fuel_encoded = le_fuel.transform([fuel_type])[0]
        geo_scaled = scaler_geo.transform([[latitude, longitude]])
        cluster = kmeans.predict(geo_scaled)[0]

        input_df = pd.DataFrame([{
            'cluster': cluster, 'capacity_mw': capacity_mw, 'plant_age': plant_age,
            'generation_volatility': generation_volatility, 'avg_generation': avg_generation, 'fuel1_encoded': fuel_encoded
        }])

        start = time.perf_counter()
        pred = model.predict(input_df)[0]
        latency = (time.perf_counter() - start) * 1000
        risk_label = le_risk.inverse_transform([pred])[0]

        risk_bg = {'High': '🟥', 'Medium': '🟧', 'Low': '🟩'}

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric('Predicted Risk', f'{risk_bg.get(risk_label, "")} {risk_label}')
        with col_b:
            st.metric('Plant Age', f'{plant_age} years')
        with col_c:
            st.metric('Latency', f'{latency:.2f} ms')

        if risk_label == 'High':
            st.error(f'**High Risk** - This plant requires immediate attention. Consider scheduling maintenance and monitoring.')
        elif risk_label == 'Medium':
            st.warning(f'**Medium Risk** - This plant should be monitored regularly. Plan preventive maintenance.')
        else:
            st.success(f'**Low Risk** - This plant is operating within safe parameters.')

        result = pd.DataFrame([{
            'fuel_type': fuel_type, 'capacity_mw': capacity_mw, 'latitude': latitude, 'longitude': longitude,
            'plant_age': plant_age, 'avg_generation': avg_generation, 'generation_volatility': generation_volatility,
            'cluster': cluster, 'risk_label': risk_label, 'latency_ms': round(latency, 2), 'timestamp': pd.Timestamp.now().isoformat()
        }])

        if os.path.exists(RESULTS_FILE):
            existing = pd.read_csv(RESULTS_FILE)
            result = pd.concat([existing, result], ignore_index=True)
        result.to_csv(RESULTS_FILE, index=False)


elif page == 'Bulk Analysis':
    st.title('Bulk Risk Analysis')
    st.markdown('Upload a CSV file to predict risk for multiple plants.')

    st.divider()

    uploaded = st.file_uploader('Upload CSV', type=['csv'])
    if uploaded:
        bulk = pd.read_csv(uploaded)
        required = ['fuel1', 'capacity_mw', 'latitude', 'longitude', 'commissioning_year', 'avg_generation', 'generation_volatility']
        missing = [c for c in required if c not in bulk.columns]

        if missing:
            st.error(f'Missing columns: {missing}')
            st.info(f'Required columns: {required}')
        else:
            bulk['plant_age'] = 2026 - bulk['commissioning_year']
            bulk['fuel1_encoded'] = le_fuel.transform(bulk['fuel1'].fillna('Unknown'))
            geo_scaled = scaler_geo.transform(bulk[['latitude', 'longitude']])
            bulk['cluster'] = kmeans.predict(geo_scaled)

            input_features = bulk[feature_cols].fillna(train_median)

            start = time.perf_counter()
            preds = model.predict(input_features)
            total_time = (time.perf_counter() - start) * 1000

            bulk['risk_label'] = le_risk.inverse_transform(preds)
            bulk['latency_ms'] = round(total_time / len(bulk), 2)

            c1, c2, c3 = st.columns(3)
            c1.metric('Total Plants', len(bulk))
            c2.metric('High Risk', (bulk['risk_label'] == 'High').sum())
            c3.metric('Avg Latency', f'{total_time / len(bulk):.2f} ms')

            risk_dist = bulk['risk_label'].value_counts()
            fig, ax = plt.subplots(figsize=(8, 3))
            colors = {'High': '#e74c3c', 'Medium': '#f39c12', 'Low': '#2ecc71'}
            ax.bar(risk_dist.index, risk_dist.values, color=[colors.get(x, 'gray') for x in risk_dist.index], edgecolor='black')
            ax.set_ylabel('Count')
            ax.set_title('Risk Distribution', fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig)

            st.dataframe(bulk[['fuel1', 'capacity_mw', 'latitude', 'longitude', 'plant_age', 'risk_label']], use_container_width=True)

            save_cols = ['fuel1', 'capacity_mw', 'latitude', 'longitude', 'plant_age', 'avg_generation', 'generation_volatility', 'cluster', 'risk_label', 'latency_ms', 'timestamp']
            if os.path.exists(RESULTS_FILE):
                existing = pd.read_csv(RESULTS_FILE)
                bulk = pd.concat([existing, bulk[save_cols]], ignore_index=True)
            bulk[save_cols].to_csv(RESULTS_FILE, index=False)
            st.success(f'Saved {len(bulk)} predictions to {RESULTS_FILE}')


elif page == 'Model Metrics':
    st.title('Model Performance Metrics')
    st.divider()

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted')
    rec = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Accuracy', f'{acc:.4f}')
    c2.metric('Precision', f'{prec:.4f}')
    c3.metric('Recall', f'{rec:.4f}')
    c4.metric('F1-Score', f'{f1:.4f}')

    st.divider()

    col_cm, col_fi = st.columns(2)

    with col_cm:
        st.subheader('Confusion Matrix')
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.colorbar(im, ax=ax)
        ticks = np.arange(len(le_risk.classes_))
        ax.set_xticks(ticks)
        ax.set_xticklabels(le_risk.classes_, rotation=45)
        ax.set_yticks(ticks)
        ax.set_yticklabels(le_risk.classes_)
        ax.set_ylabel('True')
        ax.set_xlabel('Predicted')
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha='center', va='center', color='white' if cm[i, j] > cm.max() / 2 else 'black')
        plt.tight_layout()
        st.pyplot(fig)

    with col_fi:
        st.subheader('Feature Importance')
        fi = pd.DataFrame({'feature': feature_cols, 'importance': model.feature_importances_}).sort_values('importance', ascending=False)
        fig2, ax2 = plt.subplots(figsize=(6, 5))
        ax2.barh(fi['feature'], fi['importance'], color='steelblue', edgecolor='black', linewidth=0.5)
        ax2.set_xlabel('Importance')
        ax2.set_title('Feature Importance', fontweight='bold')
        ax2.invert_yaxis()
        plt.tight_layout()
        st.pyplot(fig2)

    st.divider()

    st.subheader('Classification Report')
    report = classification_report(y_test, y_pred, target_names=le_risk.classes_, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df.style.format('{:.4f}'), use_container_width=True)

    st.divider()

    st.subheader('Prediction Latency')
    latencies = []
    for _ in range(100):
        start = time.perf_counter()
        model.predict(X_test)
        latencies.append((time.perf_counter() - start) * 1000)

    c1, c2, c3 = st.columns(3)
    c1.metric('Avg Latency', f'{np.mean(latencies):.2f} ms')
    c2.metric('P95 Latency', f'{np.percentile(latencies, 95):.2f} ms')
    c3.metric('Throughput', f'{len(X_test) / (np.mean(latencies) / 1000):.0f} pred/sec')

    fig3, ax3 = plt.subplots(figsize=(8, 3))
    ax3.hist(latencies, bins=30, color='steelblue', edgecolor='black', linewidth=0.5)
    ax3.axvline(np.mean(latencies), color='red', linestyle='--', label=f'Mean: {np.mean(latencies):.1f}ms')
    ax3.set_xlabel('Latency (ms)')
    ax3.set_ylabel('Count')
    ax3.set_title('Latency Distribution (100 runs)', fontweight='bold')
    ax3.legend()
    plt.tight_layout()
    st.pyplot(fig3)

    st.divider()

    st.subheader('Historical Predictions')
    if os.path.exists(RESULTS_FILE):
        hist = pd.read_csv(RESULTS_FILE)
        st.dataframe(hist, use_container_width=True)
        st.caption(f'Total saved predictions: {len(hist)}')
    else:
        st.info('No predictions saved yet. Make some predictions first!')


elif page == 'Model Comparison':
    st.title('Model Comparison')
    st.markdown('Compare all supervised and unsupervised models side by side.')
    st.divider()

    st.subheader('Supervised Models')
    sup_models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=5, min_samples_leaf=2, random_state=42, n_jobs=-1, class_weight='balanced'),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42),
        'SVM (RBF)': SVC(kernel='rbf', C=10, gamma='scale', class_weight='balanced', random_state=42),
    }

    sup_results = {}
    progress = st.progress(0, text='Training supervised models...')
    for i, (name, mdl) in enumerate(sup_models.items()):
        mdl.fit(X_train, y_train)
        y_pred = mdl.predict(X_test)
        cv = cross_val_score(mdl, X_train, y_train, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring='f1_weighted')

        start = time.perf_counter()
        for _ in range(50):
            mdl.predict(X_test)
        pred_latency = (time.perf_counter() - start) / 50 * 1000

        sup_results[name] = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'F1-Score': f1_score(y_test, y_pred, average='weighted'),
            'CV F1 (mean)': cv.mean(),
            'CV F1 (std)': cv.std(),
            'Latency (ms)': pred_latency,
            'y_pred': y_pred
        }
        progress.progress((i + 1) / len(sup_models), text=f'Trained {name}')
    progress.empty()

    sup_df = pd.DataFrame({k: {m: v for m, v in vals.items() if m != 'y_pred'} for k, vals in sup_results.items()}).T
    st.dataframe(sup_df.style.format('{:.4f}').highlight_max(axis=0, subset=['Accuracy', 'F1-Score', 'CV F1 (mean)']), use_container_width=True)

    best_sup = max(sup_results, key=lambda k: sup_results[k]['F1-Score'])
    st.success(f'**Best Supervised Model:** {best_sup} (F1={sup_results[best_sup]["F1-Score"]:.4f}, Accuracy={sup_results[best_sup]["Accuracy"]:.4f})')

    st.divider()

    st.subheader('Unsupervised Models')
    scaler_geo2 = StandardScaler()
    X_geo2 = scaler_geo2.fit_transform(df_full[['latitude', 'longitude']])

    unsup_models = {
        'KMeans': KMeans(n_clusters=6, random_state=42, n_init=10),
        'Gaussian Mixture': GaussianMixture(n_components=6, random_state=42, n_init=5),
    }

    unsup_results = {}
    progress2 = st.progress(0, text='Training unsupervised models...')
    for i, (name, mdl) in enumerate(unsup_models.items()):
        labels = mdl.fit_predict(X_geo2)
        unsup_results[name] = {
            'Silhouette': silhouette_score(X_geo2, labels),
            'Cluster Dist': dict(pd.Series(labels).value_counts().sort_index())
        }
        progress2.progress((i + 1) / len(unsup_models), text=f'Trained {name}')
    progress2.empty()

    unsup_df = pd.DataFrame({k: {m: v for m, v in vals.items() if m != 'Cluster Dist'} for k, vals in unsup_results.items()}).T
    st.dataframe(unsup_df.style.format('{:.4f}').highlight_max(axis=0, subset=['Silhouette']), use_container_width=True)

    best_unsup = max(unsup_results, key=lambda k: unsup_results[k]['Silhouette'])
    st.success(f'**Best Unsupervised Model:** {best_unsup} (Silhouette={unsup_results[best_unsup]["Silhouette"]:.4f})')

    st.divider()

    st.subheader('Confusion Matrices — All Supervised Models')
    cols = st.columns(len(sup_results))
    for col, (name, res) in zip(cols, sup_results.items()):
        with col:
            st.markdown(f'**{name}**')
            cm = confusion_matrix(y_test, res['y_pred'])
            fig, ax = plt.subplots(figsize=(4, 3))
            im = ax.imshow(cm, cmap=plt.cm.Blues)
            ticks = np.arange(len(le_risk.classes_))
            ax.set_xticks(ticks); ax.set_xticklabels(le_risk.classes_, rotation=45, fontsize=7)
            ax.set_yticks(ticks); ax.set_yticklabels(le_risk.classes_, fontsize=7)
            for i2 in range(cm.shape[0]):
                for j2 in range(cm.shape[1]):
                    ax.text(j2, i2, str(cm[i2, j2]), ha='center', va='center', fontsize=8, color='white' if cm[i2, j2] > cm.max() / 2 else 'black')
            ax.set_title('Confusion Matrix', fontsize=9)
            plt.tight_layout()
            st.pyplot(fig)
