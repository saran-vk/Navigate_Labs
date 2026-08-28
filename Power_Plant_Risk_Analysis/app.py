import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import core
from core import config
from core.evaluator import (
    compare_feature_sets,
    full_report,
    latency_bench,
    roc_auc_ovr,
    run_supervised_comparison,
    run_unsupervised_comparison,
)
from core.predict import predict_bulk, predict_one
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

st.set_page_config(page_title='Power Grid Risk Dashboard', page_icon='\u26a1', layout='wide')


@st.cache_resource
def get_bundle():
    return core.get_bundle()


bundle = get_bundle()
model = bundle.model
kmeans = bundle.kmeans
scaler_geo = bundle.scaler_geo
le_fuel = bundle.le_fuel
le_risk = bundle.le_risk
feature_cols = bundle.feature_cols
train_median = bundle.train_median
df_full = bundle.df
X_train, X_test, y_train, y_test = (
    bundle.X_train,
    bundle.X_test,
    bundle.y_train,
    bundle.y_test,
)
risk_color_map = config.RISK_COLORS


def save_predictions(rows: pd.DataFrame) -> None:
    config.RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    if config.RESULTS_FILE.exists():
        existing = pd.read_csv(config.RESULTS_FILE)
        rows = pd.concat([existing, rows], ignore_index=True)
    rows.to_csv(config.RESULTS_FILE, index=False)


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
        colors = config.RISK_COLORS
        labels = ['High', 'Medium', 'Low']
        sizes = [risk_counts.get(label, 0) for label in labels]
        clrs = [colors[label] for label in labels]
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
            category_orders={'risk_label': config.RISK_ORDER},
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
            title='Indian Power Plants — Risk & Capacity',
        )

        fig_map.update_layout(
            margin=dict(l=0, r=0, t=40, b=0),
            legend_title_text='Risk Level',
            legend=dict(
                orientation='h', yanchor='bottom', y=-0.02, xanchor='center', x=0.5,
                font=dict(size=12),
                bgcolor='rgba(255,255,255,0.85)',
            ),
            height=540,
            font=dict(family='Segoe UI, sans-serif'),
        )

        st.plotly_chart(fig_map, width='stretch')

    with col_stats:
        st.subheader('Key Statistics')
        st.markdown(f"""
        | Metric | Value |
        |--------|-------|
        | Total Plants | {len(df_full):,} |
        | Avg Capacity | {df_full['capacity_mw'].mean():.1f} MW |
        | Avg Plant Age | {df_full['plant_age'].mean():.1f} years |
        | Geographic Clusters | {config.N_GEO_CLUSTERS} |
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

    if config.RESULTS_FILE.exists():
        st.divider()
        st.subheader('Recent Predictions')
        st.dataframe(pd.read_csv(config.RESULTS_FILE).tail(10), width='stretch')


elif page == 'Predict Risk':
    st.title('Predict Plant Risk')
    st.markdown('Enter plant parameters to get a risk prediction.')

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        fuel_type = st.selectbox('Fuel Type', sorted(le_fuel.classes_))
        capacity_mw = st.number_input('Capacity (MW)', min_value=0.1, max_value=10000.0, value=100.0, step=10.0)
        commissioning_year = st.number_input('Commissioning Year', min_value=1900, max_value=config.CURRENT_YEAR, value=2005, step=1)

    with col2:
        latitude = st.number_input('Latitude', min_value=0.0, max_value=40.0, value=22.0, step=0.1)
        longitude = st.number_input('Longitude', min_value=60.0, max_value=100.0, value=78.0, step=0.1)
        avg_generation = st.number_input('Avg Generation (GWh)', min_value=0.0, max_value=50000.0, value=500.0, step=50.0)

    generation_volatility = st.slider('Generation Volatility', min_value=0.0, max_value=5.0, value=0.5, step=0.05)

    use_default_generation_stats = st.checkbox('Use default generation statistics (recommended)', value=True)
    generation_std = generation_trend = None
    if not use_default_generation_stats:
        gen_col = st.columns(2)
        with gen_col[0]:
            generation_std = st.number_input('Generation Std (GWh)', min_value=0.0, value=50.0, step=5.0)
        with gen_col[1]:
            generation_trend = st.number_input('Generation Trend (GWh/yr)', min_value=-5000.0, max_value=5000.0, value=0.0, step=5.0)

    st.divider()

    if st.button('Predict Risk Level', type='primary', width='stretch'):
        risk_label, plant_age, cluster, latency = predict_one(
            model, kmeans, scaler_geo, le_fuel, le_risk, train_median, feature_cols,
            fuel_type, capacity_mw, commissioning_year, latitude, longitude,
            avg_generation, generation_volatility,
            current_year=config.CURRENT_YEAR,
            generation_std=generation_std,
            generation_trend=generation_trend,
        )

        risk_bg = {'High': '\U0001f7e5', 'Medium': '\U0001f7e7', 'Low': '\U0001f7e9'}

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric('Predicted Risk', f'{risk_bg.get(risk_label, "")} {risk_label}')
        with col_b:
            st.metric('Plant Age', f'{plant_age} years')
        with col_c:
            st.metric('Latency', f'{latency:.2f} ms')

        if risk_label == 'High':
            st.error('**High Risk** - This plant requires immediate attention. Consider scheduling maintenance and monitoring.')
        elif risk_label == 'Medium':
            st.warning('**Medium Risk** - This plant should be monitored regularly. Plan preventive maintenance.')
        else:
            st.success('**Low Risk** - This plant is operating within safe parameters.')

        result = pd.DataFrame([{
            'fuel_type': fuel_type, 'capacity_mw': capacity_mw, 'latitude': latitude, 'longitude': longitude,
            'plant_age': plant_age, 'avg_generation': avg_generation, 'generation_volatility': generation_volatility,
            'cluster': cluster, 'risk_label': risk_label, 'latency_ms': round(latency, 2),
            'timestamp': pd.Timestamp.now().isoformat(),
        }])
        save_predictions(result)


elif page == 'Bulk Analysis':
    st.title('Bulk Risk Analysis')
    st.markdown('Upload a CSV file to predict risk for multiple plants.')

    st.divider()

    uploaded = st.file_uploader('Upload CSV', type=['csv'])
    if uploaded:
        bulk = pd.read_csv(uploaded)
        required = ['fuel1', 'capacity_mw', 'latitude', 'longitude', 'commissioning_year', 'avg_generation', 'generation_volatility']
        missing = [column for column in required if column not in bulk.columns]

        if missing:
            st.error(f'Missing columns: {missing}')
            st.info(f'Required columns: {required}')
        else:
            if 'generation_std' not in bulk.columns:
                bulk['generation_std'] = np.nan
            if 'generation_trend' not in bulk.columns:
                bulk['generation_trend'] = np.nan

            bulk = predict_bulk(
                model, kmeans, scaler_geo, le_fuel, le_risk, train_median, feature_cols, bulk
            )

            c1, c2, c3 = st.columns(3)
            c1.metric('Total Plants', len(bulk))
            c2.metric('High Risk', (bulk['risk_label'] == 'High').sum())
            c3.metric('Avg Latency', f'{bulk["latency_ms"].mean():.2f} ms')

            risk_dist = bulk['risk_label'].value_counts()
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.bar(risk_dist.index, risk_dist.values, color=[risk_color_map.get(x, 'gray') for x in risk_dist.index], edgecolor='black')
            ax.set_ylabel('Count')
            ax.set_title('Risk Distribution', fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig)

            st.dataframe(bulk[['fuel1', 'capacity_mw', 'latitude', 'longitude', 'plant_age', 'risk_label']], width='stretch')

            save_cols = ['fuel1', 'capacity_mw', 'latitude', 'longitude', 'plant_age', 'avg_generation', 'generation_volatility', 'cluster', 'risk_label', 'latency_ms', 'timestamp']
            bulk['timestamp'] = pd.Timestamp.now().isoformat()
            save_predictions(bulk[save_cols])
            st.success(f'Saved {len(bulk)} predictions')


elif page == 'Model Metrics':
    st.title('Model Performance Metrics')
    st.divider()

    y_pred = model.predict(X_test)
    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, average='weighted'),
        'Recall': recall_score(y_test, y_pred, average='weighted'),
        'F1-Score': f1_score(y_test, y_pred, average='weighted'),
    }
    auc = roc_auc_ovr(model, X_test, y_test, le_risk.classes_)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric('Accuracy', f'{metrics["Accuracy"]:.4f}')
    c2.metric('Precision', f'{metrics["Precision"]:.4f}')
    c3.metric('Recall', f'{metrics["Recall"]:.4f}')
    c4.metric('F1-Score', f'{metrics["F1-Score"]:.4f}')
    c5.metric('ROC-AUC (OvR)', f'{auc:.4f}' if np.isfinite(auc) else 'n/a')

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
    report, _ = full_report(model, X_test, y_test, le_risk.classes_)
    st.dataframe(report.style.format('{:.4f}'), width='stretch')

    st.divider()

    st.subheader('Prediction Latency')
    avg_lat, p95_lat, throughput = latency_bench(model, X_test, n_runs=100)

    c1, c2, c3 = st.columns(3)
    c1.metric('Avg Latency', f'{avg_lat:.2f} ms')
    c2.metric('P95 Latency', f'{p95_lat:.2f} ms')
    c3.metric('Throughput', f'{throughput:.0f} pred/sec')

    st.divider()

    st.subheader('Feature-Set Comparison (Baseline 6 vs Enriched 9)')
    st.caption('Enriched features add generation std, generation trend, and utilization ratio.')
    if st.button('Run comparison', type='secondary'):
        comparison = compare_feature_sets(
            df_full,
            {'Baseline (6 features)': config.BASE_FEATURE_COLS, 'Enriched (9 features)': config.ENRICHED_FEATURE_COLS},
        )
        st.dataframe(comparison.round(4), width='stretch')

    st.divider()

    st.subheader('Historical Predictions')
    if config.RESULTS_FILE.exists():
        hist = pd.read_csv(config.RESULTS_FILE)
        st.dataframe(hist, width='stretch')
        st.caption(f'Total saved predictions: {len(hist)}')
    else:
        st.info('No predictions saved yet. Make some predictions first!')


elif page == 'Model Comparison':
    st.title('Model Comparison')
    st.markdown('Compare all supervised and unsupervised models side by side.')
    st.divider()

    st.subheader('Supervised Models')
    progress = st.progress(0, text='Training supervised models...')
    sup_results, sup_df = run_supervised_comparison(
        X_train, y_train, X_test, y_test,
        progress_cb=lambda p, text: progress.progress(p, text=text),
    )
    progress.empty()

    st.dataframe(sup_df.style.format('{:.4f}').highlight_max(axis=0, subset=['Accuracy', 'F1-Score', 'CV F1 (mean)']), width='stretch')

    best_sup = max(sup_results, key=lambda k: sup_results[k]['F1-Score'])
    st.success(f'**Best Supervised Model:** {best_sup} (F1={sup_results[best_sup]["F1-Score"]:.4f}, Accuracy={sup_results[best_sup]["Accuracy"]:.4f})')

    st.divider()

    st.subheader('Unsupervised Models')
    progress2 = st.progress(0, text='Training unsupervised models...')
    unsup_results, unsup_df = run_unsupervised_comparison(
        df_full,
        progress_cb=lambda p, text: progress2.progress(p, text=text),
    )
    progress2.empty()

    st.dataframe(unsup_df.style.format('{:.4f}').highlight_max(axis=0, subset=['Silhouette']), width='stretch')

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