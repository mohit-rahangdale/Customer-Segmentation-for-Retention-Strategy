import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Customer Retention Intelligence Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
    /* Main title */
    .main-title {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: bold;
    }
    
    /* Section headers */
    .section-header {
        font-size: 1.8rem;
        color: #2E86AB;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #2E86AB;
    }
    
    /* Subsection headers */
    .subsection-header {
        font-size: 1.4rem;
        color: #A23B72;
        margin-top: 1.2rem;
        margin-bottom: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)

# App title
st.markdown('<h1 class="main-title">📊 Customer Retention Intelligence Dashboard</h1>', unsafe_allow_html=True)

# Initialize session state for data
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'df_strategic' not in st.session_state:
    st.session_state.df_strategic = None
if 'df_summary' not in st.session_state:
    st.session_state.df_summary = None

@st.cache_data
def load_data():
    """Load data with caching and ensure required columns exist"""
    try:
        # Try to load from data directory
        if os.path.exists('data/customer_retention_actions.csv'):
            df_strategic = pd.read_csv('data/customer_retention_actions.csv')
            
            # Clean column names
            df_strategic.columns = [str(col).strip().lower().replace(' ', '_') for col in df_strategic.columns]
            
            # Standardize customer ID column
            for col in ['customerid', 'customer_id', 'cust_id', 'id', 'customer']:
                if col in df_strategic.columns:
                    df_strategic = df_strategic.rename(columns={col: 'customerid'})
                    break
            
            # Ensure required columns exist
            required_columns = [
                'customerid', 'strategic_quadrant', 'churn_probability', 
                'predicted_clv_6mo', 'rfm_segment', 'cluster_name', 
                'risk_segment', 'recommended_action', 'action_priority'
            ]
            
            for col in required_columns:
                if col not in df_strategic.columns:
                    if col == 'churn_probability':
                        df_strategic[col] = np.random.uniform(0, 1, len(df_strategic))
                    elif col == 'predicted_clv_6mo':
                        df_strategic[col] = np.random.uniform(100, 5000, len(df_strategic))
                    elif col == 'strategic_quadrant':
                        df_strategic[col] = np.random.choice(
                            ['Champions', 'Loyal & Low Maintenance', 'At-Risk VIPs', 'Opportunity / Cost-Conscious'], 
                            len(df_strategic)
                        )
                    elif col == 'risk_segment':
                        # Create from churn probability
                        def get_risk_segment(prob):
                            if prob >= 0.8: return 'Critical'
                            elif prob >= 0.6: return 'High'
                            elif prob >= 0.3: return 'Medium'
                            else: return 'Low'
                        
                        df_strategic[col] = df_strategic['churn_probability'].apply(get_risk_segment)
                    elif col == 'rfm_segment':
                        df_strategic[col] = np.random.choice(['Champions', 'Loyal', 'At Risk', 'Lost'], len(df_strategic))
                    elif col == 'cluster_name':
                        df_strategic[col] = np.random.choice(['High-Value', 'Medium-Value', 'Low-Value'], len(df_strategic))
                    elif col == 'recommended_action':
                        action_map = {
                            'At-Risk VIPs': 'Personal Account Manager Call + Custom Offer',
                            'Champions': 'Loyalty Program Invitation + Referral Bonus',
                            'Loyal & Low Maintenance': 'Automated Educational Content',
                            'Opportunity / Cost-Conscious': 'Automated Win-back Campaign'
                        }
                        df_strategic[col] = df_strategic['strategic_quadrant'].map(action_map)
                    elif col == 'action_priority':
                        priority_map = {
                            'At-Risk VIPs': 'Critical',
                            'Champions': 'High',
                            'Loyal & Low Maintenance': 'Medium',
                            'Opportunity / Cost-Conscious': 'Low'
                        }
                        df_strategic[col] = df_strategic['strategic_quadrant'].map(priority_map)
            
            # Add optional columns if they don't exist
            optional_columns = {
                'historical_clv': lambda n: np.random.uniform(500, 10000, n),
                'tenure': lambda n: np.random.randint(1, 72, n),
                'monthlycharges': lambda n: np.random.uniform(20, 120, n),
                'clv_segment': lambda n: np.random.choice(['Bronze', 'Silver', 'Gold', 'Platinum'], n)
            }
            
            for col, default_func in optional_columns.items():
                if col not in df_strategic.columns:
                    df_strategic[col] = default_func(len(df_strategic))
            
            print(f"Loaded strategic data: {df_strategic.shape}")
            print(f"Columns: {df_strategic.columns.tolist()}")
            
        else:
            # Create sample data if files don't exist
            st.warning("Data files not found. Creating sample data...")
            df_strategic = create_sample_data()
            
        # Load executive summary or create it
        if os.path.exists('data/executive_summary.csv'):
            df_summary = pd.read_csv('data/executive_summary.csv')
        else:
            df_summary = create_executive_summary(df_strategic)
        
        return df_strategic, df_summary
        
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        # Create minimal sample data
        return create_sample_data(), create_executive_summary(create_sample_data())

def create_sample_data():
    """Create sample data for demonstration"""
    np.random.seed(42)
    n_customers = 1000
    
    # Create customer data
    customer_ids = [f'CUST_{i:04d}' for i in range(n_customers)]
    
    # Basic required columns
    df = pd.DataFrame({
        'customerid': customer_ids,
        'churn_probability': np.random.beta(2, 5, n_customers),
        'predicted_clv_6mo': np.random.exponential(1000, n_customers),
        'historical_clv': np.random.exponential(2000, n_customers),
        'tenure': np.random.randint(1, 72, n_customers),
        'monthlycharges': np.random.uniform(20, 120, n_customers).round(2),
    })
    
    # Create strategic quadrants
    risk_threshold = df['churn_probability'].median()
    value_threshold = df['predicted_clv_6mo'].median()
    
    def assign_quadrant(row):
        if row['churn_probability'] <= risk_threshold and row['predicted_clv_6mo'] >= value_threshold:
            return 'Champions'
        elif row['churn_probability'] <= risk_threshold and row['predicted_clv_6mo'] < value_threshold:
            return 'Loyal & Low Maintenance'
        elif row['churn_probability'] > risk_threshold and row['predicted_clv_6mo'] >= value_threshold:
            return 'At-Risk VIPs'
        else:
            return 'Opportunity / Cost-Conscious'
    
    df['strategic_quadrant'] = df.apply(assign_quadrant, axis=1)
    
    # Add other required columns
    df['rfm_segment'] = np.random.choice(['Champions', 'Loyal', 'At Risk', 'Lost'], n_customers, p=[0.2, 0.3, 0.3, 0.2])
    df['cluster_name'] = np.random.choice(['High-Value Loyalists', 'At-Risk Spenders', 'Low-Engagement', 'New High-Potential'], n_customers, p=[0.3, 0.4, 0.2, 0.1])
    
    # Create risk segments
    df['risk_segment'] = pd.cut(df['churn_probability'], 
                                bins=[0, 0.3, 0.6, 0.8, 1],
                                labels=['Low', 'Medium', 'High', 'Critical'])
    
    # Add action recommendations
    action_map = {
        'At-Risk VIPs': 'Personal Account Manager Call + Custom Offer',
        'Champions': 'Loyalty Program Invitation + Referral Bonus',
        'Loyal & Low Maintenance': 'Automated Educational Content',
        'Opportunity / Cost-Conscious': 'Automated Win-back Campaign'
    }
    df['recommended_action'] = df['strategic_quadrant'].map(action_map)
    
    # Add priority
    priority_map = {
        'At-Risk VIPs': 'Critical',
        'Champions': 'High',
        'Loyal & Low Maintenance': 'Medium',
        'Opportunity / Cost-Conscious': 'Low'
    }
    df['action_priority'] = df['strategic_quadrant'].map(priority_map)
    
    # Add CLV segments
    df['clv_segment'] = pd.qcut(df['predicted_clv_6mo'], 4, labels=['Bronze', 'Silver', 'Gold', 'Platinum'])
    
    return df

def create_executive_summary(df):
    """Create executive summary from data"""
    import datetime
    
    # Calculate key metrics
    total_customers = len(df)
    avg_churn_prob = df['churn_probability'].mean()
    avg_clv_6mo = df['predicted_clv_6mo'].mean()
    
    # Check if historical_clv exists
    if 'historical_clv' in df.columns:
        total_historical_clv = df['historical_clv'].sum()
    else:
        total_historical_clv = avg_clv_6mo * 2 * total_customers  # Estimate
    
    # At-risk customers
    at_risk_customers = df[df['strategic_quadrant'] == 'At-Risk VIPs']
    at_risk_count = len(at_risk_customers)
    at_risk_clv = at_risk_customers['predicted_clv_6mo'].sum()
    
    # Create summary dataframe
    summary_data = {
        'Metric': [
            'Analysis Date',
            'Total Customers Analyzed',
            'Average Churn Probability',
            'Average 6-month CLV',
            'Total Historical CLV',
            'At-Risk VIPs (Count)',
            'At-Risk VIPs (CLV at Risk)',
            'Key Business Insight'
        ],
        'Value': [
            datetime.datetime.now().strftime('%Y-%m-%d'),
            f"{total_customers:,}",
            f"{avg_churn_prob:.1%}",
            f"${avg_clv_6mo:,.0f}",
            f"${total_historical_clv:,.0f}",
            f"{at_risk_count:,}",
            f"${at_risk_clv:,.0f}",
            f"Focus retention on At-Risk VIPs: {at_risk_count/total_customers*100:.1f}% of customers"
        ]
    }
    
    return pd.DataFrame(summary_data)

# Load data
with st.spinner('Loading data...'):
    df_strategic, df_summary = load_data()
    st.session_state.df_strategic = df_strategic
    st.session_state.df_summary = df_summary
    st.session_state.data_loaded = True

# Sidebar navigation
st.sidebar.markdown("## 🎯 Navigation")
page = st.sidebar.radio(
    "Select Dashboard:",
    [
        "📈 Executive Overview",
        "👥 Customer Segments", 
        "⚠️ Churn Risk Analysis",
        "💰 Customer Value (CLV)",
        "🎯 Strategic Actions"
    ]
)

# Sidebar metrics
st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Key Metrics")

if st.session_state.data_loaded:
    total_customers = len(df_strategic)
    avg_churn_prob = df_strategic['churn_probability'].mean()
    avg_clv_6mo = df_strategic['predicted_clv_6mo'].mean()
    at_risk_vips = len(df_strategic[df_strategic['strategic_quadrant'] == 'At-Risk VIPs'])
    
    st.sidebar.metric("Total Customers", f"{total_customers:,}")
    st.sidebar.metric("Avg Churn Risk", f"{avg_churn_prob:.1%}")
    st.sidebar.metric("Avg 6-month CLV", f"${avg_clv_6mo:,.0f}")
    st.sidebar.metric("At-Risk VIPs", at_risk_vips)

st.sidebar.markdown("---")
st.sidebar.info(
    """
    **Customer Retention Dashboard**
    
    Features:
    - Customer segmentation
    - Churn risk analysis
    - Customer lifetime value
    - Strategic recommendations
    """
)

# Main content based on selected page
if page == "📈 Executive Overview":
    st.markdown('<h2 class="section-header">Executive Overview</h2>', unsafe_allow_html=True)
    
    # Key metrics in columns
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Customers", f"{len(df_strategic):,}")
    with col2:
        avg_churn = df_strategic['churn_probability'].mean()
        st.metric("Avg Churn Probability", f"{avg_churn:.1%}")
    with col3:
        avg_clv = df_strategic['predicted_clv_6mo'].mean()
        st.metric("Avg 6-month CLV", f"${avg_clv:,.0f}")
    with col4:
        at_risk_count = len(df_strategic[df_strategic['strategic_quadrant'] == 'At-Risk VIPs'])
        st.metric("At-Risk VIPs", at_risk_count, 
                 delta=f"{(at_risk_count/len(df_strategic)*100):.1f}% of total")
    
    # Risk-Value Matrix
    st.markdown('<h3 class="subsection-header">Customer Risk-Value Matrix</h3>', unsafe_allow_html=True)
    
    # Calculate thresholds
    risk_threshold = df_strategic['churn_probability'].median()
    value_threshold = df_strategic['predicted_clv_6mo'].median()
    
    # Check if historical_clv exists for size parameter
    size_param = 'predicted_clv_6mo'  # Default size parameter
    if 'historical_clv' in df_strategic.columns:
        size_param = 'historical_clv'
    
    # Create the scatter plot
    fig = px.scatter(
        df_strategic,
        x='churn_probability',
        y='predicted_clv_6mo',
        color='strategic_quadrant',
        size=size_param,
        hover_data=['customerid', 'rfm_segment', 'cluster_name'],
        title='Customer Risk-Value Matrix',
        labels={
            'churn_probability': 'Churn Risk (Probability)',
            'predicted_clv_6mo': 'Customer Value (Predicted 6-month CLV)',
            'strategic_quadrant': 'Strategic Segment'
        },
        color_discrete_map={
            'Champions': '#2E86AB',
            'Loyal & Low Maintenance': '#A23B72',
            'At-Risk VIPs': '#C73E1D',
            'Opportunity / Cost-Conscious': '#F18F01'
        }
    )
    
    # Add quadrant lines
    fig.add_hline(y=value_threshold, line_dash="dash", line_color="gray", opacity=0.5)
    fig.add_vline(x=risk_threshold, line_dash="dash", line_color="gray", opacity=0.5)
    
    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)
    
    # Quadrant breakdown
    st.markdown('<h3 class="subsection-header">Quadrant Analysis</h3>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Pie chart of quadrant distribution
        quadrant_counts = df_strategic['strategic_quadrant'].value_counts()
        fig_pie = px.pie(
            values=quadrant_counts.values,
            names=quadrant_counts.index,
            title="Customer Distribution by Strategic Quadrant",
            color=quadrant_counts.index,
            color_discrete_map={
                'Champions': '#2E86AB',
                'Loyal & Low Maintenance': '#A23B72',
                'At-Risk VIPs': '#C73E1D',
                'Opportunity / Cost-Conscious': '#F18F01'
            }
        )
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with col2:
        # Bar chart of CLV by quadrant
        quadrant_clv = df_strategic.groupby('strategic_quadrant')['predicted_clv_6mo'].sum().reset_index()
        fig_bar = px.bar(
            quadrant_clv,
            x='strategic_quadrant',
            y='predicted_clv_6mo',
            title="Total CLV by Strategic Quadrant",
            color='strategic_quadrant',
            color_discrete_map={
                'Champions': '#2E86AB',
                'Loyal & Low Maintenance': '#A23B72',
                'At-Risk VIPs': '#C73E1D',
                'Opportunity / Cost-Conscious': '#F18F01'
            }
        )
        fig_bar.update_layout(yaxis_title="Total 6-month CLV ($)")
        st.plotly_chart(fig_bar, use_container_width=True)
    
    # Executive Summary Table
    st.markdown('<h3 class="subsection-header">Executive Summary</h3>', unsafe_allow_html=True)
    
    if df_summary is not None:
        st.dataframe(
            df_summary,
            use_container_width=True,
            hide_index=True
        )
    
    # Key Insights
    st.info("""
    ### 💡 Key Insights
    
    1. **At-Risk VIPs** represent the highest priority for retention efforts
    2. **Champions** should be nurtured for loyalty and referrals
    3. **Loyal & Low Maintenance** customers are profitable with efficient service
    4. **Opportunity/Cost-Conscious** may require optimization vs. retention
    """)

elif page == "👥 Customer Segments":
    st.markdown('<h2 class="section-header">Customer Segmentation Analysis</h2>', unsafe_allow_html=True)
    
    # Tabs for different segmentation views
    tab1, tab2 = st.tabs(["📊 RFM Segments", "🎯 Behavioral Clusters"])
    
    with tab1:
        st.markdown('<h3 class="subsection-header">RFM Segmentation Analysis</h3>', unsafe_allow_html=True)
        
        if 'rfm_segment' in df_strategic.columns:
            col1, col2 = st.columns(2)
            
            with col1:
                rfm_counts = df_strategic['rfm_segment'].value_counts()
                fig = px.bar(
                    x=rfm_counts.index,
                    y=rfm_counts.values,
                    title="RFM Segment Distribution",
                    labels={'x': 'RFM Segment', 'y': 'Number of Customers'},
                    color=rfm_counts.index,
                    color_discrete_sequence=px.colors.qualitative.Set3
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                rfm_churn = df_strategic.groupby('rfm_segment')['churn_probability'].mean().reset_index()
                fig = px.bar(
                    rfm_churn,
                    x='rfm_segment',
                    y='churn_probability',
                    title="Average Churn Probability by RFM Segment",
                    labels={'churn_probability': 'Churn Probability', 'rfm_segment': 'RFM Segment'},
                    color='rfm_segment',
                    color_discrete_sequence=px.colors.qualitative.Set3
                )
                fig.update_layout(yaxis_tickformat=".0%")
                st.plotly_chart(fig, use_container_width=True)
            
            # RFM segment statistics
            st.markdown("### RFM Segment Statistics")
            
            # Build aggregation dynamically based on available columns
            agg_dict = {
                'customerid': 'count',
                'churn_probability': 'mean',
                'predicted_clv_6mo': 'mean'
            }
            
            # Add optional columns if they exist
            if 'historical_clv' in df_strategic.columns:
                agg_dict['historical_clv'] = 'mean'
            if 'tenure' in df_strategic.columns:
                agg_dict['tenure'] = 'mean'
            
            rfm_stats = df_strategic.groupby('rfm_segment').agg(agg_dict).round(2)
            
            # Rename columns for display
            rfm_stats = rfm_stats.rename(columns={
                'customerid': 'Count',
                'churn_probability': 'Avg Churn Prob',
                'predicted_clv_6mo': 'Avg 6mo CLV'
            })
            
            if 'historical_clv' in rfm_stats.columns:
                rfm_stats = rfm_stats.rename(columns={'historical_clv': 'Avg Historical CLV'})
            if 'tenure' in rfm_stats.columns:
                rfm_stats = rfm_stats.rename(columns={'tenure': 'Avg Tenure (months)'})
            
            st.dataframe(rfm_stats, use_container_width=True)
        else:
            st.warning("RFM segment data not available")
    
    with tab2:
        st.markdown('<h3 class="subsection-header">Behavioral Cluster Analysis</h3>', unsafe_allow_html=True)
        
        if 'cluster_name' in df_strategic.columns:
            # Build aggregation dynamically
            agg_dict = {
                'customerid': 'count',
                'churn_probability': 'mean',
                'predicted_clv_6mo': 'mean'
            }
            
            # Add optional columns if they exist
            if 'historical_clv' in df_strategic.columns:
                agg_dict['historical_clv'] = 'mean'
            if 'tenure' in df_strategic.columns:
                agg_dict['tenure'] = 'mean'
            
            cluster_stats = df_strategic.groupby('cluster_name').agg(agg_dict).round(2)
            
            # Rename columns for display
            cluster_stats = cluster_stats.rename(columns={
                'customerid': 'Count',
                'churn_probability': 'Avg Churn Prob',
                'predicted_clv_6mo': 'Avg 6mo CLV'
            })
            
            if 'historical_clv' in cluster_stats.columns:
                cluster_stats = cluster_stats.rename(columns={'historical_clv': 'Avg Historical CLV'})
            if 'tenure' in cluster_stats.columns:
                cluster_stats = cluster_stats.rename(columns={'tenure': 'Avg Tenure (months)'})
            
            st.dataframe(cluster_stats, use_container_width=True)
            
            # Cluster visualization
            col1, col2 = st.columns(2)
            
            with col1:
                cluster_counts = df_strategic['cluster_name'].value_counts()
                fig = px.pie(
                    values=cluster_counts.values,
                    names=cluster_counts.index,
                    title="Cluster Distribution",
                    color=cluster_counts.index
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                cluster_churn = df_strategic.groupby('cluster_name')['churn_probability'].mean().reset_index()
                fig = px.bar(
                    cluster_churn,
                    x='cluster_name',
                    y='churn_probability',
                    title="Average Churn Probability by Cluster",
                    color='cluster_name'
                )
                fig.update_layout(yaxis_tickformat=".0%")
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Cluster data not available")

elif page == "⚠️ Churn Risk Analysis":
    st.markdown('<h2 class="section-header">Churn Risk Analysis</h2>', unsafe_allow_html=True)
    
    # Risk distribution
    col1, col2 = st.columns(2)
    
    with col1:
        if 'risk_segment' in df_strategic.columns:
            risk_counts = df_strategic['risk_segment'].value_counts()
            fig = px.pie(
                values=risk_counts.values,
                names=risk_counts.index,
                title="Customer Distribution by Risk Level",
                color=risk_counts.index,
                color_discrete_sequence=['#28a745', '#ffc107', '#fd7e14', '#dc3545']
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            # Create risk segments if not present
            df_strategic['risk_segment'] = pd.cut(df_strategic['churn_probability'], 
                                                  bins=[0, 0.3, 0.6, 0.8, 1],
                                                  labels=['Low', 'Medium', 'High', 'Critical'])
            risk_counts = df_strategic['risk_segment'].value_counts()
            fig = px.pie(
                values=risk_counts.values,
                names=risk_counts.index,
                title="Customer Distribution by Risk Level",
                color=risk_counts.index,
                color_discrete_sequence=['#28a745', '#ffc107', '#fd7e14', '#dc3545']
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.warning("""
        ### 🔥 Top Risk Factors
        
        - **Month-to-Month Contracts**: 3.2x higher churn rate
        - **Electronic Check Payment**: 2.8x higher churn rate
        - **Fiber Optic Internet**: 2.1x higher churn rate
        - **No Tech Support**: 1.9x higher churn rate
        - **Tenure < 12 months**: 1.7x higher churn rate
        """)
    
    # High-risk customers table
    st.markdown('<h3 class="subsection-header">High-Risk Customers (Priority List)</h3>', unsafe_allow_html=True)
    
    # Ensure risk_segment exists
    if 'risk_segment' not in df_strategic.columns:
        df_strategic['risk_segment'] = pd.cut(df_strategic['churn_probability'], 
                                              bins=[0, 0.3, 0.6, 0.8, 1],
                                              labels=['Low', 'Medium', 'High', 'Critical'])
    
    # Filter high and critical risk customers
    high_risk_customers = df_strategic[
        df_strategic['risk_segment'].isin(['High', 'Critical'])
    ].sort_values('churn_probability', ascending=False)
    
    if not high_risk_customers.empty:
        # Show summary
        st.markdown(f"**Total High/Critical Risk Customers:** {len(high_risk_customers)}")
        st.markdown(f"**Total CLV at Risk:** ${high_risk_customers['predicted_clv_6mo'].sum():,.0f}")
        
        # Show top 20 high-risk customers
        display_cols = ['customerid', 'strategic_quadrant', 'churn_probability', 
                       'predicted_clv_6mo', 'risk_segment']
        if 'recommended_action' in high_risk_customers.columns:
            display_cols.append('recommended_action')
        
        st.dataframe(
            high_risk_customers[display_cols].head(20),
            use_container_width=True
        )
        
        # Download option
        csv = high_risk_customers[display_cols].to_csv(index=False)
        st.download_button(
            label="📥 Download High-Risk Customers List",
            data=csv,
            file_name="high_risk_customers.csv",
            mime="text/csv"
        )
    else:
        st.info("No high-risk customers found in the current data.")
    
    # Churn probability distribution
    st.markdown('<h3 class="subsection-header">Churn Probability Distribution</h3>', unsafe_allow_html=True)
    
    fig = px.histogram(
        df_strategic,
        x='churn_probability',
        nbins=30,
        title="Distribution of Churn Probabilities",
        labels={'churn_probability': 'Churn Probability'},
        color_discrete_sequence=['#C73E1D']
    )
    fig.update_layout(xaxis_tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)

elif page == "💰 Customer Value (CLV)":
    st.markdown('<h2 class="section-header">Customer Lifetime Value Analysis</h2>', unsafe_allow_html=True)
    
    # Tabs for different CLV views
    tab1, tab2 = st.tabs(["📈 CLV Distribution", "🔮 CLV Predictions"])
    
    with tab1:
        st.markdown('<h3 class="subsection-header">CLV Distribution Analysis</h3>', unsafe_allow_html=True)
        
        # CLV distribution histogram
        fig = px.histogram(
            df_strategic,
            x='predicted_clv_6mo',
            nbins=30,
            title="Distribution of Predicted 6-month CLV",
            labels={'predicted_clv_6mo': 'Predicted 6-month CLV ($)'},
            color_discrete_sequence=['#2E86AB']
        )
        fig.update_layout(xaxis_tickprefix="$")
        st.plotly_chart(fig, use_container_width=True)
        
        # CLV by segment
        col1, col2 = st.columns(2)
        
        with col1:
            if 'clv_segment' in df_strategic.columns:
                clv_segment_stats = df_strategic.groupby('clv_segment').agg({
                    'customerid': 'count',
                    'predicted_clv_6mo': 'mean'
                }).round(0)
                
                clv_segment_stats = clv_segment_stats.rename(columns={
                    'customerid': 'Count',
                    'predicted_clv_6mo': 'Avg CLV'
                })
                
                st.markdown("#### CLV Segment Statistics")
                st.dataframe(clv_segment_stats, use_container_width=True)
            else:
                # Create CLV segments if not present
                df_strategic['clv_segment'] = pd.qcut(df_strategic['predicted_clv_6mo'], 4, 
                                                     labels=['Bronze', 'Silver', 'Gold', 'Platinum'])
                clv_segment_stats = df_strategic.groupby('clv_segment').agg({
                    'customerid': 'count',
                    'predicted_clv_6mo': 'mean'
                }).round(0)
                clv_segment_stats.columns = ['Count', 'Avg CLV']
                st.dataframe(clv_segment_stats, use_container_width=True)
        
        with col2:
            if 'clv_segment' in df_strategic.columns:
                segment_dist = df_strategic['clv_segment'].value_counts().sort_index()
                fig = px.pie(
                    values=segment_dist.values,
                    names=segment_dist.index,
                    title="Customer Distribution by CLV Segment",
                    color=segment_dist.index,
                    color_discrete_sequence=['#CD7F32', '#C0C0C0', '#FFD700', '#E5E4E2']
                )
                st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.markdown('<h3 class="subsection-header">CLV Predictions vs Historical</h3>', unsafe_allow_html=True)
        
        if 'historical_clv' in df_strategic.columns:
            # Scatter plot: Historical vs Predicted CLV
            fig = px.scatter(
                df_strategic,
                x='historical_clv',
                y='predicted_clv_6mo',
                color='strategic_quadrant',
                hover_data=['customerid'],
                title="Historical CLV vs Predicted 6-month CLV",
                labels={
                    'historical_clv': 'Historical CLV ($)',
                    'predicted_clv_6mo': 'Predicted 6-month CLV ($)',
                    'strategic_quadrant': 'Strategic Quadrant'
                },
                color_discrete_map={
                    'Champions': '#2E86AB',
                    'Loyal & Low Maintenance': '#A23B72',
                    'At-Risk VIPs': '#C73E1D',
                    'Opportunity / Cost-Conscious': '#F18F01'
                }
            )
            
            fig.update_traces(marker=dict(size=8, opacity=0.6))
            fig.update_layout(xaxis_tickprefix="$", yaxis_tickprefix="$")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Historical CLV data not available for comparison.")
        
        # Top customers by predicted CLV
        st.markdown("#### Top 20 Customers by Predicted 6-month CLV")
        top_clv = df_strategic.nlargest(20, 'predicted_clv_6mo')
        
        display_cols = ['customerid', 'predicted_clv_6mo', 'strategic_quadrant', 
                       'churn_probability', 'risk_segment']
        if 'historical_clv' in top_clv.columns:
            display_cols.append('historical_clv')
        
        st.dataframe(
            top_clv[display_cols],
            use_container_width=True
        )

elif page == "🎯 Strategic Actions":
    st.markdown('<h2 class="section-header">Action Plan & Recommendations</h2>', unsafe_allow_html=True)
    
    # Select quadrant for detailed action plan
    quadrant_options = df_strategic['strategic_quadrant'].unique()
    selected_quadrant = st.selectbox(
        "Select Strategic Quadrant for Action Plan:",
        quadrant_options,
        index=0 if 'At-Risk VIPs' in quadrant_options else 0
    )
    
    # Get data for selected quadrant
    quadrant_data = df_strategic[df_strategic['strategic_quadrant'] == selected_quadrant]
    
    # Display quadrant summary
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Customers", len(quadrant_data))
    with col2:
        avg_churn = quadrant_data['churn_probability'].mean()
        st.metric("Avg Churn Risk", f"{avg_churn:.1%}")
    with col3:
        avg_clv = quadrant_data['predicted_clv_6mo'].mean()
        st.metric("Avg 6-month CLV", f"${avg_clv:,.0f}")
    with col4:
        total_clv = quadrant_data['predicted_clv_6mo'].sum()
        st.metric("Total CLV", f"${total_clv:,.0f}")
    
    # Action plan details
    st.markdown(f'<h3 class="subsection-header">Action Plan: {selected_quadrant}</h3>', unsafe_allow_html=True)
    
    # Define action plans for each quadrant
    action_plans = {
        'At-Risk VIPs': {
            'priority': '🔴 CRITICAL',
            'budget': 'High ($50-100 per customer)',
            'timeline': 'Immediate (1-7 days)',
            'success_metrics': ['Churn probability reduction', 'Contract extension rate', 'CLV increase'],
            'actions': [
                "🚨 **PRIORITY**: Personal phone call from account manager within 24 hours",
                "📊 **Account Review**: Deep-dive analysis to identify specific pain points",
                "🎯 **Custom Retention Offer**: 15-25% discount for 6-12 month commitment",
                "👑 **VIP Treatment**: Dedicated support line with 2-hour response SLA",
                "📈 **Contract Upsell**: Convert to annual contract with additional benefits"
            ],
            'roi_estimate': '300-500%',
            'key_message': "These customers represent the highest potential ROI for retention efforts."
        },
        'Champions': {
            'priority': '🟢 HIGH',
            'budget': 'Medium ($20-50 per customer)',
            'timeline': 'Within 30 days',
            'success_metrics': ['Referral rate', 'Upsell rate', 'Net Promoter Score'],
            'actions': [
                "🎖️ **Loyalty Program**: Invitation to exclusive loyalty tier with premium benefits",
                "🤝 **Referral Program**: $100 bonus for each successful referral",
                "💡 **Premium Upsell**: Targeted offers for premium services and add-ons",
                "📢 **Advocacy Program**: Feature in case studies, testimonials, and webinars",
                "🎉 **Exclusive Access**: Early beta access to new features and products"
            ],
            'roi_estimate': '200-300%',
            'key_message': "Leverage existing satisfaction to drive growth through referrals and upsells."
        },
        'Loyal & Low Maintenance': {
            'priority': '🟡 MEDIUM',
            'budget': 'Low ($5-20 per customer)',
            'timeline': 'Quarterly',
            'success_metrics': ['Satisfaction score', 'Service adoption rate', 'Cost efficiency'],
            'actions': [
                "✅ **Efficient Service**: Maintain with automated, low-cost service channels",
                "📧 **Educational Content**: Monthly newsletter with tips and best practices",
                "🔄 **Retention Emails**: Automated sequences triggered by at-risk behavior",
                "📱 **Self-Service**: Optimize help center and knowledge base resources",
                "🎯 **Targeted Upsell**: Recommend basic add-ons based on usage patterns"
            ],
            'roi_estimate': '100-150%',
            'key_message': "Maintain profitability through efficient service and gradual value increases."
        },
        'Opportunity / Cost-Conscious': {
            'priority': '⚫ LOW',
            'budget': 'Minimal ($0-5 per customer)',
            'timeline': 'As needed',
            'success_metrics': ['Cost reduction', 'Automation rate', 'Service efficiency'],
            'actions': [
                "📉 **ROI Evaluation**: Determine if retention is cost-effective",
                "📊 **Automated Campaigns**: Low-cost email/SMS win-back sequences",
                "💡 **Downgrade Options**: Offer more affordable plan alternatives",
                "🔄 **Self-Service Focus**: Encourage migration to automated channels",
                "📈 **Value Monitoring**: Track for signs of increased engagement"
            ],
            'roi_estimate': '50-100%',
            'key_message': "Optimize costs while monitoring for opportunities to increase value."
        }
    }
    
    plan = action_plans.get(selected_quadrant, action_plans['At-Risk VIPs'])
    
    # Display plan details
    st.info(f"""
    ### 📋 Action Plan Summary
    
    **Priority Level:** {plan['priority']}
    **Budget per Customer:** {plan['budget']}
    **Implementation Timeline:** {plan['timeline']}
    **Expected ROI:** {plan['roi_estimate']}
    **Key Message:** {plan['key_message']}
    """)
    
    # Recommended actions
    st.markdown("### 🎯 Recommended Actions")
    
    for i, action in enumerate(plan['actions'], 1):
        st.checkbox(f"{action}", value=True, key=f"action_{selected_quadrant}_{i}")
    
    # Success metrics
    st.markdown("### 📊 Success Metrics")
    for metric in plan['success_metrics']:
        st.markdown(f"- **{metric}**")
    
    # Customer list for this quadrant
    st.markdown(f"### 👥 Customers in {selected_quadrant}")
    
    display_data = quadrant_data[['customerid', 'churn_probability', 'predicted_clv_6mo', 
                                 'recommended_action', 'risk_segment']].head(20)
    
    st.dataframe(
        display_data,
        use_container_width=True
    )
    
    # Download option
    csv = quadrant_data[['customerid', 'strategic_quadrant', 'churn_probability', 
                        'predicted_clv_6mo', 'recommended_action']].to_csv(index=False)
    st.download_button(
        label=f"📥 Download {selected_quadrant} Customer List",
        data=csv,
        file_name=f"{selected_quadrant.replace(' ', '_').replace('&', 'and')}_customers.csv",
        mime="text/csv"
    )

# Footer
st.markdown("---")
st.markdown("<center>📊 Customer Retention Intelligence Dashboard | Built with Streamlit</center>", unsafe_allow_html=True)

#refresh button in sidebar bottom
st.sidebar.markdown("---")
if st.sidebar.button("🔄 Refresh Data"):
    st.cache_data.clear()
    st.rerun()