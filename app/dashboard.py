"""
SkillRoute AI: Streamlit Dashboard

Interactive dashboard visualizing skill gaps, recommendations, and simulation results.
Run with: streamlit run app/dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# Page config
st.set_page_config(
    page_title="SkillRoute AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    .section-header {
        border-bottom: 3px solid #1f77b4;
        padding-bottom: 10px;
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    """Load all datasets from raw and processed folders."""
    try:
        # Raw data
        agents = pd.read_csv("data/raw/agents.csv")
        agent_skills = pd.read_csv("data/raw/agent_skills.csv")
        cases = pd.read_csv("data/raw/cases.csv")
        demand_forecast = pd.read_csv("data/raw/demand_forecast.csv")
        training_catalog = pd.read_csv("data/raw/training_catalog.csv")
        historical_routing = pd.read_csv("data/raw/historical_routing.csv")

        # Processed data
        skill_gaps = pd.read_csv("data/processed/skill_gaps.csv")
        training_recs = pd.read_csv("data/processed/training_recommendations.csv")
        case_routing = pd.read_csv("data/processed/case_routing_recommendations.csv")
        simulation = pd.read_csv("data/processed/simulation_results.csv")

        return {
            'agents': agents,
            'agent_skills': agent_skills,
            'cases': cases,
            'demand_forecast': demand_forecast,
            'training_catalog': training_catalog,
            'historical_routing': historical_routing,
            'skill_gaps': skill_gaps,
            'training_recs': training_recs,
            'case_routing': case_routing,
            'simulation': simulation
        }
    except FileNotFoundError as e:
        st.error(f"Error loading data: {e}")
        st.info("Please run the data generation and analysis scripts first:")
        st.code("""
python src/generate_synthetic_data.py
python src/skill_gap_analysis.py
python src/recommend_skills.py
python src/route_cases.py
python src/evaluate_simulation.py
        """)
        return None


def render_header():
    """Render dashboard header."""
    col1, col2 = st.columns([3, 1])
    with col1:
        st.title("🎯 SkillRoute AI")
        st.write("### Workforce Skill Recommendation & Case Routing System")
    with col2:
        st.write(f"**Last Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}")


def render_overview(data):
    """Render project overview section."""
    st.markdown("## 📋 Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="Total Agents",
            value=len(data['agents']),
            delta=f"{data['agents']['avg_csat'].mean():.2f}★ avg CSAT"
        )

    with col2:
        st.metric(
            label="Open Cases",
            value=(data['cases']['case_status'] == 'open').sum(),
            delta=f"{(data['cases']['case_status'] == 'open').sum() / len(data['cases']) * 100:.1f}% of total"
        )

    with col3:
        st.metric(
            label="Skills Available",
            value=len(data['training_catalog']),
            delta=f"{data['agent_skills'].groupby('agent_id').size().mean():.1f} skills/agent avg"
        )

    with col4:
        st.metric(
            label="Forecast Period",
            value="12 Weeks",
            delta=f"{data['demand_forecast']['capacity_gap'].sum():.0f} total gap"
        )

    st.write("""
    **Business Goal:** SkillRoute AI helps workforce planners:
    1. **Identify skill shortages** ahead of time
    2. **Recommend training** for agents to fill gaps
    3. **Route cases optimally** to the best-fit agents
    4. **Measure impact** of recommendations before implementation

    This MVP demonstrates a complete decision-support system with interpretable, transparent recommendations.
    """)


def render_skill_gaps(data):
    """Render skill gap analysis section."""
    st.markdown("## 🔍 Skill Gap Analysis")

    st.write("""
    **What this shows:** Demand forecast vs. current agent capacity for each skill over 12 weeks.
    A skill has a "gap" when predicted case volume exceeds what current agents can handle.
    """)

    # Filter by skill
    selected_skills = st.multiselect(
        "Filter by skill:",
        options=sorted(data['skill_gaps']['skill'].unique()),
        default=sorted(data['skill_gaps']['skill'].unique())[:5],
        key="skill_filter_gaps"
    )

    filtered_gaps = data['skill_gaps'][data['skill_gaps']['skill'].isin(selected_skills)]

    # Chart 1: Capacity Gap by Skill (Week 12)
    week12_data = filtered_gaps[filtered_gaps['forecast_week'] == 'W12'].sort_values('capacity_gap', ascending=True)

    fig1 = go.Figure(data=[
        go.Bar(
            x=week12_data['capacity_gap'],
            y=week12_data['skill'],
            orientation='h',
            marker=dict(color=week12_data['capacity_gap'], colorscale='RdYlGn_r', showscale=True),
            text=week12_data['capacity_gap'].round(0),
            textposition='auto'
        )
    ])
    fig1.update_layout(
        title="Capacity Gap by Skill (Week 12 Forecast)",
        xaxis_title="Capacity Gap (negative = surplus)",
        yaxis_title="Skill",
        height=400,
        showlegend=False
    )
    st.plotly_chart(fig1, use_container_width=True)

    # Chart 2: Gap Severity Over Time
    gap_severity_by_week = filtered_gaps.groupby('forecast_week')['gap_severity'].mean()

    fig2 = px.line(
        x=gap_severity_by_week.index,
        y=gap_severity_by_week.values,
        title="Average Gap Severity Over 12 Weeks",
        labels={'x': 'Forecast Week', 'y': 'Gap Severity (0-1)'},
        markers=True
    )
    fig2.update_layout(height=400)
    st.plotly_chart(fig2, use_container_width=True)

    # Table: Detailed skill gap data
    with st.expander("📊 Detailed Skill Gap Data"):
        st.dataframe(
            filtered_gaps.sort_values('gap_severity', ascending=False)[
                ['skill', 'forecast_week', 'predicted_case_volume', 'current_skill_capacity', 'gap_severity']
            ],
            use_container_width=True,
            hide_index=True
        )


def render_training_recommendations(data):
    """Render training recommendations section."""
    st.markdown("## 👨‍🎓 Training Recommendations")

    st.write("""
    **What this shows:** Which agents should be trained on which skills to close skill gaps.
    Recommendations are scored based on:
    - **Demand importance** (35%) — how badly the skill is needed
    - **Related skills** (25%) — does agent have similar skills?
    - **Agent performance** (20%) — CSAT, success rate, tenure
    - **Training effort** (20% penalty) — how long/hard to train?

    Higher score = higher priority for training.
    """)

    col1, col2 = st.columns(2)

    with col1:
        selected_agent_for_recs = st.selectbox(
            "Select agent to see recommendations:",
            options=sorted(data['training_recs']['agent_id'].unique()),
            format_func=lambda x: f"{x} - {data['training_recs'][data['training_recs']['agent_id']==x]['agent_name'].iloc[0]}"
        )

    with col2:
        min_score = st.slider(
            "Minimum training score:",
            min_value=0.0,
            max_value=1.0,
            value=0.1,
            step=0.05
        )

    # Filter by agent
    agent_recs = data['training_recs'][
        (data['training_recs']['agent_id'] == selected_agent_for_recs) &
        (data['training_recs']['training_score'] >= min_score)
    ].sort_values('training_score', ascending=False)

    if len(agent_recs) > 0:
        st.success(f"✓ {len(agent_recs)} recommended skills for {agent_recs.iloc[0]['agent_name']}")

        col1, col2 = st.columns(2)

        with col1:
            # Chart: Top skills for agent
            top_recs = agent_recs.head(10)
            fig = px.bar(
                x=top_recs['training_score'],
                y=top_recs['skill'],
                orientation='h',
                title=f"Top Skills to Train: {agent_recs.iloc[0]['agent_name']}",
                labels={'x': 'Training Score', 'y': 'Skill'}
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            # Table: Skills with details
            st.dataframe(
                agent_recs[['skill', 'training_score', 'reason']].head(10),
                use_container_width=True,
                hide_index=True,
                column_config={
                    'training_score': st.column_config.ProgressColumn('Score', min_value=0, max_value=1),
                }
            )
    else:
        st.info("No recommendations found for this agent with the selected score threshold.")

    # Top 10 recommendations across all agents
    st.markdown("### 🏆 Top 10 Overall Recommendations")
    top_overall = data['training_recs'].nlargest(10, 'training_score')
    st.dataframe(
        top_overall[['agent_id', 'agent_name', 'skill', 'training_score', 'reason']],
        use_container_width=True,
        hide_index=True,
        column_config={
            'training_score': st.column_config.ProgressColumn('Score', min_value=0, max_value=1),
        }
    )


def render_case_routing(data):
    """Render case routing recommendations section."""
    st.markdown("## 🚀 Case Routing Recommendations")

    st.write("""
    **What this shows:** For each open case, the top 3 recommended agents ranked by routing score.
    Recommendations consider:
    - **Skill match** (40%) — does agent have the required skill?
    - **Proficiency** (25%) — how good is the agent at this skill?
    - **Availability** (15%) — is agent available and not overloaded?
    - **CSAT** (10%) — customer satisfaction rating
    - **Workload penalty** (10%) — penalizes overloaded agents

    Higher score = better agent for this case.
    """)

    # Filters
    col1, col2, col3 = st.columns(3)

    with col1:
        selected_case = st.selectbox(
            "Select a case:",
            options=sorted(data['case_routing']['case_id'].unique()),
            key="case_routing_select"
        )

    with col2:
        selected_priority = st.multiselect(
            "Filter by priority:",
            options=['low', 'medium', 'high', 'critical'],
            default=['low', 'medium', 'high', 'critical'],
            key="priority_filter_routing"
        )

    with col3:
        selected_skill_routing = st.multiselect(
            "Filter by skill:",
            options=sorted(data['case_routing']['required_skill'].unique()),
            default=sorted(data['case_routing']['required_skill'].unique())[:5],
            key="skill_filter_routing"
        )

    # Get case details
    case_details = data['case_routing'][data['case_routing']['case_id'] == selected_case]

    if len(case_details) > 0:
        case_info = case_details.iloc[0]
        case_full = data['cases'][data['cases']['case_id'] == selected_case].iloc[0]

        # Display case info
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Case ID", selected_case)
        with col2:
            st.metric("Skill Required", case_info['required_skill'])
        with col3:
            st.metric("Priority", case_info['case_priority'].upper())
        with col4:
            st.metric("Customer Segment", case_full['customer_segment'])

        st.markdown("---")
        st.markdown("### Top 3 Recommended Agents")

        # Show top 3
        top3 = case_details.sort_values('rank')
        for idx, (_, agent_row) in enumerate(top3.iterrows(), 1):
            with st.container():
                col1, col2 = st.columns([1, 3])
                with col1:
                    st.markdown(f"### Rank {idx}")
                with col2:
                    st.markdown(f"""
                    **{agent_row['agent_name']}** ({agent_row['agent_id']})

                    **Routing Score:** {agent_row['routing_score']:.3f}

                    **Reasons:** {agent_row['reason']}
                    """)

                # Score breakdown
                col1, col2, col3, col4, col5 = st.columns(5)
                with col1:
                    st.metric("Skill Match", f"{agent_row['skill_match']:.2f}")
                with col2:
                    st.metric("Proficiency", f"{agent_row['proficiency']:.2f}")
                with col3:
                    st.metric("Availability", f"{agent_row['availability']:.2f}")
                with col4:
                    st.metric("CSAT", f"{agent_row['csat']:.2f}")
                with col5:
                    st.metric("Workload Penalty", f"{agent_row['workload_penalty']:.2f}")

                st.divider()

    # Overall statistics
    st.markdown("### 📈 Overall Routing Statistics")

    col1, col2, col3 = st.columns(3)

    rank1_data = data['case_routing'][data['case_routing']['rank'] == 1]
    with col1:
        st.metric(
            "Avg Rank 1 Score",
            f"{rank1_data['routing_score'].mean():.3f}",
            delta=f"{rank1_data['routing_score'].std():.3f} std dev"
        )

    with col2:
        st.metric(
            "Cases with Skill Expert",
            f"{(rank1_data['skill_match'] == 1.0).sum()}",
            delta=f"{(rank1_data['skill_match'] == 1.0).sum() / len(rank1_data) * 100:.1f}%"
        )

    with col3:
        st.metric(
            "Avg Available Agents",
            f"{rank1_data['availability'].mean():.2f}",
            delta="out of 1.0"
        )

    # Chart: Score distribution
    fig = px.histogram(
        data_frame=data['case_routing'],
        x='routing_score',
        nbins=30,
        title="Distribution of Routing Scores",
        labels={'routing_score': 'Routing Score'}
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)


def render_simulation(data):
    """Render simulation results section."""
    st.markdown("## 📊 Simulation Results: Baseline vs. Recommended")

    st.write("""
    **What this shows:** Impact of implementing SkillRoute AI recommendations.

    **Baseline:** Random assignment with simple skill matching.
    **Recommended:** Optimal assignment using the routing score formula.

    Metrics show the before/after impact on business outcomes.
    """)

    # Get simulation data
    sim_data = data['simulation'].copy()

    # Metrics table with color coding
    st.markdown("### Key Metrics Comparison")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Routing Score",
            f"{sim_data[sim_data['metric'] == 'avg_routing_score']['recommended'].values[0]:.3f}",
            delta=f"{sim_data[sim_data['metric'] == 'avg_routing_score']['improvement'].values[0]:+.3f}"
        )

    with col2:
        st.metric(
            "SLA Compliance",
            f"{sim_data[sim_data['metric'] == 'sla_compliance_rate']['recommended'].values[0]:.1%}",
            delta=f"{sim_data[sim_data['metric'] == 'sla_compliance_rate']['improvement'].values[0]:+.1%}"
        )

    with col3:
        st.metric(
            "Skill Coverage",
            f"{sim_data[sim_data['metric'] == 'skill_coverage_rate']['recommended'].values[0]:.1%}",
            delta=f"{sim_data[sim_data['metric'] == 'skill_coverage_rate']['improvement'].values[0]:+.1%}"
        )

    with col4:
        st.metric(
            "Escalation Risk",
            f"{sim_data[sim_data['metric'] == 'escalation_risk']['recommended'].values[0]:.1%}",
            delta=f"{sim_data[sim_data['metric'] == 'escalation_risk']['improvement'].values[0]:+.1%}"
        )

    st.divider()

    # Detailed comparison table
    st.markdown("### Detailed Metric Comparison")

    display_sim = sim_data[['metric', 'baseline', 'recommended', 'improvement', 'improvement_pct']].copy()
    display_sim.columns = ['Metric', 'Baseline', 'Recommended', 'Improvement', 'Improvement %']

    st.dataframe(
        display_sim,
        use_container_width=True,
        hide_index=True,
        column_config={
            'Improvement %': st.column_config.NumberColumn(format="%.1f%%"),
        }
    )

    # Chart: Before vs After
    metrics_to_plot = ['avg_routing_score', 'sla_compliance_rate', 'skill_coverage_rate']
    plot_data = sim_data[sim_data['metric'].isin(metrics_to_plot)].copy()

    fig = go.Figure(data=[
        go.Bar(name='Baseline', x=plot_data['metric'], y=plot_data['baseline']),
        go.Bar(name='Recommended', x=plot_data['metric'], y=plot_data['recommended'])
    ])

    fig.update_layout(
        title="Before vs. After: Key Performance Indicators",
        barmode='group',
        xaxis_title="Metric",
        yaxis_title="Score / Rate",
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    ### 💡 Key Takeaway
    The recommended routing approach demonstrates **measurable improvements** in routing quality
    and agent utilization. The system helps match cases to the best-fit agents while maintaining
    SLA compliance and skill coverage.
    """)


def main():
    """Main dashboard app."""
    # Load data
    data = load_data()

    if data is None:
        st.stop()

    # Render header
    render_header()

    # Sidebar filters
    st.sidebar.markdown("## 🔧 Global Filters")
    st.sidebar.info("""
    Use these filters to slice data across sections.
    Some filters apply to specific sections.
    """)

    # Navigation
    st.sidebar.markdown("---")
    st.sidebar.markdown("## 📑 Sections")

    # Render sections
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📋 Overview",
        "🔍 Skill Gaps",
        "👨‍🎓 Training",
        "🚀 Routing",
        "📊 Simulation"
    ])

    with tab1:
        render_overview(data)

    with tab2:
        render_skill_gaps(data)

    with tab3:
        render_training_recommendations(data)

    with tab4:
        render_case_routing(data)

    with tab5:
        render_simulation(data)

    # Footer
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    ### About SkillRoute AI

    An MVP workforce skill recommendation & case routing system for fintech customer support.

    **Built with:**
    - Python, pandas, numpy
    - Streamlit for UI
    - Plotly for visualizations

    **Data Sources:**
    - Synthetic workforce data (agents, skills, cases)
    - Demand forecasting
    - Historical routing records

    **Next Steps:**
    - Integrate with real data
    - Add ML models (XGBoost, LightGBM)
    - Deploy as FastAPI service
    - Real-time decision support
    """)


if __name__ == "__main__":
    main()
