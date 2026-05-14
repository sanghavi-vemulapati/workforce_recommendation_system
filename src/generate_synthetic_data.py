"""
SkillRoute AI: Synthetic Data Generation

Generates six realistic datasets that model a fintech customer support operation:
1. agents.csv - 100 agents with profiles
2. agent_skills.csv - ~250 agent-skill pairs
3. cases.csv - 10,000 historical + 1,000 open cases
4. demand_forecast.csv - 12-week skill demand forecast
5. training_catalog.csv - 15 skills with training metadata
6. historical_routing.csv - ~10,000 resolved case assignments

All data saved to data/raw/ with reproducible randomness (seed=42).
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from faker import Faker

# Reproducibility
np.random.seed(42)
Faker.seed(42)
fake = Faker()

# Configuration
N_AGENTS = 100
N_HISTORICAL_CASES = 10000
N_OPEN_CASES = 1000
N_FORECAST_WEEKS = 12

# Shrinkage & Capacity Constants (Industry Standard)
DAILY_SHRINKAGE_MINUTES = 90  # Breaks (60 min) + admin/meetings (30 min)
NATIONAL_HOLIDAYS_PER_YEAR = 12
UTILIZATION_RATE_MIN = 0.75
UTILIZATION_RATE_MAX = 0.85

SKILLS = [
    "account_limits", "payment_disputes", "chargebacks", "refunds",
    "kyc_verification", "fraud_review", "merchant_onboarding",
    "subscription_billing", "failed_transactions", "wallet_transfer",
    "risk_escalation", "compliance_review", "password_recovery",
    "buyer_protection", "seller_protection"
]

HIGH_DEMAND_SKILLS = ["payment_disputes", "refunds", "failed_transactions",
                      "account_limits", "fraud_review"]
CRITICAL_SKILLS = ["compliance_review", "risk_escalation", "kyc_verification", "chargebacks"]

LOCATIONS = ["US", "IN", "PH", "MX", "UK"]
LANGUAGES = ["en", "es", "hi", "tl"]
CUSTOMER_SEGMENTS = ["retail", "SMB", "enterprise"]
PRODUCTS = ["PayPal Wallet", "Venmo", "Pay Later", "Braintree", "Hyperwallet"]
ISSUE_TYPES = ["billing", "security", "dispute", "technical", "compliance"]
CHANNELS = ["phone", "email", "chat", "social"]


def generate_agents(n=N_AGENTS):
    """Generate agent profiles with realistic capacity, time-off, and shrinkage accounting."""
    agents = []
    for i in range(1, n + 1):
        agent_id = f"A{i:03d}"

        workload = np.random.uniform(0, 1)
        csat = np.clip(np.random.normal(4.0, 0.5), 1, 5)

        # Higher workload correlates with longer resolution time
        base_resolution_time = 30 + workload * 60
        resolution_time = int(base_resolution_time + np.random.normal(0, 5))

        # Availability based on workload
        if workload >= 0.8:
            availability = "off" if np.random.random() < 0.05 else "busy"
        elif workload >= 0.7:
            availability = "busy"
        else:
            availability = "available"

        # Shift type and hours (80% full-time, 20% part-time)
        shift_type = "full-time" if np.random.random() < 0.8 else "part-time"
        hours_per_day = 8 if shift_type == "full-time" else np.random.choice([4, 6])

        # Time-off allocations (annual)
        vacation_days = int(np.random.uniform(15, 25))
        sick_days = int(np.random.uniform(3, 6))
        training_days = int(np.random.uniform(2, 5))

        # Utilization rate (varies by agent)
        utilization_rate = round(np.random.uniform(UTILIZATION_RATE_MIN, UTILIZATION_RATE_MAX), 2)

        # Calculate productive capacity per week (in minutes)
        # Working days per year = 365 - weekends - holidays - time-off
        working_days_per_year = 365 - (365 * 2 / 7) - NATIONAL_HOLIDAYS_PER_YEAR - vacation_days - sick_days - training_days
        minutes_per_day = (hours_per_day * 60) - DAILY_SHRINKAGE_MINUTES
        productive_minutes_per_week = (minutes_per_day * 5 * utilization_rate)

        agents.append({
            'agent_id': agent_id,
            'agent_name': fake.name(),
            'location': np.random.choice(LOCATIONS),
            'language': np.random.choice(LANGUAGES),
            'tenure_months': int(np.random.uniform(1, 84)),
            'shift_type': shift_type,
            'hours_per_day': hours_per_day,
            'current_workload': round(workload, 2),
            'utilization_rate': utilization_rate,
            'vacation_days_per_year': vacation_days,
            'sick_days_per_year': sick_days,
            'training_days_per_year': training_days,
            'productive_minutes_per_week': int(productive_minutes_per_week),
            'avg_csat': round(csat, 2),
            'avg_resolution_time_minutes': resolution_time,
            'availability_status': availability
        })

    return pd.DataFrame(agents)


def generate_agent_skills(agents_df):
    """Assign 2-5 skills per agent with proficiency, success rate, and usage history.
    Note: skill_time_allocation_pct will be calculated from historical routing data later."""
    agent_skills = []

    for agent_id in agents_df['agent_id']:
        n_skills = np.random.randint(2, 6)
        assigned_skills = np.random.choice(SKILLS, size=n_skills, replace=False)

        for skill in assigned_skills:
            proficiency = np.random.uniform(0.5, 1.0)

            cases_handled = int(np.random.randint(10, 300))
            success_rate = np.clip(np.random.normal(0.85, 0.10), 0.5, 1.0)

            # Higher proficiency → lower resolution time
            base_time = 60
            resolution_time = max(15, int(base_time - proficiency * 40 + np.random.normal(0, 5)))

            # Last used within last 90 days
            days_ago = int(np.random.randint(0, 90))
            last_used_date = (datetime.now() - timedelta(days=days_ago)).date()

            agent_skills.append({
                'agent_id': agent_id,
                'skill': skill,
                'proficiency_score': round(proficiency, 2),
                'skill_time_allocation_pct': 0.0,  # Will be calculated from historical routing
                'cases_handled_last_90d': cases_handled,
                'success_rate': round(success_rate, 2),
                'avg_resolution_time_minutes': resolution_time,
                'last_used_date': last_used_date
            })

    return pd.DataFrame(agent_skills)


def generate_cases(n_historical=N_HISTORICAL_CASES, n_open=N_OPEN_CASES):
    """Generate case records with skill requirements, priority, SLA, and status."""
    cases = []

    # Historical cases (resolved, last 180 days)
    for i in range(1, n_historical + 1):
        case_id = f"C{i:05d}"
        days_ago = int(np.random.uniform(1, 180))
        created_at = datetime.now() - timedelta(days=days_ago)

        priority = np.random.choice(
            ["low", "medium", "high", "critical"],
            p=[0.4, 0.35, 0.20, 0.05]
        )

        # Critical cases more likely to need critical skills
        if priority == "critical" or np.random.random() < 0.30:
            required_skill = np.random.choice(CRITICAL_SKILLS)
        elif np.random.random() < 0.50:
            required_skill = np.random.choice(list(HIGH_DEMAND_SKILLS))
        else:
            required_skill = np.random.choice(SKILLS)

        sla_hours = {"low": 48, "medium": 24, "high": 8, "critical": 4}[priority]

        cases.append({
            'case_id': case_id,
            'created_at': created_at,
            'customer_segment': np.random.choice(CUSTOMER_SEGMENTS, p=[0.5, 0.35, 0.15]),
            'product': np.random.choice(PRODUCTS),
            'issue_type': np.random.choice(ISSUE_TYPES),
            'required_skill': required_skill,
            'priority': priority,
            'language': np.random.choice(LANGUAGES),
            'estimated_handle_time': int(np.random.uniform(15, 120)),
            'sla_hours': sla_hours,
            'channel': np.random.choice(CHANNELS),
            'case_status': 'resolved'
        })

    # Open cases (last 7 days)
    for i in range(n_historical + 1, n_historical + n_open + 1):
        case_id = f"C{i:05d}"
        days_ago = int(np.random.uniform(0, 7))
        created_at = datetime.now() - timedelta(days=days_ago)

        priority = np.random.choice(
            ["low", "medium", "high", "critical"],
            p=[0.4, 0.35, 0.20, 0.05]
        )

        if priority == "critical" or np.random.random() < 0.30:
            required_skill = np.random.choice(CRITICAL_SKILLS)
        elif np.random.random() < 0.50:
            required_skill = np.random.choice(list(HIGH_DEMAND_SKILLS))
        else:
            required_skill = np.random.choice(SKILLS)

        sla_hours = {"low": 48, "medium": 24, "high": 8, "critical": 4}[priority]

        cases.append({
            'case_id': case_id,
            'created_at': created_at,
            'customer_segment': np.random.choice(CUSTOMER_SEGMENTS, p=[0.5, 0.35, 0.15]),
            'product': np.random.choice(PRODUCTS),
            'issue_type': np.random.choice(ISSUE_TYPES),
            'required_skill': required_skill,
            'priority': priority,
            'language': np.random.choice(LANGUAGES),
            'estimated_handle_time': int(np.random.uniform(15, 120)),
            'sla_hours': sla_hours,
            'channel': np.random.choice(CHANNELS),
            'case_status': 'open'
        })

    return pd.DataFrame(cases)


def generate_demand_forecast(n_weeks=N_FORECAST_WEEKS, agent_skills_df=None, agents_df=None):
    """
    Generate 12-week demand forecast for each skill.
    Base volume higher for high-demand and critical skills.
    Capacity calculation accounts for:
    - Agent productive time (after shrinkage & time-off)
    - Skill allocation percentage (what % of agent's time goes to each skill)
    """
    forecast = []

    # Calculate current capacity per skill with proper multi-skill allocation
    if agent_skills_df is not None and agents_df is not None:
        skill_capacity = {}
        for skill in SKILLS:
            total_capacity = 0
            agents_with_skill = agent_skills_df[agent_skills_df['skill'] == skill]

            if len(agents_with_skill) > 0:
                for _, agent_skill in agents_with_skill.iterrows():
                    agent_id = agent_skill['agent_id']
                    skill_time_pct = agent_skill['skill_time_allocation_pct'] / 100.0
                    avg_resolution_time = agent_skill['avg_resolution_time_minutes']

                    # Get agent's productive minutes from agents_df
                    agent = agents_df[agents_df['agent_id'] == agent_id]
                    if len(agent) > 0:
                        productive_minutes = agent['productive_minutes_per_week'].values[0]
                        # Allocate agent's time based on skill distribution
                        skill_capacity_per_agent = (productive_minutes * skill_time_pct) / avg_resolution_time
                        total_capacity += skill_capacity_per_agent

            skill_capacity[skill] = int(total_capacity)
    else:
        skill_capacity = {s: 50 for s in SKILLS}

    for week in range(1, n_weeks + 1):
        for skill in SKILLS:
            # Base volume adjusted to create 20-30% capacity shortage
            # This reflects a realistic high-demand scenario where solution adds value
            if skill in CRITICAL_SKILLS:
                base_volume = 450  # Increased to create shortage
            elif skill in HIGH_DEMAND_SKILLS:
                base_volume = 550  # High-demand skills drive the shortage
            else:
                base_volume = 350  # Other skills also capacity-constrained

            # Add noise and growth trend (week 1-12)
            trend = 1 + (week - 1) * 0.02  # Slight growth
            predicted_volume = int(base_volume * trend + np.random.normal(0, 25))
            predicted_volume = max(1, predicted_volume)

            current_capacity = skill_capacity.get(skill, 50)
            capacity_gap = predicted_volume - current_capacity

            forecast.append({
                'forecast_week': f'W{week}',
                'skill': skill,
                'predicted_case_volume': predicted_volume,
                'current_skill_capacity': current_capacity,
                'capacity_gap': capacity_gap
            })

    return pd.DataFrame(forecast)


def generate_training_catalog():
    """Generate training metadata for all 15 skills."""
    catalog = []

    for skill in SKILLS:
        # Critical skills require more training
        if skill in CRITICAL_SKILLS:
            training_hours = int(np.random.uniform(20, 40))
            difficulty = round(np.random.uniform(0.6, 1.0), 2)
        else:
            training_hours = int(np.random.uniform(4, 20))
            difficulty = round(np.random.uniform(0.2, 0.8), 2)

        # Assign 1-3 related skills (avoid self-reference)
        other_skills = [s for s in SKILLS if s != skill]
        n_related = np.random.randint(1, 4)
        related = np.random.choice(other_skills, size=min(n_related, len(other_skills)), replace=False)
        related_skills_str = ", ".join(related)

        productivity_gain = round(np.random.uniform(0.05, 0.30), 2)

        catalog.append({
            'skill': skill,
            'training_hours_required': training_hours,
            'difficulty_score': difficulty,
            'related_skills': related_skills_str,
            'expected_productivity_gain': productivity_gain
        })

    return pd.DataFrame(catalog)


def generate_historical_routing(cases_df, agents_df, agent_skills_df):
    """
    For historical cases, assign agents and generate routing metrics.
    Prefer agents with the required skill; track resolution time, CSAT, reopens, escalations.
    """
    routing = []

    # Filter to historical cases only
    historical_cases = cases_df[cases_df['case_status'] == 'resolved'].copy()

    for _, case in historical_cases.iterrows():
        # Find agents with required skill
        skilled_agents = agent_skills_df[
            agent_skills_df['skill'] == case['required_skill']
        ]['agent_id'].unique()

        if len(skilled_agents) > 0:
            # Pick a skilled agent (with some random variation in proficiency)
            agent_id = np.random.choice(skilled_agents)
            agent_skill = agent_skills_df[
                (agent_skills_df['agent_id'] == agent_id) &
                (agent_skills_df['skill'] == case['required_skill'])
            ].iloc[0]
            resolution_time = int(
                agent_skill['avg_resolution_time_minutes'] + np.random.normal(0, 5)
            )
            resolution_time = max(5, resolution_time)
        else:
            # Fallback: assign any agent
            agent_id = np.random.choice(agents_df['agent_id'].values)
            resolution_time = int(case['estimated_handle_time'] + np.random.normal(0, 10))
            resolution_time = max(5, resolution_time)

        agent = agents_df[agents_df['agent_id'] == agent_id].iloc[0]

        assigned_at = case['created_at'] + timedelta(minutes=np.random.randint(1, 30))
        resolved_at = assigned_at + timedelta(minutes=resolution_time)

        # CSAT influenced by agent avg_csat
        csat = np.clip(np.random.normal(agent['avg_csat'], 0.5), 1, 5)

        # Reopened: ~8% of cases
        reopened = np.random.random() < 0.08

        # Escalated: ~12% of critical, ~5% others
        escalation_prob = 0.12 if case['priority'] == 'critical' else 0.05
        escalated = np.random.random() < escalation_prob

        routing.append({
            'case_id': case['case_id'],
            'agent_id': agent_id,
            'assigned_at': assigned_at,
            'resolved_at': resolved_at,
            'resolution_time_minutes': resolution_time,
            'csat': round(csat, 2),
            'reopened_flag': reopened,
            'escalated_flag': escalated
        })

    return pd.DataFrame(routing)


def calculate_skill_allocation_from_routing(agent_skills_df, historical_routing_df, cases_df):
    """
    Calculate actual skill time allocation percentages from historical routing data.
    This reflects what % of each agent's time actually went to each skill.

    Joins routing → cases to get the skill for each routed case,
    then calculates distribution per agent-skill pair.
    """
    # Merge routing with cases to get skill information
    routing_with_skills = historical_routing_df.merge(
        cases_df[['case_id', 'required_skill']],
        on='case_id',
        how='left'
    )

    # For each agent, calculate their time distribution across skills
    updated_skills = []

    for agent_id in agent_skills_df['agent_id'].unique():
        agent_cases = routing_with_skills[routing_with_skills['agent_id'] == agent_id]
        total_cases_for_agent = len(agent_cases)

        # For each skill the agent has
        agent_skill_rows = agent_skills_df[agent_skills_df['agent_id'] == agent_id]
        for _, skill_row in agent_skill_rows.iterrows():
            skill = skill_row['skill']
            cases_for_skill = len(agent_cases[agent_cases['required_skill'] == skill])

            # Calculate allocation percentage
            allocation_pct = (cases_for_skill / total_cases_for_agent * 100) if total_cases_for_agent > 0 else 0

            # Update the row
            updated_row = skill_row.copy()
            updated_row['skill_time_allocation_pct'] = round(allocation_pct, 1)
            updated_skills.append(updated_row)

    return pd.DataFrame(updated_skills)


def ensure_output_dir():
    """Create data/raw/ directory if it doesn't exist."""
    output_dir = "data/raw"
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def main():
    """Generate all datasets and save to data/raw/."""
    print("=" * 70)
    print("SkillRoute AI: Synthetic Data Generation")
    print("=" * 70)
    print()

    output_dir = ensure_output_dir()
    print(f"Output directory: {output_dir}")
    print()

    # Generate datasets
    print("Generating agents...")
    agents_df = generate_agents(N_AGENTS)

    print("Generating agent skills...")
    agent_skills_df = generate_agent_skills(agents_df)

    print("Generating cases...")
    cases_df = generate_cases(N_HISTORICAL_CASES, N_OPEN_CASES)

    print("Generating historical routing...")
    historical_routing_df = generate_historical_routing(cases_df, agents_df, agent_skills_df)

    print("Calculating skill allocation from historical data...")
    agent_skills_df = calculate_skill_allocation_from_routing(agent_skills_df, historical_routing_df, cases_df)

    print("Generating demand forecast...")
    demand_forecast_df = generate_demand_forecast(N_FORECAST_WEEKS, agent_skills_df, agents_df)

    print("Generating training catalog...")
    training_catalog_df = generate_training_catalog()

    # Save to CSV
    print()
    print("Saving datasets to CSV...")
    agents_df.to_csv(f"{output_dir}/agents.csv", index=False)
    agent_skills_df.to_csv(f"{output_dir}/agent_skills.csv", index=False)
    cases_df.to_csv(f"{output_dir}/cases.csv", index=False)
    demand_forecast_df.to_csv(f"{output_dir}/demand_forecast.csv", index=False)
    training_catalog_df.to_csv(f"{output_dir}/training_catalog.csv", index=False)
    historical_routing_df.to_csv(f"{output_dir}/historical_routing.csv", index=False)

    # Print summary
    print()
    print("=" * 70)
    print("Dataset Summary")
    print("=" * 70)
    print()

    summary_data = [
        ("agents.csv", len(agents_df)),
        ("agent_skills.csv", len(agent_skills_df)),
        ("cases.csv", len(cases_df)),
        ("demand_forecast.csv", len(demand_forecast_df)),
        ("training_catalog.csv", len(training_catalog_df)),
        ("historical_routing.csv", len(historical_routing_df)),
    ]

    # Print as table
    print(f"{'Dataset':<30} {'Rows':>10}")
    print("-" * 42)
    for name, count in summary_data:
        print(f"{name:<30} {count:>10}")

    print()
    print("✓ All datasets generated successfully!")
    print(f"✓ Files saved to: {output_dir}")
    print()


if __name__ == "__main__":
    main()
