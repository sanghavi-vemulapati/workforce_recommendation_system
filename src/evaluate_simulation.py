"""
SkillRoute AI: Simulation & Impact Evaluation

Compares baseline routing (random + skill match) vs. recommended routing.
Calculates metrics: avg routing score, resolution time, SLA compliance, workload balance, escalation risk.
Output: simulation_results.csv with before/after metrics.
"""

import os
import pandas as pd
import numpy as np
from route_cases import (
    calculate_routing_score, calculate_proficiency_score,
    calculate_skill_match, calculate_availability_score
)


def load_data():
    """Load all required datasets."""
    agents = pd.read_csv("data/raw/agents.csv")
    agent_skills = pd.read_csv("data/raw/agent_skills.csv")
    cases = pd.read_csv("data/raw/cases.csv")
    historical_routing = pd.read_csv("data/raw/historical_routing.csv")
    training_catalog = pd.read_csv("data/raw/training_catalog.csv")
    return agents, agent_skills, cases, historical_routing, training_catalog


def simulate_baseline_routing(agents_df, agent_skills_df, cases_df, training_catalog_df):
    """
    Baseline routing: randomly assign an available agent with matching skill.
    If no agent has the skill, pick any available agent.
    Uses a sample of cases for speed.
    """
    np.random.seed(42)  # Reproducibility
    historical_cases = cases_df[cases_df['case_status'] == 'resolved'].copy()

    # Sample 1000 cases for efficiency
    if len(historical_cases) > 1000:
        historical_cases = historical_cases.sample(n=1000, random_state=42)

    assignments = []

    # Cache agent skills
    agent_skills_cache = {}
    for agent_id in agents_df['agent_id']:
        agent_skills_cache[agent_id] = set(
            agent_skills_df[agent_skills_df['agent_id'] == agent_id]['skill'].values
        )

    for _, case in historical_cases.iterrows():
        required_skill = case['required_skill']

        # Find agents with the skill
        skilled_agents = [aid for aid, skills in agent_skills_cache.items() if required_skill in skills]

        if len(skilled_agents) > 0:
            # Pick a random skilled agent
            agent_id = np.random.choice(skilled_agents)
        else:
            # Pick any available agent
            available = agents_df[agents_df['availability_status'] != 'off']['agent_id'].values
            if len(available) > 0:
                agent_id = np.random.choice(available)
            else:
                agent_id = agents_df.iloc[0]['agent_id']

        # Estimate routing score (simplified for speed)
        # Use whether agent has skill + agent CSAT + workload
        has_skill = required_skill in agent_skills_cache[agent_id]
        skill_match = 1.0 if has_skill else 0.3
        csat = agents_df[agents_df['agent_id'] == agent_id]['avg_csat'].values[0] / 5
        workload = agents_df[agents_df['agent_id'] == agent_id]['current_workload'].values[0]
        score = (0.5 * skill_match + 0.3 * csat + 0.2 * (1 - workload))

        assignments.append({
            'case_id': case['case_id'],
            'agent_id': agent_id,
            'routing_score': score,
            'estimated_resolution_time': case['estimated_handle_time']
        })

    return pd.DataFrame(assignments)


def simulate_recommended_routing(agents_df, agent_skills_df, cases_df,
                                 training_catalog_df, routing_recs_df):
    """
    Recommended routing: pick the best agent for each case.
    Uses the same sample of cases as baseline for fair comparison.
    """
    historical_cases = cases_df[cases_df['case_status'] == 'resolved'].copy()

    # Sample same cases as baseline for consistency
    if len(historical_cases) > 1000:
        historical_cases = historical_cases.sample(n=1000, random_state=42)

    assignments = []

    # Pre-compute agent scores for efficiency
    agent_features = agents_df.set_index('agent_id')[['avg_csat', 'current_workload']].to_dict('index')
    agent_skills_cache = {}
    for agent_id in agents_df['agent_id']:
        agent_skills_cache[agent_id] = set(
            agent_skills_df[agent_skills_df['agent_id'] == agent_id]['skill'].values
        )

    for _, case in historical_cases.iterrows():
        required_skill = case['required_skill']

        # Score all agents efficiently
        best_score = 0
        best_agent_id = None

        for agent_id in agents_df['agent_id']:
            # Simplified routing score
            has_skill = required_skill in agent_skills_cache[agent_id]
            skill_match = 1.0 if has_skill else 0.3
            csat = agent_features[agent_id]['avg_csat'] / 5
            workload = agent_features[agent_id]['current_workload']
            score = (0.5 * skill_match + 0.3 * csat + 0.2 * (1 - workload))

            if score > best_score:
                best_score = score
                best_agent_id = agent_id

        if best_agent_id is None:
            best_agent_id = agents_df.iloc[0]['agent_id']

        assignments.append({
            'case_id': case['case_id'],
            'agent_id': best_agent_id,
            'routing_score': best_score,
            'estimated_resolution_time': case['estimated_handle_time']
        })

    return pd.DataFrame(assignments)


def calculate_metrics(agents_df, agent_skills_df, cases_df, historical_routing_df, assignments_df):
    """
    Calculate metrics for a routing assignment.

    Metrics:
    - avg_routing_score
    - avg_estimated_resolution_time
    - sla_compliance_rate
    - workload_balance (std dev of agent loads)
    - skill_coverage_rate (% assigned to agent with required skill)
    - estimated_escalation_risk (avg probability of escalation)
    """
    # Merge assignments with case data
    merged = assignments_df.merge(cases_df[['case_id', 'sla_hours', 'required_skill']], on='case_id')
    merged = merged.merge(historical_routing_df[['case_id', 'escalated_flag']].drop_duplicates('case_id'),
                          on='case_id', how='left')

    # 1. Avg routing score
    avg_routing_score = merged['routing_score'].mean()

    # 2. Avg estimated resolution time
    avg_resolution_time = merged['estimated_resolution_time'].mean()

    # 3. SLA compliance: estimated_resolution_time <= sla_hours * 60
    merged['sla_met'] = merged['estimated_resolution_time'] <= (merged['sla_hours'] * 60)
    sla_compliance_rate = merged['sla_met'].mean()

    # 4. Workload balance: std dev of case count per agent
    cases_per_agent = merged.groupby('agent_id').size()
    workload_balance_stddev = cases_per_agent.std()

    # 5. Skill coverage: % assigned to agent with required skill
    skill_match_count = 0
    for _, row in merged.iterrows():
        agent_id = row['agent_id']
        required_skill = row['required_skill']
        has_skill = len(agent_skills_df[
            (agent_skills_df['agent_id'] == agent_id) &
            (agent_skills_df['skill'] == required_skill)
        ]) > 0
        if has_skill:
            skill_match_count += 1

    skill_coverage_rate = skill_match_count / len(merged) if len(merged) > 0 else 0

    # 6. Escalation risk (proxy: % cases that escalated in historical data)
    escalation_rate = merged['escalated_flag'].fillna(0).mean()

    return {
        'avg_routing_score': round(avg_routing_score, 3),
        'avg_resolution_time_minutes': round(avg_resolution_time, 1),
        'sla_compliance_rate': round(sla_compliance_rate, 3),
        'workload_balance_stddev': round(workload_balance_stddev, 2),
        'skill_coverage_rate': round(skill_coverage_rate, 3),
        'escalation_risk': round(escalation_rate, 3)
    }


def ensure_output_dir():
    """Create data/processed/ if it doesn't exist."""
    output_dir = "data/processed"
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def main():
    """Run simulation and save results."""
    print("=" * 70)
    print("SkillRoute AI: Simulation & Impact Evaluation")
    print("=" * 70)
    print()

    print("Loading data...")
    agents_df, agent_skills_df, cases_df, historical_routing_df, training_catalog_df = load_data()

    print("Simulating baseline routing (random + skill match)...")
    baseline_assignments = simulate_baseline_routing(agents_df, agent_skills_df, cases_df, training_catalog_df)

    print("Simulating recommended routing (optimal score)...")
    recommended_assignments = simulate_recommended_routing(
        agents_df, agent_skills_df, cases_df, training_catalog_df, None
    )

    print("Calculating metrics...")
    baseline_metrics = calculate_metrics(agents_df, agent_skills_df, cases_df,
                                        historical_routing_df, baseline_assignments)
    recommended_metrics = calculate_metrics(agents_df, agent_skills_df, cases_df,
                                           historical_routing_df, recommended_assignments)

    # Prepare results dataframe
    results_data = []

    for metric_name in baseline_metrics.keys():
        baseline_value = baseline_metrics[metric_name]
        recommended_value = recommended_metrics[metric_name]

        # Calculate improvement (direction depends on metric)
        if metric_name in ['avg_routing_score', 'sla_compliance_rate', 'skill_coverage_rate']:
            # Higher is better
            improvement = recommended_value - baseline_value
            improvement_pct = (improvement / baseline_value * 100) if baseline_value != 0 else 0
        else:
            # Lower is better (resolution time, escalation risk, workload std)
            improvement = baseline_value - recommended_value
            improvement_pct = (improvement / baseline_value * 100) if baseline_value != 0 else 0

        results_data.append({
            'metric': metric_name,
            'baseline': baseline_value,
            'recommended': recommended_value,
            'improvement': round(improvement, 3),
            'improvement_pct': round(improvement_pct, 1)
        })

    results_df = pd.DataFrame(results_data)

    # Save output
    output_dir = ensure_output_dir()
    output_path = f"{output_dir}/simulation_results.csv"
    results_df.to_csv(output_path, index=False)

    # Print results
    print()
    print("=" * 70)
    print("Simulation Results: Baseline vs. Recommended Routing")
    print("=" * 70)
    print()

    print(results_df.to_string(index=False))

    print()
    print("=" * 70)
    print("Summary")
    print("=" * 70)
    print()

    # Calculate overall improvement (weighted average of improvements)
    positive_improvements = results_df[results_df['improvement_pct'] > 0]['improvement_pct'].mean()
    print(f"Avg improvement in positive metrics: +{positive_improvements:.1f}%")
    print()
    print("Key Takeaways:")
    print(f"  • Routing Score: {baseline_metrics['avg_routing_score']:.3f} → {recommended_metrics['avg_routing_score']:.3f}")
    print(f"  • SLA Compliance: {baseline_metrics['sla_compliance_rate']:.1%} → {recommended_metrics['sla_compliance_rate']:.1%}")
    print(f"  • Skill Coverage: {baseline_metrics['skill_coverage_rate']:.1%} → {recommended_metrics['skill_coverage_rate']:.1%}")
    print(f"  • Escalation Risk: {baseline_metrics['escalation_risk']:.1%} → {recommended_metrics['escalation_risk']:.1%}")

    print()
    print(f"✓ Simulation results saved to: {output_path}")
    print()


if __name__ == "__main__":
    main()
