"""
SkillRoute AI: Training Recommendation Engine

Recommends which agents should be trained on which skills using a multi-factor scoring formula.
Output: training_recommendations.csv with agent-skill pairs ranked by training_score.
"""

import os
import pandas as pd
import numpy as np


def load_data():
    """Load all required datasets."""
    agents = pd.read_csv("data/raw/agents.csv")
    agent_skills = pd.read_csv("data/raw/agent_skills.csv")
    demand_forecast = pd.read_csv("data/raw/demand_forecast.csv")
    training_catalog = pd.read_csv("data/raw/training_catalog.csv")
    skill_gaps = pd.read_csv("data/processed/skill_gaps.csv")
    return agents, agent_skills, demand_forecast, training_catalog, skill_gaps


def normalize_0_1(series):
    """Normalize a pandas Series to [0, 1] range."""
    min_val = series.min()
    max_val = series.max()
    if max_val == min_val:
        return pd.Series([0.5] * len(series), index=series.index)
    return (series - min_val) / (max_val - min_val)


def get_capacity_gap_importance(skill_gaps_df):
    """
    For each skill, calculate the average gap_severity across all weeks.
    gap_severity is already normalized (0-1), showing % of demand unmet.
    This provides a better measure of shortage importance than raw capacity_gap.
    Returns: dict {skill: importance_score (0-1)}
    """
    # Calculate average gap_severity for each skill across all weeks
    gap_importance = skill_gaps_df.groupby('skill')['gap_severity'].mean()

    # Normalize to 0-1 range for consistency with other factors
    if gap_importance.max() > 0:
        normalized = gap_importance / gap_importance.max()
    else:
        normalized = pd.Series({s: 0.0 for s in gap_importance.index})

    return normalized.to_dict()


def get_related_skill_similarity(agent_skills_df, training_catalog_df):
    """
    For each (agent, skill) pair, calculate how many related skills the agent already has.
    Returns: dict {(agent_id, skill): similarity_score (0-1)}
    """
    # Build a dict of skill -> list of related skills
    skill_relations = {}
    for _, row in training_catalog_df.iterrows():
        skill = row['skill']
        related = [s.strip() for s in row['related_skills'].split(',')]
        skill_relations[skill] = related

    # For each agent, get their current skills
    agent_current_skills = agent_skills_df.groupby('agent_id')['skill'].apply(set).to_dict()

    # Calculate similarity for each (agent, target_skill) pair
    similarity = {}
    for agent_id in agent_current_skills:
        current_skills = agent_current_skills[agent_id]
        for target_skill in skill_relations:
            if target_skill not in current_skills:  # Only recommend new skills
                related_skills = skill_relations[target_skill]
                overlap = len(current_skills & set(related_skills))
                if len(related_skills) > 0:
                    sim = overlap / len(related_skills)
                else:
                    sim = 0.0
                similarity[(agent_id, target_skill)] = sim

    return similarity


def get_agent_performance(agents_df, agent_skills_df):
    """
    Score agent performance: blend of CSAT, success rate, and tenure.
    Returns: dict {agent_id: performance_score (0-1)}
    """
    performance = {}

    for agent_id in agents_df['agent_id']:
        agent_row = agents_df[agents_df['agent_id'] == agent_id].iloc[0]

        # Normalize individual components to 0-1
        csat_norm = (agent_row['avg_csat'] - 1) / 4  # CSAT is 1-5
        csat_norm = np.clip(csat_norm, 0, 1)

        # Get success rate from agent_skills
        agent_skills_subset = agent_skills_df[agent_skills_df['agent_id'] == agent_id]
        if len(agent_skills_subset) > 0:
            success_rate = agent_skills_subset['success_rate'].mean()
        else:
            success_rate = 0.5

        # Tenure: higher tenure is better (up to 84 months)
        tenure_norm = min(1.0, agent_row['tenure_months'] / 84)

        # Blend: equal weight
        perf_score = (csat_norm + success_rate + tenure_norm) / 3
        performance[agent_id] = perf_score

    return performance


def get_training_effort(training_catalog_df):
    """
    Score training effort: normalized blend of hours and difficulty.
    Higher effort = higher penalty in training_score.
    Returns: dict {skill: effort_score (0-1)}
    """
    effort = {}

    hours_norm = normalize_0_1(training_catalog_df['training_hours_required'])
    difficulty_norm = normalize_0_1(training_catalog_df['difficulty_score'])

    for idx, row in training_catalog_df.iterrows():
        skill = row['skill']
        effort[skill] = (hours_norm.iloc[idx] + difficulty_norm.iloc[idx]) / 2

    return effort


def calculate_training_score(agent_id, skill, capacity_gap_importance, related_skill_similarity,
                              agent_performance, training_effort):
    """
    Calculate training_score for an (agent, skill) pair.

    Formula:
    training_score =
        0.35 * capacity_gap_importance
      + 0.25 * related_skill_similarity
      + 0.20 * agent_performance
      - 0.20 * training_effort

    All components are normalized to [0, 1].
    """
    # Get component values, default to 0 if not found
    cap_gap_imp = capacity_gap_importance.get(skill, 0)
    rel_skill_sim = related_skill_similarity.get((agent_id, skill), 0)
    agent_perf = agent_performance.get(agent_id, 0.5)
    train_effort = training_effort.get(skill, 0)

    score = (
        0.35 * cap_gap_imp +
        0.25 * rel_skill_sim +
        0.20 * agent_perf -
        0.20 * train_effort
    )

    return np.clip(score, 0, 1)  # Clip to [0, 1]


def generate_training_recommendations(agents_df, agent_skills_df, demand_forecast_df,
                                      training_catalog_df, skill_gaps_df):
    """
    Generate training recommendations for all (agent, skill) pairs.
    Exclude skills the agent already has.
    Uses gap_severity from skill_gaps to weight skill importance.
    """
    print("  Calculating capacity gap importance...")
    capacity_gap_importance = get_capacity_gap_importance(skill_gaps_df)

    print("  Calculating related skill similarity...")
    related_skill_similarity = get_related_skill_similarity(agent_skills_df, training_catalog_df)

    print("  Calculating agent performance...")
    agent_performance = get_agent_performance(agents_df, agent_skills_df)

    print("  Calculating training effort...")
    training_effort = get_training_effort(training_catalog_df)

    # Get current skills per agent
    agent_current_skills = agent_skills_df.groupby('agent_id')['skill'].apply(set).to_dict()

    recommendations = []

    print("  Generating recommendations...")
    for agent_id in agents_df['agent_id']:
        current_skills = agent_current_skills.get(agent_id, set())
        agent_name = agents_df[agents_df['agent_id'] == agent_id]['agent_name'].values[0]

        for skill in training_catalog_df['skill']:
            if skill not in current_skills:
                score = calculate_training_score(
                    agent_id, skill,
                    capacity_gap_importance, related_skill_similarity,
                    agent_performance, training_effort
                )

                # Generate reason
                reasons = []
                if capacity_gap_importance.get(skill, 0) > 0.5:
                    reasons.append("high-demand skill")
                if related_skill_similarity.get((agent_id, skill), 0) > 0.5:
                    reasons.append("matches related skills")
                if agent_performance.get(agent_id, 0.5) > 0.7:
                    reasons.append("strong performer")
                if training_effort.get(skill, 0) < 0.3:
                    reasons.append("short training")
                reason = " + ".join(reasons) if reasons else "potential fit"

                recommendations.append({
                    'agent_id': agent_id,
                    'agent_name': agent_name,
                    'skill': skill,
                    'training_score': round(score, 3),
                    'reason': reason
                })

    return pd.DataFrame(recommendations)


def filter_realistic_recommendations(recs_df, max_per_agent=3):
    """
    Filter recommendations to realistic levels.
    Each agent gets recommended a maximum of max_per_agent skills to learn.
    Keeps only the highest-scoring recommendations per agent.
    """
    return recs_df.sort_values('training_score', ascending=False).groupby('agent_id').head(max_per_agent).reset_index(drop=True)


def get_top_recommendations_per_agent(recs_df, top_n=5):
    """Get top N skills per agent."""
    return recs_df.sort_values('training_score', ascending=False).groupby('agent_id').head(top_n)


def get_top_recommendations_per_skill(recs_df, top_n=5):
    """Get top N agents per skill."""
    return recs_df.sort_values('training_score', ascending=False).groupby('skill').head(top_n)


def ensure_output_dir():
    """Create data/processed/ if it doesn't exist."""
    output_dir = "data/processed"
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def main():
    """Run training recommendation engine."""
    print("=" * 70)
    print("SkillRoute AI: Training Recommendation Engine")
    print("=" * 70)
    print()

    print("Loading data...")
    agents_df, agent_skills_df, demand_forecast_df, training_catalog_df, skill_gaps_df = load_data()

    print("Calculating training scores...")
    recommendations_df = generate_training_recommendations(
        agents_df, agent_skills_df, demand_forecast_df, training_catalog_df, skill_gaps_df
    )

    # Sort by score descending
    recommendations_df = recommendations_df.sort_values('training_score', ascending=False).reset_index(drop=True)

    # Filter to realistic recommendations: max 3 skills per agent
    realistic_recommendations_df = filter_realistic_recommendations(recommendations_df, max_per_agent=3)

    # Save realistic recommendations
    output_dir = ensure_output_dir()
    output_path = f"{output_dir}/training_recommendations.csv"
    realistic_recommendations_df.to_csv(output_path, index=False)

    # Generate summaries
    top_per_agent = get_top_recommendations_per_agent(realistic_recommendations_df, top_n=5)
    top_per_skill = get_top_recommendations_per_skill(realistic_recommendations_df, top_n=5)

    print()
    print("=" * 70)
    print("Training Recommendation Results (Realistic: Max 3 skills per agent)")
    print("=" * 70)
    print()

    print("Sample: Top 10 Overall Recommendations (by training_score)")
    print(realistic_recommendations_df[['agent_id', 'agent_name', 'skill', 'training_score', 'reason']].head(10).to_string(index=False))

    print()
    print(f"Total recommendations: {len(realistic_recommendations_df)}")
    print(f"  Agents with recommendations: {realistic_recommendations_df['agent_id'].nunique()}")
    print(f"  Avg recommendations per agent: {len(realistic_recommendations_df) / realistic_recommendations_df['agent_id'].nunique():.1f}")
    print(f"  Avg training_score: {realistic_recommendations_df['training_score'].mean():.3f}")
    print(f"  Max training_score: {realistic_recommendations_df['training_score'].max():.3f}")

    print()
    print(f"✓ Training recommendations saved to: {output_path}")
    print()


if __name__ == "__main__":
    main()
