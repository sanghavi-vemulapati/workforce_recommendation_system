"""
SkillRoute AI: Case Routing Recommendation Engine

For each open case, ranks all available agents and recommends the top 3.
Output: case_routing_recommendations.csv with top 3 agents per case.
"""

import os
import pandas as pd
import numpy as np


def load_data():
    """Load all required datasets."""
    agents = pd.read_csv("data/raw/agents.csv")
    agent_skills = pd.read_csv("data/raw/agent_skills.csv")
    cases = pd.read_csv("data/raw/cases.csv")
    return agents, agent_skills, cases


def calculate_skill_match(agent_skills_df, training_catalog_df, agent_id, required_skill):
    """
    Calculate skill match score for an agent and required skill.

    Logic:
    - 1.0 if agent has the required skill
    - 0.7 if agent has a related skill (from training_catalog)
    - 0.3 if agent has any other skill
    - 0.0 if agent has no skills
    """
    # Get agent's skills
    agent_skills_list = agent_skills_df[agent_skills_df['agent_id'] == agent_id]['skill'].tolist()

    if not agent_skills_list:
        return 0.0

    if required_skill in agent_skills_list:
        return 1.0

    # Check for related skills
    related_skills_map = {}
    for _, row in training_catalog_df.iterrows():
        skill = row['skill']
        related = [s.strip() for s in row['related_skills'].split(',')]
        related_skills_map[skill] = related

    related_skills_for_required = related_skills_map.get(required_skill, [])
    if any(s in agent_skills_list for s in related_skills_for_required):
        return 0.7

    # Agent has other skills
    return 0.3


def calculate_proficiency_score(agent_skills_df, agent_id, required_skill):
    """
    Get agent's proficiency score for a skill.

    - If agent has the skill: use their proficiency_score (0.5-1.0 → normalize to 0-1)
    - If agent doesn't have the skill: use average proficiency of their other skills (0.5-1.0)
    - If agent has no skills: return 0.5 (default)
    """
    agent_skills_subset = agent_skills_df[agent_skills_df['agent_id'] == agent_id]

    if len(agent_skills_subset) == 0:
        return 0.5

    # Check if agent has the required skill
    required_skill_row = agent_skills_subset[agent_skills_subset['skill'] == required_skill]
    if len(required_skill_row) > 0:
        proficiency = required_skill_row.iloc[0]['proficiency_score']
        return (proficiency - 0.5) / 0.5  # Normalize 0.5-1.0 to 0-1

    # Otherwise, use average proficiency across their skills
    avg_proficiency = agent_skills_subset['proficiency_score'].mean()
    return (avg_proficiency - 0.5) / 0.5


def calculate_availability_score(agent_df, agent_id):
    """
    Calculate availability score based on status and workload.

    Logic:
    - 1.0 if available AND workload < 0.5
    - 0.7 if available AND 0.5 <= workload < 0.8
    - 0.3 if busy
    - 0.0 if off
    """
    agent_row = agent_df[agent_df['agent_id'] == agent_id]
    if len(agent_row) == 0:
        return 0.0

    agent_row = agent_row.iloc[0]
    availability_status = agent_row['availability_status']
    current_workload = agent_row['current_workload']

    if availability_status == 'off':
        return 0.0
    elif availability_status == 'busy':
        return 0.3
    elif availability_status == 'available':
        if current_workload < 0.5:
            return 1.0
        elif current_workload < 0.8:
            return 0.7
        else:
            return 0.3
    else:
        return 0.5


def calculate_csat_score(agent_df, agent_id):
    """
    Normalize agent's avg CSAT (1-5 scale) to 0-1.
    """
    agent_row = agent_df[agent_df['agent_id'] == agent_id]
    if len(agent_row) == 0:
        return 0.5

    avg_csat = agent_row.iloc[0]['avg_csat']
    return (avg_csat - 1) / 4  # Normalize 1-5 to 0-1


def calculate_workload_penalty(agent_df, agent_id):
    """
    Calculate workload penalty: penalize overloaded agents.

    Logic:
    penalty = max(0, (workload - 0.6) * 2.0), capped at 1.0

    If workload < 0.6: penalty = 0
    If workload = 0.8: penalty = (0.8 - 0.6) * 2.0 = 0.4
    If workload = 1.0: penalty = (1.0 - 0.6) * 2.0 = 0.8, capped at 1.0
    """
    agent_row = agent_df[agent_df['agent_id'] == agent_id]
    if len(agent_row) == 0:
        return 0.5

    current_workload = agent_row.iloc[0]['current_workload']
    penalty = max(0, (current_workload - 0.6) * 2.0)
    return min(1.0, penalty)


def calculate_routing_score(agent_df, agent_skills_df, training_catalog_df, agent_id, required_skill):
    """
    Calculate routing score for an (agent, case) pair.

    Formula:
    routing_score =
        0.40 * skill_match
      + 0.25 * proficiency_score
      + 0.15 * availability_score
      + 0.10 * csat_score
      - 0.10 * workload_penalty

    All components are normalized to [0, 1].
    """
    skill_match = calculate_skill_match(agent_skills_df, training_catalog_df, agent_id, required_skill)
    proficiency = calculate_proficiency_score(agent_skills_df, agent_id, required_skill)
    availability = calculate_availability_score(agent_df, agent_id)
    csat = calculate_csat_score(agent_df, agent_id)
    workload_penalty = calculate_workload_penalty(agent_df, agent_id)

    score = (
        0.40 * skill_match +
        0.25 * proficiency +
        0.15 * availability +
        0.10 * csat -
        0.10 * workload_penalty
    )

    return np.clip(score, 0, 1), skill_match, proficiency, availability, csat, workload_penalty


def generate_routing_recommendations(agents_df, agent_skills_df, training_catalog_df, cases_df):
    """
    For each open case, score all agents and rank top 3.
    """
    open_cases = cases_df[cases_df['case_status'] == 'open'].copy()

    recommendations = []

    for idx, case in open_cases.iterrows():
        case_id = case['case_id']
        required_skill = case['required_skill']

        # Score all agents
        agent_scores = []
        for agent_id in agents_df['agent_id']:
            score, skill_match, prof, avail, csat, penalty = calculate_routing_score(
                agents_df, agent_skills_df, training_catalog_df, agent_id, required_skill
            )

            agent_scores.append({
                'agent_id': agent_id,
                'agent_name': agents_df[agents_df['agent_id'] == agent_id]['agent_name'].values[0],
                'routing_score': score,
                'skill_match': skill_match,
                'proficiency': prof,
                'availability': avail,
                'csat': csat,
                'workload_penalty': penalty
            })

        # Sort by routing score and get top 3
        agent_scores_df = pd.DataFrame(agent_scores).sort_values('routing_score', ascending=False)
        top_3 = agent_scores_df.head(3)

        for rank, (_, agent_row) in enumerate(top_3.iterrows(), 1):
            # Generate reason
            reasons = []
            if agent_row['skill_match'] >= 1.0:
                reasons.append("skill expert")
            elif agent_row['skill_match'] >= 0.7:
                reasons.append("related skill")
            if agent_row['proficiency'] >= 0.7:
                reasons.append("high proficiency")
            if agent_row['availability'] >= 0.7:
                reasons.append("available")
            if agent_row['csat'] >= 0.8:
                reasons.append("high CSAT")
            if agent_row['workload_penalty'] <= 0.2:
                reasons.append("low workload")

            reason = " + ".join(reasons) if reasons else "good fit"

            recommendations.append({
                'case_id': case_id,
                'required_skill': required_skill,
                'case_priority': case['priority'],
                'rank': rank,
                'agent_id': agent_row['agent_id'],
                'agent_name': agent_row['agent_name'],
                'routing_score': round(agent_row['routing_score'], 3),
                'skill_match': round(agent_row['skill_match'], 2),
                'proficiency': round(agent_row['proficiency'], 2),
                'availability': round(agent_row['availability'], 2),
                'csat': round(agent_row['csat'], 2),
                'workload_penalty': round(agent_row['workload_penalty'], 2),
                'reason': reason
            })

    return pd.DataFrame(recommendations)


def ensure_output_dir():
    """Create data/processed/ if it doesn't exist."""
    output_dir = "data/processed"
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def main():
    """Run case routing recommendation engine."""
    print("=" * 70)
    print("SkillRoute AI: Case Routing Recommendation Engine")
    print("=" * 70)
    print()

    print("Loading data...")
    agents_df, agent_skills_df, cases_df = load_data()
    training_catalog_df = pd.read_csv("data/raw/training_catalog.csv")

    print(f"Routing {(cases_df['case_status'] == 'open').sum()} open cases...")
    recommendations_df = generate_routing_recommendations(
        agents_df, agent_skills_df, training_catalog_df, cases_df
    )

    # Save output
    output_dir = ensure_output_dir()
    output_path = f"{output_dir}/case_routing_recommendations.csv"
    recommendations_df.to_csv(output_path, index=False)

    # Print insights
    print()
    print("=" * 70)
    print("Case Routing Results")
    print("=" * 70)
    print()

    print("Sample: Top 10 Case-Agent Matches (rank 1 recommendations)")
    rank1_recs = recommendations_df[recommendations_df['rank'] == 1].sort_values('routing_score', ascending=False)
    print(rank1_recs[['case_id', 'required_skill', 'agent_id', 'agent_name', 'routing_score', 'reason']].head(10).to_string(index=False))

    print()
    print(f"Total recommendations: {len(recommendations_df)} (3 agents per open case)")
    print(f"  Avg routing_score (rank 1): {rank1_recs['routing_score'].mean():.3f}")
    print(f"  Max routing_score: {recommendations_df['routing_score'].max():.3f}")
    print()

    # Score distribution by rank
    print("Avg routing_score by rank:")
    for rank in [1, 2, 3]:
        rank_data = recommendations_df[recommendations_df['rank'] == rank]
        print(f"  Rank {rank}: {rank_data['routing_score'].mean():.3f}")

    print()
    print(f"✓ Case routing recommendations saved to: {output_path}")
    print()


if __name__ == "__main__":
    main()
