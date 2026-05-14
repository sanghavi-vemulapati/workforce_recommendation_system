"""
SkillRoute AI: Skill Gap Analysis

Analyzes demand vs. current capacity to identify which skills are understaffed.
Output: skill_gaps.csv with shortage severity per skill per week.
"""

import os
import pandas as pd
import numpy as np


def load_demand_forecast(path="data/raw/demand_forecast.csv"):
    """Load demand forecast data."""
    return pd.read_csv(path)


def calculate_skill_gaps(demand_forecast_df):
    """
    Calculate skill gaps (shortage severity) per skill per week.

    A skill has a gap if predicted_case_volume > current_skill_capacity.
    gap_severity = max(0, capacity_gap) / predicted_case_volume
    (normalized to 0-1, capped at 1.0)
    """
    gaps = []

    for _, row in demand_forecast_df.iterrows():
        predicted_volume = row['predicted_case_volume']
        current_capacity = row['current_skill_capacity']
        capacity_gap = row['capacity_gap']

        # Calculate gap severity: how short are we relative to demand?
        if predicted_volume > 0:
            gap_severity = min(1.0, max(0, capacity_gap) / predicted_volume)
        else:
            gap_severity = 0.0

        gaps.append({
            'skill': row['skill'],
            'forecast_week': row['forecast_week'],
            'predicted_case_volume': predicted_volume,
            'current_skill_capacity': current_capacity,
            'capacity_gap': capacity_gap,
            'gap_severity': round(gap_severity, 3),
            'has_shortage': capacity_gap > 0
        })

    return pd.DataFrame(gaps)


def get_top_shortage_skills(skill_gaps_df, top_n=5):
    """
    Identify the top N skills with the worst shortages (highest avg gap_severity).
    """
    avg_severity = skill_gaps_df.groupby('skill')['gap_severity'].mean().sort_values(ascending=False)
    return avg_severity.head(top_n)


def get_critical_weeks(skill_gaps_df, top_n=5):
    """
    Identify the top N weeks with the most severe shortages (highest avg gap_severity across skills).
    """
    avg_severity_by_week = skill_gaps_df.groupby('forecast_week')['gap_severity'].mean().sort_values(ascending=False)
    return avg_severity_by_week.head(top_n)


def ensure_output_dir():
    """Create data/processed/ if it doesn't exist."""
    output_dir = "data/processed"
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def main():
    """Run skill gap analysis and save results."""
    print("=" * 70)
    print("SkillRoute AI: Skill Gap Analysis")
    print("=" * 70)
    print()

    # Load data
    print("Loading demand forecast...")
    demand_forecast_df = load_demand_forecast()

    # Calculate gaps
    print("Calculating skill gaps...")
    skill_gaps_df = calculate_skill_gaps(demand_forecast_df)

    # Get insights
    top_shortage_skills = get_top_shortage_skills(skill_gaps_df, top_n=5)
    critical_weeks = get_critical_weeks(skill_gaps_df, top_n=5)

    # Save output
    output_dir = ensure_output_dir()
    output_path = f"{output_dir}/skill_gaps.csv"
    skill_gaps_df.to_csv(output_path, index=False)

    print()
    print("=" * 70)
    print("Skill Gap Analysis Results")
    print("=" * 70)
    print()

    print("Top 5 Skills with Worst Shortages (by avg gap_severity):")
    for skill, severity in top_shortage_skills.items():
        print(f"  {skill:<30} severity: {severity:.2%}")

    print()
    print("Critical Weeks (highest avg gap_severity):")
    for week, severity in critical_weeks.items():
        print(f"  {week:<30} severity: {severity:.2%}")

    print()
    print(f"✓ Skill gaps saved to: {output_path}")
    print(f"  Total records: {len(skill_gaps_df)}")
    print()


if __name__ == "__main__":
    main()
