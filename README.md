# SkillRoute AI: Workforce Skill Recommendation & Case Routing System

## Business Problem

In a fintech customer support operation like PayPal's, two interconnected challenges emerge:

1. **Skill Gaps in Workforce**: Demand for certain skills (e.g., fraud review, payment disputes) grows unpredictably. Existing agents cannot handle the volume, leading to longer resolution times, higher escalations, and poor customer satisfaction (CSAT).

2. **Suboptimal Case Routing**: Cases are routed based on simple rules (e.g., "first available agent") rather than optimal matching. A case requiring fraud expertise might be routed to an agent with only mediocre fraud skills when a specialist is available.

## Solution: A Recommendation & Routing System

**SkillRoute AI** provides a data-driven solution:

- **Skill Gap Analysis**: Forecast demand 12 weeks ahead; identify which skills will be understaffed.
- **Training Recommendations**: Suggest which agents should be trained on which skills, using a multi-factor scoring system that accounts for skill importance, agent performance, training effort, and related skills.
- **Case Routing Recommendations**: For each incoming case, rank the top 3 best agents by skill match, proficiency, availability, and CSAT, improving resolution time and SLA compliance.
- **Impact Simulation**: Compare baseline (random/simple) routing vs. recommended routing; measure improvements in resolution time, SLA compliance, workload balance, and escalation risk.
- **Interactive Dashboard**: Visualize skill gaps, recommendations, and simulation results with filters for skill, priority, language, and location.

This is not a reporting tool—it is a **prescriptive decision-support system** that recommends concrete actions (train agent X on skill Y; route case Z to agent A) before the business executes them.

---

## Data Model

### Overview
Six interconnected CSV datasets model a complete workforce ecosystem:

```
Agents                  ← who we have
    ↓
Agent Skills           ← what each agent knows
    ↓
Cases                   ← what customers need (historical + open)
    ↓
Historical Routing      ← how cases were routed in the past
    ↓
Demand Forecast         ← what will be needed in 12 weeks
    ↓
Training Catalog        ← what skills can be trained
```

### 1. `agents.csv` (100 agents)
| Column | Type | Meaning |
|--------|------|---------|
| agent_id | str | Unique identifier (A001–A100) |
| agent_name | str | Human name |
| location | str | One of: US, IN, PH, MX, UK |
| language | str | One of: en, es, hi, tl |
| tenure_months | int | Months at company; ranges 1–84 |
| current_workload | float | 0.0–1.0; higher = busier |
| max_capacity_per_day | int | Cases/day agent can handle (8–16) |
| avg_csat | float | Average customer satisfaction (1–5 scale) |
| avg_resolution_time_minutes | int | Typical resolution time in minutes |
| availability_status | str | "available", "busy", or "off" |

**Use**: Baseline agent capability and state.

### 2. `agent_skills.csv` (~250 rows, 2–5 skills per agent)
| Column | Type | Meaning |
|--------|------|---------|
| agent_id | str | References `agents.agent_id` |
| skill | str | One of 15 skills (see Skills list below) |
| proficiency_score | float | 0.5–1.0; how good at this skill |
| cases_handled_last_90d | int | Work volume for this skill recently |
| success_rate | float | % cases resolved correctly on first attempt |
| avg_resolution_time_minutes | int | Time for this skill (lower = faster) |
| last_used_date | date | When skill was last applied |

**Use**: Skill-level agent capabilities; used for skill matching and routing.

### 3. `cases.csv` (10,000 historical + 1,000 open = 11,000 total)
| Column | Type | Meaning |
|--------|------|---------|
| case_id | str | Unique identifier (C00001–C11000) |
| created_at | datetime | When case was opened |
| customer_segment | str | One of: retail, SMB, enterprise |
| product | str | One of: PayPal Wallet, Venmo, Pay Later, Braintree, Hyperwallet |
| issue_type | str | One of: billing, security, dispute, technical, compliance |
| required_skill | str | Skill most suited to resolve (one of 15) |
| priority | str | One of: low, medium, high, critical |
| language | str | One of: en, es, hi, tl |
| estimated_handle_time | int | Minutes to resolve if routed optimally |
| sla_hours | int | Must resolve within this window (4–48 hours) |
| channel | str | One of: phone, email, chat, social |
| case_status | str | "resolved" (historical) or "open" (new) |

**Use**: Case characteristics; basis for skill-demand forecasting and routing.

### 4. `historical_routing.csv` (~10,000 rows; resolved cases only)
| Column | Type | Meaning |
|--------|------|---------|
| case_id | str | References `cases.case_id` |
| agent_id | str | Who was assigned (references `agents.agent_id`) |
| assigned_at | datetime | When assigned to agent |
| resolved_at | datetime | When case closed |
| resolution_time_minutes | int | resolved_at − assigned_at |
| csat | float | Customer satisfaction (1–5) for this case |
| reopened_flag | bool | Case reopened within 7 days |
| escalated_flag | bool | Case escalated to senior agent/manager |

**Use**: Past performance baseline; validates agent capabilities and identifies routing patterns.

### 5. `demand_forecast.csv` (15 skills × 12 weeks = 180 rows)
| Column | Type | Meaning |
|--------|------|---------|
| forecast_week | str | "W1"–"W12" (next 12 weeks) |
| skill | str | One of 15 skills |
| predicted_case_volume | int | Cases/week forecasted for this skill |
| current_skill_capacity | int | Cases/week that current agents can handle |
| capacity_gap | int | predicted − current (negative = surplus) |

**Use**: Identifies skill shortages; drives training recommendations.

### 6. `training_catalog.csv` (15 rows; one per skill)
| Column | Type | Meaning |
|--------|------|---------|
| skill | str | One of 15 skills |
| training_hours_required | int | Hours to train an agent to proficiency |
| difficulty_score | float | 0.2–1.0; harder skills = higher score |
| related_skills | str | Comma-separated list of related skills |
| expected_productivity_gain | float | 0.05–0.30; improvement after training |

**Use**: Determines training effort; enables related-skill boosts in scoring.

---

## Skills (15 Total)

### High-Demand Skills (5)
- `payment_disputes`
- `refunds`
- `failed_transactions`
- `account_limits`
- `fraud_review`

### Critical Skills (4, rare but essential)
- `compliance_review`
- `risk_escalation`
- `kyc_verification`
- `chargebacks`

### Standard Skills (6)
- `merchant_onboarding`
- `subscription_billing`
- `wallet_transfer`
- `password_recovery`
- `buyer_protection`
- `seller_protection`

---

## Scoring Logic

### 1. Training Recommendation Score

**Goal**: Identify which agents should learn which skills to close skill gaps.

**Formula**:
```
training_score =
    0.35 * capacity_gap_importance
  + 0.25 * related_skill_similarity
  + 0.20 * agent_performance
  - 0.20 * training_effort
```

**Components**:

- **`capacity_gap_importance` (0–1)**: Normalized (0–1) future skill shortage.
  ```
  = max(0, capacity_gap_in_week_12) / max_all_gaps
  ```
  High-demand/critical skills get higher weight.

- **`related_skill_similarity` (0–1)**: How many related skills agent already has.
  ```
  = count(agent_skills ∩ related_skills_for_target_skill) / len(related_skills_for_target_skill)
  ```
  Agent with 3 related skills scores higher than one with 0.

- **`agent_performance` (0–1)**: Normalized (0–1) blend of CSAT, success rate, and tenure.
  ```
  = (norm(avg_csat) + norm(success_rate) + norm(tenure_months)) / 3
  ```
  Top performers should get priority for upskilling.

- **`training_effort` (0–1)**: Normalized (0–1) training hours and difficulty.
  ```
  = (norm(training_hours) + norm(difficulty_score)) / 2
  ```
  Penalizes long/hard trainings. Deducted from the score (negative weight).

**Output**: 
- Top 5 recommended skills per agent (ranked by score).
- Top 5 recommended agents per skill (ranked by score).

---

### 2. Case Routing Score

**Goal**: For each open case, rank agents by who can resolve it best.

**Formula**:
```
routing_score =
    0.40 * skill_match
  + 0.25 * proficiency_score
  + 0.15 * availability_score
  + 0.10 * csat_score
  - 0.10 * workload_penalty
```

**Components**:

- **`skill_match` (0–1)**: Does agent have the required skill?
  ```
  = 1.0 if agent has required_skill
  = 0.7 if agent has a related_skill
  = 0.3 if agent has any other skill
  = 0.0 if agent has no skills (rare)
  ```

- **`proficiency_score` (0–1)**: Agent's proficiency in the required (or related) skill.
  ```
  = agent_skills[skill].proficiency_score  (0.5–1.0 → normalized to 0–1)
  ```

- **`availability_score` (0–1)**: Is agent available and not overloaded?
  ```
  = 1.0 if availability_status = "available" AND current_workload < 0.5
  = 0.7 if availability_status = "available" AND 0.5 ≤ current_workload < 0.8
  = 0.3 if availability_status = "busy"
  = 0.0 if availability_status = "off"
  ```

- **`csat_score` (0–1)**: Agent's average customer satisfaction.
  ```
  = norm(avg_csat)  (1–5 range → 0–1)
  ```

- **`workload_penalty` (0–1)**: Penalize if agent is overloaded.
  ```
  = max(0, current_workload - 0.6) * 2  (capped at 1.0)
  ```
  If workload ≥ 0.6, penalty increases; if < 0.6, penalty = 0.

**Output**:
- Top 3 recommended agents per open case.
- For each recommendation: agent_id, agent_name, routing_score, reason (e.g., "skill expert + available").

---

## Simulation: Baseline vs. Recommended Routing

### Baseline Routing
For each historical case, assign a random available agent with the required skill (or any agent if none have it).

### Recommended Routing
For each historical case, assign the agent with the highest routing_score.

### Metrics Compared
- **Avg Routing Score**: Higher = better matches.
- **Avg Expected Resolution Time**: Recommendation should reduce this.
- **SLA Compliance Rate**: % cases resolved within SLA hours.
- **Workload Balance (Std Dev)**: More balanced = better; lower is better.
- **Skill Coverage Rate**: % cases routed to agent with required skill.
- **Estimated Escalation Risk**: Based on proficiency and CSAT; lower is better.

---

## Project Structure

```
paypal_workforce_recommendation_system/
├── README.md                          ← this file
├── requirements.txt                   ← dependencies
├── data/
│   ├── raw/                           ← generated CSVs land here
│   │   ├── agents.csv
│   │   ├── agent_skills.csv
│   │   ├── cases.csv
│   │   ├── demand_forecast.csv
│   │   ├── training_catalog.csv
│   │   └── historical_routing.csv
│   └── processed/                     ← for future processed datasets
├── src/
│   ├── generate_synthetic_data.py     ← data generation (ready now)
│   ├── skill_gap_analysis.py          ← identify top shortage skills (future)
│   ├── recommend_skills.py            ← training recommendations (future)
│   ├── route_cases.py                 ← routing recommendations (future)
│   └── evaluate_simulation.py          ← before/after metrics (future)
├── app/
│   └── dashboard.py                   ← Streamlit dashboard (future)
├── notebooks/
│   └── 01_data_exploration.ipynb      ← EDA & validation (future)
└── tests/
    ├── test_data_generation.py        ← unit tests (future)
    └── test_routing.py                ← routing logic tests (future)
```

---

## How to Run Locally

### 1. Clone / Download the Project
```bash
cd /Users/sanghavi/Documents/Datascience/projects3/paypal_workforce_recommendation_system
```

### 2. Create a Virtual Environment (Recommended)
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Complete MVP Pipeline

```bash
# Step 1: Generate synthetic data (raw datasets)
python src/generate_synthetic_data.py

# Step 2: Analyze skill gaps across 12-week forecast
python src/skill_gap_analysis.py

# Step 3: Generate training recommendations
python src/recommend_skills.py

# Step 4: Generate case routing recommendations
python src/route_cases.py

# Step 5: Evaluate impact (baseline vs. recommended routing)
python src/evaluate_simulation.py

# Step 6: Launch interactive dashboard
streamlit run app/dashboard.py
```

**Expected Output**:
- `data/raw/` — 6 input datasets (agents, skills, cases, forecast, catalog, routing history)
- `data/processed/` — 4 output CSV files:
  - `skill_gaps.csv` (180 rows) — skill shortages by week
  - `training_recommendations.csv` (1,154 rows) — agent-skill training pairs
  - `case_routing_recommendations.csv` (3,000 rows) — top 3 agents per case
  - `simulation_results.csv` (6 rows) — before/after metrics
- **Streamlit Dashboard** opens at http://localhost:8501

**Dashboard Sections**:
1. **Overview** — Project summary, key stats
2. **Skill Gap Analysis** — Demand vs. capacity charts, shortage trends
3. **Training Recommendations** — Skills to train per agent, top overall recommendations
4. **Case Routing** — Best agents for each case, routing score breakdown, statistics
5. **Simulation Results** — Baseline vs. recommended routing impact metrics

---

## Project Architecture (ASCII Diagram)

```
┌─────────────────────────────────────────────────────────────────┐
│  INPUT: Synthetic Datasets                                      │
│  ├── agents.csv                                                 │
│  ├── agent_skills.csv                                           │
│  ├── cases.csv                                                  │
│  ├── historical_routing.csv                                     │
│  ├── demand_forecast.csv                                        │
│  └── training_catalog.csv                                       │
└────────────────────┬────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────┐
│  ANALYSIS LAYER                                                 │
├─────────────────────────────────────────────────────────────────┤
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ skill_gap_analysis.py                                  │   │
│  │ → Forecast demand vs. capacity                         │   │
│  │ → Identify top shortage skills (W1–W12)                │   │
│  └────────┬──────────────────────────────────────────────┘   │
│           │                                                    │
│           ├──────────────────────┬──────────────────┐         │
│           ▼                      ▼                  ▼         │
│  ┌──────────────────┐  ┌──────────────────┐  ┌────────────┐  │
│  │ recommend_skills │  │  route_cases.py  │  │ evaluate_  │  │
│  │      .py         │  │                  │  │ simulation │  │
│  │                  │  │ Top 3 agents per │  │   .py      │  │
│  │ Top 5 skills per │  │ case (routing    │  │            │  │
│  │ agent; Top 5     │  │ score formula)   │  │ Before/    │  │
│  │ agents per skill │  └──────────────────┘  │ After      │  │
│  │ (training_score  │                        │ metrics    │  │
│  │ formula)         │                        └────────────┘  │
│  └──────────────────┘                                        │
└─────────────────────────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────┐
│  OUTPUT: Recommendations & Metrics                              │
│  ├── Skill gap trends                                          │
│  ├── Training recommendations (agent + skill pairs)             │
│  ├── Case routing recommendations (top 3 agents per case)       │
│  ├── Baseline vs. recommended simulation results                │
│  └── KPIs: SLA compliance, avg resolution time, workload bal.   │
└────────────────────┬────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────┐
│  STREAMLIT DASHBOARD (app/dashboard.py)                        │
├─────────────────────────────────────────────────────────────────┤
│  • Project Overview                                             │
│  • Skill Gap Analysis (charts, filters by skill)                │
│  • Training Recommendations (rank agents per skill)             │
│  • Case Routing (top 3 agents per case)                         │
│  • Simulation Results (before/after metrics)                    │
│  • Filters: skill, priority, language, location                │
└─────────────────────────────────────────────────────────────────┘
```

---

## Future Improvements (Roadmap)

### Phase 2: Enhanced Models
1. **ML Resolution Time Predictor**: Build XGBoost/RandomForest model to predict resolution time based on agent, skill, case features; integrate into routing score.
2. **Learning-to-Rank (LTR)**: Use gradient boosting (LightGBM) to rank agents per case using historical data; self-tune weights.
3. **Skill Affinity Clustering**: Use embeddings to discover hidden skill relationships; improve related_skill_similarity scoring.

### Phase 3: Optimization & Scheduling
1. **OR-Tools Constraints**: Multi-agent scheduling that respects:
   - Training capacity (how many agents can train simultaneously)
   - SLA hard constraints
   - Workload fairness
2. **Case Queue Optimization**: Batch-assign cases to agents using VRP/assignment solvers; minimize avg resolution time globally.

### Phase 4: Experiment & MLOps
1. **MLflow Integration**: Log training recommendations, routing strategies, and simulation outcomes; A/B test recommendations in production.
2. **Model Registry**: Version skill-matching and routing models; enable rollback.
3. **Automated Retraining**: Retrain models weekly on new historical_routing data; monitor drift.

### Phase 5: Real-Time & Deployment
1. **FastAPI Service**: Expose routing recommendations via REST API; support real-time case assignments.
2. **Streaming Events**: Integrate with Kafka/Pub-Sub; respond to case arrivals and skill completions in real-time.
3. **LLM Explanation Layer**: Use Claude to generate human-readable explanations ("Agent Sarah is recommended because she has fraud expertise + 4.8★ CSAT + low workload").

### Phase 6: Advanced Analytics
1. **Causal Analysis**: Estimate true impact of recommendations; control for confounders.
2. **Demand Forecasting Model**: Replace simple forecast with ARIMA/Prophet; account for seasonality and trends.
3. **Agent Burnout Risk**: Predict which agents are at risk of attrition; recommend training as career-development, not just gap-filling.

---

## Interview Talking Points

1. **Problem Understanding**: Why this matters to fintech operations—skill gaps = SLA misses = customer churn.
2. **Data Design**: Six-table schema is relational and realistic; demonstrates understanding of operational data.
3. **Multi-Objective Scoring**: Not a black-box model; transparent, interpretable formulas with clear business weights.
4. **End-to-End Thinking**: From forecasting → gap detection → recommendations → simulation → dashboards.
5. **Modularity**: Each script handles one concern; easy to test, swap, or upgrade components (e.g., swap training_score formula).
6. **Scalability Roadmap**: Mentions OR-Tools, MLflow, FastAPI, streaming—shows awareness of production constraints.

---

## Questions? Issues?

For feedback or issues, visit https://github.com/anthropics/claude-code/issues.

---

**Author**: Data Scientist / ML Engineer  
**Last Updated**: May 2026
