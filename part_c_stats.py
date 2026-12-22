import pandas as pd
import numpy as np
import json
from pathlib import Path


# Create output folder
Path("outputs").mkdir(exist_ok=True)

# Load cleaned tickets
df = pd.read_csv("data/clean/tickets.csv")

# Keep only closed tickets
closed = df[df["resolution_hours"].notna()].copy()

values = closed["resolution_hours"].astype(float)

# -----------------------------
# TASK 1A: DESCRIPTIVE STATISTICS
# -----------------------------

descriptives = {
    "n": len(values),
    "mean": values.mean(),
    "median": values.median(),
    "std_sample": values.std(ddof=1),
    "std_population": values.std(ddof=0),
    "skew": values.skew(),
    "q1": values.quantile(0.25),
    "q3": values.quantile(0.75)
}

descriptive_df = pd.DataFrame(
    descriptives.items(),
    columns=["metric", "value"]
)

descriptive_df.to_csv(
    "outputs/descriptives.csv",
    index=False
)

# -----------------------------
# TASK 1B: OUTLIER DETECTION
# -----------------------------

q1 = values.quantile(0.25)
q3 = values.quantile(0.75)
iqr = q3 - q1

outlier_results = []

# IQR method
for multiplier in [1.0, 1.5, 3.0]:
    upper_fence = q3 + multiplier * iqr
    count = int((values > upper_fence).sum())

    outlier_results.append({
        "method": "IQR",
        "parameter": multiplier,
        "count": count
    })

# Z-score method using population standard deviation
z_scores = (values - values.mean()) / values.std(ddof=0)

z_count = int((z_scores.abs() > 3).sum())

outlier_results.append({
    "method": "z-score",
    "parameter": 3,
    "count": z_count
})

outlier_df = pd.DataFrame(outlier_results)

outlier_df.to_csv(
    "outputs/outliers.csv",
    index=False
)

# Display results
print("\nDESCRIPTIVE STATISTICS")
print(descriptive_df.to_string(index=False))

print("\nOUTLIER RESULTS")
print(outlier_df.to_string(index=False))

print("\nTask 1 files created successfully!")
# -----------------------------
# TASK 2A: SAMPLING
# -----------------------------

# Simple Random Sample
srs = closed.sample(400, random_state=7)

# Stratified Sample
stratified = closed.groupby(
    "city", group_keys=False
).sample(frac=400 / len(closed), random_state=7)

# Convenience Sample
convenience = closed.sort_values(
    ["city", "ticket_id"]
).head(400)


# Calculate City Total Variation Distance
population_city_share = closed["city"].value_counts(normalize=True)

def calculate_city_tvd(sample):
    sample_city_share = sample["city"].value_counts(normalize=True)

    all_cities = population_city_share.index.union(
        sample_city_share.index
    )

    difference = (
        sample_city_share.reindex(all_cities, fill_value=0)
        - population_city_share.reindex(all_cities, fill_value=0)
    ).abs()

    return difference.sum() / 2


population_mean = values.mean()

sampling_results = []

for method, sample in [
    ("srs", srs),
    ("stratified", stratified),
    ("convenience", convenience)
]:
    sampling_results.append({
        "method": method,
        "n": len(sample),
        "mean_error": abs(sample["resolution_hours"].mean() - population_mean),
        "city_tvd": calculate_city_tvd(sample)
    })

sampling_df = pd.DataFrame(sampling_results)

sampling_df.to_csv(
    "outputs/sampling.csv",
    index=False
)


# -----------------------------
# TASK 2B: CENTRAL LIMIT THEOREM
# -----------------------------

rng = np.random.default_rng(42)

sample_means = []

for _ in range(500):
    sample = rng.choice(
        values.to_numpy(),
        size=50,
        replace=True
    )

    sample_means.append(sample.mean())

sample_means = np.array(sample_means)

theoretical_se = values.std(ddof=0) / np.sqrt(50)

empirical_sd = sample_means.std(ddof=1)

clt_results = {
    "empirical_sd_of_means": float(empirical_sd),
    "theoretical_se": float(theoretical_se),
    "ratio": float(empirical_sd / theoretical_se),
    "skew_of_means": float(pd.Series(sample_means).skew()),
    "skew_of_population": float(values.skew())
}

with open("outputs/clt.json", "w") as f:
    json.dump(clt_results, f, indent=4)


# Display results
print("\nSAMPLING RESULTS")
print(sampling_df.to_string(index=False))

print("\nCLT RESULTS")
print(json.dumps(clt_results, indent=4))

print("\nTask 2 files created successfully!")

# -----------------------------
# TASK 3: HYPOTHESIS TESTS
# -----------------------------

from scipy import stats

alpha = 0.05
hypothesis_results = []


# T1: One-sample t-test
# H0: Mean resolution time = 24 hours

n = len(values)
mean_value = values.mean()
sample_sd = values.std(ddof=1)

t1_stat = (mean_value - 24) / (sample_sd / np.sqrt(n))
t1_p = 2 * stats.t.sf(abs(t1_stat), df=n - 1)

hypothesis_results.append({
    "test_id": "T1",
    "description": "One-sample test: mean resolution time = 24 hours",
    "statistic": t1_stat,
    "df": n - 1,
    "p_value": t1_p,
    "decision": "reject_H0" if t1_p < alpha else "fail_to_reject_H0"
})


# T2: Weekday vs Weekend
# H0: Weekday and weekend means are equal

closed["created_at"] = pd.to_datetime(closed["created_at"])

weekday = closed[
    closed["created_at"].dt.dayofweek < 5
]["resolution_hours"].astype(float)

weekend = closed[
    closed["created_at"].dt.dayofweek >= 5
]["resolution_hours"].astype(float)

t2_stat = (
    (weekday.mean() - weekend.mean())
    / np.sqrt(
        weekday.var(ddof=1) / len(weekday)
        + weekend.var(ddof=1) / len(weekend)
    )
)

t2_df = len(weekday) + len(weekend) - 2
t2_p = 2 * stats.t.sf(abs(t2_stat), df=t2_df)

hypothesis_results.append({
    "test_id": "T2",
    "description": "Weekday vs weekend mean resolution time",
    "statistic": t2_stat,
    "df": t2_df,
    "p_value": t2_p,
    "decision": "reject_H0" if t2_p < alpha else "fail_to_reject_H0"
})


# T3: Paired t-test for 30 agents
# H0: Mean before-after difference = 0

agents = pd.read_csv("data/agents.csv")

differences = (
    agents["hours_before"] - agents["hours_after"]
)

t3_stat = (
    differences.mean()
    / (differences.std(ddof=1) / np.sqrt(len(differences)))
)

t3_df = len(differences) - 1
t3_p = 2 * stats.t.sf(abs(t3_stat), df=t3_df)

hypothesis_results.append({
    "test_id": "T3",
    "description": "Paired test: agent hours before vs after",
    "statistic": t3_stat,
    "df": t3_df,
    "p_value": t3_p,
    "decision": "reject_H0" if t3_p < alpha else "fail_to_reject_H0"
})


# T4: One-way ANOVA across four metro cities
# H0: All four city means are equal

metro_cities = [
    "Bengaluru",
    "Delhi",
    "Hyderabad",
    "Mumbai"
]

city_groups = [
    closed.loc[
        closed["city"] == city,
        "resolution_hours"
    ].astype(float)
    for city in metro_cities
]

t4_stat, t4_p = stats.f_oneway(*city_groups)

hypothesis_results.append({
    "test_id": "T4",
    "description": "One-way ANOVA: four metro city means",
    "statistic": t4_stat,
    "df": 3,
    "p_value": t4_p,
    "decision": "reject_H0" if t4_p < alpha else "fail_to_reject_H0"
})


# T5: Chi-square independence test
# H0: Channel mix is independent of city

metro_data = closed[
    closed["city"].isin(metro_cities)
]

contingency_table = pd.crosstab(
    metro_data["city"],
    metro_data["channel"]
)

t5_stat, t5_p, t5_df, expected = stats.chi2_contingency(
    contingency_table,
    correction=False
)

hypothesis_results.append({
    "test_id": "T5",
    "description": "Chi-square: city and channel independence",
    "statistic": t5_stat,
    "df": t5_df,
    "p_value": t5_p,
    "decision": "reject_H0" if t5_p < alpha else "fail_to_reject_H0"
})


# Save results

hypothesis_df = pd.DataFrame(hypothesis_results)

hypothesis_df.to_csv(
    "outputs/hypothesis_tests.csv",
    index=False
)

print("\nHYPOTHESIS TEST RESULTS")
print(hypothesis_df.to_string(index=False))

print("\nTask 3 files created successfully!")

# -----------------------------
# TASK 4A: CONFIDENCE INTERVALS
# -----------------------------

confidence_results = []

for city in metro_cities:
    city_values = closed.loc[
        closed["city"] == city,
        "resolution_hours"
    ].astype(float)

    n = len(city_values)
    mean = city_values.mean()
    se = city_values.std(ddof=1) / np.sqrt(n)

    critical_value = stats.t.ppf(0.975, df=n - 1)

    lower = mean - critical_value * se
    upper = mean + critical_value * se

    confidence_results.append({
        "city": city,
        "n": n,
        "mean": mean,
        "lower_95": lower,
        "upper_95": upper
    })

confidence_df = pd.DataFrame(confidence_results)

confidence_df.to_csv(
    "outputs/confidence_intervals.csv",
    index=False
)


# -----------------------------
# TASK 4B: TYPE I AND TYPE II ERROR RATES
# -----------------------------

error_scenarios = [
    (24, 40),
    (28, 40),
    (24, 160),
    (28, 160)
]

error_results = []

for true_mean, sample_size in error_scenarios:

    rng = np.random.default_rng(11)

    population = (
        values.to_numpy()
        - values.mean()
        + true_mean
    )

    critical_value = stats.t.ppf(
        0.975,
        df=sample_size - 1
    )

    rejections = 0
    studies = 2000

    for _ in range(studies):

        sample = rng.choice(
            population,
            size=sample_size,
            replace=True
        )

        sample_mean = sample.mean()
        sample_sd = sample.std(ddof=1)

        t_stat = (
            (sample_mean - 24)
            / (sample_sd / np.sqrt(sample_size))
        )

        if abs(t_stat) > critical_value:
            rejections += 1

    rejection_rate = rejections / studies

    error_results.append({
        "true_mean": true_mean,
        "sample_size": sample_size,
        "rejection_rate": rejection_rate
    })


error_df = pd.DataFrame(error_results)

error_df.to_csv(
    "outputs/error_rates.csv",
    index=False
)


# Display results

print("\nCONFIDENCE INTERVALS")
print(confidence_df.to_string(index=False))

print("\nERROR RATES")
print(error_df.to_string(index=False))

print("\nTask 4 files created successfully!")