import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    closed = tickets.dropna(subset=["resolution_hours"])

    city_means = (
        closed[closed["city"].isin(METRO_CITIES)]
        .groupby("city")["resolution_hours"]
        .mean()
        .reindex(METRO_CITIES)
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    city_means.plot(kind="bar", ax=ax)

    ax.set_title(
        f"Average Resolution Time by City (Overall: {closed['resolution_hours'].mean():.1f} Hours)"
    )
    ax.set_xlabel("City")
    ax.set_ylabel("Mean Resolution Hours")
    ax.set_ylim(bottom=0)

    return fig


def chart_resolution_hist(tickets):
    closed = tickets.dropna(subset=["resolution_hours"])

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(
        closed["resolution_hours"],
        bins=20,
        edgecolor="black"
    )

    ax.set_title(
        f"Resolution Time Distribution (Median: {closed['resolution_hours'].median():.1f} Hours)"
    )
    ax.set_xlabel("Resolution Hours")
    ax.set_ylabel("Number of Tickets")

    return fig


def chart_corr_heatmap(features):
    numeric_features = features.select_dtypes(include="number")
    correlation = numeric_features.corr()

    fig, ax = plt.subplots(figsize=(12, 9))

    image = ax.imshow(
        correlation,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    ax.set_xticks(range(len(correlation.columns)))
    ax.set_yticks(range(len(correlation.columns)))

    ax.set_xticklabels(
        correlation.columns,
        rotation=90
    )
    ax.set_yticklabels(correlation.columns)

    ax.set_title(
        f"Subscriber Feature Correlations ({len(correlation.columns)} Numeric Features)"
    )

    fig.colorbar(image, ax=ax)

    fig.tight_layout()

    return fig