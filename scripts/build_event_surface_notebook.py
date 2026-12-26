"""Build or execute the dynamic event volatility and correlation research notebook."""

import argparse
from pathlib import Path
import nbformat as nbf
from build_mioe_notebooks import execute


def notebook():
    cells = []

    def md(source):
        cells.append(nbf.v4.new_markdown_cell(source.strip()))

    def code(source):
        cells.append(nbf.v4.new_code_cell(source.strip()))

    md(r"""
# Dynamic event volatility and correlation

**Kalshi NYC daily high temperature · Historical replay**

How do correlations between exclusive temperature buckets evolve before settlement? This study tests their predictability, the role of distribution shape, and the value of covariance forecasts for hedging. It also checks whether residual trades and synchronized complete sets survive modeled costs.

Run from the repository root. The notebook reads the saved walk-forward tables. Rebuild them with `python -m chronokalshi.event_surface.run` using the repository's replay data and its `mioe` and `conviction` dependencies. Use `EVENT_SURFACE_RESULTS` to select a different results directory. Change `H` below to explore the visualizations for another holding period. The historical animation uses the 30-minute run.
""")
    code(r"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from IPython.display import Markdown, display
from chronokalshi.event_surface.report import (forecasts, negative_sign_benchmark, strategies,
                                                signed_surface, transition_rates)
from chronokalshi.event_surface.evaluation import block_interval
from chronokalshi.mioe import HORIZONS

ROOT = Path(os.environ.get("EVENT_SURFACE_RESULTS", "data/event_surface"))
H = 30
MIN_DAYS = 10
if not (ROOT / "events.parquet").exists():
    raise FileNotFoundError(f"Run python -m chronokalshi.event_surface.run to build {ROOT}")

pio.templates.default = "plotly_white"
pio.renderers.default = "plotly_mimetype"
pd.set_option("display.max_rows", 30)
pd.set_option("display.precision", 4)
events = pd.read_parquet(ROOT / "events.parquet")
horizons = [h for h in HORIZONS if (ROOT / str(h) / "folds.parquet").exists()]
if not horizons:
    raise FileNotFoundError(f"No completed horizon studies under {ROOT}")
if H not in horizons:
    H = horizons[0]
    print(f"Showing the available {H}-minute run.")

def read(name, h=None):
    if h is not None:
        return pd.read_parquet(ROOT / str(h) / f"{name}.parquet")
    return pd.concat([read(name, h) for h in horizons], ignore_index=True)

def grid_heat(data, x, y, color, title, limit=(-1, 1), colorscale="RdBu_r"):
    grid = data.pivot(index=y, columns=x, values=color).sort_index().sort_index(axis=1)
    return go.Figure(go.Heatmap(x=grid.columns, y=grid.index, z=grid.to_numpy(),
                               zmin=limit[0], zmax=limit[1], colorscale=colorscale,
                               colorbar=dict(title=color), hoverongaps=False)).update_layout(
                                   title=title, xaxis_title=x, yaxis_title=y)

display(events.groupby("provider").day.agg(["min", "max", "count"]))
display(read("folds", H))
""")
    md(r"""
## Literature and what transfers

| Research | Application to daily high markets |
| --- | --- |
| State-contingent pricing | Each YES position is a unit payment in a single temperature state. Complete YES sets pay $1 and complete NO sets pay $n-1. Exchange spreads, fees, collateral and synchronization determine attainable bounds. [Arrow and Debreu (1954)](https://www.cis.upenn.edu/~mkearns/teaching/cgt/arrow-debreu.pdf) |
| Prediction-market prices and combinatorial arbitrage | Risk aversion and belief dispersion can separate prices from objective probabilities. Combinatorial consistency motivates a simplex projection for forecasting and a separate raw-price screen for executable inconsistencies. [Wolfers and Zitzewitz (2006)](https://www.nber.org/papers/w12200) · [Kroer et al. (2016)](https://arxiv.org/abs/1606.02825) |
| Compositional data | Log contrasts represent relative mass changes in a space of dimension $n-1$. Near-boundary buckets need explicit treatment. Here log ratios use a 0.5 percentage point floor and a local Jacobian to map risk forecasts back to probability units. [Aitchison (1982)](https://doi.org/10.1111/j.2517-6161.1982.tb01195.x) · [Egozcue et al. (2003)](https://doi.org/10.1023/A:1023818214614) |
| Dynamic conditional correlation | A separation of conditional variance and correlation carries over. This study uses shrunk, fixed-parameter updates, with separate raw, coherent bucket and log-ratio models. A full Gaussian GARCH likelihood would have to account for bounded observations, asynchronous marks, and singularity on the simplex. [Engle (2002)](https://doi.org/10.1198/073500102288618487) |
| Forecast evolution and Bayesian filtering | Updating posterior settlement probabilities creates martingale increments under a correctly specified information set. A Bayesian state-space model could learn latent final temperature from successive observations and releases. The empirical replay uses saved forecasts and a rule-based classification of observed state. [Heath and Jackson (1994)](https://www.math.cmu.edu/~heath/download/JournalArticle.pdf) · [Särkkä and Svensson (2023)](https://www.cambridge.org/core/books/bayesian-filtering-and-smoothing/F88740E8D25010CF3119A5CA379FA37A) |
| Digital options and implied distributions | A bucket pays the difference of two digital threshold claims. Coherent bucket mass is a finite-resolution analogue of extracting state prices from vanilla options. Implied temperature dispersion describes uncertainty about settlement. Changes in bucket prices describe the evolution of that distribution. [Breeden and Litzenberger (1978)](https://doi.org/10.1086/296025) |
| Volatility skew, dispersion and correlation trading | Pooling by strike relative to the mean serves the role of moneyness. Quadratic portfolio-risk accounting transfers directly. These buckets share a single categorical payoff, so a dynamically hedged shape portfolio has a different payoff from a variance or dispersion swap. [Driessen, Maenhout and Vilkov (2009)](https://doi.org/10.1111/j.1540-6261.2009.01467.x) |
| Statistical arbitrage | Regressing out common movements motivates residual and hedged spreads. Mean reversion and net returns require their own out-of-sample tests, particularly with short time to settlement and sparse fills. [Avellaneda and Lee (2010)](https://doi.org/10.1080/14697680903124632) |

## A benchmark from conditional settlement uncertainty

Let $Y$ be the one-hot settlement vector and $p_t = E[Y mid mathcal F_t]$. For $C(p)=operatorname{diag}(p)-pp^	op$, the law of total conditional covariance between decision time $t$ and a later time $u$ gives

$$C(p_t)=E[C(p_u)midmathcal F_t]
          +operatorname{Cov}(p_u-p_tmidmathcal F_t).$$

The increment has conditional mean zero under this posterior-martingale assumption, so its covariance equals its conditional second moment. At settlement $p_T=Y$, the remaining covariance is zero. The cumulative covariance spent on all future martingale updates equals $C(p_t)$ in conditional expectation. Every coherent increment sums to zero, so its covariance has a zero row and column sum. A single realized difference $C(p_t)-C(p_u)$ can be indefinite.

For example, start at $(.20,.20,.60)$ and let equally likely news move the first two probabilities by either $(+.05,+.05)$ or $(-.05,-.05)$, with the third absorbing the difference. The first pair's increment covariance is $+.0025$. Its initial settlement covariance is $-.04$. Common news can shift neighboring buckets together even while one exclusive outcome ultimately wins. Location shifts tend to move opposing flanks in different directions, while dispersion changes can move both tails together.

The forecasting benchmark fits the fraction of settlement variance spent over each horizon using previous days and the Eastern-time band. Its single scale factor imposes the terminal correlation signs. The identity itself makes no such sign restriction before settlement. Observed prices can have drift, microstructure noise and projection effects, so the empirical forecast target is $E[Delta p,Delta p^	op]$. A numerical comparison with remaining settlement uncertainty is descriptive.
""")
    md(r"""
## Replay and coordinates

The study uses official partitions, winners and archive settlement timestamps. The minute replay uses the latest completed Kalshi candle available by the decision, with a 15-second publication delay. It uses prints with a five-second delay as fallback for valuation. The baseline marks expire after 15 minutes, and the execution proxy expires after two minutes. Raw quotes, quote times, trade marks, volume and coherent probabilities remain available side by side. Endpoint changes require evidence for at least four of six buckets at both clocks and an intervening update for at least one referenced bucket. Raw comparisons require a new mark from the same source at each bucket. Pairwise midpoint statistics use available quotes at both endpoints. Coherent changes can still reflect an instrument entering or leaving coverage.

Origins are sampled every 15 minutes. Forecast horizons are measured from those origins on the underlying minute clock, including the one-minute horizon. The `minutes/` and `changes/` directories contain per-date Parquet snapshots and exact-horizon labels for research reuse. Recent covariance updates use windows that ended by the decision and span the same holding horizon. The walk-forward training folds expand by complete trading dates, with a one-day embargo. Longer labels overlap across origins, so the block inference and day-weighted summaries use trading days as the unit. The August-onward period follows the repository's final calendar split. The full out-of-sample results also include earlier expanding validation folds.

The bucket coordinates are market z-score, a wider-tail z-score, distance from the current modal bucket, distance from the highest Central Park reading observed so far and distance from the Crazy 8 implied mean. Tail representatives start at the repository midpoints and move 2°F farther into each tail in the sensitivity case. These are discrete representatives for moments. We keep cold and warm tails labeled in the charts. The observed station maximum is an input, with rule-matched official settlement stored separately. Expected settlement is an ex-ante schedule feature. Realized settlement timestamps appear in the dataset for audit and retrospective analysis.

Fundamental data use the existing archived availability rules and five-minute weather snapshots as of each decision. The weather ablation includes observed high, temperature versus released forecast, heating trend, cloud, NWP maximum, forecast revision, release recency and forecast disagreement. Available source clocks include estimated releases. “Surprise” means measured station temperature minus the current admitted NWP temperature. A “recent release” falls within the last 30 minutes. Winner concentration is an ex-post diagnostic only. Order-book depth, displayed size and queue position are absent from the archive.
""")
    code(r"""
coverage = read("coverage")
display(coverage.drop(columns="day").groupby("horizon").mean().mul(100).round(1))
baskets = pd.read_parquet(ROOT / "complete_sets.parquet")
display(baskets.drop(columns=["day", "best_yes", "best_no"]).sum().to_frame("Full archive count"))
example_file = ROOT / "minutes" / f"{events.day.iloc[-1]}.parquet"
display(pd.read_parquet(example_file, columns=["decision_at", "ticker", "raw_bid", "raw_ask",
                                             "trade", "probability", "volume_15", "depth"]).head(6))
""")
    md(r"""
## Empirical surfaces and sign transitions

Matrices pool second moments within a trading day. The clock plots then average the daily correlations, giving each supported day equal weight. The sign-transition map counts adjacent three-hour blocks on the same date where a pair moved between $\rho < -0.10$ and $\rho > +0.10$. A zero-variance row has undefined correlations. Empty cells have insufficient observations. The quote-midpoint panels use pair-specific samples, so their assembled matrices need not be positive semidefinite.
""")
    code(r"""
clock = read("clock_covariance", H)
width = int(events.buckets.iloc[0])
bucket_label = ["Cold tail", *map(str, range(2, width)), "Warm tail"]
fig = go.Figure()
buttons = []
for (series, band), subset in clock.groupby(["series", "band"]):
    if series not in ("Realized", "Quote midpoints", "EWMA", "Terminal", "Factors", "Factors only"):
        continue
    result = subset.groupby(["i", "j"]).rho.agg(["mean", "count"])
    result["value"] = result["mean"].where(result["count"] >= MIN_DAYS)
    # Empirical heatmaps average within-date correlations to keep active days from dominating.
    z = result.value.unstack().reindex(index=range(width), columns=range(width))
    name = f"{series} · {3*band:02d}:00 ET"
    fig.add_trace(go.Heatmap(z=z.to_numpy(), x=bucket_label, y=bucket_label,
                             zmin=-1, zmax=1, colorscale="RdBu_r", name=name,
                             visible=False, hoverongaps=False, colorbar=dict(title="Correlation")))
    buttons.append(dict(label=name, method="update"))
default = next((i for i, btn in enumerate(buttons) if btn["label"] == "Realized · 12:00 ET"), 0)
for i, button in enumerate(buttons):
    button["args"] = [{"visible": [i == j for j in range(len(buttons))]},
                      {"title": f"{H}-minute bucket correlations · {button['label']}"}]
fig.data[default].visible = True
fig.update_layout(title=f"{H}-minute bucket correlations · {buttons[default]['label']}",
                  updatemenus=[dict(buttons=buttons, active=default, x=0, y=1.16, xanchor="left")],
                  margin=dict(t=120)).show()

transitions = transition_rates(clock, MIN_DAYS)
transitions["pair"] = (transitions.i + 1).astype(str) + "–" + (transitions.j + 1).astype(str)
transitions["Starting Eastern hour"] = (transitions.band - 1) * 3
grid_heat(transitions, "Starting Eastern hour", "pair", "flip",
          f"{H}-minute correlations · share of adjacent clock blocks with a full sign reversal",
          (0, 1), "Viridis").show()

gap = clock.query("series in ['Realized', 'Uncertainty reduction']").query("i == j")
gap = gap.groupby(["day", "band", "series"])["cov"].sum().rename("trace").reset_index()
trace = gap.groupby(["band", "series"], as_index=False)["trace"].mean().assign(hour=lambda g: g.band * 3)
px.line(trace, x="hour", y="trace", color="series", markers=True,
        labels={"hour": "Eastern hour", "trace": "Sum of bucket variances (probability²)"},
        title=f"{H}-minute moves and reduction in remaining settlement uncertainty").show()
""")
    code(r"""
vol = read("volatility", H)
# Convert each day's close-time cell center to the corresponding scheduled settlement clock.
offset = {}
for day in vol.day.unique():
    source = pq.ParquetFile(ROOT / "minutes" / f"{day}.parquet")
    row = next(source.iter_batches(batch_size=1, columns=["expected_settlement_minutes",
                                                          "scheduled_close_minutes"])).to_pydict()
    schedule, close = row["expected_settlement_minutes"][0], row["scheduled_close_minutes"][0]
    offset[day] = (schedule - close) / 60 if schedule is not None and np.isfinite(schedule) else np.nan
vol["Hours to scheduled settlement"] = np.floor((vol.hours_to_close + 1.5 + vol.day.map(offset)) / 3) * 3 + 1.5
vol["Hours to scheduled close"] = vol.hours_to_close + 1.5
print(f"Expected settlement clock available on {pd.Series(offset).notna().sum()} of {len(offset)} surface dates.")
fig = go.Figure()
buttons = []
for x in ("Hours to scheduled settlement", "Hours to scheduled close"):
    for (coordinate, tail), subset in vol.groupby(["coordinate", "tail"]):
        if x.startswith("Hours to scheduled settlement") and subset[x].isna().all():
            continue
        daily = subset.groupby(["day", x, "moneyness"], as_index=False)[["realized", "predicted"]].mean()
        cells = daily.groupby([x, "moneyness"]).realized.agg(["mean", "size"]).reset_index()
        cells["vol"] = np.where(cells["size"] >= MIN_DAYS, np.sqrt(cells["mean"]) * 100, np.nan)
        grid = cells.pivot(index="moneyness", columns=x, values="vol")
        name = f"{coordinate} · {tail} · {x.removeprefix('Hours to scheduled ')}"
        fig.add_trace(go.Surface(x=grid.columns, y=grid.index, z=grid.to_numpy(), visible=False,
                                 colorscale="Viridis", colorbar=dict(title="pp"), name=name))
        buttons.append(dict(label=name, method="update"))
default_vol = next((i for i, btn in enumerate(buttons) if btn["label"] == "Market z · Interior · settlement"),
                   next((i for i, btn in enumerate(buttons) if btn["label"] == "Market z · Interior · close"), 0))
fig.data[default_vol].visible = True
for i, button in enumerate(buttons):
    axis = "Hours to scheduled " + button["label"].split(" · ")[-1]
    button["args"] = [{"visible": [i == j for j in range(len(buttons))]},
                      {"title": f"{H}-minute empirical volatility · {button['label']}",
                       "scene.xaxis.title.text": axis,
                       "scene.yaxis.title.text": button["label"].split(" · ")[0]}]
fig.update_layout(title=f"{H}-minute empirical volatility · {buttons[default_vol]['label']}",
                  scene=dict(xaxis_title="Hours to scheduled " + buttons[default_vol]["label"].split(" · ")[-1],
                             yaxis_title=buttons[default_vol]["label"].split(" · ")[0],
                             zaxis_title="Volatility (percentage points)"),
                  updatemenus=[dict(buttons=buttons, active=default_vol, x=0, y=1.15, xanchor="left")],
                  margin=dict(t=130), height=590).show()

pairs = read("pair_surface", H)
near = pairs.hours_to_close.between(3, 12)
conditions = signed_surface(pairs.loc[near], ["zi", "zj"], MIN_DAYS).rename(
    columns={"zi": "Colder bucket z", "zj": "Warmer bucket z"})
pair_fig = grid_heat(conditions, "Colder bucket z", "Warmer bucket z", "realized",
                     f"{H}-minute pair surface · 3 to under 15 hours to scheduled close")
pair_forecast = conditions.pivot(index="Warmer bucket z", columns="Colder bucket z",
                                  values="forecast").sort_index().sort_index(axis=1)
pair_fig.add_trace(go.Heatmap(x=pair_forecast.columns, y=pair_forecast.index,
                              z=pair_forecast.to_numpy(), zmin=-1, zmax=1, colorscale="RdBu_r",
                              visible=False, colorbar=dict(title="EWMA"), hoverongaps=False))
pair_fig.update_layout(updatemenus=[dict(type="buttons", direction="right", x=0, xanchor="left", y=1.16,
                                        buttons=[dict(label="Realized", method="update",
                                                      args=[{"visible": [True, False]}]),
                                                 dict(label="EWMA forecast", method="update",
                                                      args=[{"visible": [False, True]}])])],
                       margin=dict(t=120)).show()

drivers = read("drivers", H)
state = signed_surface(drivers, ["driver", "state", "separation"], MIN_DAYS)
state["state"] = state.state.astype(str)
px.scatter(state, x="separation", y="realized", color="state", facet_col="driver",
           facet_col_wrap=3, size="days", hover_data=["forecast", "days"], height=900,
           labels=dict(separation="Bucket distance", realized="Correlation"),
           title="Conditional pair correlations by distance and state").show()
""")
    md(r"""
## Distribution factors and historical cases

The factor loadings are local exponential tilts around the coherent bucket distribution. The tilt scores are centered and scaled under the current mass: standardized temperature, its square, a cubic skew score, and a joint tail indicator. The Jacobian gives the change in each bucket's probability per unit tilt. We infer the four shocks from each observed move by ridge regression, then estimate historical factor and residual second moments by market state. The forecast has the form $BSigma_f B^	op+Sigma_epsilon$ and treats the factor–residual cross term as zero. Regularization, discretization and changing exposure can make that approximation imperfect. The factor-only forecast gives an ablation. Factor shocks describe a geometric mechanism and do not identify the news source or establish a market inefficiency.

Historical cases rank the largest sign reversals between adjacent Eastern time bands. The chart animates the ex-ante EWMA covariance on a selected date. Dates and pairs in the case table are selected retrospectively for inspection.
""")
    code(r"""
greeks = read("sensitivities", H).groupby(["moneyness", "tail"], as_index=False).mean(numeric_only=True)
long = greeks.melt(id_vars=["moneyness", "tail"], value_vars=["Location", "Scale", "Skew", "Tail"],
                   var_name="Factor", value_name="Sensitivity")
px.line(long, x="moneyness", y="Sensitivity", color="Factor", facet_col="tail", markers=True,
        title="Probability sensitivity to one unit of distribution tilt").show()
if (ROOT / "30" / "animation.parquet").exists():
    cases = read("examples", 30)
    display(cases[["day", "i", "j", "band", "previous", "rho", "n"]].rename(
        columns={"i": "colder index (0-based)", "j": "warmer index (0-based)", "band": "Eastern band (3h)"}))
    if len(cases):
        day = cases.day.iloc[0]
        scenario = read("animation", 30).query("day == @day and series == 'EWMA'").copy()
        scenario["Local time"] = scenario["at"].dt.tz_convert("America/New_York").dt.strftime("%H:%M %Z")
        cap = scenario["cov"].abs().max() * 1e4
        frames = []
        for stamp, group in scenario.groupby("Local time", sort=False):
            z = group.pivot(index="i", columns="j", values="cov").to_numpy() * 1e4
            frames.append(go.Frame(name=stamp, data=[go.Heatmap(z=z)]))
        movie = go.Figure(data=[go.Heatmap(z=frames[0].data[0].z, zmin=-cap, zmax=cap,
                                          x=bucket_label, y=bucket_label, colorscale="RdBu_r",
                                          colorbar=dict(title="pp²"))], frames=frames)
        movie.update_layout(title=f"30-minute covariance through {day} · Eastern time",
                            updatemenus=[dict(type="buttons", buttons=[
                                dict(label="Play", method="animate", args=[None, {"frame": {"duration": 140, "redraw": True}}]),
                                dict(label="Pause", method="animate", args=[[None], {"mode": "immediate", "frame": {"duration": 0}}])])],
                            sliders=[dict(steps=[dict(label=frame.name[:5], method="animate",
                                                     args=[[frame.name], {"mode": "immediate",
                                                                           "frame": {"duration": 0, "redraw": True}}])
                                                 for frame in frames])]).show()
        observations = scenario.drop_duplicates("Local time").copy()
        observations["Recent NWP release"] = observations.nwp_release.map({0: "No", 1: "Yes"}).fillna("Unknown")
        weather_case = px.scatter(observations, x="hour", y="observed", color="Recent NWP release",
                                  labels={"hour": "Eastern hour", "observed": "Observed high so far (°F)"},
                                  title=f"Weather information available during the {day} case")
        weather_case.show()
""")
    md(r"""
## Model comparison and ablations

* **Empirical:** static, rolling, exponentially weighted and clock/entropy/liquidity-conditioned covariance estimates.
* **DCC alternatives:** fixed-parameter correlation updates on coherent bucket changes, same-source raw changes, and isometric log ratios (ILR). Raw forecasts retain the unrestricted covariance of prices. Coherent models preserve the probability constraint. The raw comparison scores the same observed pairs for all models over their common dates.
* **Distribution factors:** reconstructed covariance with and without residual covariance.
* **Regime classification:** deterministic prior-state rules identify convergence, repricing, warmer or colder movement, expansion, compression and quiet conditions. Repricing takes priority over movement and follows a trailing RMS above 8.5 percentage points. Convergence takes priority when a bucket exceeds 82%. The scale threshold is 0.35°F and the location threshold is 0.45°F over 30 minutes.
* **Conditional learning:** XGBoost estimates matrix elements jointly in an orthonormal contrast basis and clips negative eigenvalues. A small neural network forecasts a low-rank factor covariance plus a positive diagonal in that same basis. Both use market inputs first. Weather adds a broader ablation. The Crazy 8 ablation trains and scores market, market plus weather, and market plus weather plus Crazy 8 on matched availability, with at least 20 earlier labeled dates.

Forecast loss is the mean squared matrix error against the horizon outer product on common coherent labels. Each day's loss receives equal weight. Sign accuracy uses three-way signs from within-day, three-hour realized and forecast second-moment matrices, with at least four origins per block. Uniform random guessing across the three signs has expected accuracy of one third. Balanced accuracy weights the positive, negative and flat classes equally. The fixed negative-sign rule tests whether models can beat a simple prediction motivated by mutually exclusive terminal payoffs. It is scored on the same rows as each model. Confidence intervals use 9,999 circular resamples of seven-trading-day blocks. Holm adjusts the family of model-by-horizon comparisons for each benchmark. Raw-pair scores are conditional on observed same-source returns and common coherent-label dates.
""")
    code(r"""
scores, sign_scores = read("scores"), read("signs")
test_days = np.sort(read("coverage", H).day.unique())
model = forecasts(scores, sign_scores, test_days)
negative = negative_sign_benchmark(sign_scores, test_days)
fields = ["model", "days", "origins", "loss", "sign_accuracy", "sign_balanced", "skill",
          "skill_lo", "skill_hi", "holm_p", "sign_gain", "sign_holm_p", "matched_days", "raw_pair_loss"]
display(model.query("horizon == @H")[fields].sort_values("loss"))
display(negative.query("horizon == @H").sort_values("daily_gain", ascending=False))
display(negative.loc[negative.daily_gain.gt(0) & negative.holm_p.lt(.05)]
        .sort_values("daily_gain", ascending=False))
available = model[~model.model.str.startswith("Matched") & model.skill.notna()]
px.line(available, x="horizon", y="skill", color="model", markers=True, log_x=True,
        labels={"horizon": "Holding horizon (minutes)", "skill": "Covariance skill versus static"},
        title="Walk-forward matrix forecasting skill by holding horizon").show()
matched = model.loc[model.model.isin(["Matched market", "Matched weather", "Matched Crazy 8"])]
display(matched[["horizon", "model", "days", "loss", "reference", "skill", "holm_p", "matched_days"]])
final_days = test_days[test_days >= "2026-08-01"]
final = forecasts(scores.loc[scores.day.isin(final_days)], sign_scores.loc[sign_scores.day.isin(final_days)], final_days)
display(final.query("horizon == @H")[
    ["model", "days", "skill", "holm_p", "sign_gain", "sign_holm_p"]].sort_values("skill", ascending=False))

cal = scores.query("horizon == @H").copy()
cal["Forecast volatility (pp)"] = np.sqrt(cal.predicted) * 100
cal["Realized volatility (pp)"] = np.sqrt(cal.realized) * 100
selection = cal[cal.model.isin(["Static", "EWMA", "Factors", "XGBoost market", "Neural factor"])]
fig = px.scatter(selection, x="Forecast volatility (pp)", y="Realized volatility (pp)",
                 facet_col="model", facet_col_wrap=3, hover_name="day",
                 title=f"Measured versus forecast daily bucket volatility · {H} minutes")
maximum = selection[["Forecast volatility (pp)", "Realized volatility (pp)"]].max().max()
fig.add_shape(type="line", x0=0, y0=0, x1=maximum, y1=maximum, line_dash="dot", row="all", col="all")
fig.show()
""")
    md(r"""
## Hedging, relative value and complete sets

The hedge study holds the most probable bucket and uses its higher-probability neighbor to minimize predicted short-horizon variance. The continuous hedge ratio is clipped to ±2. This isolates risk reduction before implementation costs. The trading experiments instead use one YES or NO contract per leg. The adjacent and four-leg probes fade trailing changes that the distribution tilts fail to explain. The anomaly probe adds a large departure from static correlation. The uncertainty probe selects positive scale exposure with penalties on location, skew and tail exposure. The four-leg probe minimizes exposures approximately under integer sizing. The random-entry control picks one otherwise eligible origin and randomizes the live adjacent pair and direction.

There is at most one attempt per strategy and date. Basket and portfolio legs must share an archived candle timestamp. Entry and exit apply one minute of latency, the archived bid or ask, the configured general taker fee rounded per leg, and a 0.75-cent adverse price buffer. Stress uses 1.5× the fee rate and twice the buffer. When an exit quote is unavailable, the replay carries the position to settlement. The table shows the markout count separately from the fill count. These estimates assume one contract is available at each quote endpoint and simultaneous execution. No data are available to validate actual capacities or atomic fill behavior. Market making was excluded from the return comparison because queue and resting-order history are unavailable. [Kalshi fee schedule](https://kalshi.com/docs/kalshi-fee-schedule.pdf)

Settlement arbitrage candidates require a positive net payout floor for the entire complete set. The scan compares both YES and NO sets using original archived quotes. Screen hits can provide evidence of inconsistent quoted levels, while live arbitrage requires simultaneous execution and the correct fees.
""")
    code(r"""
hedges = read("hedges")
# First weight each date equally across regimes present on that date.
daily_hedge = hedges.groupby(["horizon", "model", "day"], as_index=False)[
    ["unhedged", "hedged", "predicted", "abs_ratio"]].mean()
hedge = daily_hedge.groupby(["horizon", "model"], as_index=False)[
    ["unhedged", "hedged", "predicted", "abs_ratio"]].mean()
hedge["variance reduction"] = 1 - hedge.hedged / hedge.unhedged
display(hedge.query("horizon == @H").sort_values("variance reduction", ascending=False))
hedge_models = ["Static", "EWMA", "Conditional", "Factors", "DCC ILR", "XGBoost market", "Neural factor"]
px.line(hedge[hedge.model.isin(hedge_models)], x="horizon", y="variance reduction", color="model",
        markers=True, log_x=True, title="Adjacent-bucket hedge effectiveness before costs").show()

trades = read("trades")
portfolio = strategies(trades, test_days)
display(portfolio.query("horizon == @H").drop(columns="classification"))
print("Drawdown uses cumulative PnL by event date. Capital efficiency uses total entry cost. "
      "Maximum entry cost is per position.")
sample = trades.query("horizon == @H").sort_values("day").copy()
display(sample.loc[sample.filled].groupby(["strategy", "regime"], as_index=False).agg(
    executions=("capital", "count"), closed_at_horizon=("markout", "count"),
    net_pnl=("pnl", "sum"), settlement_pnl=("settlement", "sum"), avg_markout=("markout", "mean")))
sample["Cumulative net PnL"] = sample.pnl.fillna(0).groupby(sample.strategy).cumsum()
px.line(sample, x="day", y="Cumulative net PnL", color="strategy",
        title=f"Quote-replay portfolio PnL · {H} minutes").show()
px.box(sample.dropna(subset=["markout"]), x="strategy", y="markout", color="regime",
       points="all", title=f"Net forward markouts by strategy and market regime · {H} minutes").show()
px.bar(portfolio, x="horizon", y="net_pnl", color="strategy", barmode="group",
       title="Net quote-replay returns across holding horizons").show()
print(f"Complete sets with positive modeled payout floor: {baskets.positive_yes.sum():,} YES, "
      f"{baskets.positive_no.sum():,} NO across {baskets.synchronized_sets.sum():,} synchronized snapshots. "
      f"Hits occurred on {(baskets.positive_yes + baskets.positive_no).gt(0).sum()} dates.")
display(baskets.loc[baskets.synchronized_sets.gt(0), ["day", "synchronized_sets", "positive_yes",
                                                      "positive_no", "best_yes", "best_no"]]
        .assign(best=lambda b: b[["best_yes", "best_no"]].max(axis=1)).nlargest(8, "best").drop(columns="best"))
""")
    md(r"""
## Research conclusions

The summary below is computed from the saved results. The evidence is conditional on the clock, data coverage, trade rules and fitted model family. The matched Crazy 8 study uses a later and shorter calendar than the market-only study. Historical examples and the state charts are descriptive. Controlled tests for returns use day-block resampling and a separate Holm correction across strategies and horizons.
""")
    code(r"""
eligible = model.loc[~model.model.str.startswith("Matched") & model.reference.eq("Static")]
winner = eligible.sort_values("skill", ascending=False).iloc[0]
static = model.loc[model.model.eq("Static") & model.horizon.eq(winner.horizon)].iloc[0]
robust = eligible.loc[eligible.holm_p.lt(.05) & eligible.skill.gt(0)]
robust_sign = eligible.loc[eligible.sign_holm_p.lt(.05) & eligible.sign_gain.gt(0)]
negative_wins = negative.loc[negative.holm_p.lt(.05) & negative.daily_gain.gt(0)]
negative_example = negative.query("horizon == @H and model == 'XGBoost market'")
if len(negative_example):
    one = negative_example.iloc[0]
    sign_example = (f"At {H} minutes, market-only XGBoost scores {one.model_accuracy:.1%} "
                    f"and always predicting negative scores {one.always_negative:.1%}. ")
else:
    sign_example = ""
turns = transitions.loc[transitions.days.ge(MIN_DAYS)]
turn = turns.loc[turns.flip.idxmax()] if len(turns) else None
risk = hedge.loc[hedge.model.isin(hedge_models)].sort_values("variance reduction", ascending=False).iloc[0]
risk_static = hedge.loc[hedge.model.eq("Static") & hedge.horizon.eq(risk.horizon)].iloc[0]
paired_risk = daily_hedge.loc[daily_hedge.horizon.eq(risk.horizon)].pivot(index="day", columns="model",
                                                                      values="hedged").reindex(test_days)
risk_gain = paired_risk.Static - paired_risk[risk.model]
risk_lo, risk_hi, _ = block_interval(risk_gain.to_numpy())
alpha = portfolio.loc[portfolio.strategy.ne("Random entry") & portfolio.holm_p.lt(.05)
                      & portfolio.pnl_per_day.gt(0)]
c8 = matched.loc[matched.model.eq("Matched Crazy 8") & matched.skill.notna()]
factor = eligible.loc[eligible.horizon.eq(H) & eligible.model.isin(["Factors", "Factors only"])]
factor = factor.set_index("model").skill
if len(c8):
    best_c8 = c8.sort_values("skill", ascending=False).iloc[0]
    c8_find = (f"Best paired skill versus weather alone was {best_c8.skill:+.1%} at the {best_c8.horizon}-minute horizon "
               f"on {int(best_c8.matched_days)} days (Holm p={best_c8.holm_p:.3f}). "
               f"{int((c8.holm_p.lt(.05) & c8.skill.gt(0)).sum())} horizons show a positive adjusted result.")
else:
    c8_find = "The saved PMFs provide too few eligible prior or evaluation days for the matched test."
turn_find = (f"The largest supported {H}-minute flip rate was {turn.flip:.1%} for bucket ranks "
             f"{turn.i + 1:.0f}–{turn.j + 1:.0f} across {turn.days:.0f} dates."
             if turn is not None else "The minimum support rule leaves no transition cells at this horizon.")
display(Markdown(
    f"1. **Predictability.** {len(robust)} model–horizon combinations improve matrix loss over static at "
    f"Holm-adjusted p < .05. The largest skill is {winner.skill:+.1%} "
    f"({winner.model}, {winner.horizon} minutes). Its sign score is {winner.sign_accuracy:.1%} "
    f"versus {static.sign_accuracy:.1%} for static; balanced scores are {winner.sign_balanced:.1%} "
    f"and {static.sign_balanced:.1%}. {len(robust_sign)} model–horizon combinations improve "
    f"paired daily sign accuracy over static after correction. {sign_example}"
    f"{len(negative_wins)} combinations improve on the fixed negative rule after correction.\n"
    f"2. **Sign changes.** {turn_find} The driver charts compare clock, bucket separation, "
    "market state, observations, and admitted forecast releases as associations.\n"
    "3. **Geometry and inefficiency.** Location and shape tilts can generate either sign. "
    f"At {H} minutes, covariance skill is {factor['Factors only']:+.1%} for the shape factors "
    f"and {factor['Factors']:+.1%} with residual covariance included. "
    "The quote-midpoint heatmaps check whether patterns survive without probability projection. "
    "Sparse and asynchronous evidence leaves the cause of individual flips unresolved.\n"
    f"4. **Hedging.** The strongest measured continuous hedge reduces variance by "
    f"{risk['variance reduction']:.1%} ({risk.model}, {risk.horizon} minutes), "
    f"compared with {risk_static['variance reduction']:.1%} for static at that horizon. "
    f"The paired difference averages {risk_gain.mean() * 1e4:+.2f} pp² of lower variance "
    f"(descriptive 95% block interval {risk_lo * 1e4:+.2f} to {risk_hi * 1e4:+.2f}). "
    "This maximum is selected across reported combinations.\n"
    f"5. **Net returns.** {len(alpha)} non-control strategy–horizon combinations have positive "
    "average net returns at adjusted p < .05 under the quote replay. "
    f"The complete-set screen has {baskets.positive_yes.sum() + baskets.positive_no.sum():,} modeled positive snapshots.\n"
    f"6. **Incremental Crazy 8 information.** {c8_find}"
))
""")
    for index, cell in enumerate(cells, start=1):
        cell.id = f"event-surface-{index:02d}"
    return nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("22_dynamic_event_volatility.ipynb"))
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    book = notebook()
    if args.execute:
        execute(book)
    nbf.validate(book)
    nbf.write(book, args.output)


if __name__ == "__main__":
    main()
