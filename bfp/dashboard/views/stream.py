"""Stream replay page: the Elliptic test period replayed through the sliding window."""
from __future__ import annotations

from ..common import ARTIFACTS, _guide, _name, _st, load, load_results, load_summary


HOW_STREAM = """
This is a **replay of recorded data**, not a live feed (the genuinely live demo is the *Live
chain* page). The Elliptic test period is replayed **as if it were arriving live**, one time step
(batch) at a time.
Each new batch is scored together with the few steps before it (the *window*), so links to recent
transactions count.

- **Mean / max batch latency**: how long scoring one batch took. The budget is 2,000 ms; if a batch
  goes over, the pipeline switches to *degraded mode* and batches less often.
- **Throughput**: transactions scored per second.
- **Alerts raised**: transactions whose risk score reached the threshold.

**Alerts per time step**: how many alerts each batch produced. **Batch latency**: time per batch;
a flat line far below 2,000 ms means the pipeline keeps up comfortably. **Detection quality per
time step**: precision, recall and F1 of each batch's alerts against the test labels; the dashed
line marks the dark-market shutdown at step 43.
"""


def live_stream() -> None:
    """Streaming replay readouts (Requirements 11.6, 11.7)."""
    st = _st()
    st.header("Stream replay")
    data = load(f"{ARTIFACTS}/stream/replay.json")
    if data is None:
        st.warning("Stage unavailable: no streaming replay at "
                   "`artifacts/stream/replay.json` yet. Run `scripts/demo.py`.")
        return
    import pandas as pd

    budget = data.get("latency_budget_ms", 2000)
    mx = data.get("max_latency_ms", 0) or 0
    _guide(st, HOW_STREAM,
           f"The test period ({data.get('events', 0):,} transactions) was replayed as if it were "
           f"arriving live. The detector raised **{data.get('total_alerts', 0):,} alerts**. Each "
           f"batch took {data.get('mean_latency_ms', 0):.0f} ms on average (slowest {mx:.0f} ms), "
           + (f"**well within the {budget:,} ms budget**." if mx <= budget else
              f"**over the {budget:,} ms budget** at times (see the warning below)."))

    c = st.columns(4)
    c[0].metric("Mean batch latency (ms)", f"{data.get('mean_latency_ms', 0):.2f}",
                help=f"Average time to score one batch (one time step). Budget: {budget} ms.")
    c[1].metric("Max batch latency (ms)", f"{mx:.2f}", help="The slowest batch.")
    c[2].metric("Throughput (events/s)", f"{data.get('throughput', 0):,.0f}",
                help="Transactions scored per second.")
    c[3].metric("Alerts raised", f"{data.get('total_alerts', 0):,}",
                help=f"Transactions with a risk score of {data.get('threshold', 0.5):.2f} or more.")
    det = (load_summary() or {}).get("detector")
    res = (load_results() or {}).get(det or "", {})
    speed = (f" · scoring alone: {res['throughput_rps']:,.0f} transactions/s "
             f"({(res.get('latency_s') or 0) * 1e6:.2f} µs each)"
             if res.get("throughput_rps") else "")
    st.caption(f"Replay of the test split through a {data.get('window_size', '?')}-step "
               f"sliding window · {data.get('events', 0):,} events"
               + (f" · detector: {_name(det)}" if det else "") + speed + ".")

    per = data.get("per_step")
    if per:
        df = pd.DataFrame(per).set_index("time_step")
        st.subheader("Alerts per time step")
        st.bar_chart(df[["alerts"]], color="#e5534b", height=240,
                     x_label="Time step (batch)", y_label="Alerts")
        st.caption("How many transactions each batch flagged as suspicious.")
        st.subheader("Batch latency (ms)")
        st.line_chart(df[["latency_ms"]], height=200, x_label="Time step (batch)",
                      y_label="Milliseconds")
        st.caption(f"Time to score each batch. Anything under {budget:,} ms keeps up with the "
                   "incoming data.")
        if df["degraded"].any():
            st.warning(f"Degraded mode at steps {list(df.index[df['degraded']])}: "
                       "latency budget exceeded, batching interval widened.")
        if "recall" in df.columns:
            import altair as alt

            st.subheader("Detection quality per time step")
            q = (df[["precision", "recall", "f1"]].rename(
                columns={"precision": "Precision", "recall": "Recall", "f1": "F1"})
                .reset_index().melt(id_vars="time_step", var_name="Metric", value_name="Score")
                .dropna())
            lines = alt.Chart(q).mark_line(point=True).encode(
                x=alt.X("time_step:O", title="Time step (batch)"),
                y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("Metric:N", scale=alt.Scale(
                    domain=["Precision", "Recall", "F1"],
                    range=["#539bf5", "#e0823d", "#adbac7"])),
                tooltip=["time_step", "Metric", alt.Tooltip("Score:Q", format=".2f")])
            layers = lines
            if 43 in df.index:
                mark = pd.DataFrame({"time_step": [43], "label": ["dark-market shutdown"]})
                rule = alt.Chart(mark).mark_rule(strokeDash=[4, 4], color="#e5534b").encode(
                    x="time_step:O")
                txt = rule.mark_text(align="left", dx=4, color="#e5534b").encode(
                    text="label", y=alt.value(8))
                layers = lines + rule + txt
            st.altair_chart(layers.properties(height=280), use_container_width=True)
            before = df.loc[df.index < 43]
            after = df.loc[df.index >= 43]
            caught_b = before["true_positives"].sum() / max(1, before["illicit"].sum())
            caught_a = after["true_positives"].sum() / max(1, after["illicit"].sum())
            st.caption(
                f"Checked against the test labels. Before step 43 the detector caught "
                f"**{caught_b:.0%}** of illicit transactions; from step 43 on, after a large dark "
                f"market shut down and criminals changed behaviour, it caught **{caught_a:.0%}**. "
                "This is the known weakness of models trained on older data (Weber et al. 2019).")
    else:
        st.line_chart(data.get("alerts_per_step", []))
