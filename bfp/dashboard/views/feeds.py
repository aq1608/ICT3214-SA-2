"""Threat feeds page: what the CTI feeds contain and how little of it overlaps the dataset."""
from __future__ import annotations

from ..common import (
    FEED_TABLE, REPORTS, WALLETS, _guide, _page_ref, _st, load, load_coverage,
    load_data_report, load_feed_table, money,
)

FEED_NAMES = {"ofac": "OFAC sanctions (SDN list)", "ransomwhere": "Ransomwhere",
              "cryptoscamdb": "CryptoScamDB"}
FEED_WHAT = {
    "ofac": "US Treasury list of sanctioned people and organisations; each entry names the "
            "party, its sanction programme and its known cryptocurrency addresses.",
    "ransomwhere": "Crowd-sourced ransomware payment addresses, each with the ransomware "
                   "family and every ransom payment it received.",
    "cryptoscamdb": "Community blacklist of scam and phishing sites with the addresses they "
                    "ask victims to pay.",
}
BITCOIN = {"XBT", "BTC", "BITCOIN"}

HOW_FEEDS = """
**Why this page exists.** Attribution means matching a flagged address against lists of
addresses already known to belong to criminals. This page shows what those lists (*CTI feeds*)
contain, and how much of them appears in the Elliptic++ dataset at all. The overlap is tiny,
which is why most alerts cannot be attributed.

- **Top row**: how many addresses the three feeds list, how many are Bitcoin addresses that
  pass a checksum test, and how many of those exist anywhere in the dataset.
- **Overlap table**: per feed, the funnel from "entries in the file" to "found in the graph".
  *Transactions touched* counts dataset transactions that send from or pay to a listed address.
- **Listed wallets found in the dataset**: every match, who the feed says it is, what Elliptic's
  own label says, and whether the wallet detector flagged it.
- **Inside each feed** (tabs): OFAC by sanctioned party and programme; Ransomwhere by ransomware
  family, with the ransom money each family received; CryptoScamDB by scam type and by coin.
"""


def feed_overview(df) -> list[dict]:
    """Per feed: entries, Bitcoin entries, named actors (table under the top row)."""
    rows = []
    for feed in FEED_NAMES:
        d = df[df["feed"] == feed]
        btc = d[d["currency"].str.upper().isin(BITCOIN)]
        rows.append({"feed": FEED_NAMES[feed], "entries (all coins)": int(len(d)),
                     "Bitcoin entries": int(len(btc)),
                     "other coins": int(len(d) - len(btc)),
                     "named actors": int(d["family"].dropna().nunique()),
                     "what it is": FEED_WHAT[feed]})
    return rows


def overlap_rows(tx_report: dict | None, wallet_report: dict | None) -> list[dict]:
    """Per feed: file entries -> valid Bitcoin addresses -> found in each graph."""
    tx = (tx_report or {}).get("address_alignment") or {}
    wal = (wallet_report or {}).get("address_alignment") or {}
    via = tx.get("via_wallet_tx_map") or {}
    rows = []
    for feed in FEED_NAMES:
        f = (wal.get("feeds") or tx.get("feeds") or {}).get(feed)
        if not f:
            continue
        rows.append({
            "feed": FEED_NAMES[feed],
            "Bitcoin entries": f.get("entries"),
            "valid, unique": f.get("valid_unique"),
            "rejected (bad checksum)": f.get("invalid"),
            "found in wallet graph": ((wal.get("feeds") or {}).get(feed) or {}).get("matched_nodes"),
            "transactions touched": (via.get(feed) or {}).get("tx_nodes_touched"),
        })
    return rows


def matched_wallet_rows(clusters: list[dict]) -> list[dict]:
    """One row per feed-listed wallet found in the dataset (from clusters.json)."""
    rows = []
    for c in clusters:
        if not c.get("label"):
            continue
        labels = c.get("wallet_labels") or {}
        for w in c.get("wallets") or []:
            rows.append({
                "address": w, "actor": c["label"],
                "feed": ", ".join(FEED_NAMES.get(f, f).split(" (")[0] for f in c.get("feeds") or [])
                        or "-",
                "category": ", ".join(c.get("categories") or []) or "-",
                "programme / type": ", ".join((c.get("programs") or [])
                                              + (c.get("subcategories") or [])) or "-",
                "ransom received": c.get("amount_usd"),
                "ATT&CK": ", ".join(c.get("attack_techniques") or []) or "-",
                "wallets of this actor": len(c.get("wallets") or []),
                "flagged by detector": f"{c.get('wallets_flagged', 0)} of "
                                       f"{len(c.get('wallets') or [])}",
                "Elliptic++ labels": ", ".join(f"{v} {k}" for k, v in labels.items() if v) or "-",
            })
    return rows


def _bar(st, df, x: str, y: str, title: str, fmt: str = ",.0f", color: str = "#539bf5",
         height: int | None = None) -> None:
    import altair as alt

    chart = alt.Chart(df).mark_bar(color=color).encode(
        x=alt.X(f"{x}:Q", title=title),
        y=alt.Y(f"{y}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=280)),
        tooltip=[y, alt.Tooltip(f"{x}:Q", format=fmt, title=title)])
    st.altair_chart(chart.properties(height=height or (40 + 30 * len(df))),
                    use_container_width=True)


def _ofac_tab(st, df) -> None:
    import pandas as pd

    d = df[(df["feed"] == "ofac") & df["currency"].str.upper().isin(BITCOIN)]
    if d.empty:
        st.caption("No OFAC Bitcoin entries in the feed table.")
        return
    named = d["family"].notna().sum()
    st.markdown(f"**{len(d):,} sanctioned Bitcoin addresses** belonging to "
                f"**{d['family'].dropna().nunique():,} named parties** "
                f"({int((d['entity_type'] == 'Individual').sum()):,} addresses of individuals, "
                f"{int((d['entity_type'] == 'Entity').sum()):,} of organisations)."
                + ("" if named == len(d) else f" {len(d) - named:,} have no SDN entry name."))
    c1, c2 = st.columns(2)
    with c1:
        st.caption("Sanctioned parties with the most Bitcoin addresses")
        top = (d.groupby("family").size().sort_values(ascending=False).head(12)
               .rename("addresses").reset_index().rename(columns={"family": "party"}))
        _bar(st, top, "addresses", "party", "Bitcoin addresses")
    with c2:
        st.caption("Addresses per sanction programme (an entry can be under several)")
        progs = (d["programs"].dropna().str.split("; ").explode().value_counts().head(12)
                 .rename("addresses").rename_axis("programme").reset_index())
        _bar(st, progs, "addresses", "programme", "Bitcoin addresses", color="#e0823d")
    other = df[(df["feed"] == "ofac") & ~df["currency"].str.upper().isin(BITCOIN)]
    if not other.empty:
        coins = other["currency"].value_counts().head(8)
        st.caption("OFAC also lists other coins, which a Bitcoin graph cannot match: "
                   + ", ".join(f"{k} {v:,}" for k, v in coins.items()) + ".")
    with st.expander("All sanctioned parties with a Bitcoin address"):
        st.dataframe(pd.DataFrame(
            d.groupby(["family", "entity_type", "programs"], dropna=False).size()
            .rename("addresses").reset_index()
            .rename(columns={"family": "party", "entity_type": "type",
                             "programs": "programmes"})
            .sort_values("addresses", ascending=False)), hide_index=True,
            use_container_width=True)


def _ransomwhere_tab(st, df) -> None:
    import altair as alt
    import pandas as pd

    d = df[df["feed"] == "ransomwhere"]
    if d.empty:
        st.caption("No Ransomwhere entries in the feed table.")
        return
    paid = d[d["n_payments"].notna()]
    labelled = d[~d["family"].fillna("Unlabeled").str.lower().isin({"unlabeled", "unlabelled"})]
    c = st.columns(4)
    c[0].metric("Payment addresses", f"{len(d):,}")
    c[1].metric("Ransomware families", f"{labelled['family'].nunique():,}",
                help=f"{len(d) - len(labelled):,} addresses have no family name in the feed.")
    c[2].metric("Ransom payments", f"{int(paid['n_payments'].sum()):,}",
                help=f"Recorded for {len(paid):,} of the addresses.")
    c[3].metric("Ransom received", money(paid["amount_usd"].sum()),
                help=f"{paid['amount_btc'].sum():,.0f} BTC, valued in USD at payment time.")
    c1, c2 = st.columns(2)
    with c1:
        st.caption("Families by ransom received (USD at payment time)")
        fam = (labelled.groupby("family")["amount_usd"].sum().sort_values(ascending=False)
               .head(12).rename("usd").reset_index())
        _bar(st, fam, "usd", "family", "USD received", fmt="$,.0f", color="#e5534b")
    with c2:
        st.caption("Ransom payments per year (by the first payment to each address)")
        yrs = paid.dropna(subset=["first_seen"]).assign(
            year=lambda x: x["first_seen"].str[:4]).groupby("year").agg(
            payments=("n_payments", "sum"), usd=("amount_usd", "sum")).reset_index()
        chart = alt.Chart(yrs).mark_bar(color="#e5534b").encode(
            x=alt.X("year:O", title="Year"), y=alt.Y("usd:Q", title="USD received"),
            tooltip=["year", alt.Tooltip("payments:Q", format=",.0f"),
                     alt.Tooltip("usd:Q", format="$,.0f")])
        st.altair_chart(chart.properties(height=40 + 30 * 12), use_container_width=True)
    if not paid.empty and paid["first_seen"].notna().any():
        st.caption(f"Payments in this feed run from {paid['first_seen'].min()[:10]} to "
                   f"{paid['last_seen'].max()[:10]}. Elliptic does not publish the calendar "
                   "dates of its 49 time steps, so the overlap with this feed is measured "
                   "(top of the page) rather than assumed.")
    with st.expander("All families"):
        st.dataframe(pd.DataFrame(
            d.assign(family=d["family"].fillna("Unlabeled")).groupby("family").agg(
                addresses=("address", "size"), payments=("n_payments", "sum"),
                btc=("amount_btc", "sum"), usd=("amount_usd", "sum")).reset_index()
            .sort_values("usd", ascending=False)), hide_index=True, use_container_width=True,
            column_config={"payments": st.column_config.NumberColumn(format="%d"),
                           "btc": st.column_config.NumberColumn("BTC", format="%.2f"),
                           "usd": st.column_config.NumberColumn("USD", format="$%.0f")})


def _scamdb_tab(st, df) -> None:
    import pandas as pd

    d = df[df["feed"] == "cryptoscamdb"]
    if d.empty:
        st.caption("No CryptoScamDB entries in the feed table.")
        return
    btc = d[d["currency"].str.upper().isin(BITCOIN)]
    st.markdown(f"**{len(d):,} addresses** from **{d['family'].nunique():,} scam sites**; only "
                f"**{len(btc):,} are Bitcoin** ({len(btc) / max(1, len(d)):.0%}). The rest are "
                "on other chains, mostly Ethereum, and cannot appear in a Bitcoin graph.")
    c1, c2 = st.columns(2)
    with c1:
        st.caption("Addresses by coin")
        coins = (d["currency"].str.upper().value_counts().head(8).rename("addresses")
                 .rename_axis("coin").reset_index())
        _bar(st, coins, "addresses", "coin", "Addresses", color="#57ab5a")
    with c2:
        st.caption("Bitcoin addresses by scam type")
        kinds = (btc.assign(kind=btc["category"].fillna("?") + " / "
                            + btc["subcategory"].fillna("unspecified"))["kind"]
                 .value_counts().head(10).rename("addresses").rename_axis("type").reset_index())
        _bar(st, kinds, "addresses", "type", "Bitcoin addresses", color="#57ab5a")
    with st.expander("Scam sites with a Bitcoin address"):
        st.dataframe(pd.DataFrame(btc[["family", "category", "subcategory", "url", "address"]]
                                  .rename(columns={"family": "site"})),
                     hide_index=True, use_container_width=True)


def threat_feeds() -> None:
    """CTI feed contents + overlap with the dataset (why attribution coverage is low)."""
    st = _st()
    st.header("Threat feeds")
    df = load_feed_table()
    if df is None:
        st.warning(f"Stage unavailable: no `{FEED_TABLE}`. Fetch the feeds and build the data: "
                   "`python scripts/fetch_data.py` then `python scripts/build_data.py`.")
        return
    import pandas as pd

    if "programs" not in df.columns:
        st.warning("The feed table was written by an older build (no sanction programmes, "
                   "payments or scam types). Re-run `python scripts/build_data.py`.")
        df = df.reindex(columns=[*df.columns, "entity_type", "programs", "subcategory", "url",
                                 "first_seen", "last_seen", "n_payments", "amount_btc",
                                 "amount_usd"])
    tx_report, wallet_report = load_data_report(), load(f"{WALLETS}/data_report.json")
    cov = load_coverage() or {}
    clusters = load(f"{REPORTS}/attribution/clusters.json") or []
    btc = df[df["currency"].str.upper().isin(BITCOIN)]
    rows = overlap_rows(tx_report, wallet_report)
    valid = sum(r["valid, unique"] or 0 for r in rows)
    found = sum(r["found in wallet graph"] or 0 for r in rows)
    n_wallets = ((wallet_report or {}).get("graph") or {}).get("num_nodes")
    labels = cov.get("feed_wallet_labels") or {}

    parts = [f"The three feeds list **{len(df):,} addresses**; **{len(btc):,}** are Bitcoin."]
    if rows and n_wallets:
        parts.append(f"Only **{found} of the {valid:,} valid Bitcoin addresses** appear among "
                     f"the {n_wallets:,} wallets of the Elliptic++ dataset.")
    if labels:
        parts.append(f"Of those {sum(labels.values())}, Elliptic++ itself labels "
                     f"**{labels.get('illicit', 0)} illicit**, {labels.get('licit', 0)} licit and "
                     f"{labels.get('unknown', 0)} unknown, so a feed listing and the dataset's "
                     "labels are separate pieces of evidence that do not simply repeat each "
                     "other.")
    _guide(st, HOW_FEEDS, " ".join(parts))

    c = st.columns(4)
    c[0].metric("Feed addresses (all coins)", f"{len(df):,}")
    c[1].metric("Valid Bitcoin addresses", f"{valid:,}" if rows else f"{len(btc):,}",
                help="Bitcoin entries that pass the address checksum, counted once each.")
    c[2].metric("Found in the dataset", found if rows else "-",
                help="Listed addresses that exist as a wallet in the Elliptic++ wallet graph.")
    c[3].metric("Labelled illicit by Elliptic++", labels.get("illicit", "-") if labels else "-",
                help="Of the listed wallets found in the dataset, how many carry Elliptic++'s "
                     "own illicit label.")

    st.subheader("How much of each feed is in the dataset?")
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                     column_config={
                         "Bitcoin entries": st.column_config.NumberColumn(
                             help="Bitcoin rows in the feed file, repeats included"),
                         "valid, unique": st.column_config.NumberColumn(
                             help="After checksum validation and removing repeats"),
                         "found in wallet graph": st.column_config.NumberColumn(
                             help="Exist as a wallet in the Elliptic++ wallet graph"),
                         "transactions touched": st.column_config.NumberColumn(
                             help="Dataset transactions that send from or pay to a listed "
                                  "address (through the wallet-to-transaction map)")})
        st.caption("Coverage is low by nature, not because matching fails: the feeds cover "
                   "other years and other coins than the dataset does.")
    else:
        st.caption("No alignment numbers yet: run `python scripts/build_data.py`.")

    st.subheader("Listed wallets found in the dataset")
    matched = matched_wallet_rows(clusters)
    if matched:
        st.dataframe(pd.DataFrame(matched), hide_index=True, use_container_width=True,
                     column_config={
                         "ransom received": st.column_config.NumberColumn(
                             format="$%.0f", help="Ransomwhere: USD paid to this actor's "
                                                  "listed wallets"),
                         "flagged by detector": st.column_config.TextColumn(
                             help="How many of the actor's wallets the wallet detector flagged "
                                  "at its validation-tuned threshold"),
                         "Elliptic++ labels": st.column_config.TextColumn(
                             help="The dataset's own labels for the actor's wallets")})
        flagged = cov.get("feed_wallets_flagged")
        if flagged is not None:
            st.caption(f"The wallet detector flags {flagged} of these "
                       f"{cov.get('feed_wallets_in_graph', len(matched))} wallets. A feed "
                       "listing says who owns a wallet; the detector says whether it *behaves* "
                       "like laundering.")
        page = _page_ref("Wallets & actors")
        if page is not None:
            st.page_link(page, label="Actors, ATT&CK techniques and STIX downloads",
                         icon=":material/account_balance_wallet:")
    else:
        st.caption("No attribution run yet: `python scripts/run_attribution.py --scores "
                   "artifacts/scores_wallets.npy`.")

    st.subheader("Inside each feed")
    st.dataframe(pd.DataFrame(feed_overview(df)), hide_index=True, use_container_width=True)
    tabs = st.tabs(["OFAC sanctions", "Ransomwhere", "CryptoScamDB"])
    with tabs[0]:
        _ofac_tab(st, df)
    with tabs[1]:
        _ransomwhere_tab(st, df)
    with tabs[2]:
        _scamdb_tab(st, df)
    st.caption(f"Source: `{FEED_TABLE}`, written by `scripts/build_data.py` from the raw feed "
               "files (checksums on the Reproduce page).")
