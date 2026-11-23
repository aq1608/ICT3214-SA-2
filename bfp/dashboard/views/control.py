"""Demo control page: status, logs, Start attack and Reset (reads artifacts/ops/)."""
from __future__ import annotations

import glob
import json
import os

from ..common import (
    LIVE, OPS, _ago, _load_json, _page_ref, _st, load_chain_model, load_summary, staleness_s,
)


OPS_STALE_S = 20          # ops agent writes every 2 s
HEARTBEAT_STALE_S = 30    # simulator / monitor write every block (5 s)

#: compose service -> (display name, what it does), in display order
SERVICES = {
    "demo": ("Batch demo", "Elliptic pipeline: detect, attribute, explain, report (runs once)"),
    "dashboard": ("Dashboard", "this web app"),
    "ops": ("Ops agent", "status, logs and the Reset action"),
    "bitcoind": ("Bitcoin node", "local regtest chain"),
    "simulator": ("Simulator", "normal traffic + laundering campaigns"),
    "monitor": ("Monitor", "scores every new block (rules + trained model)"),
    "explorer": ("Block explorer", "optional, http://localhost:3002"),
}


def parse_containers(text: str) -> list[dict]:
    """The ops agent's containers.jsonl (one JSON object per line)."""
    out = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def load_ops(root: str = OPS) -> dict:
    """Everything the ops agent wrote ({} parts when absent)."""
    text = ""
    p = os.path.join(root, "containers.jsonl")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            text = fh.read()
    logs = {}
    for f in sorted(glob.glob(os.path.join(root, "logs", "*.log"))):
        with open(f, encoding="utf-8", errors="replace") as fh:
            logs[os.path.splitext(os.path.basename(f))[0]] = fh.read()
    return {"containers": parse_containers(text), "logs": logs,
            "agent": _load_json(os.path.join(root, "agent.json")),
            "last_action": _load_json(os.path.join(root, "last_action.json"))}


def batch_demo_status(containers: list[dict]) -> tuple[str, str]:
    """('running' | 'done' | 'failed' | 'not started', detail) for the demo service."""
    c = next((c for c in containers if c.get("service") == "demo"), None)
    if c is None:
        return "not started", "no batch demo container"
    status = str(c.get("status", ""))
    if c.get("state") == "running":
        return "running", status
    if status.startswith("Exited (0)"):
        return "done", status
    if status.startswith("Exited"):
        return "failed", status
    return str(c.get("state") or "unknown"), status


def component_rows(containers: list[dict], live_state: dict | None, sim: dict | None,
                   now=None) -> list[dict]:
    """Status table: one row per service, with block-level heartbeats for the live chain."""
    by_svc = {c.get("service"): c for c in containers}
    beats = {"simulator": ((sim or {}).get("updated"), (sim or {}).get("height")),
             "monitor": ((live_state or {}).get("updated"), (live_state or {}).get("height"))}
    rows = []
    for svc, (name, what) in SERVICES.items():
        c = by_svc.get(svc)
        if c is None and svc == "explorer":
            continue                       # optional: only listed when it exists
        state = (c or {}).get("state") or "not created"
        detail = (c or {}).get("status") or "-"
        beat = "-"
        if svc in beats:
            ts, height = beats[svc]
            age = staleness_s(ts, now)
            if age is not None:
                beat = f"block {height} · {_ago(age)} ago" + (" (stale)" if age > HEARTBEAT_STALE_S
                                                              else "")
        if svc == "demo":
            st_, _ = batch_demo_status(containers)
            state = {"done": "finished", "failed": "failed"}.get(st_, state)
        rows.append({"component": name, "role": what, "state": state, "docker status": detail,
                     "last activity": beat})
    return rows


def _write_request(path: str) -> tuple[bool, str]:
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("requested\n")
        return True, ""
    except OSError as exc:
        return False, (f"{exc.strerror or exc}. The dashboard needs the request folder "
                       "mounted read-write; start everything with the start script.")


def request_attack(live_dir: str | None = None) -> tuple[bool, str]:
    """Ask the simulator for a laundering campaign (it polls this control file)."""
    return _write_request(os.path.join(live_dir or LIVE, "control", "attack"))


def request_stop_attack(live_dir: str | None = None) -> tuple[bool, str]:
    """Ask the simulator to end the running campaign and turn off automatic campaigns."""
    return _write_request(os.path.join(live_dir or LIVE, "control", "stop"))


def request_reset(ops_dir: str = OPS) -> tuple[bool, str]:
    """Ask the ops agent to remove the live-chain containers + the chain volume."""
    return _write_request(os.path.join(ops_dir, "request", "reset"))


def _sim_online(sim: dict | None) -> bool:
    age = staleness_s((sim or {}).get("updated"))
    return age is not None and age <= HEARTBEAT_STALE_S


def _attack_button(st, sim: dict | None, key: str) -> None:
    """'Start attack' + 'Stop attack' buttons: enabled while the simulator is producing blocks."""
    online = _sim_online(sim)
    camp = (sim or {}).get("campaign")
    pending = os.path.exists(os.path.join(LIVE, "control", "attack"))
    stopping = os.path.exists(os.path.join(LIVE, "control", "stop"))
    auto = (sim or {}).get("auto_campaigns", True)
    offline_help = "The simulator is not running: start everything with the start script."
    b1, b2 = st.columns(2)
    label = ("Campaign running" if camp else "Attack requested…" if pending
             else "Start attack")
    help_ = ("Starts a simulated ransomware laundering campaign on the next block "
             "(ransom → peel chain → mules → sweep → exchange)." if online else offline_help)
    if b1.button(label, key=key, type="primary", icon=":material/bolt:",
                 disabled=not online or bool(camp) or pending or stopping, help=help_,
                 use_container_width=True):
        ok, err = request_attack()
        if ok:
            st.toast("Campaign requested: it starts on the next block (~5 s).",
                     icon=":material/bolt:")
        else:
            st.error(f"Could not request the attack: {err}")
    stop_help = ("Ends the running campaign on the next block and turns off the automatic "
                 "campaigns (one every 40 blocks), so no new attack starts by itself. Start "
                 "attack still works." if online else offline_help)
    if b2.button("Stopping…" if stopping else "Stop attack", key=f"{key}_stop",
                 icon=":material/stop_circle:", help=stop_help, use_container_width=True,
                 disabled=not online or stopping or not (camp or pending or auto)):
        ok, err = request_stop_attack()
        if ok:
            st.toast("Stop requested: the campaign ends on the next block (~5 s) and no "
                     "automatic campaign starts again.", icon=":material/stop_circle:")
        else:
            st.error(f"Could not request the stop: {err}")
    if online and not auto and not camp:
        st.caption("Automatic campaigns are off (stopped). Start attack runs one on demand; "
                   "restart the demo to turn them back on.")


HOW_CONTROL = """
Everything the start script launched, in one place.

- **Start attack**: the simulator begins a ransomware laundering campaign on the next block. Watch
  it on the *Live chain* page: ransom payment → peel chain → mules → sweep → exchange.
- **Stop attack**: ends the running campaign on the next block and turns off the automatic
  campaigns (one every 40 blocks) until the next start. Start attack still works.
- **Pause updates / Resume updates**: freezes the page so you can read (it refreshes every 3 s
  otherwise). Streamlit's top-bar *Stop* only shows for the split second an update takes.
- **Components**: each container's state. *Last activity* shows the latest block the simulator and
  monitor handled; if it goes stale, that part has stopped.
- **Batch demo**: the Elliptic pipeline runs once in the background after start (about 5 minutes).
  The batch pages show the previous run's results until it finishes.
- **Logs**: the last lines each component printed, refreshed every few seconds.
- **Reset live chain**: deletes the local Bitcoin chain and everything the live demo produced, and
  removes the chain's containers. The dashboard, batch results and the trained live-chain model
  stay. The next start begins a brand-new chain. Use it between rehearsals.
- **Trained model**: whether the monitor is also scoring with the model trained on
  simulator-generated data. Retrain it with `scripts\\docker.ps1 train-live` while the demo is
  stopped.
"""


def demo_control() -> None:
    """Status, logs and controls for the whole demo stack."""
    st = _st()
    st.header("Demo control")
    st.caption("Start and stop everything with `scripts\\docker.ps1 start|stop` (WSL/macOS: "
               "`scripts/docker.sh`). Everything else happens here.")
    with st.expander("How to read this page", icon=":material/help:"):
        st.markdown(HOW_CONTROL)
    auto = updates_switch(st, "ctl_auto", default=True,
                          paused_hint="Paused: the page keeps what it shows so you can read "
                                      "the logs.")
    _auto_refresh(st, _control_body, auto)


def _flip(key: str) -> None:
    import streamlit as st
    st.session_state[key] = not st.session_state.get(key, True)


def updates_switch(st, key: str, default: bool, paused_hint: str = "") -> bool:
    """Always-visible 'Pause updates' / 'Resume updates' button; True while updating.

    This is the page's stop control. Streamlit's own top-bar "RUNNING... Stop" only shows
    for the split second each update takes, so it cannot be used to pause the page."""
    if key not in st.session_state:
        st.session_state[key] = default
    on = bool(st.session_state[key])
    c1, c2 = st.columns([1, 3], vertical_alignment="center")
    c1.button("Pause updates" if on else "Resume updates", key=f"{key}_btn",
              icon=":material/pause:" if on else ":material/play_arrow:",
              on_click=_flip, args=(key,), use_container_width=True)
    c2.caption(":green[●] **Live**: updates every 3 s." if on else
               f":gray[●] **Paused.** {paused_hint}".rstrip())
    return on


def _auto_refresh(st, body, auto: bool, every_s: int = 3) -> None:
    """Render ``body``; while ``auto`` is on, re-render just that part every ``every_s``.

    Uses a timed fragment, so between updates the page is idle (no permanent "RUNNING...
    Stop" in the top bar) and the Pause / Resume updates button is the real on/off switch.
    The old sleep-then-``st.rerun()`` loop kept the script running all the time: Streamlit's
    Stop button only paused it until the next click.
    """
    if auto:
        st.fragment(run_every=every_s)(body)()
    else:
        body()


def _control_body() -> None:
    """Everything on Demo control below the Pause / Resume updates button (refreshed every 3 s)."""
    st = _st()
    import pandas as pd

    ops = load_ops()
    sim = _load_json(f"{LIVE}/simulator.json")
    live_state = _load_json(f"{LIVE}/state.json")
    agent_age = staleness_s((ops.get("agent") or {}).get("updated"))
    agent_ok = agent_age is not None and agent_age <= OPS_STALE_S
    if not agent_ok:
        st.warning("**Ops agent not running**: container status, logs and Reset are unavailable. "
                   "Start everything with the start script."
                   + (f" (last report {_ago(agent_age)} ago)" if agent_age is not None else ""),
                   icon=":material/cloud_off:")

    # ---- controls ------------------------------------------------------------
    st.subheader("Controls")
    c1, c2 = st.columns([1, 2])
    with c1:
        _attack_button(st, sim, key="ctl_attack")
        camp = (sim or {}).get("campaign")
        if camp:
            st.caption(f"Campaign **{camp.get('id')}** at stage **{camp.get('stage')}**.")
        live_page = _page_ref("Live chain")
        if live_page is not None:
            st.page_link(live_page, label="Watch it on the Live chain page",
                         icon=":material/currency_bitcoin:")
    with c2:
        with st.popover("Reset live chain", icon=":material/restart_alt:",
                        disabled=not agent_ok, use_container_width=True):
            st.markdown("Deletes the local regtest chain, its containers and every live-demo "
                        "output (alerts, ground truth, datasets). The dashboard and batch results "
                        "stay. **The next start begins a fresh chain.**")
            sure = st.checkbox("I understand the chain will be deleted", key="ctl_reset_sure")
            if st.button("Delete chain and reset", type="primary", disabled=not sure,
                         key="ctl_reset"):
                ok, err = request_reset()
                if ok:
                    st.toast("Reset requested: the ops agent is removing the chain.",
                             icon=":material/restart_alt:")
                else:
                    st.error(f"Could not request the reset: {err}")
        la = ops.get("last_action")
        if la:
            age = staleness_s(la.get("at"))
            msg = (f"Last action: **{la.get('action')}** {la.get('status')} "
                   f"({_ago(age) + ' ago' if age is not None else la.get('at')}): "
                   f"{la.get('detail')}")
            (st.success if la.get("status") == "done" else st.info)(msg)

        model = (live_state or {}).get("model")
        report = load_chain_model()
        if model:
            st.caption(f":material/school: Trained model **in use**: `{model.get('id')}`, "
                       f"{model.get('train_campaigns') or '?'} training campaigns, threshold "
                       f"{model.get('threshold')}.")
        elif report:
            st.caption(":material/school: A trained model exists but the monitor has not "
                       "loaded it yet: it is picked up at the next start.")
        else:
            st.caption(":material/school: No trained live-chain model yet (rules only). "
                       "Stop the demo and run `scripts\\docker.ps1 train-live`.")

    # ---- components ------------------------------------------------------------
    st.subheader("Components")
    rows = component_rows(ops["containers"], live_state, sim)
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                 column_config={"state": st.column_config.TextColumn(
                     help="running / finished / failed / exited / not created")})

    status, detail = batch_demo_status(ops["containers"])
    summary = load_summary() or {}
    if status == "running":
        st.info(f"**Batch demo running** ({detail}). The batch pages show the previous run until "
                "it finishes (about 5 minutes).", icon=":material/hourglass_top:")
    elif status == "done":
        st.success(f"**Batch demo finished** ({detail}): {summary.get('flagged_reports', '?')} "
                   "forensic reports written.", icon=":material/check_circle:")
    elif status == "failed":
        st.error(f"**Batch demo failed** ({detail}). See its log below.",
                 icon=":material/error:")

    # ---- logs ------------------------------------------------------------------
    st.subheader("Logs")
    if not ops["logs"]:
        st.caption("No logs yet: the ops agent writes them every 2 seconds once it is running.")
    else:
        order = [s for s in SERVICES if s in ops["logs"]] + \
                [s for s in ops["logs"] if s not in SERVICES]
        default = "monitor" if "monitor" in order else order[0]
        pick = st.segmented_control(
            "Component", order, default=default, key="ctl_log_pick",
            format_func=lambda s: SERVICES.get(s, (s,))[0]) or default
        lines = ops["logs"].get(pick, "").splitlines()
        st.code("\n".join(lines[-80:]) or "(no output yet)", language=None)
        st.caption(f"Last {min(80, len(lines))} of the {len(lines)} most recent lines from "
                   f"`docker logs {pick}`.")
        st.download_button("Download this log", ops["logs"].get(pick, "").encode(),
                           file_name=f"{pick}.log", key="ctl_log_dl")
