import streamlit as st
import pandas as pd
from datetime import datetime, date, time, timedelta
import plotly.express as px
import plotly.graph_objects as go

from main import api, charts  # main.py must NOT import from app.py


# -----------------------------
# Overlap helpers
# -----------------------------
def compute_overlaps(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns:
      1) tasks_df: tasks with extra columns:
         - START_TS, END_TS, DURATION_SEC
         - OVERLAPS_ANY (bool)
         - OVERLAP_COUNT (int)
      2) windows_df: merged concurrency windows:
         - WINDOW_START, WINDOW_END, CONCURRENT_TASKS, WINDOW_DURATION_SEC
    Notes:
      - Uses END_TIME if present; otherwise tries START_TIME + DURATION (seconds).
      - If your DURATION is milliseconds, change unit='s' to unit='ms' below.
    """
    if df is None or df.empty:
        return df, pd.DataFrame()

    d = df.copy()

    d["START_TS"] = pd.to_datetime(d.get("START_TIME"), errors="coerce")
    d["END_TS"] = pd.to_datetime(d.get("END_TIME"), errors="coerce") if "END_TIME" in d.columns else pd.NaT

    # Fill missing END_TS from DURATION (assume seconds)
    if d["END_TS"].isna().any() and "DURATION" in d.columns:
        dur = pd.to_numeric(d["DURATION"], errors="coerce")
        mask = d["END_TS"].isna() & d["START_TS"].notna() & dur.notna()
        # If DURATION is ms in your system, change unit="s" to unit="ms"
        d.loc[mask, "END_TS"] = d.loc[mask, "START_TS"] + pd.to_timedelta(d.loc[mask, "DURATION"], unit="s")

    d = d.dropna(subset=["START_TS", "END_TS"]).copy()
    d = d[d["END_TS"] > d["START_TS"]].copy()
    if d.empty:
        return d, pd.DataFrame()

    d["DURATION_SEC"] = (d["END_TS"] - d["START_TS"]).dt.total_seconds()
    d = d.sort_values(["START_TS", "END_TS"]).reset_index(drop=True)

    # --- Concurrency windows via sweep line
    events = []
    for _, r in d.iterrows():
        events.append((r["START_TS"], +1))
        events.append((r["END_TS"], -1))
    # start before end at same time
    events.sort(key=lambda x: (x[0], -x[1]))

    windows = []
    cur = 0
    prev_t = None
    for t, delta in events:
        if prev_t is not None and t > prev_t and cur > 0:
            windows.append((prev_t, t, cur))
        cur += delta
        prev_t = t

    windows_df = pd.DataFrame(windows, columns=["WINDOW_START", "WINDOW_END", "CONCURRENT_TASKS"])
    if not windows_df.empty:
        windows_df["WINDOW_DURATION_SEC"] = (windows_df["WINDOW_END"] - windows_df["WINDOW_START"]).dt.total_seconds()
        windows_df = windows_df[windows_df["CONCURRENT_TASKS"] >= 2].copy()

    # --- Per-task overlap count
    st_arr = d["START_TS"].values
    en_arr = d["END_TS"].values

    overlap_counts = []
    for i in range(len(d)):
        mask = (st_arr < en_arr[i]) & (en_arr > st_arr[i])
        overlap_counts.append(int(mask.sum() - 1))  # exclude self

    d["OVERLAP_COUNT"] = overlap_counts
    d["OVERLAPS_ANY"] = d["OVERLAP_COUNT"] > 0

    return d, windows_df


# -----------------------------
# Cron descriptor helper
# -----------------------------
def cron_to_text(cron_expr: str) -> str:
    """
    Convert cron to human-readable text using cron-descriptor if available.
    If cron-descriptor is not installed or parsing fails, return the cron expression.
    """
    s = (cron_expr or "").strip()
    if not s:
        return ""

    # cron-descriptor (pip: cron-descriptor) commonly exposes: cron_descriptor.get_description
    try:
        from cron_descriptor import get_description  # type: ignore
        return get_description(s)
    except Exception:
        return s


def build_schedule_text_row(row: pd.Series) -> str:
    cron_val = str(row.get("CRON", "") or "").strip()
    freq_val = str(row.get("FREQUENCY", "") or "").strip()

    # If CRON is present => use cron-descriptor
    if cron_val:
        return cron_to_text(cron_val)

    # If CRON blank => use FREQUENCY as-is (do NOT run cron-descriptor)
    return freq_val


# -----------------------------
# App config
# -----------------------------
st.set_page_config(page_title="Datasphere Usage Dashboard", layout="wide")
st.title("SAP Datasphere Usage Dashboard (HANA DB)")
st.caption("Explore Memory usage now. vCPU usage will be added next.")


# -----------------------------
# Sidebar: cache utilities
# -----------------------------
with st.sidebar:
    st.header("Controls")
    if st.button("Clear cache"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()


# -----------------------------
# Sidebar: Filter UI
# -----------------------------
def build_filters_ui():
    st.sidebar.header("Filter window")

    start_date = st.sidebar.date_input("Start date", value=date.today() - timedelta(days=1))
    start_time = st.sidebar.time_input("Start time", value=time(0, 0))

    end_date = st.sidebar.date_input("End date", value=date.today())
    end_time = st.sidebar.time_input("End time", value=time(23, 59))

    start_dt = datetime.combine(start_date, start_time)
    end_dt = datetime.combine(end_date, end_time)

    if end_dt <= start_dt:
        st.sidebar.error("End datetime must be after start datetime.")
        return None

    with st.sidebar.expander("Optional: quick filters", expanded=False):
        host_filter = st.text_input("Host filter (contains)", value="").strip()
        app_user_filter = st.text_input("Application user filter (contains)", value="").strip()
        app_name_filter = st.text_input("Application name filter (contains)", value="").strip()
        only_failed_tasks = st.checkbox("Tasks: show FAILED only", value=False)
        only_oom_tasks = st.checkbox("Tasks: show OOM only", value=False)

    with st.sidebar.expander("Filter by days", expanded=False):
        day_filter = st.selectbox(
            "Choose days",
            options=["All days", "Weekend days (Sat/Sun)", "Weekdays (Mon–Fri)"],
            index=0,
        )

    with st.sidebar.expander("High-memory thresholds", expanded=False):
        stmt_mem_threshold_gb = st.number_input(
            "Statements: show if MAX_MEM_GB >= (GB)",
            min_value=0.0, value=5.0, step=1.0
        )
        task_mem_threshold_gb = st.number_input(
            "Tasks: show if PEAK_MEM_GB >= (GB)",
            min_value=0.0, value=5.0, step=1.0
        )
        top_n = st.number_input("Show top N", min_value=5, max_value=500, value=50, step=5)

    with st.sidebar.expander("Chart options", expanded=False):
        host_timeseries_limit_gb = st.number_input(
            "Overall memory chart limit line (GB)",
            min_value=0.0, value=0.0, step=1.0
        )

    apply = st.sidebar.button("✅ Apply filters", type="primary")

    return {
        "start_dt": start_dt,
        "end_dt": end_dt,
        "host_filter": host_filter,
        "app_user_filter": app_user_filter,
        "app_name_filter": app_name_filter,
        "only_failed_tasks": only_failed_tasks,
        "only_oom_tasks": only_oom_tasks,
        "day_filter": day_filter,
        "stmt_mem_threshold_gb": float(stmt_mem_threshold_gb),
        "task_mem_threshold_gb": float(task_mem_threshold_gb),
        "top_n": int(top_n),
        "host_timeseries_limit_gb": float(host_timeseries_limit_gb),
        "apply": apply,
    }


filters = build_filters_ui()
if filters is None:
    st.stop()


# -----------------------------
# Session state: apply-to-load
# -----------------------------
if "filters_applied" not in st.session_state:
    st.session_state.filters_applied = None

if filters["apply"]:
    st.session_state.filters_applied = filters

if st.session_state.filters_applied is None:
    st.info("Set filters in the sidebar and click **Apply filters** to load data.")
    st.stop()

F = st.session_state.filters_applied


# -----------------------------
# Load data (cached in main.py)
# -----------------------------
@st.cache_data(show_spinner=False)
def load_all_data(f: dict):
    host_df = api.get_host_memory(
        f["start_dt"], f["end_dt"],
        host_contains=f["host_filter"],
        day_filter=f["day_filter"],
    )
    stmt_df = api.get_statement_stats(
        f["start_dt"], f["end_dt"],
        host_contains=f["host_filter"],
        app_user_contains=f["app_user_filter"],
        app_name_contains=f["app_name_filter"],
        day_filter=f["day_filter"],
    )
    task_df = api.get_task_logs(
        f["start_dt"], f["end_dt"],
        app_name_contains=f["app_name_filter"],
        only_failed=f["only_failed_tasks"],
        only_oom=f["only_oom_tasks"],
        day_filter=f["day_filter"],
    )
    loadhist_df = api.get_load_history_host(
        f["start_dt"], f["end_dt"],
        day_filter=f["day_filter"],
    )
    cpu_df = api.get_load_history_host_cpu(
        f["start_dt"], f["end_dt"],
        day_filter=f["day_filter"],
    )
    task_v_ext_df = api.get_task_logs_v_ext(
        f["start_dt"], f["end_dt"],
        day_filter=f["day_filter"],
    )
    service_mem_df = api.get_host_service_memory(
        f["start_dt"], f["end_dt"],
        day_filter=f["day_filter"],
    )

    # ✅ NEW: schedules df
    task_sched_df = api.get_task_schedules_v_ext()

    return host_df, stmt_df, task_df, loadhist_df, cpu_df, task_v_ext_df, service_mem_df, task_sched_df


with st.spinner("Loading base data from HANA (cached)..."):
    host_df, stmt_df, task_df, loadhist_df, cpu_df, task_v_ext_df, service_mem_df, task_sched_df = load_all_data(F)


# -----------------------------
# Context banner
# -----------------------------
with st.container():
    st.markdown(
        f"""
        **Window:** `{F['start_dt']}` → `{F['end_dt']}`  
        **Host filter:** `{F['host_filter'] or '—'}` • **App name filter:** `{F['app_name_filter'] or '—'}` • **App user filter:** `{F['app_user_filter'] or '—'}`
        """
    )
    st.divider()


# ============================================================
# TOP LEVEL: Memory Usage vs vCPU Usage
# ============================================================
tab_mem_usage, tab_vcpu_usage = st.tabs(["💾 Memory Usage", "🧮 vCPU Usage"])


# ============================================================
# TAB 1: Memory Usage
# ============================================================
with tab_mem_usage:
    sub_mem, sub_stmt, sub_task, sub_week = st.tabs(["💾 Over All Memory", "🧾 Statements", "🧩 Tasks", "📅 Weekends"])

    with sub_mem:
        st.header("Overall Memory (OS-level + Load history + Service memory)")

        if host_df is None or host_df.empty:
            st.warning("No host-memory rows found in the selected window.")
        else:
            host_df = host_df.copy()
            host_df["TS"] = pd.to_datetime(host_df["TS"], errors="coerce")
            host_df = host_df.dropna(subset=["TS"]).copy()

            t1, t2, t3 = st.tabs(["Overview", "Comparisons", "Time zones"])

            with t1:
                c1, c2, c3 = st.columns(3)
                c1.metric("Max Used (GB)", f"{host_df['USED_GB'].max():.2f}")
                c2.metric("Min Available (GB)", f"{host_df['AVAILABLE_GB'].min():.2f}")
                c3.metric("Max Allocation Limit (GB)", f"{host_df['ALLOCATION_LIMIT_GB'].max():.2f}")

                fig_host = charts.host_timeseries(host_df, ts_col="TS", limit_line_gb=F["host_timeseries_limit_gb"])
                st.plotly_chart(fig_host, use_container_width=True)

                with st.expander("Data (OS-level memory, no bucketing)"):
                    st.dataframe(host_df, use_container_width=True)

                st.subheader("Units")
                unit = st.radio(
                    "View measure",
                    options=["GB", "MB"],
                    index=0,
                    horizontal=True,
                    key="mem_unit",
                )

                st.subheader("Load History Host Memory (SYS.HOST_LOAD_HISTORY_HOST)")

                if loadhist_df is None or loadhist_df.empty:
                    st.info("No HOST_LOAD_HISTORY_HOST rows found in the selected window.")
                else:
                    if unit == "GB":
                        col = "MEMORY_USED_GB"
                        suffix = "GB"
                    else:
                        col = "MEMORY_USED_MB"
                        suffix = "MB"

                    k1, k2 = st.columns(2)
                    k1.metric(f"Max Used ({suffix})", f"{loadhist_df[col].max():.2f}")
                    k2.metric(f"Min Used ({suffix})", f"{loadhist_df[col].min():.2f}")

                    fig_lh = charts.load_history_host_timeseries(loadhist_df, unit=unit)
                    st.plotly_chart(fig_lh, use_container_width=True)

                    with st.expander("Data (HOST_LOAD_HISTORY_HOST)"):
                        cols = [
                            "TIME",
                            "MEMORY_USED_GB", "MEMORY_USED_MB",
                            "MEMORY_ALLOCATION_LIMIT_GB", "MEMORY_ALLOCATION_LIMIT_MB",
                        ]
                        cols = [c for c in cols if c in loadhist_df.columns]
                        st.dataframe(loadhist_df[cols], use_container_width=True)

                st.subheader("Service Memory ( _SYS_STATISTICS.HOST_SERVICE_MEMORY )")

                measure_options = [
                    "Total Memory Used",
                    "Host Allocation Limit",
                    "Service Allocation Limit",
                ]

                measures = st.multiselect(
                    "Select measures to plot (choose one or multiple)",
                    options=measure_options,
                    default=["Total Memory Used"],
                    key="svc_mem_measures",
                )

                if service_mem_df is None or service_mem_df.empty:
                    st.info("No HOST_SERVICE_MEMORY rows found in the selected window.")
                else:
                    fig_svc = charts.host_service_memory_timeseries(
                        service_mem_df,
                        unit=unit,
                        measures=measures,
                    )
                    st.plotly_chart(fig_svc, use_container_width=True)

                    with st.expander("Data (HOST_SERVICE_MEMORY)"):
                        st.dataframe(service_mem_df, use_container_width=True)

            with t2:
                # st.info("Comparisons section kept as-is (same as your base code).")
                st.caption("Compare current vs previous periods (All hosts sum).")
                metric = st.selectbox(
                    "Metric",
                    options=["USED_GB", "AVAILABLE_GB", "ALLOCATION_LIMIT_GB"],
                    index=0,
                    key="cmp_metric",
                )

                def base_series_all_hosts(df: pd.DataFrame) -> pd.DataFrame:
                    d = df.copy()
                    d = d.groupby("TS", as_index=False)[metric].sum().sort_values("TS")
                    d["YEAR"] = d["TS"].dt.year
                    d["QUARTER"] = d["TS"].dt.to_period("Q").astype(str)
                    d["MONTH"] = d["TS"].dt.to_period("M").astype(str)
                    return d

                base = base_series_all_hosts(host_df)
                if base.empty:
                    st.info("No data available for this selection.")
                else:
                    def period_agg(d: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, agg: str) -> float:
                        x = d[(d["TS"] >= start) & (d["TS"] < end)][metric].dropna()
                        if x.empty:
                            return 0.0
                        agg = (agg or "mean").lower()
                        if agg == "max":
                            return float(x.max())
                        if agg == "p95":
                            return float(x.quantile(0.95))
                        return float(x.mean())

                    def _safe_pct(delta: float, basev: float) -> float:
                        return (delta / basev * 100.0) if basev not in (0, None) else 0.0

                    def compare_two_periods_bar(title, prev_label, prev_value, cur_label, cur_value, metric_name) -> go.Figure:
                        delta = cur_value - prev_value
                        pct = _safe_pct(delta, prev_value)

                        metric_upper = metric_name.upper()
                        increase_is_good = metric_upper == "AVAILABLE_GB"

                        if delta >= 0:
                            cur_color = "seagreen" if increase_is_good else "crimson"
                        else:
                            cur_color = "crimson" if increase_is_good else "seagreen"

                        prev_color = "lightslategray"

                        df_bar = pd.DataFrame(
                            {"PERIOD": [prev_label, cur_label], "VALUE": [prev_value, cur_value], "COLOR": [prev_color, cur_color]}
                        )

                        fig = go.Figure()
                        fig.add_trace(
                            go.Bar(
                                x=df_bar["PERIOD"],
                                y=df_bar["VALUE"],
                                marker=dict(color=df_bar["COLOR"]),
                                text=[f"{v:,.2f}" for v in df_bar["VALUE"]],
                                textposition="outside",
                            )
                        )

                        sign = "+" if delta >= 0 else ""
                        fig.add_annotation(
                            x=0.5,
                            y=max(prev_value, cur_value) * 1.12 if max(prev_value, cur_value) > 0 else 1,
                            xref="paper",
                            yref="y",
                            text=f"Δ {sign}{delta:,.2f} GB  ({sign}{pct:.1f}%)",
                            showarrow=False,
                            font=dict(size=14),
                        )
                        fig.add_hline(y=prev_value, line_dash="dash", opacity=0.5)

                        fig.update_layout(
                            title=title,
                            template="plotly_white",
                            height=430,
                            xaxis_title="Period",
                            yaxis_title=f"{metric_name} (GB)",
                            margin=dict(t=80),
                        )
                        fig.update_yaxes(rangemode="tozero")
                        return fig

                    def breakdown_grouped_bars(d: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, title: str) -> go.Figure:
                        x = d[(d["TS"] >= start) & (d["TS"] < end)].copy()
                        if x.empty:
                            return go.Figure()
                        x["MONTH"] = x["TS"].dt.to_period("M").astype(str)
                        b = x.groupby("MONTH", as_index=False)[metric].mean()

                        fig = go.Figure()
                        fig.add_trace(go.Bar(x=b["MONTH"], y=b[metric], text=[f"{v:,.2f}" for v in b[metric]], textposition="outside"))
                        fig.update_layout(
                            title=title,
                            template="plotly_white",
                            height=380,
                            xaxis_title="Month",
                            yaxis_title=f"{metric} (GB, mean)",
                            margin=dict(t=70),
                        )
                        fig.update_yaxes(rangemode="tozero")
                        return fig

                    st.subheader("Year-over-Year (YoY)")
                    years = sorted(base["YEAR"].dropna().unique().tolist())
                    if len(years) < 2:
                        st.info("Need at least 2 years of data for YoY.")
                    else:
                        y = st.selectbox("Year", options=years, index=len(years) - 1, key="yoy_year")
                        agg = st.radio("Aggregation", options=["mean", "p95", "max"], index=0, horizontal=True, key="yoy_agg")

                        cur_start, cur_end = pd.Timestamp(y, 1, 1), pd.Timestamp(y + 1, 1, 1)
                        prev_start, prev_end = pd.Timestamp(y - 1, 1, 1), pd.Timestamp(y, 1, 1)

                        cur_val = period_agg(base, cur_start, cur_end, agg=agg)
                        prev_val = period_agg(base, prev_start, prev_end, agg=agg)

                        delta = cur_val - prev_val
                        pct = (delta / prev_val * 100.0) if prev_val else 0.0
                        k1, k2, k3 = st.columns(3)
                        k1.metric(f"{y-1} {agg}", f"{prev_val:,.2f} GB")
                        k2.metric(f"{y} {agg}", f"{cur_val:,.2f} GB", delta=f"{delta:+,.2f} GB")
                        k3.metric("Change", f"{pct:+.1f}%")

                        st.plotly_chart(
                            compare_two_periods_bar(
                                title=f"YoY — {metric} — All hosts (sum) — {agg.upper()}",
                                prev_label=str(y - 1),
                                prev_value=prev_val,
                                cur_label=str(y),
                                cur_value=cur_val,
                                metric_name=metric,
                            ),
                            use_container_width=True,
                        )

                        with st.expander("More detail: monthly breakdown inside each year"):
                            colA, colB = st.columns(2)
                            with colA:
                                st.plotly_chart(breakdown_grouped_bars(base, prev_start, prev_end, f"{y-1} monthly — {metric} (mean)"), use_container_width=True)
                            with colB:
                                st.plotly_chart(breakdown_grouped_bars(base, cur_start, cur_end, f"{y} monthly — {metric} (mean)"), use_container_width=True)

                    st.subheader("Quarter-over-Quarter (QoQ)")
                    quarters = sorted(base["QUARTER"].dropna().unique().tolist())
                    if len(quarters) < 2:
                        st.info("Need at least 2 quarters of data for QoQ.")
                    else:
                        q = st.selectbox("Quarter", options=quarters, index=len(quarters) - 1, key="qoq_quarter")
                        agg = st.radio("Aggregation", options=["mean", "p95", "max"], index=0, horizontal=True, key="qoq_agg")

                        q_cur = pd.Period(q, freq="Q")
                        q_prev = q_cur - 1

                        cur_start = q_cur.start_time
                        cur_end = q_cur.end_time + pd.Timedelta(nanoseconds=1)
                        prev_start = q_prev.start_time
                        prev_end = q_prev.end_time + pd.Timedelta(nanoseconds=1)

                        cur_val = period_agg(base, cur_start, cur_end, agg=agg)
                        prev_val = period_agg(base, prev_start, prev_end, agg=agg)

                        delta = cur_val - prev_val
                        pct = (delta / prev_val * 100.0) if prev_val else 0.0
                        k1, k2, k3 = st.columns(3)
                        k1.metric(f"{q_prev} {agg}", f"{prev_val:,.2f} GB")
                        k2.metric(f"{q_cur} {agg}", f"{cur_val:,.2f} GB", delta=f"{delta:+,.2f} GB")
                        k3.metric("Change", f"{pct:+.1f}%")

                        st.plotly_chart(
                            compare_two_periods_bar(
                                title=f"QoQ — {metric} — All hosts (sum) — {agg.upper()}",
                                prev_label=str(q_prev),
                                prev_value=prev_val,
                                cur_label=str(q_cur),
                                cur_value=cur_val,
                                metric_name=metric,
                            ),
                            use_container_width=True,
                        )

                        with st.expander("More detail: monthly breakdown inside each quarter"):
                            colA, colB = st.columns(2)
                            with colA:
                                st.plotly_chart(breakdown_grouped_bars(base, prev_start, prev_end, f"{q_prev} monthly — {metric} (mean)"), use_container_width=True)
                            with colB:
                                st.plotly_chart(breakdown_grouped_bars(base, cur_start, cur_end, f"{q_cur} monthly — {metric} (mean)"), use_container_width=True)

            # ---- Time zones (unchanged)

            with t3:
                st.caption("Same GB values, timestamps displayed in different time zones (All hosts sum).")
                # st.info("Time zones section kept as-is (same as your base code).")
                st.caption("Same GB values, timestamps displayed in different time zones (All hosts sum).")

                tz_source = st.selectbox(
                    "Assume TS is in this timezone (source)",
                    options=["UTC", "Asia/Kolkata", "Europe/London", "America/New_York"],
                    index=0,
                    key="tz_source",
                )
                us_tz = st.selectbox(
                    "USA timezone",
                    options=["America/New_York", "America/Chicago", "America/Denver", "America/Los_Angeles"],
                    index=0,
                    key="tz_us",
                )
                tz_metric = st.selectbox(
                    "Metric",
                    options=["USED_GB", "AVAILABLE_GB", "ALLOCATION_LIMIT_GB"],
                    index=0,
                    key="tz_metric",
                )

                d = host_df.copy()
                d = d.groupby("TS", as_index=False)[tz_metric].sum().sort_values("TS")

                ts_local = d["TS"].dt.tz_localize(tz_source, ambiguous="NaT", nonexistent="shift_forward")
                d["TS_SRC"] = ts_local
                d = d.dropna(subset=["TS_SRC"]).copy()

                tz_map = {"UK (London)": "Europe/London", f"USA ({us_tz})": us_tz, "India (Kolkata)": "Asia/Kolkata"}

                long = []
                for label, tz in tz_map.items():
                    one = d[[tz_metric, "TS_SRC"]].copy()
                    one["TZ"] = label
                    one["TS"] = one["TS_SRC"].dt.tz_convert(tz)
                    long.append(one[["TZ", "TS", tz_metric]])

                tz_long = pd.concat(long, ignore_index=True)

                fig = px.line(
                    tz_long.sort_values("TS"),
                    x="TS",
                    y=tz_metric,
                    facet_row="TZ",
                    title=f"{tz_metric} shown in UK / USA / India time (All hosts sum)",
                    labels={"TS": "Time", tz_metric: "GB"},
                )
                fig.update_layout(template="plotly_white", height=260 * tz_long["TZ"].nunique())
                fig.update_xaxes(tickformat="%Y-%m-%d %H:%M")
                st.plotly_chart(fig, use_container_width=True)

                with st.expander("Preview table"):
                    out = d[["TS_SRC", tz_metric]].copy()
                    out["UK_TIME"] = out["TS_SRC"].dt.tz_convert("Europe/London")
                    out["USA_TIME"] = out["TS_SRC"].dt.tz_convert(us_tz)
                    out["INDIA_TIME"] = out["TS_SRC"].dt.tz_convert("Asia/Kolkata")
                    st.dataframe(out.head(200), use_container_width=True)

    # Statements tab (kept as in your base, minimal)
    with sub_stmt:
        st.header("Statements / Activity (M_MULTIDIMENSIONAL_STATEMENT_STATISTICS)")
        if stmt_df is None or stmt_df.empty:
            st.warning("No statement rows found in the selected window.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Max statement peak (GB)", f"{stmt_df['MAX_MEM_GB'].max():.2f}")
            c2.metric("Total statements", f"{len(stmt_df):,}")
            c3.metric(
                "Distinct app users",
                f"{stmt_df['APPLICATION_USER_NAME'].nunique():,}" if "APPLICATION_USER_NAME" in stmt_df.columns else "—"
            )

            top = stmt_df[stmt_df["MAX_MEM_GB"] >= float(F["stmt_mem_threshold_gb"])].copy()
            top = top.sort_values("MAX_MEM_GB", ascending=False).head(int(F["top_n"]))

            cols = [
                "LAST_EXECUTION_TIMESTAMP", "HOST", "APPLICATION_NAME", "APPLICATION_USER_NAME",
                "USER_NAME", "STATEMENT_TYPE", "STATEMENT_HASH", "MAX_MEM_GB",
                "EXECUTION_COUNT", "MAX_CALLED_THREAD_COUNT", "LAST_EXECUTION_STATUS",
            ]
            cols = [c for c in cols if c in top.columns]
            st.dataframe(top[cols], use_container_width=True)

    # Statements tab (unchanged)
    with sub_stmt:
        st.header("Statements / Activity (M_MULTIDIMENSIONAL_STATEMENT_STATISTICS)")
        if stmt_df is None or stmt_df.empty:
            st.warning("No statement rows found in the selected window.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Max statement peak (GB)", f"{stmt_df['MAX_MEM_GB'].max():.2f}")
            c2.metric("Total statements", f"{len(stmt_df):,}")
            c3.metric(
                "Distinct app users",
                f"{stmt_df['APPLICATION_USER_NAME'].nunique():,}" if "APPLICATION_USER_NAME" in stmt_df.columns else "—"
            )

            top = stmt_df[stmt_df["MAX_MEM_GB"] >= float(F["stmt_mem_threshold_gb"])].copy()
            top = top.sort_values("MAX_MEM_GB", ascending=False).head(int(F["top_n"]))

            cols = [
                "LAST_EXECUTION_TIMESTAMP", "HOST", "APPLICATION_NAME", "APPLICATION_USER_NAME",
                "USER_NAME", "STATEMENT_TYPE", "STATEMENT_HASH", "MAX_MEM_GB",
                "EXECUTION_COUNT", "MAX_CALLED_THREAD_COUNT", "LAST_EXECUTION_STATUS",
            ]
            cols = [c for c in cols if c in top.columns]
            st.dataframe(top[cols], use_container_width=True)

    # ============================================================
    # Tasks tab (task logs + v_ext + overlaps + schedules table at end)
    # ============================================================
    with sub_task:
        st.header("Datasphere Tasks (DWC_GLOBAL.TASK_LOGS_MEMORY)")
        if task_df is None or task_df.empty:
            st.warning("No task-log rows found in the selected window.")
        else:
            tasks = task_df.copy()
            tasks["STATUS_NORM"] = tasks.get("STATUS", "").astype(str).str.strip().str.upper()
            failed_all = tasks[tasks["STATUS_NORM"].eq("FAILED")].copy()

            view = tasks.copy()
            if "PEAK_MEM_GB" in view.columns:
                view = view[view["PEAK_MEM_GB"] >= float(F["task_mem_threshold_gb"])].copy()
            view = view.sort_values("PEAK_MEM_GB" if "PEAK_MEM_GB" in view.columns else "START_TIME", ascending=False)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Tasks in window", f"{len(tasks):,}")
            c2.metric("Failed tasks", f"{len(failed_all):,}")
            c3.metric("Max task peak (GB)", f"{tasks['PEAK_MEM_GB'].max():.2f}" if "PEAK_MEM_GB" in tasks.columns else "—")
            c4.metric("OOM flagged", f"{tasks['OOM_BOOL'].sum():,}" if "OOM_BOOL" in tasks.columns else "—")

            cols = ["TASK_LOG_ID", "START_TIME", "END_TIME", "OBJECT_ID", "APPLICATION_NAME", "SPACE_ID", "USER", "STATUS", "SUB_STATUS", "PEAK_MEM_GB"]
            cols = [c for c in cols if c in view.columns]
            st.subheader("Tasks (sorted by peak memory)")
            st.dataframe(view[cols], use_container_width=True)
            st.dataframe(failed_all[cols], use_container_width=True)
        st.divider()
        st.subheader("Extended Task Logs (DWC_GLOBAL.TASK_LOGS_V_EXT)")

        # ✅ FIX: only build filters if df exists + not empty
        if task_v_ext_df is None or task_v_ext_df.empty:
            st.info("No TASK_LOGS_V_EXT rows found in the selected window.")
        else:
            # Activity/Object filters
            activity_options = sorted([x for x in task_v_ext_df["ACTIVITY"].dropna().unique().tolist()]) if "ACTIVITY" in task_v_ext_df.columns else []
            object_id_options = sorted([x for x in task_v_ext_df["OBJECT_ID"].dropna().unique().tolist()]) if "OBJECT_ID" in task_v_ext_df.columns else []

            c1, c2 = st.columns(2)
            with c1:
                selected_activity = st.multiselect("Select activity type(s)", activity_options)
            with c2:
                selected_object_ids = st.multiselect("Select Object ID(s)", object_id_options)

            filtered_task_v_ext = task_v_ext_df.copy()
            if selected_activity and "ACTIVITY" in filtered_task_v_ext.columns:
                filtered_task_v_ext = filtered_task_v_ext[filtered_task_v_ext["ACTIVITY"].isin(selected_activity)].copy()
            if selected_object_ids and "OBJECT_ID" in filtered_task_v_ext.columns:
                filtered_task_v_ext = filtered_task_v_ext[filtered_task_v_ext["OBJECT_ID"].isin(selected_object_ids)].copy()

            all_cols = list(filtered_task_v_ext.columns)
            default_cols = [
                "SPACE_ID",
                "OBJECT_ID",
                "PEAK_MEMORY",
                "START_TIME",
                "END_TIME",
                "TRIGGER_TYPE",
                "TRIGGERED_BY",
                "DURATION",
                "STATUS",
            ]
            default_cols = [c for c in default_cols if c in all_cols]
            if not default_cols:
                default_cols = all_cols[:10]

            selected_cols = st.multiselect(
                "Choose columns to display",
                options=all_cols,
                default=default_cols,
                key="task_v_ext_cols",
            )

            if not selected_cols:
                st.warning("Please select at least 1 column.")
            else:
                st.dataframe(filtered_task_v_ext[selected_cols], use_container_width=True)

            # -----------------------------
            # Overlapping tasks
            # -----------------------------
            st.divider()
            st.subheader("Overlapping tasks (concurrency)")

            tasks_ovl_df, overlap_windows_df = compute_overlaps(filtered_task_v_ext)

            if tasks_ovl_df is None or tasks_ovl_df.empty:
                st.info("Not enough valid START_TIME/END_TIME data to compute overlaps.")
            else:
                total_tasks = len(tasks_ovl_df)
                overlapped_tasks = int(tasks_ovl_df["OVERLAPS_ANY"].sum())
                max_concurrency = int(overlap_windows_df["CONCURRENT_TASKS"].max()) if overlap_windows_df is not None and not overlap_windows_df.empty else 1

                c1, c2, c3 = st.columns(3)
                c1.metric("Tasks (valid intervals)", f"{total_tasks:,}")
                c2.metric("Tasks overlapping", f"{overlapped_tasks:,}")
                c3.metric("Max concurrent tasks", f"{max_concurrency:,}")

                st.markdown("### Overlap windows (time ranges where concurrency ≥ 2)")
                if overlap_windows_df is None or overlap_windows_df.empty:
                    st.info("No overlap windows found.")
                else:
                    st.dataframe(
                        overlap_windows_df.sort_values(
                            ["CONCURRENT_TASKS", "WINDOW_DURATION_SEC"],
                            ascending=[False, False]
                        ),
                        use_container_width=True
                    )

                st.markdown("### Tasks that overlap (sorted by overlap count)")
                show_cols = [
                    "TASK_LOG_ID", "SPACE_ID", "OBJECT_ID", "STATUS", "SUB_STATUS",
                    "START_TS", "END_TS", "DURATION_SEC", "OVERLAP_COUNT",
                    "TRIGGER_TYPE", "TRIGGERED_BY",
                ]
                show_cols = [c for c in show_cols if c in tasks_ovl_df.columns]

                st.dataframe(
                    tasks_ovl_df[tasks_ovl_df["OVERLAPS_ANY"]]
                    .sort_values(["OVERLAP_COUNT", "START_TS"], ascending=[False, True])[show_cols],
                    use_container_width=True
                )

        # -----------------------------
        # ✅ NEW TABLE AT END: TASK_SCHEDULES_V_EXT
        # -----------------------------
        st.divider()
        st.subheader("Task Schedules (DWC_GLOBAL.TASK_SCHEDULES_V_EXT)")
        st.caption("Cron is converted to normal text (cron-descriptor). If Cron is blank, Frequency is shown as-is.")

        if task_sched_df is None or task_sched_df.empty:
            st.info("No TASK_SCHEDULES_V_EXT rows found.")
        else:
            sched = task_sched_df.copy()

            # Build readable schedule text
            sched["SCHEDULE_TEXT"] = sched.apply(build_schedule_text_row, axis=1)

            # Default visible columns
            available = list(sched.columns)
            default_sched_cols = [
                "SPACE_ID", "OBJECT_ID", "APPLICATION_ID", "ACTIVITY", "OWNER",
                "SCHEDULE_TEXT", "CRON", "FREQUENCY", "TZ_NAME",
                "CHANGED_BY", "CHANGED_AT",
            ]
            default_sched_cols = [c for c in default_sched_cols if c in available]
            if not default_sched_cols:
                default_sched_cols = available[:10]

            sel_sched_cols = st.multiselect(
                "Select columns to display (Schedules)",
                options=available,
                default=default_sched_cols,
                key="task_sched_cols",
            )

            if not sel_sched_cols:
                st.warning("Select at least 1 column to display.")
            else:
                st.dataframe(
                    sched.sort_values(["SPACE_ID", "OBJECT_ID"])[sel_sched_cols],
                    use_container_width=True
                )

    # Weekends tab (unchanged)
    with sub_week:
        st.header("Weekends — Daily Lines (each line = a day)")
        if host_df is None or host_df.empty:
            st.info("No host memory data available.")
        else:
            metric = st.selectbox(
                "Metric",
                options=["USED_GB", "AVAILABLE_GB", "ALLOCATION_LIMIT_GB"],
                index=0,
                key="weekend_metric_select",
            )
            fig = charts.weekend_daily_lines(host_df, metric_col=metric, host=None, ts_col="TS")
            st.plotly_chart(fig, use_container_width=True)


# ============================================================
# TAB 2: vCPU Usage
# ============================================================
with tab_vcpu_usage:
    st.header("vCPU Usage")

    if cpu_df is None or cpu_df.empty:
        st.warning("No vCPU rows found in the selected window.")
    else:
        d = cpu_df.copy()
        d["TIME"] = pd.to_datetime(d["TIME"], errors="coerce")
        d["CPU"] = pd.to_numeric(d["CPU"], errors="coerce")
        d = d.dropna(subset=["TIME", "CPU"]).copy()

        c1, c2, c3 = st.columns(3)
        c1.metric("Max CPU (%)", f"{d['CPU'].max():.2f}")
        c2.metric("Avg CPU (%)", f"{d['CPU'].mean():.2f}")
        c3.metric("P95 CPU (%)", f"{d['CPU'].quantile(0.95):.2f}")

        fig_cpu = charts.vcpu_usage_timeseries(d)
        st.plotly_chart(fig_cpu, use_container_width=True)
