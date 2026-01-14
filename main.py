import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Tuple, Optional, List

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from hdbcli import dbapi

import plotly.express as px
import plotly.graph_objects as go

load_dotenv()

# -----------------------------
# ENV
# -----------------------------
DB_USER = os.getenv("db_user")
DB_PASSWORD = os.getenv("db_password")
DB_HOST = os.getenv("db_host")
DB_PORT = int(os.getenv("db_port", "443"))
DB_SCHEMA = os.getenv("db_schema")

DB_ENCRYPT = os.getenv("db_encrypt", "true").lower() in ("1", "true", "yes", "y")
DB_SSL_VALIDATE = os.getenv("db_ssl_validate_certificate", "false").lower() in ("1", "true", "yes", "y")

# Exact conversion constants
BYTES_TO_GB = 1073741824  # bytes -> GB
BYTES_TO_MB = 1048576     # bytes -> MB


def _ensure_env():
    if not DB_USER or not DB_PASSWORD or not DB_HOST:
        raise RuntimeError(
            "Missing env vars: db_user, db_password, db_host (optional: db_port, db_schema)."
        )


@st.cache_resource(show_spinner=False)
def get_conn():
    _ensure_env()
    conn = dbapi.connect(
        address=DB_HOST,
        port=DB_PORT,
        user=DB_USER,
        password=DB_PASSWORD,
        encrypt=DB_ENCRYPT,
        sslValidateCertificate=DB_SSL_VALIDATE,
    )
    if DB_SCHEMA:
        cur = conn.cursor()
        cur.execute(f'SET SCHEMA "{DB_SCHEMA}"')
        cur.close()
    return conn


def run_query_df(sql: str, params: Tuple[Any, ...] = (), fetch_size: int = 5000) -> pd.DataFrame:
    conn = get_conn()
    cur = conn.cursor()
    try:
        cur.execute(sql, params)
        cols = [d[0] for d in cur.description] if cur.description else []
        out_rows = []
        while True:
            chunk = cur.fetchmany(fetch_size)
            if not chunk:
                break
            out_rows.extend(chunk)
        return pd.DataFrame(out_rows, columns=cols)
    finally:
        cur.close()


def _like_contains(term: str) -> str:
    term = (term or "")
    term = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{term}%"


def _to_ts(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce")


def _to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _filter_by_days(df: pd.DataFrame, ts_col: str, day_filter: str) -> pd.DataFrame:
    """
    day_filter:
      - "All days"
      - "Weekend days (Sat/Sun)"
      - "Weekdays (Mon–Fri)"
    """
    if df is None or df.empty or ts_col not in df.columns:
        return df

    tmp = df.copy()
    tmp[ts_col] = pd.to_datetime(tmp[ts_col], errors="coerce")
    tmp = tmp.dropna(subset=[ts_col]).copy()

    if day_filter == "Weekend days (Sat/Sun)":
        return tmp[tmp[ts_col].dt.dayofweek.isin([5, 6])].copy()

    if day_filter == "Weekdays (Mon–Fri)":
        return tmp[tmp[ts_col].dt.dayofweek.isin([0, 1, 2, 3, 4])].copy()

    return tmp


# -----------------------------
# SQL Builder
# -----------------------------
@dataclass(frozen=True)
class Queries:
    def host_memory_sql(self) -> str:
        return """
        SELECT
            SYS_TIMESTAMP AS TS,
            HOST,
            ALLOCATION_LIMIT,
            INSTANCE_TOTAL_MEMORY_USED_SIZE
        FROM "_SYS_STATISTICS"."HOST_RESOURCE_UTILIZATION_STATISTICS"
        WHERE SYS_TIMESTAMP >= ? AND SYS_TIMESTAMP < ?
          AND ( ? = '' OR HOST LIKE ? ESCAPE '\\' )
        ORDER BY TS, HOST
        """

    def statement_stats_sql(self) -> str:
        return """
        SELECT
            LAST_EXECUTION_TIMESTAMP,
            HOST,
            APPLICATION_NAME,
            APPLICATION_USER_NAME,
            USER_NAME,
            STATEMENT_TYPE,
            STATEMENT_HASH,
            MAX_EXECUTION_MEMORY_SIZE,
            TOTAL_EXECUTION_MEMORY_SIZE,
            AVG_EXECUTION_MEMORY_SIZE,
            EXECUTION_COUNT,
            MAX_CALLED_THREAD_COUNT,
            LAST_EXECUTION_STATUS
        FROM "SYS"."M_MULTIDIMENSIONAL_STATEMENT_STATISTICS"
        WHERE LAST_EXECUTION_TIMESTAMP >= ? AND LAST_EXECUTION_TIMESTAMP < ?
          AND ( ? = '' OR HOST LIKE ? ESCAPE '\\' )
          AND ( ? = '' OR APPLICATION_USER_NAME LIKE ? ESCAPE '\\' )
          AND ( ? = '' OR APPLICATION_NAME LIKE ? ESCAPE '\\' )
        ORDER BY LAST_EXECUTION_TIMESTAMP
        """

    def statement_text_by_hash_sql(self) -> str:
        return """
        SELECT
            STATEMENT_HASH,
            SUBSTRING(STATEMENT_STRING, 1, 5000) AS STATEMENT_STRING
        FROM "SYS"."M_MULTIDIMENSIONAL_STATEMENT_STATISTICS"
        WHERE STATEMENT_HASH = ?
        ORDER BY LAST_EXECUTION_TIMESTAMP DESC
        LIMIT 1
        """

    def task_logs_sql(self) -> str:
        return """
        SELECT
            TASK_LOG_ID,
            START_TIME,
            RUN_TIME,
            OBJECT_ID,
            APPLICATION_NAME,
            SPACE_ID,
            USER,
            STATUS,
            SUB_STATUS,
            OOM,
            PEAK_MEMORY,
            USED_IN_MEMORY,
            USED_IN_DISK,
            SPARK_PEAK_MEMORY
        FROM "DWC_GLOBAL"."TASK_LOGS_MEMORY"
        WHERE START_TIME >= ? AND START_TIME < ?
          AND ( ? = '' OR APPLICATION_NAME LIKE ? ESCAPE '\\' )
        ORDER BY START_TIME
        """

    def task_messages_by_id_sql(self) -> str:
        return """
        SELECT
            TASK_LOG_ID,
            DETAILS
        FROM "DWC_GLOBAL"."TASK_LOG_MESSAGES_V_EXT"
        WHERE TASK_LOG_ID = ?
        """

    def task_statements_by_id_sql(self) -> str:
        return """
        SELECT
            TASK_LOG_ID,
            SUBSTRING(STATEMENTS, 1, 20000) AS STATEMENTS
        FROM "DWC_GLOBAL"."TASK_LOGS_MEMORY"
        WHERE TASK_LOG_ID = ?
        """

    def load_history_host_sql(self) -> str:
        return """
        SELECT
            TIME,
            MEMORY_USED,
            MEMORY_ALLOCATION_LIMIT
        FROM "_SYS_STATISTICS"."HOST_LOAD_HISTORY_HOST"
        WHERE TIME >= ? AND TIME < ?
        ORDER BY TIME
        """

    def load_history_host_cpu_sql(self) -> str:
        return """
        SELECT
            TIME,
            CPU
        FROM "_SYS_STATISTICS"."HOST_LOAD_HISTORY_HOST"
        WHERE TIME >= ? AND TIME < ?
        ORDER BY TIME
        """

    def host_service_memory_sql(self) -> str:
        return """
        SELECT
            SNAPSHOT_ID,
            SERVICE_NAME,
            ALLOCATION_LIMIT            AS HOST_ALLOCATION_LIMIT,
            EFFECTIVE_ALLOCATION_LIMIT  AS SERVICE_ALLOCATION_LIMIT,
            TOTAL_MEMORY_USED_SIZE
        FROM "_SYS_STATISTICS"."HOST_SERVICE_MEMORY"
        WHERE SNAPSHOT_ID >= ? AND SNAPSHOT_ID < ?
        ORDER BY SNAPSHOT_ID, SERVICE_NAME
        """

    # ✅ TASK_LOGS_V_EXT
    def task_logs_v_ext_sql(self) -> str:
        return """
        SELECT
            "TASK_LOG_ID",
            "SPACE_ID",
            "APPLICATION_ID",
            "OBJECT_ID",
            "ACTIVITY",
            "PEAK_MEMORY",
            "PEAK_CPU",
            "RECORDS",
            "STATUS",
            "SUB_STATUS_CODE",
            "SUB_STATUS",
            "START_TIME",
            "END_TIME",
            "TRIGGER_TYPE",
            "TRIGGERED_BY",
            "DURATION",
            "START_DATE"
        FROM "DWC_GLOBAL"."TASK_LOGS_V_EXT"
        WHERE "START_TIME" >= ? AND "START_TIME" < ?
          AND SPACE_ID IN (
            'AEROSPACE', 'FINANCE', 'GOVERNANCE', 'INVENTORY', 'MASTER_DATA',
            'PROCUREMENT','PRODUCTION', 'PROJECT_SYSTEMS', 'SALES', 'SFDC', 'TRAINING'
          )
        ORDER BY "START_TIME"
        """

    # ✅ NEW: TASK_SCHEDULES_V_EXT
    def task_schedules_v_ext_sql(self) -> str:
        return """
        SELECT
            "SPACE_ID",
            "OBJECT_ID",
            "APPLICATION_ID",
            "ACTIVITY",
            "OWNER",
            "CRON",
            "FREQUENCY",
            "CHANGED_BY",
            "CHANGED_AT",
            "TZ_NAME"
        FROM "DWC_GLOBAL"."TASK_SCHEDULES_V_EXT"
        ORDER BY "SPACE_ID", "OBJECT_ID"
        """


Q = Queries()


class API:
    @st.cache_data(show_spinner=False)
    def get_host_memory(
        _self,
        start_dt: datetime,
        end_dt: datetime,
        host_contains: str = "",
        day_filter: str = "All days",
    ) -> pd.DataFrame:
        host_contains = host_contains or ""
        df = run_query_df(
            Q.host_memory_sql(),
            (start_dt, end_dt, host_contains, _like_contains(host_contains)),
        )
        if df.empty:
            return df

        df.columns = [c.strip().upper() for c in df.columns]
        df["TS"] = _to_ts(df["TS"])

        df["ALLOCATION_LIMIT"] = _to_num(df["ALLOCATION_LIMIT"])
        df["INSTANCE_TOTAL_MEMORY_USED_SIZE"] = _to_num(df["INSTANCE_TOTAL_MEMORY_USED_SIZE"])

        df["USED_GB"] = df["INSTANCE_TOTAL_MEMORY_USED_SIZE"] / BYTES_TO_GB
        df["ALLOCATION_LIMIT_GB"] = df["ALLOCATION_LIMIT"] / BYTES_TO_GB
        df["AVAILABLE_GB"] = (df["ALLOCATION_LIMIT"] - df["INSTANCE_TOTAL_MEMORY_USED_SIZE"]) / BYTES_TO_GB

        df = df.dropna(subset=["TS"]).sort_values(["TS", "HOST"]).reset_index(drop=True)
        df = _filter_by_days(df, "TS", day_filter)
        return df[["TS", "HOST", "USED_GB", "AVAILABLE_GB", "ALLOCATION_LIMIT_GB"]]

    @st.cache_data(show_spinner=False)
    def get_statement_stats(
        _self,
        start_dt: datetime,
        end_dt: datetime,
        host_contains: str = "",
        app_user_contains: str = "",
        app_name_contains: str = "",
        day_filter: str = "All days",
    ) -> pd.DataFrame:
        host_contains = host_contains or ""
        app_user_contains = app_user_contains or ""
        app_name_contains = app_name_contains or ""

        df = run_query_df(
            Q.statement_stats_sql(),
            (
                start_dt, end_dt,
                host_contains, _like_contains(host_contains),
                app_user_contains, _like_contains(app_user_contains),
                app_name_contains, _like_contains(app_name_contains),
            ),
        )
        if df.empty:
            return df

        df.columns = [c.strip().upper() for c in df.columns]
        df["LAST_EXECUTION_TIMESTAMP"] = _to_ts(df["LAST_EXECUTION_TIMESTAMP"])
        df["MAX_EXECUTION_MEMORY_SIZE"] = _to_num(df["MAX_EXECUTION_MEMORY_SIZE"])
        df["MAX_MEM_GB"] = df["MAX_EXECUTION_MEMORY_SIZE"] / (1024 ** 3)

        df = df.dropna(subset=["LAST_EXECUTION_TIMESTAMP"]).reset_index(drop=True)
        df = _filter_by_days(df, "LAST_EXECUTION_TIMESTAMP", day_filter)
        return df

    @st.cache_data(show_spinner=False)
    def get_task_logs(
        _self,
        start_dt: datetime,
        end_dt: datetime,
        app_name_contains: str = "",
        only_failed: bool = False,
        only_oom: bool = False,
        day_filter: str = "All days",
    ) -> pd.DataFrame:
        app_name_contains = app_name_contains or ""
        df = run_query_df(
            Q.task_logs_sql(),
            (start_dt, end_dt, app_name_contains, _like_contains(app_name_contains)),
        )
        if df.empty:
            return df

        df.columns = [c.strip().upper() for c in df.columns]
        df["START_TIME"] = _to_ts(df["START_TIME"])
        df["RUN_TIME"] = _to_num(df["RUN_TIME"]).fillna(0)
        df["END_TIME"] = df["START_TIME"] + pd.to_timedelta(df["RUN_TIME"], unit="s")

        for c in ["PEAK_MEMORY", "USED_IN_MEMORY", "USED_IN_DISK", "SPARK_PEAK_MEMORY", "OOM"]:
            if c in df.columns:
                df[c] = _to_num(df[c])

        df["PEAK_MEM_GB"] = df["PEAK_MEMORY"] / 1024.0

        oom_series = df["OOM"] if "OOM" in df.columns else pd.Series([0] * len(df))
        df["OOM_BOOL"] = (
            oom_series.astype(str).str.upper().isin(["1", "TRUE", "YES", "Y"])
            | (pd.to_numeric(oom_series, errors="coerce") == 1)
        )

        if only_failed and "STATUS" in df.columns:
            df = df[df["STATUS"].astype(str).str.upper().eq("FAILED")].copy()

        if only_oom:
            df = df[df["OOM_BOOL"]].copy()

        df = df.dropna(subset=["START_TIME"]).reset_index(drop=True)
        df = _filter_by_days(df, "START_TIME", day_filter)
        return df

    @st.cache_data(show_spinner=False)
    def get_task_drilldown(_self, task_log_id: str) -> Dict[str, Any]:
        msg = run_query_df(Q.task_messages_by_id_sql(), (task_log_id,), fetch_size=2000)
        details = ""
        if not msg.empty:
            msg.columns = [c.strip().upper() for c in msg.columns]
            if "DETAILS" in msg.columns:
                details = "\n---\n".join([str(x) for x in msg["DETAILS"].dropna().tolist() if str(x).strip()])

        st_df = run_query_df(Q.task_statements_by_id_sql(), (task_log_id,), fetch_size=1000)
        statements = ""
        if not st_df.empty:
            st_df.columns = [c.strip().upper() for c in st_df.columns]
            statements = str(st_df.iloc[0].get("STATEMENTS", "") or "")

        return {"TASK_LOG_ID": task_log_id, "DETAILS": details, "STATEMENTS": statements}

    @st.cache_data(show_spinner=False)
    def get_statement_text_by_hash(_self, statement_hash: str) -> str:
        df = run_query_df(Q.statement_text_by_hash_sql(), (statement_hash,), fetch_size=2000)
        if df.empty:
            return ""
        df.columns = [c.strip().upper() for c in df.columns]
        return str(df.iloc[0].get("STATEMENT_STRING", "") or "")

    @st.cache_data(show_spinner=False)
    def get_load_history_host(
        _self,
        start_dt: datetime,
        end_dt: datetime,
        day_filter: str = "All days",
    ) -> pd.DataFrame:
        df = run_query_df(Q.load_history_host_sql(), (start_dt, end_dt), fetch_size=5000)
        if df.empty:
            return df

        df.columns = [c.strip().upper() for c in df.columns]
        df["TIME"] = _to_ts(df["TIME"])
        df["MEMORY_USED"] = _to_num(df["MEMORY_USED"])
        df["MEMORY_ALLOCATION_LIMIT"] = _to_num(df["MEMORY_ALLOCATION_LIMIT"])

        df["MEMORY_USED_GB"] = df["MEMORY_USED"] / BYTES_TO_GB
        df["MEMORY_USED_MB"] = df["MEMORY_USED"] / BYTES_TO_MB
        df["MEMORY_ALLOCATION_LIMIT_GB"] = df["MEMORY_ALLOCATION_LIMIT"] / BYTES_TO_GB
        df["MEMORY_ALLOCATION_LIMIT_MB"] = df["MEMORY_ALLOCATION_LIMIT"] / BYTES_TO_MB

        df = df.dropna(subset=["TIME"]).reset_index(drop=True)
        df = _filter_by_days(df, "TIME", day_filter)
        return df

    @st.cache_data(show_spinner=False)
    def get_load_history_host_cpu(
        _self,
        start_dt: datetime,
        end_dt: datetime,
        day_filter: str = "All days",
    ) -> pd.DataFrame:
        df = run_query_df(Q.load_history_host_cpu_sql(), (start_dt, end_dt), fetch_size=5000)
        if df.empty:
            return df

        df.columns = [c.strip().upper() for c in df.columns]
        df["TIME"] = _to_ts(df["TIME"])
        df["CPU"] = _to_num(df["CPU"])

        df = df.dropna(subset=["TIME"]).reset_index(drop=True)
        df = _filter_by_days(df, "TIME", day_filter)
        return df

    @st.cache_data(show_spinner=False)
    def get_host_service_memory(
        _self,
        start_dt: datetime,
        end_dt: datetime,
        day_filter: str = "All days",
    ) -> pd.DataFrame:
        df = run_query_df(Q.host_service_memory_sql(), (start_dt, end_dt), fetch_size=5000)
        if df.empty:
            return df

        df.columns = [c.strip().upper() for c in df.columns]
        df["SNAPSHOT_ID"] = _to_ts(df["SNAPSHOT_ID"])
        df["SERVICE_NAME"] = df["SERVICE_NAME"].astype(str)

        for c in ["HOST_ALLOCATION_LIMIT", "SERVICE_ALLOCATION_LIMIT", "TOTAL_MEMORY_USED_SIZE"]:
            if c in df.columns:
                df[c] = _to_num(df[c])

        df["TOTAL_MEMORY_USED_GB"] = df["TOTAL_MEMORY_USED_SIZE"] / BYTES_TO_GB
        df["TOTAL_MEMORY_USED_MB"] = df["TOTAL_MEMORY_USED_SIZE"] / BYTES_TO_MB
        df["HOST_ALLOCATION_LIMIT_GB"] = df["HOST_ALLOCATION_LIMIT"] / BYTES_TO_GB
        df["HOST_ALLOCATION_LIMIT_MB"] = df["HOST_ALLOCATION_LIMIT"] / BYTES_TO_MB
        df["SERVICE_ALLOCATION_LIMIT_GB"] = df["SERVICE_ALLOCATION_LIMIT"] / BYTES_TO_GB
        df["SERVICE_ALLOCATION_LIMIT_MB"] = df["SERVICE_ALLOCATION_LIMIT"] / BYTES_TO_MB

        df = df.dropna(subset=["SNAPSHOT_ID"]).reset_index(drop=True)
        df = _filter_by_days(df, "SNAPSHOT_ID", day_filter)
        return df

    # ✅ TASK_LOGS_V_EXT
    @st.cache_data(show_spinner=False)
    def get_task_logs_v_ext(
        _self,
        start_dt: datetime,
        end_dt: datetime,
        day_filter: str = "All days",
    ) -> pd.DataFrame:
        df = run_query_df(Q.task_logs_v_ext_sql(), (start_dt, end_dt), fetch_size=5000)
        if df.empty:
            return df

        df.columns = [c.strip().upper() for c in df.columns]

        for ts_col in ["START_TIME", "END_TIME", "START_DATE"]:
            if ts_col in df.columns:
                df[ts_col] = _to_ts(df[ts_col])

        for num_col in ["PEAK_MEMORY", "PEAK_CPU", "RECORDS", "DURATION", "SUB_STATUS_CODE", "TASK_LOG_ID"]:
            if num_col in df.columns:
                df[num_col] = _to_num(df[num_col])

        if "PEAK_MEMORY" in df.columns:
            df["PEAK_MEMORY_GB"] = df["PEAK_MEMORY"] / 1024.0

        df = df.dropna(subset=["START_TIME"]).reset_index(drop=True)
        df = _filter_by_days(df, "START_TIME", day_filter)
        return df

    # ✅ NEW: TASK_SCHEDULES_V_EXT
    @st.cache_data(show_spinner=False)
    def get_task_schedules_v_ext(_self) -> pd.DataFrame:
        df = run_query_df(Q.task_schedules_v_ext_sql(), (), fetch_size=5000)
        if df.empty:
            return df

        df.columns = [c.strip().upper() for c in df.columns]

        if "CHANGED_AT" in df.columns:
            df["CHANGED_AT"] = _to_ts(df["CHANGED_AT"])

        # Keep as strings (safe for UI)
        for c in ["SPACE_ID", "OBJECT_ID", "APPLICATION_ID", "ACTIVITY", "OWNER", "CRON", "FREQUENCY", "CHANGED_BY", "TZ_NAME"]:
            if c in df.columns:
                df[c] = df[c].astype(str)

        return df


class Charts:
    def host_timeseries(self, df: pd.DataFrame, ts_col: str = "TS", limit_line_gb: float = 0.0) -> go.Figure:
        if df is None or df.empty:
            return go.Figure()

        chart_cols = [c for c in ["USED_GB", "AVAILABLE_GB", "ALLOCATION_LIMIT_GB"] if c in df.columns]
        keep_cols = [ts_col] + (["HOST"] if "HOST" in df.columns else []) + chart_cols

        long_df = (
            df[keep_cols]
            .dropna(subset=[ts_col])
            .melt(
                id_vars=[ts_col] + (["HOST"] if "HOST" in df.columns else []),
                value_vars=chart_cols,
                var_name="METRIC",
                value_name="GB",
            )
            .dropna(subset=["GB"])
        )

        facet_row = "HOST" if ("HOST" in long_df.columns and long_df["HOST"].nunique() > 1) else None

        fig = px.line(
            long_df.sort_values(ts_col),
            x=ts_col,
            y="GB",
            color="METRIC",
            facet_row=facet_row,
            title="OS-level memory (no bucketing)",
            labels={ts_col: "Time", "GB": "GB"},
        )

        if float(limit_line_gb) > 0:
            fig.add_hline(y=float(limit_line_gb), line_dash="dash")

        fig.update_layout(template="plotly_white", height=450 if not facet_row else 250 * long_df["HOST"].nunique())
        return fig

    def load_history_host_timeseries(self, df: pd.DataFrame, unit: str = "GB") -> go.Figure:
        if df is None or df.empty:
            return go.Figure()

        unit = (unit or "GB").upper()
        if unit == "MB":
            used_col = "MEMORY_USED_MB"
            lim_col = "MEMORY_ALLOCATION_LIMIT_MB"
            y_label = "MB"
        else:
            used_col = "MEMORY_USED_GB"
            lim_col = "MEMORY_ALLOCATION_LIMIT_GB"
            y_label = "GB"

        d = df.copy()
        d["TIME"] = pd.to_datetime(d["TIME"], errors="coerce")
        d = d.dropna(subset=["TIME"]).copy()

        long_df = d[["TIME", used_col, lim_col]].melt(
            id_vars=["TIME"],
            value_vars=[used_col, lim_col],
            var_name="METRIC",
            value_name="VALUE",
        ).dropna(subset=["VALUE"])

        long_df["METRIC"] = long_df["METRIC"].replace({
            used_col: "Memory Used",
            lim_col: "Memory Allocation Limit",
        })

        fig = px.line(
            long_df.sort_values("TIME"),
            x="TIME",
            y="VALUE",
            color="METRIC",
            title=f"HOST_LOAD_HISTORY_HOST — Memory Used vs Allocation Limit ({y_label})",
            labels={"TIME": "Time", "VALUE": y_label},
        )
        fig.update_layout(template="plotly_white", height=420)
        return fig

    def vcpu_usage_timeseries(self, df: pd.DataFrame) -> go.Figure:
        if df is None or df.empty:
            return go.Figure()

        d = df.copy()
        d["TIME"] = pd.to_datetime(d["TIME"], errors="coerce")
        d["CPU"] = pd.to_numeric(d["CPU"], errors="coerce")
        d = d.dropna(subset=["TIME", "CPU"]).copy()

        fig = px.line(
            d.sort_values("TIME"),
            x="TIME",
            y="CPU",
            title="vCPU Usage (%) — _SYS_STATISTICS.HOST_LOAD_HISTORY_HOST",
            labels={"TIME": "Time", "CPU": "CPU (%)"},
        )
        fig.update_layout(template="plotly_white", height=420)
        fig.update_yaxes(range=[0, 100])
        return fig

    def host_service_memory_timeseries(
        self,
        df: pd.DataFrame,
        unit: str = "GB",
        measures: Optional[List[str]] = None,
    ) -> go.Figure:
        if df is None or df.empty:
            return go.Figure()

        unit = (unit or "GB").upper()
        measures = measures or ["Total Memory Used"]

        if unit == "MB":
            col_map = {
                "Total Memory Used": "TOTAL_MEMORY_USED_MB",
                "Host Allocation Limit": "HOST_ALLOCATION_LIMIT_MB",
                "Service Allocation Limit": "SERVICE_ALLOCATION_LIMIT_MB",
            }
            y_label = "MB"
        else:
            col_map = {
                "Total Memory Used": "TOTAL_MEMORY_USED_GB",
                "Host Allocation Limit": "HOST_ALLOCATION_LIMIT_GB",
                "Service Allocation Limit": "SERVICE_ALLOCATION_LIMIT_GB",
            }
            y_label = "GB"

        value_cols = [col_map[m] for m in measures if m in col_map and col_map[m] in df.columns]
        if not value_cols:
            return go.Figure()

        d = df.copy()
        d["SNAPSHOT_ID"] = pd.to_datetime(d["SNAPSHOT_ID"], errors="coerce")
        d = d.dropna(subset=["SNAPSHOT_ID"]).copy()

        long_df = d[["SNAPSHOT_ID", "SERVICE_NAME"] + value_cols].melt(
            id_vars=["SNAPSHOT_ID", "SERVICE_NAME"],
            value_vars=value_cols,
            var_name="MEASURE_COL",
            value_name="VALUE",
        ).dropna(subset=["VALUE"])

        inv = {v: k for k, v in col_map.items()}
        long_df["MEASURE"] = long_df["MEASURE_COL"].map(inv).fillna(long_df["MEASURE_COL"])

        fig = px.line(
            long_df.sort_values("SNAPSHOT_ID"),
            x="SNAPSHOT_ID",
            y="VALUE",
            color="SERVICE_NAME",
            facet_row="MEASURE" if long_df["MEASURE"].nunique() > 1 else None,
            title=f"HOST_SERVICE_MEMORY — Service memory over time ({y_label})",
            labels={"SNAPSHOT_ID": "Time", "VALUE": y_label, "SERVICE_NAME": "Service"},
        )
        fig.update_layout(
            template="plotly_white",
            height=350 if long_df["MEASURE"].nunique() == 1 else 260 * long_df["MEASURE"].nunique()
        )
        return fig

    def weekend_daily_lines(
        self,
        df: pd.DataFrame,
        metric_col: str = "USED_GB",
        host: Optional[str] = None,
        ts_col: str = "TS",
    ) -> go.Figure:
        if df is None or df.empty:
            return go.Figure()

        d = df.copy()
        if ts_col not in d.columns or metric_col not in d.columns:
            return go.Figure()

        d[ts_col] = pd.to_datetime(d[ts_col], errors="coerce")
        d = d.dropna(subset=[ts_col]).copy()

        if host and "HOST" in d.columns:
            d = d[d["HOST"].astype(str) == str(host)].copy()
        else:
            if "HOST" in d.columns:
                d = d.groupby(ts_col, as_index=False)[metric_col].sum()

        d = d[d[ts_col].dt.dayofweek.isin([5, 6])].copy()
        if d.empty:
            return go.Figure()

        d["DATE"] = d[ts_col].dt.date.astype(str)
        d["TIME_OF_DAY"] = pd.to_datetime("2000-01-01") + (d[ts_col] - d[ts_col].dt.normalize())
        d = d.sort_values(["DATE", "TIME_OF_DAY"])

        fig = px.line(
            d,
            x="TIME_OF_DAY",
            y=metric_col,
            color="DATE",
            title=f"Weekend daily lines — {metric_col}" + (f" (HOST={host})" if host else " (All hosts sum)"),
            labels={"TIME_OF_DAY": "Time of day", metric_col: "GB", "DATE": "Day"},
        )

        fig.update_xaxes(tickformat="%H:%M")
        fig.update_layout(template="plotly_white", height=450)
        return fig


api = API()
charts = Charts()
