# Databricks notebook source
# MAGIC %md
# MAGIC # SQL Code Review Agent (Review-Only)
# MAGIC
# MAGIC A simple, callable agent that:
# MAGIC 1. Reads a SQL notebook from your Databricks workspace
# MAGIC 2. Sends it to an LLM (Foundation Model API) along with your code-review rules
# MAGIC 3. Returns a structured list of issues, each with a line number, severity, and suggested fix
# MAGIC
# MAGIC **Usage:** run all cells, then call `review_sql_notebook("/Workspace/path/to/notebook")`.

# COMMAND ----------

# MAGIC %md ## 1. Install dependencies

# COMMAND ----------

# MAGIC %pip install databricks-sdk databricks-langchain mlflow --quiet
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md ## 2. Imports & configuration

# COMMAND ----------

import json
import base64
import mlflow
from databricks.sdk import WorkspaceClient
from databricks.sdk.service import workspace as ws_service
from databricks_langchain import ChatDatabricks

# ---------------------------------------------------------------------------
# LLM endpoint — change to any Foundation Model API endpoint enabled in your
# workspace (Serving -> Foundation Model APIs)
# ---------------------------------------------------------------------------
LLM_ENDPOINT = "databricks-meta-llama-3-3-70b-instruct"

# ---------------------------------------------------------------------------
# Default SQL code-review rules. Pass your own `rules` string to
# review_sql_notebook() to override these.
# ---------------------------------------------------------------------------
DEFAULT_REVIEW_RULES = """
1. Every SELECT statement must have an explicit column list — no SELECT *.
2. All tables must be aliased when joining more than one table.
3. Avoid implicit type casts; use explicit CAST() or :: syntax.
4. WHERE clauses must not use functions on indexed columns (e.g. YEAR(date_col) — use range predicates instead).
5. CTEs are preferred over nested sub-queries for readability.
6. All JOINs must specify join type explicitly (INNER, LEFT, RIGHT, FULL).
7. GROUP BY must reference column names or positions, not expressions.
8. Use COALESCE instead of ISNULL or NVL for null-handling.
9. Avoid DISTINCT as a band-aid for duplicates — fix the root join logic.
10. All date literals must be written as ISO-8601 strings: 'YYYY-MM-DD'.
11. Large result sets must include a LIMIT clause or be written into a table.
12. Comments must be present above complex business-logic blocks.
13. Avoid correlated sub-queries in SELECT or WHERE — prefer window functions or JOINs.
14. Use schema-qualified table names: <catalog>.<schema>.<table>.
15. Temporary tables or CTEs must have descriptive names (no t1, t2, tmp, etc.).
"""

# COMMAND ----------

# MAGIC %md ## 3. Helper functions

# COMMAND ----------

def _get_ws_client() -> WorkspaceClient:
    """Build a WorkspaceClient using the current notebook's auth context."""
    url = (
        dbutils.notebook.entry_point.getDbutils()
        .notebook()
        .getContext()
        .apiUrl()
        .getOrElse(None)
    )
    token = (
        dbutils.notebook.entry_point.getDbutils()
        .notebook()
        .getContext()
        .apiToken()
        .getOrElse(None)
    )
    return WorkspaceClient(host=url, token=token)


def read_notebook_from_workspace(notebook_path: str) -> str:
    """Export a notebook's SOURCE content (raw text) from the workspace."""
    w = _get_ws_client()
    resp = w.workspace.export(notebook_path, format=ws_service.ExportFormat.SOURCE)
    return base64.b64decode(resp.content).decode("utf-8")


def _number_lines(source: str) -> str:
    """Prepend 1-based line numbers to each line of source code."""
    lines = source.splitlines()
    width = len(str(len(lines)))
    return "\n".join(f"{str(i + 1).rjust(width)} | {line}" for i, line in enumerate(lines))


# COMMAND ----------

# MAGIC %md ## 4. Review prompt

# COMMAND ----------

REVIEW_SYSTEM_PROMPT = """\
You are an expert SQL code reviewer working inside a Databricks environment.
Your job is to review SQL notebooks for quality, correctness, performance, and
adherence to the rules supplied by the user.

When reviewing code you MUST:
- Identify every rule violation, anti-pattern, or bug.
- Report each issue with the EXACT line number(s) from the numbered source provided.
- Group issues by severity: CRITICAL, WARNING, INFO.
- For each issue provide:
    • Line number(s)
    • Violated rule (quote the rule text)
    • Brief explanation of the problem
    • A suggested fix (inline SQL snippet or description)

Output STRICT JSON only, in exactly this shape, with no markdown fences and no
extra commentary before or after:

{
  "summary": "<one sentence overall summary>",
  "total_issues": <int>,
  "issues": [
    {
      "id": 1,
      "severity": "CRITICAL|WARNING|INFO",
      "line_numbers": [<int>, ...],
      "rule": "<rule text>",
      "description": "<explanation of the problem>",
      "suggested_fix": "<SQL snippet or description of the fix>"
    }
  ]
}

If there are no issues, return "total_issues": 0 and "issues": [].
"""

# COMMAND ----------

# MAGIC %md ## 5. Core function — `review_sql_notebook`

# COMMAND ----------

def review_sql_notebook(
    notebook_path: str,
    rules: str = DEFAULT_REVIEW_RULES,
    llm_endpoint: str = LLM_ENDPOINT,
    verbose: bool = True,
) -> dict:
    """
    Review a SQL notebook stored in the Databricks workspace.

    Parameters
    ----------
    notebook_path : str
        Absolute workspace path, e.g. "/Workspace/Users/you@co.com/my_sql_notebook"
    rules : str
        Free-text list of code-review rules. Defaults to DEFAULT_REVIEW_RULES.
    llm_endpoint : str
        Foundation Model API (or AI Gateway) endpoint name.
    verbose : bool
        If True, prints a human-readable summary of the issues found.

    Returns
    -------
    dict with keys:
        - "notebook_path": the input path
        - "raw_source": original notebook source (no line numbers)
        - "numbered_source": source with line numbers prefixed
        - "review": parsed JSON review result
            {
              "summary": str,
              "total_issues": int,
              "issues": [ {id, severity, line_numbers, rule, description, suggested_fix}, ... ]
            }
    """
    raw_source = read_notebook_from_workspace(notebook_path)
    numbered_source = _number_lines(raw_source)

    llm = ChatDatabricks(endpoint=llm_endpoint, temperature=0.0)

    user_message = (
        f"=== REVIEW RULES ===\n{rules}\n\n"
        f"=== NOTEBOOK SOURCE (with line numbers) ===\n{numbered_source}"
    )

    with mlflow.start_span(name="sql_review") as span:
        span.set_inputs({"notebook_path": notebook_path, "rules": rules})
        response = llm.invoke(
            [
                {"role": "system", "content": REVIEW_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ]
        )
        raw_json = response.content.strip()
        span.set_outputs({"raw_response": raw_json})

    # Be tolerant of accidental markdown fences from the LLM
    if raw_json.startswith("```"):
        raw_json = raw_json.strip("`")
        if raw_json.lower().startswith("json"):
            raw_json = raw_json[4:].strip()

    review = json.loads(raw_json)

    result = {
        "notebook_path": notebook_path,
        "raw_source": raw_source,
        "numbered_source": numbered_source,
        "review": review,
    }

    if verbose:
        _print_review(result)

    return result


def _print_review(result: dict) -> None:
    """Print a readable summary of the review result to notebook output."""
    review = result["review"]
    sev_emoji = {"CRITICAL": "🔴", "WARNING": "🟡", "INFO": "🔵"}

    print(f"Notebook: {result['notebook_path']}")
    print(f"Summary : {review.get('summary', '')}")
    print(f"Total issues: {review.get('total_issues', 0)}")
    print("-" * 70)

    issues = review.get("issues", [])
    order = {"CRITICAL": 0, "WARNING": 1, "INFO": 2}
    for issue in sorted(issues, key=lambda x: (order.get(x["severity"], 9), x["id"])):
        emoji = sev_emoji.get(issue["severity"], "")
        lines = ", ".join(str(l) for l in issue.get("line_numbers", []))
        print(f"[{issue['id']}] {emoji} {issue['severity']}  (line {lines})")
        print(f"    Rule       : {issue['rule']}")
        print(f"    Problem    : {issue['description']}")
        print(f"    Suggested  : {issue['suggested_fix']}")
        print()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Try it out
# MAGIC
# MAGIC Replace the path below with a real SQL notebook in your workspace and run this cell.

# COMMAND ----------

# result = review_sql_notebook("/Workspace/Users/you@company.com/your_sql_notebook")

# Access the structured data programmatically, e.g.:
# for issue in result["review"]["issues"]:
#     print(issue["id"], issue["severity"], issue["line_numbers"], issue["rule"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. (Optional) Use your own rules
# MAGIC
# MAGIC ```python
# MAGIC my_rules = """
# MAGIC 1. No SELECT * — list columns explicitly.
# MAGIC 2. All CTEs must have descriptive names.
# MAGIC 3. Every table reference must be schema-qualified (catalog.schema.table).
# MAGIC """
# MAGIC
# MAGIC result = review_sql_notebook(
# MAGIC     "/Workspace/Users/you@company.com/your_sql_notebook",
# MAGIC     rules=my_rules,
# MAGIC )
# MAGIC ```
