"""csv-update-row action.

Downloads a CSV from DataTorch, patches one row, and saves it back in place
via the `updateStorageFileContent` GraphQL mutation - the same call the
annotator's Editor tab makes, so the file id stays stable and the annotator
sees the change on reload.

Semantics:
  * `row` is the 1-based data row with the header excluded - the SAME
    indexing csv-get-row uses, so "row 3" means one thing across the
    pipeline. Blank lines are preserved verbatim and never counted.
  * `values` keys are header names; a key that isn't in the header is
    appended to it (how a market-board CSV grows contact/status columns on
    first write). With has_header=false, keys are 1-based column indexes.
  * The download happens immediately before the write, so the
    read-modify-write window is milliseconds - but there is no version
    precondition server-side; the last writer still wins.

Rewrite fidelity: rows are re-emitted by csv.writer with minimal quoting and
"\n" line endings; original quoting style and "\r\n" endings are not
preserved byte-for-byte (values are - this matters only for diffs).
"""

import csv
import io
import json
import os
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request

try:
    import certifi

    _SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    _SSL_CONTEXT = None


UPDATE_CONTENT = """
mutation CsvUpdateRow($fileId: ID!, $content: String!) {
  updateStorageFileContent(fileId: $fileId, content: $content)
}
"""


def resolve_credentials():
    """API url/key from the agent's environment, falling back to the
    settings written by `datatorch login`."""
    api_url = os.environ.get("DATATORCH_API_URL")
    api_key = os.environ.get("DATATORCH_API_KEY")

    if not api_url or not api_key:
        try:
            from datatorch.core import user_settings

            api_url = api_url or user_settings.api_url
            api_key = api_key or user_settings.api_key
        except ImportError:
            pass

    if not api_key:
        raise RuntimeError(
            "No DataTorch API key: set DATATORCH_API_KEY in the agent's "
            "environment or run `datatorch login` on the agent machine."
        )

    api_url = (api_url or "https://datatorch.io").strip().rstrip("/")
    for suffix in ("/graphql", "/api"):
        if api_url.endswith(suffix):
            api_url = api_url[: -len(suffix)]
    return f"{api_url}/api", api_key


def download_csv(api_url: str, api_key: str, file_id: str, filename: str) -> str:
    name = urllib.parse.quote(filename or "")
    query = urllib.parse.urlencode({"download": "true", "stream": "true"})
    url = f"{api_url}/file/v1/{urllib.parse.quote(file_id)}/{name}?{query}"

    request = urllib.request.Request(url, headers={"datatorch-api-key": api_key})
    try:
        with urllib.request.urlopen(request, context=_SSL_CONTEXT) as response:
            return response.read().decode("utf-8-sig")
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Downloading file {file_id} failed ({error.code}): {detail}")
    except urllib.error.URLError as error:
        raise RuntimeError(f"Downloading file {file_id} failed: {error.reason}")


def save_content(api_url: str, api_key: str, file_id: str, content: str):
    body = json.dumps(
        {"query": UPDATE_CONTENT, "variables": {"fileId": file_id, "content": content}}
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{api_url}/graphql",
        data=body,
        method="POST",
        headers={
            "content-type": "application/json",
            "datatorch-api-key": api_key,
        },
    )
    try:
        with urllib.request.urlopen(request, context=_SSL_CONTEXT) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Saving file {file_id} failed ({error.code}): {detail}")
    except urllib.error.URLError as error:
        raise RuntimeError(f"Saving file {file_id} failed: {error.reason}")

    if payload.get("errors"):
        message = payload["errors"][0].get("message", "unknown GraphQL error")
        raise RuntimeError(f"Saving file {file_id} failed: {message}")


def coerce_cell(value) -> str:
    """Render a values entry as a CSV cell: JSON-style booleans/null, plain
    numbers, everything else str()."""
    if value is None:
        return ""
    if value is True:
        return "true"
    if value is False:
        return "false"
    return str(value)


def main():
    inputs = json.loads(sys.argv[-1]) if len(sys.argv) > 1 else {}

    file_id = inputs.get("file_id")
    if not file_id:
        print("Input 'file_id' is required.", file=sys.stderr)
        sys.exit(1)

    try:
        row_number = int(inputs.get("row"))
    except (TypeError, ValueError):
        print("Input 'row' must be an integer.", file=sys.stderr)
        sys.exit(1)
    if row_number < 1:
        print("Input 'row' is 1-based; it must be >= 1.", file=sys.stderr)
        sys.exit(1)

    raw_values = inputs.get("values")
    if isinstance(raw_values, str):
        try:
            values = json.loads(raw_values)
        except json.JSONDecodeError as error:
            print(f"Input 'values' is not valid JSON: {error}", file=sys.stderr)
            sys.exit(1)
    else:
        values = raw_values
    if not isinstance(values, dict) or not values:
        print(
            "Input 'values' must be a non-empty JSON object of column -> value.",
            file=sys.stderr,
        )
        sys.exit(1)

    has_header = inputs.get("has_header", True) is not False
    delimiter = inputs.get("delimiter") or ","

    try:
        api_url, api_key = resolve_credentials()
        text = download_csv(api_url, api_key, file_id, inputs.get("filename") or "")
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)

    # Keep EVERY parsed row (blank lines included) - unlike csv-get-row we
    # rewrite the whole file, so nothing may be dropped. Row indexing still
    # counts non-empty rows only, to stay consistent with csv-get-row.
    all_rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    content_idx = [i for i, r in enumerate(all_rows) if r]
    if not content_idx:
        print(f"File {file_id} contains no CSV rows.", file=sys.stderr)
        sys.exit(1)

    header = all_rows[content_idx[0]] if has_header else None
    data_idx = content_idx[1:] if has_header else content_idx

    if row_number > len(data_idx):
        kind = "data rows" if has_header else "rows"
        print(
            f"Row {row_number} is out of range: the file has {len(data_idx)} {kind}.",
            file=sys.stderr,
        )
        sys.exit(1)
    target = all_rows[data_idx[row_number - 1]]

    added_columns = []
    for key, value in values.items():
        if header is not None:
            if key in header:
                col = header.index(key)
            else:
                header.append(key)
                added_columns.append(key)
                col = len(header) - 1
        else:
            try:
                col = int(key) - 1
            except ValueError:
                print(
                    f"With has_header false, 'values' keys must be 1-based "
                    f"column indexes; got '{key}'.",
                    file=sys.stderr,
                )
                sys.exit(1)
            if col < 0:
                print(f"Column index must be >= 1; got '{key}'.", file=sys.stderr)
                sys.exit(1)
        while len(target) <= col:
            target.append("")
        target[col] = coerce_cell(value)

    out = io.StringIO()
    writer = csv.writer(out, delimiter=delimiter, lineterminator="\n")
    writer.writerows(all_rows)

    try:
        save_content(api_url, api_key, file_id, out.getvalue())
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)

    if header is not None:
        width = max(len(header), len(target))
        keys = header + [f"column_{i + 1}" for i in range(len(header), width)]
        padded = target + [""] * (width - len(target))
        row_out = dict(zip(keys, padded))
        columns = len(header)
    else:
        row_out = target
        columns = len(target)

    print(f"::row::{json.dumps(row_out)}")
    print(f"::added_columns::{json.dumps(added_columns)}")
    print(f"::columns::{json.dumps(columns)}")


if __name__ == "__main__":
    main()
