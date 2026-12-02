"""Unit tests for unified diff parsing and PR diff filtering (CG-101, CG-102)."""

from __future__ import annotations

from codeguard.github.diff import parse_unified_diff
from codeguard.github.filter import filter_pr_diff

SAMPLE_DIFF = """\
diff --git a/src/app.py b/src/app.py
index 1111111..2222222 100644
--- a/src/app.py
+++ b/src/app.py
@@ -10,4 +10,5 @@ def greet(name: str) -> str:
     prefix = "Hello"
-    return f"{prefix}, {name}"
+    cleaned = name.strip()
+    return f"{prefix}, {cleaned}!"
 
diff --git a/src/new_module.py b/src/new_module.py
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/src/new_module.py
@@ -0,0 +1,2 @@
+def add(a: int, b: int) -> int:
+    return a + b
diff --git a/old_name.py b/new_name.py
similarity index 90%
rename from old_name.py
rename to new_name.py
diff --git a/assets/logo.png b/assets/logo.png
Binary files a/assets/logo.png and b/assets/logo.png differ
"""


def test_parse_unified_diff_line_mapping() -> None:
    parsed = parse_unified_diff(SAMPLE_DIFF)
    assert len(parsed.files) == 4

    app_file = parsed.files[0]
    assert app_file.path == "src/app.py"
    assert app_file.status == "modified"
    assert app_file.additions == 2
    assert app_file.deletions == 1
    assert app_file.changed_new_lines() == {11, 12}
    assert 10 in app_file.visible_new_lines()

    del_line = app_file.hunks[0].lines[1]
    assert del_line.kind == "del"
    assert del_line.old_line == 11
    assert del_line.new_line is None

    added_file = parsed.files[1]
    assert added_file.status == "added"
    assert added_file.old_path is None
    assert added_file.new_path == "src/new_module.py"
    assert added_file.changed_new_lines() == {1, 2}

    renamed_file = parsed.files[2]
    assert renamed_file.status == "renamed"
    assert renamed_file.old_path == "old_name.py"
    assert renamed_file.new_path == "new_name.py"

    binary_file = parsed.files[3]
    assert binary_file.is_binary is True


def _build_synthetic_file_diff(path: str, added_lines: int) -> str:
    body = "\n".join(f"+line_{i} = {i}" for i in range(added_lines))
    return (
        f"diff --git a/{path} b/{path}\n"
        f"new file mode 100644\n"
        f"--- /dev/null\n"
        f"+++ b/{path}\n"
        f"@@ -0,0 +1,{added_lines} @@\n"
        f"{body}\n"
    )


def test_filter_excludes_generated_and_lockfiles() -> None:
    diff_text = (
        _build_synthetic_file_diff("src/service.py", 10)
        + _build_synthetic_file_diff("package-lock.json", 1500)
        + _build_synthetic_file_diff("web/yarn.lock", 300)
        + _build_synthetic_file_diff("dist/app.js", 400)
        + _build_synthetic_file_diff("Service/bin/Release/net8.0/app.cs", 50)
        + _build_synthetic_file_diff("Service/obj/Debug/generated.cs", 50)
        + _build_synthetic_file_diff("assets/vendor.min.js", 100)
    )
    parsed = parse_unified_diff(diff_text)
    filtered = filter_pr_diff(parsed, max_lines_for_inline=1000)

    assert [f.path for f in filtered.files] == ["src/service.py"]
    assert len(filtered.excluded_files) == 6
    assert filtered.total_changed_lines == 10
    assert filtered.review_mode == "full"


def test_filter_switches_to_summary_mode_above_1000_lines() -> None:
    diff_text = _build_synthetic_file_diff("src/big_refactor.py", 1001)
    parsed = parse_unified_diff(diff_text)
    filtered = filter_pr_diff(parsed, max_lines_for_inline=1000)

    assert filtered.total_changed_lines == 1001
    assert filtered.review_mode == "summary_only"
    assert filtered.mode_reason is not None
