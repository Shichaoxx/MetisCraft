"""固定代码统计口径。Pin the source-counting rules."""

from scripts.measure_source import effective_lines


def test_source_lines_keep_literals_and_code_beside_docstrings():
    assert effective_lines('"""一\n二"""\n# blank\n\n') == 0
    assert effective_lines('def f():\n    "文档" "附注"; return "value"\n') == 2
    assert effective_lines('class A:\n    """类"""\n    data = """first\nsecond""" # ok') == 3
    assert effective_lines("value = (\n    123, # label\n    # note\n)") == 3
