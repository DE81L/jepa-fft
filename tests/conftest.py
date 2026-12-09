"""Generated into this tree by the lab's tools/public_repo.py: do not edit it here.

The tests named below sit in helper modules that other, passing tests import (for a fixture or a function). They
read files only the lab keeps (its configs and its committed research data), so they are skipped here with that
reason instead of failing. Every other test in this tree passes in it.
"""
import pytest

LAB_ONLY = {
    'tests/test_codemem_gen.py::test_a_memory_prompt_is_r3s_with_the_floors_request_as_the_persons_line',
    'tests/test_codemem_gen.py::test_cli_writes_every_arm_from_the_pinned_picks',
    'tests/test_codemem_gen.py::test_gold_shows_the_probes_own_told_entries_in_the_order_said',
    'tests/test_codemem_gen.py::test_memory_shows_the_whole_project_pooled_selects_and_foreign_is_the_partners',
    'tests/test_codemem_gen.py::test_picks_are_pinned_with_their_set_and_refused_for_another',
    'tests/test_codemem_gen.py::test_the_foreign_partner_invents_none_of_the_projects_identifiers',
    'tests/test_codemem_gen.py::test_upd_needs_only_its_correction_shown',
    'tests/test_mind_paste.py::test_the_dev_piles_are_the_lines_arm_s_units_but_for_their_table_rows',
}


def pytest_collection_modifyitems(config, items):
    for item in items:
        if item.nodeid.split("[")[0] in LAB_ONLY:
            item.add_marker(pytest.mark.skip(reason="reads files only the lab keeps"))
