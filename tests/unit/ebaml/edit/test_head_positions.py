"""Tests of the positions of the head of an edit session.

Nagini proves the contracts of ``head_positions``. These tests check the same contracts on samples, so that a mutant
that Nagini would reject also fails the unit suite.
"""

from hypothesis import given
from hypothesis import strategies as st

from ebaml.edit.head_positions import revision_position, stepped_position


@given(st.integers(0, 20).flatmap(lambda count: st.tuples(st.integers(0, count), st.just(count))), st.integers(-3, 3))
def test_a_step_keeps_the_head_inside_the_history_or_finds_no_position(
    head: tuple[int, int],
    step: int,
) -> None:
    position, edit_count = head
    target = stepped_position(position, edit_count, step)
    if 0 <= position + step <= edit_count:
        assert target == position + step
    else:
        assert target is None


def test_an_undo_at_the_original_model_finds_no_position() -> None:
    assert stepped_position(0, 2, -1) is None


def test_a_redo_at_the_last_edit_finds_no_position() -> None:
    assert stepped_position(2, 2, 1) is None


def test_a_step_can_reach_both_ends_of_the_history() -> None:
    assert (stepped_position(1, 2, -1), stepped_position(1, 2, 1)) == (0, 2)


@given(st.lists(st.sampled_from("abc"), max_size=6), st.sampled_from("abcd"))
def test_the_position_of_a_revision_is_one_after_its_first_edit(edit_ids: list[str], revision: str) -> None:
    position = revision_position(revision, edit_ids)
    if revision in edit_ids:
        assert position == edit_ids.index(revision) + 1
    else:
        assert position is None


def test_the_first_of_two_edits_with_one_id_gives_the_position() -> None:
    assert revision_position("b", ["a", "b", "b"]) == 2
