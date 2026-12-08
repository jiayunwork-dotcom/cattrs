"""Tests for the explicit multi-tag table mode of ``configure_tagged_union``.

The mode is configured with ``tags={member: (alias, ...)}`` instead of a tag
generator.  It supports several accepted aliases per member (only the first
one is written), whole-table replacement, tag ownership pinned at the first
successful configuration, thread-safe swaps and converter copies with
independent state.

The ``A`` and ``B`` attrs classes are the shared tagged-union fixtures from
``test_tagged_unions.py`` (also reused by ``test_tagged_unions_695.py``).
"""

import threading
from copy import deepcopy
from typing import Union

import pytest
from attrs import define

from cattrs import Converter
from cattrs.errors import ClassValidationError
from cattrs.strategies import configure_tagged_union

from .test_tagged_unions import A, B

U = Union[A, B]

TAGS = {A: ("a2", "a1"), B: ("b",)}


@define
class C:
    c: int


@define
class D:
    d: int = 0


@define
class Outer:
    u: U


# ---------------------------------------------------------------------------
# Basic read/write behaviour and the headline swap example
# ---------------------------------------------------------------------------


def test_tags_example_read_write_and_swap() -> None:
    """The spec example: aliases on read, first tuple item on write, swap."""
    c = Converter()
    configure_tagged_union(U, c, tags=TAGS)

    # Writing uses only the first tag of each member's tuple.
    assert c.unstructure(A(1), unstructure_as=U) == {"a": 1, "_type": "a2"}
    assert c.unstructure(B("x"), unstructure_as=U) == {"a": "x", "_type": "b"}

    # Every alias is recognised when structuring.
    assert c.structure({"_type": "a1", "a": 1}, U) == A(1)
    assert c.structure({"_type": "a2", "a": 1}, U) == A(1)
    assert c.structure({"_type": "b", "a": "y"}, U) == B("y")

    # Reconfiguring replaces the whole table.  Reordering the tuples changes
    # the canonical written tag; dropped aliases are retired.
    configure_tagged_union(U, c, tags={A: ("a1", "a2"), B: ("b2", "b")})
    assert c.unstructure(A(1), unstructure_as=U) == {"a": 1, "_type": "a1"}
    assert c.unstructure(B("y"), unstructure_as=U) == {"a": "y", "_type": "b2"}
    assert c.structure({"_type": "a2", "a": 1}, U) == A(1)
    assert c.structure({"_type": "b", "a": "z"}, U) == B("z")

    configure_tagged_union(U, c, tags={A: ("a2",), B: ("b",)})
    assert c.unstructure(A(1), unstructure_as=U)["_type"] == "a2"
    with pytest.raises(ValueError, match="unknown"):
        c.structure({"_type": "a1", "a": 1}, U)


def test_tags_work_with_repo_converter_fixture(converter) -> None:
    """The shared ``converter`` fixture (Base/Converter x validation modes)."""
    configure_tagged_union(U, converter, tags=TAGS)

    assert converter.structure({"_type": "a1", "a": 1}, U) == A(1)
    assert converter.structure({"_type": "a2", "a": 1}, U) == A(1)
    assert converter.unstructure(A(1), unstructure_as=U) == {"a": 1, "_type": "a2"}
    assert converter.unstructure(B("x"), unstructure_as=U) == {"a": "x", "_type": "b"}


def test_structure_passes_payload_without_type_to_member_hook() -> None:
    """The member hook receives the data with ``_type`` removed."""
    c = Converter()
    seen: list[dict] = []

    def structure_a(data: dict, cl: type) -> A:
        seen.append(dict(data))
        return A(a=data["a"])

    c.register_structure_hook(A, structure_a)
    configure_tagged_union(U, c, tags=TAGS)

    raw = {"_type": "a1", "a": 1}
    assert c.structure(raw, U) == A(1)
    assert seen == [{"a": 1}]
    # The caller's mapping is left untouched.
    assert raw == {"_type": "a1", "a": 1}


def test_unstructure_always_writes_primary_tag() -> None:
    """The written ``_type`` is the first tuple item, even if the member
    hook itself emits a ``_type`` key."""
    c = Converter()
    c.register_unstructure_hook(
        A, lambda obj: {"a": obj.a, "_type": "stale-member-field"}
    )
    configure_tagged_union(U, c, tags=TAGS)

    assert c.unstructure(A(1), unstructure_as=U) == {"a": 1, "_type": "a2"}


@pytest.mark.parametrize(
    "data",
    [
        None,
        42,
        "not-a-dict",
        [1, 2],
        (1, 2),
        {},
        {"a": 1},
        {"_type": None},
        {"_type": 1},
        {"_type": ["a1"]},
        {"_type": {"nested": "tag"}},
        {"_type": "not-in-table"},
    ],
)
def test_structure_invalid_read_payload_raises_value_error(data) -> None:
    c = Converter()
    configure_tagged_union(U, c, tags=TAGS)

    with pytest.raises(ValueError):
        c.structure(data, U)


def test_unstructure_unknown_actual_type_raises_value_error() -> None:
    c = Converter()
    configure_tagged_union(U, c, tags=TAGS)

    with pytest.raises(ValueError, match="union members"):
        c.unstructure(D(), unstructure_as=U)


def test_forbid_extra_keys_converter_works() -> None:
    """The tag is stripped before the member hook runs, so forbid_extra_keys
    does not reject it."""
    c = Converter(forbid_extra_keys=True)
    configure_tagged_union(U, c, tags=TAGS)

    data = c.unstructure(A(1), unstructure_as=U)
    assert data == {"a": 1, "_type": "a2"}
    assert c.structure(data, U) == A(1)


# ---------------------------------------------------------------------------
# Table validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_tags",
    [
        {A: ("a1",), B: ("b",), C: ("c",)},  # key not part of U
        {A: ("a1",)},  # missing member B
        {A: ("a1",), B: ()},  # empty tuple
        {A: (), B: ("b",)},  # empty tuple for A
        {A: ["a1"], B: ("b",)},  # list instead of tuple
    ],
)
def test_invalid_tag_tables_raise_value_error(bad_tags) -> None:
    c = Converter()
    with pytest.raises(ValueError):
        configure_tagged_union(U, c, tags=bad_tags)


def test_invalid_tag_value_rules_raise_value_error() -> None:
    c = Converter()
    bad_tables = [
        {A: ("",), B: ("b",)},  # empty string
        {A: (1,), B: ("b",)},  # non-string tag
        {A: ("a", "a"), B: ("b",)},  # duplicate within one tuple
        {A: ("x",), B: ("x",)},  # duplicate across members
        {A: ("a", None), B: ("b",)},
    ]
    for bad_tags in bad_tables:
        with pytest.raises(ValueError):
            configure_tagged_union(U, c, tags=bad_tags)
        # A failed first configuration must not leave a usable table behind.
        assert U not in c._tagged_union_tables

    # The converter is still usable with a valid table afterwards.
    configure_tagged_union(U, c, tags=TAGS)
    assert c.structure({"_type": "a1", "a": 1}, U) == A(1)


@pytest.mark.parametrize("bad_tags", [[(A, ("a",)), (B, ("b",))], "tags", 42])
def test_tags_must_be_a_mapping(bad_tags) -> None:
    c = Converter()
    with pytest.raises(ValueError):
        configure_tagged_union(U, c, tags=bad_tags)


def test_tags_are_case_sensitive() -> None:
    c = Converter()
    configure_tagged_union(U, c, tags={A: ("A",), B: ("a",)})

    # "A" and "a" are distinct tags belonging to different members.
    assert c.structure({"_type": "A", "a": 1}, U) == A(1)
    assert c.structure({"_type": "a", "a": "x"}, U) == B("x")
    assert c.unstructure(A(1), unstructure_as=U) == {"a": 1, "_type": "A"}
    assert c.unstructure(B("x"), unstructure_as=U) == {"a": "x", "_type": "a"}

    # Exact case-sensitive duplicates are still forbidden on a fresh table.
    with pytest.raises(ValueError, match="duplicate"):
        configure_tagged_union(U, Converter(), tags={A: ("a",), B: ("a",)})


# ---------------------------------------------------------------------------
# Reconfiguration and tag ownership
# ---------------------------------------------------------------------------


def test_reconfigure_replaces_whole_table() -> None:
    c = Converter()
    configure_tagged_union(U, c, tags={A: ("a1", "a2"), B: ("b",)})

    configure_tagged_union(U, c, tags={A: ("a2",), B: ("b2",)})

    assert c.unstructure(A(1), unstructure_as=U)["_type"] == "a2"
    assert c.unstructure(B("x"), unstructure_as=U)["_type"] == "b2"
    assert c.structure({"_type": "a2", "a": 1}, U) == A(1)
    assert c.structure({"_type": "b2", "a": "y"}, U) == B("y")
    for retired in ("a1", "b"):
        with pytest.raises(ValueError, match="unknown"):
            c.structure({"_type": retired, "a": 1}, U)


def test_tag_ownership_is_pinned_at_first_success() -> None:
    c = Converter()
    configure_tagged_union(U, c, tags={A: ("a",), B: ("b",)})

    # "a" is retired by the second configuration.
    configure_tagged_union(U, c, tags={A: ("a2",), B: ("b",)})
    with pytest.raises(ValueError, match="unknown"):
        c.structure({"_type": "a", "a": 1}, U)

    # A retired tag can be restored, but only to its original member.
    configure_tagged_union(U, c, tags={A: ("a2", "a"), B: ("b",)})
    assert c.structure({"_type": "a", "a": 1}, U) == A(1)

    with pytest.raises(ValueError, match="belongs to"):
        configure_tagged_union(U, c, tags={A: ("a2",), B: ("b", "a")})

    # The rejected reconfiguration changed neither the table nor ownership.
    assert c.structure({"_type": "a", "a": 1}, U) == A(1)
    assert c.structure({"_type": "a2", "a": 1}, U) == A(1)
    assert c.structure({"_type": "b", "a": "x"}, U) == B("x")

    # Restoring "a" to A again is still accepted.
    configure_tagged_union(U, c, tags={A: ("a", "a2"), B: ("b",)})
    assert c.unstructure(A(1), unstructure_as=U)["_type"] == "a"


def test_failed_reconfiguration_keeps_table_and_ownership() -> None:
    c = Converter()
    configure_tagged_union(U, c, tags={A: ("a1", "a2"), B: ("b1", "b2")})

    # Invalid shape.
    with pytest.raises(ValueError):
        configure_tagged_union(U, c, tags={A: ("a1", "a2"), B: ()})

    # Ownership change.
    with pytest.raises(ValueError):
        configure_tagged_union(U, c, tags={A: ("a1",), B: ("b1", "a2")})

    # The last successful table is still fully in effect.
    assert c.unstructure(A(1), unstructure_as=U)["_type"] == "a1"
    assert c.unstructure(B("x"), unstructure_as=U)["_type"] == "b1"
    assert c.structure({"_type": "a2", "a": 1}, U) == A(1)
    assert c.structure({"_type": "b2", "a": "y"}, U) == B("y")


def test_tags_union_cannot_be_reconfigured_without_tags() -> None:
    c = Converter()
    configure_tagged_union(U, c, tags=TAGS)

    with pytest.raises(ValueError, match="tags="):
        configure_tagged_union(U, c)
    with pytest.raises(ValueError):
        configure_tagged_union(U, c, tag_name="t")
    with pytest.raises(ValueError):
        configure_tagged_union(U, c, tag_generator=lambda cl: cl.__name__)

    # The rejected calls did not replace the tags table or its hooks.
    assert c.structure({"_type": "a1", "a": 1}, U) == A(1)
    assert c.unstructure(B("x"), unstructure_as=U) == {"a": "x", "_type": "b"}


def test_legacy_mode_without_tags_keeps_working() -> None:
    c = Converter()
    configure_tagged_union(U, c)

    assert c.unstructure(A(1), unstructure_as=U) == {"_type": "A", "a": 1}
    assert c.unstructure(B("1"), unstructure_as=U) == {"_type": "B", "a": "1"}
    assert c.structure({"_type": "A", "a": 1}, U) == A(1)
    assert c.structure({"_type": "B", "a": 1}, U) == B("1")

    # Legacy configurations can still be replaced by another legacy config.
    configure_tagged_union(
        U, c, tag_name="t", tag_generator=lambda cl: cl.__name__.lower()
    )
    assert c.unstructure(A(1), unstructure_as=U) == {"t": "a", "a": 1}
    assert c.unstructure(B("x"), unstructure_as=U) == {"t": "b", "a": "x"}
    assert c.structure({"t": "a", "a": 3}, U) == A(3)
    assert c.structure({"t": "b", "a": "z"}, U) == B("z")


# ---------------------------------------------------------------------------
# Converter copies
# ---------------------------------------------------------------------------


def test_copy_with_repo_converter_fixture(converter) -> None:
    """Copy inheritance works for both BaseConverter and Converter fixtures."""
    configure_tagged_union(U, converter, tags=TAGS)
    cp = converter.copy()

    assert cp.structure({"_type": "a1", "a": 1}, U) == A(1)
    assert cp.unstructure(B("x"), unstructure_as=U) == {"a": "x", "_type": "b"}

    # The copy's table is independent: swapping it does not touch the original.
    configure_tagged_union(U, cp, tags={A: ("a2",), B: ("b",)})
    assert cp.unstructure(A(1), unstructure_as=U)["_type"] == "a2"
    assert converter.unstructure(A(1), unstructure_as=U)["_type"] == "a2"
    configure_tagged_union(U, converter, tags={A: ("a1",), B: ("b",)})
    assert converter.unstructure(A(1), unstructure_as=U)["_type"] == "a1"
    assert cp.unstructure(A(1), unstructure_as=U)["_type"] == "a2"


def test_copy_inherits_effective_table_and_ownership() -> None:
    c = Converter()
    configure_tagged_union(U, c, tags={A: ("a1", "a2"), B: ("b1", "b2")})
    # Retire a1 and b2 before copying; ownership must travel with the copy.
    configure_tagged_union(U, c, tags={A: ("a2",), B: ("b1",)})

    cp = c.copy()

    assert cp.unstructure(A(1), unstructure_as=U) == {"a": 1, "_type": "a2"}
    assert cp.unstructure(B("x"), unstructure_as=U) == {"a": "x", "_type": "b1"}
    assert cp.structure({"_type": "a2", "a": 1}, U) == A(1)

    # Retired-tag ownership is inherited: restoring a1 to A is fine on the copy.
    configure_tagged_union(U, cp, tags={A: ("a2", "a1"), B: ("b1",)})
    assert cp.structure({"_type": "a1", "a": 1}, U) == A(1)

    # Moving an inherited retired tag (b2) to another member is rejected.
    with pytest.raises(ValueError, match="b2"):
        configure_tagged_union(U, cp, tags={A: ("a2", "b2"), B: ("b1", "a1")})
    # The failed copy configuration left its table intact.
    assert cp.structure({"_type": "a1", "a": 1}, U) == A(1)
    assert cp.structure({"_type": "b1", "a": "x"}, U) == B("x")


def test_copy_updates_are_independent() -> None:
    c = Converter()
    configure_tagged_union(U, c, tags=TAGS)
    cp = c.copy()

    # Update only the original: introduce a fresh tag owned by A there.
    configure_tagged_union(U, c, tags={A: ("a2", "new-c"), B: ("b",)})
    assert c.structure({"_type": "new-c", "a": 1}, U) == A(1)
    assert c.unstructure(A(1), unstructure_as=U)["_type"] == "a2"

    # The copy still has the old effective table.
    assert cp.structure({"_type": "a1", "a": 2}, U) == A(2)
    with pytest.raises(ValueError, match="unknown"):
        cp.structure({"_type": "new-c", "a": 1}, U)

    # The copy tracks ownership independently: it may assign its own new tag
    # "new-c" to B without consulting the original converter.
    configure_tagged_union(U, cp, tags={A: ("a2", "a1"), B: ("b", "new-c")})
    assert cp.structure({"_type": "new-c", "a": "z"}, U) == B("z")
    assert cp.unstructure(B("z"), unstructure_as=U)["_type"] == "b"

    # The original is unaffected by the copy's reconfiguration.
    assert c.structure({"_type": "new-c", "a": 1}, U) == A(1)
    assert c.structure({"_type": "a2", "a": 1}, U) == A(1)
    with pytest.raises(ValueError, match="unknown"):
        c.structure({"_type": "a1", "a": 1}, U)


def test_deepcopy_inherits_table() -> None:
    c = Converter()
    configure_tagged_union(U, c, tags=TAGS)

    cp = deepcopy(c)
    assert cp.structure({"_type": "a1", "a": 1}, U) == A(1)

    configure_tagged_union(U, cp, tags={A: ("zz",), B: ("b",)})
    assert cp.unstructure(A(1), unstructure_as=U)["_type"] == "zz"
    assert c.unstructure(A(1), unstructure_as=U)["_type"] == "a2"


# ---------------------------------------------------------------------------
# Nested unions, warmed outer hooks and error wrapping
# ---------------------------------------------------------------------------


def test_prewarmed_outer_uses_current_table() -> None:
    """Even if the outer class hooks are already generated, every nested U
    dispatch goes through the live table."""
    c = Converter()
    configure_tagged_union(U, c, tags={A: ("a1",), B: ("b",)})

    # Warm the outer structure and unstructure hooks with the first table.
    assert c.structure({"u": {"_type": "a1", "a": 1}}, Outer) == Outer(A(1))
    assert c.unstructure(Outer(A(1)), unstructure_as=Outer) == {
        "u": {"a": 1, "_type": "a1"}
    }

    # Swap the table underneath the warmed outer hooks.
    configure_tagged_union(U, c, tags={A: ("a2",), B: ("b",)})

    assert c.structure({"u": {"_type": "a2", "a": 2}}, Outer) == Outer(A(2))
    assert c.unstructure(Outer(A(2)), unstructure_as=Outer) == {
        "u": {"a": 2, "_type": "a2"}
    }
    with pytest.raises(ClassValidationError):
        c.structure({"u": {"_type": "a1", "a": 1}}, Outer)


def test_nested_tag_errors_are_wrapped_as_usual() -> None:
    c = Converter()  # detailed_validation defaults to True
    configure_tagged_union(U, c, tags=TAGS)

    with pytest.raises(ClassValidationError) as exc_info:
        c.structure({"u": {"_type": "not-a-tag", "a": 1}}, Outer)

    assert any(
        isinstance(exc, ValueError) and "unknown" in str(exc)
        for exc in exc_info.value.exceptions
    )

    # Failures inside the member hook are wrapped too.
    with pytest.raises(ClassValidationError):
        c.structure({"u": {"_type": "a1", "a": "not-an-int"}}, Outer)


def test_nested_failures_propagate_without_detailed_validation() -> None:
    c = Converter(detailed_validation=False)
    configure_tagged_union(U, c, tags=TAGS)

    with pytest.raises(ValueError, match="unknown"):
        c.structure({"u": {"_type": "not-a-tag", "a": 1}}, Outer)


# ---------------------------------------------------------------------------
# Concurrency
# ---------------------------------------------------------------------------


def test_table_swap_proceeds_while_member_hook_is_stuck() -> None:
    """A blocked member hook must not hold up a table swap; another thread can
    reconfigure and complete conversions with the new table."""
    c = Converter()
    entered = threading.Event()
    release = threading.Event()
    blocked_once = {"done": False}

    def slow_structure_a(data: dict, cl: type) -> A:
        # Block only the first invocation (the in-flight old-table call).
        if not blocked_once["done"]:
            blocked_once["done"] = True
            entered.set()
            assert release.wait(10), "timed out waiting for release"
        return A(a=data["a"])

    c.register_structure_hook(A, slow_structure_a)
    configure_tagged_union(U, c, tags={A: ("a1", "a2"), B: ("b",)})

    result: dict = {}

    def worker() -> None:
        result["value"] = c.structure({"_type": "a1", "a": 7}, U)

    thread = threading.Thread(target=worker)
    thread.start()
    assert entered.wait(5), "member hook was never entered"

    # The swap must complete even though the old member hook is stuck.
    configure_tagged_union(U, c, tags={A: ("a2",), B: ("b",)})

    # A conversion using the new table goes through the member hook again;
    # the gate has already been consumed, so it returns immediately.
    assert c.structure({"_type": "a2", "a": 8}, U) == A(8)
    with pytest.raises(ValueError, match="unknown"):
        c.structure({"_type": "a1", "a": 7}, U)

    release.set()
    thread.join(5)
    assert not thread.is_alive(), "stuck worker did not finish"
    assert result["value"] == A(7)


def test_concurrent_reconfigurations_produce_serializable_table() -> None:
    """Many concurrent swaps all succeed (ownership is pre-established) and
    leave a consistent table that is equivalent to some serial ordering."""
    c = Converter()
    # Seed ownership for every tag the workers may use.
    configure_tagged_union(U, c, tags={A: ("a0", "a1", "a2"), B: ("b0", "b1")})

    a_tables = [
        ("a0",),
        ("a1",),
        ("a2",),
        ("a0", "a1"),
        ("a1", "a2"),
        ("a2", "a0"),
        ("a0", "a1", "a2"),
        ("a2", "a1", "a0"),
    ]
    b_tables = [("b0",), ("b1",), ("b0", "b1"), ("b1", "b0")]

    errors: list[BaseException] = []

    def config_worker(seed: int) -> None:
        try:
            for i in range(25):
                configure_tagged_union(
                    U,
                    c,
                    tags={
                        A: a_tables[(seed + i) % len(a_tables)],
                        B: b_tables[(seed * 3 + i) % len(b_tables)],
                    },
                )
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    def reader_worker() -> None:
        try:
            for _ in range(100):
                obj = c.unstructure(A(1), unstructure_as=U)
                assert obj["_type"] in {"a0", "a1", "a2"}
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=config_worker, args=(i,)) for i in range(8)]
    readers = [threading.Thread(target=reader_worker) for _ in range(4)]
    for t in threads + readers:
        t.start()
    for t in threads + readers:
        t.join(30)
        assert not t.is_alive()

    assert errors == []

    state = c._tagged_union_tables[U]
    snapshot = state._snapshot
    # Internal consistency of the final committed snapshot.
    for cl, aliases in snapshot.member_tags.items():
        assert snapshot.member_to_primary[cl] == aliases[0]
        for tag in aliases:
            assert snapshot.tag_to_member[tag] is cl
    assert set(snapshot.tag_to_member) == {
        tag for aliases in snapshot.member_tags.values() for tag in aliases
    }
    # Ownership history is intact for the whole seeded pool.
    for tag, owner in {"a0": A, "a1": A, "a2": A, "b0": B, "b1": B}.items():
        assert state._owners[tag] is owner

    # The final table is fully usable through the public API.
    assert c.structure({"_type": snapshot.member_to_primary[A], "a": 1}, U) == A(1)
    assert c.structure({"_type": snapshot.member_to_primary[B], "a": "x"}, U) == B("x")
