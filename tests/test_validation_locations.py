"""Regression tests for precise validation locations.

When a structure hook raises the *same* exception object at several positions
(two fields, several list indices, ...), the detailed validation groups must
still report a separate failure at every position. Location information is kept
in the validation group alongside the original exceptions instead of being
appended to the shared exception's ``__notes__``, so the same converter and
hooks can be used from multiple threads and earlier diagnostics stay stable.

The tests below also document the two usual ways of inspecting the groups:

* :func:`cattrs.transform_error` renders the whole tree as ``message @ path``
  strings;
* ``group_exceptions()`` pairs leaf exceptions with their location notes and
  the PEP 654 ``split``/``subgroup`` methods filter the group while keeping
  the original coordinates.
"""

from __future__ import annotations

import pickle
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, TypedDict

import pytest
from attrs import define, field

from cattrs import Converter, transform_error
from cattrs.errors import (
    AttributeValidationNote,
    ClassValidationError,
    IterableValidationError,
    IterableValidationNote,
)

EXPECTED_INT_LINES_TWO_FIELDS = [
    "invalid value for type, expected int @ $.first",
    "invalid value for type, expected int @ $.second",
]


def make_shared_int_converter() -> tuple[Converter, ValueError, list[tuple[Any, Any]]]:
    """Build a detailed converter whose ``int`` hook always raises one object."""
    shared = ValueError("the same exception object")
    calls: list[tuple[Any, Any]] = []

    def shared_int_hook(value: Any, type_: Any) -> None:
        calls.append((value, type_))
        raise shared

    converter = Converter(detailed_validation=True)
    converter.register_structure_hook(int, shared_int_hook)
    return converter, shared, calls


@define
class TwoIntFields:
    first: int
    second: int


@dataclass
class TwoIntDataclass:
    x: int
    y: int


class TwoIntTypedDict(TypedDict):
    key_a: int
    key_b: int


@define
class ListContainer:
    items: List[int]


@define
class InnerClass:
    a: int
    b: int


@define
class OuterClass:
    inner: InnerClass


@define
class ThreadConfigA:
    a: int
    b: int


@define
class ThreadConfigB:
    x: int
    y: int


def test_same_exception_at_two_attrs_fields_is_reported_twice() -> None:
    """The headline regression: one exception object, two field positions."""
    converter, shared, calls = make_shared_int_converter()
    # A caller-provided note (including a stale validation note) must survive
    # untouched and must not be used to locate the failure.
    stale_note = AttributeValidationNote("stale caller note", "old_field", str)
    shared.__notes__ = ["a plain caller note", stale_note]

    with pytest.raises(ClassValidationError) as exc_info:
        converter.structure({"first": 1, "second": 2}, TwoIntFields)
    group = exc_info.value

    # The group still contains the exact raised object, once per position.
    assert len(group.exceptions) == 2
    assert group.exceptions[0] is group.exceptions[1] is shared

    located, unlocated = group.group_exceptions()
    assert unlocated == []
    assert [(exc, note.name, note.type) for exc, note in located] == [
        (shared, "first", int),
        (shared, "second", int),
    ]
    # Each occurrence gets its own location note object.
    assert located[0][1] is not located[1][1]
    assert isinstance(located[0][1], AttributeValidationNote)
    assert isinstance(located[1][1], AttributeValidationNote)
    assert str(located[0][1]) == (
        f"Structuring class {TwoIntFields.__qualname__} @ attribute first"
    )
    assert str(located[1][1]) == (
        f"Structuring class {TwoIntFields.__qualname__} @ attribute second"
    )

    # The hook-raised object keeps its original args and notes.
    assert shared.args == ("the same exception object",)
    assert shared.__notes__ == ["a plain caller note", stale_note]

    # The hook is invoked exactly once per field; reporting never re-calls it.
    assert calls == [(1, int), (2, int)]

    assert transform_error(group) == EXPECTED_INT_LINES_TWO_FIELDS


def test_dataclass_members_use_python_field_names() -> None:
    """Dataclass fields are addressed by their Python field names."""
    converter, _, _ = make_shared_int_converter()

    with pytest.raises(ClassValidationError) as exc_info:
        converter.structure({"x": 1, "y": 2}, TwoIntDataclass)
    group = exc_info.value

    assert [note.name for _, note in group.group_exceptions()[0]] == ["x", "y"]
    assert transform_error(group) == [
        "invalid value for type, expected int @ $.x",
        "invalid value for type, expected int @ $.y",
    ]


def test_typeddict_members_use_declared_keys() -> None:
    """TypedDict members are addressed by their declared keys."""
    converter, _, _ = make_shared_int_converter()

    with pytest.raises(ClassValidationError) as exc_info:
        converter.structure({"key_a": 1, "key_b": 2}, TwoIntTypedDict)
    group = exc_info.value

    assert [note.name for _, note in group.group_exceptions()[0]] == ["key_a", "key_b"]
    assert transform_error(group) == [
        "invalid value for type, expected int @ $.key_a",
        "invalid value for type, expected int @ $.key_b",
    ]


def test_list_indices_are_zero_based() -> None:
    """List elements are addressed by zero-based indices."""
    converter, shared, _ = make_shared_int_converter()

    with pytest.raises(IterableValidationError) as exc_info:
        converter.structure([10, 20, 30], List[int])
    group = exc_info.value

    assert group.exceptions[0] is group.exceptions[1] is group.exceptions[2] is shared
    located, unlocated = group.group_exceptions()
    assert unlocated == []
    assert [note.index for _, note in located] == [0, 1, 2]
    assert all(note.type is int for _, note in located)
    assert transform_error(group) == [
        "invalid value for type, expected int @ $[0]",
        "invalid value for type, expected int @ $[1]",
        "invalid value for type, expected int @ $[2]",
    ]

    # Filtering the group preserves the indices.
    match, rest = group.split(ValueError)
    assert rest is None
    assert [note.index for _, note in match.group_exceptions()[0]] == [0, 1, 2]
    assert transform_error(match) == transform_error(group)

    subgroup = group.subgroup(ValueError)
    assert [note.index for _, note in subgroup.group_exceptions()[0]] == [0, 1, 2]


def test_heterogeneous_and_homogeneous_tuple_indices() -> None:
    """Both tuple kinds use zero-based indices."""
    converter, _, _ = make_shared_int_converter()

    with pytest.raises(IterableValidationError) as exc_info:
        converter.structure([1, 2, 3], Tuple[int, int, int])
    hetero = exc_info.value
    assert [note.index for _, note in hetero.group_exceptions()[0]] == [0, 1, 2]
    assert transform_error(hetero) == [
        "invalid value for type, expected int @ $[0]",
        "invalid value for type, expected int @ $[1]",
        "invalid value for type, expected int @ $[2]",
    ]

    with pytest.raises(IterableValidationError) as exc_info:
        converter.structure([1, 2], Tuple[int, ...])
    homo = exc_info.value
    assert [note.index for _, note in homo.group_exceptions()[0]] == [0, 1]
    assert transform_error(homo) == [
        "invalid value for type, expected int @ $[0]",
        "invalid value for type, expected int @ $[1]",
    ]


def test_dict_coordinates_use_input_keys() -> None:
    """Dictionary coordinates are the raw input keys (strings and ints)."""
    converter, _, _ = make_shared_int_converter()

    # The shared int hook fails while structuring the values; the note keeps
    # the original, un-converted input key.
    with pytest.raises(IterableValidationError) as exc_info:
        converter.structure({"a": 1, 2: 3, "b": 4}, Dict[int, int])
    group = exc_info.value

    assert [note.index for _, note in group.group_exceptions()[0]] == ["a", 2, "b"]
    assert transform_error(group) == [
        "invalid value for type, expected int @ $['a']",
        "invalid value for type, expected int @ $[2]",
        "invalid value for type, expected int @ $['b']",
    ]

    # Key failures carry the input key and the key target type.
    key_converter = Converter(detailed_validation=True)
    shared_key_error = ValueError("shared key error")

    def shared_str_hook(value: Any, type_: Any) -> None:
        raise shared_key_error

    key_converter.register_structure_hook(str, shared_str_hook)

    with pytest.raises(IterableValidationError) as exc_info:
        key_converter.structure({"a": 1, "b": 2}, Dict[str, int])
    key_group = exc_info.value

    located, _ = key_group.group_exceptions()
    assert [(note.index, note.type) for _, note in located] == [("a", str), ("b", str)]
    assert transform_error(key_group) == [
        "invalid value for type, expected str @ $['a']",
        "invalid value for type, expected str @ $['b']",
    ]


def test_nested_coordinates_keep_every_level() -> None:
    """Coordinates compose across nested classes and containers."""
    converter, deep_shared, calls = make_shared_int_converter()

    with pytest.raises(ClassValidationError) as exc_info:
        converter.structure({"inner": {"a": 1, "b": 2}}, OuterClass)
    outer = exc_info.value

    assert transform_error(outer) == [
        "invalid value for type, expected int @ $.inner.a",
        "invalid value for type, expected int @ $.inner.b",
    ]

    outer_pairs, outer_without = outer.group_exceptions()
    assert outer_without == []
    nested_group, outer_note = outer_pairs[0]
    assert outer_note.name == "inner"
    assert outer_note.type is InnerClass
    assert isinstance(nested_group, ClassValidationError)
    assert [note.name for _, note in nested_group.group_exceptions()[0]] == ["a", "b"]
    assert all(exc is deep_shared for exc, _ in nested_group.group_exceptions()[0])
    assert len(calls) == 2

    # Class containing a list.
    with pytest.raises(ClassValidationError) as exc_info:
        converter.structure({"items": [1, 2]}, ListContainer)
    list_outer = exc_info.value
    assert transform_error(list_outer) == [
        "invalid value for type, expected int @ $.items[0]",
        "invalid value for type, expected int @ $.items[1]",
    ]


def test_split_and_subgroup_keep_original_locations() -> None:
    """Filtered groups still report the original field/key/index."""

    @define
    class Mixed:
        a: int
        b: int
        c: str

    converter, shared, _ = make_shared_int_converter()
    with pytest.raises(ClassValidationError) as exc_info:
        converter.structure({"a": 1, "b": 2}, Mixed)  # ``c`` is missing
    group = exc_info.value

    assert [note.name for _, note in group.group_exceptions()[0]] == ["a", "b", "c"]

    value_match, key_rest = group.split(ValueError)
    assert isinstance(value_match, ClassValidationError)
    assert isinstance(key_rest, ClassValidationError)
    assert value_match.cl is Mixed
    assert key_rest.cl is Mixed
    assert [note.name for _, note in value_match.group_exceptions()[0]] == ["a", "b"]
    assert [note.name for _, note in key_rest.group_exceptions()[0]] == ["c"]
    expected_ab = [
        "invalid value for type, expected int @ $.a",
        "invalid value for type, expected int @ $.b",
    ]
    assert transform_error(value_match) == expected_ab
    assert transform_error(key_rest) == ["required field missing @ $.c"]

    value_subgroup = group.subgroup(ValueError)
    assert [note.name for _, note in value_subgroup.group_exceptions()[0]] == ["a", "b"]
    assert transform_error(value_subgroup) == expected_ab

    key_subgroup = group.subgroup(KeyError)
    assert [note.name for _, note in key_subgroup.group_exceptions()[0]] == ["c"]
    assert transform_error(key_subgroup) == ["required field missing @ $.c"]

    # A callable predicate works too.
    callable_match, callable_rest = group.split(lambda exc: isinstance(exc, ValueError))
    assert len(callable_match.exceptions) == 2
    assert len(callable_rest.exceptions) == 1

    # A tuple of exception types is accepted as well.
    tuple_match, tuple_rest = group.split((ValueError, KeyError))
    assert len(tuple_match.exceptions) == 3
    assert tuple_rest is None

    # Filtering must not mutate or consume the original group.
    assert [note.name for _, note in group.group_exceptions()[0]] == ["a", "b", "c"]
    assert transform_error(group) == [
        "invalid value for type, expected int @ $.a",
        "invalid value for type, expected int @ $.b",
        "required field missing @ $.c",
    ]
    assert getattr(shared, "__notes__", []) == []


def test_formatter_receives_original_exception_and_type_once_per_leaf() -> None:
    """The custom formatter sees the raised object and target type exactly once."""
    converter, shared, _ = make_shared_int_converter()

    @define
    class Mixed:
        a: int
        b: int
        c: str

    with pytest.raises(ClassValidationError) as exc_info:
        converter.structure({"a": 1, "b": 2}, Mixed)
    group = exc_info.value

    seen: list[tuple[BaseException, Any]] = []

    def counting_formatter(exc: BaseException, type_: Any) -> str:
        seen.append((exc, type_))
        return "FORMATTED"

    lines = transform_error(group, format_exception=counting_formatter)
    assert lines == ["FORMATTED @ $.a", "FORMATTED @ $.b", "FORMATTED @ $.c"]
    assert len(seen) == 3
    assert seen[0][0] is shared and seen[0][1] is int
    assert [exc for exc, _ in seen[:2]] == [shared, shared]
    assert [type_ for _, type_ in seen] == [int, int, str]

    # Each surviving leaf of a filtered group is formatted exactly once.
    match, _ = group.split(ValueError)
    seen.clear()
    filtered_lines = transform_error(match, format_exception=counting_formatter)
    assert filtered_lines == ["FORMATTED @ $.a", "FORMATTED @ $.b"]
    assert len(seen) == 2
    assert all(exc is shared for exc, _ in seen)
    assert all(type_ is int for _, type_ in seen)

    # Nested leaves are counted at the deepest level only.
    nested_converter, deep_shared, _ = make_shared_int_converter()
    with pytest.raises(ClassValidationError) as nested_exc:
        nested_converter.structure({"items": [1, 2]}, ListContainer)
    nested_seen: list[tuple[BaseException, Any]] = []
    transform_error(
        nested_exc.value,
        format_exception=lambda exc, type_: nested_seen.append((exc, type_)) or "X",
    )
    assert len(nested_seen) == 2
    assert all(exc is deep_shared for exc, _ in nested_seen)
    assert all(type_ is int for _, type_ in nested_seen)


def test_concurrent_threads_sharing_converter_and_hook_do_not_cross() -> None:
    """Concurrent conversions on one converter keep their locations separate."""
    shared = ValueError("shared across threads")
    converter = Converter(detailed_validation=True)

    def shared_hook(value: Any, type_: Any) -> None:
        raise shared

    converter.register_structure_hook(int, shared_hook)

    iterations = 100
    barrier = threading.Barrier(2)
    results_a: list[list[str]] = []
    results_b: list[list[str]] = []
    groups: list[ClassValidationError] = []
    groups_lock = threading.Lock()
    thread_errors: list[BaseException] = []

    def worker_a() -> None:
        try:
            barrier.wait()
            for _ in range(iterations):
                with pytest.raises(ClassValidationError) as exc_info:
                    converter.structure({"a": 1, "b": 2}, ThreadConfigA)
                group = exc_info.value
                with groups_lock:
                    groups.append(group)
                results_a.append(transform_error(group))
                assert [n.name for _, n in group.group_exceptions()[0]] == ["a", "b"]
        except BaseException as exc:  # captured and re-raised in the main thread
            thread_errors.append(exc)

    def worker_b() -> None:
        try:
            barrier.wait()
            for _ in range(iterations):
                with pytest.raises(ClassValidationError) as exc_info:
                    converter.structure({"x": 1, "y": 2}, ThreadConfigB)
                group = exc_info.value
                with groups_lock:
                    groups.append(group)
                results_b.append(transform_error(group))
                assert [n.name for _, n in group.group_exceptions()[0]] == ["x", "y"]
        except BaseException as exc:  # captured and re-raised in the main thread
            thread_errors.append(exc)

    thread_a = threading.Thread(target=worker_a)
    thread_b = threading.Thread(target=worker_b)
    thread_a.start()
    thread_b.start()
    thread_a.join()
    thread_b.join()

    assert thread_errors == [], thread_errors

    expected_a = [
        "invalid value for type, expected int @ $.a",
        "invalid value for type, expected int @ $.b",
    ]
    expected_b = [
        "invalid value for type, expected int @ $.x",
        "invalid value for type, expected int @ $.y",
    ]
    assert results_a == [expected_a] * iterations
    assert results_b == [expected_b] * iterations
    assert len(groups) == 2 * iterations
    # No conversion ever mutated the shared exception's notes.
    assert not hasattr(shared, "__notes__")


def test_earlier_diagnostics_stay_readable_after_more_work() -> None:
    """Filtering and later conversions do not change an earlier group's report."""
    converter, shared, _ = make_shared_int_converter()

    with pytest.raises(ClassValidationError) as exc_info:
        converter.structure({"first": 1, "second": 2}, TwoIntFields)
    first_group = exc_info.value
    first_report = transform_error(first_group)

    # Inspect and filter the first group in every supported way.
    first_group.group_exceptions()
    match, rest = first_group.split(ValueError)
    transform_error(match)
    assert rest is None
    transform_error(first_group.subgroup(ValueError))

    # A second conversion reuses the same shared exception object.
    with pytest.raises(ClassValidationError) as second_exc:
        converter.structure({"first": 3, "second": 4}, TwoIntFields)
    second_group = second_exc.value

    assert transform_error(first_group) == first_report
    assert transform_error(second_group) == first_report
    assert [n.name for _, n in first_group.group_exceptions()[0]] == ["first", "second"]
    assert [n.name for _, n in second_group.group_exceptions()[0]] == [
        "first",
        "second",
    ]
    assert getattr(shared, "__notes__", []) == []


def test_failures_without_coordinates_stay_at_container_path() -> None:
    """Extra keys, constructor/validator and tuple-length errors keep their path."""
    # Forbidden extra keys are direct entries without a field coordinate.
    extra_converter = Converter(detailed_validation=True, forbid_extra_keys=True)

    @define
    class WithExtra:
        a: int

    with pytest.raises(ClassValidationError) as exc_info:
        extra_converter.structure({"a": 1, "unexpected": 2}, WithExtra)
    assert transform_error(exc_info.value) == ["extra fields found (unexpected) @ $"]

    # A failure raised by the class constructor (attrs validator) is reported
    # at the class/container position rather than at a field.
    validator_error = ValueError("validator rejected the value")

    def reject_b(instance: object, attribute: object, value: object) -> None:
        raise validator_error

    @define
    class Validated:
        a: int
        b: str = field(validator=reject_b)
        c: str

    validated_converter = Converter(detailed_validation=True)
    with pytest.raises(ClassValidationError) as exc_info:
        validated_converter.structure({"a": 1, "b": "ok", "c": "x"}, Validated)
    constructor_group = exc_info.value
    assert transform_error(constructor_group) == ["invalid value @ $"]

    seen: list[tuple[BaseException, Any]] = []
    transform_error(
        constructor_group,
        format_exception=lambda exc, type_: seen.append((exc, type_)) or "MSG",
    )
    assert seen == [(validator_error, None)]

    # A heterogeneous tuple length mismatch has no index and is reported at $,
    # alongside any indexed element failure.
    tuple_converter = Converter(detailed_validation=True)
    with pytest.raises(IterableValidationError) as exc_info:
        tuple_converter.structure([1], Tuple[int, int])
    assert transform_error(exc_info.value) == ["invalid value @ $"]

    with pytest.raises(IterableValidationError) as exc_info:
        tuple_converter.structure(["bad"], Tuple[int, int])
    assert transform_error(exc_info.value) == [
        "invalid value for type, expected int @ $[0]",
        "invalid value @ $",
    ]
    length_group = exc_info.value
    located, unlocated = length_group.group_exceptions()
    assert [note.index for _, note in located] == [0]
    assert unlocated == [length_group.exceptions[1]]


def test_hand_built_groups_still_read_caller_notes() -> None:
    """Groups constructed outside cattrs keep using attached notes."""
    plain_value = ValueError("plain")
    noted_key = KeyError("manual")
    caller_note = AttributeValidationNote(
        "caller-provided location", "manual_field", str
    )
    noted_key.__notes__ = [caller_note, "an ordinary string note"]

    group = ClassValidationError("manual group", [plain_value, noted_key], TwoIntFields)
    located, unlocated = group.group_exceptions()
    assert located == [(noted_key, caller_note)]
    assert unlocated == [plain_value]
    assert transform_error(group) == [
        "required field missing @ $.manual_field",
        "invalid value @ $",
    ]

    iter_exc = TypeError("iter")
    iter_note = IterableValidationNote("manual index", 7, int)
    iter_exc.__notes__ = [iter_note]
    iter_group = IterableValidationError("manual iter", [iter_exc], List[int])
    located, unlocated = iter_group.group_exceptions()
    assert located == [(iter_exc, iter_note)]
    assert unlocated == []
    # The note carries the target type, so the default formatter uses it even
    # for a TypeError leaf.
    assert transform_error(iter_group) == [
        "invalid value for type, expected int @ $[7]"
    ]


def test_managed_group_survives_pickling() -> None:
    """Location records and coordinates survive a pickle round trip."""
    converter, shared, _ = make_shared_int_converter()
    with pytest.raises(ClassValidationError) as exc_info:
        converter.structure({"first": 1, "second": 2}, TwoIntFields)
    group = exc_info.value

    restored = pickle.loads(pickle.dumps(group))  # noqa: S301
    assert isinstance(restored, ClassValidationError)
    assert transform_error(restored) == EXPECTED_INT_LINES_TWO_FIELDS
    assert [note.name for _, note in restored.group_exceptions()[0]] == [
        "first",
        "second",
    ]

    with pytest.raises(IterableValidationError) as iter_exc:
        converter.structure([1, 2], List[int])
    restored_iter = pickle.loads(pickle.dumps(iter_exc.value))  # noqa: S301
    assert [note.index for _, note in restored_iter.group_exceptions()[0]] == [0, 1]


def test_detailed_validation_disabled_keeps_original_behavior() -> None:
    """With detailed validation off the first hook error bubbles up raw."""
    shared = ValueError("raw shared")
    calls: list[Any] = []

    def hook(value: Any, type_: Any) -> None:
        calls.append(value)
        raise shared

    converter = Converter(detailed_validation=False)
    converter.register_structure_hook(int, hook)

    with pytest.raises(ValueError) as exc_info:
        converter.structure({"first": 1, "second": 2}, TwoIntFields)
    assert exc_info.value is shared
    # Fail-fast: only the first field's hook ran, exactly like the old flow.
    assert calls == [1]

    # The built-in primitive path also raises directly without a group.
    plain_converter = Converter(detailed_validation=False)
    with pytest.raises(ValueError, match="invalid literal"):
        plain_converter.structure({"first": "not-an-int", "second": 2}, TwoIntFields)


def test_usage_view_and_filter_with_repo_fixture(genconverter: Converter) -> None:
    """End-to-end usage example on the repository's detailed-validation fixture.

    The ``genconverter`` fixture is parametrized over detailed validation on
    and off. In detailed mode the group can be viewed with
    ``transform_error`` and filtered with ``split``/``subgroup``; in
    non-detailed mode the raw exception escapes.
    """
    shared = ValueError("usage shared")

    def hook(value: Any, type_: Any) -> None:
        raise shared

    genconverter.register_structure_hook(int, hook)

    if genconverter.detailed_validation:
        with pytest.raises(ClassValidationError) as exc_info:
            genconverter.structure({"a": 1, "b": 2}, ThreadConfigA)
        group = exc_info.value

        # View every failure as compact "message @ path" strings.
        report = transform_error(group)
        assert report == [
            "invalid value for type, expected int @ $.a",
            "invalid value for type, expected int @ $.b",
        ]

        # Inspect coordinates directly.
        coordinates = [note.name for _, note in group.group_exceptions()[0]]
        assert coordinates == ["a", "b"]

        # Filter to ValueErrors (all leaves here) and keep the locations.
        matching, remaining = group.split(ValueError)
        assert remaining is None
        assert transform_error(matching) == report
        only_values = group.subgroup(ValueError)
        assert transform_error(only_values) == report
    else:
        with pytest.raises(ValueError) as exc_info:
            genconverter.structure({"a": 1, "b": 2}, ThreadConfigA)
        assert exc_info.value is shared


def test_repo_converter_fixture_for_collections(converter: Converter) -> None:
    """The shared list path works on both Converter and BaseConverter fixtures."""
    shared = ValueError("fixture shared")

    def hook(value: Any, type_: Any) -> None:
        raise shared

    converter.register_structure_hook(int, hook)

    if converter.detailed_validation:
        with pytest.raises(IterableValidationError) as exc_info:
            converter.structure([1, 2], List[int])
        group = exc_info.value
        assert [note.index for _, note in group.group_exceptions()[0]] == [0, 1]
        assert transform_error(group) == [
            "invalid value for type, expected int @ $[0]",
            "invalid value for type, expected int @ $[1]",
        ]
    else:
        with pytest.raises(ValueError) as exc_info:
            converter.structure([1, 2], List[int])
        assert exc_info.value is shared


def test_validator_error_note_from_caller_is_not_reused() -> None:
    """Pre-existing validation notes on a shared exception are ignored for locate."""
    converter, shared, _ = make_shared_int_converter()
    shared.__notes__ = [
        AttributeValidationNote("stale", "some_other_field", int),
        IterableValidationNote("also stale", 99, str),
    ]

    with pytest.raises(ClassValidationError) as exc_info:
        converter.structure({"first": 1, "second": 2}, TwoIntFields)

    names = [note.name for _, note in exc_info.value.group_exceptions()[0]]
    assert names == ["first", "second"]
    # The caller's notes are still there, untouched.
    assert [type(n).__name__ for n in shared.__notes__] == [
        "AttributeValidationNote",
        "IterableValidationNote",
    ]


def test_location_records_alignment_and_derive() -> None:
    """The group factory aligns records by position; ``derive`` carries them."""
    note_a = AttributeValidationNote("a", "a", int)
    note_b = AttributeValidationNote("b", "b", int)
    shared = ValueError("shared")
    key = KeyError("c")

    group = ClassValidationError.with_location_notes(
        "m", [shared, shared, key], TwoIntFields, [note_a, note_b, None]
    )
    assert group._location_notes == (note_a, note_b, None)

    # Repeated identical objects are matched positionally through derive.
    derived = group.derive([shared, shared])
    assert derived._location_notes == (note_a, note_b)
    assert [note.name for _, note in derived.group_exceptions()[0]] == ["a", "b"]

    # An entry absent from the source group gets a neutral record.
    foreign = ValueError("foreign")
    orphan = group.derive([foreign])
    assert orphan._location_notes == (None,)
    located, unlocated = orphan.group_exceptions()
    assert located == []
    assert unlocated == [foreign]

    # Fewer records than entries are padded with neutral records.
    padded = ClassValidationError.with_location_notes(
        "m", [shared, key], TwoIntFields, [note_a]
    )
    assert padded._location_notes == (note_a, None)

    # More records than entries are truncated.
    truncated = ClassValidationError.with_location_notes(
        "m", [shared], TwoIntFields, [note_a, note_b]
    )
    assert truncated._location_notes == (note_a,)

    # Hand-built groups have no records; split derives note-scanning groups.
    manual = ClassValidationError(
        "manual", [ValueError("plain"), KeyError("manual")], TwoIntFields
    )
    assert manual._location_notes is None
    match, rest = manual.split(ValueError)
    assert len(match.exceptions) == 1
    assert len(rest.exceptions) == 1
    assert match._location_notes is None
    assert rest._location_notes is None
    assert transform_error(match) == ["invalid value @ $"]
    assert transform_error(rest) == ["required field missing @ $"]
