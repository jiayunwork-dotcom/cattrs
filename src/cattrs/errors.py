from collections.abc import Sequence
from typing import Any, Optional, Union

from typing_extensions import Self

from cattrs._compat import ExceptionGroup


class StructureHandlerNotFoundError(Exception):
    """
    Error raised when structuring cannot find a handler for converting inputs into
    :attr:`type_`.
    """

    def __init__(self, message: str, type_: type) -> None:
        super().__init__(message, type_)
        self.message = message
        self.type_ = type_

    def __str__(self) -> str:
        return self.message


#: A location note carried by a validation group entry.
ValidationNote = Union["AttributeValidationNote", "IterableValidationNote"]

#: Per-entry location records, aligned with ``BaseExceptionGroup.exceptions``.
#: ``None`` means the group was built by hand (or by older code) and location
#: information has to be read from the sub-exceptions' ``__notes__``.
LocationNotes = Optional[tuple[Optional[ValidationNote], ...]]


def _group_exceptions_by_notes(
    group: "BaseValidationError", note_cls: type[ValidationNote]
) -> tuple[list[tuple[Exception, ValidationNote]], list[Exception]]:
    """Split a validation group's entries into located and unlocated ones.

    Groups produced by cattrs carry an ordered sequence of location notes
    parallel to their exceptions, so a single exception object raised at
    several positions is reported at every position with its own coordinate.
    Groups constructed manually keep working: their location notes are read
    from the sub-exceptions' ``__notes__``.
    """
    excs_with_notes: list[tuple[Exception, ValidationNote]] = []
    other_excs: list[Exception] = []
    location_notes = group._location_notes

    for index, subexc in enumerate(group.exceptions):
        if location_notes is not None:
            note = location_notes[index]
            if note is not None and note.__class__ is note_cls:
                excs_with_notes.append((subexc, note))
            else:
                other_excs.append(subexc)
            continue

        if hasattr(subexc, "__notes__"):
            for note in subexc.__notes__:
                if note.__class__ is note_cls:
                    excs_with_notes.append((subexc, note))
                    break
            else:
                other_excs.append(subexc)
        else:
            other_excs.append(subexc)

    return excs_with_notes, other_excs


class BaseValidationError(ExceptionGroup):
    cl: type
    _location_notes: LocationNotes

    def __new__(cls, message: str, excs: Sequence[Exception], cl: type) -> Self:
        obj = super().__new__(cls, message, excs)
        obj.cl = cl
        # Groups built directly (by callers, older cattrs versions or
        # unpickling) do not carry parallel location records; their location
        # information is read from the sub-exceptions' ``__notes__``.
        obj._location_notes = None
        return obj

    @classmethod
    def with_location_notes(
        cls,
        message: str,
        excs: Sequence[Exception],
        cl: type,
        location_notes: Sequence[Optional[ValidationNote]],
    ) -> Self:
        """Create a group with one location record per exception entry.

        The records stay aligned with ``excs`` by position. This is the only
        way cattrs' generated and hand-written hooks attach coordinates: the
        raised exceptions themselves are never modified.
        """
        obj = cls(message, excs, cl)
        notes = tuple(location_notes)
        if len(notes) < len(excs):
            notes = notes + (None,) * (len(excs) - len(notes))
        elif len(notes) > len(excs):
            notes = notes[: len(excs)]
        obj._location_notes = notes
        return obj

    def derive(self, excs: Sequence[Exception]) -> Self:
        """Derive a new group from a sequence of sub-exceptions.

        `ExceptionGroup.split` and `subgroup` build their filtered groups
        through this method. The location records are carried over by matching
        the requested entries against this group's entries in order, so
        filtered groups still point at the original field, key or index --
        including when the same exception object occurs several times and
        when nested groups are replaced by their own filtered results.
        """
        aligned = self._align_location_notes(excs)
        if aligned is None:
            return self.__class__(self.message, excs, self.cl)
        return self.with_location_notes(self.message, excs, self.cl, aligned)

    def _align_location_notes(self, excs: Sequence[BaseException]) -> LocationNotes:
        if self._location_notes is None:
            return None

        selected: list[Optional[ValidationNote]] = []
        search_from = 0
        for exc in excs:
            matched_index: Optional[int] = None
            for index in range(search_from, len(self.exceptions)):
                original = self.exceptions[index]
                if original is exc or (
                    isinstance(original, ExceptionGroup)
                    and isinstance(exc, ExceptionGroup)
                ):
                    matched_index = index
                    break
            if matched_index is None:
                selected.append(None)
            else:
                selected.append(self._location_notes[matched_index])
                search_from = matched_index + 1
        return tuple(selected)


class IterableValidationNote(str):
    """Attached as a note to an exception when an iterable element fails structuring."""

    index: Union[int, str]  # Ints for list indices, strs for dict keys
    type: Any

    def __new__(cls, string: str, index: Union[int, str], type: Any) -> Self:
        instance = str.__new__(cls, string)
        instance.index = index
        instance.type = type
        return instance

    def __getnewargs__(self) -> tuple[str, Union[int, str], Any]:
        return (str(self), self.index, self.type)


class IterableValidationError(BaseValidationError):
    """Raised when structuring an iterable."""

    def group_exceptions(
        self,
    ) -> tuple[list[tuple[Exception, IterableValidationNote]], list[Exception]]:
        """Split the exceptions into two groups: with and without validation notes."""
        return _group_exceptions_by_notes(self, IterableValidationNote)  # type: ignore[return-value]


class AttributeValidationNote(str):
    """Attached as a note to an exception when an attribute fails structuring."""

    name: str
    type: Any

    def __new__(cls, string: str, name: str, type: Any) -> Self:
        instance = str.__new__(cls, string)
        instance.name = name
        instance.type = type
        return instance

    def __getnewargs__(self) -> tuple[str, str, Any]:
        return (str(self), self.name, self.type)


class ClassValidationError(BaseValidationError):
    """Raised when validating a class if any attributes are invalid."""

    def group_exceptions(
        self,
    ) -> tuple[list[tuple[Exception, AttributeValidationNote]], list[Exception]]:
        """Split the exceptions into two groups: with and without validation notes."""
        return _group_exceptions_by_notes(self, AttributeValidationNote)  # type: ignore[return-value]


class ForbiddenExtraKeysError(Exception):
    """
    Raised when `forbid_extra_keys` is activated and such extra keys are detected
    during structuring.

    The attribute `extra_fields` is a sequence of those extra keys, which were the
    cause of this error, and `cl` is the class which was structured with those extra
    keys.
    """

    def __init__(
        self, message: Optional[str], cl: type, extra_fields: set[str]
    ) -> None:
        self.message = message
        self.cl = cl
        self.extra_fields = extra_fields

        super().__init__(message, cl, extra_fields)

    def __str__(self) -> str:
        return (
            self.message
            or f"Extra fields in constructor for {self.cl.__name__}: "
            f"{', '.join(sorted(self.extra_fields))}"
        )
