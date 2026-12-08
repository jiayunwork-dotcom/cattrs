import pytest

from cattrs import BaseConverter
from cattrs.strategies import configure_tagged_union

from .._compat import is_py312_plus
from .test_tagged_unions import A, B


@pytest.mark.skipif(not is_py312_plus, reason="New type alias syntax")
def test_type_alias(converter: BaseConverter):
    """Type aliases to unions also work."""
    type AOrB = A | B

    configure_tagged_union(AOrB, converter)

    assert converter.unstructure(A(1), AOrB) == {"_type": "A", "a": 1}
    assert converter.unstructure(B("1"), AOrB) == {"_type": "B", "a": "1"}

    assert converter.structure({"_type": "A", "a": 1}, AOrB) == A(1)
    assert converter.structure({"_type": "B", "a": 1}, AOrB) == B("1")


@pytest.mark.skipif(not is_py312_plus, reason="New type alias syntax")
def test_tags_mode_type_alias(converter: BaseConverter):
    """The explicit tags table works through PEP 695 type aliases too."""
    type AOrB = A | B

    configure_tagged_union(AOrB, converter, tags={A: ("a2", "a1"), B: ("b",)})

    assert converter.unstructure(A(1), unstructure_as=AOrB) == {"_type": "a2", "a": 1}
    assert converter.unstructure(B("1"), unstructure_as=AOrB) == {
        "_type": "b",
        "a": "1",
    }

    assert converter.structure({"_type": "a1", "a": 1}, AOrB) == A(1)
    assert converter.structure({"_type": "a2", "a": 1}, AOrB) == A(1)
    assert converter.structure({"_type": "b", "a": 1}, AOrB) == B("1")

    configure_tagged_union(AOrB, converter, tags={A: ("a1",), B: ("b2", "b")})
    assert converter.unstructure(A(1), unstructure_as=AOrB)["_type"] == "a1"
    assert converter.unstructure(B("1"), unstructure_as=AOrB)["_type"] == "b2"
    assert converter.structure({"_type": "b", "a": 1}, AOrB) == B("1")

    with pytest.raises(ValueError):
        configure_tagged_union(AOrB, converter)
