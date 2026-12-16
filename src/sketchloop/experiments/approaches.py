"""
The registry of experimental approaches, whose classes register themselves, so the core finds them without naming them.
"""

from typing import ClassVar, TypeVar


Base = TypeVar("Base")  # The core base class an approach implements, such as Guide


class Approach:
    """
    Mixin of an experimental approach's class. Each subclass that sets key registers itself when it is defined, so the
    core finds it by the settings value it answers to, once experiments/catalog.py has imported its module.
    """
    key: ClassVar[str]  # Settings value that chooses this class, unique among the classes of one core base class
    _registered: ClassVar[list[type["Approach"]]] = []  # Every class that set its own key, in definition order

    def __init_subclass__(cls, **kwargs: object) -> None:
        """
        Register a subclass that sets its own key.
        """
        super().__init_subclass__(**kwargs)
        if "key" in cls.__dict__:
            Approach._registered.append(cls)


def list_approaches(base: type[Base]) -> dict[str, type[Base]]:
    """
    Return the registered approach classes that implement a core base class, by their keys.
    """
    return {cls.key: cls for cls in Approach._registered if issubclass(cls, base)}
