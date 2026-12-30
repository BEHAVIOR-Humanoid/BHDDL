"""Errors shared across the package, kept in a leaf module so a mechanism can raise them
without importing the backend that also raises them."""


class BHDDLError(Exception):
    """Base of every error about a task definition."""


class ParseError(BHDDLError):
    """A .bhddl file is not well-formed."""


class ValidationError(BHDDLError):
    """A well-formed problem says something the domain, the taxonomy or the predicate vocabulary does not allow."""


class TaskNotFoundError(BHDDLError):
    """No such activity, problem index or domain under activity_definitions/."""


class SamplingError(BHDDLError, RuntimeError):
    """A predicate sampler could not place its object (missing body/site/bbox) or ran without an rng.

    Also a RuntimeError, so a driver that retries the layout on RuntimeError keeps working.
    """
