from abc import abstractmethod, ABCMeta



class BHDDLBackend(metaclass=ABCMeta):
    @abstractmethod
    def get_predicate_class(self, predicate_name):
        """Given predicate_name, return an implementation of bhddl.logic_base.AtomicFormula or subclasses."""
        pass

    def parked_key(self, obj_ids):
        """The objects among `obj_ids` parked out of play, or None. A backend
        without parking returns None, and every predicate is computed every time."""
        return None