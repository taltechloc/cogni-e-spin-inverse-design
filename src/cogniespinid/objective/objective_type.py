# objective/objective_type.py
from enum import Enum

from cogniespinid.objective.robust_objective import RobustObjective
from cogniespinid.objective.surrogate_objective import SurrogateObjective


class ObjectiveTypeError(Exception):
    pass


class ObjectiveType(Enum):
    SURROGATE = "SurrogateObjective"
    ROBUST = "RobustObjective"

    def create(self, model, data_x=None, boundaries=None, **kwargs):
        """
        Create the objective. ``data_x`` and ``boundaries`` are used by ROBUST as the
        reference data and the normalisation range for the domain penalty.
        """
        if self is ObjectiveType.SURROGATE:
            return SurrogateObjective(model, **kwargs)
        if self is ObjectiveType.ROBUST:
            reference = kwargs.pop("reference_X", None)
            if reference is None and data_x is not None:
                reference = data_x
            return RobustObjective(model, reference_X=reference, boundaries=boundaries, **kwargs)
        raise ObjectiveTypeError("Unknown objective type: " + str(self))
