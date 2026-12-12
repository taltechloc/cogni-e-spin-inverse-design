# pipeline_factory.py

from cogniespinid.objective.objective_type import ObjectiveType
from cogniespinid.optimizers.optimizer_type import OptimizerType
from cogniespinid.pipeline import Pipeline


class PipelineFactory:
    """Builds a :class:`~cogniespinid.pipeline.Pipeline` from a JSON-style definition."""

    @staticmethod
    def create_pipeline(definition, data_x, model):
        """
        Create bounds, objective and optimizer from ``definition`` and return a pipeline.

        Parameters
        ----------
        definition : dict
            ``boundaries``: ``{"method": "minmax"}`` (from ``data_x``) or
            ``{"method": "fixed", "values": [[min, max], ...]}``;
            ``objective``: ``{"type": "SURROGATE"}`` or ``{"type": "ROBUST", "params": {...}}``;
            ``optimizer``: ``{"optimizer_type": "PSO", ...}`` plus the optimizer's settings.
        data_x : pandas.DataFrame
            Design-space data; the bounds are derived from it.
        model : object
            Trained surrogate.
        """
        # 1. Create boundaries
        boundaries = PipelineFactory._create_boundaries(
            data_x, definition.get("boundaries", {})
        )

        # 2. Create objective
        objective_function = PipelineFactory._create_objective(definition.get("objective"), model, data_x, boundaries)

        # 3. Create optimizer
        optimizer_definition = definition.get("optimizer", {})
        optimizer_type_str = optimizer_definition.get("optimizer_type")
        optimizer_type = OptimizerType[optimizer_type_str]

        optimizer = optimizer_type.create(
            definition=optimizer_definition,
            objective=objective_function,
            boundaries=boundaries
        )

        # 4. Return DI-based pipeline
        return Pipeline(
            optimizer=optimizer,
            objective_function=objective_function,
            boundaries=boundaries,
        )

    @staticmethod
    def _create_boundaries(data_x, boundary_definition):
        method = boundary_definition.get("method", "minmax")
        if method == "minmax":
            return [(data_x[col].min(), data_x[col].max()) for col in data_x.columns]
        elif method == "fixed":
            return boundary_definition["values"]  # expects list of (min, max)
        else:
            raise ValueError(f"Unknown boundary method: {method}")

    @staticmethod
    def _create_objective(objective_definition, model, data_x=None, boundaries=None):
        objective_definition = objective_definition or {}
        objective_type_str = objective_definition.get(
            "objective_type", objective_definition.get("type", "SURROGATE")
        ).upper()
        objective_type = ObjectiveType[objective_type_str]
        reference = data_x.to_numpy(dtype=float) if hasattr(data_x, "to_numpy") else data_x
        return objective_type.create(model, data_x=reference, boundaries=boundaries,
                                     **objective_definition.get("params", {}))
